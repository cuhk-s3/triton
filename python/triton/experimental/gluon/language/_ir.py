"""Gluon types, layouts and operations without generated Python constructors."""

from contextlib import contextmanager

from triton._C import libtriton
from triton._C.libtriton import gluon_ir
from triton._C.mlir import ir
from triton.backends.compiler import load_dialects
from triton.language.core import _unwrap_if_constexpr, tuple as tl_tuple


@contextmanager
def layout_context():
    # Layout inspection is also available outside a JIT compilation.
    with ir.Context() as context, ir.Location.unknown():
        load_dialects(context, libtriton.ir)
        yield


def layout_view(layout, shape, hardware):
    with layout_context():
        return gluon_ir.get_layout_view(layout._to_ir(), shape, hardware)


def _fields(**fields):

    def render(value):
        value = _unwrap_if_constexpr(value)
        if isinstance(value, (tuple, list, tl_tuple)):
            return "[" + ", ".join(map(render, value)) + "]"
        if isinstance(value, bool):
            return str(value).lower()
        return str(value)

    return ", ".join(f"{key} = {render(value)}" for key, value in fields.items() if value is not None)


def encoding_text(name, **fields):
    return f"#ttg.{name}<{{{_fields(**fields)}}}>"


def encoding(name, **fields):
    return ir.Attribute.parse(encoding_text(name, **fields))


def linear(register, lane, warp, block):
    bases = [*register, *lane, *warp, *block]
    bits = [tuple(basis) for basis in bases if any(basis)]
    permutation = len(set(bits)) == len(bits) and all(sum(v.bit_count() for v in basis) == 1 for basis in bits)
    return encoding("linear" if permutation else "generic_linear", register=register, lane=lane, warp=warp, block=block)


def padded_shared(intervals, paddings, offsets, blocks):
    # The CGA bases are in CTA units. Compose with the offset layout
    # before parsing the combined linear layout.
    if blocks:
        sizes = [1 << max((int(v).bit_length() for v in dim), default=0) for dim in zip(*offsets)]
        blocks = [[int(x) * size for x, size in zip(basis, sizes)] for basis in blocks]
    pairs = ", ".join(f"{i}:+{p}" for i, p in zip(intervals, paddings))
    fields = _fields(offset=offsets, block=blocks)
    return ir.Attribute.parse(f"#ttg.padded_shared<[{pairs}] {{{fields}}}>")


def shared_linear(offsets, blocks, alignment):
    fields = _fields(offset=offsets, block=blocks)
    return ir.Attribute.parse(f"#ttg.shared_linear<{{{fields}}}, alignment = {alignment}>")


def tensor_memory(block, stride, cga, two_ctas, padded):
    fields = _fields(blockM=block[0], blockN=block[1], colStride=stride, CGALayout=cga or None, twoCTAs=two_ctas
                     or None, fp4Padded=padded or None)
    return ir.Attribute.parse(f"#ttng.tensor_memory_encoding<{fields}>")


def tensor_memory_scales(cga, order=None):
    fields = _fields(CGALayout=cga or None, blockRepOrder=order)
    return ir.Attribute.parse(f"#ttng.tensor_memory_scales_encoding<{fields}>")


def memdesc(element, shape, layout, alloc_shape, space="ttg.shared_memory"):
    dims = "x".join(map(str, shape))
    alloc = "" if list(alloc_shape) == list(shape) else ", " + "x".join(map(str, alloc_shape))
    return ir.Type.parse(f"!ttg.memdesc<{dims}x{element}, {layout}, #{space}, mutable{alloc}>")


def tmem_desc(*args):
    return memdesc(*args, space="ttng.tensor_memory")


def nvidia_cache_policy(modifier, l1, primary, secondary, fraction, size):
    fields = _fields(cache_modifier=modifier, l1=l1, l2_primary=primary, l2_secondary=secondary,
                     l2_fraction=f"{fraction} : f32" if fraction is not None else None,
                     l2_prefetch_size=f"{size} : i32" if size is not None else None)
    return ir.Attribute.parse(f"#ttng.cache_policy<{fields}>")


def fp4_type(src, element, axis):
    shape = list(src.type.shape)
    if element is None:
        layout = gluon_ir.infer_fp4_downcast_layout(src, axis)
        shape[axis] //= 2
        element = ir.IntegerType.get_signless(8)
    else:
        layout = gluon_ir.infer_fp4_layout(src, element, axis)
        shape[axis] *= 2
    return ir.RankedTensorType.get(shape, element, layout._to_ir())


def cache_policy(modifier):
    from triton._C.mlir.dialects.tt_enums import CacheModifier
    if modifier == CacheModifier.NONE:
        return None
    return ir.Attribute.parse(f"#tt.cache_policy<cache_modifier = {modifier}, eviction_policy = evict_normal>")


def tmem_load(ty, src, kind=None, absolute=False, nan=False):
    # The generated builder omits absent optional result segments.
    results = [ty]
    attrs = {"resultSegmentSizes": ir.DenseI32ArrayAttr.get([1, 0, int(kind is not None)])}
    if kind is not None:
        layout = encoding("slice", dim=1, parent=ty.encoding)
        results.append(ir.RankedTensorType.get([ty.shape[0]], ty.element_type, layout))
        attrs["redOp"] = ir.Attribute.parse(f"#ttng.redOp<{kind}>")
        if absolute:
            attrs["abs"] = ir.BoolAttr.get(True)
        if nan:
            attrs["NaN"] = ir.BoolAttr.get(True)
    return ir.Operation.create("ttng.tmem_load", results=results, operands=[src], attributes=attrs).results


def sched_barrier(marker=None, priority=-1):
    from triton.language._ir import i32_attr
    attrs = {"mask": ir.Attribute.parse("#rocdl<sched_group_mask none>")}
    if marker is not None:
        attrs["triton.warp_pipeline.border"] = ir.StringAttr.get(marker)
    if priority > -1:
        attrs["triton.warp_pipeline.priority"] = i32_attr(priority)
    ir.Operation.create("rocdl.sched.barrier", attributes=attrs)
