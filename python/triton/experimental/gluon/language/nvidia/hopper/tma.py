from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import triton.experimental.gluon.language._core as ttgl
from triton._C.libtriton import gluon_ir
from triton._C.mlir import ir
from triton._C.mlir.dialects import tt_enums
from triton._C.mlir.dialects import tt_ops as tt
from triton._C.mlir.dialects import ttng_ops as ttng
from triton.experimental.gluon.language._core import _unwrap_if_constexpr, builtin
from triton.experimental.gluon.language._layouts import NVMMASharedLayout
from triton.language import _ir as tlir
from triton.language.core import _CachePolicy, base_type, base_value

from ..ampere import CachePolicy

__all__ = [
    "async_atomic_add",
    "async_atomic_and",
    "async_atomic_max",
    "async_atomic_min",
    "async_atomic_or",
    "async_atomic_xor",
    "async_copy_global_to_shared",
    "async_copy_global_to_shared_im2col",
    "async_copy_shared_to_global",
    "async_load",
    "async_load_im2col",
    "async_store",
    "store_wait",
    "tensor_descriptor",
    "tensor_descriptor_im2col",
    "tensor_descriptor_type",
    "tensor_descriptor_im2col_type",
    "make_tensor_descriptor",
]


@dataclass(eq=True)
class _tensor_descriptor_type_base(base_type):
    """Base class for tensor descriptor types (tiled and im2col)."""
    block_type: ttgl.block_type
    shape_type: ttgl.tuple_type
    strides_type: ttgl.tuple_type
    layout: NVMMASharedLayout

    # Subclasses must override these
    _type_name: str = ""
    _mangle_prefix: str = ""

    def __str__(self) -> str:
        return f"{self._type_name}<{self.block_type}, {self.layout}>"

    @property
    def nbytes_per_cta(self) -> int:
        cga_layout = self.layout.cga_layout
        if len(cga_layout) == 0:
            return self.block_type.nbytes
        num_cta_splits = 2**sum(any(x != 0 for x in basis) for basis in cga_layout)
        return self.block_type.nbytes // num_cta_splits

    def _to_ir(self, options=None) -> ir.Type:
        raise NotImplementedError

    def _unflatten_ir(self, handles: List[ir.Value], cursor: int) -> Tuple[base_value, int]:
        raise NotImplementedError

    def _flatten_ir_types(self, options, out: List[ir.Type]) -> None:
        out.append(self._to_ir(options))
        self.shape_type._flatten_ir_types(options, out)
        self.strides_type._flatten_ir_types(options, out)

    def mangle(self) -> str:
        return f"{self._mangle_prefix}{self.block_type.mangle()}_{self.layout.mangle()}{self._mangle_prefix}"


@dataclass(eq=True)
class tensor_descriptor_type(_tensor_descriptor_type_base):
    """Type for tiled tensor descriptors."""
    _type_name: str = "tensor_descriptor"
    _mangle_prefix: str = "TD"

    def _to_ir(self, options=None) -> ir.Type:
        is_signed = self.block_type.element_ty.is_int_signed()
        return tlir.descriptor_type(self.block_type.to_ir(options), is_signed, self.layout._to_ir())

    def _unflatten_ir(self, handles: List[ir.Value], cursor: int) -> Tuple[base_value, int]:
        handle = handles[cursor]
        cursor += 1
        shape, cursor = self.shape_type._unflatten_ir(handles, cursor)
        strides, cursor = self.strides_type._unflatten_ir(handles, cursor)
        value = tensor_descriptor(handle, shape, strides, self.block_type, layout=self.layout)
        return value, cursor


@dataclass(eq=True)
class tensor_descriptor_im2col_type(_tensor_descriptor_type_base):
    """Type for im2col tensor descriptors (convolution-friendly access patterns)."""
    _type_name: str = "tensor_descriptor_im2col"
    _mangle_prefix: str = "TDI"

    def _to_ir(self, options=None) -> ir.Type:
        is_signed = self.block_type.element_ty.is_int_signed()
        return tlir.descriptor_type(self.block_type.to_ir(options), is_signed, self.layout._to_ir(),
                                    "ttng.tensordesc_im2col")

    def _unflatten_ir(self, handles: List[ir.Value], cursor: int) -> Tuple[base_value, int]:
        handle = handles[cursor]
        cursor += 1
        shape, cursor = self.shape_type._unflatten_ir(handles, cursor)
        strides, cursor = self.strides_type._unflatten_ir(handles, cursor)
        value = tensor_descriptor_im2col(handle, shape, strides, self.block_type, layout=self.layout)
        return value, cursor


class _tensor_descriptor_value_base(base_value):

    def __init__(self, handle, shape: List[ttgl.tensor], strides: List[ttgl.tensor], block_type: ttgl.block_type,
                 layout: NVMMASharedLayout, type_cls):
        self.handle = handle
        self.shape = ttgl.tuple(shape)
        self.strides = ttgl.tuple(strides)
        self.type = type_cls(block_type, shape_type=self.shape.type, strides_type=self.strides.type, layout=layout)

    def _set_name(self, name: str) -> None:
        tlir.set_name(self.handle, name)
        self.shape._set_name(name + ".shape")
        self.strides._set_name(name + ".stride")

    def _flatten_ir(self, handles: List[ir.Value]) -> None:
        handles.append(self.handle)
        self.shape._flatten_ir(handles)
        self.strides._flatten_ir(handles)

    @property
    def nbytes_per_cta(self):
        return self.type.nbytes_per_cta

    @property
    def block_type(self):
        return self.type.block_type

    @property
    def block_shape(self):
        return self.type.block_type.shape

    @property
    def dtype(self):
        return self.type.block_type.element_ty

    @property
    def layout(self):
        return self.type.layout


class tensor_descriptor(_tensor_descriptor_value_base):

    def __init__(self, handle, shape: List[ttgl.tensor], strides: List[ttgl.tensor], block_type: ttgl.block_type,
                 layout: NVMMASharedLayout):
        super().__init__(handle, shape, strides, block_type, layout, tensor_descriptor_type)


class tensor_descriptor_im2col(_tensor_descriptor_value_base):

    def __init__(self, handle, shape: List[ttgl.tensor], strides: List[ttgl.tensor], block_type: ttgl.block_type,
                 layout: NVMMASharedLayout):
        super().__init__(handle, shape, strides, block_type, layout, tensor_descriptor_im2col_type)


def _emit_alignment_check(desc, coord, fn_name: str, arg_name: str, _semantic=None):
    coord = list(coord)[-1]
    align_bytes = 16
    if desc.layout.fp4_padded:
        align_bytes = 64
    dtype = desc.dtype
    assert dtype.primitive_bitwidth % 8 == 0, f"unexpected sub-byte dtype {dtype}"
    elem_bytes = dtype.primitive_bitwidth // 8
    align = align_bytes // elem_bytes

    coord = ttgl.to_tensor(coord, _semantic=_semantic)
    rem = coord.__mod__(align, _semantic=_semantic)
    is_zero = rem.__eq__(0, _semantic=_semantic)

    fp4_padded = "with fp4_padded=True " if desc.layout.fp4_padded else ""
    ttgl.device_assert(
        is_zero, f"{fn_name} {fp4_padded}{arg_name} must be {align_bytes}-byte aligned, "
        f"i.e. a multiple of {align} for dtype={dtype.codegen_name()}", _semantic=_semantic)


def _convert_im2col_offsets(offsets, _semantic):
    offsets_ir = []
    for offset in offsets:
        offset = _unwrap_if_constexpr(offset)
        if isinstance(offset, int):
            offsets_ir.append(tlir.constant(ir.IntegerType.get_signless(16), offset))
        elif hasattr(offset, "handle"):
            offsets_ir.append(offset.handle)
        else:
            raise ValueError(f"Unsupported offset type: {type(offset)}")
    return offsets_ir


def _tma_cache_policy(cache_policy):
    policy = _unwrap_if_constexpr(cache_policy)
    if policy is None:
        policy = _CachePolicy()
    if not isinstance(policy, (_CachePolicy, CachePolicy)):
        raise TypeError("TMA cache_policy must be a CachePolicy")
    if policy.cache_modifier not in (None, "none"):
        raise ValueError("TMA operations do not support cache modifiers")
    if isinstance(policy, CachePolicy):
        if policy.l1 is not None:
            raise ValueError("TMA operations do not support L1 eviction policies")
        if policy.l2_prefetch_size is not None:
            raise ValueError("TMA operations do not support L2 prefetch size")
    return policy._to_ir()


@builtin
def async_load(tensor_desc, coord, barrier, result, pred=True, multicast=False, cache_policy=None, _semantic=None):
    """
    Load data from global memory to shared memory using TMA.

    Args:
        tensor_desc: Tensor descriptor (tiled)
        coord: Coordinates in the source tensor
        barrier: Barrier for synchronization. In a two-CTA kernel, use a
            two-CTA barrier when this TMA load feeds a tcgen05 op; otherwise
            use a barrier allocated with ``two_ctas=False``.
        result: Destination memory descriptor
        pred: Predicate for conditional execution
        multicast: Enable multicast
        cache_policy: A compile-time ``CachePolicy`` containing only an L2
            eviction policy. None leaves the policy unspecified. Cache policies
            are performance hints and do not affect synchronization.
    """
    if _semantic.options.enable_iisan:
        _emit_alignment_check(tensor_desc, coord, "async_load", "innermost coordinate", _semantic=_semantic)

    coord = _semantic._convert_to_ir_values(coord, require_i64=False)
    pred = _semantic.to_tensor(pred)
    multicast = _unwrap_if_constexpr(multicast)
    cache_policy = _tma_cache_policy(cache_policy)

    ttng.async_tma_copy_global_to_local(tensor_desc.handle, coord, [], barrier.handle, result.handle, pred.handle,
                                        multicast=multicast and gluon_ir.has_cga_broadcast(result.handle.type),
                                        cache_policy=cache_policy, is_volatile=False)


@builtin
def async_load_im2col(tensor_desc, coord, offsets, barrier, result, pred=True, multicast=False, cache_policy=None,
                      _semantic=None):
    """
    Load data from global memory to shared memory using TMA in im2col mode.

    Args:
        tensor_desc: Tensor descriptor (im2col)
        coord: Coordinates in the source tensor
        offsets: Im2col offsets (must be i16 values)
            - For 3D tensors: 1 offset
            - For 4D tensors: 2 offsets
            - For 5D tensors: 3 offsets
        barrier: Barrier for synchronization. In a two-CTA kernel, use a
            two-CTA barrier when this TMA load feeds a tcgen05 op; otherwise
            use a barrier allocated with ``two_ctas=False``.
        result: Destination memory descriptor
        pred: Predicate for conditional execution
        multicast: Enable multicast
        cache_policy: A compile-time ``CachePolicy`` containing only an L2
            eviction policy. None leaves the policy unspecified. Cache policies
            are performance hints and do not affect synchronization.
    """
    if _semantic.options.enable_iisan:
        _emit_alignment_check(tensor_desc, coord, "async_load", "innermost coordinate", _semantic=_semantic)

    coord = _semantic._convert_to_ir_values(coord, require_i64=False)
    pred = _semantic.to_tensor(pred)
    multicast = _unwrap_if_constexpr(multicast)
    cache_policy = _tma_cache_policy(cache_policy)
    offsets_ir = _convert_im2col_offsets(offsets, _semantic)

    ttng.async_tma_copy_global_to_local(tensor_desc.handle, coord, offsets_ir, barrier.handle, result.handle,
                                        pred.handle, multicast=multicast
                                        and gluon_ir.has_cga_broadcast(result.handle.type), cache_policy=cache_policy,
                                        is_volatile=False)


@builtin
def async_store(tensor_desc, coord, src, cache_policy=None, _semantic=None):
    """
    Store data from shared memory to global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
        cache_policy: A compile-time ``CachePolicy`` containing only an L2
            eviction policy. None leaves the policy unspecified. Cache policies
            are performance hints and do not affect synchronization.
    """
    if _semantic.options.enable_iisan:
        _emit_alignment_check(tensor_desc, coord, "async_store", "innermost coordinate", _semantic=_semantic)
    coord = _semantic._convert_to_ir_values(coord, require_i64=False)
    cache_policy = _tma_cache_policy(cache_policy)
    ttng.async_tma_copy_local_to_global(tensor_desc.handle, coord, src.handle, cache_policy=cache_policy)


@builtin
def async_copy_global_to_shared(*args, _semantic=None, **kwargs):
    raise RuntimeError("async_copy_global_to_shared has been removed; call async_load instead")


@builtin
def async_copy_global_to_shared_im2col(*args, _semantic=None, **kwargs):
    raise RuntimeError("async_copy_global_to_shared_im2col has been removed; call async_load_im2col instead")


@builtin
def async_copy_shared_to_global(*args, _semantic=None, **kwargs):
    raise RuntimeError("async_copy_shared_to_global has been removed; call async_store instead")


def _async_atomic_shared_to_global(kind, tensor_desc, coord, src, fn_name: str, _semantic=None):
    if _semantic.options.enable_iisan:
        _emit_alignment_check(tensor_desc, coord, fn_name, "innermost coordinate", _semantic=_semantic)
    coord = _semantic._convert_to_ir_values(coord, require_i64=False)
    ttng.async_tma_reduce(kind, tensor_desc.handle, coord, src.handle)


@builtin
def async_atomic_add(tensor_desc, coord, src, _semantic=None):
    """
    Atomically add data from shared memory into global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    _async_atomic_shared_to_global(tt_enums.DescriptorReduceKind.ADD, tensor_desc, coord, src, "async_atomic_add",
                                   _semantic=_semantic)


@builtin
def async_atomic_min(tensor_desc, coord, src, _semantic=None):
    """
    Atomically compute the minimum of shared memory data and global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    _async_atomic_shared_to_global(tt_enums.DescriptorReduceKind.MIN, tensor_desc, coord, src, "async_atomic_min",
                                   _semantic=_semantic)


@builtin
def async_atomic_max(tensor_desc, coord, src, _semantic=None):
    """
    Atomically compute the maximum of shared memory data and global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    _async_atomic_shared_to_global(tt_enums.DescriptorReduceKind.MAX, tensor_desc, coord, src, "async_atomic_max",
                                   _semantic=_semantic)


@builtin
def async_atomic_and(tensor_desc, coord, src, _semantic=None):
    """
    Atomically bitwise-and data from shared memory into global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    _async_atomic_shared_to_global(tt_enums.DescriptorReduceKind.AND, tensor_desc, coord, src, "async_atomic_and",
                                   _semantic=_semantic)


@builtin
def async_atomic_or(tensor_desc, coord, src, _semantic=None):
    """
    Atomically bitwise-or data from shared memory into global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    _async_atomic_shared_to_global(tt_enums.DescriptorReduceKind.OR, tensor_desc, coord, src, "async_atomic_or",
                                   _semantic=_semantic)


@builtin
def async_atomic_xor(tensor_desc, coord, src, _semantic=None):
    """
    Atomically bitwise-xor data from shared memory into global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    _async_atomic_shared_to_global(tt_enums.DescriptorReduceKind.XOR, tensor_desc, coord, src, "async_atomic_xor",
                                   _semantic=_semantic)


@builtin
def store_wait(pendings, read_only=True, _semantic=None):
    """
    Wait for pending TMA stores.

    Args:
        pendings (int | ttgl.constexpr): Maximum number of TMA stores allowed to remain pending.
        read_only (bool | ttgl.constexpr): If true, wait only until the pending stores have finished reading
            their shared-memory sources, but writes may not be visible in HBM. Defaults to true.

    Notes:
        By default, ``tma.store_wait`` only waits for the TMA store to finish reading from the shared memory,
        however this does not mean that the write has been fully flushed to HBM. If your kernel uses TMA to pass
        messages between CTAs, or between nvlink devices then you will need to use ``read_only=False`` before any
        release operation.
    """
    pendings = _unwrap_if_constexpr(pendings)
    read_only = _unwrap_if_constexpr(read_only)
    ttng.async_tma_store_wait(pendings, read_only=read_only)


@builtin
def make_tensor_descriptor(
    base: ttgl.tensor,
    shape: List[ttgl.tensor],
    strides: List[ttgl.tensor],
    block_shape: List[ttgl.constexpr],
    layout: NVMMASharedLayout,
    padding_option="zero",
    _semantic=None,
) -> tensor_descriptor:
    padding_option = _unwrap_if_constexpr(padding_option)
    block_shape = _unwrap_if_constexpr(block_shape)

    ndim = len(shape)
    if not (1 <= ndim <= 5):
        raise ValueError(f"Expected 1 <= ndim <= 5 but got {ndim} dimensions")
    if len(strides) != ndim:
        raise ValueError(f"Expected {ndim} strides but got {len(strides)}")
    if len(block_shape) != ndim:
        raise ValueError(f"Expected block_shape to have {ndim} dimensions but got {len(block_shape)}")
    assert isinstance(base.dtype, ttgl.pointer_type)
    elem_size = base.dtype.element_ty.primitive_bitwidth // 8
    contig_dim_size = ttgl._unwrap_if_constexpr(block_shape[-1])
    if contig_dim_size * elem_size < 16:
        raise ValueError(
            f"Descriptor block shape must have at least 16 bytes in the last dimension, but got {contig_dim_size} * {elem_size} = {contig_dim_size * elem_size} bytes"
        )

    last_stride = ttgl._unwrap_if_constexpr(strides[-1])
    if last_stride != 1:
        raise ValueError(f"Tensor descriptor last dim must be 1 but got {last_stride}")

    _semantic._check_tensor_descriptor_alignment_static(strides, elem_size)

    stride_sources = strides
    shape = [_semantic.make_scalar(x, ttgl.int32) for x in shape]
    strides = [_semantic.make_scalar(ttgl._unwrap_if_constexpr(x), ttgl.int64) for x in strides]

    if _semantic.options.enable_iisan:
        _semantic._iisan_check_tensor_descriptor_alignment(base, strides, elem_size, stride_sources)

    # Check whether `block_shape` is static
    block_shape = ttgl._unwrap_shape(block_shape)

    assert isinstance(base.type, ttgl.pointer_type)
    block_type = ttgl.block_type(base.type.element_ty, block_shape)
    base_handle = base.handle

    padding = _semantic._str_to_padding_option(padding_option)

    layout = _unwrap_if_constexpr(layout)
    assert isinstance(layout, NVMMASharedLayout), \
        "Expected layout to be a NVMMASharedLayout"

    shape_type = ttgl.tuple(shape).type
    strides_type = ttgl.tuple(strides).type
    ty = tensor_descriptor_type(block_type, shape_type, strides_type, layout)

    if base.type.element_ty.is_int() and padding == tt_enums.PaddingOption.PAD_NAN:
        raise ValueError("Padding option `nan` is not supported for integer blocks")
    handle = tt.make_tensor_descriptor(ty._to_ir(_semantic.options), base_handle, [s.handle for s in shape],
                                       [s.handle for s in strides], padding=padding)
    return tensor_descriptor(handle, shape, strides, block_type, layout)
