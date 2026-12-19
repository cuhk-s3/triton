"""MLIR emission shared by Triton and Gluon language operations."""

from .._C.mlir import ir
from .._C.mlir.dialects import arith
from .._C.mlir.dialects import tt_ops as tt


def defining_op(result: ir.OpView | ir.OpResult | ir.OpResultList) -> ir.OpView:
    # ODS functions return the op for zero results, a value for one and a list for many.
    return result if isinstance(result, ir.OpView) else result.owner


def i32_attr(value, context=None):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32, context=context), value)


def set_name(value, name):
    location = ir.Location.name(name, value.location)
    if isinstance(value, ir.BlockArgument):
        value.set_location(location)
    else:
        value.owner.location = location


def set_hint(value, name, values):
    ty = ir.IntegerType.get_signless(32)
    data = ir.DenseElementsAttr.get([ir.IntegerAttr.get(ty, v) for v in values])
    if isinstance(value, ir.BlockArgument):
        block = value.owner
        if block == block.region.blocks[0] and block.owner.operation.name != "tt.func":
            block.owner.attributes[f"{name}_arg{value.arg_number}"] = data
    else:
        value.owner.attributes[name] = data


def descriptor_type(block, signed, layout=None, dialect="tt.tensordesc"):
    element = block.element_type
    if isinstance(element, ir.IntegerType):
        element = ("s" if signed else "u") + str(element)
    suffix = f", {layout}" if layout is not None else ""
    shape = "x".join(map(str, block.shape))
    return ir.Type.parse(f"!{dialect}<{shape}x{element}{suffix}>")


def constant(ty, value):
    if isinstance(ty, ir.IntegerType):
        if not isinstance(value, int):
            raise TypeError("expected an integer")
        if value >= 1 << 63:
            value -= 1 << 64
        attr = ir.IntegerAttr.get(ty, value)
    else:
        attr = ir.FloatAttr.get(ty, value)
    return arith.constant(ty, attr)


def int_cast(src, dst, signed):

    def width(ty):
        return (ty.element_type if isinstance(ty, ir.RankedTensorType) else ty).width

    if width(src.type) == width(dst):
        return arith.bitcast(dst, src)
    if width(src.type) > width(dst):
        return arith.trunci(dst, src)
    return (arith.extsi if signed else arith.extui)(dst, src)


def splat(ty, value):
    if isinstance(value, ir.OpResult) and value.owner.name == "arith.constant":
        attr = value.owner.attributes["value"]
        if isinstance(attr, (ir.IntegerAttr, ir.FloatAttr, ir.BoolAttr)):
            return arith.constant(ty, ir.DenseElementsAttr.get_splat(ty, attr))
    return tt.splat(ty, value)


def broadcast(ty, value):
    if ty == value.type:
        return value
    if isinstance(value, ir.OpResult) and value.owner.name == "arith.constant":
        attr = value.owner.attributes["value"]
        if isinstance(attr, ir.DenseElementsAttr) and attr.is_splat:
            return arith.constant(ty, ir.DenseElementsAttr.get_splat(ty, attr.get_splat_value()))
    return tt.broadcast(ty, value)


def reduce(values, axis):
    # The generated ReduceOp constructor requires explicit result types.
    # Let the dialect infer both the shape and the Gluon result encoding.
    return ir.Operation.create(tt.ReduceOp.OPERATION_NAME, operands=values, attributes={"axis": i32_attr(axis)},
                               regions=1, infer_type=True)


def scan(values, axis, reverse):
    return defining_op(tt.scan([v.type for v in values], values, axis, reverse))


def assume(cond):
    return ir.Operation.create("llvm.intr.assume", operands=[cond],
                               attributes={"op_bundle_sizes": ir.DenseI32ArrayAttr.get([])})
