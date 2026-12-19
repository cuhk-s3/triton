from triton.experimental.gluon.language import _ir as ir

from .._core import _unwrap_if_constexpr, builtin

__all__ = ["sched_barrier"]


@builtin
def sched_barrier(allow=None, _semantic=None):
    """Insert a barrier that constrains LLVM instruction scheduling.

    The barrier prevents the LLVM compiler's instruction scheduler from moving
    instructions across this point. It is a LLVM compiler hint only.

    Args:
        allow (str or tuple[str, ...], optional): Instruction classes allowed to
            cross the barrier. None means that no instruction classes may cross.
            Currently only None is allowed.
    """
    allow = _unwrap_if_constexpr(allow)
    if allow is None or isinstance(allow, str):
        allow = (allow, )

    for instruction in allow:
        instruction = _unwrap_if_constexpr(instruction)
        if instruction is not None and not isinstance(instruction, str):
            raise TypeError("instruction classes must be strings")
        if instruction is not None:
            raise ValueError(f"Unsupported instruction class: {instruction!r}")

    ir.sched_barrier()
