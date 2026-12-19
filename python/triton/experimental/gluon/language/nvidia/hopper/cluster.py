from __future__ import annotations

from triton._C.mlir.dialects import ttng_ops as ttng
from triton.experimental.gluon.language._core import _unwrap_if_constexpr, builtin

__all__ = ["barrier"]


@builtin
def barrier(relaxed: bool = False, _semantic=None):
    """
    Barrier that synchronizes across the CTA cluster.

    Args:
        relaxed (bool): Whether to use relaxed arrival semantics. Defaults to
            False.
    """
    relaxed = _unwrap_if_constexpr(relaxed)
    ttng.cluster_barrier(relaxed=relaxed)
