"""
Cluster Launch Control (CLC) for Blackwell (SM100+) dynamic persistent kernels.

CLC enables hardware-based dynamic work scheduling where running workers can
cancel not-yet-launched clusters and take over their work via the
clusterlaunchcontrol.try_cancel instruction.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

import triton.experimental.gluon.language._core as gl
from triton._C.mlir.dialects import ttng_ops as ttng
from triton.experimental.gluon.language._core import base_type, base_value, builtin, shared_memory_descriptor, tensor

if TYPE_CHECKING:
    from triton._C.mlir import ir

__all__ = [
    "try_cancel",
    "load_result",
    "clc_result",
]


@builtin
def try_cancel(result: shared_memory_descriptor, barrier, _semantic=None):
    """
    Issue a CLC try_cancel request to atomically cancel a pending cluster launch.

    Args:
        result (shared_memory_descriptor): 16-byte aligned int64x2 shared memory for the response
        barrier (shared_memory_descriptor): 8-byte aligned mbarrier for completion signaling

    Only supported on SM100+ (Blackwell).
    """
    ttng.clc_try_cancel(result.handle, barrier.handle)


@builtin
def load_result(src, _semantic=None):
    """
    Load the CLC response from shared memory into registers.

    Args:
        src (shared_memory_descriptor): The int64x2 CLC response buffer

    Returns:
        CLCResult: Object with is_canceled() and get_first_ctaid(dim) methods
    """
    handle = ttng.clc_load_result(src.handle)
    return clc_result(handle)


class clc_result_type(base_type):

    def to_ir(self, options=None) -> ir.Type:
        return ir.IntegerType.get_signless(128)

    def _unflatten_ir(self, handles: List[ir.Value], cursor: int) -> Tuple[shared_memory_descriptor, int]:
        value = clc_result(handles[cursor])
        return value, cursor + 1

    def _flatten_ir_types(self, options, out: List[ir.Type]) -> None:
        out.append(self.to_ir(options))

    def __str__(self) -> str:
        return "clc_result"

    def __eq__(self, other) -> bool:
        return type(self) is type(other)

    def mangle(self) -> str:
        return "CLC"


class clc_result(base_value):
    """CLC response loaded into registers. Query without re-reading memory."""

    def __init__(self, handle):
        self.handle = handle
        self.type = clc_result_type()

    def _flatten_ir(self, handles: List[ir.Value]) -> None:
        handles.append(self.handle)

    def _set_name(self, name: str) -> None:
        from triton.language._ir import set_name
        set_name(self.handle, name)

    @builtin
    def is_canceled(self, _semantic=None):
        """
        Check if the CLC response indicates a successful cancellation.

        Returns:
            tensor: True if a cluster was successfully canceled, False otherwise
        """
        handle = ttng.clc_is_canceled(self.handle)
        return tensor(handle, gl.int1)

    @builtin
    def program_id(self, dim, _semantic=None):
        """
        Get the Program ID of the canceled cluster.

        Args:
            dim (int): Dimension to get (0=x, 1=y, 2=z)

        Returns:
            tensor: The Program ID for the specified dimension
        """
        handle = ttng.clc_get_program_id(self.handle, dim)
        return tensor(handle, gl.int32)
