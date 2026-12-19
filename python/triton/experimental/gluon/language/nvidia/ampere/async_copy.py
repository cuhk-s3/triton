from triton._C.mlir.dialects import ttg_ops as ttg
from triton._C.mlir.dialects import ttng_ops as ttng

from ..._core import _normalize_cache_policy, _unwrap_if_constexpr, builtin
from ..._semantic import _check

__all__ = [
    "async_copy_global_to_shared",
    "async_load",
    "mbarrier_arrive",
    "commit_group",
    "wait_group",
]


@builtin
def async_load(smem, pointer, mask=None, cache_modifier=None, eviction_policy=None, volatile=False, cache_policy=None,
               _semantic=None):
    """
    Asynchronously load elements from global memory to shared memory.

    Args:
        smem (shared_memory_descriptor): Destination shared memory descriptor.
        pointer (tensor): Source pointer tensor.
        mask (tensor, optional): Mask tensor for predicated loads. Defaults to None.
        cache_modifier (str): Cache modifier specifier. Defaults to None.
        eviction_policy (str): Eviction policy specifier. Defaults to None.
        volatile (bool): Whether the load is volatile. Defaults to False.
        cache_policy (CachePolicy): Cache policy. Cannot be combined
            with ``cache_modifier`` or ``eviction_policy``. Defaults to None.
    """
    mask = _unwrap_if_constexpr(mask)
    cache_policy = _normalize_cache_policy(cache_policy, cache_modifier, eviction_policy)
    cache_policy = cache_policy._to_ir()
    volatile = _unwrap_if_constexpr(volatile)
    if mask is not None:
        pointer, mask = _semantic.broadcast_impl_value(pointer, mask)
    _check(
        smem.shape == pointer.shape, lambda:
        f"expected smem shape to match pointer shape but got smem.shape = {smem.shape}, pointer.shape = {pointer.shape}"
    )
    mask_handle = mask.handle if mask is not None else None
    ttg.async_copy_global_to_local(pointer.handle, smem.handle, mask=mask_handle, other=None, cache_policy=cache_policy,
                                   is_volatile=volatile, contiguity=1)


@builtin
def async_copy_global_to_shared(*args, _semantic=None, **kwargs):
    raise RuntimeError("async_copy_global_to_shared has been removed; call async_load instead")


@builtin
def mbarrier_arrive(mbarrier, increment_count=True, _semantic=None):
    """
    Arrive on the mbarrier once all outstanding async copies are complete.

    Args:
        mbarrier (shared_memory_descriptor): Barrier object to arrive on.
        increment_count (bool): Whether to increment the arrival count. Defaults to True.
    """
    increment_count = _unwrap_if_constexpr(increment_count)
    ttng.async_copy_mbarrier_arrive(mbarrier.handle, no_increment=not increment_count)


@builtin
def commit_group(_semantic=None):
    """
    Commit the current asynchronous copy group.

    This finalizes a set of asynchronous copy operations.
    """
    ttg.async_commit_group([])


@builtin
def wait_group(num_outstanding=0, _semantic=None):
    """
    Wait for outstanding asynchronous copy group operations.

    Args:
        num_outstanding (int): Wait until `num_outstanding` or less async copy groups in-flight. Defaults to 0.
    """
    num_outstanding = _unwrap_if_constexpr(num_outstanding)
    ttg.async_wait([], num_outstanding)
