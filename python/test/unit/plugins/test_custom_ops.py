import os

import torch
import triton
import triton.language as tl
from triton._C.mlir.dialects import arith
from triton.language.core import builtin

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@builtin
def custom_op(x, _semantic=None):
    return tl.tensor(arith.addf(x.handle, x.handle), x.type)


@triton.jit
def add_kernel(
    x_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    output = custom_op(x)
    tl.store(output_ptr + offsets, output, mask=mask)


def test_custom_ops():
    if os.environ.get('TRITON_EXT_ENABLED', '0') != '0':
        triton._C.libtriton.ir.extend_dialects_with('python/triton/plugins/libMLIRDialectPlugin.so')

    size = 8
    x = torch.zeros(size, device=DEVICE, dtype=torch.float32)
    output_triton = torch.empty_like(x)
    n_elements = output_triton.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    h = add_kernel[grid](x, output_triton, n_elements, BLOCK_SIZE=32)

    src = h.asm["source"]
    assert "arith.addf" in src
