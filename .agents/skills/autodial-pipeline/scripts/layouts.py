"""Run layout preference examples with the checkout's Python on CUDA."""

import torch
import triton
import triton.language as tl
from triton.compiler import make_backend
from triton.runtime import driver


def script(body, aliases="", **matches):
    matchers = "".join(f"""
    transform.named_sequence @{name}(%op: !transform.any_op {{transform.readonly}})
        -> !transform.any_op {{
      transform.match.operation_name %op ["{op}"] : !transform.any_op
      transform.yield %op : !transform.any_op
    }}
    """ for name, op in matches.items())
    handles = "".join(f"""
      %{name} = transform.collect_matching @{name} in %root
          : (!transform.any_op) -> !transform.any_op
    """ for name in matches)
    return f"""autodial-transform{{script={{
    {aliases}
    module attributes {{transform.with_named_sequence}} {{
      {matchers}
      transform.named_sequence @__transform_main(%root: !transform.any_op {{transform.readonly}}) {{
        {handles}
        {body}
        transform.yield
      }}
    }}
    }}}}"""


def assign_layout(layouts, **targets):
    body = "".join(f"""
      %preferred_{name} = transform.param.constant #{layout} -> !transform.any_param
      transform.annotate %{name} "ttg.autodial_layout" = %preferred_{name}
          : !transform.any_op, !transform.any_param
    """ for name, (_, layout) in targets.items())
    return script(body, layouts, **{name: op for name, (op, _) in targets.items()})


transpose = assign_layout(
    """
    #read = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
    #write = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 4], order = [0, 1]}>
""", load=("tt.load", "read"), store=("tt.store", "write"))

# One handle selects both loads.
propagate = assign_layout(
    """
    #vec = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
""", addresses=("tt.addptr", "vec"), loads=("tt.load", "vec"), add=("arith.addf", "vec"), store=("tt.store", "vec"))

blocked_dot = assign_layout(
    """
    #tile = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
""", dot=("tt.dot", "tile"))

mma_dot = assign_layout(
    """
    #tile = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
""", dot=("tt.dot", "tile"))


def variant(kernel, rewrite, before_mma=None, *, target=None):
    target = target or driver.active.get_current_target()
    stage = make_backend(target).get_default_pipeline({"num_warps": 4})["ttgir"]
    if stage.count("tritongpu-coalesce,") != 1:
        raise ValueError("Expected the uninstrumented CUDA default pipeline")
    # Initial dot encoding is chosen during conversion from TTIR.
    if kernel is dot_tile:
        stage = rewrite + "," + stage
    else:
        stage = stage.replace("tritongpu-coalesce,", rewrite + ",tritongpu-coalesce,")
    if before_mma:
        anchor = "tritongpu-accelerate-matmul,"
        if stage.count(anchor) != 1:
            raise ValueError("Missing MMA acceleration pass")
        stage = stage.replace(anchor, before_mma + "," + anchor)
    return triton.jit(dials={"pipeline": {"ttgir": stage}})(kernel.fn)


@triton.jit
def transpose_tile(x, out):
    i = tl.arange(0, 64)[:, None]
    j = tl.arange(0, 64)[None, :]
    tl.store(out + j * 64 + i, tl.load(x + i * 64 + j))


@triton.jit
def add_tile(x, y, out):
    i = tl.arange(0, 1024)
    tl.store(out + i, tl.load(x + i) + tl.load(y + i))


@triton.jit
def dot_tile(x, y, out):
    i = tl.arange(0, 64)[:, None]
    j = tl.arange(0, 64)[None, :]
    tl.store(out + i * 64 + j, tl.dot(tl.load(x + i * 64 + j), tl.load(y + i * 64 + j)))


if __name__ == "__main__":
    x = torch.randn((64, 64), device="cuda")
    out = torch.empty_like(x)
    variant(transpose_tile, transpose)[(1, )](x, out)
    print("Transpose", out[0, :4])
    v = x.flatten()[:1024]
    result = torch.empty_like(v)
    variant(add_tile, propagate)[(1, )](v, v.clone(), result)
    print("Addition", result[:4])
    a = x.half()
    arch = driver.active.get_current_target().arch
    preferred = mma_dot if 80 <= arch < 90 or 120 <= arch < 130 else None
    variant(dot_tile, blocked_dot, preferred)[(1, )](a, a, out)
    print("Matmul", out[0, :4])
