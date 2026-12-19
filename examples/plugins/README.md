# Triton TTIR and TTGIR Out of Tree Plugin Passes

## Overview
For existing CUDA passes, use [AutoDial](../../docs/autodial/autodial.rst)
to change supported options or `pipeline` to edit the pass sequence.
Triton includes the AutoDial bindings in its native library. These options
require no external plugin.

Use a plugin to register new passes or dialects. Examples 2 and 3 show
how to insert a registered pass with a Python stage hook or a CUDA stage
string. Common uses include:

- Custom ops and lowering passes
- Custom optimization passes
- Instrumentation and analysis passes
- Specialized per kernel passes (e.g. kernel/model specific warp specialization)

## Building operations in Python

Rebuild native plugins against `TRITON_PLUGIN_API_VERSION` 3. Remove the
`ops` and `numOps` fields from `PluginInfo` initializers, along with any
`OpInfo` tables and `AddOpCallback` implementations. Keep native dialect
registration and lowering passes. Register them once before creating compiler
contexts with `ir.extend_dialects_with(path)` and
`passes.plugin.extend_with(path)` from `triton._C.libtriton` as needed.

Move operation construction into a Python builtin. The frontend supplies the
active insertion point and source location. For example, the sample plugin's
floating-point addition now uses the upstream arithmetic dialect directly.

```python
import triton.language as tl
from triton.language.core import builtin
from triton._C.mlir.dialects import arith

@builtin
def custom_op(x, _semantic=None):
    return tl.tensor(arith.addf(x.handle, x.handle), x.type)
```

For a plugin dialect, generate OpViews from its TableGen definitions with
`mlir-tblgen -gen-python-op-bindings -bind-dialect=<name>`. Use the bundled
MLIR Python runtime for those views. Where a constructor is unavailable,
`triton._C.mlir.ir.Operation.create` accepts the registered operation name,
operands, result types and attributes.

## Example 1: Developing a custom pass and running triton-opt to inspect the modified IR
``` bash
export TRITON_EXT_ENABLED=1;  make dev-install-llvm
TRITON_PLUGIN_PATHS=/home/triton/python/triton/plugins/libTritonPluginsTestLib.so triton-opt -tritongpu-plugin test/Plugins/test-plugin.mlir
```
``` MLIR
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:80"} {
  tt.func @foo() {
    tt.return
  }
}
```

After the out of tree pass runs, becomes:
``` MLIR
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:80"} {
  tt.func @bar() {
    tt.return
  }
}
```
Function "foo" is renamed to "bar" by the out of tree pass.

## Example 2: Inserting a new pass into the compiler pipeline
Let's take the following toy kernel example:
``` python
import torch
import os

import triton
import triton.language as tl
from triton._C.libtriton import ir, passes
from triton import knobs

DEVICE = triton.runtime.driver.active.get_active_torch_device()

@triton.jit
def kernel(BLOCK_SIZE: tl.constexpr):
    return

if __name__ == '__main__':

    size = 98432
    x = torch.rand(size, device=DEVICE)
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )

    h = kernel[grid](BLOCK_SIZE=1024)
    print(h.asm["ttgir"])
```

Running as is will produce the expected output of printing the TTGIR of the kernel:
``` bash
python test.py
```
``` MLIR
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    tt.return loc(#loc1)
  } loc(#loc)
} loc(#loc)
#loc = loc("/home/triton/test.py":13:0)
#loc1 = loc("/home/triton/test.py":14:4)
```

Setting the plugin path alone leaves the compiler pipeline unchanged.

``` bash
TRITON_PLUGIN_PATHS=/home/triton/python/triton/plugins/libTritonPluginsTestLib.so python test.py
```

``` MLIR
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    tt.return loc(#loc1)
  } loc(#loc)
} loc(#loc)
#loc = loc("/home/triton/test.py":13:0)
#loc1 = loc("/home/triton/test.py":14:4)
```

For this example, set `TRITON_PLUGIN_PATHS` to the path of a single plugin library.
Call `passes.plugin.extend_with(path)` once to register its passes, then use their
MLIR names with `pm.add()`. The sample pass accepts a warp count through
`pm.add("tritongpu-plugin{num-warps=8}")`.

``` python
import torch
import os
import hashlib
import pathlib

import triton
import triton.language as tl
from triton._C.libtriton import ir, passes
from triton._C.mlir.passmanager import PassManager
from triton.backends.compiler import enable_debug, source_diagnostics
from triton import knobs

DEVICE = triton.runtime.driver.active.get_active_torch_device()

@triton.jit
def kernel(BLOCK_SIZE: tl.constexpr):
    return

#These two methods must be implemented by the plugin
def get_key():
    return pathlib.Path(__file__).read_text()
def get_hash():
    return hashlib.sha256(get_key().encode('utf-8')).hexdigest()

def inspect_stages_hook(self=None, stages=None, options=None, language=None, capability=None):
    # If the hook is called with no arguments we assume were just after the key and hash and don't want to
    # actually execute the pipeline yet.
    # This no argument early return must be implemented.
    if all(arg is None for arg in (stages, options, language, capability)):
        return get_key(), get_hash()

    def make_ttir_wrapper(mod, metadata, opt, capability):
        mod = self.make_ttir(mod, metadata, opt, capability)
        pm = PassManager(context=mod.context)
        enable_debug(pm, mod.context)
        pm.add("tritongpu-plugin")
        ir.enable_reproducer(pm, mod, 'make_ttir_plugin')
        with source_diagnostics(mod.context):
            pm.run(mod.operation)
        return mod

    stages["ttir"] = lambda src, metadata: make_ttir_wrapper(src, metadata, options, capability)

    return get_key(), get_hash()

if __name__ == '__main__':

    size = 98432
    x = torch.rand(size, device=DEVICE)
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )

    h = kernel[grid](BLOCK_SIZE=1024)
    print(h.asm["ttgir"])

    if "TRITON_PLUGIN_PATHS" in os.environ:
        passes.plugin.extend_with(os.environ["TRITON_PLUGIN_PATHS"])
        knobs.runtime.add_stages_inspection_hook = inspect_stages_hook
    h = kernel[grid](BLOCK_SIZE=1024)
    print(h.asm["ttgir"])

    # Unset the hook to go back to the standard pipeline
    knobs.runtime.add_stages_inspection_hook = None
    h = kernel[grid](BLOCK_SIZE=1024)
    print(h.asm["ttgir"])
```

``` bash
TRITON_PLUGIN_PATHS=/home/triton/python/triton/plugins/libTritonPluginsTestLib.so python test.py
```

Shows the pass ran and modified the kernel name but only after the hook is set. Any kernels before the hook or after the hook is unset are left unchanged.

``` MLIR
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    tt.return loc(#loc1)
  } loc(#loc)
} loc(#loc)
#loc = loc("/home/triton/test.py":13:0)
#loc1 = loc("/home/triton/test.py":14:4)

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @foo() attributes {noinline = false} {
    tt.return loc(#loc1)
  } loc(#loc)
} loc(#loc)
#loc = loc("/home/triton/test.py":13:0)
#loc1 = loc("/home/triton/test.py":14:4)

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    tt.return loc(#loc1)
  } loc(#loc)
} loc(#loc)
#loc = loc("/home/triton/test.py":13:0)
#loc1 = loc("/home/triton/test.py":14:4)
```

The hook, as defined, in the example will insert the pass at the end of the make_ttir pipeline but it's placement in the Triton pipeline is arbitrary.
This functionality can be toggled on and off by just commenting out this line in kernel code (or setting to None):
knobs.runtime.add_stages_inspection_hook = inspect_stages_hook
without needing any core compiler changes or rebuilding Triton.

## Example 3: Inserting a plugin pass into a CUDA pipeline

Use the kernel and plugin from Example 2. Replace its main block with
the following code to insert the pass before loop unrolling. Export the
defaults with the same target and compiler options used for the launch.

```python
from triton.compiler import make_backend
from triton.runtime import driver

passes.plugin.extend_with(os.environ["TRITON_PLUGIN_PATHS"])
backend = make_backend(driver.active.get_current_target())
defaults = backend.get_default_pipeline()
ttir = defaults["ttir"].replace(
    "triton-loop-unroll", "tritongpu-plugin,triton-loop-unroll", 1
)


@triton.jit(pipeline={"ttir": ttir})
def custom_kernel(BLOCK_SIZE: tl.constexpr):
    return


h = custom_kernel[(1,)](BLOCK_SIZE=1024)
print(h.asm["ttir"])
```

To combine this plugin with a TTIR dial, export with the dial already
set, for example `backend.get_default_pipeline({"dials": {"combine-addptr": False}})`.
Edit the returned TTIR before decorating the kernel. Launch-time MLIR dials apply only to stages
the backend still builds. Leave `ttgir` out of the replacement dictionary
when using AutoDial layout tracing.

## Example 4: Editing complete CUDA stages outside the compiler

Save the exported sequences as JSON, edit them and load them for another
launch. Use the same target and options. Each supplied string replaces
the entire main MLIR pass sequence, including required conversions.

```python
import json
import pathlib

path = pathlib.Path("pipeline.json")
path.write_text(json.dumps(defaults, indent=2))
# Edit pipeline.json before loading it in the next launch.
pipeline = json.loads(path.read_text())
restored_kernel = triton.jit(pipeline=pipeline)(kernel.fn)
h = restored_kernel[(1,)](BLOCK_SIZE=1024)
```

For Python callbacks that need direct access to the module, use the
native stages hook in Example 2. It can also replace the PTX and cubin
stages. See the [CUDA pipeline reference](../../docs/autodial/autodial.rst).
