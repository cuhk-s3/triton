# Triton TTIR and TTGIR Out of Tree Plugin Passes

## Overview
Triton’s existing pass pipelines are assembled in the various extended compiler.py files that live in Triton’s backends. Currently when we want to insert
passes either for downstream optimizations, custom ops, or instrumentation it is required for the compiler.py file itself to be modified and all of Triton to be
recompiled.

In order to allow for more downstream configurability we have implemented a custom MLIR level (TTIR and TTGIR) pass plugin and configuration system that allows for either
overriding the compiler.py pipeline entirely or inserting passes and custom ops through a compiler pipeline hook. Example use cases include:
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

## Example 3: Inserting a new pass into the compiler pipeline at an arbitrary point.

Example 2 adds a pass at the end of the TTIR stage. To insert it immediately
after loop unrolling in the CUDA pipeline, replace the hook in Example 2 with
the following code.

```python
def inspect_stages_hook(self=None, stages=None, options=None, language=None, capability=None):
    if all(arg is None for arg in (stages, options, language, capability)):
        return get_key(), get_hash()
    import importlib.util, inspect, sys, textwrap
    module_name = 'dynamic_module'
    spec = importlib.util.spec_from_loader(module_name, loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    stage_src = textwrap.dedent(inspect.getsource(self.make_ttir))
    stage_src = ('from triton._C.libtriton import ir\n'
                 'from triton._C.mlir.passmanager import PassManager\n'
                 'from triton.backends.compiler import enable_debug, source_diagnostics\n' + stage_src)
    stage_src = stage_src.replace("triton-loop-unroll", "triton-loop-unroll,tritongpu-plugin", 1)
    exec(stage_src, module.__dict__)
    make_lambda = lambda f: lambda src, metadata: f(src, metadata, options, capability)
    stages["ttir"] = make_lambda(module.make_ttir)
    return get_key(), get_hash()
```
Use `print(pm)` before `pm.run(mod.operation)` to inspect the registered pass names and options.

## Example 4: Fully customizing the compiler pipeline with pass and op insertions at arbitrary locations

The first kernel saves the CUDA stages to `compiler_override.py`. The example
inserts `tritongpu-plugin` before `triton-loop-unroll` in that file and runs the
second kernel with the modified stages.

``` python
import torch
import os
import hashlib
import pathlib
import sys

import triton
import triton.language as tl
from triton._C.libtriton import ir, passes
from triton import knobs
import inspect
from importlib.util import module_from_spec, spec_from_file_location

from triton.backends.compiler import Language

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def kernel1(BLOCK_SIZE: tl.constexpr):
    return
@triton.jit
def kernel2(BLOCK_SIZE: tl.constexpr):
    return

def get_key():
    return pathlib.Path(__file__).read_text()
def get_hash():
    return hashlib.sha256(get_key().encode('utf-8')).hexdigest()

def dump_stages_hook(self=None, stages=None, options=None, language=None, capability=None):
    if all(arg is None for arg in (stages, options, language, capability)):
        return get_key(), get_hash()
    source_code = "# This is generated from Triton compiler.py"
    source_code = (
        source_code
        + "\n"
        + "from triton._C.libtriton import ir\n"
        + "from triton._C.mlir.passmanager import PassManager\n"
        + "from triton.backends.compiler import enable_debug, source_diagnostics\n"
        + "from triton._instrumentation import is_enabled"
    )
    source_code = source_code + "\n" + "class GPUOverrideBackend:"
    source_code = source_code + "\n" + inspect.getsource(self.make_ttir)
    source_code = source_code + "\n" + inspect.getsource(self.make_ttgir)

    with open("compiler_override.py", "w") as file:
        file.write(source_code)
    return get_key(), get_hash()
def override_stages(self=None, stages=None, options=None, language=None, capability=None):
    if all(arg is None for arg in (stages, options, language, capability)):
        return get_key(), get_hash()
    if language != Language.TRITON:
        return
    full_name = "compiler_override.py"

    print(f"\nOverriding compile pass stages with file {full_name}")
    module_name = "triton_override_compiler_stages"
    spec = (
        spec_from_file_location(module_name, full_name)
        if os.path.isfile(full_name)
        else None
    )
    if not spec:
        return

    module = module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "GPUOverrideBackend"):
        return
    module = getattr(module, "GPUOverrideBackend")

    has_func = lambda mod, name: hasattr(mod, name) and callable(getattr(mod, name))
    make_lambda = lambda f: lambda src, metadata: f(src, metadata, options, capability)
    if has_func(module, "make_ttir"):
        stages["ttir"] = make_lambda(module.make_ttir)
    if has_func(module, "make_ttgir"):
        stages["ttgir"] = make_lambda(module.make_ttgir)
    return get_key(), get_hash()

if __name__ == '__main__':

    size = 98432
    x = torch.rand(size, device=DEVICE)
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )

    knobs.runtime.add_stages_inspection_hook = dump_stages_hook
    h = kernel1[grid](BLOCK_SIZE=1024)
    filename = "compiler_override.py"

    with open(filename, "r") as infile:
        source = infile.read()

    with open(filename, "w") as outfile:
        outfile.write(source.replace("triton-loop-unroll", "tritongpu-plugin,triton-loop-unroll", 1))
    if "TRITON_PLUGIN_PATHS" in os.environ:
        passes.plugin.extend_with(os.environ["TRITON_PLUGIN_PATHS"])
        knobs.runtime.add_stages_inspection_hook = override_stages
    h = kernel2[grid](BLOCK_SIZE=1024)
    print(h.asm["ttgir"])
```
