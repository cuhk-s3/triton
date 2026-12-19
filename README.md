
| **`Documentation`** | **`Nightly Wheels`** |
|-------------------- | -------------------- |
| [![Documentation](https://github.com/triton-lang/triton/actions/workflows/documentation.yml/badge.svg)](https://triton-lang.org/) | [![Wheels](https://github.com/triton-lang/triton/actions/workflows/wheels.yml/badge.svg)](https://github.com/triton-lang/triton/actions/workflows/wheels.yml) |

# Triton Conference 2026

![Triton Banner](https://github.com/user-attachments/assets/e35be818-ddd4-4cb2-81dd-461add31ab41)

Triton Developer Conference registration is open: https://tritonconference2026.splashthat.com/

Folks, please join us at the Triton Developer Conference on October 19th at the San Jose Convention Center, just before PTC at the same venue!  We are finalizing an agenda with keynotes, technical talks, lightning talks, and posters.

Registration and attendance are free.  Breakfast, lunch, as well as a happy hour organized by our Nvidia colleagues, are included!  Learn something new, share your experience, mingle with colleagues, and make new friends!

To allow us to prepare correctly, please register and reserve your spot at your earliest convenience: https://tritonconference2026.splashthat.com/  You will see more info, including a draft agenda there soon, as well.

For previous conference materials, see:
- [2025 Conference Materials](docs/meetups/dev_conference_2025.md)
- [2024 Conference Materials](docs/meetups/dev_conference_2024.md)
- [2023 Conference Materials](docs/meetups/dev-meetup-2023.md)

# Triton

This is the development repository of Triton, a language and compiler for writing highly efficient custom Deep-Learning primitives. The aim of Triton is to provide an open-source environment to write fast code at higher productivity than CUDA, but also with higher flexibility than other existing DSLs.

The foundations of this project are described in the following MAPL2019 publication: [Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations](http://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf). Please consider citing this work if you use Triton!

The [official documentation](https://triton-lang.org) contains installation instructions and tutorials.  See also these third-party [Triton puzzles](https://github.com/srush/Triton-Puzzles), which can all be run using the Triton interpreter -- no GPU required.

# Quick Installation

You can install the latest stable release of Triton from pip:

```shell
pip install triton
```

Binary wheels are available for CPython 3.10-3.14.

# Install from source

Set `LLVM_SYSPATH` to an SDK with MLIR Python binding sources before running
these commands. See [Building with a custom LLVM](#building-with-a-custom-llvm).

```shell
git clone https://github.com/triton-lang/triton.git
cd triton

pip install -r python/requirements.txt # build-time dependencies
pip install -e .
```

Or with a virtualenv:

```shell
git clone https://github.com/triton-lang/triton.git
cd triton

python -m venv .venv --prompt triton
source .venv/bin/activate

pip install -r python/requirements.txt # build-time dependencies
pip install -e .
```

# Building with a custom LLVM

The Triton Python extension requires LLVM with `MLIR_ENABLE_BINDINGS_PYTHON=ON`.
The pinned prebuilt LLVM archive lacks the Python binding sources. Set
`LLVM_SYSPATH` to a matching local SDK or build LLVM as described below.
For a component-based SDK installation, include `mlir-python-sources`.

Triton builds MLIR's Python core into `libtriton` so that both APIs share the same
MLIR runtime. Use `from triton._C.mlir.ir import Context` for compiler contexts.
The Python frontend constructs IR with these bindings. CMake runs
`mlir-tblgen` on the dialect definitions to generate Python builders, OpViews and enums
alongside the MLIR package. Rebuild after changing the TableGen definitions.

### Migrating compiler extensions

Use the bundled bindings so the frontend, pass manager and target backend share
the same context. The private IR object bindings have been removed.

| Previous interface | Bundled MLIR Python interface |
| --- | --- |
| `libtriton.ir.context()` | `triton._C.mlir.ir.Context()` |
| `ir.builder` and `gluon_ir.GluonOpBuilder` | `Location`, `InsertionPoint` and dialect functions |
| `ir.module` and `ir.parse_mlir_module(path, ctx)` | `Module.create()` and `Module.parseFile(str(path), ctx)` |
| `module.str_nodebug()` | `module.operation.get_asm()` |
| `module.walk(callback)` | `module.operation.walk(callback)` with a `WalkResult` return value |
| Operation accessors | `op.name`, `op.operands`, `op.results`, `op.regions` and `op.attributes` |
| Native builder extension callbacks | [Plugin API v3 and Python builtins](examples/plugins/README.md#building-operations-in-python) |

Import dialects from `triton._C.mlir.dialects`. Use `tt_ops` for Triton,
`ttg_ops` for TritonGPU, `ttng_ops` for TritonNvidiaGPU and `gluon_ops` for
Gluon. Prefer the generated functions, such as `arith.addf(x, y)` and
`scf.if_(result_types, condition)`. They return an OpView for zero results,
an OpResult for one result, or an OpResultList for multiple results. For
operations with regions, use the returned view or the results' `owner` to
access the regions.

During a JIT builtin call, the frontend has already established the
context, location and insertion point. Outside compilation, enter those scopes
explicitly. Use `Type.parse` and `Attribute.parse` for dialect-specific forms
without Python factories. Use `Operation.create` when a generated constructor
cannot express the required operands or results.

Builtins can read compilation options from `_semantic.options` and backend
callbacks from `_semantic.codegen_fns`. Pass the options to
`dtype.to_ir(_semantic.options)` for target-specific type checks. Layout and
cache policy attributes use `_to_ir()`. To emit into a nested block, use
`with ir.InsertionPoint(block):`. The enclosing insertion point and location
are restored when their respective MLIR scopes exit.

### Registering dialects and running passes

The bundled MLIR bindings support dialect registration and textual pass
pipelines. For example, to optimize TTIR in place:

```python
from triton._C.libtriton import ir, nvidia
from triton._C.mlir.ir import Context, DialectRegistry, Module
from triton._C.mlir.passmanager import PassManager

with Context() as ctx:
    registry = DialectRegistry()
    ir.register_dialects(registry)
    nvidia.register_dialects(registry)
    ctx.append_dialect_registry(registry)
    ctx.load_all_available_dialects()
    module = Module.parseFile("kernel.ttir", ctx)
    pm = PassManager(context=ctx)
    pm.add("canonicalize,triton-combine,cse")
    pm.run(module.operation)
```

The compiler calls `backend.load_dialects(ctx)` before building or parsing IR.
Backend implementations can register the core and target dialects together
using `load_dialects(ctx, ir, nvidia)` from `triton.backends.compiler`, which
performs the registry and loading steps above. Instrumentation can use the
same helper to load additional dialects into an existing context.

`module.operation` borrows the existing module. Keep the context alive while
using the manager. Compiler stages use the same `pm.run()` call. To keep
Triton's IR dumps, stage reproducers and source diagnostics in a custom stage,
configure the manager before adding passes and enable the reproducer once
the pipeline is complete.

```python
from triton.backends.compiler import enable_debug, source_diagnostics

pm = PassManager(context=ctx)
enable_debug(pm, ctx)
pm.add("canonicalize,triton-combine,cse")
ir.enable_reproducer(pm, module, "make_ttir")
with source_diagnostics(ctx):
    pm.run(module.operation)
```

Use the registered MLIR pass names in `pm.add()`. For example, replace
`nvidia.passes.ttnvgpuir.add_proxy_fence_insertion(pm, capability)` with
`pm.add(f"triton-nvidia-gpu-proxy-fence-insertion{{compute-capability={capability}}}")`.
Use `pm.add("llvm.func(canonicalize-llvm-ir)")` for a pass nested under an
LLVM function. Print `str(pm)` to inspect the complete pipeline and its options.

LLVM does not have a stable API, so the Triton build will not work at an
arbitrary LLVM version.

For convenience, use the following command to build LLVM and install Triton with the custom LLVM:

```shell
make dev-install-llvm
```

<details>
<summary>
Alternatively, follow these steps to build LLVM from source manually.
</summary>

1. Find the version of LLVM that Triton builds against. Check the `llvm_hash`
field in `cmake/llvm-info.json` to see the current version. For example, if it
says:
       "llvm_hash": "49af6502c6dcb4a7f7520178bd14df396f78240c"

   This means that the version of Triton you have builds against
   [LLVM](https://github.com/llvm/llvm-project) 49af6502.

2. `git checkout` LLVM at this revision.  Optionally, make additional
   modifications to LLVM.

3. [Build LLVM](https://llvm.org/docs/CMake.html).  For example, you might run:

       $ cd $HOME/llvm-project  # your clone of LLVM.
       $ mkdir build
       $ cd build
       $ python -m pip install nanobind==2.10.2 PyYAML typing_extensions
       $ cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON ../llvm -DLLVM_ENABLE_PROJECTS="mlir;llvm;lld;clang" -DLLVM_TARGETS_TO_BUILD="host;NVPTX;AMDGPU" -DMLIR_ENABLE_BINDINGS_PYTHON=ON -DMLIR_PYTHON_STUBGEN_ENABLED=OFF
       $ ninja

4. Grab a snack, this will take a while.

5. Build Triton as above, but set the following environment variables:

       # Modify as appropriate to point to your LLVM build.
       $ export LLVM_BUILD_DIR=$HOME/llvm-project/build

       $ cd <triton install>
       $ LLVM_INCLUDE_DIRS=$LLVM_BUILD_DIR/include \
         LLVM_LIBRARY_DIR=$LLVM_BUILD_DIR/lib \
         LLVM_SYSPATH=$LLVM_BUILD_DIR \
         pip install -e .

</details>

# Tips for building

- Set `TRITON_BUILD_WITH_CLANG_LLD=true` as an environment variable to use clang
  and lld.  lld in particular results in faster builds.

- Set `TRITON_BUILD_WITH_CCACHE=true` to build with ccache.

- Set `TRITON_HOME=/some/path` to change the location of the `.triton`
  directory where Triton's cache is located and downloads are stored
  during the build. By default, this is the user's home directory. It
  can be changed anytime.

- If you're running out of memory when building Triton, specify the `MAX_JOBS`
  environment variable (to the `pip install -e .` command) to limit the
  number of jobs.

- Pass `--no-build-isolation` to `pip install` to make nop builds faster.
  Without this, every invocation of `pip install` uses a different symlink to
  cmake, and this forces ninja to rebuild most of the `.a` files.

- The build system creates a `compile_commands.json` file under the Triton repo
  directory. This file is used by VSCode IntelliSense and clangd to provide
  code completion and other features for C++ code.

  If IntelliSense does not work, you can try the following steps:

    - Do a local build. Run command `pip install -e .`.
    - Get the full path to the `compile_commands.json` file produced by the build:
      `find ./build -name 'compile_commands.json' | xargs readlink -f`.
      You might get a full path similar to `/Users/{username}/triton/build/cmake.macosx-11.1-arm64-cpython-3.12/compile_commands.json`.
    - In VSCode, install the
      [C/C++
      extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode.cpptools),
      then open the command palette (`Shift + Command + P` on Mac, or `Shift +
      Ctrl + P` on Windows/Linux) and open `C/C++: Edit Configurations (UI)`.
    - Open "Advanced Settings" and paste the full path to
      `compile_commands.json` into the "Compile Commands" textbox.

# Running tests

There currently isn't a turnkey way to run all the Triton tests, but you can
follow the following recipe:

```shell
# One-time setup.  Note this will reinstall local Triton because torch
# overwrites it with the public version.
$ make dev-install

# To run all tests (requires a GPU)
$ make test

# Or, to run tests without a gpu
$ make test-nogpu
```

# Tips for hacking

For detailed instructions on how to debug Triton's frontend, please refer to this [tutorial](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html). The following includes additional tips for hacking on Triton's backend.

**Configuration knobs**

See [`python/triton/knobs.py`](python/triton/knobs.py) for the full list of configuration knobs. You can set those knobs directly in python or use environment variables to control them. Below are some of the environment variables you can specify (see `knobs.py` for the full list):

- `MLIR_ENABLE_DUMP=1` dumps the IR before every MLIR pass Triton runs, for all
   kernels. Use `MLIR_ENABLE_DUMP=kernelName` to dump for a specific kernel only.
  - Triton cache can interfere with the dump. In cases where `MLIR_ENABLE_DUMP=1` does not work, try cleaning your triton cache: `rm -r ~/.triton/cache/*`.
- `MLIR_DUMP_PATH` specifies where `MLIR_ENABLE_DUMP` will dump to. If unset will dump to stderr.
- `LLVM_IR_ENABLE_DUMP=1` dumps the IR before every pass run over the LLVM IR.
- `TRITON_REPRODUCER_PATH=<reproducer_path>` will generate an MLIR reproducer file
  at `<reproducer_path>` before each MLIR compiler stage. If any of the stages fail,
  `<reproducer_path>` will be a local MLIR reproducer captured right before the failing pass.
- `TRITON_INTERPRET=1` uses the Triton interpreter instead of running on the
  GPU.  You can insert Python breakpoints in your kernel code!
- `TRITON_ENABLE_LLVM_DEBUG=1` passes `-debug` to LLVM, printing a lot of
  debugging information to stdout.  If this is too noisy, run with just
  `TRITON_LLVM_DEBUG_ONLY` instead to limit the output.
  - An alternative way to reduce output noisiness is running with
  `LLVM_IR_ENABLE_DUMP=1`, extract the IR before the LLVM pass of interest, and
  then run LLVM's `opt` standalone, perhaps passing `-debug-only=foo` on the
  command line.

- `TRITON_LLVM_DEBUG_ONLY=<comma-separated>` is the equivalent of LLVM's
  `-debug-only` command-line option. This limits the LLVM debug output to
  specific pass or component names (which are specified using `#define
  DEBUG_TYPE` throughout LLVM and Triton) in order to allow the debug output to
  be less noisy. `TRITON_LLVM_DEBUG_ONLY` allows for one or more comma
  separated values to be specified (eg
  `TRITON_LLVM_DEBUG_ONLY="tritongpu-remove-layout-conversions"` or
  `TRITON_LLVM_DEBUG_ONLY="tritongpu-remove-layout-conversions,regalloc"`).
- `TRITON_ENABLE_ASAN=1` invokes the LLVM address sanitizer for
  memory leak and out of bounds access detection. Currently only supported on the AMD
  backend. This must be run using the ASAN libraries documented [here](https://rocm.docs.amd.com/projects/llvm-project/en/latest/conceptual/using-gpu-sanitizer.html).
  - When enabling the address sanitizer it is recommended to disable various memory caching strategies
  both within the ROCm stack and PyTorch. This will give the address sanitizer the best chance at finding the
  memory fault where it originates. See this [test](https://github.com/triton-lang/triton/blob/main/third_party/amd/python/test/test_address_sanitizer.py) for more details.

- `USE_IR_LOC={ttir,ttgir}` reparses the IR such that the location information
  will be the line number of the IR file with that particular extension,
  instead of line number of the python file. This can provide a direct mapping
  from the IR to llir/ptx. When used with performance tools, it can provide a
  breakdown on IR instructions.
- `TRITON_PRINT_AUTOTUNING=1` prints out the best autotuning config and total time
  spent for each kernel after autotuning is complete.
- `DISABLE_LLVM_OPT` will disable llvm optimizations for make_llir and make_ptx
  if its value is true when parsing as Bool. Otherwise, it will be parsed as a list
  of flags to disable llvm optimizations. One usage case is
  `DISABLE_LLVM_OPT="disable-lsr"`
  Loop strength reduction is known to cause up to 10% performance changes for
  certain kernels with register pressure.
- `TRITON_ALWAYS_COMPILE=1` forces to compile kernels regardless of cache hit.
- `MLIR_ENABLE_TIMING` dumps the timing information for each MLIR pass.
- `LLVM_ENABLE_TIMING` dumps the timing information for each LLVM pass.
- `TRITON_DEFAULT_FP_FUSION` overrides the default behavior of disabling fp fusion (mul+add->fma).
- `TRITON_FORCE_DISABLE_FP_FUSION=1` disables implicit fp fusion even when a kernel
  requests `enable_fp_fusion=True`. Explicit fused operations such as `tl.fma` are unchanged.
- `MLIR_ENABLE_DIAGNOSTICS=<comma-separated>` controls diagnostic emission in MLIR.
  Options are: `warnings`, `remarks`, `stacktraces`, `operations`.
  Use comma-separated values to customize output. For example,
  `MLIR_ENABLE_DIAGNOSTICS=remarks,operations` enables remarks and IR operations,
  while `MLIR_ENABLE_DIAGNOSTICS=warnings,stacktraces` enables warnings with
  stacktraces. By default, only errors are shown. Setting `warnings` includes
  errors and warnings; `remarks` includes errors, warnings, and remarks.
- `MLIR_ENABLE_REMARK` is deprecated. Please use `MLIR_ENABLE_DIAGNOSTICS=remarks`.
- `TRITON_KERNEL_DUMP` enables the dumping of the IR from each compilation stage and the final ptx/amdgcn.
- `TRITON_DUMP_DIR` specifies the directory to save the dumped IR and ptx/amdgcn when `TRITON_KERNEL_DUMP` is set to 1.
- `TRITON_KERNEL_OVERRIDE` enables the override of the compiled kernel with a user-specified IR/ptx/amdgcn at the beginning of each compilation stage.
- `TRITON_OVERRIDE_DIR` specifies the directory from which to load the IR/ptx/amdgcn files when `TRITON_KERNEL_OVERRIDE` is set to 1.
- `TRITON_F32_DEFAULT` sets the default input precision of `tl.dot` when using 32-bit floats, which can be either `ieee`, `tf32`, or `tf32x3`.
- `TRITON_FRONT_END_DEBUGGING=1` disables exception wrapping when an error occurs in the compiler frontend, allowing the full stack trace to be seen.
- `TRITON_DISABLE_LINE_INFO=1` removes all line information from the module.
- `PTXAS_OPTIONS` passes additional command-line options to the PTX assembler `ptxas` (only on NVIDIA).
- `LLVM_EXTRACT_DI_LOCAL_VARIABLES` emit full debug info, allowing for eval of values in gpu debuggers (ie cuda-gdb, rocm-gdb etc)
- `TRITON_DEFAULT_BACKEND=<backend>` optionally sets the default backend used by Triton when
  constructing the active driver (i.e., `triton.runtime.driver.active`).

> [!NOTE]
> Some of these environment variables don't have a knob in `knobs.py`-- those are only relevant to the C++ layer(s), hence they don't exist in the python layer.

**Kernel Override Steps**

```bash
export TRITON_ALWAYS_COMPILE=1
export TRITON_KERNEL_DUMP=1
export TRITON_DUMP_DIR=<dump_dir>
export TRITON_KERNEL_OVERRIDE=1
export TRITON_OVERRIDE_DIR=<override_dir>
# Step 1: Run the kernel once to dump kernel's IRs and ptx/amdgcn in $TRITON_DUMP_DIR
# Step 2: Copy $TRITON_DUMP_DIR/<kernel_hash> to $TRITON_OVERRIDE_DIR
# Step 3: Delete the stages that you do not want to override and modify the stage you do want to override
# Step 4: Run the kernel again to see the overridden result
```

**Compiler Pipeline Inspection Steps**
To introspect the pipeline `add_stages`, before running your kernels, simply set
the add_stages_inspection_hook like so:

```python
def inspect_stages(_self, stages, options, language, capability):
    # inspect or modify add_stages here
triton.knobs.runtime.add_stages_inspection_hook = inspect_stages
```
Examples of how to use this for out of tree plugin passes is [here](examples/plugins/README.md)
# Changelog

Version 2.0 is out! New features include:

- Many, many bug fixes
- Performance improvements
- Backend rewritten to use MLIR
- Support for kernels that contain back-to-back matmuls (e.g., flash attention)

# Contributing

Community contributions are more than welcome, whether it be to fix bugs or to add new features at [github](https://github.com/triton-lang/triton/). For more detailed instructions, please visit our [contributor's guide](CONTRIBUTING.md).

# Compatibility

Supported Platforms:

- Linux

Supported Hardware:

- NVIDIA GPUs (Compute Capability 8.0+)
- AMD GPUs (ROCm 6.2+)
- Under development: CPUs

# Development Container (Dev Container)

**Dev Containers** for the Triton project are available from
the [triton-dev-containers repository](https://github.com/redhat-et/triton-dev-containers).

### Key Benefits:
- **Consistency**: All developers can work with the same development
  environment, ensuring uniform behavior across different systems.
- **Isolation**: The container prevents potential conflicts with software
  installed on your local machine.
- **Portability**: Easily share the development environment with team members,
  minimizing onboarding time and setup issues.

### How to Use the Dev Container:

For detailed instructions on how to use the dev containers, please see
the [dev container user guide](https://github.com/redhat-et/triton-dev-containers/blob/main/.devcontainer/devcontainer.md).
