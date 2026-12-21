# AutoDial CUDA interfaces

Use `@triton.jit(dials=...)` or `@gluon.jit(dials=...)`. The decorator copies
the settings. All autotune configurations share them. To compare variants,
decorate the same Python function separately for each configuration.

See the [usage guide](../../../../docs/autodial/autodial.rst) for examples
and [pass options](pass-options.md) for controls inside MLIR sequences.

## Compiler settings

All entries are optional and explored manually. Suggested trials are starting
points. Check the generated code and numerical results before timing.

| Dial | Type and default | Stage and source | Accepted values and suggested trial | Numerical impact |
| --- | --- | --- | --- | --- |
| `pipeline` | `dict[str, str]`, `{}` | MLIR · `CUDABackend.add_stages` | Map supported stages to pass sequences. Start with exported defaults. | Depends on passes and scripts |
| `disable_llvm_opt` | `bool` or `str`, `False` | LLVM IR and PTX · `get_llvm_flags`, `make_llir`, `make_ptx` | `True` disables optimization. A comma-separated string enables LLVM boolean flags. Try `"disable-lsr"`. | Depends on transformations |
| `sched4reg` | `bool`, `False` | PTX · `make_ptx` | Try `True` for register-pressure scheduling. | Scheduling only |
| `disable_ptxas_opt` | `bool`, `False` | CUBIN · `make_cubin` | Try `True` for optimization level zero. | Depends on transformations |
| `ptx_options` | `str`, `""` | CUBIN · `make_cubin` | Space-separated assembler arguments. Try `"--warn-on-spills"`. Check the final command for duplicate flags. | Depends on arguments |

## MLIR stages

`CUDABackend.get_default_pipeline(options, language)` exports pass sequences
using the same builders as compilation. Match the target, frontend, launch
options and instrumentation. Omit a stage to keep its default. An empty
string skips its main sequence. Preserve required conversions and synchronization.

| Pipeline key | Frontend | Stage method | Default builder |
| --- | --- | --- | --- |
| `ttir` | Triton | `make_ttir` | `_build_ttir_pipeline` |
| `ttgir` | Triton | `make_ttgir` | `_build_ttgir_pipeline` |
| `gluon` | Gluon | `gluon_to_ttgir` | `_build_gluon_pipeline` |
| `llir` | Both | `make_llir` | `_build_llir_pipeline` |

The `gluon` sequence runs in the compiled `ttgir` stage. The `llir` sequence
ends before native LLVM optimization. For `knobs.runtime.add_stages_inspection_hook`,
wrap the original `stages[key](src, metadata)` to preserve bound settings.
Include callback changes in the hook cache key.

Migrate experimental `transform.triton.replace` and `transform.triton.assign_layout`
scripts to native `transform.annotate` with `ttg.autodial_layout`. The persistent
preference takes effect at compatible native decisions. Keep Coalesce and
layout cleanup in the pipeline. Recheck transpose, addition and matmul,
including incompatible preferences and repeated layout propagation.
Layout decisions now read the attribute before inferring an encoding.
Gluon uses ordinary seeds and layout propagation can insert legal conversions.
Incompatible MMA and shared memory assignments now fail instead of falling
back. Recheck scripts that relied on automatic fallback. Unannotated
pipelines retain their defaults.

## Compilation and cache identity

- AST compilation passes the decorated function's `_dials` to `add_stages`. IR file inputs use defaults.
- `JITCallable.cache_key` includes nonempty dials as sorted JSON. Changing dictionary order preserves identity. Changing pass order, script text or assembler arguments changes it.
- Preload uses the receiving function's settings. Warmup workers reconstruct dynamically defined functions with their dials. Check that equivalent variants share cache entries and distinct variants remain separate.
- CUDA takes optimization settings from the decorator. `DISABLE_LLVM_OPT` and `DISABLE_PTXAS_OPT` can still invalidate the upstream cache. `PTXAS_OPTIONS` has no effect. HIP retains its own LLVM environment handling.

## Migrating existing configurations

| Previous configuration | Current equivalent |
| --- | --- |
| Decorator `pipeline=` or `options["pipeline"]` | `dials={"pipeline": stages}` on the JIT decorator |
| Launch-time `dials`, `ptx_options` or `sched4reg` | Move supported settings into the decorator. Remove them from launch, warmup and autotune options. |
| `DISABLE_LLVM_OPT` or `DISABLE_PTXAS_OPT` | Use `disable_llvm_opt` or `disable_ptxas_opt` with Python booleans. LLVM also accepts a flag list as a string. |
| `PTXAS_OPTIONS` or individual assembler flags | Use `ptx_options` for supported assembler arguments. |
| `llvm-flags` | Use `disable_llvm_opt` for supported boolean flags. |
| `ttir-default-unroll-factor=2` | Edit the existing `triton-loop-unroll{default-unroll-factor=2}` pass. Preserve explicit loop factors. |
| `named_layouts` and layout tracing | No pipeline equivalent. |

Regenerate exported stages for the intended target. Recheck outputs, generated
code and timing before reusing results from an older preset.
