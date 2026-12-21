# AutoDial interface changes

Compare Triton v3.9.0 (`b7ddcf86c0`) with `39deaa9441`. Paths are relative to the checkout. The scope is the CUDA pipeline and shared interfaces it uses. For native options see [pass options](pass-options.md).

## Current contracts and compatibility

| Source and symbol | Previous behavior → current contract | What to recheck |
| --- | --- | --- |
| `python/triton/runtime/jit.py` · `jit`, `JITFunction.__init__` and `python/triton/experimental/gluon/_runtime.py` · `jit` | No decorator override at baseline → `pipeline: dict[str, str] \| None = None` at decoration time (`8a2c397af7`). JITFunction copies the mapping into `_pipeline`. Launch and warmup reject the option with TypeError. | Redecorate to change sequences. All autotune configurations share the decorated mapping. |
| `python/triton/compiler/compiler.py` · `ASTSource.__init__`, `hash`, `compile` | Pipeline in backend options → `ASTSource.pipeline = fn._pipeline` (`39deaa9441`). Nonempty mappings enter the AST hash as sorted items. Only AST sources with overrides forward `pipeline=` to the backend. | Mapping order is immaterial. Pass order and script text change identity. Regenerate IR dumps and overrides. IR files use defaults. Preload uses the receiving JIT function. |
| `python/triton/_compile_warmup_pool.py` · `_make_dynamic_jit_callable` and worker deduplication | Positional reconstruction → additional `kwargs` after `args` carries nonempty pipelines. The function key now includes a frozenset of pipeline items (`39deaa9441`). | Warm up two variants of the same function and check they remain distinct. |
| `third_party/nvidia/backend/compiler.py` · `CUDABackend.get_default_pipeline(options=None, language=Language.TRITON)` | Fixed pass construction → export editable stage strings without running passes (`ae92c6a4c1`). Uses the same builders as default compilation and strips the outer `any(...)`. | Export for the actual language, target, launch options and instrumentation. |
| Same backend · `add_stages(stages, options, language, *, pipeline=None)` | Three arguments → optional keyword-only mapping bound into stage callbacks (`39deaa9441`). Missing keys use defaults. Empty strings skip the main sequence. | Keep required lowering, metadata and synchronization. The llir sequence ends before native LLVM optimization. |
| `knobs.runtime.add_stages_inspection_hook` · see `python/test/unit/plugins/custom_stages.py` | The hook API remains available. Examples switched from direct backend calls to wrapping the original `stages[key](src, metadata)` (`39deaa9441`). | Preserve bound options and pipeline. Include callback changes in the hook cache key. Use hooks for native LLVM, PTX or cubin replacement. |

## CUDA stage signatures

The upstream MLIR migration (`70bcaba748`, `ac70176e3c`) moved pass management and IR construction to upstream Python bindings. Stage builders introduced in `ae92c6a4c1` use PassManager.add with MLIR text. In `39deaa9441` each stage below gained a required pipeline argument after capability. Gluon and LLIR became static methods. LLIR also takes arch explicitly.

| Key | Frontend | CUDABackend method | Default builder |
| --- | --- | --- | --- |
| ttir | Triton | `make_ttir(mod, metadata, opt, capability, pipeline)` | `_build_ttir_pipeline` |
| ttgir | Triton | `make_ttgir(mod, metadata, opt, capability, pipeline)` | `_build_ttgir_pipeline` |
| gluon | Gluon | `gluon_to_ttgir(src, metadata, options, capability, pipeline)` | `_build_gluon_pipeline` |
| llir | Both | `make_llir(src, metadata, options, capability, pipeline, arch)` | `_build_llir_pipeline` |

Gluon's `gluon` key binds the compiled `ttgir` stage. The LLIR builder also receives the target architecture explicitly.

## Retired presets and migration

- `528b929005` removed launch-time `dials` and `named_layouts` in favor of native pipeline configuration. Replace `ttir-default-unroll-factor=2` by editing the existing `triton-loop-unroll{default-unroll-factor=2}` pass. Preserve explicit loop factors. Layout tracing and overrides have no pipeline equivalent.
- Retired `llvm-flags` and individual LLVM and ptxas dials are outside MLIR. Use `ptx_options` for supported assembler arguments. Check the final command for duplicate flags. Retrieve historical names with `git show 528b929005:docs/autodial/autodial.rst`. Revalidate outputs, generated code and timing before reusing results.
- `39deaa9441` removed the `options["pipeline"]` route and added `autodial-transform`. Supply the pipeline on the JIT decorator before constructing ASTSource. The draft names `triton.compile(pipeline=...)`, `triton.compiler.transform` and `triton-transform` are unsupported. Check named sequences with `entry-point`.
