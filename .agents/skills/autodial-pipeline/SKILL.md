---
name: autodial-pipeline
description: Configure, inspect or benchmark AutoDial CUDA MLIR pipelines for Triton and Gluon kernels, including inline Transform scripts and migration of retired presets.
---

# Run an AutoDial experiment

Read the checkout's AGENTS.md and local overrides. Use the [pipeline reference](../../../docs/autodial/autodial.rst) for examples. Consult [pass options](../autodial-development/references/pass-options.md) when selecting a trial and [CUDA interfaces](../autodial-development/references/interface-changes.md) when migrating presets or hooks.

1. Identify the frontend, CUDA target, launch options and instrumentation. Use the checkout's .venv and active device for runtime measurements. For offline compilation, construct the backend for the requested target and report only compilation evidence.
2. Export `backend.get_default_pipeline(options)` with the same settings. For Gluon supply `language=Language.GLUON` from triton.backends.compiler. Select ttir or ttgir for Triton, gluon for Gluon, or llir for their shared MLIR lowering.
3. Edit the intended occurrence in the exported sequence. Check that the text changed and inspect the diff. Repeated passes and nested options make naive comma splitting unsafe. Keep conversions, synchronization, target checks and workarounds intact. Exclude architecture-specific tuning and numerical defaults.
4. Supply only changed stages to `@triton.jit(dials={"pipeline": ...})` or `@gluon.jit(dials={"pipeline": ...})`. Each value replaces the whole main sequence. Redecorate for each variant. Launch and warmup reject pipeline overrides. Autotune configurations share the decorator, so keep launch settings fixed for a controlled comparison.

For inline transforms, start with the reference's module-level CSE example. Check balanced script braces, the named sequence and its entry-point spelling without @. If a plugin or Python callback is needed, consult the [plugin examples](../../../examples/plugins/README.md). Wrap the existing stage to retain decorator changes and include callback identity in the hook cache key.

Compare against an unmodified kernel on identical inputs. Verify output before timing. Inspect the relevant compiled asm entries and distinguish cold compilation from warmed execution. Record revision, target, toolchain, options, pipeline diff and observed results. Run tutorial workloads from scratch space with MPLBACKEND=Agg. Report skipped or unsupported workloads separately.
