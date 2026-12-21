---
name: autodial-development
description: Implement or review AutoDial compiler changes in Triton, including CUDA stage construction, native MLIR pass options, Transform interpretation and pipeline cache identity.
---

# Maintain AutoDial

Read AGENTS.md and local overrides. Check the [interface changes and migration notes](references/interface-changes.md) against the checkout. Preserve target-specific optimizations, resource limits, workarounds and numerical policies. Leave uncertain candidates for review. Avoid duplicating autotune fields or reviving retired dials and layout registries.

## Trace a change

- For decorator changes, follow JITFunction._dials in python/triton/runtime/jit.py and the Gluon decorator through JITCallable.cache_key, ASTSource.hash and compile in python/triton/compiler/compiler.py. Preserve mapping copies, dictionary-order independence and sensitivity to pass order and script text. Check preload, worker reconstruction and deduplication in python/triton/_compile_warmup_pool.py. IR file inputs use defaults. Add CUDA controls only to decorator dials. Keep validation in the backend.
- For CUDA stage changes, compare get_default_pipeline and add_stages in third_party/nvidia/backend/compiler.py. Share the relevant _build_*_pipeline builder between export and default execution. Preserve setup, instrumentation and metadata outside the replaced pass sequence. Distinguish a missing stage from an explicitly empty sequence.
- For a general pass option, declare its type and existing default in the owning dialect's Transforms/Passes.td. Consume the generated field in the C++ pass at the rewrite or pattern registration site. Preserve legality checks and explicit loop attributes. Check the exported spelling with the matching build. Keep backend details out of JIT docstrings.
- For autodial-transform, follow AutoDialTransform in Triton's Passes.td, its dependent Transform dialect and the Transforms CMake target. AutoDialTransform.cpp parses the script as a module, resolves a named sequence and applies it to the payload module. Preserve pass failure for parse, lookup and application errors.

## Verify and document

Compare the previous revision's backend, bindings and affected passes. Update [pass options](references/pass-options.md) and the CUDA interface reference together, including applicability, defaults, legal values, suggested trials, numerical risk, exploration status and affected presets. Organize the reference by interface and behavior. Keep revision identifiers in experiment records. Preserve retired names, old and new behavior and what to recheck. Separate observations from suggestions. Update the [usage guide](../../../docs/autodial/autodial.rst) when examples or user workflows change.

For native changes rebuild with make before running relevant existing tests. Use .venv/bin/python -m pytest -s --tb=short for Python tests. Add tests only on explicit request. Check default behavior, a targeted override and cache isolation where applicable. Report hardware or build limits.
