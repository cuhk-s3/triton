CUDA MLIR pipeline customization
================================

Use the CUDA backend to export complete pass sequences for a target.
The returned dictionary contains editable MLIR text without the outer
``any(...)`` anchor. Export builds pass managers without running the passes.
It ignores any supplied ``pipeline`` overrides.

.. code-block:: python

   import triton
   from triton.compiler import make_backend
   from triton.runtime import driver

   target = driver.active.get_current_target()
   backend = make_backend(target)
   options = {"num_warps": 4, "num_stages": 3}
   pipeline = backend.get_default_pipeline(options)
   pipeline["ttir"] = pipeline["ttir"].replace("triton-combine", "cse,triton-combine", 1)
   kernel[grid](x, y, output, n, pipeline=pipeline, **options)
   compiled = triton.compile(src, target=target, options=dict(options, pipeline=pipeline))

For Gluon, import ``Language`` from ``triton.backends.compiler`` and call
``backend.get_default_pipeline(options, language=Language.GLUON)``.
Regenerate the text when changing targets, compiler options, plugins or
instrumentation. For autotuned kernels, generate it for the actual configuration.

Stage reference
---------------

Each supplied string replaces the entire main MLIR pass sequence for that
stage. Use the syntax accepted by ``PassManager.add``, including nested passes
and pass options. Missing keys select the original backend sequence.
An empty string runs no main passes. Unknown keys are ignored during
construction but still affect caching. Dictionary order does not affect
caching. Pass order does.

.. list-table::
   :header-rows: 1

   * - Key
     - CUDA stage
     - Default sequence builder
     - Applies to
   * - ttir
     - make_ttir
     - _build_ttir_pipeline
     - Triton
   * - ttgir
     - make_ttgir
     - _build_ttgir_pipeline
     - Triton to TTGIR
   * - gluon
     - gluon_to_ttgir
     - _build_gluon_pipeline
     - Gluon to TTGIR
   * - llir
     - make_llir
     - _build_llir_pipeline
     - Both languages, TTGIR to LLVM dialect

Only stages reached from the input IR run. Overrides must include all
required conversions, target-specific passes, synchronization and any
desired sanitizer or instrumentation passes. No defaults are appended.
Invalid sequences can fail compilation or silently produce incorrect
results. All stages are manual only. Start with the exported defaults,
try one extra CSE pass and verify numerical results before benchmarking.

Module attributes, diagnostics, reproducers, metadata extraction and
separate debug-info runs remain backend-managed. Use
``knobs.runtime.add_stages_inspection_hook`` for Python stage replacements,
including native LLVM processing, PTX generation and cubin assembly.
A wrapper that calls the original stage inherits its pipeline options.
Include hook logic and presets in the hook cache key and keep them fixed
during asynchronous compilation.

Change history
--------------

Unreleased, based on ac70176e3c
  Added CUDAOptions.pipeline and CUDABackend.get_default_pipeline.
  The initial fragment implementation removed its Python allowlist and
  was superseded by full stage replacement. Defaults and bindings are
  unchanged. The old keys ttir.optimize, ttgir.post_pipeline, ttgir.dce,
  ttgir.cleanup, gluon.optimize and llir.cleanup no longer apply. Export
  fresh defaults and edit the relevant sequence before reusing a preset.
  Recheck plugin insertion points, target options and numerical results.

  For vector add, softmax and FP16 matmul, reloading exported defaults
  produced identical TTIR, TTGIR, LLIR, PTX and cubins on SM80 and SM121.
  On SM121 the three kernels matched default outputs bit for bit, and
  Gluon memcpy matched its input. Short 256 by 256 launch measurements
  for the three Triton kernels were about 11, 8–9 and 10 microseconds
  respectively with either configuration. These are smoke measurements.
