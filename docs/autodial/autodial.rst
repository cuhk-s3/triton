.. _autodial-pipeline:

CUDA MLIR pipeline customization
================================

Use the CUDA backend to export complete pass sequences for a target.
The returned dictionary contains editable MLIR text without the outer
``any(...)`` anchor. Export builds pass managers without running the passes.
It ignores any supplied ``pipeline`` overrides.

.. code-block:: python

   import triton
   import triton.language as tl
   from triton.compiler import make_backend
   from triton.runtime import driver

   target = driver.active.get_current_target()
   backend = make_backend(target)
   options = {"num_warps": 4, "num_stages": 3}
   defaults = backend.get_default_pipeline(options)
   pipeline = {"ttir": defaults["ttir"]}
   # Disable one rewrite in the first triton-combine pass.
   assert "combine-addptr=true" in pipeline["ttir"]
   pipeline["ttir"] = pipeline["ttir"].replace("combine-addptr=true", "combine-addptr=false", 1)

   @triton.jit(pipeline=pipeline)
   def kernel(x, y, output, n):
       i = tl.program_id(0) * 256 + tl.arange(0, 256)
       mask = i < n
       a = tl.load(x + i, mask=mask)
       b = tl.load(y + i, mask=mask)
       tl.store(output + i, a + b, mask=mask)

   grid = (triton.cdiv(n, 256),)
   kernel[grid](x, y, output, n, **options)

The decorator copies the stage dictionary. To use different sequences,
decorate a new kernel. Passing ``pipeline=`` to a JIT launch or ``warmup``
raises ``TypeError``.
For direct compilation, pass the stage dictionary explicitly with the source:

.. code-block:: python

   compiled = triton.compile(src, target=target, options=dict(options, pipeline=pipeline))

Only TTIR is replaced here. The backend still builds TTGIR and LLIR
using launch options. A supplied stage string is final.

For ``@gluon.jit(pipeline=pipeline)``, import ``Language`` from ``triton.backends.compiler`` and call
``backend.get_default_pipeline(options, language=Language.GLUON)``.
Regenerate the text when changing targets, compiler options, plugins or
instrumentation. An autotuned kernel shares one decorator pipeline across
configurations. Only replace stages compatible with every configuration.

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

Native pass options
-------------------

Edit the braces of the intended pass occurrence in the exported string.
For example, ``triton-licm{hoist-loads=false}`` disables load hoisting
while retaining pure operation hoisting. Use spaces between options and
commas between passes. To insert an extra CSE before the first combine,
replace ``triton-combine`` with ``cse,triton-combine`` once. To skip an
optional pass, remove its complete entry including its options and one
adjacent comma. Keep nested pipelines intact.

The following options are booleans defaulting to ``true``, except for
``default-unroll-factor``, a positive integer defaulting to 1.
An explicit loop attribute from ``tl.range`` takes precedence.
Use the matching build of ``triton-opt --help`` for other registered options.

.. csv-table::
   :header: "Pass", "Options"

   triton-combine,"combine-select-masked-load, combine-addptr, combine-reshape-reduce"
   triton-reorder-broadcast,"move-broadcast, move-splat, canonicalize-shapes"
   triton-loop-unroll,default-unroll-factor
   triton-licm,"hoist-pure, hoist-loads"
   triton-loop-aware-cse,"pre-cse, post-cse"
   tritongpu-combine-tensor-select-and-if,"simplify-branch-uses, merge-tensor-selects"
   gluon-canonicalize,"eliminate-dead-iter-args, canonicalize-arith, canonicalize-shapes"

Remove ``dials`` and ``named_layouts`` from saved presets. For example,
use ``triton-loop-unroll{default-unroll-factor=2}`` for the old
``ttir-default-unroll-factor`` setting. The layout tracing and override
interfaces have no pipeline equivalent. The ``llir`` sequence ends before
native LLVM optimization. LLVM and ptxas retain their original controls,
including ``ptx_options`` for ptxas.

Historical interfaces
---------------------

All names below describe retired presets. None are eligible for automatic
exploration. Defaults and suggested values refer to the previous revision
``8a2c397af7``, not the current interface. Recheck correctness, generated code
and timing before reusing any historical results.

Change history
--------------

The baseline is ``b7ddcf86c0``. Record the full Triton commit SHA, GPU and
toolchain versions when reproducing a result.

.. csv-table::
   :header: "Commit", "Change", "What to recheck"

   ee07e76759,Added JIT dials and ptxas-options,Cache keys and assembler arguments with and without custom ptx_options
   ffd26e8d29,Made LLVM IR optimization configurable with O3 as the default,Output and compile time at each level
   2ef0033c91,Made the 128-bit descriptor layout width configurable,Existing descriptor loads and stores
   8160b7caa1,Made the preferred CGA M chunk size configurable with a default of 128,Existing multi-CTA configurations
   ecb38ba112,Added llvm-flags and two NVPTX switches,Flag precedence during IR optimization and PTX emission
   0c59c1b5ea,Added an independent PTX code generation level,PTX at a fixed IR optimization level
   cb77e5c63d,Made register allocation optimization configurable with level 2 as the default,Existing configurations using ptxas 13.x
   579747a2a1,Added MLIR switches and more LLVM and ptxas options,"Triton and Gluon outputs in default, debug and sanitizer modes"
   Unreleased,"Added four ptxas controls previously available only via raw flags. All remain omitted by default.","Check tutorial presets for duplicate flags, compare assembly time and inspect SASS for branching kernels."
   Unreleased,"Loop interchange, loop fusion, function merging and the inliner threshold now accept per-module overrides. Omission retains LLVM defaults.","Recheck loop and multi-function workloads, including presets that set LLVM flags."
   Unreleased,"TTIR loops without an explicit factor previously used 1 unconditionally. The new ttir-default-unroll-factor keeps 1 as the default.","Recheck dynamic and nested loops, remainder iterations and presets with explicit loop factors."
   Unreleased,"The optional GEP cleanup now exposes GEP lowering, Early CSE and MemorySSA. Defaults preserve offset separation followed by Early CSE without MemorySSA.","Recheck address calculations with llvm-canonicalize-gep enabled and confirm FPSan retains its cleanup sequence."
   Unreleased,"Three previously unconditional TTIR combine patterns can now be disabled independently. All remain enabled by default.","Check nested offsets, masked loads and reductions over flattened tensors, including histogram users."
   Unreleased,"Added separate switches for pure operation and load hoisting and for ordinary CSE before and after loop argument merging. All four were unconditional within the enabled passes and default to true.","Recheck loop invariants, zero trip counts, equivalent loop arguments and Gluon loops."
   Unreleased,"The TTIR broadcast reordering pass previously registered all patterns together. Three switches now control broadcast motion, splat motion and local shape canonicalization. All default to true.","Recheck elementwise expressions with uniform operands, mixed broadcast shapes and presets disabling reorder-broadcast."
   Unreleased,"Repeated loop-aware CSE, LLIR CSE and tensor select/if combination previously shared one switch per pass. Each existing call now also has an enabled-by-default switch.","Recheck Triton and Gluon presets with parent switches disabled and compare stage timings."
   Unreleased,"LLVM previously added no kernel size preference. llvm-size-level now permits optsize and minsize attributes with 0 retaining the old behavior.","Recheck cubin size, kernel runtime and output at a fixed LLVM optimization level, including kernels using linked libraries."
   Unreleased,"Gluon previously always ran dead loop argument elimination and registered arithmetic and shape canonicalizations. Both frontend calls now honor three switches that default to true.","Recheck Gluon loops, elementwise arithmetic, shape changes and ConSan cleanup."
   Unreleased,"Select/if combination formerly always simplified branch uses and merged eligible tensor selects. Both steps now have independent switches defaulting to true.","Recheck nested uses and multi-result branches in Triton and Gluon, including presets disabling individual calls."
   Unreleased,"TTGIR formerly used a fixed conflict heuristic. layout-conflict-policy keeps it by default and adds last and min-conversions.","Recheck multi-input elementwise kernels, memory layouts, conversion placement and runtime at fixed launch settings."
   Unreleased,"Layout policies previously selected all conflicts together. Optional layout-trace and layout-choices now expose individual decisions and replay per-pass prefixes.","Recheck cached traces, specialization, candidate identities, outputs and binary diversity before reusing layout presets."
   Unreleased,"Removed layout-conflict-policy (default, last and min-conversions). Unspecified decisions follow the original compiler heuristic.","Replace old presets with explicit layout-choices and recheck traces and compiled code."
   Unreleased,"layout-choices now takes a sparse dictionary keyed by pass.decision instead of lists. Tracing exposes metadata.layout_space. Removed the backend layout_search helpers.","Migrate saved rows and external enumeration code. Recheck candidate identities and replay after changing an earlier pass."
   Unreleased,"Compiler annotations, preserved relocations and warnings for spills and local memory now have individual ptxas switches. Previously they required raw flags. All default to off.","Check duplicate raw flags, cubin metadata and presets using --warning-as-error."
   Unreleased,"CUDA previously accepted only positional layout overrides. New JIT keywords choices and decisions select propagated layouts by variable name. Trace records now include variable.","Refresh saved digests and verify first-pass names and output on elementwise workloads."
   Unreleased,"The draft choices and decisions keywords are replaced by named_layouts. Each variable now maps directly to its layout.","Inline each referenced layout in launch presets and recheck first-pass matches."
   8d23a0d896,"Rebased onto ae92c6a4c1. Explicit MLIR options and layout data now use AutoDial nanobind functions with upstream PassManager. Defaults retain textual pipelines.","Recheck exported stages, cached presets and named layout decisions. On SM121 default pipeline replay matched all compiled artifacts for vector add, softmax, FP16 matmul and Gluon memcpy. Numerical checks and the named layout example passed."
   Unreleased,"Moved the JIT pipeline option from launch and warmup to the Triton and Gluon decorators. Stage defaults and direct compilation options are unchanged.","Move pipeline presets to decoration time. Recheck exported stages for each target and autotune configuration, cache reuse and layout tracing."
   Unreleased,"Removed dials, layout overrides and custom LLVM and assembler switches. Configure common pass options through upstream MLIR pipeline text.","Migrate Triton and Gluon presets and recheck cache reuse, output and compilation cost."

.. csv-table::
   :header: "Former name", "Stage or function", "Type and values", "Old default", "Historical suggestions", "Auto"

   reorder-broadcast,TTIR,bool,True,Both,No
   ttir-cse,TTIR,bool,True,Both,No
   loop-aware-cse,TTGIR / Gluon,bool,True,Both,No
   triton-licm,TTGIR,bool,True,Both,No
   combine-tensor-select-and-if,TTGIR / Gluon / LLIR,bool,True,Both,No
   reorder-instructions,TTGIR,bool,True,Both,No
   ttgir-sccp,TTGIR / Gluon,bool,True,Both,No
   ttgir-cse,TTGIR,bool,True,Both,No
   llir-cse,LLIR,bool,True,Both,No
   ttgir-loop-aware-cse-early,TTGIR,bool,True,Both,No
   ttgir-loop-aware-cse-middle,TTGIR,bool,True,Both,No
   ttgir-loop-aware-cse-late,TTGIR,bool,True,Both,No
   gluon-loop-aware-cse,Gluon,bool,True,Both,No
   llir-cse-early,LLIR,bool,True,Both,No
   llir-cse-late,LLIR,bool,True,Both,No
   ttgir-combine-tensor-select-and-if,TTGIR,bool,True,Both,No
   gluon-combine-tensor-select-and-if,Gluon,bool,True,Both,No
   llir-combine-tensor-select-and-if,LLIR,bool,True,Both,No
   select-if-simplify-branch-uses,TTGIR / Gluon / LLIR,bool,True,Both,No
   select-if-merge-tensor-selects,TTGIR / Gluon / LLIR,bool,True,Both,No
   gluon-eliminate-dead-iter-args,Gluon,bool,True,Both,No
   gluon-canonicalize-arith,Gluon,bool,True,Both,No
   gluon-canonicalize-shapes,Gluon,bool,True,Both,No
   reorder-broadcast-move-broadcast,TTIR,bool,True,Both,No
   reorder-broadcast-move-splat,TTIR,bool,True,Both,No
   reorder-broadcast-canonicalize-shapes,TTIR,bool,True,Both,No
   triton-licm-hoist-pure,TTGIR,bool,True,Both,No
   triton-licm-hoist-loads,TTGIR,bool,True,Both,No
   loop-aware-cse-pre,TTGIR / Gluon,bool,True,Both,No
   loop-aware-cse-post,TTGIR / Gluon,bool,True,Both,No
   combine-select-masked-load,TTIR,bool,True,Both,No
   combine-addptr,TTIR,bool,True,Both,No
   combine-reshape-reduce,TTIR,bool,True,Both,No
   ttir-default-unroll-factor,TTIR,Positive int32,1,1 / 2 / 4,No
   canonicalizer-top-down,_add_canonicalizer,bool,True,Both,No
   canonicalizer-region-simplify,_add_canonicalizer,str disabled / normal / aggressive,normal,All three,No
   canonicalizer-max-iterations,_add_canonicalizer,Positive int64,10,5 / 10,No
   canonicalizer-max-rewrites,_add_canonicalizer,Positive int64 per iteration or -1 for unlimited,-1,Keep default,No
   canonicalizer-cse-between-iterations,_add_canonicalizer,bool,False,Both,No
   named_layouts,TTGIR applyLayoutChoices,CUDA keyword mapping first-pass variable names to blocked candidate dictionaries,Omitted,Matching propagated candidates only,No
   layout-trace,TTGIR make_ttgir,bool,False,Both,No
   layout-choices,TTGIR applyLayoutChoices,dictionary from pass.decision to candidate index,Omitted,Discovered indices,No
   descriptor-vector-width-bits,TTGIR descriptors,int 64 / 128,128,Keep default,No
   cga-preferred-m-chunk-size,TTGIR multi-CTA,int 64 / 128,128,Keep default,No
   llvm-opt-level,make_llir,int 0–3,3,2 / 3,No
   llvm-size-level,make_llir,int 0–2,0,0 / 1 / 2,No
   llvm-pre-vectorize-instcombine-iterations,make_llir,uint32,LLVM InstCombineDefaultMaxIterations,Default / 0 / 1,No
   llvm-slp-vectorization,make_llir,bool,True,Both,No
   llvm-vector-combine,make_llir,bool,True,Both,No
   llvm-loop-unrolling,make_llir,bool,True,Both,No
   llvm-loop-interleaving,make_llir,bool,True,Both,No
   llvm-loop-vectorization,make_llir,bool,True,Both,No
   llvm-loop-interchange,make_llir,bool,LLVM pipeline,Both,No
   llvm-loop-fusion,make_llir,bool,LLVM pipeline,Both,No
   llvm-merge-functions,make_llir,bool,LLVM pipeline,Both,No
   llvm-inliner-threshold,make_llir,int32,LLVM pipeline,Default / 0 / 100,No
   llvm-break-struct-phi,make_llir,bool,True,Both,No
   llvm-canonicalize-gep,make_ptx,bool,False,Both,No
   llvm-gep-lower,make_ptx,bool,False,Both,No
   llvm-gep-early-cse,make_ptx,bool,True,Both,No
   llvm-gep-early-cse-memory-ssa,make_ptx,bool,False,Both,No
   llvm-codegen-opt-level,make_ptx,int 0–3,3,2 / 3,No
   llvm-flags,get_llvm_flags,dict validated by linked LLVM,{},Review each flag,No
   nvptx-mad-wide-opt,get_llvm_flags,bool,True,Keep default,No
   nvptx-short-ptr,get_llvm_flags,bool,True,Keep default,No
   ptxas-opt-level,_ptxas_flags,int --opt-level,Omitted,Default / 2 / 3,No
   ptxas-fast-compile,_ptxas_flags,str --Ofast-compile,Omitted,Default / mid,No
   ptxas-register-usage-level,_ptxas_flags,int --register-usage-level,Omitted,Keep default,No
   ptxas-allow-expensive-optimizations,_ptxas_flags,bool,Omitted,Default and both,No
   ptxas-def-load-cache,_ptxas_flags,str --def-load-cache,Omitted,Keep default,No
   ptxas-def-store-cache,_ptxas_flags,str --def-store-cache,Omitted,Keep default,No
   ptxas-force-load-cache,_ptxas_flags,str --force-load-cache,Omitted,Keep default,No
   ptxas-force-store-cache,_ptxas_flags,str --force-store-cache,Omitted,Keep default,No
   ptxas-disable-optimizer-constants,_ptxas_flags,bool,False,Both,No
   ptxas-split-compile,_ptxas_flags,Nonnegative int --split-compile,Omitted,Default / 2 / 4,No
   ptxas-position-independent-code,_ptxas_flags,bool,Omitted,Default / False,No
   ptxas-dont-merge-basicblocks,_ptxas_flags,bool,False,Both,No
   ptxas-return-at-end,_ptxas_flags,bool,False,Both,No
   ptxas-compiler-annotations,_ptxas_flags,bool,False,Both,No
   ptxas-preserve-relocs,_ptxas_flags,bool,False,Both,No
   ptxas-warn-on-spills,_ptxas_flags,bool,False,Both,No
   ptxas-warn-on-local-memory-usage,_ptxas_flags,bool,False,Both,No
   ptxas-reg-alloc-opt-level,make_cubin,int --regAllocOptLevel,2,Keep default,No
   ptxas-options,make_cubin,str of space-separated flags,ptx_options,Review each flag,No
