CUDA compiler dials
===================

Pass ``dials`` when launching a JIT kernel. For example,
``kernel[grid](x, y, dials={"llvm-opt-level": 2})`` selects LLVM IR
optimization level 2. Omit a dial to keep the default for your revision.

A launch-time ``dials`` dictionary replaces the entire ``@triton.jit(dials=...)``
preset for that launch. Pass ``dials={}`` to clear the preset.

Inspecting an injected option
-----------------------------

Export the pipeline on the active CUDA device to inspect the effective
MLIR options without running a kernel. This example disables one pattern
in ``triton-combine`` and keeps the other patterns at their defaults.

.. code-block:: python

   from triton.compiler import make_backend
   from triton.runtime import driver

   backend = make_backend(driver.active.get_current_target())
   options = {"dials": {"combine-addptr": False}}
   ttir = backend.get_default_pipeline(options)["ttir"]
   print(ttir)  # Look for combine-addptr=false inside triton-combine.

Use ``kernel[grid](x, y, output, n, **options)`` to apply the dial directly.
To edit the pass order too, see :ref:`autodial-pipeline`.

To compare configurations, keep inputs, scheduling and kernel meta-parameters
fixed. Check outputs against the operator's tolerance before timing, then
alternate baseline and candidate runs. Changes in instruction order can
affect floating-point rounding.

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

Reading the tables
------------------

Functions refer to ``third_party/nvidia/backend/compiler.py``. The Auto column
recommends which dials to explore automatically. The task allowlist for the
selected revision determines eligibility. Suggested values are starting points.
The measurements below cover only the stated configurations.
For booleans, Both means ``True`` and ``False``. Omitted means Triton passes
no flag. Review native flags individually for changes to numerical semantics.

MLIR
----

The CUDA stage builders use MLIR text for default passes and Python
switches for optional passes. Explicit pass parameters and layout tracing
use ``libtriton.passes.autodial`` with the same pass manager. The NVIDIA
CGA pass uses ``libtriton.nvidia.autodial.add_assign_cga_layouts``.

A ``pipeline`` entry replaces that stage's entire MLIR sequence, including
its MLIR dials. Native LLVM and ptxas settings still apply.
``get_default_pipeline`` includes serializable MLIR dials. Layout tracing,
choices and named overrides require the built-in TTGIR builder and cannot
be exported as text. Omit them when exporting and leave the ``ttgir``
key out of overrides when using these features.

TTIR, TTGIR, Gluon and LLIR refer to ``make_ttir``, ``make_ttgir``,
``gluon_to_ttgir`` and ``make_llir``, respectively. The first nine switches
control existing pass calls. Nested passes and sanitizer cleanup remain
unchanged. ``_add_canonicalizer`` controls common
canonicalization passes in TTIR, TTGIR and LLIR. The last two MLIR dials affect
hardware-dependent layouts. Check loads and stores when reviewing those layouts.

See :doc:`layout-search-space` for a CUDA JIT example using ``named_layouts``.
In ordinary CUDA TTGIR lowering, ``layout-trace`` records decisions and
``layout-choices`` supplies sparse overrides and enables tracing.
``LayoutPropagation::applyLayoutChoices`` accepts only propagated blocked
layouts with identical CTA distribution at pure, single-result elementwise
operations outside layout anchors. Omitted choices, Gluon and sanitizer
cleanup retain the original behavior. Numerical policy is unchanged.
Verify outputs and final code before automatic exploration.

The nine switches following ``llir-cse`` control individual calls.
Both the parent and the call must be enabled. ``_add_loop_aware_cse``
checks ``loop-aware-cse`` for the three TTGIR calls (before loop optimization,
after its canonicalizer and after instruction reordering) and the Gluon call.
``_build_llir_pipeline`` checks ``llir-cse`` after LLVM IR canonicalization
and again after the final common canonicalizer.
``_add_combine_tensor_select_and_if`` checks
``combine-tensor-select-and-if`` at the existing target-dependent location
in TTGIR, after Gluon canonicalization and before warp group allocation in
LLIR. The LLIR switches apply to both frontends. No switch adds a pass to
a target that skipped it. Numerical policy is unchanged. Check outputs and
compilation cost before automatic exploration.

For each enabled call, ``CombineTensorSelectAndIfPass::runOnOperation``
can replace uses of a select in matching branches with the corresponding
operand and can merge tensor selects into additional ``scf.if`` results.
With branch simplification disabled, a select still used inside the branch
cannot become a result of that same conditional. The two switches preserve
numerical policy. Check nested control flow before automatic use.

Both cleanup sites in ``_build_gluon_pipeline``
share three options in ``Canonicalize::runOnOperation``. They control
liveness-based dead loop argument elimination, arithmetic dialect and
operation patterns, and broadcast, expand_dims and reshape patterns.
Greedy folding can still simplify operations. The switches leave layout
resolution, target-specific pattern registration and the separate ConSan
cleanup unchanged. They do not alter numerical policy. Check results and
IR on the intended workload before automatic use.

In ``_build_ttir_pipeline``, ``reorder-broadcast`` gates the entire
``ReorderBroadcastPass::runOnOperation``. Its first two suboptions move
compatible broadcasts or splat-like inputs past memory-effect-free elementwise
operations. The third registers local canonicalization patterns for
``tt.broadcast``, ``tt.expand_dims`` and ``tt.reshape``. Turning all three off
still runs greedy folding. These switches do not change numerical policy.
Review result shapes and values before automatic use.

``_add_triton_licm`` honors ``triton-licm`` and loop-level disable
annotations remain in force. In ``LoopInvariantCodeMotionPass``, the pure
switch covers speculatable operations without memory effects. Load hoisting
still requires invariant operands and read-only effects and keeps the trip
count mask. Disabling pure hoisting can leave address computations inside
the loop and prevent dependent loads from moving.

``_add_loop_aware_cse`` honors ``loop-aware-cse`` at every call. In
``LoopAwareCSE``, the pre and post switches control ordinary CSE before and
after merging equivalent loop iteration arguments. Argument merging and final
loop canonicalization remain enabled within the pass. The four suboptions
do not change numerical policy. Review output and compile cost before
automatic use.

In ``_build_ttir_pipeline``, ``passes.autodial.add_combine`` controls three pattern
registrations in ``CombineOpsPass::runOnOperation``. The first folds a
select into a single-use masked load with a matching splatted condition and
a dominating fallback. The second combines compatible nested pointer offsets.
Both preserve numerical semantics. The third allows reordering a 1D reshape
used only by reductions or histograms. Changing element order may affect
floating-point rounding. Disabling a pattern leaves other passes free to
perform equivalent rewrites. Review each pattern before automatic use.

In ``_build_ttir_pipeline``, ``passes.autodial.add_loop_unroll`` sets the fallback
``defaultUnrollFactor`` in ``LoopUnrollPass::getUnrollFactorOrDefault``.
An explicit ``tt.loop_unroll_factor`` from ``tl.range`` wins, including 1.
The fallback applies to each unannotated ``scf.for`` before LLVM unrolling.
It preserves iteration order and the existing epilogue policy. Check numerical
results after downstream optimization. Large factors can multiply code size
and compilation cost across nested loops. Start with small factors manually.

.. csv-table::
   :header: "Dial", "Stage or function", "Type and values", "Default", "Suggested values", "Auto"

   reorder-broadcast,TTIR,bool,True,Both,Yes
   ttir-cse,TTIR,bool,True,Both,Yes
   loop-aware-cse,TTGIR / Gluon,bool,True,Both,Yes
   triton-licm,TTGIR,bool,True,Both,Yes
   combine-tensor-select-and-if,TTGIR / Gluon / LLIR,bool,True,Both,Yes
   reorder-instructions,TTGIR,bool,True,Both,Yes
   ttgir-sccp,TTGIR / Gluon,bool,True,Both,Yes
   ttgir-cse,TTGIR,bool,True,Both,Yes
   llir-cse,LLIR,bool,True,Both,Yes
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
   canonicalizer-top-down,_add_canonicalizer,bool,True,Both,Yes
   canonicalizer-region-simplify,_add_canonicalizer,str disabled / normal / aggressive,normal,All three,Yes
   canonicalizer-max-iterations,_add_canonicalizer,Positive int64,10,5 / 10,Yes
   canonicalizer-max-rewrites,_add_canonicalizer,Positive int64 per iteration or -1 for unlimited,-1,Keep default,No
   canonicalizer-cse-between-iterations,_add_canonicalizer,bool,False,Both,Yes
   named_layouts,TTGIR applyLayoutChoices,CUDA keyword mapping first-pass variable names to blocked candidate dictionaries,Omitted,Matching propagated candidates only,No
   layout-trace,TTGIR make_ttgir,bool,False,Both,No
   layout-choices,TTGIR applyLayoutChoices,dictionary from pass.decision to candidate index,Omitted,Discovered indices,No
   descriptor-vector-width-bits,TTGIR descriptors,int 64 / 128,128,Keep default,No
   cga-preferred-m-chunk-size,TTGIR multi-CTA,int 64 / 128,128,Keep default,No

LLVM and PTX
------------

In ``python/src/llvm.cc``, ``optimize_module`` adds size attributes to
externally linked kernel definitions before building the LLVM IR pipeline.
``llvm-size-level`` 0 leaves existing attributes alone, 1 adds ``optsize``
and 2 adds both ``optsize`` and ``minsize``. These hints preserve the
selected IR and code generation levels. They skip declarations, internal
helpers and ``optnone`` functions. ``DISABLE_LLVM_OPT=1`` bypasses them.
They do not change numerical policy. Check code size, runtime and floating-point
results before automatic use.

Loop switches express optimization preferences. SM80 keeps SLP disabled
and FPSan forces GEP canonicalization. Setting the InstCombine iteration
count to zero skips only Triton's extra pass before vectorization.

The three ``llvm-gep-*`` switches apply only with ``llvm-canonicalize-gep``
enabled. In ``python/src/llvm.cc``, ``translateLLVMIRToASM`` passes
``llvm-gep-lower`` as ``LowerGEP`` to ``createSeparateConstOffsetFromGEPPass``.
The next switch controls the following ``createEarlyCSEPass``. Its MemorySSA
option affects memory dependence queries only when that pass runs. These
switches do not affect the main LLVM optimization pipeline or change numerical
policy. Check indexing and memory results before wider use. FPSan ignores all
three overrides. ``DISABLE_LLVM_OPT=1`` skips the entire cleanup.

IR optimization and PTX emission share ``get_llvm_flags``. Entries in
``llvm-flags`` override the two top-level NVPTX switches. LLVM debug environment
settings take precedence where applicable. Use registered option names
without a leading dash and one boolean, integer or string per option.
LLVM skips unknown names and reports invalid values before skipping them.

In ``python/src/llvm.cc``, ``optimize_module`` starts with LLVM's
``PipelineTuningOptions`` after applying flags. Explicit overrides for
``LoopInterchange``, ``LoopFusion``, ``MergeFunctions`` and ``InlinerThreshold``
then replace only their respective fields for IR optimization. Omit them to
retain linked defaults, including any flag-dependent settings. These controls
target eligible loop nests, adjacent loops, equivalent functions and calls
subject to LLVM's inlining cost model, respectively. They do not change
floating-point policy. Check output and compile time before automatic use.

.. csv-table::
   :header: "Dial", "Stage or function", "Type and values", "Default", "Suggested values", "Auto"

   llvm-opt-level,make_llir,int 0–3,3,2 / 3,Yes
   llvm-size-level,make_llir,int 0–2,0,0 / 1 / 2,No
   llvm-pre-vectorize-instcombine-iterations,make_llir,uint32,LLVM InstCombineDefaultMaxIterations,Default / 0 / 1,Yes
   llvm-slp-vectorization,make_llir,bool,True,Both,Yes
   llvm-vector-combine,make_llir,bool,True,Both,Yes
   llvm-loop-unrolling,make_llir,bool,True,Both,Yes
   llvm-loop-interleaving,make_llir,bool,True,Both,Yes
   llvm-loop-vectorization,make_llir,bool,True,Both,Yes
   llvm-loop-interchange,make_llir,bool,LLVM pipeline,Both,No
   llvm-loop-fusion,make_llir,bool,LLVM pipeline,Both,No
   llvm-merge-functions,make_llir,bool,LLVM pipeline,Both,No
   llvm-inliner-threshold,make_llir,int32,LLVM pipeline,Default / 0 / 100,No
   llvm-break-struct-phi,make_llir,bool,True,Both,Yes
   llvm-canonicalize-gep,make_ptx,bool,False,Both,Yes
   llvm-gep-lower,make_ptx,bool,False,Both,No
   llvm-gep-early-cse,make_ptx,bool,True,Both,No
   llvm-gep-early-cse-memory-ssa,make_ptx,bool,False,Both,No
   llvm-codegen-opt-level,make_ptx,int 0–3,3,2 / 3,Yes
   llvm-flags,get_llvm_flags,dict validated by linked LLVM,{},Review each flag,No
   nvptx-mad-wide-opt,get_llvm_flags,bool,True,Keep default,No
   nvptx-short-ptr,get_llvm_flags,bool,True,Keep default,No

ptxas
-----

The assembler validates native options. Run ``ptxas --help`` for the
installed version's accepted values. The first two dials have no effect when
ptxas optimization is disabled or ConSan or FPSan is active. The default
register allocation level preserves the ptxas 13.x workaround.
``ptxas-options`` replaces ``ptx_options`` and follows the individual flags
on the command line. Avoid specifying the same option twice.

For whole-program CUDA assembly, the following controls have no intended
numerical effect. ``ptxas-split-compile`` caps CPU threads for optimization
(1 ignores the option, 0 uses all CPUs). The bundled assemblers enable
``ptxas-position-independent-code`` by default in this mode. Setting
``ptxas-dont-merge-basicblocks`` or ``ptxas-return-at-end`` to true prevents
merging consecutive blocks or optimizing the final return, respectively.
Keep these four controls out of automatic searches pending broader review.

For manual inspection, ``ptxas-compiler-annotations`` adds compiler metadata
and ``ptxas-preserve-relocs`` retains variable relocations. The two
``ptxas-warn-on-*`` switches request diagnostics for register spills and
local memory use. Set ``TRITON_DUMP_PTXAS_LOG=1`` before compilation to see
warnings on successful builds. These switches require assembler support
and have no intended numerical effect.

On ``0b5d72d731c252e6a0d22fda9ebe9e9e64b6b49f`` with these switches added,
tutorial 01 on GB10 with ptxas 13.4.59 matched PyTorch exactly with the
preset cleared, all switches off, each enabled separately and all enabled.
The baseline and explicit off settings produced identical 10688-byte cubins.
With annotations alone the cubin was 10872 bytes. Runtime was not measured.

.. csv-table::
   :header: "Dial", "Stage or function", "Type and values", "Default", "Suggested values", "Auto"

   ptxas-opt-level,_ptxas_flags,int --opt-level,Omitted,Default / 2 / 3,Yes
   ptxas-fast-compile,_ptxas_flags,str --Ofast-compile,Omitted,Default / mid,Yes
   ptxas-register-usage-level,_ptxas_flags,int --register-usage-level,Omitted,Keep default,No
   ptxas-allow-expensive-optimizations,_ptxas_flags,bool,Omitted,Default and both,Yes
   ptxas-def-load-cache,_ptxas_flags,str --def-load-cache,Omitted,Keep default,No
   ptxas-def-store-cache,_ptxas_flags,str --def-store-cache,Omitted,Keep default,No
   ptxas-force-load-cache,_ptxas_flags,str --force-load-cache,Omitted,Keep default,No
   ptxas-force-store-cache,_ptxas_flags,str --force-store-cache,Omitted,Keep default,No
   ptxas-disable-optimizer-constants,_ptxas_flags,bool,False,Both,Yes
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

Revision and coverage
---------------------

At ``8d23a0d896``, the tables list 44 MLIR controls, 21 LLVM controls and
19 ptxas controls. Of these, 83 are keys in ``dials``. The remaining
control, ``named_layouts``, is a separate CUDA keyword. The count includes
individual pass sites and dynamically constructed ptxas keys. Options
inside ``llvm-flags`` or ``ptxas-options`` count only through their parent key.
The separate ``pipeline`` decorator keyword replaces whole stages.

Registered LLVM options such as ``licm-mssa-optimization-cap`` and
``forget-scev-loop-unroll`` use ``llvm-flags``. Check availability in the
linked LLVM before evaluating them. Existing autotune fields, architecture
checks, instruction and layout choices, asynchronous copy policies, hardware
limits and target-specific numerical defaults are unchanged.

Some settings require further review. Limiting MLIR inlining can leave calls
with non-scalar arguments that the frontend restricts for non-inlined
functions. Gluon disables constant CSE during early control flow simplification
to avoid layout conflicts. These settings remain fixed, as do required
conversion, verification, synchronization and sanitizer passes.

Measurements
------------

Assembly measurements
~~~~~~~~~~~~~~~~~~~~~

With the unreleased changes on ``390588ff63677c6d1503dbcb37a07a0db7ad3320``,
tutorial 02 fused softmax on GB10 (1823 × 781 FP32, block size 1024,
8 warps, 2 stages, grid 48) matched PyTorch with ``torch.allclose`` for
``dials={}`` and each override below individually. PTX and disassembled SASS
matched the baseline in all four runs. Launch dials replaced the tutorial preset.

Median wall time in milliseconds for standalone ptxas on fixed PTX per target
(9 runs after one warmup, including process startup, line info enabled,
register allocation level 2). SM80 was assembled offline. These measurements
do not establish a kernel speedup.

.. csv-table::
   :header: "Target / ptxas", "Default", "Split 2", "PIC off", "No block merging", "Keep final return"

   sm_80 / 12.9.86,19.27,16.77,19.32,19.52,19.51
   sm_121a / 13.4.59,22.82,19.12,23.08,22.13,22.57

LLVM pipeline observations
~~~~~~~~~~~~~~~~~~~~~~~~~~

With the same softmax configuration and revision above, enabling loop fusion
or function merging individually added ``LoopFusePass`` or
``MergeFunctionsPass`` to the LLVM IR dump. ``LoopInterchangePass`` ran by
default and disappeared when disabled. Both interchange settings, each of
the other two switches enabled separately, and an inliner threshold of 0
matched PyTorch on GB10. PTX matched the corresponding baseline on GB10
and offline SM80. SASS also matched on GB10. This single-function sample
does not measure inlining profitability.

TTIR loop unrolling measurements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the same softmax workload, all configurations matched PyTorch on GB10.
Explicit 1 matched omitted PTX and SASS. Factors 2 and 4 changed both, and
also changed PTX in offline SM80 compilation. Static load counts include
the remainder loop. Times are the median of three ``do_bench`` medians
(25 ms warmup and 100 ms measurement per run). No clear speedup was observed.

.. csv-table::
   :header: "Fallback", "TTIR tt.load count", "GB10 cubin bytes", "Registers per thread", "GB10 time (µs)"

   Omitted,1,22920,30,76.80
   1,1,22920,30,75.81
   2,3,42160,40,76.83
   4,5,61552,40,76.83

GEP cleanup observations
~~~~~~~~~~~~~~~~~~~~~~~~

For the same softmax workload, enabling GEP canonicalization alone matched
default PTX. With canonicalization enabled, lowering GEPs changed PTX on
GB10 and offline SM80 and changed GB10 SASS. GB10 cubin size fell from
22,920 to 22,880 bytes. Disabling Early CSE or enabling its MemorySSA mode
individually preserved PTX and GB10 SASS. All three configurations matched
PyTorch on GB10. With FPSan enabled, overriding all three switches together
and requesting canonicalization off preserved FPSan PTX on both targets.

TTIR combine observations
~~~~~~~~~~~~~~~~~~~~~~~~~

On ``test/Triton/combine.mlir`` after canonicalization, the original binding
and all three switches enabled produced the same counts. Disabling only
``combine-select-masked-load`` increased ``arith.select`` from 7 to 10.
Disabling only ``combine-addptr`` increased ``tt.addptr`` from 11 to 16.
Disabling only ``combine-reshape-reduce`` reduced ``allow_reorder`` occurrences
from 4 to 3. The other two counts stayed fixed in each run.

On the same softmax workload, disabling the switches individually and together
preserved TTIR, PTX, SASS and agreement with PyTorch on GB10. Offline SM80
PTX also matched. This workload showed no change in emitted code.

Loop optimization observations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the same softmax workload, disabling each suboption separately or all four
together matched PyTorch on GB10. Disabling pure hoisting changed TTGIR and
PTX but preserved SASS. The same two configurations that disabled pure
hoisting changed offline SM80 PTX. Gluon tutorial 01 copied 500 FP32 values
exactly with a block size of 64 and one warp for all four CSE combinations.

In the existing MLIR inputs under ``test/Triton``, disabling pure hoisting
kept the invariant addition inside the first loop in
``loop-invariant-code-motion.mlir`` while the load still moved out. Disabling
load hoisting kept both inside. Disabling post-CSE changed the output of
``loop_cse.mlir``. With post-CSE off, toggling pre-CSE changed the output of
the loop-aware CSE pass on ``combine.mlir``.

Broadcast reordering observations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On ``test/Triton/reorder-broadcast.mlir``, disabling broadcast motion kept
the absolute value operation at 128 × 128 instead of 128 × 1. Disabling splat
motion kept the first addition at 128 × 128 instead of scalar. Disabling
local shape canonicalization left 11 reshapes instead of 6 when running this
pass alone on ``test/Triton/combine.mlir``.

On GB10, disabling the three switches individually or together preserved
TTIR, PTX, SASS and correctness for softmax and tutorial 03 FP16 matmul
(512 × 512 inputs, tile 64 × 128 × 32, group size 8, 4 warps, 4 stages,
absolute tolerance 0.01 and zero relative tolerance). Offline SM80 softmax
PTX also matched.

A combined GB10 matmul run disabled all ten new broadcast, combine, LICM
and loop-aware CSE suboptions and LLVM loop interchange. It enabled GEP
canonicalization, GEP lowering and Early CSE MemorySSA and used two ptxas
threads. The output matched PyTorch at the same tolerance. PTX and SASS
changed and cubin size increased from 53,832 to 53,840 bytes. This combined
comparison does not isolate any one switch.

Individual pass timing
~~~~~~~~~~~~~~~~~~~~~~

MLIR reproducers for softmax on GB10 and offline SM80 showed that disabling
each of the seven Triton calls removed only that occurrence. Disabling all
seven had the same effect as disabling their three parents with the seven
switches on. PTX matched the baseline on both targets. SASS and agreement
with PyTorch were unchanged on GB10. Each Gluon switch removed its intended
call on tutorial 01 memcpy and preserved PTX and exact output on GB10.

For the same GB10 softmax configuration, the compilation listener reported
median TTGIR stage times of 8.573 ms by default and 7.930 ms with all seven
calls off. LLIR medians were 14.331 and 14.036 ms respectively. These are
stage times including artifact handling, measured over 12 forced compilations
per configuration after one warmup each, alternating order between pairs.
They do not isolate the cost of a single pass.

LLVM size preference measurements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With LLVM IR and code generation at level 3, the same GB10 tutorial 03
matmul configuration matched PyTorch at all size levels. Explicit level 0
matched the default PTX and SASS. Times are medians of six ``do_bench``
medians (25 ms warmup and 100 ms measurement), rotating the order of the
three configurations. The smaller cubin showed no measurable speedup.

.. csv-table::
   :header: "Size level", "Cubin bytes", "Registers per thread", "GB10 time (µs)"

   Omitted,53832,142,20.48
   1,53832,142,20.48
   2,49624,140,20.48

Softmax LLVM IR contained the expected size attributes. Level 2 changed
PTX on GB10 and offline SM80 and reduced the GB10 cubin from 22,920 to
22,816 bytes. All levels matched PyTorch on GB10. Tutorial 07 libdevice
asin (98,432 FP32 elements, block size 1024) matched PyTorch exactly and
kept the same GB10 SASS at all levels.

Gluon canonicalization and default compatibility
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For tutorial 01 Gluon memcpy, MLIR reproducers confirmed that both frontend
calls used the requested settings when disabling each option individually
and all three together. GB10 output was exact and PTX matched the default
on GB10 and offline SM80. Running the Gluon pass on ``test/Triton/combine.mlir``
with shape patterns disabled left 11 reshapes compared with 6 by default.

With the rebuilt native library held fixed, forced compilation using the
Python backend from ``390588ff63`` and the modified backend with ``dials={}``
produced identical TTGIR, LLVM IR, PTX and disassembled SASS for softmax and
Gluon memcpy on both targets. Softmax TTIR also matched. This comparison
checks Python option forwarding against the original binding signatures.

Select and branch observations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All four combinations verified on ``test/TritonGPU/combine-select-if.mlir``.
In ``users_in_if``, the default merged both selects. With only branch
simplification disabled, the select used inside the branch remained and the
other became an additional result. Disabling merging retained both selects.
The branch multiplication used the true operand only with simplification on.

All combinations preserved GB10 softmax and Gluon memcpy results and PTX.
Offline SM80 softmax PTX also matched. Gluon reproducers showed both switches
on the frontend and LLIR calls.

.. _autodial-pipeline:

CUDA MLIR pipeline customization
--------------------------------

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
   pipeline["ttir"] = pipeline["ttir"].replace("triton-combine", "cse,triton-combine", 1)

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
raises ``TypeError``. The launch can still supply ``dials`` and ``named_layouts``.
For direct compilation, pass the stage dictionary explicitly with the source:

.. code-block:: python


   compiled = triton.compile(src, target=target, options=dict(options, pipeline=pipeline))

Only TTIR is replaced here. The backend still builds TTGIR and LLIR
using launch options. If you change a TTIR dial after export, regenerate
the TTIR string to include that change. A supplied stage string is final.

For ``@gluon.jit(pipeline=pipeline)``, import ``Language`` from ``triton.backends.compiler`` and call
``backend.get_default_pipeline(options, language=Language.GLUON)``.
Regenerate the text when changing targets, compiler options, plugins or
instrumentation. An autotuned kernel shares one decorator pipeline across
configurations. Only replace stages compatible with every configuration.

Stage reference
~~~~~~~~~~~~~~~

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

Pipeline change history
~~~~~~~~~~~~~~~~~~~~~~~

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
