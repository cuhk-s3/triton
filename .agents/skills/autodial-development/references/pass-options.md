# CUDA MLIR pass options

Supply stage text via decorator `dials={"pipeline": stages}`. LLVM and
assembler controls are listed in [CUDA interfaces](interface-changes.md).

Locate each definition under `include/triton/Dialect/<dialect>/Transforms/Passes.td` in Triton, TritonGPU or Gluon. Confirm the actual stage and occurrence with get_default_pipeline and the installed build's `triton-opt --help`. Keep nested pipelines intact. Separate passes with commas and options with spaces, for example `triton-licm{hoist-loads=false}`.

## Native options

These switches expose previously fixed pass behavior. Boolean options default to true and accept true or false. The sole integer, `default-unroll-factor`, accepts positive values, defaults to 1 and yields to explicit loop attributes. Suggested manual comparisons are both boolean values or factors 1, 2 and 4. Repeated passes can be edited independently. The LLIR Gluon canonicalization entry applies during ConSan instrumentation.

| Pass | TableGen definition | Possible stages | Options |
| --- | --- | --- | --- |
| `triton-combine` | `TritonCombineOps` | ttir | `combine-select-masked-load`, `combine-addptr`, `combine-reshape-reduce` |
| `triton-reorder-broadcast` | `TritonReorderBroadcast` | ttir | `move-broadcast`, `move-splat`, `canonicalize-shapes` |
| `triton-loop-unroll` | `TritonLoopUnroll` | ttir | `default-unroll-factor` |
| `triton-licm` | `TritonLoopInvariantCodeMotion` | ttgir | `hoist-pure`, `hoist-loads` |
| `triton-loop-aware-cse` | `TritonLoopAwareCSE` | ttgir / gluon | `pre-cse`, `post-cse` |
| `tritongpu-combine-tensor-select-and-if` | `TritonGPUCombineTensorSelectAndIf` | ttgir / gluon / llir | `simplify-branch-uses`, `merge-tensor-selects` |
| `gluon-canonicalize` | `GluonCanonicalize` | gluon / instrumented llir | `eliminate-dead-iter-args`, `canonicalize-arith`, `canonicalize-shapes` |

## Inline Transform

`autodial-transform` is an opt-in module pass at any module stage. The TableGen definition AutoDialTransform declares the Transform dialect dependency. The Triton Transforms CMake target builds AutoDialTransform.cpp, which parses the script as a module, resolves a named sequence and applies it to the payload. Parse, lookup and application errors signal pass failure.

| Option | Field | Type | Default | Accepted value and suggested trial |
| --- | --- | --- | --- | --- |
| `script` | `script` | string | Empty, must supply a module | Balanced Transform module with a named sequence. Start with CSE or inspection. |
| `entry-point` | `entryPoint` | string | `__transform_main` | Defined sequence name without @. Compare the default with an explicit matching name. |

## Evaluation

All entries are manual only. Native options aim to preserve semantics but can alter generated code. Transform scripts can change numerical behavior depending on the script and payload. Verify results before timing. Suggested trials are unmeasured. Keep target-specific policies unchanged.

## Preferred layouts

`ttg.autodial_layout` is an optional operation attribute defined by the TritonGPU AutoDialLayout helper. Use native Transform annotation in `autodial-transform`. No new pass option or JIT key is required. Manual only, absent by default. Each decision uses its assigned encoding when present and infers a default otherwise. Native propagation can insert conversions. Unsatisfiable assignments fail the pass. Check floating-point results and generated code.

| Decision | Attribute type and applicability | Suggested trial |
| --- | --- | --- |
| TritonDotPattern | Blocked accumulator in TTIR conversion | Change per-thread tile |
| buildCoalescedEncoding | Blocked load/store in Triton or Gluon coalescing | Vary order at fixed warp count |
| createMMAEncodingForDot | Compatible rank-two MMA v2 dot | Redistribute warps at fixed instruction shape |
| LayoutPropagation and memory preferences | Blocked accesses and pure elementwise ops, compatible swizzled shared direct allocations | Compare repeated propagation and final conversions |
