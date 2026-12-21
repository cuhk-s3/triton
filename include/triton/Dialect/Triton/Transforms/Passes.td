#ifndef TRITON_PASSES
#define TRITON_PASSES

include "mlir/Pass/PassBase.td"

def AutoDialTransform : Pass<"autodial-transform", "mlir::ModuleOp"> {
  let summary = "Apply an inline Transform dialect module";
  let options = [
    Option<"script", "script", "std::string", "", "Inline Transform module">,
    Option<"entryPoint", "entry-point", "std::string",
           [{"__transform_main"}],
           "Name of the transform.named_sequence to execute, without @">
  ];
  let dependentDialects = ["mlir::transform::TransformDialect"];
}

def TritonCombineOps : Pass</*cli-arg*/"triton-combine", /*Op*/"mlir::ModuleOp"> {
  let summary = "combine ops";
  let description = [{
    This pass aims to optimize the five following patterns:
    - `dot(a, b, 0) + c => dot(a, b, c)`

    - `addptr(addptr(ptr, idx0), idx1) => addptr(ptr, AddI(idx0, idx1))`

    - `select(cond, load(ptrs, broadcast(cond), ???), other) =>
         load(ptrs, broadcast(cond), other)`

    - `broadcast(constant) => reshaped_constant`
    - `torch.sum(x[:,:,None].expand(-1,-1,n) * y[None,:,:].expand(m,-1,-1),1)
       => dot(x,y,splat(0))`
  }];

  let options = [
    Option<"combineSelectMaskedLoad", "combine-select-masked-load", "bool", "true",
           "Fold a select into a masked load with the same condition">,
    Option<"combineAddPtr", "combine-addptr", "bool", "true",
           "Combine compatible nested pointer offsets">,
    Option<"combineReshapeReduce", "combine-reshape-reduce", "bool", "true",
           "Allow reordering 1D reshapes used only by reductions or histograms">
  ];

  let dependentDialects = ["mlir::arith::ArithDialect"];
}

def TritonReorderBroadcast : Pass</*cli-arg*/"triton-reorder-broadcast", /*Op*/"mlir::ModuleOp"> {
  let summary = "Moves broadcast and splat after elementwise operations";
  let description = [{
    The purpose of this pass is to transform:
      - `elementwise(broadcast(a)) => broadcast(elementwise(a))`
      - `elementwise(splat(a), splat(b), ...) => splat(elementwise(a, b, ...))`
    In the event of a match, the broadcast (or splat) operation is delayed
    and performed after the ElementWise operation.
  }];

  let options = [
    Option<"moveBroadcast", "move-broadcast", "bool", "true",
           "Move compatible broadcasts after elementwise operations">,
    Option<"moveSplat", "move-splat", "bool", "true",
           "Move splats after elementwise operations">,
    Option<"canonicalizeShapes", "canonicalize-shapes", "bool", "true",
           "Include broadcast, expand_dims and reshape canonicalization patterns">
  ];

  let dependentDialects = ["mlir::triton::TritonDialect"];
}

def TritonRewriteTensorDescriptorToPointer : Pass</*cli-arg*/"triton-rewrite-tensor-descriptor-to-pointer", /*Op*/"mlir::ModuleOp"> {
  let summary = "Rewrite load/stores of tensor descriptors into pointer load/stores";
  let description = [{
    This pass rewrites all load/store semantics initiated by a `tt.make_tensor_descriptor` into pointer semantics. After
    this pass, `tt.make_tensor_descriptor`  will disappear, and it generates logics to compute the pointer/mask/other
    for each load/store.
  }];

  let dependentDialects = ["mlir::triton::TritonDialect"];
}

def TritonLoopUnroll : Pass</*cli-arg*/"triton-loop-unroll", /*Op*/"mlir::ModuleOp"> {
  let summary = "Loop unroller";
  let description = [{
    Unroll scf.for loops according to tt.loop_unroll_factor. Loops without
    this attribute use the default factor. A factor of one skips unrolling.
  }];

  let options = [
    Option<"defaultUnrollFactor", "default-unroll-factor", "int", "1",
           "Unroll factor for loops without tt.loop_unroll_factor">
  ];

  let dependentDialects = ["mlir::triton::TritonDialect"];
}

def TritonLoopInvariantCodeMotion : Pass</*cli-arg*/"triton-licm", /*Op*/"mlir::ModuleOp"> {
  let summary = "MLIR's LICM plus hoist load ops out of loops with masks.";
  let description = [{
    This pass uses MLIR's LICM pass as base. Additionally, it hoists load ops
    out of scf.for loops that consist of pure/read-only ops. It generates
    a trip-count check to guard hoisted loads.
  }];

  let options = [
    Option<"hoistPure", "hoist-pure", "bool", "true",
           "Hoist speculatable operations without memory effects">,
    Option<"hoistLoads", "hoist-loads", "bool", "true",
           "Hoist eligible invariant loads">
  ];

  let dependentDialects = ["mlir::triton::TritonDialect"];
}

def TritonLoopAwareCSE : Pass<"triton-loop-aware-cse", "mlir::ModuleOp"> {
  let summary = "CSE within loop bodies";

  let description = [{
    The `triton-loop-aware-cse` pass performs recursive common subexpression
    elimination within loop bodies. Unlike regular CSE, which is a single-pass
    greedy algorithm, this pass can recursively eliminate loop iteration
    arguments and subcomputations that always have the same value.
  }];

  let options = [
    Option<"preCSE", "pre-cse", "bool", "true",
           "Run ordinary CSE before comparing loop iteration arguments">,
    Option<"postCSE", "post-cse", "bool", "true",
           "Run ordinary CSE after merging loop iteration arguments">
  ];
}

#endif
