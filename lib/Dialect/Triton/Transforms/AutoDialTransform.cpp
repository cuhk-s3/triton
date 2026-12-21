#include "mlir/Dialect/Transform/IR/TransformOps.h"
#include "mlir/Dialect/Transform/Transforms/TransformInterpreterUtils.h"
#include "mlir/Parser/Parser.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"

namespace mlir::triton {

#define GEN_PASS_DEF_AUTODIALTRANSFORM
#include "triton/Dialect/Triton/Transforms/Passes.h.inc"

namespace {
struct AutoDialTransform : impl::AutoDialTransformBase<AutoDialTransform> {
  using AutoDialTransformBase::AutoDialTransformBase;

  void runOnOperation() override {
    auto module = parseSourceString<ModuleOp>(script.getValue(), &getContext());
    if (!module) {
      return signalPassFailure();
    }

    auto entry =
        module->lookupSymbol<transform::NamedSequenceOp>(entryPoint.getValue());
    if (!entry) {
      module->emitError("expected transform.named_sequence @")
          << entryPoint.getValue();
      return signalPassFailure();
    }
    if (failed(transform::applyTransformNamedSequence(
            getOperation(), entry, *module, transform::TransformOptions())))
      signalPassFailure();
  }
};
} // namespace
} // namespace mlir::triton
