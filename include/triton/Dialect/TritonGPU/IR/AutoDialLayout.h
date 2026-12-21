#ifndef TRITON_DIALECT_TRITONGPU_IR_AUTODIALLAYOUT_H
#define TRITON_DIALECT_TRITONGPU_IR_AUTODIALLAYOUT_H

#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::gpu {
inline constexpr llvm::StringLiteral kAutoDialLayout = "ttg.autodial_layout";

template <typename Layout> Layout getAutoDialLayout(Operation *op) {
  auto layout = op->getAttrOfType<Layout>(kAutoDialLayout);
  if (layout)
    op->emitRemark() << "using AutoDial layout " << layout;
  return layout;
}

/// Copy the assignment to the equivalent operation, not its conversions.
void copyAutoDialLayout(Operation *from, Operation *to);

} // namespace mlir::triton::gpu
#endif
