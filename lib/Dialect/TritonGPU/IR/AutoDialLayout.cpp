#include "triton/Dialect/TritonGPU/IR/AutoDialLayout.h"

namespace mlir::triton::gpu {

void copyAutoDialLayout(Operation *from, Operation *to) {
  if (auto requested = from->getAttr(kAutoDialLayout))
    to->setAttr(kAutoDialLayout, requested);
}

} // namespace mlir::triton::gpu
