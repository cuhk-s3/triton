#ifndef TRITON_DIALECT_TRITONGPU_TRANSFORMS_PASSES_H_
#define TRITON_DIALECT_TRITONGPU_TRANSFORMS_PASSES_H_

#include "mlir/Pass/Pass.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

#include <map>
#include <memory>

namespace llvm::json {
class Array;
}

namespace mlir {
namespace triton {
namespace gpu {

// Generate the pass class declarations.
#define GEN_PASS_DECL
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

std::unique_ptr<Pass>
createTracedLayoutPass(std::map<unsigned, unsigned> choices,
                       std::map<std::string, std::string> namedLayouts,
                       std::shared_ptr<llvm::json::Array> decisions);

/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

} // namespace gpu
} // namespace triton
} // namespace mlir
#endif
