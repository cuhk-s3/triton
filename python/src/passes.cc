#include "mlir/Conversion/Passes.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/Pass.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Membar.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Dialect/Gluon/Transforms/Passes.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonInstrument/Transforms/Passes.h"
#include "triton/Target/LLVMIR/Passes.h"
#include "triton/Tools/PluginUtils.h"
#include "llvm/Support/JSON.h"
#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <string>

namespace py = nanobind;

namespace {

void init_triton_analysis(py::module_ &m) {
  py::class_<mlir::ModuleAllocation>(m, "allocation")
      .def(py::init<mlir::ModuleOp>());
  py::class_<mlir::ModuleMembarAnalysis>(m, "membar")
      .def(py::init<mlir::ModuleAllocation &>())
      .def("run", [](mlir::ModuleMembarAnalysis &analysis) { analysis.run(); });
}

void init_autodial(py::module_ &m) {
  using namespace mlir;
  using namespace mlir::triton;
  using namespace mlir::triton::gpu;
  m.def("add_canonicalizer",
        [](MlirPassManager pm, bool topDown, const std::string &regionSimplify,
           int64_t maxIterations, int64_t maxRewrites,
           bool cseBetweenIterations) {
          CanonicalizerPassOptions options;
          options.topDownProcessingEnabled = topDown;
          if (regionSimplify == "disabled")
            options.regionSimplifyLevel = GreedySimplifyRegionLevel::Disabled;
          else if (regionSimplify == "normal")
            options.regionSimplifyLevel = GreedySimplifyRegionLevel::Normal;
          else if (regionSimplify == "aggressive")
            options.regionSimplifyLevel = GreedySimplifyRegionLevel::Aggressive;
          else
            throw py::value_error("invalid canonicalizer region "
                                  "simplification");
          options.maxIterations = maxIterations;
          options.maxNumRewrites = maxRewrites;
          options.cseBetweenIterations = cseBetweenIterations;
          unwrap(pm)->addPass(createCanonicalizerPass(std::move(options)));
        });
  m.def(
      "add_traced_layout_pass",
      [](MlirPassManager pm, std::map<unsigned, unsigned> choices,
         std::map<std::string, std::string> namedLayouts) {
        auto decisions = std::make_shared<llvm::json::Array>();
        unwrap(pm)->addPass(createTracedLayoutPass(
            std::move(choices), std::move(namedLayouts), decisions));
        // Read the decisions only after the pass manager has run.
        return py::cpp_function([decisions]() {
          std::string text;
          llvm::raw_string_ostream os(text);
          os << llvm::json::Value(llvm::json::Array(*decisions));
          return text;
        });
      },
      py::arg("pm"), py::arg("choices"),
      py::arg("named_layouts") = std::map<std::string, std::string>{});
  m.def("add_combine", [](MlirPassManager pm, bool selectMaskedLoad,
                          bool addPtr, bool reshapeReduce) {
    unwrap(pm)->addPass(
        createTritonCombineOps({selectMaskedLoad, addPtr, reshapeReduce}));
  });
  m.def("add_reorder_broadcast", [](MlirPassManager pm, bool moveBroadcast,
                                    bool moveSplat, bool canonicalizeShapes) {
    unwrap(pm)->addPass(createTritonReorderBroadcast(
        {moveBroadcast, moveSplat, canonicalizeShapes}));
  });
  m.def("add_loop_unroll", [](MlirPassManager pm, int factor) {
    unwrap(pm)->addPass(createTritonLoopUnroll({factor}));
  });
  m.def("add_triton_licm", [](MlirPassManager pm, bool pure, bool loads) {
    unwrap(pm)->addPass(createTritonLoopInvariantCodeMotion({pure, loads}));
  });
  m.def("add_loop_aware_cse", [](MlirPassManager pm, bool pre, bool post) {
    unwrap(pm)->addPass(createTritonLoopAwareCSE({pre, post}));
  });
  m.def("add_coalesce", [](MlirPassManager pm, int width) {
    unwrap(pm)->addPass(createTritonGPUCoalesce({width}));
  });
  m.def("add_optimize_partition_warps", [](MlirPassManager pm, int width) {
    unwrap(pm)->addPass(createTritonGPUOptimizePartitionWarps({width}));
  });
  m.def("add_combine_tensor_select_and_if",
        [](MlirPassManager pm, bool simplify, bool merge) {
          unwrap(pm)->addPass(
              createTritonGPUCombineTensorSelectAndIf({simplify, merge}));
        });
  m.def("add_gluon_canonicalizer",
        [](MlirPassManager pm, bool eliminate, bool arithmetic, bool shapes) {
          unwrap(pm)->addPass(
              gluon::createGluonCanonicalize({eliminate, arithmetic, shapes}));
        });
}

void init_plugin_passes(py::module_ &m) {
  auto m_ptr = std::make_shared<py::module_>(m);
  m.def(
      "extend_with",
      [m_ptr](const std::string &path) {
        // Load the plugin library.
        auto pluginOrErr = mlir::triton::plugin::TritonPlugin::load(path);
        if (!pluginOrErr) {
          std::string errMsg = llvm::toString(pluginOrErr.takeError());
          throw std::runtime_error(errMsg);
        }
        auto plugin = std::move(*pluginOrErr);
        plugin.registerPasses();

        // Extend this submodule with the passes defined in the plugin.
        py::gil_scoped_acquire acquire;
        for (const auto &pass : plugin.listPasses()) {
          std::string wrapped = std::string("add_") + pass.name;
          m_ptr->def(
              wrapped.c_str(),
              [pass](MlirPassManager pm, std::vector<std::string> args) {
                pass.addPass(unwrap(pm), args);
              },
              py::arg("pm"), py::arg("args") = std::vector<std::string>());
        }
      },
      "Given a path to a Triton extension, load it and create `add_*` "
      "functions for each pass.");
}

} // namespace

void init_triton_passes(py::module_ &m) {
  // Register the pipelines exposed by libtriton for PassManager.parse/add.
  mlir::registerTransformsPasses();
  mlir::registerSCFToControlFlowPass();
  mlir::registerConvertControlFlowToLLVMPass();
  mlir::registerConvertIndexToLLVMPass();
  mlir::registerArithToLLVMConversionPass();
  mlir::registerConvertNVVMToLLVMPass();
  mlir::registerReconcileUnrealizedCastsPass();
  mlir::triton::registerTritonPasses();
  mlir::triton::registerTritonToTritonGPUPasses();
  mlir::triton::gpu::registerTritonGPUPasses();
  mlir::triton::gpu::registerTritonGPUToLLVMPasses();
  mlir::triton::instrument::registerTritonInstrumentPasses();
  mlir::triton::gluon::registerGluonPasses();
  mlir::registerLLVMIRPasses();

  auto autodial = m.def_submodule("autodial");
  init_autodial(autodial);
  auto analysis_m = m.def_submodule("analysis");
  init_triton_analysis(analysis_m);
  auto plugin_m = m.def_submodule("plugin");
  init_plugin_passes(plugin_m);
}
