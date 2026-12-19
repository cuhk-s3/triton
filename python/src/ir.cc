#include "mlir/CAPI/IR.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/Pass.h"

#include <cstring>
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <optional>

#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Transforms/LocationSnapshot.h"

#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Gluon/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "triton/Tools/PluginUtils.h"
#include "triton/Tools/Sys/Dump.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/SourceMgr.h"
#include <memory>
#include <stdexcept>

namespace {

namespace py = nanobind;
using namespace mlir;
using namespace triton;
namespace ttg = triton::gpu;
namespace ttng = triton::nvidia_gpu;

// Show MLIR diagnostics at their Python source locations. The source manager
// must outlive the diagnostic handler that refers to it.
struct TritonSourceMgrDiagnosticHandler : private llvm::SourceMgr,
                                          public SourceMgrDiagnosticHandler {
  explicit TritonSourceMgrDiagnosticHandler(MLIRContext *ctx)
      : SourceMgrDiagnosticHandler(*this, ctx, llvm::errs()), context(ctx),
        printOperations(ctx->shouldPrintOpOnDiagnostic()),
        printStacktraces(ctx->shouldPrintStackTraceOnDiagnostic()) {
    auto settings = triton::tools::getStrEnv("MLIR_ENABLE_DIAGNOSTICS");
    llvm::SmallVector<StringRef, 4> options;
    StringRef(settings).split(options, ',');
    bool remarks = llvm::is_contained(options, "remarks");
    bool warnings = remarks || llvm::is_contained(options, "warnings");
    bool stacktraces = llvm::is_contained(options, "stacktraces");
    context->printOpOnDiagnostic(llvm::is_contained(options, "operations"));
    context->printStackTraceOnDiagnostic(stacktraces);
    if (stacktraces && context->isMultithreadingEnabled()) {
      context->disableMultithreading();
      restoreThreading = true;
    }

    setHandler([this, warnings, remarks](Diagnostic &diag) {
      auto severity = diag.getSeverity();
      if (severity == DiagnosticSeverity::Note)
        return failure();
      if ((severity == DiagnosticSeverity::Warning && !warnings) ||
          (severity == DiagnosticSeverity::Remark && !remarks))
        return success();
      emitDiagnostic(diag);
      return success();
    });
  }

  ~TritonSourceMgrDiagnosticHandler() {
    context->printOpOnDiagnostic(printOperations);
    context->printStackTraceOnDiagnostic(printStacktraces);
    if (restoreThreading)
      context->enableMultithreading();
  }

private:
  MLIRContext *context;
  bool printOperations;
  bool printStacktraces;
  bool restoreThreading = false;
};

// Allow dump a reproducer in the console on crash.
struct ConsoleReproducerStream : public mlir::ReproducerStream {
  ~ConsoleReproducerStream() override {}

  StringRef description() override {
    return "std::errs, please share the reproducer above with Triton project.";
  }
  raw_ostream &os() override { return llvm::errs(); }
};

ReproducerStreamFactory makeConsoleReproducer() {
  return [](std::string &error) -> std::unique_ptr<ReproducerStream> {
    return std::make_unique<ConsoleReproducerStream>();
  };
}

OpPrintingFlags getOpPrintingFlags() {
  auto printingFlags = OpPrintingFlags();
  printingFlags.enableDebugInfo();
  printingFlags.printNameLocAsPrefix(true);
  return printingFlags;
}

py::list getTensorDescMetadata(ModuleOp &mod) {
  TritonSourceMgrDiagnosticHandler handler(mod.getContext());

  py::list result;
  triton::FuncOp kernelFunc;
  mod.walk([&](triton::FuncOp func) {
    if (triton::isKernel(func)) {
      kernelFunc = func;
      return WalkResult::interrupt();
    }
    return WalkResult::skip();
  });
  assert(kernelFunc);

  for (auto [i, arg] : llvm::enumerate(kernelFunc.getArguments())) {
    auto descTy = dyn_cast<TensorDescInterface>(arg.getType());
    if (!descTy)
      continue;

    bool isIm2Col = isa<ttng::TensorDescIm2ColType>(arg.getType());
    auto encoding = descTy.getSharedLayout();

    py::dict metadata;
    if (isa<ttg::NVMMASharedEncodingAttr>(encoding)) {
      auto mmaEncoding = dyn_cast<ttg::NVMMASharedEncodingAttr>(encoding);
      auto swizzle = ttng::getTMASwizzleMode(arg.getLoc(), descTy);
      auto elemType = ttng::getTMAElementType(arg.getLoc(), descTy);
      if (failed(swizzle) || failed(elemType))
        throw py::type_error("invalid TMA descriptor type");
      auto tmaMode = isIm2Col ? ttg::TMAMode::Im2Col : ttg::TMAMode::Tiled;
      auto blockSize =
          ttng::getTMABlockShape(descTy, /*packedSize=*/false, tmaMode);
      metadata["swizzle"] = *swizzle;
      metadata["elem_size"] =
          descTy.getElementType().getIntOrFloatBitWidth() / 8;
      metadata["elem_type"] = *elemType;
      metadata["block_size"] =
          std::vector<int>(blockSize.begin(), blockSize.end());
      metadata["fp4_padded"] = mmaEncoding && mmaEncoding.getFp4Padded();
      metadata["is_im2col"] = isIm2Col;
    } else {
      auto blockShape = descTy.getShape();
      metadata["block_size"] =
          std::vector<int>(blockShape.begin(), blockShape.end());
      metadata["elem_bits"] = descTy.getElementType().getIntOrFloatBitWidth();

      if (auto paddedEnc =
              dyn_cast_if_present<ttg::PaddedSharedEncodingAttr>(encoding)) {
        py::list intervalPaddingPairs;
        for (auto [interval, padding] : llvm::zip_equal(
                 paddedEnc.getIntervals(), paddedEnc.getPaddings())) {
          py::list pair;
          pair.append(interval);
          pair.append(padding);
          intervalPaddingPairs.append(pair);
        }
        metadata["interval_padding_pairs"] = intervalPaddingPairs;
      }
    }
    result.append(std::move(metadata));
  }
  return result;
}

} // anonymous namespace

/*****************************************************************************/
/* Python bindings for ir                                                    */
/*****************************************************************************/
void init_triton_ir(py::module_ &m) {
  static std::vector<mlir::triton::plugin::TritonPlugin> plugins;
  m.def(
      "extend_dialects_with",
      [](const std::string &libPath) {
        // Load the plugin library.
        auto pluginOrErr = mlir::triton::plugin::TritonPlugin::load(libPath);
        if (!pluginOrErr) {
          std::string errMsg = llvm::toString(pluginOrErr.takeError());
          throw std::runtime_error(errMsg);
        }
        auto plugin = std::move(*pluginOrErr);

        // Store the plugin for subsequent calls to `register_dialects`.
        plugins.push_back(std::move(plugin));
      },
      "Given a path to a Triton extension, register any dialects to be loaded "
      "in `register_dialects`.");

  m.def("register_dialects", [](MlirDialectRegistry handle) {
    auto &registry = *unwrap(handle);
    // Register plugin dialects.
    for (const auto &plugin : plugins) {
      plugin.registerDialects(registry);
    }

    registry.insert<TritonDialect, ::mlir::triton::gpu::TritonGPUDialect,
                    ::mlir::triton::instrument::TritonInstrumentDialect,
                    ::mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect,
                    math::MathDialect, arith::ArithDialect, scf::SCFDialect,
                    ::mlir::gpu::GPUDialect, cf::ControlFlowDialect,
                    LLVM::LLVMDialect, mlir::ub::UBDialect,
                    mlir::triton::gluon::GluonDialect>();
    mlir::LLVM::registerInlinerInterface(registry);
    registerBuiltinDialectTranslation(registry);
    registerLLVMDialectTranslation(registry);
  });

  m.def("get_tensordesc_metadata", [](MlirModule module) {
    auto mod = unwrap(module);
    return getTensorDescMetadata(mod);
  });
  m.def("create_location_snapshot",
        [](MlirModule module, const std::string &fileName) {
          if (failed(generateLocationsFromIR(fileName, unwrap(module),
                                             getOpPrintingFlags())))
            throw std::runtime_error("Failed to create location snapshot");
        });
  m.def(
      "deduce_scale_factor",
      [](std::vector<int64_t> &lhs,
         std::optional<std::vector<int64_t>> &lhsScale, int lhsFormat,
         bool lhsKPack, std::vector<int64_t> &rhs,
         std::optional<std::vector<int64_t>> &rhsScale, int rhsFormat,
         bool rhsKPack) -> int32_t {
        int32_t scaleFactor = 0;
        std::string errMsg;
        if (failed(deduceScaleFactor(lhs, lhsScale,
                                     static_cast<ScaleDotElemType>(lhsFormat),
                                     lhsKPack, rhs, rhsScale,
                                     static_cast<ScaleDotElemType>(rhsFormat),
                                     rhsKPack, scaleFactor, errMsg)))
          throw std::runtime_error(errMsg);
        return scaleFactor;
      },
      py::arg("lhs"), py::arg("lhsScale").none(), py::arg("lhsFormat"),
      py::arg("lhsKPack"), py::arg("rhs"), py::arg("rhsScale").none(),
      py::arg("rhsFormat"), py::arg("rhsKPack"));

  m.def("enable_debug", [](MlirPassManager pm) -> bool {
    auto &self = *unwrap(pm);
    auto *context = self.getContext();
    bool haveDump = ::triton::tools::getBoolEnv("MLIR_ENABLE_DUMP");
    std::string funcToDump;
    if (!haveDump) {
      funcToDump = triton::tools::getStrEnv("MLIR_ENABLE_DUMP");
      bool isEnvValueBool =
          triton::tools::isEnvValueBool(funcToDump).has_value();
      if (!funcToDump.empty() && !isEnvValueBool)
        haveDump = true;
    }
    if (haveDump) {
      context->disableMultithreading();
      auto printingFlags = getOpPrintingFlags();
      auto printAlways = [funcToDump](Pass *, Operation *op) -> bool {
        if (funcToDump.empty())
          return true;
        if (auto mod = dyn_cast<mlir::ModuleOp>(op)) {
          return mod.lookupSymbol(funcToDump);
        }
        if (auto func = dyn_cast<triton::FuncOp>(op)) {
          return SymbolTable::getSymbolName(func).getValue() == funcToDump;
        }

        return false;
      };
      self.enableIRPrinting(
          /*shouldPrintBeforePass=*/printAlways,
          /*shouldPrintAfterPass=*/printAlways,
          /*printModuleScope=*/true,
          /*printAfterOnlyOnChange=*/false,
          /*printAfterOnlyOnFailure*/ true,
          ::mlir::triton::tools::mlirDumpsOrDbgs(), printingFlags);
    }
    return haveDump;
  });

  py::class_<TritonSourceMgrDiagnosticHandler>(m, "_SourceDiagnostics")
      .def(
          "__init__",
          [](TritonSourceMgrDiagnosticHandler *self, MlirContext ctx) {
            new (self) TritonSourceMgrDiagnosticHandler(unwrap(ctx));
          },
          py::keep_alive<1, 2>());

  m.def("enable_reproducer", [](MlirPassManager pm, MlirModule module,
                                const std::string &stage) {
    auto mod = unwrap(module);
    auto &manager = *unwrap(pm);
    if (manager.getContext() != mod.getContext())
      throw py::value_error("PassManager and module must share a context");

    auto path = triton::tools::getStrEnv("TRITON_REPRODUCER_PATH");
    if (path.empty()) {
      manager.enableCrashReproducerGeneration(makeConsoleReproducer());
      return;
    }
    if (path != "-")
      path += "." + stage + ".repro.mlir";

    // Save the complete pipeline now and a local reproducer if a pass crashes.
    makeReproducer(manager.getOpAnchorName(), manager.getPasses(),
                   mod.getOperation(), path);
    mod.getContext()->disableMultithreading();
    manager.enableCrashReproducerGeneration(path, /*genLocalReproducer=*/true);
  });
}

namespace {

bool str_eq_ignore_case(const char *s1, const char *s2, int n) {
  for (int i = 0; i < n; ++i) {
    if (tolower(s1[i]) != s2[i])
      return false;
  }
  return true;
}

bool is_truthy(char *str) {
  int len = strnlen(str, 5);
  if (len > 4)
    return false;
  switch (len) {
  case 1:
    return str[0] == '1' || tolower(str[0]) == 'y';
  case 2:
    return str_eq_ignore_case(str, "on", len);
  case 3:
    return str_eq_ignore_case(str, "yes", len);
  case 4:
    return str_eq_ignore_case(str, "true", len);
  default:
    return false;
  }
}

PyObject *py_getenv(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
  if (!(nargs == 1 || nargs == 2)) {
    PyErr_SetString(PyExc_TypeError, "getenv expected 1 or 2 arguments");
    return NULL;
  }
  PyObject *name = args[0];
  PyObject *default_val = nargs == 2 ? args[1] : Py_None;
  if (!PyUnicode_CheckExact(name)) {
    PyErr_SetString(PyExc_TypeError, "name must be a string");
    return NULL;
  }
  Py_ssize_t name_size;
  const char *name_cstr = PyUnicode_AsUTF8AndSize(name, &name_size);
  if (!name_cstr)
    return NULL;
  char *env_val = getenv(name_cstr);
  if (!env_val) {
    Py_INCREF(default_val);
    return default_val;
  }
  return PyUnicode_FromString(env_val);
}

PyObject *py_getenv_bool(PyObject *self, PyObject *const *args,
                         Py_ssize_t nargs) {
  if (nargs != 2) {
    PyErr_SetString(PyExc_TypeError, "getenv_bool expected 2 arguments");
    return NULL;
  }
  PyObject *name = args[0];
  PyObject *default_val = args[1];
  if (!PyUnicode_CheckExact(name)) {
    PyErr_SetString(PyExc_TypeError, "name must be a string");
    return NULL;
  }
  Py_ssize_t name_size;
  const char *name_cstr = PyUnicode_AsUTF8AndSize(name, &name_size);
  if (!name_cstr)
    return NULL;
  char *env_val = getenv(name_cstr);
  PyObject *res = default_val;
  if (env_val) {
    res = is_truthy(env_val) ? Py_True : Py_False;
  }
  Py_INCREF(res);
  return res;
}

PyMethodDef ModuleMethods[] = {
    {"getenv", (PyCFunction)py_getenv, METH_FASTCALL, NULL},
    {"getenv_bool", (PyCFunction)py_getenv_bool, METH_FASTCALL, NULL},
    {NULL, NULL, 0, NULL} // sentinel
};

} // namespace

void init_triton_env_vars(py::module_ &m) {
  m.def("get_cache_invalidating_env_vars",
        []() -> std::map<std::string, std::string> {
          std::map<std::string, std::string> ret;
          for (const auto &envVar : CACHE_INVALIDATING_ENV_VARS) {
            auto strVal = triton::tools::getStrEnv(envVar);
            if (strVal.empty())
              continue;
            auto boolV = triton::tools::isEnvValueBool(strVal);
            if (boolV.has_value())
              ret[envVar] = boolV.value() ? "true" : "false";
            else
              ret[envVar] = strVal;
          }
          return ret;
        });
  PyModule_AddFunctions(m.ptr(), ModuleMethods);
}
