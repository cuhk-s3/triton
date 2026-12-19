#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <stdexcept>

#include "mlir/CAPI/IR.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Types.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "third_party/amd/lib/TritonAMDGPUToLLVM/TargetInfo.h"
#include "third_party/amd/lib/TritonAMDGPUTransforms/Utility.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Gluon/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/IR/Types.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
namespace py = nanobind;
namespace tt = triton;
namespace ttg = triton::gpu;
namespace ttng = triton::nvidia_gpu;
namespace gluon = mlir::triton::gluon;
namespace ttag = mlir::triton::amdgpu;

namespace {

std::vector<std::vector<int32_t>>
getCgaLayoutBases(ttg::CGAEncodingAttr layout) {
  std::vector<std::vector<int32_t>> result;
  auto ctx = layout.getContext();
  auto block = StringAttr::get(ctx, "block");
  const auto &basesMap = layout.getLinearLayout().getBases();
  auto it = basesMap.find(block);
  assert(it != basesMap.end());
  return it->second;
}

struct GluonLayouts {
  py::handle AutoLayout;
  py::handle CoalescedLayout;
  py::handle BlockedLayout;
  py::handle SliceLayout;
  py::handle DistributedLinearLayout;
  py::handle DotOperandLayout;
  py::handle NVMMADistributedLayout;
  py::handle RubinTensorMemoryScalesLayout;
  py::handle TensorMemoryScalesLayout;
  py::handle TensorMemoryLayout;
  py::handle NVMMASharedLayout;
  py::handle SwizzledSharedLayout;
  py::handle SharedLinearLayout;
  py::handle AMDMFMALayout;
  py::handle AMDWMMALayout;
  py::handle PaddedSharedLayout;
  py::handle PartitionedSharedLayout;

  GluonLayouts() {
    auto layouts =
        py::module_::import_("triton.experimental.gluon.language._layouts");
    auto amdLayouts =
        py::module_::import_("triton.experimental.gluon.language.amd._layouts");
    auto blackwellLayouts = py::module_::import_(
        "triton.experimental.gluon.language.nvidia.blackwell");
    auto rubinLayouts =
        py::module_::import_("triton.experimental.gluon.language.nvidia.rubin");
    AutoLayout = py::object(layouts.attr("AutoLayout")).release();
    CoalescedLayout = py::object(layouts.attr("CoalescedLayout")).release();
    BlockedLayout = py::object(layouts.attr("BlockedLayout")).release();
    SliceLayout = py::object(layouts.attr("SliceLayout")).release();
    DistributedLinearLayout =
        py::object(layouts.attr("DistributedLinearLayout")).release();
    DotOperandLayout = py::object(layouts.attr("DotOperandLayout")).release();
    NVMMADistributedLayout =
        py::object(layouts.attr("NVMMADistributedLayout")).release();
    TensorMemoryScalesLayout =
        py::object(blackwellLayouts.attr("TensorMemoryScalesLayout")).release();
    RubinTensorMemoryScalesLayout =
        py::object(rubinLayouts.attr("TensorMemoryScalesLayout")).release();
    TensorMemoryLayout =
        py::object(blackwellLayouts.attr("TensorMemoryLayout")).release();
    NVMMASharedLayout = py::object(layouts.attr("NVMMASharedLayout")).release();
    SwizzledSharedLayout =
        py::object(layouts.attr("SwizzledSharedLayout")).release();
    SharedLinearLayout =
        py::object(layouts.attr("SharedLinearLayout")).release();
    AMDMFMALayout = py::object(amdLayouts.attr("AMDMFMALayout")).release();
    AMDWMMALayout = py::object(amdLayouts.attr("AMDWMMALayout")).release();
    PaddedSharedLayout =
        py::object(layouts.attr("PaddedSharedLayout")).release();
    auto cdna5Layouts = py::module_::import_(
        "triton.experimental.gluon.language.amd.cdna5._layouts");
    PartitionedSharedLayout =
        py::object(cdna5Layouts.attr("PartitionedSharedLayout")).release();

    auto core = py::module_::import_("triton.language.core");
  }
};

bool isConvertLayoutTrivial(RankedTensorType dstTy, Value value) {
  auto srcTy = cast<RankedTensorType>(value.getType());
  if (srcTy.getEncoding() == dstTy.getEncoding())
    return true;
  // Fail safe on unresolved layouts.
  if (isa<gluon::AutoEncodingAttr>(srcTy.getEncoding()))
    return false;
  if (isa<gluon::AutoEncodingAttr>(dstTy.getEncoding()))
    return false;

  // Check concrete layouts.
  triton::LinearLayout cvt = minimalCvtLayout(srcTy, dstTy);
  auto dims = llvm::to_vector(cvt.getInDimNames());
  return dims.empty() || (dims.size() == 1 && dims.front() == "register");
}

template <typename R>
std::vector<llvm::ValueTypeFromRangeType<R>> toStdVector(R &&range) {
  return {range.begin(), range.end()};
}

py::object layoutToGluon(Attribute layout, bool isRubin = false) {
  static GluonLayouts layouts;
  if (auto blocked = dyn_cast<ttg::BlockedEncodingAttr>(layout)) {
    auto cgaBases = getCgaLayoutBases(blocked.getCGALayout());
    return layouts.BlockedLayout(toStdVector(blocked.getSizePerThread()),
                                 toStdVector(blocked.getThreadsPerWarp()),
                                 toStdVector(blocked.getWarpsPerCTA()),
                                 toStdVector(blocked.getOrder()), cgaBases);
  } else if (auto sliced = dyn_cast<ttg::SliceEncodingAttr>(layout)) {
    return layouts.SliceLayout(sliced.getDim(),
                               layoutToGluon(sliced.getParent(), isRubin));
  } else if (auto linearEnc = dyn_cast<ttg::LinearEncodingTrait>(layout)) {
    const auto &ll = linearEnc.getLinearLayout();
    auto ctx = layout.getContext();
    auto kReg = mlir::StringAttr::get(ctx, "register");
    auto kLane = mlir::StringAttr::get(ctx, "lane");
    auto kWarp = mlir::StringAttr::get(ctx, "warp");
    auto kBlock = mlir::StringAttr::get(ctx, "block");
    return layouts.DistributedLinearLayout(
        ll.getBases().lookup(kReg), ll.getBases().lookup(kLane),
        ll.getBases().lookup(kWarp), ll.getBases().lookup(kBlock),
        toStdVector(ll.getOutDimSizes()));
  } else if (auto dotOp = dyn_cast<ttg::DotOperandEncodingAttr>(layout)) {
    return layouts.DotOperandLayout(dotOp.getOpIdx(),
                                    layoutToGluon(dotOp.getParent(), isRubin),
                                    dotOp.getKWidth());
  } else if (auto mma = dyn_cast<ttg::NvidiaMmaEncodingAttr>(layout)) {
    auto cgaBases = getCgaLayoutBases(mma.getCGALayout());
    return layouts.NVMMADistributedLayout(
        std::vector<unsigned>{mma.getVersionMajor(), mma.getVersionMinor()},
        toStdVector(mma.getWarpsPerCTA()), toStdVector(mma.getInstrShape()),
        cgaBases);
  } else if (auto nvmma = dyn_cast<ttg::NVMMASharedEncodingAttr>(layout)) {
    auto cgaLayout = nvmma.getCGALayout();
    auto cgaBases = getCgaLayoutBases(cgaLayout);
    return layouts.NVMMASharedLayout(nvmma.getSwizzlingByteWidth(),
                                     nvmma.getElementBitWidth(),
                                     cgaLayout.getRank(), nvmma.getTransposed(),
                                     nvmma.getFp4Padded(), cgaBases);
  } else if (auto swizzled =
                 dyn_cast<ttg::SwizzledSharedEncodingAttr>(layout)) {
    auto cgaBases = getCgaLayoutBases(swizzled.getCGALayout());
    return layouts.SwizzledSharedLayout(
        swizzled.getVec(), swizzled.getPerPhase(), swizzled.getMaxPhase(),
        toStdVector(swizzled.getOrder()), cgaBases);
  } else if (auto sharedLl = dyn_cast<ttg::SharedLinearEncodingAttr>(layout)) {
    const auto &ll = sharedLl.getLinearLayout();
    auto ctx = layout.getContext();
    auto kOffset = mlir::StringAttr::get(ctx, "offset");
    auto kBlock = mlir::StringAttr::get(ctx, "block");
    return layouts.SharedLinearLayout(
        toStdVector(ll.getBases().lookup(kOffset)),
        toStdVector(ll.getBases().lookup(kBlock)), sharedLl.getAlignment());
  } else if (auto autoEnc = dyn_cast<gluon::AutoEncodingAttr>(layout)) {
    return layouts.AutoLayout();
  } else if (auto autoEnc = dyn_cast<gluon::CoalescedEncodingAttr>(layout)) {
    return layouts.CoalescedLayout();
  } else if (auto amdMfma = dyn_cast<ttg::AMDMfmaEncodingAttr>(layout)) {
    auto cgaBases = getCgaLayoutBases(amdMfma.getCGALayout());
    return layouts.AMDMFMALayout(
        amdMfma.getVersion(), toStdVector(amdMfma.getInstrShape()),
        amdMfma.getIsTransposed(), toStdVector(amdMfma.getWarpsPerCTA()),
        amdMfma.getElementBitWidth(), toStdVector(amdMfma.getTilesPerWarp()),
        cgaBases);
  } else if (auto amdWmma = dyn_cast<ttg::AMDWmmaEncodingAttr>(layout)) {
    auto cgaBases = getCgaLayoutBases(amdWmma.getCGALayout());
    const auto &ctaLayout = amdWmma.getCtaLayout();
    auto ctx = layout.getContext();
    auto kReg = mlir::StringAttr::get(ctx, "register");
    auto kWarp = mlir::StringAttr::get(ctx, "warp");
    return layouts.AMDWMMALayout(
        amdWmma.getVersion(), amdWmma.getIsTransposed(),
        ctaLayout.getBases().lookup(kWarp), ctaLayout.getBases().lookup(kReg),
        toStdVector(amdWmma.getInstrShape()), cgaBases, amdWmma.getRank());
  } else if (auto paddedShared =
                 dyn_cast<ttg::PaddedSharedEncodingAttr>(layout)) {
    auto *ctx = paddedShared.getContext();
    std::vector<std::pair<unsigned, unsigned>> intervalPaddingPairs;
    for (auto [interval, padding] :
         llvm::zip(paddedShared.getIntervals(), paddedShared.getPaddings())) {
      intervalPaddingPairs.push_back({interval, padding});
    }
    auto kOffset = mlir::StringAttr::get(ctx, "offset");
    auto kBlock = mlir::StringAttr::get(ctx, "block");
    const auto &ll = paddedShared.getLinearComponent();
    auto outDims = llvm::to_vector(ll.getOutDimNames());

    auto ofstBases = ll.getBases().lookup(kOffset);
    auto ofstLL = triton::LinearLayout({{kOffset, ofstBases}}, outDims);
    auto blkLL = divideLeft(ll, ofstLL);
    assert(blkLL.has_value());
    auto blkBases = blkLL->getBases().lookup(kBlock);
    auto shape = toStdVector(ll.getOutDimSizes());
    return layouts.PaddedSharedLayout(intervalPaddingPairs, ofstBases, blkBases,
                                      shape);
  } else if (auto partitioned =
                 dyn_cast<ttg::PartitionedSharedEncodingAttr>(layout)) {
    py::object partitionLayout =
        layoutToGluon(partitioned.getPartitionLayout(), isRubin);
    return layouts.PartitionedSharedLayout(
        partitioned.getNumPartitions(), partitioned.getNumGroups(),
        partitioned.getPartitionDim(), partitionLayout);
  } else if (auto tmemScales =
                 dyn_cast<ttng::TensorMemoryScalesEncodingAttr>(layout)) {
    auto cgaLayout = getCgaLayoutBases(tmemScales.getCGALayout());
    if (isRubin) {
      const char *blockRepOrder =
          tmemScales.getBlockRepOrder() ==
                  ttng::TensorMemoryScalesBlockRepOrder::K_THEN_MN
              ? "kThenMn"
              : "mnThenK";
      return layouts.RubinTensorMemoryScalesLayout(cgaLayout, blockRepOrder);
    }
    return layouts.TensorMemoryScalesLayout(cgaLayout);
  } else if (auto tmem = dyn_cast<ttng::TensorMemoryEncodingAttr>(layout)) {
    return layouts.TensorMemoryLayout(
        std::vector<unsigned>{tmem.getBlockM(), tmem.getBlockN()},
        tmem.getColStride(), getCgaLayoutBases(tmem.getCGALayout()),
        tmem.getTwoCTAs(), tmem.getFp4Padded());
  }

  throw py::value_error("Unhandled encoding encountered");
}

template <typename CondT> void check(CondT &&cond, const char *msg) {
  if (!std::forward<CondT>(cond))
    throw py::value_error(msg);
}

} // namespace

void init_gluon_ir(py::module_ &m) {
  m.def("has_cga_broadcast", [](MlirType type) {
    return ttng::hasCGABroadcast(cast<ttg::MemDescType>(unwrap(type)));
  });
  m.def("infer_fp4_downcast_layout", [](MlirValue value, int axis) {
    auto src = unwrap(value);
    auto type = ttg::inferFpToFp4ResultType(
        cast<RankedTensorType>(src.getType()), axis, src.getLoc());
    check(succeeded(type), "cannot infer FP4 downcast layout");
    return layoutToGluon(type->getEncoding());
  });
  m.def("infer_reshape_layout", [](MlirValue value,
                                   const std::vector<int64_t> &shape,
                                   bool reorder, bool rubin) {
    auto src = unwrap(value);
    if (auto desc = dyn_cast<ttg::MemDescType>(src.getType())) {
      ttg::MemDescType result;
      check(succeeded(ttg::MemDescReshapeOp::inferReturnTypes(
                src.getContext(), src.getLoc(), desc, shape, result)),
            "cannot infer descriptor reshape layout");
      return layoutToGluon(result.getEncoding(), rubin);
    }
    auto type = cast<RankedTensorType>(src.getType());
    auto enc = type.getEncoding();
    Attribute layout;
    check(
        succeeded(cast<tt::DialectInferLayoutInterface>(&enc.getDialect())
                      ->inferReshapeOpEncoding(type.getShape(), enc, shape,
                                               layout, reorder, src.getLoc())),
        "cannot infer reshape layout");
    return layoutToGluon(layout, rubin);
  });
  m.def("infer_join_layout", [](MlirValue value) {
    auto src = unwrap(value);
    auto type = cast<RankedTensorType>(src.getType());
    auto enc = type.getEncoding();
    Attribute layout;
    check(succeeded(cast<tt::DialectInferLayoutInterface>(&enc.getDialect())
                        ->inferDefaultJoinOpEncoding(
                            enc, layout, type.getShape(), src.getLoc())),
          "cannot infer join layout");
    return layoutToGluon(layout);
  });
  m.def("infer_fp4_layout", [](MlirValue value, MlirType element, int axis) {
    auto src = unwrap(value);
    auto type =
        ttg::inferFp4ToFpResultType(cast<RankedTensorType>(src.getType()),
                                    unwrap(element), axis, src.getLoc());
    check(succeeded(type), "cannot infer packed FP4 layout");
    return layoutToGluon(type->getEncoding());
  });
  m.def(
      "to_linear_layout",
      [](bool rubin, MlirAttribute raw,
         std::vector<int64_t> &shape) -> py::object {
        auto layout = unwrap(raw);
        auto ctx = layout.getContext();
        auto linearLayout = ttg::toLinearLayout(shape, layout);

        if (isa<ttg::DistributedEncodingTrait>(layout)) {
          auto attr =
              ttg::LinearEncodingAttr::get(ctx, std::move(linearLayout));
          return layoutToGluon(attr, rubin);
        }
        if (isa<ttg::SharedEncodingTrait>(layout)) {
          auto alignment =
              cast<ttg::SharedEncodingTrait>(layout).getAlignment();
          auto attr = ttg::SharedLinearEncodingAttr::get(
              ctx, std::move(linearLayout), alignment);
          return layoutToGluon(attr, rubin);
        }

        // TensorMemory encodings: keep the LinearLayout but wrap as
        // print-only Python object carrying row/col bases -> dim0/dim1.
        auto inNamesRange = linearLayout.getInDimNames();
        auto inNames = llvm::to_vector(inNamesRange);
        bool isTmemLayout =
            ((inNames.size() == 2 || inNames.size() == 3) &&
             inNames[0].str() == "row" && inNames[1].str() == "col" &&
             (inNames.size() == 2 || inNames[2].str() == "block"));
        if (!isTmemLayout)
          throw std::invalid_argument("Unsupported layout in to_linear_layout");

        // Build Py _TensorMemoryLinearLayout(row_bases, col_bases, shape,
        // repr)
        py::object tmemCls =
            py::module_::import_(
                "triton.experimental.gluon.language.nvidia.blackwell")
                .attr("_TensorMemoryLinearLayout");
        auto bases = linearLayout.getBases();
        auto rowBases = bases[mlir::StringAttr::get(ctx, "row")];
        auto colBases = bases[mlir::StringAttr::get(ctx, "col")];
        auto outDims = linearLayout.getOutDims();
        std::vector<int> shapeVec;
        for (auto &od : outDims)
          shapeVec.push_back(od.second);

        py::object pyObj =
            tmemCls(py::cast(rowBases), py::cast(colBases), py::cast(shapeVec));
        return pyObj;
      });
  m.def("get_gluon_layout_from_tensor",
        [](bool rubin, MlirValue raw) -> py::object {
          auto tensor = unwrap(raw);
          auto ty = dyn_cast<RankedTensorType>(tensor.getType());
          check(ty.getEncoding(), "expected a tensor with an encoding");
          return layoutToGluon(ty.getEncoding(), rubin);
        });
  m.def("get_scaled_upcast_fp4_scale_layout",
        [](MlirValue raw, int64_t scaleSize, MlirType ty,
           int32_t axis) -> py::object {
          auto input = unwrap(raw);
          auto elemType = unwrap(ty);
          auto loc = input.getLoc();
          auto inputTy = cast<RankedTensorType>(input.getType());
          auto resultTy =
              ttg::inferFp4ToFpResultType(inputTy, elemType, axis, loc);
          check(succeeded(resultTy),
                "failed to infer scaled_upcast_fp4 result type");

          SmallVector<int64_t> scaleShape(resultTy->getShape());
          scaleShape[axis] = scaleSize;
          auto scaleLayout = ttag::inferScaledUpcastFp4ScaleLayout(
              ttg::toLinearLayout(*resultTy), scaleShape, axis,
              [&]() { return mlir::emitError(loc); });
          check(succeeded(scaleLayout),
                "failed to infer scaled_upcast_fp4 scale layout");

          auto *ctx = input.getContext();
          Attribute encoding;
          if (ttg::isPermutationMatrixLayout(*scaleLayout))
            encoding =
                ttg::LinearEncodingAttr::get(ctx, std::move(*scaleLayout));
          else
            encoding = ttg::GenericLinearEncodingAttr::get(
                ctx, std::move(*scaleLayout));
          return layoutToGluon(encoding, false);
        });
  m.def("get_gluon_layout_from_memdesc",
        [](bool rubin, MlirValue raw) -> py::object {
          auto memdesc = unwrap(raw);
          auto ty = dyn_cast<ttg::MemDescType>(memdesc.getType());
          check(ty.getEncoding(), "expected a memdesc with an encoding");
          return layoutToGluon(ty.getEncoding(), rubin);
        });
  m.def("is_convert_layout_trivial", [](MlirType type, MlirValue raw) -> bool {
    auto resultTy = unwrap(type);
    auto value = unwrap(raw);
    auto dstTy = cast<RankedTensorType>(resultTy);
    return isConvertLayoutTrivial(dstTy, value);
  });
  m.def("get_shared_bank_conflicts",
        [](MlirModule module, MlirAttribute reg, MlirAttribute shared,
           std::vector<int64_t> &shape, int bitwidth) -> int {
          auto regLayoutAttr = unwrap(reg);
          auto sharedLayoutAttr = unwrap(shared);
          auto regLayout = ttg::toLinearLayout(shape, regLayoutAttr);
          auto smemLayout = ttg::toLinearLayout(shape, sharedLayoutAttr);
          auto mod = unwrap(module);
          auto arch = getAMDArch(mod);
          if (!arch.has_value())
            return ttg::bankConflictsMemDesc(regLayout, smemLayout, bitwidth);
          tt::AMD::TargetInfo targetInfo(arch->str());
          int numBanks = targetInfo.getSharedMemoryBanks();
          auto vecBitwidth = std::max<int32_t>(
              32,
              smemLayout.getInDimSize(StringAttr::get(
                  smemLayout.getInDimNames().begin()->getContext(), "vector")) *
                  bitwidth);
          auto [dstTile, srcTile] = targetInfo.getSharedLdStTiles(vecBitwidth);
          (void)srcTile;
          assert(srcTile.laneAddr.empty() &&
                 "srcTile.laneAddr should be empty");
          return ttg::bankConflictsMemDesc(regLayout, smemLayout, bitwidth,
                                           numBanks, dstTile);
        });
  m.def("get_total_elems_per_thread", [](MlirType ty) {
    auto type = unwrap(ty);
    return ttg::getTotalElemsPerThread(type);
  });

  m.def("compute_tmem_reg_layout",
        [](MlirType type, unsigned numWarps,
           const std::string &atomName) -> py::object {
          auto memDescTy = cast<ttg::MemDescType>(unwrap(type));
          auto ctx = memDescTy.getContext();
          auto maybeAtom =
              llvm::StringSwitch<std::optional<ttng::TMemAccessAtom>>(atomName)
                  .Case("32x32b", ttng::TMemAccessAtom::I32x32b)
                  .Case("16x64b", ttng::TMemAccessAtom::I16x64b)
                  .Case("16x128b", ttng::TMemAccessAtom::I16x128b)
                  .Case("16x256b", ttng::TMemAccessAtom::I16x256b)
                  .Case("16x32bx2", ttng::TMemAccessAtom::I16x32bx2)
                  .Default(std::nullopt);
          if (!maybeAtom)
            throw std::invalid_argument("unknown TMEM access atom: " +
                                        atomName);
          auto atom = *maybeAtom;
          if (atom == ttng::TMemAccessAtom::I16x32bx2)
            throw std::invalid_argument(
                "Atom 16x32bx2 is inferred implicitly and cannot be requested "
                "explicitly");
          if (numWarps < 4 || !llvm::isPowerOf2_32(numWarps))
            throw std::invalid_argument(
                "numWarps must be a power of two and >= 4");

          auto layout =
              ttng::getDistributedLayoutForTmemLdSt(memDescTy, atom, numWarps);
          if (!layout)
            return py::none();

          auto attr = ttg::LinearEncodingAttr::get(ctx, std::move(*layout));
          return layoutToGluon(attr);
        });

  m.def(
      "make_cga_layout",
      [](std::vector<unsigned> ctasPerCga, std::vector<unsigned> ctaSplitNum,
         std::vector<unsigned> ctaOrder) -> std::vector<std::vector<int32_t>> {
        DialectRegistry registry;
        registry.insert<triton::TritonDialect, ttg::TritonGPUDialect>();
        MLIRContext ctx(MLIRContext::Threading::DISABLED);
        ctx.appendDialectRegistry(registry);
        ctx.loadAllAvailableDialects();
        auto attr = ttg::CGAEncodingAttr::fromSplitParams(
            &ctx, ctasPerCga, ctaSplitNum, ctaOrder);
        return getCgaLayoutBases(attr);
      });

  m.def("get_amd_mfma_scale_layout", [](MlirAttribute layout,
                                        std::vector<int64_t> &shape) {
    auto dot = cast<ttg::DotOperandEncodingAttr>(unwrap(layout));
    auto mfma = cast<ttg::AMDMfmaEncodingAttr>(dot.getParent());
    auto *ctx = dot.getContext();
    auto ll = ttg::chooseScaledMfmaScaleLayout(
        ctx, dot.getOpIdx(), shape, mfma.getInstrShape()[0],
        mfma.getTilesPerWarp(), mfma.getWarpsPerCTA());
    return layoutToGluon(ttg::LinearEncodingAttr::get(ctx, std::move(ll)));
  });

  m.def("compute_amd_efficient_padded_shared_layout",
        [](MlirType type, bool isKContig) -> py::object {
          auto srcTy = cast<RankedTensorType>(unwrap(type));
          auto dotOpEnc =
              cast<ttg::DotOperandEncodingAttr>(srcTy.getEncoding());
          auto opIdx = dotOpEnc.getOpIdx();

          // sharedOrder[0] is the fast dim; for K-contig that's the K axis.
          unsigned kDimIndex = opIdx == 0 ? 1u : 0u;
          SmallVector<unsigned, 2> sharedOrder =
              isKContig ? SmallVector<unsigned, 2>{kDimIndex, 1u - kDimIndex}
                        : SmallVector<unsigned, 2>{1u - kDimIndex, kDimIndex};

          auto attr = composePaddedLayoutForAsyncCopyCDNA4(
              dotOpEnc, cast<ttg::TensorOrMemDesc>(Type(srcTy)), sharedOrder,
              /*useAsyncCopy=*/true, /*warpSize=*/64);
          if (!attr)
            return py::none();
          return layoutToGluon(attr);
        });

  m.def("get_amd_wmma_scale_layout",
        [](MlirAttribute layout, std::vector<int64_t> &shape,
           unsigned scaleFactor) {
          auto dot = cast<ttg::DotOperandEncodingAttr>(unwrap(layout));
          auto wmma = cast<ttg::AMDWmmaEncodingAttr>(dot.getParent());
          auto *ctx = dot.getContext();
          auto instrShape = wmma.getInstrShape();
          auto ll = ttg::chooseScaledWmmaScaleLayout(
              ctx, dot.getOpIdx(), shape, instrShape[0], instrShape[1],
              wmma.getIsTransposed(), scaleFactor, wmma.getCtaLayout(),
              dot.getCGALayout());
          // A swizzled (partition-aware) WMMA produces a non-permutation scale
          // layout, which only GenericLinearEncodingAttr can represent.
          Attribute attr =
              ttg::isPermutationMatrixLayout(ll)
                  ? Attribute(ttg::LinearEncodingAttr::get(ctx, ll))
                  : Attribute(ttg::GenericLinearEncodingAttr::get(ctx, ll));
          return layoutToGluon(attr);
        });

  m.def("get_layout_view",
        [](MlirAttribute raw, std::vector<int64_t> shape,
           bool useHwView) -> std::string {
          auto attr = unwrap(raw);
          if (isa<gluon::AutoEncodingAttr>(attr))
            throw py::value_error("AutoLayout cannot be visualized");
          if (isa<gluon::CoalescedEncodingAttr>(attr))
            throw py::value_error("CoalescedLayout cannot be visualized");
          if (isa<ttg::PaddedSharedEncodingAttr>(attr))
            throw py::value_error("PaddedSharedLayout cannot be visualized: "
                                  "toLinearLayout not implemented");

          auto ll = ttg::toLinearLayout(shape, attr);
          if (isa<ttg::DistributedEncodingTrait>(attr)) {
            return ttg::getDistributedLayoutStr(ll, useHwView);
          } else {
            return ttg::getSharedLayoutStr(ll, useHwView);
          }
        });
}
