from triton.backends.compiler import BaseBackend, GPUTarget, Language, enable_debug, load_dialects, source_diagnostics, module_int
from triton._C.mlir.ir import Context
from triton._C.mlir.passmanager import PassManager
from triton._C.libtriton import ir, llvm, nvidia
from triton import knobs
from triton._instrumentation import instrument as _instrument, is_enabled
from triton.runtime.errors import PTXASError

from dataclasses import dataclass, field
import functools
from typing import Any, Dict, Tuple, Optional
from types import ModuleType
import hashlib
import json
import re
import tempfile
import signal
import os
import subprocess
from pathlib import Path

instrument = functools.partial(_instrument, backend="nvidia")

_PTXAS_OPTIONS = (
    "register-usage-level",
    "allow-expensive-optimizations",
    "split-compile",
    "position-independent-code",
    "def-load-cache",
    "def-store-cache",
    "force-load-cache",
    "force-store-cache",
)


def _format_flag(name, value):
    return f"{name}={str(value).lower() if isinstance(value, bool) else value}"


def _ptxas_flags(dials, *, allow_opt):
    flags = []
    if allow_opt:
        if "ptxas-opt-level" in dials:
            flags.append(f"--opt-level={dials['ptxas-opt-level']}")
        if "ptxas-fast-compile" in dials:
            flags.append(f"--Ofast-compile={dials['ptxas-fast-compile']}")
    flags.extend(
        _format_flag(f"--{name}", dials[f"ptxas-{name}"]) for name in _PTXAS_OPTIONS if f"ptxas-{name}" in dials)
    for name in ("disable-optimizer-constants", "dont-merge-basicblocks", "return-at-end", "compiler-annotations",
                 "preserve-relocs", "warn-on-spills", "warn-on-local-memory-usage"):
        if dials.get(f"ptxas-{name}", False):
            flags.append(f"--{name}")
    return flags


def _add_optional_pass(pm, dials, name, add_pass, site=None):
    if dials.get(name, True) and (site is None or dials.get(site, True)):
        add_pass(pm)


def _add_combine_tensor_select_and_if(pm, dials, site):
    if dials.get("combine-tensor-select-and-if", True) and dials.get(site, True):
        passes.ttgpuir.add_combine_tensor_select_and_if(pm, dials.get("select-if-simplify-branch-uses", True),
                                                        dials.get("select-if-merge-tensor-selects", True))


def _add_triton_licm(pm, dials):
    if dials.get("triton-licm", True):
        passes.ttir.add_triton_licm(pm, dials.get("triton-licm-hoist-pure", True),
                                    dials.get("triton-licm-hoist-loads", True))


def _add_loop_aware_cse(pm, dials, site):
    if dials.get("loop-aware-cse", True) and dials.get(site, True):
        passes.ttir.add_loop_aware_cse(pm, dials.get("loop-aware-cse-pre", True),
                                       dials.get("loop-aware-cse-post", True))


def _add_canonicalizer(pm, dials):
    # Keep the linked MLIR defaults when no canonicalizer tuning was requested.
    if not any(name.startswith("canonicalizer-") for name in dials):
        passes.common.add_canonicalizer(pm)
        return
    iterations = dials.get("canonicalizer-max-iterations", 10)
    rewrites = dials.get("canonicalizer-max-rewrites", -1)
    if type(iterations) is not int or not 1 <= iterations < 2**63:
        raise ValueError('CUDA dial "canonicalizer-max-iterations" must be a positive int64')
    if type(rewrites) is not int or not (rewrites == -1 or 1 <= rewrites < 2**63):
        raise ValueError('CUDA dial "canonicalizer-max-rewrites" must be a positive int64 or -1')
    passes.common.add_canonicalizer(
        pm,
        dials.get("canonicalizer-top-down", True),
        dials.get("canonicalizer-region-simplify", "normal"),
        iterations,
        rewrites,
        dials.get("canonicalizer-cse-between-iterations", False),
    )


def min_dot_size(target: GPUTarget):

    def check_dot_compatibility(lhs_type, rhs_type) -> Tuple[int, int, int]:  # [m, n, k]
        lhs_bitwidth = lhs_type.scalar.primitive_bitwidth
        rhs_bitwidth = rhs_type.scalar.primitive_bitwidth
        assert lhs_bitwidth == rhs_bitwidth, "lhs and rhs bitwidth must be the same"
        # For small M/N the input we can still use tensorcores with padding.
        if lhs_bitwidth == 8:
            return (1, 1, 32)
        elif lhs_bitwidth == 64:
            return (1, 1, 4)
        elif lhs_bitwidth == 32:
            return (1, 1, 8)
        else:
            return (1, 1, 16)

    return check_dot_compatibility


def get_ptxas(arch: int) -> knobs.NvidiaTool:
    if arch < 90:
        return knobs.nvidia.ptxas
    # The ptxas-blackwell name is misleading; keep it until legacy ptxas is removed.
    return knobs.nvidia.ptxas_blackwell


@functools.lru_cache()
def get_ptxas_version(arch: int = 80):
    mock_ver = knobs.nvidia.mock_ptx_version
    if mock_ver is not None:
        return mock_ver  # This is not really a version of ptxas, but it is good enough for testing
    version = subprocess.check_output([get_ptxas(arch).path, "--version"]).decode("utf-8")
    return version


@functools.lru_cache()
def ptx_get_version(cuda_version: str) -> int:
    '''
    Get the highest PTX version supported by the current CUDA driver.
    '''
    major, minor = map(int, cuda_version.split('.'))
    if major == 12:
        if minor < 6:
            return 80 + minor
        else:
            return 80 + minor - 1
    if major == 11:
        return 70 + minor
    if major == 10:
        return 63 + minor

    if major >= 13:
        base_ptx = 90
        return base_ptx + (major - 13) * 10 + minor

    raise RuntimeError("Triton only support CUDA 10.0 or higher, but got CUDA version: " + cuda_version)


def get_ptx_version_from_options(options, arch: int):
    ptx_version = options.ptx_version
    if ptx_version is None:
        cuda_version = get_ptxas(arch).version
        ptx_version = ptx_get_version(cuda_version)
    return ptx_version


def get_llvm_flags(options):
    """LLVM command line flags used throughout NVIDIA LLVM lowering."""
    dials = options.dials
    settings = {
        "nvptx-mad-wide-opt": dials.get("nvptx-mad-wide-opt", True),
        "nvptx-short-ptr": dials.get("nvptx-short-ptr", True),
    } | dials.get("llvm-flags", {})
    return [_format_flag(name, value) for name, value in sorted(settings.items())]


@functools.lru_cache()
def get_features(options, arch: int):
    ptx_version = get_ptx_version_from_options(options, arch)

    # PTX 8.6 is the max version supported by llvm 979132a0.
    #
    # To check if a newer PTX version is supported, increase this value
    # and run a test.  If it's not supported, LLVM will print a warning
    # like "+ptx8.4 is not a recognized feature for this target".
    llvm_ptx_version = min(90, ptx_version)
    features = f'+ptx{llvm_ptx_version}'
    return features


@functools.lru_cache(None)
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def sm_arch_from_capability(capability: int):
    # TODO: Handle non-"a" sms
    suffix = "a" if capability >= 90 else ""
    return f"sm_{capability}{suffix}"


@dataclass(frozen=True)
class CUDAOptions:
    """CUDA compiler dials use kebab-case names. See each stage for defaults.

    LLVM: llvm-flags overrides individual NVPTX flags. The llvm-loop-* switches
    set pipeline preferences. llvm-pre-vectorize-instcombine-iterations=0 skips
    only Triton's extra InstCombine pass.

    MLIR: canonicalizer-* controls common top-level passes. Max rewrites is per
    iteration (-1 for unlimited). Stage CSE and SCCP switches leave nested and
    sanitizer-specific cleanup unchanged.

    ptxas: omitted flags use assembler defaults except for the register allocation
    workaround. Extra ptxas-options follow individual flags and replace ptx_options.
    Debug and sanitizer modes keep their optimization-level overrides.
    """

    num_warps: int = 4
    num_ctas: int = 1
    num_stages: int = 3
    warp_size: int = 32
    # maxnreg corresponds to the ptx parameter .maxnreg, which controls the
    # maximum number of 32-bit registers used by one thread.
    maxnreg: Optional[int] = None
    ptx_version: int = None
    ptx_options: Optional[str] = knobs.nvidia.ptxas_options
    ir_override: Optional[str] = None  # filename of a user-defined IR (*.{ttir|ttgir|llir|ptx})
    enable_fp_fusion: bool = False
    sched4reg: bool = False
    enable_reflect_ftz: bool = True  # ftz in libdevice
    launch_cooperative_grid: bool = False
    launch_pdl: bool = False
    clc: bool = False
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e4b15")
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "tf32"
    allowed_dot_input_precisions: Tuple[str] = ("tf32", "tf32x3", "ieee", 'bf16x3', 'bf16x6')
    max_num_imprecise_acc_default: bool = None
    extern_libs: dict = None
    debug: bool = False
    backend_name: str = 'cuda'
    sanitize_overflow: bool = True
    arch: str = None
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False
    min_shared_mem: Optional[int] = None
    named_layouts: Optional[dict[str, dict]] = field(default=None, hash=False)
    dials: dict[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self):
        object.__setattr__(self, "pipeline", dict(sorted(self.pipeline.items())))
        default_libdir = Path(__file__).parent / 'lib'
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        if not extern_libs.get('libdevice', None):
            extern_libs['libdevice'] = knobs.nvidia.libdevice_path or str(default_libdir / 'libdevice.10.bc')
        if is_enabled(self, "gsan"):
            gsan_lib = default_libdir / "gsan.ll"
            if not gsan_lib.exists():
                raise FileNotFoundError(f"GSan runtime is missing at {gsan_lib}. "
                                        "Rebuild Triton to generate it.")
            extern_libs['gsan'] = str(gsan_lib)

        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
               "num_warps must be a power of 2"

    def hash(self):
        hash_dict = dict(self.__dict__)
        for key in ("dials", "named_layouts"):
            hash_dict[key] = json.dumps(hash_dict[key], sort_keys=True)
        hash_dict["extern_libs"] = tuple((k, file_hash(v)) for k, v in sorted(hash_dict["extern_libs"]))
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    @property
    def enable_iisan(self):
        return is_enabled(self, "iisan")


class CUDABackend(BaseBackend):

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'cuda'

    def _parse_arch(self, arch):
        pattern = r"^sm(\d+)$"
        match = re.fullmatch(pattern, arch)
        if not match:
            raise ValueError(f"TRITON_OVERRIDE_ARCH must have the form {pattern}")
        return int(match.group(1))

    def get_target_name(self, options) -> str:
        capability = self._parse_arch(options.arch)
        return f"cuda:{capability}"

    def __init__(self, target: GPUTarget) -> None:
        arch = target.arch
        if not isinstance(arch, int):
            try:
                arch = int(arch)
            except ValueError:
                raise ValueError(f"CUDA backend expects a numeric arch, got '{target.arch}'")

        warp_size = target.warp_size
        if not isinstance(warp_size, int):
            try:
                warp_size = int(warp_size)
            except ValueError:
                raise ValueError(f"CUDA backend expects a numeric warp_size, got '{target.warp_size}'")

        if arch is not target.arch or warp_size is not target.warp_size:
            target = GPUTarget(target.backend, arch, warp_size)

        super().__init__(target)
        self.binary_ext = "cubin"

    def parse_options(self, opts) -> Any:
        # Enable debug mode for ConSan, so device-side assertions are not optimized out
        if any(is_enabled(opts, mode) for mode in ["consan", "iisan"]):
            opts["debug"] = True
            opts["sanitize_overflow"] = False

        args = {'arch': knobs.runtime.override_arch or f"sm{self.target.arch}"}
        args.update({k: opts[k] for k in CUDAOptions.__dataclass_fields__.keys() if k in opts if opts[k] is not None})
        if args.get("instrumentation_mode", ""):
            # Instrumentation can require more registers than the user-specified limit.
            args["maxnreg"] = None
        dials = args.get("dials", {})
        size_level = dials.get("llvm-size-level", 0)
        if type(size_level) is not int or not 0 <= size_level <= 2:
            raise ValueError('CUDA dial "llvm-size-level" must be an integer from 0 to 2')
        for name in ("llvm-opt-level", "llvm-codegen-opt-level"):
            if name in dials and (type(dials[name]) is not int or not 0 <= dials[name] <= 3):
                raise ValueError(f'CUDA dial "{name}" must be an integer from 0 to 3')
        descriptor_vector_width_bits = dials.get("descriptor-vector-width-bits", 128)
        if type(descriptor_vector_width_bits) is not int or descriptor_vector_width_bits not in (64, 128):
            raise ValueError('CUDA dial "descriptor-vector-width-bits" must be 64 or 128')
        cga_preferred_m_chunk_size = dials.get("cga-preferred-m-chunk-size", 128)
        if type(cga_preferred_m_chunk_size) is not int or cga_preferred_m_chunk_size not in (64, 128):
            raise ValueError('CUDA dial "cga-preferred-m-chunk-size" must be 64 or 128')
        capability = int(self._parse_arch(args["arch"]))

        if args.get("clc", False) and capability < 100:
            raise ValueError(f"clc=True requires NVIDIA SM100+ (Blackwell); current target is sm_{capability}")

        if args.get("num_ctas", 1) > 1 and capability < 90:
            raise ValueError((f"num_ctas > 1 requires NVIDIA SM90+ (Hopper). "
                              f"Current target is sm_{capability}. This configuration will fail. "
                              f"Please set num_ctas=1 or target an SM90+ GPU."))

        if "supported_fp8_dtypes" not in args:
            supported_fp8_dtypes = set(CUDAOptions.supported_fp8_dtypes)
            if capability >= 89:
                supported_fp8_dtypes.add("fp8e4nv")
            args["supported_fp8_dtypes"] = tuple(sorted(supported_fp8_dtypes))

        if "deprecated_fp8_dot_operand_dtypes" not in args:
            if capability >= 90:
                args["deprecated_fp8_dot_operand_dtypes"] = ("fp8e4b15", )

        args["enable_fp_fusion"] = knobs.language.fp_fusion_enabled(args.get("enable_fp_fusion"))

        if is_enabled(args, "gsan"):
            from triton.runtime.driver import driver
            device = driver.active.get_current_device()
            device_max = driver.active.utils.get_device_properties(device)["max_shared_mem"]
            args["min_shared_mem"] = max(args.get("min_shared_mem", 0), device_max)

        if not isinstance(dials.get("llvm-flags", {}), dict):
            raise ValueError('CUDA dial "llvm-flags" must be a dictionary')

        args["max_num_imprecise_acc_default"] = 2**30 if capability == 90 else 0

        return CUDAOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
        )

    def get_codegen_implementation(self, options):
        from triton.language.extra import cuda
        capability = int(self._parse_arch(options.arch))
        codegen_fns = {
            "convert_custom_types":
            cuda.convert_custom_float8_sm80 if capability >= 80 else cuda.convert_custom_float8_sm70, "min_dot_size":
            min_dot_size(self.target)
        }
        return codegen_fns

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.cuda import libdevice
        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        load_dialects(ctx, ir, nvidia)
        instrument(ctx, point="load-dialects")

    def get_default_pipeline(self, options=None, language=Language.TRITON) -> dict[str, str]:
        """Return editable MLIR pass sequences for this target, ignoring pipeline overrides."""
        opts = dict(options or {})
        opts.pop("pipeline", None)
        opt = self.parse_options(opts)
        capability = self._parse_arch(opt.arch)
        with Context() as context:
            self.load_dialects(context)
            pipeline = {}
            if language == Language.TRITON:
                pm = PassManager(context=context)
                self._build_ttir_pipeline(pm, capability)
                pipeline["ttir"] = str(pm)
                pm = PassManager(context=context)
                dump_enabled = enable_debug(pm, context)
                self._build_ttgir_pipeline(pm, opt, capability, dump_enabled)
                pipeline["ttgir"] = str(pm)
            elif language == Language.GLUON:
                pm = PassManager(context=context)
                self._build_gluon_pipeline(pm, opt)
                pipeline["gluon"] = str(pm)
            pm = PassManager(context=context)
            self._build_llir_pipeline(pm, opt, capability, context)
            pipeline["llir"] = str(pm)
            # PassManager.add expects the body of the outer any(...) operation anchor.
            return {stage: text[4:-1] for stage, text in pipeline.items()}

    @staticmethod
    def _build_ttir_pipeline(pm, capability):
        pm.add("inline")
        if capability // 10 < 9:
            pm.add("triton-rewrite-tensor-descriptor-to-pointer")
        pm.add("canonicalize,triton-combine,triton-reorder-broadcast,cse,symbol-dce,triton-loop-unroll")

    @staticmethod
    def make_ttir(mod, metadata, opt, capability):
        pm = ir.pass_manager(mod.context)
        add_if_enabled = functools.partial(_add_optional_pass, pm, opt.dials)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        if capability // 10 < 9:
            passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        _add_canonicalizer(pm, opt.dials)
        passes.ttir.add_combine(pm, opt.dials.get("combine-select-masked-load", True),
                                opt.dials.get("combine-addptr", True), opt.dials.get("combine-reshape-reduce", True))
        if opt.dials.get("reorder-broadcast", True):
            passes.ttir.add_reorder_broadcast(pm, opt.dials.get("reorder-broadcast-move-broadcast", True),
                                              opt.dials.get("reorder-broadcast-move-splat", True),
                                              opt.dials.get("reorder-broadcast-canonicalize-shapes", True))
        add_if_enabled("ttir-cse", passes.common.add_cse)
        passes.common.add_symbol_dce(pm)
        factor = opt.dials.get("ttir-default-unroll-factor", 1)
        if type(factor) is not int or not 1 <= factor < 2**31:
            raise ValueError('CUDA dial "ttir-default-unroll-factor" must be a positive int32')
        passes.ttir.add_loop_unroll(pm, factor)
        pm.run(mod, 'make_ttir')
        return mod

    @staticmethod
    def _build_ttgir_pipeline(pm, opt, capability, dump_enabled):
        emuTF32 = (capability // 10 >= 8)
        pipeline_opts = f"{{num-stages={opt.num_stages} dump-intermediate-steps={dump_enabled}}}"
        pm.add(f"convert-triton-to-tritongpu{{target=cuda:{capability} num-warps={opt.num_warps} "
               f"threads-per-warp=32 num-ctas={opt.num_ctas}}}")
        if opt.clc:
            pm.add("triton-nvidia-gpu-to-clc")
        # optimize TTGIR
        pm.add("tritongpu-coalesce")
        pm.add(f"tritongpu-F32DotTC{{emu-tf32={emuTF32}}}")
        pm.add("triton-nvidia-gpu-assign-cga-layouts,tritongpu-remove-layout-conversions")
        pm.add("triton-nvidia-gpu-optimize-cta-locality,tritongpu-remove-layout-conversions")
        pm.add("tritongpu-optimize-thread-locality,tritongpu-accelerate-matmul")
        pm.add("triton-nvidia-check-matmul-two-cta,tritongpu-remove-layout-conversions")
        pm.add(f"tritongpu-optimize-dot-operands{{hoist-layout-conversion={capability >= 80}}}")
        pm.add("triton-nvidia-optimize-descriptor-encoding,triton-loop-aware-cse")
        if capability // 10 in [8, 9]:
            pm.add("tritongpu-fuse-nested-loops,canonicalize,triton-licm,canonicalize")
            pm.add("tritongpu-combine-tensor-select-and-if")
            pm.add(f"nvgpu-warp-specialization{pipeline_opts}")
            pm.add(f"tritongpu-assign-latencies{{num-stages={opt.num_stages}}}")
            pm.add("tritongpu-schedule-loops")
            pm.add(f"tritongpu-pipeline{pipeline_opts}")
        elif capability // 10 >= 10:
            pm.add("tritongpu-fuse-nested-loops,canonicalize,triton-licm")
            pm.add("tritongpu-optimize-accumulator-init")
            pm.add("tritongpu-hoist-tmem-alloc{post-pipeline=false}")
            pm.add("tritongpu-promote-lhs-to-tmem")
            pm.add(f"tritongpu-assign-latencies{{num-stages={opt.num_stages}}}")
            pm.add("tritongpu-schedule-loops")
            pm.add(f"tritongpu-automatic-warp-specialization{{num-stages={opt.num_stages}}}")
            pm.add(f"tritongpu-pipeline{pipeline_opts}")
            pm.add("tritongpu-optimize-partition-warps,tritongpu-combine-tensor-select-and-if")
            # hoist again and allow hoisting out of if statements
            pm.add("tritongpu-hoist-tmem-alloc{post-pipeline=true}")
            pm.add("triton-nvidia-gpu-remove-tmem-tokens")
        else:
            pm.add("triton-licm")
        pm.add("canonicalize,triton-loop-aware-cse")
        if capability // 10 == 8:
            pm.add("tritongpu-prefetch")
        pm.add(f"tritongpu-optimize-dot-operands{{hoist-layout-conversion={capability >= 80}}}")
        pm.add("tritongpu-coalesce-async-copy")
        pm.add("triton-nvidia-optimize-tmem-layouts,triton-nvidia-tmem-load-reduce")
        if capability // 10 >= 9:
            pm.add("triton-nvidia-tma-lowering")
        if capability // 10 >= 10:
            pm.add("triton-nvidia-gpu-lower-clc")
        pm.add("tritongpu-remove-layout-conversions,triton-nvidia-interleave-tmem")
        pm.add("tritongpu-reduce-data-duplication,tritongpu-reorder-instructions")
        pm.add("triton-loop-aware-cse,symbol-dce")
        pm.add(f"triton-nvidia-gpu-fence-insertion{{compute-capability={capability}}}")
        pm.add("triton-nvidia-mma-lowering")
        pm.add(f"triton-nvidia-gpu-hoist-mbarrier-lifecycle{{compute-capability={capability}}}")
        pm.add("sccp,cse,canonicalize")
        if is_enabled(opt, "fpsan"):
            pm.add(f"tritoninstrument-fp-sanitizer{{homomorphic-casts={opt.fpsan_homomorphic_casts}}}")
            pm.add("tritongpu-remove-layout-conversions{disable-remat-splitting=true}")
            pm.add("canonicalize,cse")

    @staticmethod
    def make_ttgir(mod, metadata, opt, capability):
        # Set maxnreg on all kernels, if it was provided.
        if opt.maxnreg is not None:
            from triton.language._ir import i32_attr
            mod.operation.attributes["ttg.maxnreg"] = i32_attr(opt.maxnreg, context=mod.context)

        pm = ir.pass_manager(mod.context)
        add_if_enabled = functools.partial(_add_optional_pass, pm, opt.dials)
        dump_enabled = pm.enable_debug()
        emuTF32 = (capability // 10 >= 8)
        passes.ttir.add_convert_to_ttgpuir(pm, f"cuda:{capability}", opt.num_warps, 32, opt.num_ctas)
        if opt.clc:
            nvidia.passes.ttnvgpuir.add_to_clc(pm)
        # optimize TTGIR
        named_layouts = {}
        if opt.named_layouts is not None:
            if not isinstance(opt.named_layouts, dict):
                raise ValueError("named_layouts must map variable names to layout dictionaries")
            if "layout-choices" in opt.dials:
                raise ValueError("cannot combine named_layouts with layout-choices")
            for variable, layout in opt.named_layouts.items():
                if not isinstance(variable, str):
                    raise ValueError(f"invalid layout variable {variable!r}")
                name, sep, index = variable.partition("#")
                if not name.isidentifier() or (sep and (not re.fullmatch(r"0|[1-9][0-9]*", index)
                                                        or name in opt.named_layouts)):
                    raise ValueError(f"invalid layout variable {variable!r}")
                if not isinstance(layout, dict):
                    raise ValueError(f"expected a layout dictionary for {variable!r}")
                named_layouts[variable] = json.dumps(layout)

        choices = opt.dials.get("layout-choices", {})
        tracing = opt.dials.get("layout-trace", False)
        if type(tracing) is not bool:
            raise ValueError("layout-trace must be a boolean")
        if not isinstance(choices, dict):
            raise ValueError('layout-choices expects a dictionary such as {"0.3": 1}')
        by_pass = {}
        for key, value in choices.items():
            if not isinstance(key, str) or not re.fullmatch(r"(0|[1-9][0-9]*)[.](0|[1-9][0-9]*)", key):
                raise ValueError(f"invalid layout key {key!r}, expected 'pass.decision'")
            site, decision = map(int, key.split("."))
            if decision >= 2**32 or type(value) is not int or not 0 <= value < 2**32:
                raise ValueError(f"layout-choices[{key!r}] requires uint32 decision and candidate indices")
            by_pass.setdefault(site, {})[decision] = value
        traces = []

        def add_layout_pass():
            if tracing or named_layouts or "layout-choices" in opt.dials:
                row = by_pass.pop(len(traces), {})
                bindings = named_layouts if not traces else {}
                traces.append(passes.ttgpuir.add_traced_layout_pass(pm, row, bindings))
            else:
                passes.ttgpuir.add_remove_layout_conversions(pm)

        descriptor_vector_width_bits = opt.dials.get("descriptor-vector-width-bits", 128)
        passes.ttgpuir.add_coalesce(pm, descriptor_vector_width_bits)
        passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
        cga_preferred_m_chunk_size = opt.dials.get("cga-preferred-m-chunk-size", 128)
        nvidia.passes.ttnvgpuir.add_assign_cga_layouts(pm, cga_preferred_m_chunk_size)
        add_layout_pass()
        nvidia.passes.ttnvgpuir.add_optimize_cta_locality(pm)
        add_layout_pass()
        passes.ttgpuir.add_optimize_thread_locality(pm)
        passes.ttgpuir.add_accelerate_matmul(pm)
        nvidia.passes.ttnvgpuir.add_check_matmul_two_cta(pm)
        add_layout_pass()
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        nvidia.passes.ttnvgpuir.add_optimize_descriptor_encoding(pm)
        _add_loop_aware_cse(pm, opt.dials, "ttgir-loop-aware-cse-early")
        if capability // 10 in [8, 9]:
            passes.ttgpuir.add_fuse_nested_loops(pm)
            passes.common.add_canonicalizer(pm)
            _add_triton_licm(pm, opt.dials)
            passes.common.add_canonicalizer(pm)
            _add_combine_tensor_select_and_if(pm, opt.dials, "ttgir-combine-tensor-select-and-if")
            nvidia.passes.hopper.add_hopper_warpspec(pm, opt.num_stages, dump_enabled)
            passes.ttgpuir.add_assign_latencies(pm, opt.num_stages)
            passes.ttgpuir.add_schedule_loops(pm)
            passes.ttgpuir.add_pipeline(pm, opt.num_stages, dump_enabled)
        elif capability // 10 >= 10:
            passes.ttgpuir.add_fuse_nested_loops(pm)
            passes.common.add_canonicalizer(pm)
            _add_triton_licm(pm, opt.dials)
            passes.ttgpuir.add_optimize_accumulator_init(pm)
            passes.ttgpuir.add_hoist_tmem_alloc(pm, False)
            nvidia.passes.ttnvgpuir.add_promote_lhs_to_tmem(pm)
            passes.ttgpuir.add_assign_latencies(pm, opt.num_stages)
            passes.ttgpuir.add_schedule_loops(pm)
            passes.ttgpuir.add_warp_specialize(pm, opt.num_stages)
            passes.ttgpuir.add_pipeline(pm, opt.num_stages, dump_enabled)
            passes.ttgpuir.add_optimize_partition_warps(pm, descriptor_vector_width_bits)
            _add_combine_tensor_select_and_if(pm, opt.dials, "ttgir-combine-tensor-select-and-if")
            # hoist again and allow hoisting out of if statements
            passes.ttgpuir.add_hoist_tmem_alloc(pm, True)
            nvidia.passes.ttnvgpuir.add_remove_tmem_tokens(pm)
        else:
            _add_triton_licm(pm, opt.dials)
        _add_canonicalizer(pm, opt.dials)
        _add_loop_aware_cse(pm, opt.dials, "ttgir-loop-aware-cse-middle")
        if capability // 10 == 8:
            passes.ttgpuir.add_prefetch(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        passes.ttgpuir.add_coalesce_async_copy(pm)
        nvidia.passes.ttnvgpuir.add_optimize_tmem_layouts(pm)
        nvidia.passes.ttnvgpuir.add_tmem_load_reduce(pm)
        if capability // 10 >= 9:
            nvidia.passes.ttnvgpuir.add_tma_lowering(pm)
        if capability // 10 >= 10:
            nvidia.passes.ttnvgpuir.add_lower_clc(pm)
        add_layout_pass()
        nvidia.passes.ttnvgpuir.add_interleave_tmem(pm)
        passes.ttgpuir.add_reduce_data_duplication(pm)
        add_if_enabled("reorder-instructions", passes.ttgpuir.add_reorder_instructions)
        _add_loop_aware_cse(pm, opt.dials, "ttgir-loop-aware-cse-late")
        passes.common.add_symbol_dce(pm)
        nvidia.passes.ttnvgpuir.add_fence_insertion(pm, capability)
        nvidia.passes.ttnvgpuir.add_lower_mma(pm)
        nvidia.passes.ttnvgpuir.add_hoist_mbarrier_lifecycle(pm, capability)
        add_if_enabled("ttgir-sccp", passes.common.add_sccp)
        add_if_enabled("ttgir-cse", passes.common.add_cse)
        _add_canonicalizer(pm, opt.dials)
        if is_enabled(opt, "fpsan"):
            passes.ttgpuir.add_fp_sanitizer(pm, opt.fpsan_homomorphic_casts)
            passes.ttgpuir.add_remove_layout_conversions(pm, True)
            passes.common.add_canonicalizer(pm)
            passes.common.add_cse(pm)

        if by_pass:
            raise ValueError(f"unknown layout pass {min(by_pass)} for {len(traces)} passes")
        try:
            pm.run(mod, 'make_ttgir')
        except RuntimeError as error:
            if traces:
                error.layout_trace = [json.loads(read_trace()) for read_trace in traces]
            raise
        if traces:
            trace = [json.loads(read_trace()) for read_trace in traces]
            for variable in named_layouts:
                count = sum(variable in (d["variable"], f"{d['variable']}#{d['id']}") for d in trace[0])
                if count != 1:
                    raise ValueError(f"expected one first-pass layout decision for {variable!r}, found {count}")
            for row in trace:
                for decision in row:
                    identity = {k: v for k, v in decision.items() if k != "choice"}
                    decision["digest"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            metadata["layout_trace"] = trace
            metadata["layout_space"] = {
                f"{site}.{d['id']}": list(range(len(d["candidates"])))
                for site, row in enumerate(trace)
                for d in row
            }
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def _build_gluon_pipeline(pm, options):
        pm.add("gluon-inline,gluon-infer-coalesced-encodings,gluon-resolve-auto-encodings")
        pm.add("triton-nvidia-tma-lowering")
        pm.add("gluon-canonicalize,sccp,triton-loop-aware-cse,gluon-canonicalize")
        pm.add("tritongpu-combine-tensor-select-and-if,symbol-dce,triton-nvidia-check-matmul-two-cta")

        if is_enabled(options, "fpsan"):
            pm.add(f"tritoninstrument-fp-sanitizer{{homomorphic-casts={options.fpsan_homomorphic_casts}}}")
        if any(is_enabled(options, mode) for mode in ["consan", "fpsan"]):
            pm.add("tritongpu-remove-layout-conversions{disable-remat-splitting=true}")
            pm.add("canonicalize,cse")

    def gluon_to_ttgir(self, src, metadata, options, capability):
        mod = src
        pm = ir.pass_manager(mod.context)
        add_if_enabled = functools.partial(_add_optional_pass, pm, options.dials)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_infer_coalesced_encodings(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        nvidia.passes.ttnvgpuir.add_tma_lowering(pm)
        cleanup = (options.dials.get("gluon-eliminate-dead-iter-args",
                                     True), options.dials.get("gluon-canonicalize-arith", True),
                   options.dials.get("gluon-canonicalize-shapes", True))
        passes.gluon.add_canonicalizer(pm, *cleanup)
        add_if_enabled("ttgir-sccp", passes.common.add_sccp)
        _add_loop_aware_cse(pm, options.dials, "gluon-loop-aware-cse")
        passes.gluon.add_canonicalizer(pm, *cleanup)
        _add_combine_tensor_select_and_if(pm, options.dials, "gluon-combine-tensor-select-and-if")
        passes.common.add_symbol_dce(pm)
        nvidia.passes.ttnvgpuir.add_check_matmul_two_cta(pm)

        if is_enabled(options, "fpsan"):
            passes.ttgpuir.add_fp_sanitizer(pm, options.fpsan_homomorphic_casts)
        if any(is_enabled(options, mode) for mode in ["consan", "fpsan"]):
            passes.ttgpuir.add_remove_layout_conversions(pm, True)
            passes.common.add_canonicalizer(pm)
            passes.common.add_cse(pm)

        pm.run(mod, 'gluon_to_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    def _build_llir_pipeline(self, pm, options, capability, context):
        ptx_version = get_ptx_version_from_options(options, self.target.arch)

        mod = src
        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        add_if_enabled = functools.partial(_add_optional_pass, pm, options.dials)
        pm.enable_debug()

        if is_enabled(options, "gsan"):
            # GSan introduces layout conversions, so it must run before shared-memory allocation.
            pm.add("tritoninstrument-global-sanitizer")

        _add_combine_tensor_select_and_if(pm, options.dials, "llir-combine-tensor-select-and-if")
        passes.ttgpuir.add_allocate_warp_groups(pm, is_enabled(options, "consan"))
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        if is_enabled(options, "consan"):
            passes.ttgpuir.add_prepare_consan_captures(pm, "nvidia")
        nvidia.passes.ttgpuir.add_allocate_shared_memory_nv(pm, capability, ptx_version)
        nvidia.passes.ttnvgpuir.add_allocate_tensor_memory(pm)
        # Instrumentation point here so an extension can override IRs above (e.g., ttir and ttgir).
        instrument(pm, point="ttgpuir-to-llvmir", context=context)
        pm.add(f"triton-nvidia-gpu-proxy-fence-insertion{{compute-capability={capability}}}")
        pm.add("triton-nvidia-gpu-tmem-barrier-insertion")
        pm.add(f"triton-nvidia-gpu-membar{target_opts}")
        pm.add("triton-nvidia-gpu-tmem-wait-insertion")
        if consan:
            pm.add("tritoninstrument-concurrency-sanitizer,gluon-canonicalize,cse")
        pm.add("triton-nvidia-gpu-cluster-barrier-mbar-allocator")
        pm.add("tritongpu-global-scratch-memory-allocation")
        pm.add(f"convert-triton-gpu-to-llvm{target_opts}")
        pm.add(f"initialize-ws-cluster-barriers{target_opts}")
        if options.min_shared_mem is not None:
            nvidia.passes.ttgpuir.add_set_minimum_shared_memory(pm, options.min_shared_mem)
        passes.ttgpuir.add_canonicalize_llvm_ir(pm)
        add_if_enabled("llir-cse", passes.common.add_cse, "llir-cse-early")
        # Lower Proton segment values before warp specialization captures partition operands.
        instrument(pm, point="llvmir-to-llvm", context=mod.context)
        nvidia.passes.ttnvgpuir.add_warp_specialize_to_llvm(pm)
        nvidia.passes.ttnvgpuir.add_nvgpu_to_llvm(pm)
        _add_canonicalizer(pm, options.dials)
        add_if_enabled("llir-cse", passes.common.add_cse, "llir-cse-late")
        passes.common.add_symbol_dce(pm)
        passes.convert.add_nvvm_to_llvm(pm)

        if not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables:
            pm.add("enable-line-info")

    def make_llir(self, src, metadata, options, capability):
        mod = src
        # TritonGPU -> LLVM-IR (MLIR)
        pm = PassManager(context=mod.context)
        enable_debug(pm, mod.context)
        if "llir" in options.pipeline:
            pm.add(options.pipeline["llir"])
        else:
            self._build_llir_pipeline(pm, options, capability, mod.context)

        ir.enable_reproducer(pm, mod, 'make_llir')
        with source_diagnostics(mod.context):
            pm.run(mod.operation)

        if knobs.compilation.dump_ir_extract_di_local_variables:
            # comments below on why separate it
            if not knobs.compilation.disable_line_info:
                pm = PassManager(context=mod.context)
                enable_debug(pm, mod.context)
                pm.add("enable-line-info")
                ir.enable_reproducer(pm, mod, 'make_llir.disable_line_info')
                with source_diagnostics(mod.context):
                    pm.run(mod.operation)

            # insert dbg intrinsic with several DI Attribute including source
            # var name and type info note: unknown reason for now, but this
            # pass and add_di_scope has to be run separately, otherwise if we
            # put them into previous pipline, it trigger a segmentfault without
            # any error message; could be due to a bug in mlir or pybind11
            pm = PassManager(context=mod.context)
            enable_debug(pm, mod.context)
            pm.add("extract-variable-info")
            ir.enable_reproducer(pm, mod, 'make_llir.dump_ir_extract_di_local_variables')
            with source_diagnostics(mod.context):
                pm.run(mod.operation)

        # LLVM-IR (MLIR) -> LLVM-IR (LLVM)
        llvm.init_targets()
        context = llvm.context()
        if knobs.compilation.enable_asan:
            raise RuntimeError(
                "Address Sanitizer Error: Address sanitizer is currently only supported on the AMD backend")
        llvm_mod = llvm.to_module(mod, context)

        if capability == 107:
            cap_llvm = 100
        else:
            cap_llvm = capability

        proc = sm_arch_from_capability(cap_llvm)
        features = get_features(options, cap_llvm)
        triple = 'nvptx64-nvidia-cuda'
        flags = get_llvm_flags(options)
        llvm.attach_datalayout(llvm_mod, triple, proc, features, flags)
        if options.enable_reflect_ftz:
            nvidia.set_nvvm_reflect_ftz(llvm_mod)

        if options.extern_libs and nvidia.has_extern_deps(llvm_mod):
            paths = [path for (name, path) in options.extern_libs]
            llvm.link_extern_libs(llvm_mod, paths)

        # Omit the iteration count by default so the linked LLVM sets its own limit.
        tuning = {}
        if "llvm-pre-vectorize-instcombine-iterations" in options.dials:
            count = options.dials["llvm-pre-vectorize-instcombine-iterations"]
            if type(count) is not int or not 0 <= count < 2**32:
                raise ValueError('CUDA dial "llvm-pre-vectorize-instcombine-iterations" must be a uint32')
            tuning["pre_vectorize_instcombine_iterations"] = count

        # Work around ptxas rejecting PTX generated by the LLVM SLP vectorizer on sm_80.
        llvm.optimize_module(
            llvm_mod,
            getattr(llvm, f'OPTIMIZE_O{options.dials.get("llvm-opt-level", 3)}'),
            # Same LLVM flags as make_ptx: compilations sharing a process only
            # run in parallel while their flag sets are identical.
            flags=flags,
            disable_slp_vectorizer=capability == 80 or not options.dials.get("llvm-slp-vectorization", True),
            disable_vector_combine=not options.dials.get("llvm-vector-combine", True),
            expand_masked_div_rem=True,
            loop_unrolling=options.dials.get("llvm-loop-unrolling", True),
            loop_interleaving=options.dials.get("llvm-loop-interleaving", True),
            loop_vectorization=options.dials.get("llvm-loop-vectorization", True),
            loop_interchange=options.dials.get("llvm-loop-interchange"),
            loop_fusion=options.dials.get("llvm-loop-fusion"),
            merge_functions=options.dials.get("llvm-merge-functions"),
            inliner_threshold=options.dials.get("llvm-inliner-threshold"),
            size_level=options.dials.get("llvm-size-level", 0),
            break_struct_phi=options.dials.get("llvm-break-struct-phi", True),
            **tuning,
        )

        # Get some metadata
        # warp-specialization mutates num_warps
        total_num_warps = module_int(src, "ttg.total-num-warps")
        if total_num_warps is not None:
            metadata["num_warps"] = total_num_warps
        metadata["shared"] = module_int(src, "ttg.shared")
        metadata["tmem_size"] = module_int(src, "ttg.tensor_memory_size")
        metadata["global_scratch_size"] = module_int(src, "ttg.global_scratch_memory_size") or 0
        metadata["global_scratch_align"] = module_int(src, "ttg.global_scratch_memory_alignment") or 1
        metadata["profile_scratch_size"] = module_int(src, "ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = module_int(src, "ttg.profile_scratch_memory_alignment") or 1

        # Add Triton and LLVM versions to the dumped IR.
        if knobs.compilation.dump_ir:
            llvm.add_version_info(llvm_mod)
        ret = str(llvm_mod)
        del llvm_mod
        del context
        return ret

    def make_ptx(self, src, metadata, opt, capability):
        ptx_version = get_ptx_version_from_options(opt, self.target.arch)

        triple = 'nvptx64-nvidia-cuda'

        if capability == 107:
            cap_llvm = 100
        else:
            cap_llvm = capability

        proc = sm_arch_from_capability(cap_llvm)
        features = get_features(opt, cap_llvm)
        flags = get_llvm_flags(opt)
        # FPSan relies on the original GEP cleanup sequence.
        fpsan = is_enabled(opt, "fpsan")
        canonicalize_gep = fpsan or opt.dials.get("llvm-canonicalize-gep", False)
        cleanup = opt.dials if canonicalize_gep and not fpsan else {}
        ret = llvm.translate_to_asm(src, triple, proc, features, flags, opt.enable_fp_fusion, False, canonicalize_gep,
                                    sched4reg=opt.sched4reg,
                                    codegen_opt_level=opt.dials.get("llvm-codegen-opt-level",
                                                                    3), lower_gep=cleanup.get("llvm-gep-lower", False),
                                    early_cse=cleanup.get("llvm-gep-early-cse", True),
                                    early_cse_memory_ssa=cleanup.get("llvm-gep-early-cse-memory-ssa", False))
        # Find kernel names (there should only be one)
        names = re.findall(r".visible .entry ([a-zA-Z_][a-zA-Z0-9_]*)", ret)
        assert len(names) == 1
        metadata["name"] = names[0]
        # post-process
        ptx_version = f'{ptx_version//10}.{ptx_version%10}'
        ret = re.sub(r'\.version \d+\.\d+', f'.version {ptx_version}', ret, flags=re.MULTILINE)
        ret = re.sub(r'\.target sm_\d+', f'.target sm_{capability}', ret, flags=re.MULTILINE)
        if not knobs.compilation.dump_ir_extract_di_local_variables:
            # Remove the debug flag that prevents ptxas from optimizing the code
            # Note: if this flag is removed, the source var name and type info will be lost when ptx was compiled into cubin
            #           and we may not be able to see them in cuda-gdb
            ret = re.sub(r",\s*debug|debug,\s*", "", ret)
        if knobs.nvidia.dump_nvptx:
            print("// -----// NVPTX Dump //----- //")
            print(ret)
        return ret

    def make_cubin(self, src, metadata, opt, capability):
        ptxas = get_ptxas(self.target.arch).path
        with tempfile.NamedTemporaryFile(delete=False, mode='w', suffix='.ptx') as fsrc, \
            tempfile.NamedTemporaryFile(delete=False, mode='r', suffix='.log') as flog:
            fsrc.write(src)
            fsrc.flush()
            fbin = fsrc.name + '.o'

            debug_info = []
            if knobs.compilation.disable_line_info:
                # This option is ignored if used without -lineinfo
                debug_info += ["-lineinfo", "-suppress-debug-info"]
            elif knobs.nvidia.disable_ptxas_opt:
                # Synthesize complete debug info
                debug_info += ["-g"]
            else:
                # Only emit line info
                debug_info += ["-lineinfo"]

            fmad = [] if opt.enable_fp_fusion else ["--fmad=false"]
            arch = sm_arch_from_capability(capability)

            # Leave unspecified settings to ptxas. Extra options follow the dials.
            dials = opt.dials
            sanitize = any(is_enabled(opt, mode) for mode in ("consan", "fpsan"))
            tuning = _ptxas_flags(dials, allow_opt=not knobs.nvidia.disable_ptxas_opt and not sanitize)

            # Accept more ptxas options if provided
            ptxas_dial = dials.get("ptxas-options")
            ptx_options = ptxas_dial if isinstance(ptxas_dial, str) else opt.ptx_options
            ptx_extra_options = ptx_options.split(" ") if ptx_options else []

            # -Ofc mid miscompiles some large ConSan kernels into invalid global
            # accesses; -O1 keeps compile time reasonable without that ptxas bug.
            if knobs.nvidia.disable_ptxas_opt:
                tuning += ["--opt-level", "0"]
            elif sanitize:
                ptx_extra_options += ["--opt-level", "1"]

            # Add --regAllocOptLevel=2 to work around ptxas 13.x bug
            reg_alloc_level = dials.get("ptxas-reg-alloc-opt-level", 2)
            reg_alloc = [f'--regAllocOptLevel={reg_alloc_level}']

            ptxas_cmd = [
                ptxas, *debug_info, *fmad, '-v', *tuning, *reg_alloc, *ptx_extra_options, f'--gpu-name={arch}',
                fsrc.name, '-o', fbin
            ]
            try:
                subprocess.run(ptxas_cmd, check=True, close_fds=False, stderr=flog)
                if knobs.nvidia.dump_ptxas_log:
                    with open(flog.name) as log_file:
                        print(log_file.read())

                if os.path.exists(fsrc.name):
                    os.remove(fsrc.name)
                if os.path.exists(flog.name):
                    os.remove(flog.name)
            except subprocess.CalledProcessError as e:
                with open(flog.name) as log_file:
                    log = log_file.read()
                if os.path.exists(flog.name):
                    os.remove(flog.name)

                if e.returncode == 255:
                    error = 'Internal Triton PTX codegen error'
                elif e.returncode == 128 + signal.SIGSEGV:
                    error = '`ptxas` raised SIGSEGV'
                else:
                    error = f'`ptxas` failed with error code {e.returncode}'

                error = (f"{error}\n"
                         f"`ptxas` stderr:\n{log}\n"
                         f'Repro command: {" ".join(ptxas_cmd)}\n')

                print(f"""

================================================================
{error}

{src}
================================================================
please share the reproducer above with Triton project.
""")
                raise PTXASError(error)

            with open(fbin, 'rb') as f:
                cubin = f.read()
            if os.path.exists(fbin):
                os.remove(fbin)
        return cubin

    def add_stages(self, stages, options, language):
        capability = self._parse_arch(options.arch)
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options, capability)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
        elif language == Language.GLUON:
            stages["glir"] = lambda src, metadata: src
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options, capability)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options, capability)
        stages["ptx"] = lambda src, metadata: self.make_ptx(src, metadata, options, self.target.arch)
        stages["cubin"] = lambda src, metadata: self.make_cubin(src, metadata, options, self.target.arch)
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, capability)

    @functools.lru_cache()
    def hash(self):
        version = get_ptxas_version(self.target.arch)
        return f'{version}-{self.target.arch}'
