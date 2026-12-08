from triton.backends.compiler import BaseBackend, GPUTarget, Language, enable_debug, load_dialects, source_diagnostics, module_int
from triton._C.mlir.passmanager import PassManager
from triton._C.libtriton import ir, llvm, amd
from triton import knobs
from triton._instrumentation import instrument as _instrument, is_enabled
from dataclasses import dataclass, field
import ctypes
from typing import Any, Dict, Tuple
from types import ModuleType
import os
import sys
import hashlib
import tempfile
import re
import functools
import warnings
from pathlib import Path

instrument = functools.partial(_instrument, backend="amd")


def get_amd_codegen_path() -> str:
    if knobs.amd.codegen_path is not None:
        return knobs.amd.codegen_path
    if os.name == "nt":
        library = "triton_amd_codegen.dll"
    elif sys.platform == "darwin":
        library = "libtriton_amd_codegen.dylib"
    else:
        library = "libtriton_amd_codegen.so"
    return str(Path(__file__).parent / "lib" / library)


class _AMDGPUCodegenOptions(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("triple", ctypes.c_char_p),
        ("processor", ctypes.c_char_p),
        ("features", ctypes.c_char_p),
        ("abi", ctypes.c_char_p),
        ("flags", ctypes.c_char_p),
        ("disabled_passes", ctypes.c_char_p),
        ("enable_fp_fusion", ctypes.c_uint8),
        ("disable_optimization", ctypes.c_uint8),
        ("canonicalize_gep", ctypes.c_uint8),
        ("dump_ir", ctypes.c_uint8),
        ("enable_timing", ctypes.c_uint8),
    ]


@functools.lru_cache()
def _load_amd_codegen(path: str):
    mode = getattr(os, "RTLD_LOCAL", 0) | getattr(os, "RTLD_NOW", 0)
    library = ctypes.CDLL(path, mode=mode)
    library.triton_amdgpu_compile.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_AMDGPUCodegenOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_compile.restype = ctypes.c_int
    library.triton_amdgpu_assemble.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_assemble.restype = ctypes.c_int
    library.triton_amdgpu_free.argtypes = [ctypes.c_void_p]
    library.triton_amdgpu_free.restype = None
    library.triton_amdgpu_revision.argtypes = []
    library.triton_amdgpu_revision.restype = ctypes.c_char_p
    return library


def get_amd_codegen_revision() -> str:
    return _load_amd_codegen(get_amd_codegen_path()).triton_amdgpu_revision().decode("utf-8")


def get_amd_codegen_target_triple(arch: str) -> str:
    # TODO: Triton's core LLVM does not know gfx1250-strict, so it cannot derive
    # the triple that the code generator requires for it. Remove this special
    # case once core LLVM is bumped.
    if arch == "gfx1250-strict":
        return "amdgpu12.50s-amd-amdhsa"
    return amd.get_target_triple(arch)


_NAMED_BARRIER_INTRINSICS = (
    "llvm.amdgcn.s.barrier.init",
    "llvm.amdgcn.s.barrier.signal.var",
    "llvm.amdgcn.s.barrier.join",
    "llvm.amdgcn.s.wakeup.barrier",
    "llvm.amdgcn.s.get.named.barrier.state",
)


def _upgrade_legacy_named_barrier_address_spaces(src: str) -> str:
    upgraded = src.replace('addrspace(3) global target("amdgcn.named.barrier"',
                           'addrspace(15) global target("amdgcn.named.barrier"')
    for intrinsic in _NAMED_BARRIER_INTRINSICS:
        upgraded = upgraded.replace(f"@{intrinsic}(ptr addrspace(3)", f"@{intrinsic}(ptr addrspace(15)")
    return upgraded


def compile_amdgpu(src: str, triple: str, processor: str, features: str, *, flags: list[str], enable_fp_fusion: bool,
                   disable_optimization: bool, canonicalize_gep: bool, disabled_passes: str, dump_ir: bool,
                   enable_timing: bool) -> str:
    library = _load_amd_codegen(get_amd_codegen_path())
    upgraded_src = _upgrade_legacy_named_barrier_address_spaces(src)
    if upgraded_src == src:
        # Serialize with Triton's LLVM: newer backends support older bitcode,
        # whereas textual IR has no backwards-compatibility guarantee.
        # Express fusion permission in the IR because newer LLVM versions no
        # longer honor TargetOptions::AllowFPOpFusion during code generation.
        llvm_ir = llvm.to_bitcode(src, enable_fp_fusion)
    else:
        # LLVM commit 5bf967cb132b changed named-barrier intrinsic operands from
        # address space 3 to 15. The bitcode reader rejects the legacy signature
        # before the standalone code generator can upgrade the module, so send
        # the narrowly upgraded module as text.
        llvm_ir = upgraded_src.encode("utf-8")
    options = _AMDGPUCodegenOptions(
        1,
        triple.encode("utf-8"),
        processor.encode("utf-8"),
        features.encode("utf-8"),
        b"",
        ",".join(flags).encode("utf-8"),
        disabled_passes.encode("utf-8"),
        enable_fp_fusion,
        disable_optimization,
        canonicalize_gep,
        dump_ir,
        enable_timing,
    )
    assembly = ctypes.c_void_p()
    assembly_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_compile(llvm_ir, len(llvm_ir), ctypes.byref(options), ctypes.byref(assembly),
                                           ctypes.byref(assembly_size), ctypes.byref(error))
    if status:
        message = ctypes.string_at(error).decode("utf-8") if error.value else "unknown AMD code-generation failure"
        if error.value:
            library.triton_amdgpu_free(error)
        revision = library.triton_amdgpu_revision().decode("utf-8")
        raise RuntimeError(f"AMD LLVM {revision}: {message}")
    try:
        return ctypes.string_at(assembly, assembly_size.value).decode("utf-8")
    finally:
        library.triton_amdgpu_free(assembly)


def assemble_amdgcn(assembly: str, processor: str, features: str) -> bytes:
    library = _load_amd_codegen(get_amd_codegen_path())
    source = assembly.encode("utf-8")
    object_file = ctypes.c_void_p()
    object_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_assemble(
        source,
        len(source),
        get_amd_codegen_target_triple(processor).encode("utf-8"),
        processor.encode("utf-8"),
        features.encode("utf-8"),
        ctypes.byref(object_file),
        ctypes.byref(object_size),
        ctypes.byref(error),
    )
    if status:
        message = ctypes.string_at(error).decode("utf-8") if error.value else "unknown AMD assembly failure"
        if error.value:
            library.triton_amdgpu_free(error)
        revision = library.triton_amdgpu_revision().decode("utf-8")
        raise RuntimeError(f"AMD LLVM {revision}: {message}")
    try:
        return ctypes.string_at(object_file, object_size.value)
    finally:
        library.triton_amdgpu_free(object_file)


def get_min_dot_size(target: GPUTarget):
    # We fallback to use FMA and cast arguments if certain configurations is
    # not supported natively by matrix core units.
    return lambda lhs_type, rhs_type: (1, 1, 1)


def is_pingpong_schedule_enabled(arch, use_async_copy):
    return (arch == "gfx942" or (arch == "gfx950" and use_async_copy is True)) \
        if knobs.amd.use_block_pingpong is None else knobs.amd.use_block_pingpong


def is_in_thread_transpose_enabled(arch):
    return (arch == "gfx942" or "gfx110" in arch or "gfx115" in arch or "gfx117" in arch or "gfx120" in arch) \
        if knobs.amd.use_in_thread_transpose is None else knobs.amd.use_in_thread_transpose


def is_async_copy_enabled(base_arch):
    return (base_arch in ["gfx950", "gfx1250"]) if knobs.amd.use_async_copy is None else knobs.amd.use_async_copy


def is_coexec_scheduler_enabled(arch):
    if knobs.amd.use_coexec_scheduler is not None:
        return knobs.amd.use_coexec_scheduler
    return arch == "gfx1250"


def is_expert_scheduling_enabled(base_arch):
    if knobs.amd.use_expert_scheduling is not None:
        return knobs.amd.use_expert_scheduling
    return base_arch == "gfx1250"


def get_llvm_flags(arch):
    """LLVM command line flags for every LLVM pipeline run of a compilation.

    These are process-wide LLVM options: compilations sharing a process can only
    run in parallel while they use identical flags. Prefer per-function LLVM
    attributes (see make_llir) whenever LLVM offers one.
    """
    flags = []
    # Discourage VGPR reuse that creates VALU-to-DS WAR hazards and requires
    # s_wait_alu va_vdst waits in expert scheduling mode.
    if arch == "gfx1250" and is_expert_scheduling_enabled(arch):
        flags.append("amdgpu-anti-hints-for-va-vdst")
    return flags


def is_fpsan_supported(base_arch):
    return base_arch in ["gfx942", "gfx950", "gfx1250"]


def is_consan_supported(base_arch):
    return base_arch == "gfx1250"


def _parse_llvm_fn_attrs(attrs):
    if not isinstance(attrs, str):
        return tuple(attrs)
    parsed = []
    for attr in attrs.split(","):
        name, sep, value = attr.partition("=")
        name = name.strip()
        if name:
            parsed.append((name, value.strip() if sep else ""))
    return tuple(parsed)


@functools.lru_cache(None)
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@dataclass(frozen=True)
class HIPOptions:
    num_warps: int = 4
    waves_per_eu: int = 0
    num_stages: int = 2
    num_ctas: int = 1
    extern_libs: dict = None
    debug: bool = False
    sanitize_overflow: bool = True
    arch: str = None
    # We have native support for OCP fp8 variants since CDNA4/RDNA4. For earlier generations,
    # we software emulate the support for them.
    # UZ fp8 variants (fp8e4b8 and fp8e5b16) are natively supported for CDNA3. For other
    # architectures they are software emulated.
    supported_fp8_dtypes: Tuple[str] = ("fp8e4nv", "fp8e5", "fp8e5b16", "fp8e4b8")
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: Tuple[str] = ("ieee", 'bf16x3', 'bf16x6')
    enable_fp_fusion: bool = False
    launch_cooperative_grid: bool = False
    matrix_instr_nonkdim: int = 0
    kpack: int = 1
    allow_flush_denorm: bool = False
    max_num_imprecise_acc_default: int = 0
    backend_name: str = 'hip'
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False

    # The following option provides hints to the AMDGPU backend regarding instruction scheduling
    # for all `tt.dot` operations in a kernel. Experimental; right now no effect.
    schedule_hint: str = ''

    # Experimental: intended for development and debugging; may change or be removed without notice.
    # Comma-separated LLVM function attributes; bare names are emitted as valueless attributes.
    # Example: llvm_fn_attrs="amdgpu-sched-strategy=iterative-ilp,noinline"
    llvm_fn_attrs: str | Tuple[Tuple[str, str], ...] = ""

    # WGP/CU execution mode for gfx10, gfx11 and gfx120x; ignored on other targets.
    wgp_cu_mode: str = "wgp"
    # Accepted for JIT compatibility. HIP stages do not consume dials.
    dials: dict[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self):
        if self.wgp_cu_mode not in ("wgp", "cu"):
            raise ValueError("wgp_cu_mode must be 'wgp' or 'cu'")
        # The arch without the "-strict" suffix.
        base_arch = self.arch.removesuffix("-strict")
        object.__setattr__(self, 'base_arch', base_arch)
        gfx_major = int(base_arch[3:-2])  # Drop "gfx" prefix and minor/patch number
        warp_size = 32 if gfx_major >= 10 else 64
        object.__setattr__(self, 'warp_size', warp_size)
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
            "num_warps must be a power of 2"

        if (self.arch == 'gfx950') and (self.kpack != 1):
            warnings.warn(
                f"kpack is deprecated starting from gfx950 and will be removed in later releases. So for now kpack = {self.kpack} will be overwritten to 1 to make transitioning easier."
            )
            object.__setattr__(self, 'kpack', 1)

        object.__setattr__(self, 'llvm_fn_attrs', _parse_llvm_fn_attrs(self.llvm_fn_attrs))

        default_libdir = Path(__file__).parent / 'lib'
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        for lib in ["ocml", "ockl"]:
            extern_libs[lib] = str(default_libdir / f'{lib}.bc')
        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))

    def hash(self):
        hash_dict = dict(self.__dict__)
        # Linking is order-sensitive when libraries provide overlapping symbols.
        hash_dict["extern_libs"] = tuple((k, file_hash(v)) for k, v in hash_dict["extern_libs"])
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class HIPBackend(BaseBackend):
    supports_native_tensor_specialization = False

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'hip'

    def __init__(self, target: GPUTarget) -> None:
        if not isinstance(target.warp_size, int):
            try:
                warp_size = int(target.warp_size)
            except ValueError:
                raise ValueError(f"HIP backend expects a numeric warp_size, got '{target.warp_size}'")
            target = GPUTarget(target.backend, target.arch, warp_size)

        super().__init__(target)
        assert isinstance(target.arch, str)
        self.binary_ext = "hsaco"

    def get_target_name(self, options) -> str:
        return f"hip:{options.arch}"

    def parse_options(self, opts) -> Any:
        # Enable debug mode for ConSan, so device-side assertions are not optimized out
        if is_enabled(opts, "consan"):
            opts["debug"] = True
            opts["sanitize_overflow"] = False

        args = {'arch': knobs.runtime.override_arch or self.target.arch}

        if opts.get("num_ctas", 1) > 1 and not amd.supports_multi_cta_launch(self.target.arch):
            raise ValueError(f"num_ctas > 1 not supported on {self.target.arch}")

        # Enable XF32 (TF32) for CDNA3 GPUs
        if self.target.arch == 'gfx942':
            allowed_dot_input_precisions = set(HIPOptions.allowed_dot_input_precisions)
            allowed_dot_input_precisions.update({'tf32'})
            args["allowed_dot_input_precisions"] = tuple(sorted(allowed_dot_input_precisions))

        if "supported_fp8_dtypes" not in opts:
            args["supported_fp8_dtypes"] = tuple(sorted(HIPOptions.supported_fp8_dtypes))

        if self.target.arch == 'gfx950':
            deprecated_fp8_dot_operand_dtypes = set(HIPOptions.deprecated_fp8_dot_operand_dtypes)
            deprecated_fp8_dot_operand_dtypes.update({"fp8e5b16", "fp8e4b8"})
            args["deprecated_fp8_dot_operand_dtypes"] = tuple(sorted(deprecated_fp8_dot_operand_dtypes))

        args.update({k: opts[k] for k in HIPOptions.__dataclass_fields__.keys() if k in opts and opts[k] is not None})
        args["enable_fp_fusion"] = knobs.language.fp_fusion_enabled(args.get("enable_fp_fusion"))
        return HIPOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
        )

    def get_codegen_implementation(self, options):
        return {"min_dot_size": get_min_dot_size(self.target)}

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.hip import libdevice

        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        load_dialects(ctx, ir, amd)
        instrument(ctx, point="load-dialects")

    # is_within_2gb() needs to check for a torch subobject and this var tracks torch
    # availability state: None - not tested, True - torch is present. Anything else -
    # no torch available. First call to is_within_2gb() checks torch availability
    # and caches it.
    _torch_available: None | bool = None

    @staticmethod
    def is_within_2gb(arg):
        if HIPBackend._torch_available is None:
            try:
                import torch
                HIPBackend._torch_available = True
            except ImportError:
                HIPBackend._torch_available = False
        elif HIPBackend._torch_available:
            import torch

        MAX_INT_32 = 2**31 - 1
        if hasattr(arg, "ptr_range"):
            return arg.ptr_range() <= MAX_INT_32
        if HIPBackend._torch_available and isinstance(arg, torch.Tensor) and hasattr(arg, "untyped_storage"):
            return arg.untyped_storage().size() <= MAX_INT_32
        return False

    @staticmethod
    def parse_attr(desc):
        ret = BaseBackend.parse_attr(desc)
        if "S" in desc:
            ret += [["tt.pointer_range", 32]]
        return ret

    @staticmethod
    def get_tensor_specialization(arg, **kwargs):
        ret = BaseBackend.get_tensor_specialization(arg, **kwargs)
        if knobs.amd.use_buffer_ops and HIPBackend.is_within_2gb(arg):
            ret += "S"
        return ret

    @staticmethod
    def make_ttir(mod, metadata, options):
        pm = PassManager(context=mod.context)
        enable_debug(pm, mod.context)
        pm.add("inline")
        if not amd.supports_tdm(options.arch):
            pm.add("triton-rewrite-tensor-descriptor-to-pointer")
        pm.add("canonicalize,triton-combine,triton-reorder-broadcast,cse,triton-licm,symbol-dce,triton-loop-unroll")
        ir.enable_reproducer(pm, mod, 'make_ttir')
        with source_diagnostics(mod.context):
            pm.run(mod.operation)
        return mod

    @staticmethod
    def make_ttgir(mod, metadata, options):
        pm = PassManager(context=mod.context)
        enable_debug(pm, mod.context)
        pm.add(f"convert-triton-to-tritongpu{{target=hip:{options.arch} num-warps={options.num_warps} "
               f"threads-per-warp={options.warp_size} num-ctas={options.num_ctas}}}")
        ir.enable_reproducer(pm, mod, 'make_ttgir_early')
        with source_diagnostics(mod.context):
            pm.run(mod.operation)
        pm = PassManager(context=mod.context)
        enable_debug(pm, mod.context)
        arch_opts = f"{{gfx-arch={options.arch}}}"
        pm.add("tritongpu-coalesce,tritongpu-F32DotTC{emu-tf32=false}")
        pm.add("tritongpu-remove-layout-conversions,tritongpu-optimize-thread-locality")
        pm.add(f"tritonamdgpu-accelerate-matmul{{gfx-arch={options.arch} "
               f"matrix-instruction-size={options.matrix_instr_nonkdim} kPack={options.kpack}}}")
        pm.add("tritongpu-remove-layout-conversions,tritonamdgpu-optimize-epilogue")
        pm.add(f"tritonamdgpu-optimize-dot-operands{arch_opts}")
        pm.add("tt.func(tritonamdgpu-hoist-layout-conversions)")
        pm.add("tt.func(tritonamdgpu-sink-layout-conversions)")

        pm.add("tritongpu-fuse-nested-loops,canonicalize,triton-licm,canonicalize")

        use_async_copy = is_async_copy_enabled(options.base_arch)
        use_block_pingpong = is_pingpong_schedule_enabled(options.arch, use_async_copy)
        pm.add("tritonamdgpu-optimize-descriptor-encoding")
        pm.add(f"tritonamdgpu-schedule-loops{{num_stages={options.num_stages}}}")
        pm.add(f"tritonamdgpu-pipeline{{use_async_copy={use_async_copy} use_pingpong={use_block_pingpong}}}")
        if use_async_copy:
            pm.add(f"tritonamdgpu-coalesce-async-copy{arch_opts}")
        pm.add("tritonamdgpu-convert-tensor-ops,canonicalize")
        pm.add("tritongpu-remove-layout-conversions,tritongpu-reduce-data-duplication")
        if is_in_thread_transpose_enabled(options.arch):
            pm.add("tt.func(tritonamdgpu-in-thread-transpose)")
            pm.add("tritongpu-remove-layout-conversions")
        pm.add("tt.func(tritonamdgpu-move-up-prologue-loads)")
        if use_block_pingpong and options.num_stages > 1:
            pm.add(f"tritonamdgpu-block-pingpong{{num-stages={options.num_stages}}}")

        if knobs.amd.use_buffer_ops:
            pm.add("tt.func(tritonamdgpu-canonicalize-pointers)")
            pm.add("canonicalize")
            pm.add(f"tritonamdgpu-convert-buffer-ops{{gfx-arch={options.arch} "
                   f"allow-buffer-atomics={knobs.amd.use_buffer_atomics} "
                   f"analyze-small-tensor-ofst={knobs.amd.buffer_ops_analyze_small_tensor_range}}}")
            pm.add("tt.func(tritonamdgpu-optimize-buffer-op-ptr)")

        pm.add("tritonamdgpu-fold-true-cmpi")
        pm.add("tt.func(tritonamdgpu-prepare-if-combining)")
        pm.add("canonicalize,cse,symbol-dce")
        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            pm.add("tritonamdgpu-fp-sanitizer")
            pm.add(f"tritoninstrument-fp-sanitizer{{homomorphic-casts={options.fpsan_homomorphic_casts}}}")
        ir.enable_reproducer(pm, mod, 'make_ttgir')
        with source_diagnostics(mod.context):
            pm.run(mod.operation)
        metadata["tensordesc_meta"] = ir.get_tensordesc_metadata(mod)
        return mod

    @staticmethod
    def gluon_to_ttgir(src, metadata, options):
        mod = src
        pm = PassManager(context=mod.context)
        enable_debug(pm, mod.context)

        pm.add("gluon-inline,gluon-infer-coalesced-encodings,gluon-resolve-auto-encodings")
        pm.add("sccp,triton-loop-aware-cse,gluon-canonicalize,triton-loop-unroll")
        pm.add("tritongpu-combine-tensor-select-and-if")
        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            pm.add("symbol-dce")
        pm.add("tritonamdgpu-warp-pipeline,tritongpu-allocate-warp-groups")

        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            pm.add("tritonamdgpu-fp-sanitizer")
            pm.add(f"tritoninstrument-fp-sanitizer{{homomorphic-casts={options.fpsan_homomorphic_casts}}}")

        ir.enable_reproducer(pm, mod, 'gluon_to_ttgir')
        with source_diagnostics(mod.context):
            pm.run(mod.operation)
        metadata["tensordesc_meta"] = ir.get_tensordesc_metadata(mod)
        return mod

    @staticmethod
    def make_llir(src, metadata, options):
        mod = src
        # TritonGPU -> LLVM-IR (MLIR)
        pm = PassManager(context=mod.context)
        enable_debug(pm, mod.context)
        arch_opts = f"{{gfx-arch={options.arch}}}"
        pm.add(f"tritonamdgpu-update-async-wait-count{arch_opts}")
        pm.add(f"convert-warp-pipeline{arch_opts}")
        pm.add("convert-scf-to-cf,gluon-inline,convert-index-to-llvm")

        # Reserve LDS space for ConSan captures before allocation computes offsets.
        if is_enabled(options, "consan") and is_consan_supported(options.base_arch):
            pm.add("tritoninstrument-prepare-consan-captures{target=amd}")
        pm.add(f"allocate-amdgpu-shared-memory{{arch={options.arch}}}")
        # Instrumentation point here so an extension can override IRs above (e.g., ttir and ttgir).
        instrument(pm, point="ttgpuir-to-llvmir", context=mod.context)
        pm.add(f"triton-amdgpu-membar{arch_opts}")
        if is_enabled(options, "consan") and is_consan_supported(options.base_arch):
            pm.add("tritoninstrument-concurrency-sanitizer,gluon-canonicalize,cse")
        pm.add("tritongpu-global-scratch-memory-allocation")
        ## __HIP_FTZ is used to control the denorm flushing behavior of exp2 op as follows:
        ## 1. If __HIP_FTZ = 1, exp2 flushes denorms in input and output regardless
        ##    of the value of kernel arg `allow_flush_denorm`.
        ## 2. If __HIP_FTZ = 0, whether exp2 flushes denorms in input and output
        ##    depends on the value of kernel arg `allow_flush_denorm`.
        ## 3. __HIP_FTZ is default to 1 and not exposed as a kernel argument.
        ##    For now it is used as a controller for developers only.
        __HIP_FTZ = True
        llvm_opts = f"{{gfx-arch={options.arch} ftz={__HIP_FTZ}}}"
        pm.add(f"convert-triton-amdgpu-to-llvm{llvm_opts}")
        # Lower Proton segment values before warp specialization captures partition operands.
        instrument(pm, point="llvmir-to-llvm", context=mod.context)
        pm.add(f"triton-amdgpu-convert-warp-specialize-to-llvm{arch_opts}")
        pm.add("canonicalize,cse")

        pm.add("convert-cf-to-llvm,convert-arith-to-llvm")
        pm.add("canonicalize,cse,symbol-dce")

        if not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables:
            pm.add("enable-line-info")

        pm.add(f"convert-builtin-func-to-llvm{llvm_opts}")
        # Cleanup leftover unrealized_conversion_casts before converted to LLVM.
        pm.add("reconcile-unrealized-casts")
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
        llvm_mod = llvm.to_module(mod, context)
        core_llvm_arch = options.base_arch
        # target_triple is the code generator's triple, including gfx1250-strict.
        # Core LLVM aborts if a target machine is built for amdgpu12.50s, so
        # every core-LLVM target machine (the module triple during
        # optimize_module, the data layout, and the architected-SGPR check)
        # uses layout_triple. The strict triple is stamped on afterwards.
        target_triple = get_amd_codegen_target_triple(options.arch)
        layout_triple = amd.get_target_triple(core_llvm_arch)
        amd.set_target_triple(llvm_mod, layout_triple)
        target_features = ''
        if knobs.compilation.enable_asan:
            target_features = '+xnack'
        llvm.attach_datalayout(llvm_mod, layout_triple, core_llvm_arch, target_features, get_llvm_flags(options.arch))

        # Set various control constants on the LLVM module so that device
        # libraries can resolve references to them.
        amd.set_isa_version(llvm_mod, core_llvm_arch)
        amd.set_abi_version(llvm_mod, 500)
        amd.set_bool_control_constant(llvm_mod, "__oclc_finite_only_opt", False)
        amd.set_bool_control_constant(llvm_mod, "__oclc_correctly_rounded_sqrt32", True)
        amd.set_bool_control_constant(llvm_mod, "__oclc_unsafe_math_opt", False)
        amd.set_bool_control_constant(llvm_mod, "__oclc_wavefrontsize64", options.warp_size == 64)

        # Set kernel attributes first given this may affect later optimizations.
        # The kernel is the only non-declaration function with external linkage;
        # instrumentation helpers (e.g. ConSan) use internal linkage.
        kernel_fn = next(
            (fn for fn in llvm_mod.get_functions() if not fn.is_declaration() and fn.is_external_linkage()), None)
        if not kernel_fn:
            raise RuntimeError("Could not find kernel function")
        kernel_fn.set_calling_conv(amd.CALLING_CONV_AMDGPU_KERNEL)

        cluster_dim = metadata["num_ctas"]
        kernel_fn.add_fn_attr("amdgpu-cluster-dims", f"{cluster_dim},1,1")
        # warp-specialization mutates num_warps
        total_warps_num = options.num_warps
        total_num_warps = module_int(src, "ttg.total-num-warps")
        if total_num_warps is not None:
            total_warps_num = total_num_warps
        kernel_fn.add_fn_attr("amdgpu-flat-work-group-size", f"1,{total_warps_num*options.warp_size}")
        kernel_fn.add_fn_attr("uniform-work-group-size", "true")
        # "amdgpu-waves-per-eu"="<min>[,<max>]" allows controlling the minimal and (optional)
        # maximal number of waves per SIMD. If <max> is omitted, then no restriction other than
        # whatever allowed by the hardware for occupancy.
        # Specifying "N,N" forces LLVM to focus on a single register budget, simplifies some
        # heuristics and may improve scheduling.
        if options.waves_per_eu != 0:
            kernel_fn.add_fn_attr("amdgpu-waves-per-eu", f"{options.waves_per_eu},{options.waves_per_eu}")

        if is_coexec_scheduler_enabled(options.arch) and options.num_warps <= 4:
            kernel_fn.add_fn_attr("amdgpu-sched-strategy", "coexec")

        denormal_mode = "preserve-sign" if options.allow_flush_denorm else "ieee"
        kernel_fn.add_fn_attr("denormal-fp-math-f32", denormal_mode)

        if knobs.compilation.enable_asan:
            kernel_fn.add_fn_target_feature("+xnack")
            kernel_fn.add_fn_asan_attr()
        for name, value in options.llvm_fn_attrs:
            kernel_fn.remove_fn_attr(name)
            kernel_fn.add_fn_attr(name, value)
        if options.wgp_cu_mode == "cu":
            if knobs.compilation.enable_asan:
                raise ValueError("wgp_cu_mode='cu' is not supported together with TRITON_ENABLE_ASAN")
            if any(name == "target-features" for name, _ in options.llvm_fn_attrs):
                raise ValueError("llvm_fn_attrs cannot override 'target-features' when wgp_cu_mode='cu'")
            kernel_fn.add_fn_target_feature("+cumode")

        # Hint the compiler that we'd like the firmware to set the kernel arguments
        # to user SGPRs so that the kernel does not need to s_load its arguments
        # from memory.
        #
        # TODO(tyb0807): Disabled when using MIR swap/dump because the value is
        # not serializable to/from MIR YAML
        if options.arch != "gfx1250" and not (knobs.amd.swap_mir or knobs.amd.dump_mir):
            amd.set_all_fn_arg_inreg(kernel_fn)

        if knobs.compilation.enable_asan:
            default_libdir = Path(__file__).parent / 'lib'
            paths = [
                str(default_libdir / 'asanrtl.bc'),
                str(default_libdir / "ocml.bc"),
                str(default_libdir / "ockl.bc")
            ]
            llvm.link_extern_libs(llvm_mod, paths)
        elif options.extern_libs:
            paths = [path for (name, path) in options.extern_libs if amd.need_extern_lib(llvm_mod, name)]
            if len(paths) > 0:
                llvm.link_extern_libs(llvm_mod, paths)

        if is_expert_scheduling_enabled(options.base_arch):
            # LLVM reads this attribute per function. Apply it after linking so
            # external device-library definitions are covered as well.
            for fn in llvm_mod.get_functions():
                if not fn.is_declaration():
                    fn.add_fn_attr("amdgpu-expert-scheduling-mode", "true")

        llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3, core_llvm_arch, '', get_llvm_flags(options.arch),
                             options.enable_fp_fusion, disable_vector_combine=True)
        if target_triple != layout_triple:
            amd.set_target_triple(llvm_mod, target_triple)

        # Architectures with architected SGPRs store the workgroup id in ttmp9 (X) and ttmp7 (Y[15:0], Z[31:16]).
        # These attributes are used to determine if Z should be masked out when loading Y. They are inferred during
        # optimize_module from calls to @llvm.amdgcn.workgroup.id.x/y/z(). We cannot rely on this because a
        # dispatch dimensions might be used even if there is no program_id() call for it.
        if amd.has_architected_sgprs(layout_triple, core_llvm_arch):
            kernel_fn.remove_fn_attr("amdgpu-no-workgroup-id-x")
            kernel_fn.remove_fn_attr("amdgpu-no-workgroup-id-y")
            kernel_fn.remove_fn_attr("amdgpu-no-workgroup-id-z")

        if knobs.amd.scalarize_packed_fops:
            amd.add_scalarize_packed_fops_llvm_pass(kernel_fn)

        # Get some metadata
        metadata["num_warps"] = total_warps_num
        metadata["shared"] = module_int(src, "ttg.shared")
        metadata["global_scratch_size"] = module_int(src, "ttg.global_scratch_memory_size")
        metadata["global_scratch_align"] = module_int(src, "ttg.global_scratch_memory_alignment")
        metadata["profile_scratch_size"] = module_int(src, "ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = module_int(src, "ttg.profile_scratch_memory_alignment") or 1

        amd.cleanup_bitcode_metadata(llvm_mod)
        # Add Triton and LLVM versions to the dumped IR.
        if knobs.compilation.dump_ir:
            llvm.add_version_info(llvm_mod)
        # Disable inlining of print related functions,
        # because inlining of these function could slow down compilation significantly
        amd.disable_print_inline(llvm_mod)
        return str(llvm_mod)

    @staticmethod
    def make_amdgcn(src, metadata, options):
        # Find kernel names (there should only be one)
        # We get the name at the last possible step to accommodate `triton.compile`
        # on user-provided LLVM
        names = re.findall(r"define amdgpu_kernel void @([a-zA-Z_][a-zA-Z0-9_]*)", src)
        assert len(names) == 1
        metadata["name"] = names[0]
        # llvm -> hsaco
        flags = get_llvm_flags(options.arch)
        features = ''
        target_triple = get_amd_codegen_target_triple(options.arch)
        ir_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()
        dump_file_id = names[0] + '_' + ir_hash
        # MIR dump and swap run Triton's core LLVM, which does not know gfx1250-strict.
        if options.arch == "gfx1250-strict" and (knobs.amd.dump_mir or knobs.amd.swap_mir):
            raise ValueError("TRITON_DUMP_MIR and TRITON_SWAP_MIR are not supported for gfx1250-strict")
        if knobs.amd.dump_mir:
            # translate_to_mir dumps both the pre-machine-scheduler MIR and, built
            # from that same MachineFunction, the scheduling DAG (a (bb, position)
            # edge list appended after the SCHEDULING DAG marker).
            _ = llvm.translate_to_mir(src, target_triple, options.arch, features, flags, options.enable_fp_fusion,
                                      dump_file_id)
        if knobs.amd.swap_mir_enable_misched and not knobs.amd.swap_mir:
            raise ValueError("TRITON_SWAP_MIR_ENABLE_MISCHED requires TRITON_SWAP_MIR to be set")
        if knobs.amd.swap_mir:
            amdgcn = llvm.translate_mir_to_asm(os.path.join(knobs.amd.swap_mir, dump_file_id + '.txt'), target_triple,
                                               options.arch, features, flags, options.enable_fp_fusion, False,
                                               knobs.amd.swap_mir_enable_misched)
        else:
            disable_llvm_opt = knobs.getenv_bool("DISABLE_LLVM_OPT", False)
            disabled_passes = ""
            if not disable_llvm_opt:
                requested_passes = os.environ.get("DISABLE_LLVM_OPT", "")
                if requested_passes.lower() not in {"0", "false", "off"}:
                    disabled_passes = requested_passes

            amdgcn = compile_amdgpu(
                src,
                target_triple,
                options.arch,
                features,
                flags=flags,
                enable_fp_fusion=options.enable_fp_fusion,
                disable_optimization=disable_llvm_opt,
                canonicalize_gep=False,
                disabled_passes=disabled_passes,
                dump_ir=knobs.getenv_bool("LLVM_IR_ENABLE_DUMP", False),
                enable_timing=knobs.getenv_bool("LLVM_ENABLE_TIMING", False),
            )
        if knobs.amd.dump_amdgcn:
            print("// -----// AMDGCN Dump //----- //")
            print(amdgcn)
        return amdgcn

    @staticmethod
    def make_hsaco(src, metadata, options):
        target_features = []
        if knobs.compilation.enable_asan:
            target_features.append('+xnack')
        hsaco = assemble_amdgcn(src, options.arch, ','.join(target_features))
        with tempfile.NamedTemporaryFile() as tmp_out:
            with tempfile.NamedTemporaryFile() as tmp_in:
                with open(tmp_in.name, "wb") as fd_in:
                    fd_in.write(hsaco)
                amd.link_hsaco(tmp_in.name, tmp_out.name)
            with open(tmp_out.name, "rb") as fd_out:
                ret = fd_out.read()
        return ret

    def add_stages(self, stages, options, language):
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options)
        elif language == Language.GLUON:
            stages["glir"] = lambda src, metadata: src
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
        stages["amdgcn"] = lambda src, metadata: self.make_amdgcn(src, metadata, options)
        stages["hsaco"] = lambda src, metadata: self.make_hsaco(src, metadata, options)
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, None)

    @functools.lru_cache()
    def hash(self):
        return f'{self.target}-{get_amd_codegen_revision()}'
