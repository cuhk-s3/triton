from abc import ABCMeta, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Union
from types import ModuleType

from triton._C.libtriton import getenv, getenv_bool, ir
from triton._C.mlir.ir import Context, DialectRegistry, MLIRError, _GlobalDebug
from triton._C.mlir.passmanager import PassManager


def load_dialects(context: Context, *modules: ModuleType) -> None:
    """Register all requested dialects before loading them into this context."""
    registry = DialectRegistry()
    for module in modules:
        module.register_dialects(registry)
    context.append_dialect_registry(registry)
    context.load_all_available_dialects()


def enable_debug(pm: PassManager, context: Context) -> bool:
    """Configure MLIR and LLVM diagnostics and return whether IR dumps are enabled."""
    if getenv_bool("MLIR_DISABLE_MULTITHREADING", False):
        context.enable_multithreading(False)

    debug_only = getenv("TRITON_LLVM_DEBUG_ONLY")
    if debug_only or getenv("TRITON_ENABLE_LLVM_DEBUG", "").lower() in ("1", "on", "true"):
        _GlobalDebug.flag = True
    if debug_only:
        _GlobalDebug.set_types(debug_only.split(","))
    # Install IR printing before timing so dumps are excluded from pass times.
    dump_enabled = ir.enable_debug(pm)
    if getenv_bool("MLIR_ENABLE_TIMING", False):
        pm.enable_timing()
    return dump_enabled


@contextmanager
def source_diagnostics(context: Context, failure_message="PassManager::run failed"):
    """Forward MLIR errors to Triton's source handler for the duration of the scope."""
    previous = context.emit_error_diagnostics
    handler = ir._SourceDiagnostics(context)
    try:
        context.emit_error_diagnostics = True
        yield
    except MLIRError as error:
        raise RuntimeError(failure_message) from error
    finally:
        context.emit_error_diagnostics = previous
        del handler


@dataclass(frozen=True)
class GPUTarget(object):
    # Target backend, e.g., cuda, hip
    backend: str
    # Target architecture, e.g., 90 (for cuda compute capability), gfx940 (for hip)
    arch: Union[int, str]
    warp_size: int


class Language(Enum):
    """The input language being compiled by the backend."""
    TRITON = 0
    GLUON = 1


class BaseBackend(metaclass=ABCMeta):
    supports_native_tensor_specialization = True

    def __init__(self, target: GPUTarget) -> None:
        self.target = target
        assert self.supports_target(target)

    @staticmethod
    @abstractmethod
    def supports_target(target: GPUTarget):
        raise NotImplementedError

    @abstractmethod
    def hash(self) -> str:
        """Returns a unique identifier for this backend"""
        raise NotImplementedError

    @abstractmethod
    def parse_options(self, options: dict) -> object:
        """
        Converts an `options` dictionary into an arbitrary object and returns it.
        This function may contain target-specific heuristics and check the legality of the provided options
        """
        raise NotImplementedError

    @abstractmethod
    def add_stages(self, stages: dict, options: object, language: Language) -> None:
        """
        Populates `stages` dictionary with entries of the form:
        ir_name [str] => Function[(src: str, metadata: dict) -> str|bytes]
        The value of each entry may populate a `metadata` dictionary.
        Stages will be run sequentially (in inseriton order) and can communicate using `metadata`.
        All stages are expected to return a `str` object, except for the last stage which returns
        a `bytes` object for execution by the launcher.
        `language` is the frontend that produced `src` (e.g. `Language.TRITON` or `Language.GLUON`).
        """
        raise NotImplementedError

    @abstractmethod
    def load_dialects(self, context):
        """
        Load Triton and backend dialects into the provided `context`
        """
        raise NotImplementedError

    @abstractmethod
    def get_module_map(self) -> Dict[str, ModuleType]:
        """
        Return a map of interface modules to their device-specific implementations
        """
        raise NotImplementedError

    @staticmethod
    def parse_attr(desc):
        assert isinstance(desc, str)
        ret = []
        if "D" in desc:
            ret += [["tt.divisibility", 16]]
        return ret

    @staticmethod
    def get_int_specialization(arg, **kwargs):
        if arg % 16 == 0 and kwargs.get("align", False):
            return "D"
        return ""

    @staticmethod
    def get_tensor_specialization(arg, **kwargs):
        if arg.data_ptr() % 16 == 0 and kwargs.get("align", False):
            return "D"
        return ""


def module_int(module, name):
    attrs = module.operation.attributes
    return attrs[name].value if name in attrs else None
