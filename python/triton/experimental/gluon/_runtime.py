from __future__ import annotations

from typing import Callable, Iterable, Optional, TypeVar, Union, overload

from triton._C.mlir import ir
from triton.backends.compiler import Language
from triton.compiler.compiler import ASTSource
from triton.language._ir import i32_attr
from triton.runtime.jit import JITFunction, constexpr_function

T = TypeVar("T")

__all__ = ["GluonASTSource", "GluonJITFunction", "constexpr_function", "jit"]


class GluonASTSource(ASTSource):
    """An AST source for compiling a Gluon kernel with ``triton.compile``.

    Pass an explicit target to ``triton.compile`` to compile without an active
    GPU driver. As with ``triton.compiler.ASTSource``, callers supply the
    signature, constexpr values, and specialization attributes.
    """

    def __init__(self, fn, signature, constexprs=None, attrs=None) -> None:
        super().__init__(fn, signature, constexprs, attrs)
        self.language = Language.GLUON
        self.ext = "glir"

    def make_ir(self, target, options, codegen_fns, module_map, context):
        from triton.compiler.code_generator import ast_to_ttir
        from triton.compiler.compiler import make_backend

        module = ir.Module.create(ir.Location.unknown(context))

        # Assign module attributes eagerly, as they are needed to verify layouts
        backend = make_backend(target)
        target = backend.get_target_name(options)

        module.operation.attributes["ttg.target"] = ir.StringAttr.get(target, context=context)
        module.operation.attributes["ttg.num-warps"] = i32_attr(options.num_warps, context=context)
        module.operation.attributes["ttg.num-ctas"] = i32_attr(options.num_ctas, context=context)
        module.operation.attributes["ttg.threads-per-warp"] = i32_attr(options.warp_size, context=context)

        is_cuda = options.backend_name == "cuda"
        if is_cuda and options.maxnreg is not None:
            module.operation.attributes["ttg.maxnreg"] = i32_attr(options.maxnreg, context=context)

        module = ast_to_ttir(self.fn, self, context=context, options=options, codegen_fns=codegen_fns,
                             module_map=module_map, module=module)
        return module


class GluonJITFunction(JITFunction[T]):

    def create_binder(self):
        result = super().create_binder()
        self.ASTSource = GluonASTSource
        return result

    def is_gluon(self):
        return True


@overload
def jit(fn: T) -> GluonJITFunction[T]:
    ...


@overload
def jit(
    *,
    version=None,
    repr: Optional[Callable] = None,
    launch_metadata: Optional[Callable] = None,
    do_not_specialize: Optional[Iterable[int | str]] = None,
    do_not_specialize_on_alignment: Optional[Iterable[int | str]] = None,
    debug: Optional[bool] = None,
    noinline: Optional[bool] = None,
    pipeline: dict[str, str] | None = None,
) -> Callable[[T], GluonJITFunction[T]]:
    ...


def jit(
    fn: Optional[T] = None,
    *,
    version=None,
    repr: Optional[Callable] = None,
    launch_metadata: Optional[Callable] = None,
    do_not_specialize: Optional[Iterable[int | str]] = None,
    do_not_specialize_on_alignment: Optional[Iterable[int | str]] = None,
    debug: Optional[bool] = None,
    noinline: Optional[bool] = None,
    pipeline: dict[str, str] | None = None,
) -> Union[GluonJITFunction[T], Callable[[T], JITFunction[T]]]:
    """
    Decorator for JIT-compiling a function using the Triton compiler.

    :note: When a jit'd function is called, arguments are
        implicitly converted to pointers if they have a :code:`.data_ptr()` method
        and a `.dtype` attribute.

    :note: This function will be compiled and run on the GPU. It will only have access to:

           * python primitives,
           * builtins within the triton package,
           * arguments to this function,
           * other jit'd functions

    :param fn: the function to be jit-compiled
    :type fn: Callable
    :param pipeline: Compiler stage names mapped to replacement pass sequences.
        Set this at decoration time. Supported stages depend on the backend.
    """

    def decorator(fn: T) -> JITFunction[T]:
        return GluonJITFunction(
            fn,
            version=version,
            do_not_specialize=do_not_specialize,
            do_not_specialize_on_alignment=do_not_specialize_on_alignment,
            debug=debug,
            noinline=noinline,
            repr=repr,
            launch_metadata=launch_metadata,
            pipeline=pipeline,
        )

    if fn is not None:
        return decorator(fn)

    else:
        return decorator
