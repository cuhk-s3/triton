from triton._C.libtriton import ir, passes
from triton._C.mlir.passmanager import PassManager
from triton.backends.compiler import enable_debug, source_diagnostics
import hashlib
import pathlib


# These two methods must be implemented and returned by the plugin hook.
# any changes in this entire file and the the plugin pipeline
# will trigger a recompile since the hash will change. To be
# less conservative, we could use a hash of the inspect_stages_hook
# function but then changes outside of the function won't be considered
# potentially causing a stale kernel hash
def get_key():
    return pathlib.Path(__file__).read_text()


def get_hash():
    return hashlib.sha256(get_key().encode('utf-8')).hexdigest()


# Keep custom pipeline stages in a seperate file from kernels as any change to the file
# will trigger a recompile.

num_warps = 4


def inspect_stages_hook(self=None, stages=None, options=None, language=None, capability=None):
    # If the hook is called with no arguments we assume were just after the key and hash and don't want to
    # actually execute the pipeline yet
    if all(arg is None for arg in (stages, options, language, capability)):
        return get_key(), get_hash()

    original_ttir = stages["ttir"]

    def make_ttir_wrapper(mod, metadata):
        mod = original_ttir(mod, metadata)
        pm = PassManager(context=mod.context)
        enable_debug(pm, mod.context)
        if num_warps != 4:
            passes.plugin.add_plugin(pm, [str(num_warps)])
        else:
            passes.plugin.add_plugin(pm)
        ir.enable_reproducer(pm, mod, 'make_ttir_plugin')
        with source_diagnostics(mod.context):
            pm.run(mod.operation)
        return mod

    stages["ttir"] = make_ttir_wrapper

    return get_key(), get_hash()


def inspect_stages_hook_dialect(self=None, stages=None, options=None, language=None, capability=None):
    # If the hook is called with no arguments we assume were just after the key and hash and don't want to
    # actually execute the pipeline yet
    if all(arg is None for arg in (stages, options, language, capability)):
        return get_key(), get_hash()

    original_ttgir = stages["ttgir"]

    def make_ttgir_wrapper(mod, metadata):
        mod = original_ttgir(mod, metadata)
        pm = PassManager(context=mod.context)
        enable_debug(pm, mod.context)
        passes.plugin.add_plugingpu_conversion(pm)
        ir.enable_reproducer(pm, mod, 'make_ttgir_plugin')
        with source_diagnostics(mod.context):
            pm.run(mod.operation)
        return mod

    stages["ttgir"] = make_ttgir_wrapper

    return get_key(), get_hash()
