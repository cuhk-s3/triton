"""Load the upstream MLIR extension from the same shared library as Triton."""

import importlib.util
import sys

_path = importlib.util.find_spec("triton._C.libtriton").origin
_spec = importlib.util.spec_from_file_location(__name__, _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
sys.modules[__name__] = _module
