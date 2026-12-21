.. _autodial-pipeline:

CUDA compiler dials
===================

Use ``@triton.jit(dials=...)`` or ``@gluon.jit(dials=...)``. All entries
are optional. The decorator copies the dictionary. Redecorate to change
settings. Dictionary order does not affect cache identity. Pass order and
exact text do.

* ``pipeline`` defaults to ``{}``. Map stage names to MLIR pass sequences.
* ``disable_llvm_opt`` defaults to ``False``. Use ``True`` to skip LLVM IR
  optimization and disable codegen optimization, or a comma-separated
  string of LLVM boolean flags such as ``"disable-lsr"`` to enable those flags.
* ``disable_ptxas_opt`` defaults to ``False``. Setting it to ``True`` requests
  optimization level zero and full debug information when line info is enabled.
* ``ptx_options`` defaults to ``""``. Arguments are split on spaces and
  appended after built-in options. Avoid duplicate flags and shell quoting.
* ``sched4reg`` defaults to ``False``. Set it to ``True`` for LLVM's
  register-pressure scheduler during PTX emission.

CUDA does not read optimization settings from ``DISABLE_LLVM_OPT``,
``DISABLE_PTXAS_OPT`` or ``PTXAS_OPTIONS``. The first two still participate
in Triton's cache key, so changing them can trigger recompilation.

Launch, warmup, autotune configurations and ``triton.compile(options=...)`` cannot supply
dials. For offline compilation use an AST source from a decorated function.
IR files use defaults. Launch parameters, floating-point policies, debugging
and tool paths keep their existing interfaces.

MLIR pipelines
--------------

Triton supports ````ttir````, ````ttgir```` and ````llir````. Gluon supports ````gluon````
and ````llir````. Each supplied stage replaces its entire MLIR pass sequence.
Omitted stages keep their defaults.
Start with the target's default text to preserve required conversions.

.. code-block:: python

   import triton
   import triton.language as tl
   from triton.compiler import make_backend
   from triton.runtime import driver

   backend = make_backend(driver.active.get_current_target())
   defaults = backend.get_default_pipeline()
   assert "combine-addptr=true" in defaults["ttir"]
   ttir = defaults["ttir"].replace("combine-addptr=true", "combine-addptr=false", 1)

   @triton.jit(dials={"pipeline": {"ttir": ttir}, "ptx_options": "--warn-on-spills"})
   def copy(x, y):
       i = tl.program_id(0)
       tl.store(y + i, tl.load(x + i))

For Gluon, pass ``language=Language.GLUON`` from ``triton.backends.compiler``
to ``get_default_pipeline(options, language=...)``. Export with the launch
options, target and instrumentation you intend to use. All autotune
configurations share the decorator's pipeline.

Use comma-separated passes without the outer ``any(...)``. An empty string
skips the stage's main passes. Keep synchronization and required lowering
passes intact. Verify numerical results before benchmarking.

AutoDial skills
---------------

In Codex, use ``$autodial-pipeline`` to compare a modified kernel with its
default pipeline. Use ``$autodial-development`` to review a compiler change
or expose a general pass option. Both live under ``.agents/skills/`` in
this checkout.

Inline Transform scripts
------------------------

Append a module pass to the default TTIR sequence to run CSE.

.. code-block:: python

   cleanup = """autodial-transform{entry-point=cleanup script={
     module attributes {transform.with_named_sequence} {
       transform.named_sequence @cleanup(
           %root: !transform.any_op {transform.readonly}) {
         transform.apply_cse to %root : !transform.any_op
         transform.yield
       }
     }
   }}"""
   pipeline = {"ttir": defaults["ttir"] + "," + cleanup}
   optimized_copy = triton.jit(dials={"pipeline": pipeline})(copy.fn)

Check that the script preserves the kernel's intended behavior before
comparing performance. For more examples, see the plugin guide in
``examples/plugins/README.md``.
