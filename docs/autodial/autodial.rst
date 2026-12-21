.. _autodial-pipeline:

CUDA MLIR pipelines
===================

Set ``pipeline`` on ``@triton.jit`` or ``@gluon.jit``. Each key replaces one
stage's entire MLIR pass sequence. Omitted stages keep their defaults.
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

   @triton.jit(pipeline={"ttir": ttir})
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
   optimized_copy = triton.jit(pipeline=pipeline)(copy.fn)

Check that the script preserves the kernel's intended behavior before
comparing performance. For more examples, see the plugin guide in
``examples/plugins/README.md``.
