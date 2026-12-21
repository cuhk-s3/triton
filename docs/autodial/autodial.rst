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
   ttir = defaults["ttir"].replace("combine-addptr=true", "combine-addptr=false", 1)

   @triton.jit(pipeline={"ttir": ttir})
   def copy(x, y):
       i = tl.program_id(0)
       tl.store(y + i, tl.load(x + i))

.. csv-table::
   :header: "Key", "CUDA stage", "Frontend"

   ttir,make_ttir,Triton
   ttgir,make_ttgir,Triton
   gluon,gluon_to_ttgir,Gluon
   llir,make_llir (MLIR portion),Triton and Gluon

For Gluon, pass ``language=Language.GLUON`` from ``triton.backends.compiler``
to ``get_default_pipeline(options, language=...)``. Export with the launch
options, target and instrumentation you intend to use. All autotune
configurations share the decorator's pipeline.

Use comma-separated passes without the outer ``any(...)``. An empty string
skips the stage's main passes. Keep synchronization and required lowering
passes intact. Verify numerical results before benchmarking.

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

The pass is opt-in at any module stage. Both options are strings.
For manual exploration, start with CSE or inspection. Numerical effects
depend on the script and the payload dialect.

.. csv-table::
   :header: "Option", "AutoDialTransform field", "Default", "Value"

   script,script,Required,Transform module with balanced braces
   entry-point,entryPoint,__transform_main,Defined sequence name without @

Native pass options
-------------------

Use spaces between options, as in ``triton-licm{hoist-loads=false}``.
The flags below default to true. The positive integer ``default-unroll-factor``
defaults to 1 and yields to explicit loop attributes. See ``triton-opt --help``
for the installed build.

.. csv-table::
   :header: "Pass", "Options"

   triton-combine,"combine-select-masked-load, combine-addptr, combine-reshape-reduce"
   triton-reorder-broadcast,"move-broadcast, move-splat, canonicalize-shapes"
   triton-loop-unroll,default-unroll-factor
   triton-licm,"hoist-pure, hoist-loads"
   triton-loop-aware-cse,"pre-cse, post-cse"
   tritongpu-combine-tensor-select-and-if,"simplify-branch-uses, merge-tensor-selects"
   gluon-canonicalize,"eliminate-dead-iter-args, canonicalize-arith, canonicalize-shapes"

Compilation and caching
-----------------------

The decorator copies the mapping. To change it, decorate the function
again. AST compilation and preload use the receiving function's pipeline.
IR files use defaults. The AST cache key includes pass order and script
text and ignores dictionary order.

For Python hooks, wrap the existing ``stages`` entry to preserve the pipeline.
Use ``knobs.runtime.add_stages_inspection_hook`` for native LLVM, PTX or
cubin stage replacements. Include hook changes in the hook cache key.

Change history
--------------

Unreleased changes since ``528b929005``. AutoDial is based on Triton ``v3.9.0``.

- Move ``options["pipeline"]`` and the draft ``triton.compile(pipeline=...)``
  override to the JIT decorator. Recheck presets and warmup.
- Replace the draft ``triton.compiler.transform`` helper and ``triton-transform``
  pass with ``autodial-transform``. Verify named entries with ``entry-point``.
- Pipeline identity moved to the AST hash. Regenerate custom IR dumps and
  overrides, and recheck cache reuse across schedules.

For earlier changes and retired preset names, run
``git show 528b929005:docs/autodial/autodial.rst``.
