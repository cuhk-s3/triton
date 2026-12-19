CUDA layout overrides
=====================

Pass ``named_layouts`` to a CUDA JIT kernel to select a layout for a named
intermediate result. Choose from the candidates in the first layout pass
(``metadata.layout_trace[0]``). Unspecified results keep their defaults.

Example
-------

The kernel computes ``A + B.T``. Use ``warmup`` to discover the layouts
available for ``x``, then launch the kernel with the second candidate.

.. code-block:: python

   import torch
   import triton
   import triton.language as tl


   @triton.jit
   def add_transposed(A, B, C):
       i = tl.arange(0, 32)[:, None]
       j = tl.arange(0, 32)[None, :]
       a = tl.load(A + i * 32 + j)
       b = tl.load(B + j * 32 + i)
       x = a + b
       tl.store(C + i * 32 + j, x)


   a = torch.randn((32, 32), device="cuda")
   b = torch.randn_like(a)
   c = torch.empty_like(a)

   base = add_transposed.warmup(
       a, b, c, grid=(1,), dials={"layout-trace": True}
   )
   trace = base.metadata.layout_trace[0]
   decision, = [d for d in trace if d["variable"] == "x"]

   layout = decision["candidates"][1]
   add_transposed[(1,)](a, b, c, named_layouts={"x": layout})
   torch.testing.assert_close(c, a + b.T)

Constraints
-----------

Each name must match exactly one first-pass decision. If a name repeats,
use the decision ID to disambiguate it, for example ``x#3``.

To select by index, use ``dials={"layout-choices": {"0.3": 1}}`` for
candidate 1 at decision 3 of pass 0. All indices start at zero.
You cannot combine ``layout-choices`` with ``named_layouts``.

Using a custom pipeline
-----------------------

The built-in Triton TTGIR builder attaches a trace reader to each of its
four layout passes through ``passes.autodial.add_traced_layout_pass``.
Only the first pass accepts names. The readers and candidate selections
cannot be serialized as MLIR text.

To customize TTIR while tracing layouts, export without layout options
and decorate the original Python function with only the edited TTIR stage.
Using the kernel and tensors above:

.. code-block:: python

   from triton.compiler import make_backend
   from triton.runtime import driver

   backend = make_backend(driver.active.get_current_target())
   ttir = backend.get_default_pipeline()["ttir"]
   ttir = ttir.replace("triton-combine", "cse,triton-combine", 1)
   custom = triton.jit(pipeline={"ttir": ttir})(add_transposed.fn)
   compiled = custom.warmup(a, b, c, grid=(1,), dials={"layout-trace": True})
   print(compiled.metadata.layout_space)

Supplying a ``ttgir`` replacement with tracing or layout overrides raises
``ValueError``, even if the text matches the default. Rediscover candidates
after changing the pipeline, target or specialization. An earlier pass
can change the numbering and available layouts in later passes.
