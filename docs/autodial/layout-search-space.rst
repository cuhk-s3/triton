Exploring the CUDA layout search space
======================================

Two additions can each inherit layouts A and B. Independent choices let
you explore AA, AB, BA and BB without editing the Triton kernel source.

What constitutes a decision?
----------------------------

The CUDA TTGIR pipeline runs RemoveLayoutConversions after CGA assignment,
after CTA locality optimization, after matmul acceleration and again late
in the pipeline. Each invocation starts with anchor layouts, propagates
candidate encodings to users, resolves conflicts and rewrites the IR.
Conversion cleanup and rematerialization can erase earlier differences.

A decision is a conflict at a pure, single-result, non-anchor elementwise
operation. All candidates must be blocked encodings with the same CTA
distribution. Only propagated candidates are available. The interface
does not construct new thread distributions or tune memory widths, MMA,
asynchronous copies, Gluon or sanitizer cleanup. Inspect final memory
operations because later transformations can still respond to changed IR.

For fixed pass input, let :math:`L_i` denote the ordered candidates at
decision :math:`i`. A configuration selects one zero-based index per decision.

.. math::

   c_i \in \{0,\ldots,|L_i|-1\}, \qquad N = \prod_i |L_i|.

An empty pass has one configuration. The product counts assignments, even
when many lead to identical code. Across passes the next candidate sets
depend on earlier choices. Multiplying the dimensions of a single trace
can therefore give an incorrect total.

Select layouts by variable name
-------------------------------

Pass ``named_layouts`` to a CUDA JIT kernel or its ``warmup`` method.
For example, select this propagated candidate for a unique eligible
first-pass result named ``x``. Other decisions use the compiler defaults.

.. code-block:: python

   layout = {"size_per_thread": [1, 4], "threads_per_warp": [8, 4],
             "warps_per_cta": [4, 1], "order": [1, 0]}
   compiled = kernel[grid](*args, **meta, named_layouts={"x": layout})

Omit ``cga_layout`` to inherit the common CTA distribution.
Several variables can share the same layout dictionary.
The compiler matches the MLIR name location recorded in ``variable`` in
``metadata.layout_trace[0]``. Optimization can erase or duplicate source
names. For a repeated name, use ``x#3`` to require both the name ``x``
and first-pass decision ID 3. Missing or ambiguous decisions and unavailable candidates fail
compilation. Later passes use normal conflict resolution. Named bindings
enable tracing and cannot be combined with ``layout-choices``. Kernel
parameters named ``named_layouts`` take precedence over the compiler keyword.

Discover and replay
-------------------

Use a JIT kernel with its normal positional arguments, grid and fixed
compile options. Resolve autotuning first. In this example, ``meta`` contains
the selected constants and launch options and ``base_dials`` contains any
other dials to preserve. Launch-time dials replace decorator presets.

.. code-block:: python

   from itertools import product

   def compile_fn(dials):
       return kernel.warmup(*args, grid=grid, **meta, dials={**base_dials, **dials})

   baseline = compile_fn({"layout-trace": True})
   trace = baseline.metadata.layout_trace
   space = baseline.metadata.layout_space
   choices = {f"{p}.{d['id']}": d["choice"]
              for p, row in enumerate(trace) for d in row}
   replay = compile_fn({"layout-choices": choices})
   assert replay.metadata.layout_trace == trace

   for p, row in enumerate(trace):
       print(p, [len(d["candidates"]) for d in row])
       for d in row:
           print(d["id"], d["op"], d["shape"], d["candidates"])

   # Change just one decision, leaving all others to Triton.
   if "0.3" in space:
       candidate = compile_fn({"layout-choices": {"0.3": 1}})

   # Enumerate the first pass at fixed input.
   keys = [key for key in space if key.startswith("0.")]
   for vector in product(*(space[key] for key in keys)):
       candidate = compile_fn({"layout-choices": dict(zip(keys, vector))})

``layout-trace`` defaults to false. Supplying ``layout-choices``, even an empty
dictionary, enables tracing. The keys are zero-based pass and decision
indices separated by a dot, written in decimal without leading zeros.
For example, ``{"0.3": 1, "2.7": 0}`` selects candidate 1 at decision 3
of pass 0 and candidate 0 at decision 7 of pass 2. Omitted decisions use
Triton's original conflict resolution. Unknown positions, booleans and
out-of-range indices are errors. Use ordinary CUDA TTGIR lowering.

``metadata.layout_space`` maps each key to the valid integer indices for
this compilation, for example ``{"0.3": [0, 1]}``. The corresponding record
in ``metadata.layout_trace[0][3]`` describes both candidates.
To migrate an old list of rows, use
``{f"{p}.{i}": v for p, row in enumerate(rows) for i, v in enumerate(row)}``.

Each row numbers decisions across functions in module walk order and
operations in IR preorder. Candidates follow propagation insertion order.
Each record contains ``id``, ``function``, ``variable``, ``op``, ``shape``, ``candidates``,
``default`` (index zero), ``choice`` and ``digest``. A candidate describes
``size_per_thread``, ``threads_per_warp``, ``warps_per_cta``, ``order`` and the
printed ``cga_layout`` attribute. The SHA-256 digest covers the record
before adding the digest and excludes the selected index. Compare digests
at matching pass and decision positions to detect changed candidate sets.
Indices alone do not validate identity. Save the revision, kernel inputs
and specialization, target, toolchain, options and trace together.
Dials participate in the cache key and the trace survives cache hits.

Walk the conditional space
--------------------------

.. code-block:: python

   from itertools import islice

   def walk(choices, start=0):
       compiled = compile_fn({"layout-choices": choices})
       yield choices, compiled
       space = compiled.metadata.layout_space
       # Numeric order matters when there are more than ten decisions.
       keys = sorted(space, key=lambda key: tuple(map(int, key.split("."))))
       for i in range(start, len(keys)):
           key = keys[i]
           for value in space[key][1:]:
               yield from walk({**choices, key: value}, i + 1)

   for choices, compiled in islice(walk({}), 128):
       print(choices, compiled.metadata.shared)

This external example visits the default completion first. It branches
on each remaining decision in turn, leaving skipped positions at their
default index zero. Each recursion reads the new candidate sets before
choosing later positions. Changing an earlier pass can invalidate keys
and candidate meanings in later passes. Discard the old suffix before
exploring that branch.

The example stops on compilation errors. A TTGIR failure may provide a
partial ``error.layout_trace``. Record unresolved branches separately.
Deduplicate binaries before timing, while continuing to explore distinct
decision paths. A budgeted sample cannot establish full coverage.

Measured coverage
-----------------

These observations predate the dictionary API and use changes over
452225464f on NVIDIA
GB10 and cached TTIR for chunk_gated_delta_rule_fwd_kernel_h_blockdim64.
The source and binary hashes are specific to the compilation environment.

* With BV=32, four warps, CUDA target 121 and only TTIR conversion and
  coalescing before one layout pass, all 4096 binary assignments at 12
  decisions replayed successfully. Hashing the printed module after the
  pass gave 308 distinct IR texts. This experiment stopped before PTX.
* In the full pipeline at two stages, both BV=32 and BV=64 had decision
  counts [12, 12, 0, 0] by default. Selecting the second candidate at
  all twelve first-pass decisions with ``{"layout-choices": {f"0.{i}": 1 for i in range(12)}}``
  gave [12, 16, 0, 0]. A fixed vector from one trace cannot cover every path.
* The first 128 default-seeded DFS completions for each input yielded
  128 distinct choice vectors, four TTGIR texts and four cubins per input.
  At T=256, all three output tensors matched the default exactly for
  each distinct cubin. This checks agreement with the baseline only.
  Short median timings across binaries ranged from 127.07 to 129.98 us
  at BV=32 and 145.41 to 154.38 us at BV=64. These single sweeps do not
  establish a speedup or exhaustive coverage of the full pipeline.
