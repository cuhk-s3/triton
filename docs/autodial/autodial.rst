CUDA compiler dials
===================

Pass ``dials`` when launching a JIT kernel. For example,
``kernel[grid](x, y, dials={"llvm-opt-level": 2})`` selects LLVM IR
optimization level 2. Omit a dial to keep the default for your revision.

To compare configurations, keep inputs, scheduling and kernel meta-parameters
fixed. Check outputs against the operator's tolerance before timing, then
alternate baseline and candidate runs. Changes in instruction order can
affect floating-point rounding.

Change history
--------------

The baseline is ``b7ddcf86c0``. Record the full Triton commit SHA, GPU and
toolchain versions when reproducing a result.

.. csv-table::
   :header: "Commit", "Change", "What to recheck"

   ee07e76759,Added JIT dials and ptxas-options,Cache keys and assembler arguments with and without custom ptx_options
   ffd26e8d29,Made LLVM IR optimization configurable with O3 as the default,Output and compile time at each level
   2ef0033c91,Made the 128-bit descriptor layout width configurable,Existing descriptor loads and stores
   8160b7caa1,Made the preferred CGA M chunk size configurable with a default of 128,Existing multi-CTA configurations
   ecb38ba112,Added llvm-flags and two NVPTX switches,Flag precedence during IR optimization and PTX emission
   0c59c1b5ea,Added an independent PTX code generation level,PTX at a fixed IR optimization level
   cb77e5c63d,Made register allocation optimization configurable with level 2 as the default,Existing configurations using ptxas 13.x
   579747a2a1,Added MLIR switches and more LLVM and ptxas options,"Triton and Gluon outputs in default, debug and sanitizer modes"

Reading the tables
------------------

Functions refer to ``third_party/nvidia/backend/compiler.py``. The Auto column
recommends which dials to explore automatically. The task allowlist for the
selected revision determines eligibility. Suggested values are unbenchmarked.
For booleans, Both means ``True`` and ``False``. Omitted means Triton passes
no flag. Review native flags individually for changes to numerical semantics.

MLIR
----

TTIR, TTGIR, Gluon and LLIR refer to ``make_ttir``, ``make_ttgir``,
``gluon_to_ttgir`` and ``make_llir``, respectively. The first nine switches
control existing calls through ``_add_optional_pass``. Nested passes and
sanitizer cleanup remain unchanged. ``_add_canonicalizer`` controls common
canonicalization passes in TTIR, TTGIR and LLIR. The last two dials affect
hardware-dependent layouts. Check loads and stores when reviewing those layouts.

.. csv-table::
   :header: "Dial", "Stage or function", "Type and values", "Default", "Suggested values", "Auto"

   reorder-broadcast,TTIR,bool,True,Both,Yes
   ttir-cse,TTIR,bool,True,Both,Yes
   loop-aware-cse,TTGIR / Gluon,bool,True,Both,Yes
   triton-licm,TTGIR,bool,True,Both,Yes
   combine-tensor-select-and-if,TTGIR / Gluon / LLIR,bool,True,Both,Yes
   reorder-instructions,TTGIR,bool,True,Both,Yes
   ttgir-sccp,TTGIR / Gluon,bool,True,Both,Yes
   ttgir-cse,TTGIR,bool,True,Both,Yes
   llir-cse,LLIR,bool,True,Both,Yes
   canonicalizer-top-down,_add_canonicalizer,bool,True,Both,Yes
   canonicalizer-region-simplify,_add_canonicalizer,str disabled / normal / aggressive,normal,All three,Yes
   canonicalizer-max-iterations,_add_canonicalizer,Positive int64,10,5 / 10,Yes
   canonicalizer-max-rewrites,_add_canonicalizer,Positive int64 per iteration or -1 for unlimited,-1,Keep default,No
   canonicalizer-cse-between-iterations,_add_canonicalizer,bool,False,Both,Yes
   descriptor-vector-width-bits,TTGIR descriptors,int 64 / 128,128,Keep default,No
   cga-preferred-m-chunk-size,TTGIR multi-CTA,int 64 / 128,128,Keep default,No

LLVM and PTX
------------

Loop switches express optimization preferences. SM80 keeps SLP disabled
and FPSan forces GEP canonicalization. Setting the InstCombine iteration
count to zero skips only Triton's extra pass before vectorization.

IR optimization and PTX emission share ``get_llvm_flags``. Entries in
``llvm-flags`` override matching top-level dials. LLVM debug environment
settings take precedence where applicable. Use registered option names
without a leading dash and one boolean, integer or string per option.
LLVM skips unknown names and reports invalid values before skipping them.

.. csv-table::
   :header: "Dial", "Stage or function", "Type and values", "Default", "Suggested values", "Auto"

   llvm-opt-level,make_llir,int 0–3,3,2 / 3,Yes
   llvm-pre-vectorize-instcombine-iterations,make_llir,uint32,LLVM InstCombineDefaultMaxIterations,Default / 0 / 1,Yes
   llvm-slp-vectorization,make_llir,bool,True,Both,Yes
   llvm-vector-combine,make_llir,bool,True,Both,Yes
   llvm-loop-unrolling,make_llir,bool,True,Both,Yes
   llvm-loop-interleaving,make_llir,bool,True,Both,Yes
   llvm-loop-vectorization,make_llir,bool,True,Both,Yes
   llvm-break-struct-phi,make_llir,bool,True,Both,Yes
   llvm-canonicalize-gep,make_ptx,bool,False,Both,Yes
   llvm-codegen-opt-level,make_ptx,int 0–3,3,2 / 3,Yes
   llvm-flags,get_llvm_flags,dict validated by linked LLVM,{},Review each flag,No
   nvptx-mad-wide-opt,get_llvm_flags,bool,True,Keep default,No
   nvptx-short-ptr,get_llvm_flags,bool,True,Keep default,No

ptxas
-----

The assembler validates native options. Run ``ptxas --help`` for the
installed version's accepted values. The first two dials have no effect when
ptxas optimization is disabled or ConSan or FPSan is active. The default
register allocation level preserves the ptxas 13.x workaround.
``ptxas-options`` replaces ``ptx_options`` and follows the individual flags
on the command line. Avoid specifying the same option twice.

.. csv-table::
   :header: "Dial", "Stage or function", "Type and values", "Default", "Suggested values", "Auto"

   ptxas-opt-level,_ptxas_flags,int --opt-level,Omitted,Default / 2 / 3,Yes
   ptxas-fast-compile,_ptxas_flags,str --Ofast-compile,Omitted,Default / mid,Yes
   ptxas-register-usage-level,_ptxas_flags,int --register-usage-level,Omitted,Keep default,No
   ptxas-allow-expensive-optimizations,_ptxas_flags,bool,Omitted,Default and both,Yes
   ptxas-def-load-cache,_ptxas_flags,str --def-load-cache,Omitted,Keep default,No
   ptxas-def-store-cache,_ptxas_flags,str --def-store-cache,Omitted,Keep default,No
   ptxas-force-load-cache,_ptxas_flags,str --force-load-cache,Omitted,Keep default,No
   ptxas-force-store-cache,_ptxas_flags,str --force-store-cache,Omitted,Keep default,No
   ptxas-disable-optimizer-constants,_ptxas_flags,bool,False,Both,Yes
   ptxas-reg-alloc-opt-level,make_cubin,int --regAllocOptLevel,2,Keep default,No
   ptxas-options,make_cubin,str of space-separated flags,ptx_options,Review each flag,No
