# What `Op::CompressPool` does NOT cover yet

2026-08-13.

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing; scoped out of the
op-level slice, which was explicitly "add the primitive, emit nothing"

`Op::CompressPool` is implemented and parity-tested on CPU + Vulkan (and
typechecked on Metal): the four ggml nodes both V4 compressor variants share,
fused, with the permutes folded into the indexing. What is left:

- **An all-`-inf` window returns `0.0`, deviating from ggml's `NaN`.** The
  reasoning is on `Op::CompressPool`'s doc and in `docs/models/deepseek-v4.md` §
  "The compressed-KV state machine", "`Op::CompressPool`"; the ggml behaviour
  was read off `ggml_vec_soft_max_f32` in `ggml-cpu/vec.cpp`, not assumed. What
  is NOT established is whether a real V4 forward pass ever PRODUCES such a
  window — `dsv4_build_comp_plan` should only ever pool blocks with at least one
  real row, so the case may be unreachable in practice. If it turns out to be
  reachable, the choice of `0.0` becomes a numerical difference from llama.cpp
  worth re-arguing rather than a defensive default.
- **Scores are assumed finite-or-`-inf`.** A `+inf` or `NaN` score is out of
  contract and unchecked on every backend; it would produce `NaN` silently. The
  gather that feeds it (`Dsv4CompPlan::gather_read_idxs` in `seam/dsv4_plan.rs`,
  called from `seam/dsv4_emit`) is what should make that impossible; whether it
  does was not checked.
- **Perf is unmeasured, and the kernel is the obvious shape, not a tuned one.**
  Vulkan and Metal run one thread per output element, each walking its own
  window with stride `n_embd`, and read `scores` twice (max pass, then exp
  pass). At HCA's `window = 128` that is 128 strided loads per lane; a
  workgroup-cooperative form (one group per block, lanes splitting the window, a
  subgroup max/sum reduction) is the natural next step; `seam/dsv4_emit` calls
  the op now, but no profile has sized it. The CPU arm keeps two `n_embd`-wide
  scratch vectors per block, allocated inside the chunk closure — fine for a
  test, worth hoisting if it ever runs hot.
