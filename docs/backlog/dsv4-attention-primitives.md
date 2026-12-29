# What the V4 attention primitives do NOT cover yet

2026-08-10.

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing; scoped out of the
op-level slice, which was explicitly "add the primitives, emit nothing"

Each of the three new capabilities lives in exactly ONE kernel per backend
rather than across the whole attention/norm/rope tier ladder. That was
deliberate — a tier that quietly ignored a sink or a sign would produce
plausible wrong numbers, and there is no caller yet to justify the fan-out — but
the V4 wiring slice inherits the list. Every refusal below is a loud error, not
a silent fallback.

- **`Op::Attention { sinks }` on Vulkan** runs only `attn_kv.comp`'s `-DSINKS`
  build: f16 K/V, bound descriptors, static recording, causal/SWA. Refused: a
  Q8_0 or any other non-f16 cache (the dequant→f16 prepass sits below the early
  return that routes to the sinks kernel), and `AttnMask::Canvas`.
  `decode_eligible` also returns false for any graph containing a sinks op, so a
  V4 decode loses the record-once replay tape. Nothing routes to flash,
  non-FA-coopmat, split-K or the mrows tier, so a sinks layer runs the scalar
  one-workgroup-per-(row, head) kernel at every depth — the thing `attn_partial`
  exists to avoid. A perf pass means teaching at least `attn_partial` +
  `attn_combine` the sink (it folds cleanly into the combine's final `(m, l)`,
  which is where the split-K partials already merge).
- **`Op::Attention { comp }` on Vulkan** (2026-11-16) is `attn_kv.comp`'s four
  `-DCOMP` builds (with and without sinks and the segment bias): f16 raw and
  compressed caches, head dim up to `ATTN_KV_MAX_HD`, static recording only
  (`decode_eligible` refuses it). It is the scalar one-workgroup-per-(row, head)
  kernel and attends EVERY visible compressed key, masking the unselected ones
  with the bias, so a CSA layer's cost grows with `n_visible` (ctx/4) where the
  reference's flash path compacts to the top-k (`docs/models/deepseek-v4.md`,
  "Where upstream's fused DeepSeek kernels live"). The tensor-parallel lowering
  refuses it (the compressed cache has no per-rank split). **Metal refuses
  `comp`** outright: V4's head dim 512 is past its attention bound, so a kernel
  there would serve no model yet
  ([deepseek-v4-compressed](../plan/deepseek-v4-compressed.md) S10). Metal's
  indexer kernel takes `block_ratio` but has not run anywhere; the macOS CI job
  runs `crates/infr-metal/tests/parity/indexer.rs`, whose indexer case is
  ratio 1.
- **The CPU attention arm widens the compressed prefix to f32 on every call**
  (2026-11-16): `len` rows per op, the same pattern as its raw cache, so a CSA
  layer at long context converts `ctx/4` rows per decode step before attending
  any of them. Converting per key inside the dot (or an f32 shadow cache) would
  remove it; not measured yet
  ([deepseek-v4-compressed](../plan/deepseek-v4-compressed.md) § 2).
- **`Op::Attention { sinks }` on Metal** runs only `ATTN_SINKS_KERNEL`'s two
  instantiations (`attention_sinks_f32`, `attention_sinks_f16kv`). Refused: a
  decoupled or quantized K/V pair, `AttnMask::Canvas`, and the decode-replay
  tape. Same tier story as Vulkan.
- **`Op::QkNorm { weight: None }` on Vulkan** is `rmsnorm.comp`'s `-DNO_WEIGHT`
  f32 build only; an f16 `x` (llama4's post-rope L2-norm shape) errors. V4's Q
  norm reads the f32 `wq_b` output, so nothing needs the f16 twin yet, and a
  build nothing dispatches is a build nothing tests.
- **`Op::Rope { backward: true }` on Vulkan** is static f32 NORM only
  (`rope_back`, `rope_ff_back`). NEOX+backward, f16-out and the record-once
  `_dyn` path all error. V4's de-rope is NORM on an f32 scratch. Metal's rope is
  one runtime-parameterised kernel, so it carries `backward` on every path
  already.
- **A V4 graph cannot take the record-once decode replay tape at all** — four of
  its ops (`Attention{sinks}`, the three `HyperConnect*`, `Rope{backward}`,
  `QkNorm{weight:None}`) have no `_dyn` twin, so `decode_eligible` is false and
  the seam's mirror gate excludes `c.deepseek4` explicitly. Every V4 decode
  token therefore rebuilds + recompiles its graph. That is a real per-token host
  cost (the thing the tape exists to remove) and the first perf item for this
  arch.
- **`Op::Linear` with `w_off` on an F16 weight is still refused on Vulkan.** F32
  now rides a shifted `bufferDeviceAddress` base (the grouped output
  projection's caller); F16 would need the same at `matmul_proj` / `linear` /
  `native_gemv_f16_anyk_noext`, plus a `w_off % 2 == 0` obligation on the two
  that read the weight as packed u32 words. Nothing produces an f16 `w_off`
  today.
- **gemma4's V-norm and llama4's L2-norm still pass a ones-vector weight** to
  `Op::QkNorm`. They could pass `None` and drop a per-graph `head_dim`-float
  allocation each; the numbers are bit-identical (`x * s * 1.0` is `x * s` in
  IEEE, which `qknorm_weightless_matches_a_ones_weight` asserts at
  `max_err == 0`). A cleanup, not a defect. Blocked for llama4 by the missing
  f16-x weightless kernel above (its L2 norm reads f16); for gemma4, no gemma-4
  model is cached here to confirm its goldens after the change.
