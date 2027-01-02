# What the V4 attention primitives do NOT cover yet

2026-08-10, updated 2027-01-02.

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing; scoped out of the
op-level slice, which was explicitly "add the primitives, emit nothing"

Most of these capabilities live in one kernel per backend rather than across the
whole attention, norm and rope tier ladder: a tier that quietly ignored a sink
or a sign would produce plausible wrong numbers. Every refusal below is a loud
error, not a silent fallback.

- **`Op::Attention { sinks }` on Vulkan** has split-K, flash and replay builds
  since `485576046`. Still left: `AttnMask::Canvas` is refused with sinks, and a
  layer that also has `key_bias` or `comp` runs the scalar `attn_kv.comp` build,
  on an f16 cache only.
- **`Op::Attention { comp }` on Vulkan** (`attn_kv.comp`'s `-DCOMP` builds)
  takes f16 raw and compressed caches and a head dim up to `ATTN_KV_MAX_HD`. The
  tensor-parallel lowering refuses it (the compressed cache has no per-rank
  split). Its cost at long context, its missing replay build and its missing
  test on Metal are in
  [deepseek-v4-compressed](../plan/deepseek-v4-compressed.md) (S9 and
  "Performance").
- **`Op::Attention { sinks }` on Metal**, causal, runs only the sinks/bias
  family (`attention_sinks_bias`): a coupled f32 or f16 cache, and no decode
  replay.
- **`Op::QkNorm { weight: None }` on Vulkan** is `rmsnorm.comp`'s `-DNO_WEIGHT`
  f32 build only; an f16 `x` (llama4's post-rope L2-norm shape) errors. V4's Q
  norm reads the f32 `wq_b` output, so nothing needs the f16 twin yet, and a
  build nothing dispatches is a build nothing tests.
- **`Op::Rope { backward: true }` on Vulkan** is static f32 NORM only
  (`rope_back`, `rope_ff_back`). NEOX+backward, f16-out and the record-once
  `_dyn` path all error. V4's de-rope is NORM on an f32 scratch (its decode
  replay is item 6 of the same plan's "Performance"). Metal's rope is one
  runtime-parameterised kernel, so it carries `backward` on every path already.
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
