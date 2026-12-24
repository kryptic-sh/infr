# What hash-routed MoE / the SwiGLU clamp do NOT cover yet

2026-08-13.

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing

Hash routing now EMITS and generates on CPU + Vulkan: `Op::GatherI32`
(`gather_i32.comp`, and the CPU interpreter arm) reads the token's row of
`blk.N.ffn_gate_tid2eid` into the `[batch, n_expert_used]` selection
`Op::MoeFfn::expert_ids` consumes, and `generate_dense_backend` no longer
refuses a hash-routed layer. See `docs/models/deepseek-v4.md` § "Hash routing
and the SwiGLU clamp". What is left:

- **`Op::GatherI32` is REFUSED on Metal**, by name, in `run_op`, and a V4 MoE
  layer cannot run there anyway: the Metal DEVICE `Op::MoeFfn` path refuses any
  gating but `MoeGating::Softmax` with an error and V4's gating is mandatory
  `SqrtSoftplus` (recorded since 2026-08-10), so implementing the gather alone
  would only move the failure one op later. Hash routing and the clamp are
  implemented there (`moe_topk`'s `hash` flag, `gatedact_f32`'s
  `do_clamp`/`limit`) and `moe_ffn_hash_routing_parity` covers the softmax
  shape; the sqrt-softplus refusal is the real blocker and is untouched. Whoever
  lifts the refusal owns the gather too: one small MSL kernel, or a host arm
  beside `Op::MoeFfn`'s existing host fallback, which already implements
  `expert_ids`.
- **The gather has NO `_dyn` twin and was not considered for the replay tape.**
  It falls through `decode_eligible`'s `_ => {}`, i.e. it is treated as
  replay-safe (it is: pos-independent, and its `ids` input is the same buffer
  `Op::EmbedGather` reads under the chained decode). Nothing exercises that,
  because V4 is excluded from the tape outright for four other reasons (§
  [`dsv4-attention-primitives`](dsv4-attention-primitives.md)). Re-examine when
  V4 gets its tape.
- **The gather runs once per hash layer per step, un-fused and unmeasured.** All
  `hash_layer_count` layers gather the SAME token's ids at the same `n_used`
  width, so the whole selection could be one dispatch over a stacked table (or
  cached across layers) instead of one dispatch each. At `hash_layer_count = 3`
  on the shipped file that is 3 dispatches of 6 threads — expected to be noise
  next to the MoE itself, but nothing was profiled.
- **The table is read as ONE bound storage buffer** (size and rationale in
  `docs/models/deepseek-v4.md` § "Hash routing and the SwiGLU clamp"; 8 MB at a
  256k vocab and `n_used = 8`), and `Recorder::vkb` asserts the range against
  the device's real `maxStorageBufferRange`. A future table that tripped that
  assert would need a `-DSTREAMED` twin, which does not exist.
- **`batch > 1` runs on the CPU only** (the CPU side is in
  `docs/models/deepseek-v4-prefill.md` § "Batched prefill"). On Vulkan V4 still
  prefills one position per graph (§ [`dsv4-graph-left`](dsv4-graph-left.md),
  the GPU backends bullet), so `gather_i32.comp` has run at `rows > 1` only in
  the op-level parity test.

- **The Vulkan PAGED MoE path refuses both features.** `execute_paged_moe`
  returns an error for `expert_ids` and for a clamp with
  Sigmoid/`weight_before`. The pager exists for an expert bank too large for
  VRAM (Llama-4-Scout); a V4 hash layer is not that model, and a second untested
  hash path there would have had no caller. If a V4 checkpoint ever needs the
  pager this is the gap.
- **Vulkan's strided/sigmoid gated forms refuse the clamp.** `gelu_mul_off`
  (gemma4's per-layer-embd gate) and `mul_sigmoid` push the clamp words as zero
  and the adapter returns an error if a clamp reaches them. V4 is SiLU, so
  nothing needs them; a future clamped GELU-with-strides would.
- **Performance was not considered.** The clamp adds a workgroup-uniform branch
  and one `min`/`clamp` per element to `silu_mul`/`silu_mul_fused` — expected to
  be free, not measured. `moe_topk`'s hash branch replaces the whole `n_used`
  reduction with an `n_used`-element copy, so it can only be faster; also not
  measured.
