# DeepSeek attention has one subgroup tier now; the occupancy arm is still missing

2026-08-11.

**Tag:** deepseek · vulkan · perf · **Blocked on:** nothing

Prefill, and one tile over all heads at decode, are planned in
[`plan/latent-attention-prefill.md`](../plan/latent-attention-prefill.md).

**Re-measured 2026-08-12** on the forward that adds attention to the residual
ONCE (7e778ee) — every number below is from this box today, RX 7900 XTX / RADV,
`JenniSD/DeepSeek-V2-Lite-Chat-Q4_K_M-GGUF`, oracle = `llama-bench` on
llama.cpp's **Vulkan** backend, same GGUF, `build: c629da5 (417)`. `infr` rows
are the means of three reps with the arms ALTERNATED (`INFR_NO_MLA_SG` toggled
between reps, not run in blocks):

The table is in `perf/vulkan-long-context.md`, "DeepSeek-V2-Lite MLA scalar
tier". The pre-7e778ee numbers are within noise of the "before" column, so the
doubled-residual fix moved throughput by nothing — it removed one `Op::Add` per
layer against a kernel that was 90%+ of the frame.

**What shipped: `mla.comp`'s `-DMLA_SG` builds** (`mla_sg`, `mla_sg_ff`,
`mla_sg_bias`, `mla_sg_ff_bias`), selected by `kernels::mla_sg_tier` and
dispatched through `kernel_sg(.., MLA_SG_WIDTH)`. Two structural changes to the
key loop, nothing else — same dispatch shape, same bindings, same push
constants:

- **One pass, not two.** The scalar build walks the key range twice (once for
  the row max, once to exponentiate), computing every `sq · K[j]` dot twice. The
  tier carries a running max and running denominator and rescales `sv` by
  `exp(m_old − m_new)` on the keys that raise the max — the same online softmax
  `attn_flash_partial.comp` already uses.
- **`subgroupAdd` + a batch, not a 7-deep tree per key.** The scalar reduction
  is a 128-lane shared-memory tree costing 9 `barrier()`s per key per pass, 18
  per key in total. The tier scores `MLA_SG_KB` keys per barrier (a
  `subgroupAdd` each, then one ping-ponged cross-subgroup fixup), so it pays ONE
  barrier per 8 keys — and the batch's V contributions sum in a register,
  turning 8 read-modify-writes of `sv` into one.

`MLA_SG_KB` = 8 was picked by sweeping it, everything else held (3 reps each):

| `MLA_SG_KB` | 1     | 2     | 4     | 6     | 8      | 16     |
| ----------- | ----- | ----- | ----- | ----- | ------ | ------ |
| pp2048      | 839.8 | 904.9 | 936.1 | 947.8 | 852.7¹ | 834.9¹ |
| tg64 @ 2048 | 10.7  | 12.1  | 13.2  | —     | 11.8¹  | 11.6¹  |

¹ the 8/16 columns are the SHIPPED (re-reading) form; 1–6 were measured on the
held-K form below, so the two halves of that row are not directly comparable —
they are here for the shape, and the shipped column is the A/B table above.

**Still open, and now the whole remaining gap: occupancy at decode.**
`INFR_PROF_OPS` at `-d 2048` (8 tokens, `INFR_SEAM_NO_REPLAY=1`) puts
`mla_sg_ff` at **94.9%** of decode GPU time — 621.2 ms of 654.4 ms, 2.9 ms per
layer dispatch, down from 5.6 ms and 97.3% before. At prefill (`-p 2048`) it is
**86.8%**, 2.08 s of 2.40 s, 38.5 ms per dispatch, from 50.1 ms and 89.4%. So
the kernel is still the frame, and the shape that has NOT been touched is the
one named first when this was raised: **one workgroup per (row, head)**, i.e.
`n_head` = 16 workgroups on a 96-CU part at decode, ~83% of the device idle.
`Op::Attention`'s split-K decomposition (`attn_partial` + `attn_combine`, chunk
policy in `infr_core::tier::adaptive_chunk`, partials pooled as
`split_pm`/`split_pl`/`split_pacc`) is the pattern to copy; `Op::Mla` has no arm
of it. Note prefill CANNOT be an occupancy story — 16384 workgroups there — so a
split-K arm buys the decode rows only.

**Measured and NOT shipped: holding the fetched K across the barrier.** V is the
leading `kv_lora_rank` columns of the same K row, so the V accumulation re-reads
columns the score loop already fetched. Holding them in registers
(`kk[MLA_SG_KB][MLA_SG_VSLOTS]`) was implemented and benched at `MLA_SG_KB` = 8;
the figures and the trade are in `perf/playbook.md`. It regressed against the
kernel it replaces on the short-prompt row, so the form that regresses nothing
shipped.

The mechanism is NOT understood, and the obvious hypothesis is RULED OUT:
`RADV_DEBUG=shaderstats` reports **96 VGPRs and 0 scratch for BOTH forms** (the
mla build is the largest compute shader in the dump — code size 18548 held vs
14692 re-reading), so occupancy per SIMD is identical and register pressure
cannot be the explanation. Trimming the provably-dead fifth held slot moved
pp512 by 3 t/s against the untrimmed held form, which also says registers are
not the lever. Whoever picks this up: the two forms differ only in the V loop,
so a selection on `rows`/`kv_len` (the way `flash_min_rows` and the `rows >= 64`
gates already work for `Op::Attention`) would take both wins — but find the
mechanism first.

**Landed, awaiting hardware perf measurement:** `kread` was replaced with
`kread2`, which loads one u32-packed f16 pair (`unpackHalf2x16`) per stride-128
lane across both the subgroup and scalar paths, halving the K-cache load count
and shrinking `MLA_SG_SLOTS` from 5 to 3 and `MLA_SG_VSLOTS` from 4 to 2 (with
even `kv_lora_rank` and `qk_rope_dim` enforced in the adapter and recorder).
Hardware A/B measurement on RX 7900 XTX is still owed.

- **`Op::Mla` and `Op::LightningIndexer` each disqualify a graph from
  record-once decode replay — and that costs almost nothing.** The
  decode-eligibility loop in `adapter/eligibility.rs` returns false on either,
  for stated reasons: MLA uses a non-standard kernel, and the indexer bakes its
  causal bound from the `pos` push constant at record time with no params-driven
  `_dyn` twin, so a replayed tape would select keys for the position it was
  recorded at. So every DeepSeek decode token does rebuild and re-record its
  graph — but `INFR_PROF_STAGES` prices that rebuild at **0.039 ms/tok of an 8.9
  ms/tok** decode step, 0.44%, both from the same run. A separate
  `INFR_PROF_OPS` run puts GPU at 8.2 ms/tok, which INFERS (across runs, so the
  profiler's own overhead is in it) that record+submit is the only other ~0.7 ms
  and a replay tape's whole ceiling is under a tenth of the step. Do the kernel
  tiers first; this is not the DeepSeek decode problem.
