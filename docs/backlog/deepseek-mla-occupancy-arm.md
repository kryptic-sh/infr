# DeepSeek attention has one subgroup tier now; the occupancy arm is still missing

2026-08-11, updated 2027-01-02.

**Tag:** deepseek · vulkan · perf · **Blocked on:** nothing

Prefill (and the decode GQA fold) is tracked in
[`plan/latent-attention-prefill.md`](../plan/latent-attention-prefill.md); the
prior `mla.comp` prefill table lives in `perf/vulkan-long-context.md`
("DeepSeek-V2-Lite MLA scalar tier").

**Still open for decode occupancy:** `INFR_PROF_OPS` at `-d 2048` (8 tokens,
`INFR_SEAM_NO_REPLAY=1`) puts `mla_sg_ff` at **94.9%** of decode GPU time —
621.2 ms of 654.4 ms, 2.9 ms per layer dispatch, down from 5.6 ms and 97.3%
before (`-DMLA_SG` in `mla.comp`, `MLA_SG_KB = 8`). What has not been touched is
**one workgroup per (row, head)**, i.e. `n_head` = 16 workgroups on a 96-CU part
at decode (~83% of the device idle). `Op::Attention`'s split-K decomposition
(`attn_partial` + `attn_combine`, chunk policy in
`infr_core::tier::adaptive_chunk`, partials pooled as
`split_pm`/`split_pl`/`split_pacc`) is the pattern to copy; `Op::Mla` has no arm
of it.

**Measured and NOT shipped: holding the fetched K across the barrier.** Holding
the leading `kv_lora_rank` V columns in registers
(`kk[MLA_SG_KB][MLA_SG_VSLOTS]`) was benched at `MLA_SG_KB` = 8
(`perf/vulkan-long-context.md`, "The held-K MLA variant") and regressed on short
prompts, even though `RADV_DEBUG=shaderstats` reported 96 VGPRs and 0 scratch
for both forms (18548 held vs 14692 re-reading). Whoever picks this up: diagnose
the mechanism first before adding a `rows`/`kv_len` selection.

**Landed, awaiting hardware perf measurement:** `kread` was replaced with
`kread2`, which loads one u32-packed f16 pair (`unpackHalf2x16`) per stride-128
lane across both the subgroup and scalar paths, halving the K-cache load count
and shrinking `MLA_SG_SLOTS` from 5 to 3 and `MLA_SG_VSLOTS` from 4 to 2 (with
even `kv_lora_rank` and `qk_rope_dim` enforced in the adapter and recorder).
Hardware A/B measurement on RX 7900 XTX is still owed.

- **`Op::Mla` disqualifies a graph from record-once decode replay — and that
  costs almost nothing.** (`Op::LightningIndexer` replays since `b04709564`.)
  `INFR_PROF_STAGES` prices that rebuild at **0.039 ms/tok of an 8.9 ms/tok**
  decode step (0.44%). Do the kernel tiers first; this is not the DeepSeek
  decode problem.
