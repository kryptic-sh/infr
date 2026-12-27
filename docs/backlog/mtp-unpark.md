# What it takes to turn MTP back on

2026-12-08.

`mtp_enabled()` in `crates/infr-llama/src/mtp.rs` returns `false`, so
`INFR_MTP=1` is ignored and the `Qwen3.5-*-MTP` files run the ordinary decode
path. The cause and the design are in
[`models/mtp.md`](../models/mtp.md#mtp-is-parked-2026-07-31); this item is the
way back: the gate in front of it, and the first bugs a re-enable hits.

**Decide when un-parking:** whether the MTP driver and the Metal draft-model
`SpecMetalChat` should share one speculative-decode driver; today they share
only `spec_accept`.

- **Blocked on:** `mtp_spec_matches_target_only_greedy` in
  `crates/infr-llama/tests/cpu_backend/mtp.rs`, which is `#[ignore]`d and
  deliberately not weakened. The int8-activation decode kernels carry per-token
  rounding noise, and the verify batch and the decode chain it must match run at
  different positions and KV state, so a close-margin greedy argmax flips. It is
  not a bit-identity bug (`mmv_row1_bit_identical` passes) and not an accuracy
  cliff (all 13 `gpu_seam_matches_cpu_*` pass).
- **Option 1, an accuracy mitigation (the one named so far):** re-verify in f32
  when the top-2 logit margin is tight. mtp.md says this, not faster kernels, is
  what re-enabling needs.
- **Option 2, change the contract:** accept that MTP is no longer
  token-identical to plain greedy and drop the identity test. mtp.md's stance is
  against it: the assertion is correct and stays, and the guarantee is what made
  MTP a pure speedup rather than a quality trade.
- **No MTP run with the PR 105 to 107 parameters forced.** None was made with
  `attn_split.decode_min_chunk=16` or `gemv.kq_fma=true` forced, nor on Windows.
  The unforced result on RADV, where `mtp_spec_matches_target_only_greedy`
  passes on the RX 7900 XTX and fails on the Raphael iGPU, is in
  `docs/testing/gpu-tolerance.md`, "The GPU gate on RADV, 2026-11-23".
- **Decode and verify on two builds:** `mmv_mrow.m1_decode` (on for discrete Xe1
  under Mesa ANV) runs a one-row decode of Q4_K and Q6_K on a build of its own.
  `mmv_row1_bit_identical` passes with it on an Arc A750, an RX 7900 XTX and a
  Raphael iGPU; on any other card that turns it on, run that test with the
  parameter on, or turn it off for MTP.
- **Also before unparking:** the MoE verify tier mismatch under
  `mmv_mw.moe_float` (the "MTP verify on a MoE model" bullet of
  [`moe-switch-decisions-queued`](moe-switch-decisions-queued.md) says "resolve
  before MTP is un-parked for MoE models"), and the persistent-session conflict
  with `mtp_vk` (below).
- **Found by the 2026-12-09 read of `mtp/` against llama.cpp** (nothing run):
  - **The draft starts one position late** (confirmed by reading both sides).
    `generate_mtp_spec_core` sets `id_last = next_tok; n_past = committed.len()`
    after pushing the token, so each draft feeds `id_last` at a position past
    its own; `speculative-simple.cpp` keeps `n_past = inp.size() - 1` and drafts
    `id_last` at `pos0 = n_past`. In later cycles the head's KV holds the token
    twice and every draft step is shifted by one; in the first cycle the pair is
    `(t[p-1], h[p-1])` at `p` where the reference uses `(t[p-1], h[p-2])` at
    `p-1`, an input the head was not trained on. The reprime branch repeats it.
    It costs acceptance rate, not identity (the verify still decides every
    token), and no test compares the head's drafts with the reference's token by
    token: `mtp_head_trunk_acceptance_rate` prints its rate and gates nothing.
    Fix it before measuring MTP's speed.
  - **The head's own embedding is ignored on the host path.**
    `resolve_own_embed_table` is never called; `draft`, `draft_stochastic` and
    `catch_up` use the trunk's `token_embd` while `draft_chain` uses
    `nextn.embed_tokens`, and the reference prefers the head's table. Latent:
    the shipped 4B file has no such tensor.
  - **The sampling gaps are confirmed** (first found 2026-11-12): no penalty or
    logit bias reaches `run_verify`, `truncated_dist` or `draft_stochastic`, and
    one RNG feeds the drafts before the accept coins, so a seed gives different
    text than plain decode.
  - Read clean: the head graph op for op against `qwen35.cpp`'s MTP block, the
    loader's names, shapes and refusals, `catch_up`'s pairing, head-KV cleanup,
    the bonus token and the DeltaNet rollback bookkeeping.
- **Found by the 2026-11-12 read of `mtp/`** (`tests/cpu_backend/mtp.rs` still
  calls the public API):
  - **Per-request sampling does not reach the MTP branch.** Since `44aef85b` the
    speculative generators take `req` and poll its cancel latch; the request's
    sampling is still lost (above).
  - **It cannot give output identical to plain decode** beyond the documented
    int8 noise: candidates are computed at `m > 1` where decode uses `m = 1`; a
    qwen35 rollback re-prefills committed rows at another batch size; and at
    `temp > 0` `spec_accept_stochastic` preserves the distribution but consumes
    the RNG in another order, so a seed gives different text.
  - It reports `natural_stop: false` always; a snapshot failure aborts the whole
    generation where the decode loop degrades; and `mtp_restore_delta`'s callers
    leave `cached` / `written_end` unchanged when a restore fails part-way
    (harmless today: the state is a local dropped on the error).
  - Not read then: `build_mtp_graph`, `build_mtp_draft_chain_graph`,
    `upload_mtp_head_bufs`, `load_mtp_head`.
- **MTP sessions are sized outside the context fit** (2026-11-15, read, not
  run). With MTP on, `generate_mtp_spec_*_timed` sizes the head's K and V cache
  (`MtpHeadSession::build`) and a fresh trunk session (`run_verify` into
  `generate_dense_backend`, which takes `max_ctx` as given) to the prompt, the
  reply and `DEFAULT_N_MAX + 8`, per call (`MtpBudget::of` holds the reply to
  `--ctx`, else the trained context, and caps that capacity at it, with no fit
  to VRAM, so a trunk session shrunk to the memory left can end a long reply in
  `ContextOverflow` instead of `ctx_full`); `DenseSeamChat`'s MTP branch of
  `generate`, and its warmup, never open the fitted persistent session. When the
  head's allocation is refused, `build` returns the error and the request fails,
  with no fallback to plain decode. The conflict:
  `DenseSeamChat::generate_constrained` always opens the fitted persistent
  session, which the default context sizes to fill VRAM, and keeps it, so a
  later MTP `generate` allocates the trunk session and the head's cache on a
  second `VulkanBackend` (`mtp_vk`) beside it, and a server that answered one
  forced tool call first can have every MTP request refused. The fix belongs to
  the session lifetime (share the persistent session, or drop it before an MTP
  turn), not to the fit (`kv_bytes_estimate_fmt`). Nothing counts the head's own
  copy of the embedding table (`build_embed_chain_buf`) on GPU backends that run
  the fused draft chain either. The trunk estimate also counts one snapshot copy
  that a device with a one-step decode chain (CPU, Metal) never allocates, a
  small over-count on the safe side.
- **Does each MTP reply keep device memory?** (2026-12-26, read, not run).
  `DenseSeamChat` keeps one backend for every reply (`mtp_vk`), while
  `generate_mtp_spec_vulkan_timed_on` binds the weights anew per call, and
  `BdaWeightArena` never reuses the space of a freed weight. Compare the device
  memory after the first, second and third reply (`INFR_PROF_VRAM=1`).
- **Not measured:** the speed MTP would give after either option. mtp.md's only
  figures are the llama.cpp oracle's and the parked rationale's.
