# MTP (multi-token prediction) speculative decoding — qwen35 single-head

Issue #33. Reference: llama.cpp master (`--spec-type draft-mtp`, merged
2026-05-16 from PR #22673): `common/speculative.cpp`
`common_speculative_impl_draft_mtp` (the driver) and `src/models/qwen35.cpp`
`graph_mtp` (the head graph). Model: `unsloth/Qwen3.5-4B-MTP-GGUF:UD-Q4_K_XL` —
the `nextn.*` head tensors are baked into the MAIN GGUF (no sibling file for
qwen35; the `--mtp`/`mtp-*.gguf` sibling download flow is for other arch
families). llama.cpp reports ~1.5-2× generation speedup.

> **Status: ENABLED.** `mtp_enabled()` in `crates/infr-llama/src/mtp.rs` returns
> `true`, so `INFR_MTP=1` drives self-speculative MTP on `qwen35` head-bearing
> GGUFs across CPU, Vulkan, and Metal, and on `qwen35moe` ones on CPU, Vulkan,
> and Metal (real Ornith-1.5-35B on an Apple GPU in #230, where the MoE head ran
> but self-speculation was slower than plain decode at alpha 0.15 —
> [`backlog/mtp-moe-metal-speed.md`](../backlog/mtp-moe-metal-speed.md)). Greedy
> target-identity (`mtp_spec_matches_target_only_greedy` on CPU and Vulkan),
> `RequestCtx` sampling/penalties/`logprobs`/`natural_stop`, cached
> `MtpHeadCache` VRAM reuse, and `hy_v4_flash` NextN skip are all landed.
> Unified speculative decoding (`SpecChat`, `--draft` / `--spec-ngram`) is
> described in
> [Unified speculative decoding (`SpecChat`)](#unified-speculative-decoding-specchat).
> How the Metal path measured historically is in
> [`backends/metal.md`](../backends/metal.md#mtp-multi-token-prediction-infr_mtp1).

## The head, exactly (qwen35: ONE MTP layer, `n_layer_nextn = 1`)

Tensors at `blk.{n_layer}.nextn.*` (the layer index AFTER the trunk), plus a
full standard qwen35 ATTENTION-layer tensor set at the same index:

- `nextn.eh_proj [2*ne, ne]`, `nextn.enorm [ne]`, `nextn.hnorm [ne]`
- `nextn.embed_tokens [ne, vocab]` (optional — falls back to the main tok_embd)
- `nextn.shared_head_head [ne, vocab]` + `nextn.shared_head_norm [ne]` (optional
  — fall back to the main output/output_norm)
- `attn_norm/attn_q (interleaved q+gate!)/attn_k/attn_v/attn_q_norm/attn_k_norm/ attn_output/attn_post_norm/ffn_gate/ffn_up/ffn_down`
  — the EXACT layer shape infr's unified runner already executes for qwen35
  full-attention layers (interleaved per-head q/gate split, sigmoid out-gate,
  qk-norm, m-rope sections ≡ NEOX at a single position, SwiGLU).

A **`qwen35moe` head** (Ornith-1.5-35B-A3B, issue #230) is the same layer with
the trunk's MoE FFN in place of the dense one: `ffn_gate_inp [ne, n_expert]`,
the stacked per-expert banks `ffn_gate_exps`/`ffn_up_exps`
`[ne, n_ff_exp, n_expert]` and `ffn_down_exps` `[n_ff_exp, ne, n_expert]`, plus
— when the file's `expert_shared_feed_forward_length` is nonzero — the shared
expert `ffn_gate_inp_shexp [ne]` (the per-token sigmoid gate logit),
`ffn_gate_shexp`/`ffn_up_shexp` `[ne, shexp_ff]` and `ffn_down_shexp`
`[shexp_ff, ne]`. Everything else (attention, `nextn.*` bridge, the three
optional fallbacks) is identical, and its routing is the trunk's: softmax over
experts, top-`n_used` renormalized, SwiGLU experts, weight after the FFN
(`seam/runner/ffn.rs`'s `emit_moe`).

Forward for one draft row `(token t_{p+1}, target hidden h_p, position p+1)`:

```
e = rmsnorm(embed(t_{p+1}), enorm)        # embed from nextn.embed_tokens (or main)
h = rmsnorm(h_p, hnorm)                   # h_p = target's POST-output_norm hidden at p
x = eh_proj @ concat([e; h])              # [2ne] -> [ne]
x = qwen35_attention_layer(x, pos=p+1)    # own KV cache; standard causal attention
h_mtp = rmsnorm(x, shared_head_norm || output_norm)   # ALSO fed back when chaining drafts
logits = (shared_head_head || lm_head) @ h_mtp
```

**`h_p` is the target's hidden state AFTER `output_norm`** — exactly the lm_head
input the runner already materializes (`res->t_h_nextn` in the reference; the
`llama_get_embeddings_nextn` staging API reads it per batch row).

## The driver (single-head mode: `n_mtp_layers==1`, not mem-shared, not chained)

Two hooks around the ordinary target decode:

1. **`process(batch)` — catch-up, after EVERY target prefill/decode ubatch**:
   decode the same tokens through the MTP layer with the h input SHIFTED RIGHT
   by one (`embd[i] = h_tgt[i-1]`, `embd[first] = pending_h` carried from the
   previous batch), so the MTP layer's own KV always covers all committed
   positions. Afterwards stash `pending_h = h_tgt[last]`. (This is why MTP needs
   the target's h for EVERY prompt/verify row, not just sampled rows.)
2. **`draft(id_last, n_past)`**: feed `(id_last, pending_h)` at `pos = n_past` →
   greedy-sample the MTP logits. Loop: append ONLY the new token (the MTP KV
   grows), with `h` = the MTP head's OWN `h_mtp` from the previous draft row
   (the head self-chains during drafting). Stop when the top prob `< p_min`
   (only high-confidence drafts) or `n_max` tokens drafted (llama.cpp example:
   `--spec-draft-n-max 6`).

Verification is the ordinary spec verify (one batched target forward over the
draft, longest accepted prefix): `spec_accept`, on the multi-row verify path.
The next `process()` call over the verify batch naturally re-syncs the MTP KV to
whatever was accepted (draft-region KV rows are simply overwritten at the same
positions).

## How infr runs it

Parts, all under `crates/infr-llama/src/`:

- **Config and weights.** `Config::from_gguf` splits the GGUF's `block_count`
  into the trunk (`n_layer = block_count − nextn_predict_layers`) and
  `n_layer_nextn`. Only a single `qwen35` head is driven (`mtp::load_mtp_head`),
  dense (`qwen35`) or MoE (`qwen35moe` — `MtpHeadWeights::ffn` is an
  `MtpFfnWeights::Dense`/`Moe` enum, so the MoE tensor set is required of an MoE
  head and refused when absent or mis-shaped; a fused `ffn_gate_up_exps` bank,
  the router's `ffn_gate_inp.scale` or per-expert `ffn_*_exps.scale` vectors at
  the head layer are refused by name — the head's `Op::MoeFfn` runs the separate
  banks the trunk does, with none of the three); `deepseek32` and `hy_v4_flash`
  (plus other NextN-carrying families) load trailing `nextn.*` tensors as
  skipped/optional so trunk logits match header-only exports bit-for-bit, while
  `load_mtp_head` refuses `hy_v4_flash` draft execution by name
  (`"hy_v4_flash: the MTP block is not supported yet"`). `mtp::load_mtp_head`
  locates and shape-checks the head's tensors (a `prism.hadamard` model is
  refused) and falls back to the main `token_embd`/`output`/`output_norm` for
  the three optional tensors; `resolve_own_embed_table` is wired on the host
  `draft`, `draft_stochastic`, and `catch_up` paths as well as `draft_chain`
  when `nextn.embed_tokens` is present.
- **The `h` tap.** The unified runner can output the LM-head input rows (post-
  `output_norm`, one op earlier than `logits`): the sampled frontier row on
  decode, and every row of a verify batch (`verify_dense_*_with_h`).
- **The head.** `build_mtp_graph` emits the forward above as a 1-layer graph
  reusing the qwen35 full-attention emission, over the head's own KV. A
  `qwen35moe` head's FFN is `emit_ffn_moe`: one `Op::MoeFfn` over the router and
  the stacked banks, the shared expert's split SwiGLU behind the per-token
  sigmoid gate, `Op::MoeSharedExpertAdd`, then the residual — the ops the
  trunk's `emit_moe` emits, at `rows` = the step's rows (1 when drafting). CPU,
  Vulkan and Metal all run both ops, and the head takes the same per-backend
  binder its dense self did (`cpu_head_bind`, `vulkan_upload_bind`, the Metal
  closure). `MtpHeadSession::{catch_up, draft}` are the driver's two hooks;
  `draft_chain` fuses the greedy draft loop into one graph submission (and the
  verify step alone decides which tokens commit, so the head's numerics only
  ever move the acceptance rate); `draft_stochastic` serves temperature sampling
  with an independent deterministic `draft_rng`. `DEFAULT_N_MAX` is 6 and
  `DEFAULT_P_MIN` is 0.0 (the oracle run's values), so `n_max` alone bounds a
  draft.
- **The loop and greedy identity.** `generate_mtp_spec_core` is backend-generic,
  with `generate_mtp_spec_{vulkan,metal,cpu}*` wrappers in `mtp/backends.rs`;
  the CPU one is the exact f32 acceptance oracle. It primes as plain generation
  starts (see "The prime" below) and drafts at `pos0 = committed.len() - 1`
  (matching `speculative-simple.cpp`; the reprime branch uses the same offset).
  On GPU greedy verify batches, rows whose top-2 logit margin is below
  `TIGHT_MARGIN_THRESHOLD` (`0.5`) are re-verified in f32 at `m = 1`
  (`run_m1_reverify`) so int8-activation / multi-row rounding noise cannot flip
  close-margin argmax tokens relative to non-speculative greedy decode, and
  Vulkan MoE verify batches stay on the float/bit-identical tier. The verify
  forward itself takes MoE layers for one arch, `qwen35moe`
  (`seam/runner/verify.rs` refuses gemma E2B and every other MoE arch by name):
  its layers go through the same `Op::MoeFfn` prefill dispatches. That gate is
  on the arch, not on the caller: every verify entry —
  `SeamModel::verify_dense_*` / `verify_rows_cpu_with_h`, `SpecChat`'s
  `target.verify_suffix` (`--draft`, `--spec-ngram`, the specialized drafters)
  and the MTP loop — now accepts a `qwen35moe` target, and only the MTP loop has
  been run on one. The one height limit: a verify batch is one `Op::MoeFfn` at
  `m` rows, not chunked, so where the placement scope pins the small-m expert
  row cap (Vulkan only — expert widths that fail `moe_expert_gemm_widths_ok`, or
  no batched expert GEMM serving the model's experts: the packed int8 arm off or
  unavailable and the batched fp32 K-quant arm not covering their banks) a batch
  taller than `MOE_SMALL_M_CHUNK_MAX_ROWS` is refused by name instead of
  scheduled at that height (`seam::moe_chunk_cap`). The prime is the chunked
  prefill, so a long prompt is not held to it. What that guard does not cover
  (the trunk's `MOE_MMQ_DTYPES` dtype scan) and why is in
  [`backlog/mtp-moe-verify-chunking.md`](../backlog/mtp-moe-verify-chunking.md).
  `RequestCtx` sampling overrides (penalties, `logit_bias`, `min_p`,
  `logprobs`), stop sequences, and `natural_stop` propagate through
  `generate_mtp_spec_core`.
- **The prime.** The trunk must hold what plain generation's would, so the prime
  is its two steps through its own code: the un-cached prompt up to its last
  token goes through a plain `max_new == 0` forward (the same chunks, `ubatch`
  split, kernel choices, layer-major order and per-token fallback), which also
  returns each row's `h` (`ForwardJob::h_fed`) for the head's catch-up, and the
  last token is one `m = 1` step. A verify of those rows would not do:
  `Graph::mtp_verify` picks decode's kernels for them (on Vulkan, Q4_K and Q6_K
  at 2 to 16 rows take the fp32 GEMV where prefill takes the int8 one). The
  reverse holds after the prompt: a batched forward of generated rows (the
  re-prime and the dense `m = 1` re-verification's catch-up) carries
  `mtp_verify` (`ForwardJob::decoded_rows`). Where a recurrent state is rebuilt
  from position 0 mid-run, the prompt's rows are prefilled again first. One
  limit: plain generation feeds the last prompt token, and a suffix too short to
  batch, through the decode replay plan where the backend has one, and MTP runs
  static graphs for them
  ([`mtp-verify-bit-identity`](../backlog/mtp-verify-bit-identity.md)). Tests:
  `mtp/spec/prime_tests.rs`.
- **Session reuse and VRAM budget.** `DenseSeamChat` shares its persistent
  `DenseVulkanSession` backend with a cached `MtpHeadCache`
  (`ensure_mtp_head_cache` / `generate_mtp_spec_vulkan_session_tokens`), reusing
  uploaded head weights and 1-layer KV buffers across turns so `BdaWeightArena`
  memory stays flat. `CpuDenseChat` / `CpuSession` likewise keeps per-slot
  `MtpHeadCache` and draft state beside each conversation slot (`CpuMtpSlot`),
  reusing kept trunk and head KV prefixes across turns and carrying
  `SeamKv::mtp_snapshot_delta` across `SeamKv::grow`. `kv_slot_allocs`
  (`crates/infr-llama/src/seam/kv_size.rs`) accounts for the head KV cache and
  `build_embed_chain_buf` (`mtp_embed_chain_bytes`), and `DenseSeamChat`
  degrades cleanly to plain decode (`mtp_degraded`) if head allocation is
  refused. A `qwen35moe` head's expert banks are the exception to the budget
  story: the head uploads through `vulkan_upload_bind`, never
  `vulkan_moe_binder`, so its routed banks are always resident and unpriced by
  `moe_placement`
  ([`backlog/mtp-moe-head-placement.md`](../backlog/mtp-moe-head-placement.md)).
- **The gate.** `mtp::should_use_mtp` is the one opt-in decision the three chat
  backends share: `INFR_MTP=1`, `mtp_enabled()` (`true`), and a GGUF whose
  `cfg.n_layer_nextn > 0`. Each asks it through `mtp::MtpGate`, which loads the
  head on a yes. `infr bench --mtp` is that command's explicit opt-in to an
  `mtp` arm beside the baseline (plain `infr bench` matches `llama-bench` and
  loads no head), and `infr compare` an `mtp128` column gated on
  `mtp_enabled()`.

Runtime notes:

- **Rewind and checkpointing.** DeltaNet's recurrent state is append-only, so
  the trunk's KV cannot be truncated after a rejected draft. By default the loop
  snapshots the DeltaNet state at each clean committed boundary
  (`mtp_snapshot_delta`) and restores it after a partial or zero-accept cycle
  (`mtp_restore_delta`), so the next verify re-prefills only the committed
  suffix since that boundary. The boundary advances only on a full accept; the
  re-prime pass (`spec.mtp_reprime`, off with `INFR_MTP_REPRIME=0`) bounds the
  window by re-prefilling the suffix on its own once the next verify would pass
  `MTP_REPRIME_MAX_M` (`8`) rows. Only with the checkpoint off
  (`INFR_MTP_CKPT=0`, `spec.mtp_ckpt`) does a cycle whose committed stream does
  not exactly extend the trunk's cached tokens re-prefill the whole conversation
  from position 0.
- **The head graph is rebuilt per `forward`**, because `Op::Attention::kv_len`
  and `Op::WriteKv::pos` are baked into the graph. `INFR_PROF_STAGES=1` prints
  the per-cycle `draft`/`verify`/`catchup` time and the build/exec split;
  `MtpTiming` carries the same sums to `bench` and `compare`.
- **Roughly 9 ms per cycle** was the measured cost of `n_max = 6` separate
  submit, wait and readback round trips on Qwen3.5-9B (about 0.9 ms a step of
  pure overhead); `draft_chain` exists to remove it.

Verify batches and the attention tiers:

- **The guard:** a verify batch below `SPLIT_K_END_ROWS` rows is kept off flash,
  nc_fa and the rows-batched tier, in `flash_prefill_admits`, `nc_fa_admits` and
  `batched_attn_ok`. Tests:
  `an_mtp_verify_batch_is_not_admitted_to_flash_prefill`,
  `an_mtp_verify_batch_is_not_admitted_to_nc_fa`,
  `an_mtp_verify_batch_is_not_admitted_to_the_batched_attention_tier`, and the
  GPU test `an_mtp_verify_graph_dispatches_the_per_row_split_k_kernel`.
- **Left as it was, by design:** a verify batch of `SPLIT_K_END_ROWS` rows or
  more (a recurrent state's rebuild with the checkpoint off, over a long reply)
  still takes flash or non-FA, and differs from decode there. The decode floor
  serves only the rows `split_ok` takes, and non-FA's score scratch grows with
  the square of the prompt.
- **What reached those tiers before the guard:** flash needed hd 128, f16
  coopmat, `rows * nkv >= attn_flash.min_head_rows`,
  `rows >= attn_flash.min_rows` and `attn_flash.min_kv_deep` keys. nc_fa needed
  no f16 coopmat, `rows * nkv >= attn_nc_fa.min_head_rows`, the same `min_rows`
  and `min_kv_deep`. On Intel Xe1 ANV,
  `intel-xe-lp-anv-integrated-attn-depth-short` lowers `min_kv_deep` and
  `intel-xe-lp-anv-integrated-nc-fa-head-rows` lowers
  `attn_nc_fa.min_head_rows`; on the integrated RDNA2 `AMD_PROPRIETARY` part,
  `amd-proprietary-rdna2-integrated-attn-depth-short` lowers `min_kv_deep`; on
  the MX550, `nvidia-mx550-nc-fa-head-rows` raises `attn_nc_fa.min_head_rows`.
  The rows-batched tier needed `attn_mrows.min_rows` and `attn_mrows.min_kv`, or
  its 8-row arm at hd 128 below `attn_flash.min_head_rows`.
- **The only MTP model under test, Qwen3.5-4B-MTP, is hd 256.** It never
  qualified for flash (hd 128 only) or the rows-batched tier (hd up to 128), so
  for it only the nc_fa guard matters.

## Unified speculative decoding (`SpecChat`)

Alongside self-speculative MTP (`INFR_MTP=1`), `SpecChat`
(`crates/infr-llama/src/chat/spec.rs`) and the `SpecTarget` / `SpecDrafter`
driver (`crates/infr-llama/src/seam/model/spec.rs`, `generate_spec_core`) unify
target-verify speculative decoding across CPU, Vulkan, and Metal for both greedy
(`spec_accept`) and stochastic (`spec_accept_stochastic`) decoding, with
`RequestCtx` cancellation, sampling overrides, adaptive `k` (`--spec-k` /
`spec.k`, default 6), and DeltaNet/Mamba recurrent `snapshot_delta` /
`restore_delta` rollback (`crates/infr-llama/src/seam/recurrent_ckpt.rs`):

- **Standard draft models (`--draft <gguf>` / `spec.draft`):** any compatible
  `SeamModel` + persistent session (`ModelDrafter`) across CPU, Vulkan, and
  Metal.
- **Specialized drafters (`eagle3`, `dflash`, `gemma4-assistant`):**
  auto-dispatched by draft GGUF architecture (`Eagle3Drafter`, `DflashDrafter`,
  `Gemma4AssistantDrafter` in
  `crates/infr-llama/src/seam/model/spec/specialized.rs`) using zero-overhead
  target `LayerTaps` and `SharedKvTap` extraction on `ForwardJob`
  (`crates/infr-llama/src/seam/job.rs`), with `DrafterCore::open_metal` compiled
  for macOS.
- **Prompt-lookup n-gram (`--spec-ngram` / `spec.ngram`):** draft-free
  speculation (`PromptLookupDrafter`, O(1)-amortized rolling suffix index over
  prompt + committed tokens, configured by `spec.ngram_min` / `spec.ngram_max`,
  refused in combination with `--draft`).

## Validation

What was checked: `lm_head(h_row) == logits_row` for the `h` tap; token-by-token
draft token and probability parity across CPU and Vulkan
(`mtp_enabled_and_token_by_token_draft_parity_cpu_and_vulkan`); greedy
target-identity (`mtp_spec_matches_target_only_greedy` on CPU and Vulkan);
`RequestCtx` penalties/`logit_bias`/`logprobs`/seed parity; `hy_v4_flash` NextN
trunk skip and named draft refusal
(`hy_v4_flash_nextn_tensors_are_skipped_by_trunk_and_draft_is_refused_by_name`);
and `SpecChat` greedy and stochastic parity for `--draft`, `eagle3`, `dflash`,
`gemma4-assistant`, and `--spec-ngram` (`synthetic_spec_decode`,
`synthetic_drafter_spec`).

The `qwen35moe` head was checked on a synthetic `qwen35moe` fixture (routed
banks + gated shared expert, one DeltaNet trunk layer and one head layer) —
`a_qwen35moe_mtp_head_loads_its_moe_ffn_and_refuses_a_malformed_one` (the MoE
tensors loaded and shape-checked, and a missing, mis-shaped or unsupported
bank/router-scale refused by name),
`a_qwen35moe_mtp_head_graph_runs_the_moe_ffn_and_is_finite_on_cpu` (the graph's
`Op::MoeFfn`/`Op::MoeSharedExpertAdd` shape, finite non-zero logits, and zeroing
the routed down-projection, the shared expert's or the shared-expert gate logit
each moving them),
`mtp_on_a_qwen35moe_trunk_matches_target_only_greedy_cpu_and_vulkan` (greedy
identity on CPU and Vulkan, with `total_drafted > 0`) and
`a_moe_verify_past_the_small_m_cap_is_refused_and_the_mtp_prime_is_not` (CPU
runs a prompt past the cap; Vulkan, where the fixture's 32-wide experts pin the
small-m cap, refuses a verify of it by name, and the MTP run over it stays
target-greedy), and
`a_moe_target_other_than_qwen35moe_is_refused_by_speculative_verify`
(`seam/runner/runner_tests/verify.rs`: a `qwen3moe` target keeps the refusal).
The real `ornith-ai/Ornith-1.5-35B-A3B-GGUF:Q4_K_M` file was reported running on
Metal in #230 (plain bench and the `--mtp` arm both work; the MTP arm is slower
than plain decode there, see
[`backlog/mtp-moe-metal-speed.md`](../backlog/mtp-moe-metal-speed.md)), and has
**not** been run here on this machine.

## Not built

- gemma4 mem-shared mode (no separate KV, one graph), `hy_v4_flash` in-file
  NextN draft execution (skipped by trunk, refused on draft), and chained-head
  models (step35).
- chunked MoE verify: a verify batch past the placement scope's small-m expert
  row cap is refused, not chunked
  ([`backlog/mtp-moe-verify-chunking.md`](../backlog/mtp-moe-verify-chunking.md)).

## Oracle commands

llama.cpp master, built at `ref/llama.cpp/build/bin`:

```bash
llama-cli -m Qwen3.5-4B-MTP-UD-Q4_K_XL.gguf -ngl 99 --spec-type draft-mtp \
  --spec-draft-n-max 6 -p "..." -n 64 --temp 0   # MTP on
llama-cli -m ... -n 64 --temp 0                   # baseline, same binary
```

Captured 2026-07-05 (CPU build — no Vulkan headers on the box; the relative win
is what matters): "What is the capital of France?"
`-n 48 --temp 0 --single-turn`:

| mode                | generation |
| ------------------- | ---------- |
| baseline (no spec)  | 20.5 t/s   |
| `draft-mtp` n_max=6 | 41.0 t/s   |

**2.0× generation, byte-identical output** (diff of the two runs shows only
loading-spinner frames) — the spec ≡ target-greedy invariant holds in the
reference, and it's the bar infr's implementation must meet.

## Confirmed GGUF facts (Qwen3.5-4B-MTP UD-Q4_K_XL dump)

- `qwen35.block_count = 33` **INCLUDES the MTP layer** (32 trunk + 1 head at
  `blk.32`); `qwen35.nextn_predict_layers = 1`. Without the trunk split,
  `blk.32` would be read as a DeltaNet layer ((32+1)%4 ≠ 0) and fail on missing
  ssm tensors; `Config` sets `n_layer = block_count − nextn_predict_layers`.
- blk.32 = full qwen35 attention layer (interleaved q+gate `attn_q [2560,8192]`,
  4 kv × hd 256, q/k norms, `attn_output [4096,2560]`, post_attention_norm,
  SwiGLU ffn 9216) + `nextn.eh_proj [5120,2560] Q8_0`,
  `nextn.enorm/hnorm/ shared_head_norm [2560] F32`. NO `nextn.embed_tokens` /
  `shared_head_head` → main tok_embd + tied lm_head fallbacks are the live path.
- 4B trunk: ne=2560, full-attn every 4th layer (3,7,…,31), DeltaNet elsewhere
  (ssm inner 4096, ts_rank 32 — larger than the 0.8B but same shape family).

---

## Historical: 2026-07-31 park and 2026-12-30 re-enable

MTP self-speculative decode was temporarily disabled on 2026-07-31 because int8
decode kernels introduced small per-token rounding noise between `m = 1` decode
and multi-row verify batches, flipping close-margin greedy argmax tokens and
failing `mtp_spec_matches_target_only_greedy`, while `DenseSeamChat` also held a
separate `VulkanBackend` (`mtp_vk`). It was re-enabled (`mtp_enabled() == true`)
on 2026-12-30 after fixing the 1-position draft offset, adding tight-margin
`m = 1` re-verification (`TIGHT_MARGIN_THRESHOLD = 0.5`), holding Vulkan MoE
verify batches to the float/bit-identical tier, propagating `RequestCtx`
sampling/logprobs/stop state, and sharing `MtpHeadCache` on the persistent
`DenseVulkanSession` backend.
