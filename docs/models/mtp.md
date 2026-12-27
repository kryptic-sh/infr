# MTP (multi-token prediction) speculative decoding — qwen35 single-head

Issue #33. Reference: llama.cpp master (`--spec-type draft-mtp`, merged
2026-05-16 from PR #22673): `common/speculative.cpp`
`common_speculative_impl_draft_mtp` (the driver) and `src/models/qwen35.cpp`
`graph_mtp` (the head graph). Model: `unsloth/Qwen3.5-4B-MTP-GGUF:UD-Q4_K_XL` —
the `nextn.*` head tensors are baked into the MAIN GGUF (no sibling file for
qwen35; the `--mtp`/`mtp-*.gguf` sibling download flow is for other arch
families). llama.cpp reports ~1.5-2× generation speedup.

> **Status: PARKED — built, then disabled.** `mtp_enabled()` in
> `crates/infr-llama/src/mtp.rs` returns `false`, so `INFR_MTP=1` is ignored
> with a warning; why is in [MTP is parked](#mtp-is-parked-2026-07-31). The
> single-head path is wired for CPU, Vulkan and Metal
> (`crates/infr-llama/src/mtp/`, `chat/{cpu,metal,vulkan}.rs`), with temp-aware
> stochastic spec-accept. On CPU and Vulkan it was token-identical to the
> target-only greedy path before it was parked; Metal has the path, but its
> identity was not recorded. Tests: `mtp_*` in
> `crates/infr-llama/tests/cpu_backend/mtp.rs`. How the Metal path measured is
> in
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
  `n_layer_nextn`. Only a single head is accepted (the reference caps qwen35 at
  one); `deepseek32` also splits its NextN block but skips it.
  `mtp::load_mtp_head` locates and shape-checks the head's tensors (qwen35 only;
  a `prism.hadamard` model is refused) and falls back to the main
  `token_embd`/`output`/`output_norm` for the three optional tensors.
- **The `h` tap.** The unified runner can output the LM-head input rows (post-
  `output_norm`, one op earlier than `logits`): the sampled frontier row on
  decode, and every row of a verify batch (`verify_dense_*_with_h`). The batched
  chunked-prefill path does not tap `h` ([Not built](#not-built)).
- **The head.** `build_mtp_graph` emits the forward above as a 1-layer graph
  reusing the qwen35 full-attention emission, over the head's own KV.
  `MtpHeadSession::{catch_up, draft}` are the driver's two hooks; `draft_chain`
  fuses the greedy draft loop into one graph submission (and the verify step
  alone decides which tokens commit, so the head's numerics only ever move the
  acceptance rate); `draft_stochastic` serves temperature sampling.
  `DEFAULT_N_MAX` is 6 and `DEFAULT_P_MIN` is 0.0 (the oracle run's values), so
  `n_max` alone bounds a draft.
- **The loop.** `generate_mtp_spec_core` is backend-generic, with
  `generate_mtp_spec_{vulkan,metal,cpu}*` wrappers in `mtp/backends.rs`; the CPU
  one is the exact f32 acceptance oracle. It primes with one batched verify over
  the whole prompt (capturing `h` for every row), then each cycle drafts, runs
  one batched verify over `committed ++ drafted`, and `spec_accept` takes the
  longest accepted prefix plus the target's correction token. Rejected rows are
  overwritten by the next cycle's suffix.
- **The gate.** `mtp::should_use_mtp` is the one opt-in decision the three chat
  backends share: `INFR_MTP=1`, `mtp_enabled()`, and a GGUF whose
  `cfg.n_layer_nextn > 0`. Each asks it through `mtp::MtpGate`, which loads the
  head on a yes. `infr bench` has an `mtp` arm and `infr compare` an `mtp128`
  column, both behind `mtp_enabled()`.

Limits when it ran:

- **No cross-turn reuse.** Every call builds a fresh trunk and head session and
  re-prefills the whole rendered prompt. MTP's win is decode throughput; a
  persistent MTP session would need `MtpHeadSession` to stop borrowing the
  backend and embedding table it is built from.
- **qwen35 cannot rewind.** DeltaNet's recurrent state is append-only, so the
  trunk's KV cannot be truncated after a rejected draft. By default the loop
  snapshots the DeltaNet state at each clean committed boundary
  (`mtp_snapshot_delta`) and restores it after a partial or zero-accept cycle
  (`mtp_restore_delta`), so the next verify re-prefills only the committed
  suffix since that boundary. The boundary advances only on a full accept; the
  re-prime pass (`spec.mtp_reprime`, off with `INFR_MTP_REPRIME=0`) bounds the
  window by re-prefilling the suffix on its own once the next verify would pass
  `MTP_REPRIME_MAX_M` rows. Only with the checkpoint off (`INFR_MTP_CKPT=0`,
  `spec.mtp_ckpt`) does a cycle whose committed stream does not exactly extend
  the trunk's cached tokens re-prefill the whole conversation from position 0.
  The restriction predates MTP and would bite any qwen35 speculative scheme; on
  Metal it is what makes MTP net-negative, see
  [`backends/metal.md`](../backends/metal.md#mtp-multi-token-prediction-infr_mtp1).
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
  more (the MTP prime, one un-chunked verify over the whole prompt) still takes
  flash or non-FA, and differs from decode there. The decode floor serves only
  the rows `split_ok` takes, and non-FA's score scratch grows with the square of
  the prompt.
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

## Validation

What was checked: `lm_head(h_row) == logits_row` for the `h` tap; drafted tokens
and probabilities against the llama.cpp oracle on fixed prompts (greedy), with
CPU == Vulkan; and acceptance rate and tok/s against non-speculative decode in
`infr bench`.

## Not built

- gemma4 mem-shared mode (no separate KV, one graph), a qwen35moe MTP head (the
  arch has landed; its head has not) and chained-head models (step35).
- `h` for the batched chunked-prefill path. Priming a long prompt through it
  needs `logits_rows == pf_m` on demand; the alternative is lazy priming, since
  MTP attention over a partial-history KV degrades gracefully.
- A persistent MTP session across turns (above).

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

## MTP is parked (2026-07-31)

**MTP self-speculative decode is DISABLED** (`infr_llama::mtp::mtp_enabled` is
the single kill-switch, and carries the full rationale). `INFR_MTP=1` is ignored
with a warning, and the MTP-head GGUFs (Qwen3.5-\*-MTP) run the **ordinary**
decode path — their `nextn` tensors are simply unused, which is harmless. Those
models are otherwise fully supported; only the speculative path is off.

Why: MTP's contract was that its output is **token-identical to non-speculative
greedy** — a pure speedup, not a quality trade. That no longer holds. The
int8-activation decode kernels every fast dtype now uses carry small per-token
rounding noise, and MTP's verify batch and the plain-decode chain it must match
are computed at **different sequence positions with different KV state**. The
same noise plain decode absorbs harmlessly is enough to flip a close-margin
greedy argmax between the two streams, so `mtp_spec_matches_target_only_greedy`
fails. Notably this is **not** a bit-identity bug (`mmv_row1_bit_identical`
passes — decode and verify share one kernel, except Q4_K and Q6_K where
`mmv_mrow.m1_decode` is on: decode's one row then takes a build of its own) and
**not** an accuracy cliff (all 13 `gpu_seam_matches_cpu_*` pass; output stays
coherent).

That guarantee was holding the rest of the engine hostage: it blocked Q6_K's
int8 decode tier (+10% decode, +34% prefill) on a speculative path that was
already our slowest row (0.59–0.78× vs llama.cpp). So MTP is parked and the
kernel wins ship. The identity test is `#[ignore]`d, **not weakened** — the
assertion is correct; re-enabling MTP means making it pass again, which needs an
accuracy mitigation (e.g. re-verify in f32 when the top-2 logit margin is
tight), not faster kernels.
