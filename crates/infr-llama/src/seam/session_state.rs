//! A conversation slot's persistent state ([`SeamKv`]): its KV cache, IO buffers and cached
//! token ids, over shared weights.
use super::common_prefix_len;
use super::recurrent_ckpt::{
    MtpDeltaCkpt, delta_snapshot_len, invalidate_delta, restore_delta, snapshot_delta,
};
use super::sc::{DenoiseCache, ScSparseEmb, SelfCondWeights};
use super::weights::{BoundWeights, SeamWeights};
use crate::Config;
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::tensor::DType;

/// Session-stable derivations that are pure in `(backend caps, gguf, config, env)` and therefore
/// identical on every (warm) call for a given session — computed ONCE at cold init and reused
/// (via `Arc`) on warm calls and forks instead of re-running the per-layer tensor scans / real
/// `load_tensor_dequant`s every request. See `runner::session_init::session_stable`.
pub struct SessionStable {
    /// Per-layer: whether the layer's `attn_v.weight` is loaded when not using fused `attn_qkv`.
    /// Always `true` for standard architectures (so a file missing `attn_v.weight` is refused by
    /// name at load instead of silently running with `V = K`); `false` on `gemma4-assistant`
    /// (shared target KV, no own `attn_v`); and presence-gated on non-embedding `gemma4` and
    /// `dflash` where `V = K` or KV sharing makes `attn_v` optional.
    pub(super) has_wv: Vec<bool>,
    /// Per-layer: whether the layer's `attn_k` / `attn_k_norm` is loaded. Always on a layer that
    /// computes its own K/V (a file missing one is refused by name); on a gemma4 KV-sharing
    /// layer only when the file ships it, since llama.cpp treats both as optional there and the
    /// graph never reads them.
    pub(super) has_wk: Vec<bool>,
    pub(super) has_q_norm: Vec<bool>,
    pub(super) has_k_norm: Vec<bool>,
    /// Per-layer presence of `attn_q_norm.bias` / `attn_k_norm.bias` (`jina-bert-v2`).
    pub(super) has_q_norm_b: Vec<bool>,
    pub(super) has_k_norm_b: Vec<bool>,
    /// Whether layer 0 carries optional `attn_norm.weight` (`modern-bert`).
    pub(super) has_layer0_attn_norm: bool,
    /// Per-layer presence of `attn_norm_2.{weight,bias}` (`jina-bert-v2`).
    pub(super) has_attn_norm_2: Vec<bool>,
    /// Per-layer presence of `ffn_gate.weight` and fused `[ne, 2*n_ff]` `ffn_up.weight` (`jina-bert-v2`).
    pub(super) has_ffn_gate: Vec<bool>,
    pub(super) has_fused_ffn_up: Vec<bool>,
    /// Per-layer presence of optional/required `attn_sinks.weight` (`gpt-oss`, `mimo2`).
    pub(super) has_sinks: Vec<bool>,
    /// Per-layer presence of an on-disk fused `attn_qkv.weight` projection (`mimo2`).
    pub(super) has_disk_wqkv: Vec<bool>,
    /// Per-layer presence of `attn_gate.weight` (LFM3 attention layers; optional on `step35`).
    pub(super) has_attn_gate: Vec<bool>,
    /// Per-layer presence of `attn_output.bias` (`gpt-oss`, `mistral3`, optional per attention
    /// layer on `nemotron_h`).
    pub(super) has_attn_out_bias: Vec<bool>,
    /// Per-layer presence of `ssm_conv1d.bias` (optional on `nemotron_h` / `falcon-h1` Mamba-2).
    pub(super) has_ssm_conv_bias: Vec<bool>,
    /// Per-layer presence of `ssm_norm.weight` (required on `nemotron_h`, optional on `falcon-h1`).
    pub(super) has_ssm_norm: Vec<bool>,
    /// Per-layer presence of `ffn_gate.bias` / `ffn_up.bias` / `ffn_down.bias` (optional on
    /// `nemotron_h` dense FFN and `falcon-h1`).
    pub(super) has_ffn_gate_bias: Vec<bool>,
    pub(super) has_ffn_up_bias: Vec<bool>,
    pub(super) has_ffn_down_bias: Vec<bool>,
    /// Per-layer presence of `ffn_latent_down.weight` & `ffn_latent_up.weight` (`nemotron_h_moe`)
    /// or `ffn_routed_down.weight` & `ffn_routed_up.weight` (`kimi-k3`).
    pub(super) has_latent_moe: Vec<bool>,
    /// Per-layer presence of optional `ffn_routed_norm.weight` (`kimi-k3` LatentMoE).
    pub(super) has_routed_norm: Vec<bool>,
    /// Per-layer absence of `ffn_gate_exps.weight` (`nemotron_h_moe` always; optional on
    /// `granitehybrid`, where an absent gate switches MoE experts to ungated SiLU).
    pub(super) has_ungated_exps: Vec<bool>,
    /// Whether the file carries `token_types.weight` (`nomic-bert` / `nomic-bert-moe`).
    pub(super) has_type_embd: bool,
    /// Per-layer presence of optional `post_attention_norm.weight` / `post_ffw_norm.weight` (`dflash`).
    pub(super) has_attn_post_norm: Vec<bool>,
    pub(super) has_ffn_post_norm: Vec<bool>,
    /// Whether the file carries `token_embd.weight` / `output.weight` / `token_embd_norm.weight`
    /// (`eagle3` / `dflash` may inherit token_embd or output from the target model).
    pub(super) has_tok_embd: bool,
    pub(super) has_lm_head: bool,
    pub(super) has_tok_norm: bool,
    /// Optional `d2t` draft-to-target vocabulary offset table (`eagle3` / `dflash`).
    pub(super) d2t: Option<Vec<i64>>,
    /// gemma4 per-layer output scalar (`layer_output_scale` / `enc_layer_output_scale`), dequanted.
    pub(super) out_scale: Vec<Option<f32>>,
    /// diffusion-gemma DECODER per-layer output scalar (`layer_output_scale`), dequanted.
    pub(super) dec_out_scale: Vec<Option<f32>>,
    /// Rope frequency divisors: `rope_freqs.weight`, dequanted, on an arch that applies it
    /// (`Config::rope_freq_factors`) and a file that carries the tensor, or the YaRN ramp of a
    /// qwen2 / qwen3 / qwen3moe file declaring YaRN, or of any model taking run-time YaRN
    /// (`rope.scaling = yarn`, which also takes smollm3; `Config::yarn_rope_divisors`); `None`
    /// otherwise.
    pub(super) rope_freqs: Option<Vec<f32>>,
    /// DeepSeek V2+ YaRN per-pair frequency divisors (`qk_rope_dim/2` floats), computed from
    /// `rope_scaling_factor`/`n_ctx_train`/`rope_theta` — see
    /// `runner::session_init::session_stable`. On DeepSeek V4, the divisors of its compressed
    /// layers' ropes instead.
    pub(super) yarn_ff: Option<Vec<f32>>,
    /// Combined gate+up FFN upload decision.
    pub(super) fuse_gu: bool,
    /// Combined shared-expert gate+up upload decision (`shexp_wgu_decision`).
    pub(super) shexp_wgu: bool,
    /// Combined QKV upload decision.
    pub(super) fuse_qkv: bool,
    /// Whether the MoE expert banks all have a dp4a-mmq kernel (batched-prefill eligibility).
    pub(super) moe_batched_ok: bool,
    /// `qwen4exp` host-gathered PLE n-gram hash table metadata (`None` when PLE is absent).
    pub(super) q4_ple: Option<crate::Qwen4PleMeta>,
    /// `deepseek41` host-gathered Engram PLE n-gram hash table metadata.
    pub(super) dsv41_engram: Option<crate::Dsv41EngramMeta>,
}

/// Persistent per-session seam state: the uploaded weights, the KV cache (sized to `max_ctx`
/// once), the per-step IO buffers, and the token ids currently MATERIALIZED in the cache. A caller
/// holding one across `generate_dense_backend` calls gets KV reuse: each turn prefills only the
/// token suffix that differs from `cached` (the common-prefix diff), so a growing conversation
/// stops re-prefilling its whole history. Pass `None` for a one-shot call.
pub struct SeamKv {
    /// The uploaded weights, SHARED across slots (Arc): forking a new conversation slot costs
    /// only its KV + IO buffers, never a re-upload.
    pub(super) weights: std::sync::Arc<SeamWeights>,
    /// Session-stable pure derivations (see [`SessionStable`]) — shared across warm calls + forks.
    pub(super) stable: std::sync::Arc<SessionStable>,
    pub(super) kbufs: Vec<Box<dyn Buffer>>,
    pub(super) vbufs: Vec<Box<dyn Buffer>>,
    /// Per layer, a DeepSeek V4 compressed layer's block caches and compressor state rings, in
    /// `crate::seam::dsv4_comp_bufs` order; empty for every other layer and arch. The rings are
    /// session state like a recurrent layer's (`Config::has_unrewindable_state`).
    pub(super) cbufs: Vec<Vec<Box<dyn Buffer>>>,
    /// KV cache element dtypes, chosen per-side (K and V independent). Fork/seed reuse them so a
    /// forked slot sizes + copies its buffers to match this slot's layout.
    pub(super) k_fmt: DType,
    pub(super) v_fmt: DType,
    pub(super) hidden_buf: Box<dyn Buffer>,
    pub(super) pos_buf: Box<dyn Buffer>,
    pub(super) ipl_buf: Option<Box<dyn Buffer>>,
    /// `qwen4exp` host-gathered PLE embedding row staging buffer (`[n_embd]` f32).
    pub(super) q4_ple_buf: Option<Box<dyn Buffer>>,
    /// `qwen4exp` PLE dilated depthwise causal conv1d recurrent state (`[(conv_kernel - 1) * ngram_size, hc_mult * n_embd]` f32).
    pub(super) q4_ple_state: Option<Box<dyn Buffer>>,
    /// `deepseek41` / `hy_v4_flash` host-gathered Engram PLE embedding rows staging buffer.
    pub(super) dsv41_engram_buf: Option<Box<dyn Buffer>>,
    /// `hy_v4_flash` host-gathered Engram per-token validity mask staging buffer (`[1]` f32).
    pub(super) engram_valid_buf: Option<Box<dyn Buffer>>,
    /// The decode step's logits row: what the LM head writes and how the host reads it.
    pub(super) logits: super::logits::HostLogits,
    /// The context this slot's KV cache was ACTUALLY allocated for. Usually the `want_ctx` the
    /// caller asked for; smaller when the cold init's live-room re-clamp shrank it (see
    /// `crate::seam::reclamp_ctx_to_live_room`), which is why callers holding a `want_ctx` of
    /// their own read it back from here ([`SeamKv::max_ctx`]) once the first generation returns.
    pub(super) max_ctx: usize,
    /// The device memory this slot's cold-init KV allocation took from the budget, read as
    /// `DeviceMemory::alloc_room` before less after: the buffers plus whatever the allocator
    /// committed around them. A budget figure, so on a unified-memory device it also moves with
    /// every other process's allocations; `heaps_after_kv` is the process's own. `None` on a
    /// backend that reports no room, and on a fork. Kept for the tests that read it; a run sees
    /// the same figure on the `KV cache allocated` debug line.
    #[cfg(all(test, vulkan_backend))]
    pub(super) kv_committed: Option<u64>,
    /// `DeviceMemory::alloc_room` once the weights were resident, the re-clamp ran and the
    /// backend had given back what it holds (`DeviceMemory::release_reclaimable`, where the cache
    /// can spill): the room the KV placement allocates from. With `reclaimable_after_weights` added
    /// (`room + reclaimable`) it is the first reading of `kv_committed`. `None` as for
    /// `kv_committed`. Kept for the tests that price the spill from it. The tests that compare the
    /// fit with what the load took read `room_after_load`, taken before the release.
    #[cfg(all(test, vulkan_backend))]
    pub(super) room_after_weights: Option<u64>,
    /// `DeviceMemory::reclaimable` beside `room_after_weights`, so after the release: what the
    /// backend still holds that the placement may give back, zero where the release returned it
    /// all. `None` as for `room_after_weights`.
    #[cfg(all(test, vulkan_backend))]
    pub(super) reclaimable_after_weights: Option<u64>,
    /// The bytes of the weight-upload staging ring alive on this slot's device after the cold
    /// init's last weight upload, and when its re-clamp read the room
    /// (`infr_vulkan::staging_ring_bytes`). `None` off single-device Vulkan, and on a fork. Kept
    /// for the test that the fit reads the room with the ring already freed.
    #[cfg(all(test, vulkan_backend))]
    pub(super) staging_ring: Option<(u64, u64)>,
    /// `DeviceMemory::alloc_room` where the load ended, BEFORE the re-clamp (whose spill rung
    /// releases) and the runner's release that precede `room_after_weights`, with
    /// `reclaimable_after_load` beside it. The end of the load's span: a difference from the room
    /// read when the session opened (plus what it held then) has no release in it. `None` as for
    /// `kv_committed`.
    #[cfg(all(test, vulkan_backend))]
    pub(super) room_after_load: Option<u64>,
    /// `DeviceMemory::reclaimable` beside `room_after_load`, before the release.
    #[cfg(all(test, vulkan_backend))]
    pub(super) reclaimable_after_load: Option<u64>,
    /// Each heap's `(size, device-local, heapBudget, heapUsage)` where the load ended, before the
    /// re-clamp and the release (`infr_vulkan::heap_readings_of`): the end of the span whose usage
    /// delta from the readings at the open is what the load committed, which the load check and
    /// the weight overhead probe assert on. `None` off single-device Vulkan, and on a fork.
    #[cfg(all(test, vulkan_backend))]
    pub(super) heaps_after_load: Option<Vec<(u64, bool, u64, u64)>>,
    /// The same readings after the release, beside `room_after_weights`: the start of the KV
    /// span. `None` as for `heaps_after_load`.
    #[cfg(all(test, vulkan_backend))]
    pub(super) heaps_before_kv: Option<Vec<(u64, bool, u64, u64)>>,
    /// The same readings once the KV buffers are allocated, so the usage delta from
    /// `heaps_before_kv` is what this process's KV allocation committed, whatever other
    /// processes do to the device's budget meanwhile (on a unified-memory device the budget is
    /// system-wide, and `kv_committed` moves with it). Read through the first K buffer, so `None`
    /// where there is none or the backend is not single-device Vulkan, and on a fork.
    #[cfg(all(test, vulkan_backend))]
    pub(super) heaps_after_kv: Option<Vec<(u64, bool, u64, u64)>>,
    /// Whether this session's SWA layers were allocated as window-sized RINGS (see
    /// `crate::seam::kv_rows_at`): fork must size its buffers identically, and seed must respect
    /// that a wrapped ring no longer retains the early prefix rows a seed would copy.
    pub(super) kv_ring: bool,
    /// The prefill chunk height the ring rows were sized with (`crate::seam::kv_rows_at`'s
    /// `ubatch`). Recorded rather than re-read because `crate::seam::ubatch_rows` answers for
    /// whatever placement scope is current, and the conversation-slot pickers fork and seed
    /// before the session's scope is entered — with the process fallback, a session whose
    /// placement pinned a shorter chunk would size a fork's rings, and judge a seed's wrap, on a
    /// height its buffers never had.
    pub(super) ubatch: usize,
    /// Token ids whose KV rows are materialized (prompt + generated of the last turn).
    pub(super) cached: Vec<u32>,
    /// One past the highest position any execute on this slot may have written since it last
    /// started from position 0 — at or past `cached.len()`, because an aborted prefill, a chained
    /// decode that stopped early and an earlier longer turn all wrote positions `cached` does not
    /// record. Two readers need it where `cached` would mislead: an SWA ring row holds position
    /// `p` only while nothing at or past `p + rows` has been written, and qwen35's recurrent state
    /// has consumed exactly this many tokens, so it matches `cached` only when the two are equal.
    pub(super) written_end: usize,
    /// DiffusionGemma canvas-denoise plans + staging buffers for the current `(cc, p, route)`
    /// shape (`DenoiseCache`), `None` for every non-diffusion-gemma caller (never populated).
    /// Replaced whenever that shape changes (a block boundary or a resized canvas); both
    /// in-graph SC shapes stay cached inside it.
    pub(super) denoise_cache: Option<DenoiseCache>,
    /// How many DiffusionGemma denoise graphs this slot has compiled, for tests to observe that
    /// a prepared session builds none inside a timed run.
    #[cfg(test)]
    pub(super) denoise_plan_builds: usize,
    /// DiffusionGemma self-conditioning MLP weights, dequantized lazily on the first denoise call
    /// with self-conditioning ON. `Arc` so `fork()` shares it with forked conversation slots for
    /// free (a pure function of the model, not per-conversation state).
    pub(super) self_cond_w: Option<std::sync::Arc<SelfCondWeights>>,
    /// The in-graph SC soft-embedding weight (`token_embd` dequantized + transposed to f16
    /// `[n_embd, n_vocab]`, ~1.4 GB — see the reference's `dg_ensure_sc_embT` and `build_sc_embt`),
    /// built lazily on the first denoise call whose graph holds the SC (Vulkan, Metal, and a
    /// CPU backend that asked for the canvas in its graph). `None` for a plain CPU run and for
    /// every non-diffusion-gemma caller. `Arc` so `fork()` shares it with forked
    /// conversation slots for free — mirrors `self_cond_w`.
    pub(super) sc_embt: Option<std::sync::Arc<dyn Buffer>>,
    /// The sparse self-conditioning gather table (`kernels.exp_sparse_sc`): row-major f16
    /// `[n_vocab, n_embd]` plus the largest embedding-row norm, built instead of `sc_embt` when
    /// the knob is on. `Arc` so `fork()` shares it like `sc_embt`.
    pub(super) sc_sparse_emb: Option<std::sync::Arc<ScSparseEmb>>,
    /// Vulkan, and a CPU backend that asked for the canvas in its graph
    /// (`docs/models/diffusion-gemma.md`): a ping-pong pair of persistent `[cc*vocab]`
    /// device buffers backing the denoise loop's canvas logits, so the previous step's raw output
    /// is already GPU-resident for this step's self-conditioning softmax input — no host
    /// download+reupload. Kept across `denoise_cache` rebuilds (block boundaries, the sc off→on
    /// plan-shape transition) and reallocated only when the canvas length changes
    /// (`sc::ensure_sc_ping`). `None` until the first such denoise call; stays `None` forever on
    /// a plain CPU run (which keeps the per-plan-owned `DenoiseCache::logits_buf`).
    pub(super) sc_ping: Option<[Box<dyn Buffer>; 2]>,
    /// Which `sc_ping` slot the NEXT denoise call's LM-head output lands in (flips every call —
    /// the OTHER slot holds the value to read as that call's self-conditioning input, already
    /// GPU-resident from the call that wrote it).
    pub(super) sc_ping_write: usize,
    /// Whether `sc_ping[1 - sc_ping_write]` holds the immediately preceding denoise step's valid
    /// output. Cleared when `sc_ping` is allocated, when the slot is reset/rewound, and at the
    /// start of every denoise step before execution; set only at the flip after a step succeeds.
    pub(super) sc_ping_valid: bool,
    /// The entropy-bound sampler's per-session buffers (the per-step draws upload and the small
    /// argmax/entropy/sampled readbacks, plus the row max/Z outputs the Vulkan denoise graph
    /// writes for the fused-softmax op). Kept across `denoise_cache` rebuilds and
    /// reallocated only when the canvas length changes (`sc::ensure_eb_bufs`). `None` until the
    /// first denoise call that reduces on device; stays `None` forever on a plain CPU run.
    pub(super) eb_bufs: Option<super::sc::EbBufs>,
    /// 4-byte device scalar holding the CURRENT call's self-conditioning `temp_inv`, read by the
    /// dynamic-scale softmax (`Op::Softmax::scale_buf`) instead of a per-step host premultiply of
    /// the whole `[cc, vocab]` logits buffer. Lazily allocated alongside `sc_ping`.
    pub(super) sc_temp_inv_buf: Option<Box<dyn Buffer>>,
    /// qwen35 rollback checkpoint (`mtp_snapshot_delta`/`mtp_restore_delta`, and the
    /// `snapshot_delta`/`restore_delta` they wrap): a device-resident copy of every DeltaNet
    /// layer's recurrent state at the last CLEAN committed boundary, plus the cached-token length
    /// there. Its append-only state can't rewind by cache truncation the way a per-position KV
    /// cache can (see the recurrent-state branch in `generate_dense_backend`'s `start`), so
    /// this is what lets a turn resume from that boundary instead of re-prefilling from zero. Two
    /// writers: MTP spec decode (a partial-accept cycle rolls back to the committed prefix) and
    /// the decode loop, which snapshots the prefill boundary before a chained decode that may run
    /// past its stop. `None` until one of them first needs it.
    pub(super) mtp_delta_ckpt: Option<MtpDeltaCkpt>,
    /// The decode loop's prefill-boundary snapshot failed once on this slot (no room for a second
    /// copy of the state), so it is not attempted again.
    pub(super) delta_snapshot_refused: bool,
    /// The safe-point MoE promotion state, `None` when the policy is disarmed (unified memory, no
    /// live budget, an explicit `paging.cache`) or no expert layer is paged. Built at the
    /// session's cold init; a fork copies it, because promotion is a property of the shared
    /// backend the slots run on.
    pub(super) moe_promotion: Option<super::MoePromotion>,
}

/// Allocate every layer's DeepSeek V4 compressed-tier buffers (`crate::seam::dsv4_comp_bufs`) for
/// a `max_ctx`-token session whose raw cache is `k_fmt`: one list per layer, empty for a layer
/// that has none. Their contents are not read before the session's first turn resets the rings
/// and commits the blocks it attends (`runner::slot_start::zero_unrewindable_state`
/// has the invariant).
pub(super) fn alloc_dsv4_comp_bufs(
    be: &dyn Backend,
    cfg: &Config,
    max_ctx: usize,
    k_fmt: DType,
) -> AResult<Vec<Vec<Box<dyn Buffer>>>> {
    (0..cfg.n_layer)
        .map(|l| {
            crate::seam::dsv4_comp_bufs(cfg, l, max_ctx, k_fmt)
                .iter()
                .map(|b| be.alloc_kv(b.bytes(), l).map_err(|e| anyhow!("{e}")))
                .collect()
        })
        .collect()
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamKv {
    /// The context this slot's KV cache was allocated for — the AUTHORITY on a session's window,
    /// because the cold init may have re-clamped the caller's `want_ctx` against the device's live
    /// free memory (`crate::seam::reclamp_ctx_to_live_room`). A caller that keeps its own copy
    /// (`DenseVulkanSession::max_ctx`, `ParallelSeam::max_ctx`) refreshes it from here after the
    /// first generation, so what it advertises is what was allocated.
    pub(crate) fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Longest common prefix of this slot's materialized tokens and `prompt` — the slot-selection
    /// score for multi-conversation serve.
    pub(crate) fn prefix_score(&self, prompt: &[u32]) -> usize {
        common_prefix_len(&self.cached, prompt)
    }

    /// Forget the materialized tokens WITHOUT dropping weights or buffers: the next call
    /// re-prefills from position 0 into the same session. Bench reps use this so each rep
    /// measures a full prefill while weights/pipelines/repack caches stay warm.
    /// (cfg-gated with its only caller, the Metal bench session — dead code on other targets.)
    #[cfg(metal_backend)]
    pub(crate) fn reset_tokens(&mut self) {
        self.cached.clear();
        self.written_end = 0;
        self.sc_ping_valid = false;
        self.clear_eb_stats();
        invalidate_delta(&mut self.mtp_delta_ckpt);
    }

    /// The rows the shortest sliding-window ring of this slot holds, or `None` when its window
    /// layers keep full-context caches (no ring, or no window layer). A slot that has written
    /// past that many positions has wrapped the ring and recycled its earliest rows.
    pub(crate) fn window_ring_rows(&self, be: &dyn Backend, cfg: &Config) -> Option<usize> {
        if !self.kv_ring {
            return None;
        }
        crate::seam::window_ring_rows(cfg, self.max_ctx, self.ubatch, be.kv_row_align())
    }

    /// The bytes of this slot's KV cache that nothing has written. On the CPU they are zeroed
    /// host memory not yet backed by a page, which the host still counts as available.
    pub(crate) fn unwritten_bytes(&self, be: &dyn Backend, cfg: &Config) -> u64 {
        let bytes = |ctx| {
            crate::seam::kv_init_bytes(
                cfg,
                ctx,
                self.kv_ring,
                self.ubatch,
                be.kv_row_align(),
                self.k_fmt,
                self.v_fmt,
            )
        };
        bytes(self.max_ctx).saturating_sub(bytes(self.written_end.min(self.max_ctx)))
    }

    /// Number of token ids materialized in this slot's KV cache.
    pub(crate) fn cached_len(&self) -> usize {
        self.cached.len()
    }

    /// This slot's weights and session-stable derivations, shared (`Arc`) rather than copied.
    pub(crate) fn bound(&self) -> BoundWeights {
        BoundWeights {
            weights: std::sync::Arc::clone(&self.weights),
            stable: std::sync::Arc::clone(&self.stable),
        }
    }

    /// Whether this slot runs on `bound`'s weights (the same allocation, not an equal copy).
    pub(crate) fn shares(&self, bound: &BoundWeights) -> bool {
        std::sync::Arc::ptr_eq(&self.weights, &bound.weights)
    }

    /// Forget the materialized tokens (the KV rows become dead; the next prompt prefills from
    /// row 0). Used to discard a warmup generation without dropping the slot's buffers.
    pub(crate) fn reset(&mut self) {
        self.cached.clear();
        self.written_end = 0;
        self.sc_ping_valid = false;
        self.clear_eb_stats();
        invalidate_delta(&mut self.mtp_delta_ckpt);
    }

    /// Rewind the materialized token list back to `depth` rows without dropping weights or KV
    /// buffers, so the next call reuses rows `0..depth` and overwrites from position `depth`.
    ///
    /// Valid only when [`Config::can_truncate_to_depth`] holds (strictly append-only per-token KV
    /// caches with no SWA ring and no unrewindable recurrent/compressed state) and at least
    /// `depth` tokens are currently materialized (`self.cached.len() >= depth`).
    pub(crate) fn truncate_to(&mut self, depth: usize) {
        debug_assert!(
            self.cached.len() >= depth,
            "truncate_to({depth}) called with only {} cached tokens",
            self.cached.len()
        );
        self.cached.truncate(depth);
        self.written_end = self.written_end.min(depth);
        self.sc_ping_valid = false;
        self.clear_eb_stats();
        invalidate_delta(&mut self.mtp_delta_ckpt);
    }

    /// Forget which step's sampler statistics `eb_bufs` holds (`SeamKv::sc_ping_valid`'s twin for
    /// the fused self-conditioning softmax, whose statistics belong to the same previous step as
    /// the kept logits): the next self-conditioning step then refuses them rather than reading
    /// another step's row max and Z.
    pub(crate) fn clear_eb_stats(&mut self) {
        if let Some(b) = self.eb_bufs.as_mut() {
            b.stats_temp_inv = None;
        }
    }

    /// Every layer's K and V (or recurrent state) buffer, as stored.
    #[cfg(test)]
    pub(crate) fn state_bytes(&self, be: &dyn Backend) -> AResult<Vec<Vec<u8>>> {
        self.kbufs
            .iter()
            .chain(&self.vbufs)
            .map(|b| {
                let mut bytes = vec![0u8; b.len_bytes()];
                be.download(b.as_ref(), &mut bytes)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                Ok(bytes)
            })
            .collect()
    }

    /// The prefix position a turn over `prompt` would reuse on this slot, without mutating it.
    pub(crate) fn preview_start(&self, be: &dyn Backend, cfg: &Config, prompt: &[u32]) -> usize {
        super::runner::slot_start::preview_slot_start(be, cfg, self, prompt)
    }

    /// Snapshot the recurrent state (both state buffers of every recurrent layer:
    /// `Config::is_recurrent_layer`) plus the current `cached` length into the device-resident
    /// [`MtpDeltaCkpt`] (allocated once on the first call). The MTP spec-decode loop calls this at
    /// a CLEAN committed boundary (after the prime prefill and after every fully-accepted cycle) so
    /// a later partial-accept cycle can roll back to it via [`mtp_restore_delta`]. A no-op on a
    /// model with no recurrent layers. The snapshot is a pure device→device buffer copy
    /// (`Backend::copy_buffer`), never a host bounce.
    pub(crate) fn mtp_snapshot_delta(&mut self, be: &dyn Backend, cfg: &Config) -> AResult<()> {
        snapshot_delta(
            be,
            cfg,
            &self.kbufs,
            &self.vbufs,
            self.q4_ple_state.as_deref(),
            &mut self.mtp_delta_ckpt,
            self.cached.len(),
        )
    }

    /// Restore the DeltaNet state captured by the last [`mtp_snapshot_delta`] and truncate `cached`
    /// back to the snapshot's token length — the MTP loop's rollback after a partial-accept cycle
    /// (drops the rejected drafts the verify forward absorbed into the recurrent state). A no-op
    /// when there is no valid snapshot.
    pub(crate) fn mtp_restore_delta(&mut self, be: &dyn Backend) -> AResult<()> {
        let Some(p) = delta_snapshot_len(&self.mtp_delta_ckpt) else {
            return Ok(());
        };
        // Clear advertised state before copying any layer so a mid-layer failure cannot leave
        // `cached`/`written_end` pointing at a half-restored recurrent state.
        self.cached.truncate(p);
        let kept = std::mem::take(&mut self.cached);
        self.written_end = 0;
        if let Err(e) = restore_delta(
            be,
            &self.kbufs,
            &self.vbufs,
            self.q4_ple_state.as_deref(),
            &self.mtp_delta_ckpt,
        ) {
            invalidate_delta(&mut self.mtp_delta_ckpt);
            return Err(e);
        }
        self.cached = kept;
        // The restored state has consumed exactly the snapshot's tokens. qwen35 has no SWA ring,
        // so no row past them is ever read.
        self.written_end = p;
        Ok(())
    }

    /// Fork a fresh conversation slot: same (Arc-shared) weights, its own zero KV + IO buffers.
    #[cfg(any(vulkan_backend, metal_backend, test))]
    pub(crate) fn fork(&self, be: &dyn Backend, cfg: &Config) -> AResult<Self> {
        let fork = self.fork_sized(be, cfg, self.max_ctx)?;
        // A fork is only usable if its buffers have the SAME geometry as the slot it forked from,
        // and the source's own sizes are right here — so check them instead of trusting two call
        // sites to derive the same width.
        for l in 0..cfg.n_layer {
            let comp = |bufs: &[Box<dyn Buffer>]| -> Vec<usize> {
                bufs.iter().map(|b| b.len_bytes()).collect()
            };
            if comp(&fork.cbufs[l]) != comp(&self.cbufs[l]) {
                return Err(anyhow!(
                    "forked KV slot geometry differs from its source at layer {l}: compressed \
                     buffers {:?} vs {:?}",
                    comp(&fork.cbufs[l]),
                    comp(&self.cbufs[l])
                ));
            }
            for (side, forked, src) in [
                ("k", fork.kbufs[l].len_bytes(), self.kbufs[l].len_bytes()),
                ("v", fork.vbufs[l].len_bytes(), self.vbufs[l].len_bytes()),
            ] {
                if forked != src {
                    return Err(anyhow!(
                        "forked KV slot geometry differs from its source at layer {l} ({side}): \
                         {forked} bytes vs {src} — the fork and the original allocation disagree \
                         about this layer's cache row"
                    ));
                }
            }
        }
        if fork.q4_ple_state.as_ref().map(|b| b.len_bytes())
            != self.q4_ple_state.as_ref().map(|b| b.len_bytes())
        {
            return Err(anyhow!(
                "forked KV slot PLE state geometry differs from its source"
            ));
        }
        Ok(fork)
    }

    /// [`Self::fork`] with a KV cache for `max_ctx` tokens instead of this slot's own.
    ///
    /// # Errors
    ///
    /// On a context this model's RoPE cannot address (as a cold init refuses it), and on a failed
    /// allocation.
    pub(crate) fn fork_sized(
        &self,
        be: &dyn Backend,
        cfg: &Config,
        max_ctx: usize,
    ) -> AResult<Self> {
        super::runner::refuse_rope_past_angle_limit(
            max_ctx,
            self.stable
                .rope_freqs
                .iter()
                .chain(&self.stable.yarn_ff)
                .flatten()
                .copied(),
        )?;
        let e2b = self.ipl_buf.is_some();
        let npl = cfg.n_embd_per_layer.max(1);
        // Before the cache, so the KV placement under `kv.overflow` sees it: the spill reserve
        // holds one row, the cold slot's, and each fork's row is priced beside its cache instead
        // (`seam::extra_slot_logits_rows`).
        let logits = self.logits.fork_row(be, cfg.effective_output_vocab() * 4)?;
        let mut kbufs: Vec<Box<dyn Buffer>> = Vec::new();
        let mut vbufs: Vec<Box<dyn Buffer>> = Vec::new();
        for l in 0..cfg.n_layer {
            // The same bytes the original allocation asked for, from the same function: a
            // recurrent layer's fixed-size state, else this session's rows (ringed when it was
            // ring-sized) of the layer's per-side width.
            let (k_bytes, v_bytes) = crate::seam::kv_layer_alloc_bytes(
                cfg,
                l,
                max_ctx,
                self.kv_ring,
                self.ubatch,
                be.kv_row_align(),
                self.k_fmt,
                self.v_fmt,
            );
            kbufs.push(be.alloc_kv(k_bytes, l).map_err(|e| anyhow!("{e}"))?);
            vbufs.push(be.alloc_kv(v_bytes, l).map_err(|e| anyhow!("{e}"))?);
        }
        let cbufs = alloc_dsv4_comp_bufs(be, cfg, max_ctx, self.k_fmt)?;
        let q4_ple_buf = if cfg.qwen4_ple.is_some() {
            Some(
                be.alloc(cfg.n_embd * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        let q4_ple_state = match (cfg.qwen4_ple.as_ref(), crate::seam::q4_ple_state_bytes(cfg)) {
            (Some(ple), Some(bytes)) => {
                Some(be.alloc_kv(bytes, ple.layer).map_err(|e| anyhow!("{e}"))?)
            }
            _ => None,
        };
        let dsv41_engram_buf = match cfg.dsv41_engram.as_ref() {
            Some(engram) => Some(
                be.alloc(
                    engram.layers.len() * engram.row_width() * 4,
                    BufferUsage::Staging,
                )
                .map_err(|e| anyhow!("{e}"))?,
            ),
            None => None,
        };
        let engram_valid_buf = if cfg.hy_v4_flash && cfg.dsv41_engram.is_some() {
            Some(
                be.alloc(4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        Ok(Self {
            weights: std::sync::Arc::clone(&self.weights),
            stable: std::sync::Arc::clone(&self.stable),
            kbufs,
            vbufs,
            cbufs,
            k_fmt: self.k_fmt,
            v_fmt: self.v_fmt,
            hidden_buf: be
                .alloc(cfg.n_embd * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?,
            pos_buf: be
                .alloc(4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?,
            ipl_buf: if e2b {
                Some(
                    be.alloc(cfg.n_layer * npl * 4, BufferUsage::Staging)
                        .map_err(|e| anyhow!("{e}"))?,
                )
            } else {
                None
            },
            q4_ple_buf,
            q4_ple_state,
            dsv41_engram_buf,
            engram_valid_buf,
            logits,
            max_ctx,
            #[cfg(all(test, vulkan_backend))]
            kv_committed: None,
            #[cfg(all(test, vulkan_backend))]
            room_after_weights: None,
            #[cfg(all(test, vulkan_backend))]
            reclaimable_after_weights: None,
            #[cfg(all(test, vulkan_backend))]
            staging_ring: None,
            #[cfg(all(test, vulkan_backend))]
            room_after_load: None,
            #[cfg(all(test, vulkan_backend))]
            reclaimable_after_load: None,
            #[cfg(all(test, vulkan_backend))]
            heaps_after_load: None,
            #[cfg(all(test, vulkan_backend))]
            heaps_before_kv: None,
            #[cfg(all(test, vulkan_backend))]
            heaps_after_kv: None,
            kv_ring: self.kv_ring,
            ubatch: self.ubatch,
            cached: Vec::new(),
            written_end: 0,
            // The forked slot's KV/weight buffers are new objects, so a cached plan's bindings
            // (which point at the OLD slot's buffers) don't carry over — rebuild lazily on this
            // slot's first denoise call. `self_cond_w`/`sc_embt` are model-derived (not
            // buffer-derived, and `sc_embt` lives on the SAME shared backend/device as `self`), so
            // they DO carry over (cheap Arc clone, skips a redundant dequant/rebuild).
            denoise_cache: None,
            #[cfg(test)]
            denoise_plan_builds: 0,
            self_cond_w: self.self_cond_w.clone(),
            sc_embt: self.sc_embt.clone(),
            sc_sparse_emb: self.sc_sparse_emb.clone(),
            // `sc_ping`'s buffers are per-slot device state (bound in the forked slot's own
            // graph executions), unlike the model-derived `self_cond_w`/`sc_embt` above — rebuild
            // lazily on this slot's first Vulkan denoise call, exactly like `denoise_cache`.
            sc_ping: None,
            sc_ping_write: 0,
            sc_ping_valid: false,
            sc_temp_inv_buf: None,
            eb_bufs: None,
            mtp_delta_ckpt: None,
            delta_snapshot_refused: false,
            // Promotion is a property of the shared backend, so a fork carries its source's state.
            moe_promotion: self.moe_promotion.clone(),
        })
    }

    /// Give this slot a KV cache for `max_ctx` tokens (more than it has), keeping what it has
    /// materialized: the new buffers are allocated first, then the old state is copied into them
    /// and dropped, so an error leaves the slot as it was.
    ///
    /// Every kind of state carries over exactly. A per-token row keeps its place: a
    /// sliding-window ring holds position `p` at row `p % rows` with `rows` the smaller of the
    /// context and the ring's own length (`crate::seam::kv_rows_at`), so a ring that changes
    /// length is one the old context cut short, which never wrapped. A recurrent state and a
    /// DeepSeek V4 compressor ring are fixed-size, and a V4 compressed cache holds one row per
    /// block from the start. Any recurrent-state rollback snapshot (`mtp_snapshot_delta`) is
    /// carried along (its buffers are fixed-size and independent of `max_ctx`) when the slot holds
    /// cached tokens, or kept invalidated when empty.
    ///
    /// # Errors
    ///
    /// On a backend other than the CPU one, whose cache layout need not be a byte prefix of a
    /// larger one; on a context this model's RoPE cannot address; and on a failed allocation or
    /// copy.
    pub(crate) fn grow(&mut self, be: &dyn Backend, cfg: &Config, max_ctx: usize) -> AResult<()> {
        if be.name() != "cpu" {
            return Err(anyhow!("a KV slot grows only on the CPU backend"));
        }
        debug_assert!(max_ctx > self.max_ctx);
        let mut grown = self.fork_sized(be, cfg, max_ctx)?;
        // An empty slot has nothing to carry: its next turn starts from position 0.
        if !self.cached.is_empty() {
            let copy = |src: &dyn Buffer, dst: &dyn Buffer| {
                be.copy_buffer(src, dst, src.len_bytes())
                    .map_err(|e| anyhow!("{e}"))
            };
            for l in 0..cfg.n_layer {
                let (k_row, v_row) = crate::seam::kv_row_elems(cfg, l);
                if cfg.is_recurrent_layer(l) {
                    copy(self.kbufs[l].as_ref(), grown.kbufs[l].as_ref())?;
                    copy(self.vbufs[l].as_ref(), grown.vbufs[l].as_ref())?;
                } else {
                    let rows_of = |ctx| {
                        crate::seam::kv_rows_at(
                            cfg,
                            l,
                            ctx,
                            self.kv_ring,
                            self.ubatch,
                            be.kv_row_align(),
                        )
                    };
                    // Only the rows ever written: the rest of a new cache is already zero.
                    let rows = self.written_end.min(rows_of(self.max_ctx));
                    let cap = rows_of(max_ctx);
                    for (src, dst, fmt, row) in [
                        (&self.kbufs[l], &grown.kbufs[l], self.k_fmt, k_row),
                        (&self.vbufs[l], &grown.vbufs[l], self.v_fmt, v_row),
                    ] {
                        if row > 0 {
                            be.copy_kv_prefix(
                                src.as_ref(),
                                dst.as_ref(),
                                fmt,
                                rows * row,
                                cap * row,
                            )
                            .map_err(|e| anyhow!("{e}"))?;
                        }
                    }
                }
                for (src, dst) in self.cbufs[l].iter().zip(&grown.cbufs[l]) {
                    copy(src.as_ref(), dst.as_ref())?;
                }
            }
            if let (Some(src), Some(dst)) = (&self.q4_ple_state, &grown.q4_ple_state) {
                copy(src.as_ref(), dst.as_ref())?;
            }
            grown.cached = std::mem::take(&mut self.cached);
            grown.written_end = self.written_end;
        } else {
            invalidate_delta(&mut self.mtp_delta_ckpt);
        }
        grown.mtp_delta_ckpt = self.mtp_delta_ckpt.take();
        grown.delta_snapshot_refused = self.delta_snapshot_refused;
        *self = grown;
        Ok(())
    }

    /// Seed this slot's KV cache with the first `p` rows of `src`'s (the shared conversation
    /// prefix — e.g. the system prompt) via a device-side buffer copy, so the new conversation
    /// skips re-prefilling it. `p` must be ≤ src's materialized length.
    ///
    /// A model whose session cannot be rewound (`Config::has_unrewindable_state`: qwen35, LFM3,
    /// a DeepSeek V4 file with compressed layers): a no-op. A recurrent state is a single
    /// fixed-size summary of EVERY token fed so far, and a V4 compressor ring holds the source's
    /// latest rows whatever position they were for — there's no "first `p` tokens' worth" of
    /// either to slice out and copy the way a real per-position KV cache allows (see
    /// `docs/models/qwen35.md` and the no-rewind rule in `generate_dense_backend`). Leaving
    /// `self.cached` empty is the CORRECT fallback: the next call on this slot fully re-prefills
    /// from a reset state, exactly like the single-slot session's divergent-prompt reset.
    pub(crate) fn seed_from(
        &mut self,
        be: &dyn Backend,
        cfg: &Config,
        src: &Self,
        p: usize,
    ) -> AResult<()> {
        if cfg.has_unrewindable_state() {
            return Ok(());
        }
        let p = p.min(src.cached.len()).min(self.max_ctx);
        if p == 0 {
            return Ok(());
        }
        // SWA ring caches: positions [0, p) sit at rows [0, p) ONLY while the source hasn't
        // wrapped (written_end <= ring rows) — a wrapped ring recycled exactly those early rows,
        // so the plain prefix copy below would seed stale data. Skipping the seed is the CORRECT
        // fallback (the slot just re-prefills the shared prefix); only cross-conversation KV
        // reuse on long conversations is lost. (Seeding a wrapped source's window TAIL would be
        // exact too, but needs two-segment copies per side per layer + a tail-only `cached`
        // semantics — deferred until serve traffic shows it matters.)
        // The two slots may differ in context, and so in ring length: whether rows were recycled is
        // the source's question.
        if src
            .window_ring_rows(be, cfg)
            .is_some_and(|rows| src.written_end > rows)
        {
            return Ok(());
        }
        // Invalidate the destination's advertised prefix BEFORE copying any layer: if layer
        // `l > 0` fails mid-copy, layers `0..l` have already been overwritten, so leaving the
        // previous `cached`/`written_end` intact would make a caller that falls back to re-prefill
        // reuse a half-overwritten KV cache.
        self.cached.clear();
        self.written_end = 0;
        invalidate_delta(&mut self.mtp_delta_ckpt);
        for l in 0..cfg.n_layer {
            // One prefix position is `k_row`/`v_row` elements per side — MLA's compressed row is
            // three times `n_kv * head_dim` wide and has no V side at all, so both widths come from
            // the shared `crate::seam::kv_row_elems`. The backend owns its cache layout (Vulkan's
            // Q8_0 is planar — its scales do not sit in a byte prefix), so it does the copy;
            // `rows_l * row` is the side's capacity.
            let (k_row, v_row) = crate::seam::kv_row_elems(cfg, l);
            let rows_l = crate::seam::kv_rows_at(
                cfg,
                l,
                self.max_ctx,
                self.kv_ring,
                self.ubatch,
                be.kv_row_align(),
            );
            if k_row > 0 {
                be.copy_kv_prefix(
                    src.kbufs[l].as_ref(),
                    self.kbufs[l].as_ref(),
                    self.k_fmt,
                    p * k_row,
                    rows_l * k_row,
                )
                .map_err(|e| anyhow!("{e}"))?;
            }
            // `v_row == 0`: this arch caches no V (MLA) and `vbufs[l]` is the placeholder — there
            // is nothing to seed.
            if v_row > 0 {
                be.copy_kv_prefix(
                    src.vbufs[l].as_ref(),
                    self.vbufs[l].as_ref(),
                    self.v_fmt,
                    p * v_row,
                    rows_l * v_row,
                )
                .map_err(|e| anyhow!("{e}"))?;
            }
        }
        self.cached = src.cached[..p].to_vec();
        // Rows [0, p) now hold positions [0, p); any older rows hold positions past `p` that
        // nothing reads before they are rewritten.
        self.written_end = p;
        Ok(())
    }
}

#[cfg(test)]
#[path = "session_state_tests.rs"]
mod tests;
