//! Per-layer weight handles + the persistent seam session state ([`SeamKv`]/[`SeamWeights`]).
//! Pure-move split of `seam.rs` — see `super` for the module overview.
use super::common_prefix_len;
use super::sc::{DenoiseCache, SelfCondWeights};
use crate::Config;
use anyhow::{anyhow, Result as AResult};
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::tensor::{DType, TensorId};

/// FFN weight handles: a dense gated FFN, a qwen3moe routed-expert bank (router + stacked
/// per-expert gate/up/down), or diffusion-gemma's dual FFN (dense ∥ MoE, summed).
pub(super) enum FfnW {
    Dense {
        wgate: TensorId,
        wup: TensorId,
        wdown: TensorId,
    },
    /// Combined gate+up weight `[2*nff, ne]` (one GEMV/GEMM + `GatedActFused`); see `fuse_gu`.
    DenseFused { wgu: TensorId, wdown: TensorId },
    Moe {
        router: TensorId,
        gate_exps: TensorId,
        up_exps: TensorId,
        down_exps: TensorId,
        /// Shared expert (qwen35moe / llama4): `Some` when `Config::shexp_ff > 0` — a dense SwiGLU
        /// branch run on the SAME input as the routed bank and summed with its output. qwen35moe
        /// gates it by a per-token sigmoid (`Op::MoeSharedExpertAdd`, `gate_inp = Some`); llama4
        /// sums it in PLAIN (`Op::Add`, `gate_inp = None` — `Config::shexp_gated == false`). `None`
        /// for qwen3moe (no shared expert).
        shexp: Option<MoeSharedW>,
        /// DeepSeek V2+: per-layer router bias `[n_expert]` added to logits for selection only
        /// (the unbias'd probs are still used for routing weights). `None` = no bias.
        exp_probs_b: Option<TensorId>,
        /// DeepSeek V4 HASH-routed layer: `ffn_gate_tid2eid.weight`, the I32
        /// `[n_expert_used, n_vocab]` token-id → expert-id table. `Op::GatherI32` turns it plus the
        /// graph's token-id Input into the `[batch, n_expert_used]` selection
        /// `Op::MoeFfn::expert_ids` consumes.
        ///
        /// Mutually exclusive with `exp_probs_b` — `deepseek4.cpp` creates exactly one of them per
        /// layer, and they occupy the SAME slot of the upload order (see `upload_moe`'s
        /// `c.deepseek4` block and `declare_moe`). `None` on every other arch and on a bias-routed
        /// V4 layer.
        tid2eid: Option<TensorId>,
    },
    /// diffusion-gemma's per-layer dual FFN: a dense GeGLU branch (the "shared expert") ∥ a
    /// 128-expert MoE branch (fused `gate_up_exps` + per-expert `down_exps` scale), summed and
    /// sandwich-normed. See the FFN wiring in `docs/models/diffusion-gemma.md`. `LayerW::ffn_norm` is the
    /// dense branch's INPUT norm and `LayerW::post_ffw` the shared FINAL norm (both reused as-is —
    /// every gemma model already carries them); the fields below are the pieces unique to the
    /// dual-FFN block.
    DiffusionMoe {
        d_gate: TensorId,
        /// Equal to `d_gate` (same handle, never separately read) when `fused_gu` — the concat
        /// mirrors `DenseFused`'s `wgu`, just kept on the `DiffusionMoe` shape since this branch's
        /// down-projection/router/expert fields don't otherwise fit `FfnW::DenseFused`.
        d_up: TensorId,
        /// `d_gate`/`d_up` are ONE concatenated `[2*nff, ne]` weight (see `fuse_gu` in `runner.rs`);
        /// the dense branch issues one wide `Op::Linear` + `Op::GatedActFused` instead of two
        /// `Op::Linear` + `Op::GatedAct` — out_f=2112 clears neither warp-tile gate (`%256`/`%128`)
        /// on its own so it fell to the slower `mmq` path; fused out_f=4224 clears `%128`.
        fused_gu: bool,
        d_down: TensorId,
        /// `post_ffw_norm_1`: dense branch output norm (before summing with the MoE branch).
        d_post_norm: TensorId,
        /// `pre_ffw_norm_2`: MoE branch's own input norm, applied to `attn_out` (the UNNORMED
        /// post-attention residual — a separate parallel read from the dense branch's `ffn_norm`).
        m_pre_norm: TensorId,
        /// `ffn_gate_inp.weight`: router logits projection.
        router: TensorId,
        /// `ffn_gate_inp.scale` `[ne]`: elementwise scale on the router's OWN input (the weightless
        /// rmsnorm of `attn_out`, further scaled by `1/√ne` — see the graph-build wiring).
        router_scale: TensorId,
        /// `ffn_gate_up_exps.weight`, fused `[ne, 2*n_ff_exp, n_expert]`.
        gate_up_exps: TensorId,
        down_exps: TensorId,
        /// `ffn_down_exps.scale` `[n_expert]`: per-expert scale on the down-projection output.
        down_scale: TensorId,
        /// `post_ffw_norm_2`: MoE branch output norm (before summing with the dense branch).
        m_post_norm: TensorId,
    },
}

/// qwen35moe (Qwen3.6 MoE) Qwen2-MoE-style shared-expert weights (see `FfnW::Moe`'s `shexp`
/// field): a dense SwiGLU FFN run on the same input as the routed bank, gated by a per-token
/// sigmoid on `gate_inp`'s (scalar) output. `Copy` (all `TensorId` fields) so `FfnW::Moe` stays
/// matchable-by-value through a `&LayerW`, exactly like every other all-`TensorId` `FfnW` variant.
#[derive(Clone, Copy)]
pub(super) struct MoeSharedW {
    /// `ffn_gate_inp_shexp.weight` `[ne]`: projects the FFN input to ONE raw (pre-sigmoid) gate
    /// logit per token (`Op::Linear` with `out_f=1`). `Some` for the sigmoid-gated qwen35moe
    /// shared expert; `None` for llama4 (its shared expert is summed in plain — no gate tensor).
    pub(super) gate_inp: Option<TensorId>,
    pub(super) wgate: TensorId,
    pub(super) wup: TensorId,
    pub(super) wdown: TensorId,
}

/// Attention-mixer weights (the classic transformer token mixer: QKV projections + output;
/// q/k-norm optional, `wv` absent on gemma4 full-attention layers which reuse the raw K
/// projection as V). A future phase adds a DeltaNet variant (qwen35's linear-attention mixer),
/// so everything attention-specific lives here and everything layer-generic (norms, FFN,
/// per-layer embeddings) stays on [`LayerW`].
pub(super) struct AttnW {
    pub(super) wq: TensorId,
    /// `None` only on a gemma4 KV-sharing layer whose file omits `attn_k` (it reads an earlier
    /// layer's cache and computes no K of its own).
    pub(super) wk: Option<TensorId>,
    pub(super) wv: Option<TensorId>,
    // q/k/v projection biases (`Config::qkv_bias`, e.g. Qwen2/2.5); `None` on a bias-free file.
    pub(super) qb: Option<TensorId>,
    pub(super) kb: Option<TensorId>,
    pub(super) vb: Option<TensorId>,
    pub(super) q_norm: Option<TensorId>,
    pub(super) k_norm: Option<TensorId>,
    pub(super) wo: TensorId,
    /// LFM3's `attn_gate.weight` `[n_embd, n_head]`: one sigmoid gate logit per head, projected
    /// from the attention input and applied to that head's output before `wo` (`Op::HeadGate`).
    /// `None` on every other arch.
    pub(super) head_gate: Option<TensorId>,
}

/// LFM's gated short-convolution mixer (`build_lfm_shortconv`): `in_proj` to B | C | X, the
/// depthwise causal conv over `B ⊙ X` (`Op::ShortConv`), `out_proj`. Like [`DeltaW`] it owns no
/// KV cache — its conv history is session state held in the layer's `kbufs` slot (see
/// `Config::recurrent_state_elems`).
pub(super) struct ShortConvW {
    pub(super) in_proj: TensorId,
    pub(super) conv: TensorId,
    pub(super) out_proj: TensorId,
}

/// qwen35 gated-DeltaNet linear-attention mixer weights (see `docs/models/qwen35.md`). Unlike `AttnW` this
/// mixer owns no KV cache — its recurrent state (a rolling conv history + the DeltaNet `S` matrix)
/// is session state, held in the SAME `kbufs`/`vbufs` slots a KV-caching layer would use (see
/// `SeamKv` and the state-buffer alloc in `generate_dense_backend`).
pub(super) struct DeltaW {
    pub(super) qkv: TensorId,
    pub(super) gate: TensorId,
    pub(super) conv1d: TensorId,
    pub(super) alpha: TensorId,
    pub(super) beta: TensorId,
    pub(super) ssm_a: TensorId,
    pub(super) dt_bias: TensorId,
    pub(super) ssm_norm: TensorId,
    pub(super) out: TensorId,
}

/// DeepSeek V2+ MLA (Multi-head Latent Attention) mixer weights — absorbed form. The KV cache holds
/// ONE compressed row per token (`key_length = kv_lora_rank + qk_rope_dim`); V is an aliased prefix —
/// no separate V cache. See `docs/models/deepseek.md` § Stage 2.
///
/// `deepseek32` (V3.2) uses this same mixer plus the five per-layer lightning-indexer tensors on
/// [`IndexerW`] — see `docs/models/deepseek.md` § Stage 3.
pub(super) struct MlaW {
    /// Q low-rank input projection `[n_embd, q_lora_rank]` (absent in lite models).
    pub(super) wq_a: Option<TensorId>,
    /// RMSNorm on the q_lora_rank-dimensional intermediate, between wq_a and wq_b.
    pub(super) q_a_norm: Option<TensorId>,
    /// Q low-rank output `[q_lora_rank, n_head * head_k_mla]` (`wq` for lite: `[n_embd, ...]`).
    pub(super) wq_b: TensorId,
    /// Combined KV compression + rope projection `[n_embd, kv_lora_rank + qk_rope_dim]`.
    pub(super) wkv_a_mqa: TensorId,
    /// RMSNorm on the KV latent (`kv_lora_rank`-wide) AFTER the split from k_pe.
    pub(super) kv_a_norm: TensorId,
    /// Absorption weight, per-head `[qk_nope_dim, kv_lora_rank]` as stored in the GGUF (attn_k_b) — wk_b[h]ᵀ maps q_nope to latent.
    pub(super) wk_b: TensorId,
    /// Output weight, per-head `[kv_lora_rank, v_head_dim]` as stored in the GGUF (attn_v_b) — applied AFTER the KQV product.
    pub(super) wv_b: TensorId,
    /// Output projection `[n_head * v_head_dim, n_embd]`.
    pub(super) wo: TensorId,
    /// deepseek32's lightning indexer. `Some` exactly when `Config::deepseek32`; `None` for every
    /// `deepseek2` model, which attends every causally-eligible key. The emit arm reads this
    /// `Option` rather than the config flag, so a `deepseek32` model whose indexer weights were not
    /// captured cannot fall through to the deepseek2 graph — it fails.
    pub(super) indexer: Option<IndexerW>,
}

/// DeepSeek V3.2's per-layer lightning-indexer weights — the five tensors V3.2 adds to
/// `deepseek2`'s absorbed MLA, on EVERY layer (dense-lead included: `deepseek32.cpp` creates them
/// outside the dense/MoE branch). See `docs/models/deepseek.md` § "The lightning indexer".
pub(super) struct IndexerW {
    /// `indexer.k_norm.weight` `[indexer_head_size]` — the gain of a mean-centred LayerNorm
    /// (`Op::LayerNorm`), the only non-RMS norm anywhere in the DeepSeek family.
    pub(super) k_norm: TensorId,
    /// `indexer.k_norm.bias` `[indexer_head_size]` — that LayerNorm's bias. Not optional: the
    /// reference always loads it, and an RMSNorm-shaped port would silently drop it.
    pub(super) k_norm_b: TensorId,
    /// `indexer.proj.weight` `[n_embd, indexer_n_head]` — projects the layer input to ONE weight
    /// per indexer head per token (`w` in the score formula), applied to the attn-normed input.
    pub(super) proj: TensorId,
    /// `indexer.attn_k.weight` `[n_embd, indexer_head_size]` — the single shared indexer KEY head
    /// (MQA: one key row per token, dotted against every indexer query head).
    pub(super) attn_k: TensorId,
    /// `indexer.attn_q_b.weight` `[q_lora_rank, indexer_n_head * indexer_head_size]` — the indexer
    /// queries, read off the SAME normed low-rank `qr` that `wq_b` consumes.
    pub(super) attn_q_b: TensorId,
}

/// DeepSeek V4's attention-mixer weights. See `docs/models/deepseek-v4.md` § "What V4 changes".
///
/// V4 is NOT MLA: there is no `kv_lora_rank`, no `wk_b`/`wv_b`, and one MQA KV head serves every
/// query head. What it keeps from deepseek2 is the Q-LoRA triple; everything after it is its own.
/// A compressed layer (ratio 4 or 128) also carries its compressor, and a ratio-4 layer the
/// lightning indexer: [`Dsv4W::comp`].
pub(super) struct Dsv4W {
    /// `attn_sinks.weight` `[n_head]` — one learned logit per query head, joining the softmax MAX
    /// and DENOMINATOR and never the numerator (`Op::Attention::sinks`).
    pub(super) sinks: TensorId,
    /// Q LoRA: `attn_q_a` `[n_embd, q_lora_rank]` → `attn_q_a_norm` → `attn_q_b`
    /// `[q_lora_rank, n_head * head_dim]`. V4 has no "lite" variant — `q_lora_rank` is mandatory.
    pub(super) wq_a: TensorId,
    pub(super) q_a_norm: TensorId,
    pub(super) wq_b: TensorId,
    /// `attn_kv.weight` `[n_embd, head_dim]` — the SINGLE MQA key/value head shared by every query
    /// head. Not a per-head bank, and not deepseek2's `wkv_a_mqa` (there is no latent to compress).
    pub(super) wkv: TensorId,
    /// `attn_kv_a_norm.weight` `[head_dim]` — RMSNorm over the whole KV row. Shares its on-disk
    /// name with deepseek2's `attn_kv_a_norm` (`docs/models/deepseek.md`
    /// § "Questions that were open", item 8).
    pub(super) wkv_norm: TensorId,
    /// Grouped low-rank output projection, replacing `attn_output`:
    /// `attn_output_a` `[n_head*head_dim / o_group_count, o_lora_rank * o_group_count]` read as
    /// `{hd_g, o_lora_rank, o_group_count}` — group `g` is rows `[g*o_lora_rank, (g+1)*o_lora_rank)`
    /// (selected by `Op::Linear::w_off`) over input columns `[g*hd_g, (g+1)*hd_g)` — then
    /// `attn_output_b` `[o_group_count*o_lora_rank, n_embd]`.
    pub(super) wo_a: TensorId,
    pub(super) wo_b: TensorId,
    /// The compressor of a ratio-4 or ratio-128 layer; `None` on a ratio-0 layer. Uploaded AFTER
    /// the layer's hyper-connection triples (`deepseek4.cpp::load_arch_tensors`' order), so it is
    /// declared after them too.
    pub(super) comp: Option<Dsv4CompW>,
}

/// One V4 compressor's four tensors (`attn_compressor_*`, or the indexer's own
/// `indexer_compressor_*`). `coff` below is 2 for the overlapping CSA/LID compressors and 1 for
/// HCA.
pub(super) struct Dsv4CompressorW {
    /// `*_kv.weight` `[n_embd, coff*width]`: the rows a block pools.
    pub(super) kv: TensorId,
    /// `*_gate.weight` `[n_embd, coff*width]`: their pooling scores, before the APE row.
    pub(super) gate: TensorId,
    /// `*_ape.weight` `[coff*width, ratio]`: one score row per position within a block, added by
    /// `pos % ratio`.
    pub(super) ape: TensorId,
    /// `*_norm.weight` `[width]`: the RMSNorm gain on each pooled row.
    pub(super) norm: TensorId,
}

/// A compressed V4 layer's compressor, and on a ratio-4 layer its lightning indexer.
pub(super) struct Dsv4CompW {
    pub(super) attn: Dsv4CompressorW,
    /// The ratio-4 layer's indexer; `None` on HCA layers.
    pub(super) indexer: Option<Dsv4IndexerW>,
}

/// A ratio-4 V4 layer's lightning indexer: its query and weight projections, and the compressor
/// that writes its key cache (`kv_lid`). V4's indexer has no `attn_k` and no `k_norm`, unlike
/// V3.2's [`IndexerW`]. The CSA emit (`super::dsv4_emit`) reads it.
pub(super) struct Dsv4IndexerW {
    /// `indexer.proj.weight` `[n_embd, indexer_n_head]`.
    pub(super) proj: TensorId,
    /// `indexer.attn_q_b.weight` `[q_lora_rank, indexer_n_head * indexer_head_size]`.
    pub(super) attn_q_b: TensorId,
    pub(super) comp: Dsv4CompressorW,
}

/// One hyper-connection block's `(fn, base, scale)` triple. `w_fn` is the mixing matmul's weight
/// (`[hc_mult*n_embd, (2+hc_mult)*hc_mult]` wrapping a sublayer, `[hc_mult*n_embd, hc_mult]` at the
/// model head); `base`/`scale` are the per-chunk affine offsets/slopes `Op::HyperConnectMix` reads.
#[derive(Clone, Copy)]
pub(super) struct HcTriple {
    pub(super) w_fn: TensorId,
    pub(super) base: TensorId,
    pub(super) scale: TensorId,
}

/// The two per-layer hyper-connection triples: one wrapping the attention sublayer, one the FFN.
/// Both are unconditional on every V4 layer (`hc_attn_*` / `hc_ffn_*`).
pub(super) struct LayerHcW {
    pub(super) attn: HcTriple,
    pub(super) ffn: HcTriple,
}

/// The layer's token mixer: classic attention, qwen35 gated-DeltaNet, LFM short convolution,
/// DeepSeek MLA, or DeepSeek V4.
pub(super) enum MixerW {
    Attn(AttnW),
    DeltaNet(DeltaW),
    ShortConv(ShortConvW),
    Mla(MlaW),
    Dsv4(Dsv4W),
}

/// Per-layer weight handles captured while building one decode graph (sandwich norms optional).
/// The order they're declared in MUST match the upload order so `weights[i]` binds to `wbufs[i]`.
pub(super) struct LayerW {
    pub(super) attn_norm: TensorId, // the mixer INPUT norm (applies to any mixer type)
    pub(super) mixer: MixerW,
    /// DeepSeek V4's two per-layer hyper-connection triples. `Some` exactly when the mixer is
    /// [`MixerW::Dsv4`]; `None` for every other arch. They are NOT mixer weights — one of them
    /// wraps the FFN sublayer — which is why they sit on `LayerW` beside the norms.
    pub(super) hc: Option<LayerHcW>,
    /// bitnet (BitNet b1.58) SubLN: RMSNorm on the concatenated-heads attention output BEFORE the
    /// o-projection (`AttnW::wo`). `Some` only when `Config::sub_norm` (bitnet); `None` elsewhere.
    pub(super) attn_sub_norm: Option<TensorId>,
    pub(super) post_attn: Option<TensorId>,
    pub(super) ffn_norm: TensorId,
    pub(super) ffn: FfnW,
    /// bitnet SubLN: RMSNorm on the FFN intermediate (`[n_ff]`) BEFORE `ffn_down`. `Some` only for
    /// bitnet; `None` elsewhere.
    pub(super) ffn_sub_norm: Option<TensorId>,
    pub(super) post_ffw: Option<TensorId>,
    // gemma4 E2B per-layer input embedding: inp_gate, proj, post_norm.
    pub(super) pl_inp_gate: Option<TensorId>,
    pub(super) pl_proj: Option<TensorId>,
    pub(super) pl_post_norm: Option<TensorId>,
}

/// Session-stable derivations that are pure in `(backend caps, gguf, config, env)` and therefore
/// identical on every (warm) call for a given session — computed ONCE at cold init and reused
/// (via `Arc`) on warm calls and forks instead of re-running the per-layer tensor scans / real
/// `load_tensor_dequant`s every request. See `runner::session_init::session_stable`.
pub(crate) struct SessionStable {
    /// Per-layer presence of an explicit V projection (gemma4 full-attention layers omit it).
    pub(super) has_wv: Vec<bool>,
    /// Per-layer: whether the layer's `attn_k` / `attn_k_norm` is loaded. Always on a layer that
    /// computes its own K/V (a file missing one is refused by name); on a gemma4 KV-sharing
    /// layer only when the file ships it, since llama.cpp treats both as optional there and the
    /// graph never reads them.
    pub(super) has_wk: Vec<bool>,
    pub(super) has_k_norm: Vec<bool>,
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
    /// Combined QKV upload decision.
    pub(super) fuse_qkv: bool,
    /// Whether the MoE expert banks all have a dp4a-mmq kernel (batched-prefill eligibility).
    pub(super) moe_batched_ok: bool,
}

/// Persistent per-session seam state: the uploaded weights, the KV cache (sized to `max_ctx`
/// once), the per-step IO buffers, and the token ids currently MATERIALIZED in the cache. A caller
/// holding one across `generate_dense_backend` calls gets KV reuse: each turn prefills only the
/// token suffix that differs from `cached` (the common-prefix diff), so a growing conversation
/// stops re-prefilling its whole history. Pass `None` for a one-shot call.
pub(crate) struct SeamKv {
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
    #[cfg(test)]
    pub(super) kv_committed: Option<u64>,
    /// `DeviceMemory::alloc_room` once the weights were resident, the re-clamp ran and the
    /// backend had given back what it holds (`DeviceMemory::release_reclaimable`, where the cache
    /// can spill): the room the KV placement allocates from. With `reclaimable_after_weights` added
    /// (`room + reclaimable`) it is the first reading of `kv_committed`. `None` as for
    /// `kv_committed`. Kept for the tests that price the spill from it. The tests that compare the
    /// fit with what the load took read `room_after_load`, taken before the release.
    #[cfg(test)]
    pub(super) room_after_weights: Option<u64>,
    /// `DeviceMemory::reclaimable` beside `room_after_weights`, so after the release: what the
    /// backend still holds that the placement may give back, zero where the release returned it
    /// all. `None` as for `room_after_weights`.
    #[cfg(test)]
    pub(super) reclaimable_after_weights: Option<u64>,
    /// The bytes of the weight-upload staging ring alive on this slot's device after the cold
    /// init's last weight upload, and when its re-clamp read the room
    /// (`infr_vulkan::staging_ring_bytes`). `None` off single-device Vulkan, and on a fork. Kept
    /// for the test that the fit reads the room with the ring already freed.
    #[cfg(test)]
    pub(super) staging_ring: Option<(u64, u64)>,
    /// `DeviceMemory::alloc_room` where the load ended, BEFORE the re-clamp (whose spill rung
    /// releases) and the runner's release that precede `room_after_weights`, with
    /// `reclaimable_after_load` beside it. The end of the load's span: a difference from the room
    /// read when the session opened (plus what it held then) has no release in it. `None` as for
    /// `kv_committed`.
    #[cfg(test)]
    pub(super) room_after_load: Option<u64>,
    /// `DeviceMemory::reclaimable` beside `room_after_load`, before the release.
    #[cfg(test)]
    pub(super) reclaimable_after_load: Option<u64>,
    /// Each heap's `(size, device-local, heapBudget, heapUsage)` where the load ended, before the
    /// re-clamp and the release (`infr_vulkan::heap_readings_of`): the end of the span whose usage
    /// delta from the readings at the open is what the load committed, which the load check and
    /// the weight overhead probe assert on. `None` off single-device Vulkan, and on a fork.
    #[cfg(test)]
    pub(super) heaps_after_load: Option<Vec<(u64, bool, u64, u64)>>,
    /// The same readings after the release, beside `room_after_weights`: the start of the KV
    /// span. `None` as for `heaps_after_load`.
    #[cfg(test)]
    pub(super) heaps_before_kv: Option<Vec<(u64, bool, u64, u64)>>,
    /// The same readings once the KV buffers are allocated, so the usage delta from
    /// `heaps_before_kv` is what this process's KV allocation committed, whatever other
    /// processes do to the device's budget meanwhile (on a unified-memory device the budget is
    /// system-wide, and `kv_committed` moves with it). Read through the first K buffer, so `None`
    /// where there is none or the backend is not single-device Vulkan, and on a fork.
    #[cfg(test)]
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
    /// Phase-A perf: DiffusionGemma canvas-denoise plan + staging buffers, `None` for every
    /// non-diffusion-gemma caller (never populated). Reset to `None` whenever the (cc, p) key
    /// changes (see `DenoiseCache`).
    pub(super) denoise_cache: Option<DenoiseCache>,
    /// Phase-A perf: DiffusionGemma self-conditioning MLP weights, dequantized lazily on the first
    /// denoise call with self-conditioning ON. `Arc` so `fork()` shares it with forked conversation
    /// slots for free (a pure function of the model, not per-conversation state).
    pub(super) self_cond_w: Option<std::sync::Arc<SelfCondWeights>>,
    /// Phase-B/D perf: the in-graph SC soft-embedding weight (`token_embd` dequantized + transposed
    /// to f16 `[n_embd, n_vocab]`, ~1.4 GB — see the reference's `dg_ensure_sc_embT` and
    /// `build_sc_embt`), built lazily on the FIRST Vulkan/Metal denoise call with SC on. `None` for
    /// CPU (it never sets it) and for every non-diffusion-gemma caller. `Arc` so `fork()`
    /// shares it with forked conversation slots for free — mirrors `self_cond_w`.
    pub(super) sc_embt: Option<std::sync::Arc<dyn Buffer>>,
    /// Perf (Vulkan only — see docs/models/diffusion-gemma.md's Phase-B "sc round-trip" elimination):
    /// ping-pong pair of persistent `[cc*vocab]` device buffers backing the denoise loop's canvas
    /// logits, so the previous step's raw output is already GPU-resident for this step's
    /// self-conditioning softmax input — no host download+reupload. Kept across `denoise_cache`
    /// rebuilds (block boundaries, the sc off→on plan-shape transition) and reallocated only when
    /// the canvas length changes (`sc::ensure_sc_ping`). `None` until the first Vulkan
    /// denoise call; stays `None` forever on Metal/CPU (they keep the original per-plan-owned
    /// `DenoiseCache::logits_buf`/`sc_logits_buf`).
    pub(super) sc_ping: Option<[Box<dyn Buffer>; 2]>,
    /// Which `sc_ping` slot the NEXT denoise call's LM-head output lands in (flips every call —
    /// the OTHER slot holds the value to read as that call's self-conditioning input, already
    /// GPU-resident from the call that wrote it).
    pub(super) sc_ping_write: usize,
    /// The entropy-bound sampler's plan, built by the first denoise call that asks for the reduced
    /// outcome and rebuilt only when the canvas length changes. `None` forever on Metal/CPU.
    pub(super) eb_plan: Option<super::sc::EbPlan>,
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
    /// Plan 14 Q's safe-point MoE promotion state, `None` when the policy is disarmed (unified
    /// memory, no live budget, an explicit `paging.cache`) or no expert layer is paged. Built at
    /// the session's cold init; a fork copies it, because promotion is a property of the shared
    /// backend the slots run on.
    pub(super) moe_promotion: Option<super::MoePromotion>,
}

/// The device-resident recurrent-state snapshot backing [`snapshot_delta`] — a copy of both state
/// buffers of every recurrent layer (`Config::is_recurrent_layer`: qwen35 DeltaNet, LFM short
/// convolution; parallel to `layers`), plus the cached-token length the snapshot corresponds to.
/// Allocated once (lazily) and reused every cycle. Its size is the live recurrent state's
/// (`Config::recurrent_state_elems`).
pub(super) struct MtpDeltaCkpt {
    kbufs: Vec<Box<dyn Buffer>>,
    vbufs: Vec<Box<dyn Buffer>>,
    /// The layer indices (into `SeamKv::kbufs`/`vbufs`) that are recurrent.
    layers: Vec<usize>,
    cached_len: usize,
    /// False once the slot's tokens no longer start with the ones the snapshot consumed (a reset
    /// or a zeroed state): restoring it then would resume from a prefix that is not there.
    valid: bool,
}

/// Snapshot the recurrent state in `kbufs`/`vbufs` into `ckpt` (allocated on first use, through
/// the same `KvCache` allocation as the state itself), recording that it has consumed
/// `cached_len` tokens: one `Backend::copy_buffer` per state buffer. A no-op on a model with no
/// recurrent layers.
pub(super) fn snapshot_delta(
    be: &dyn Backend,
    cfg: &Config,
    kbufs: &[Box<dyn Buffer>],
    vbufs: &[Box<dyn Buffer>],
    ckpt: &mut Option<MtpDeltaCkpt>,
    cached_len: usize,
) -> AResult<()> {
    if ckpt.is_none() {
        // The sizes the fit already reserved for the snapshot (`kv_slot_allocs`).
        let sizes: Vec<(usize, (usize, usize))> = (0..cfg.n_layer)
            .filter_map(|l| Some((l, crate::seam::kv_recurrent_alloc_bytes(cfg, l)?)))
            .collect();
        if sizes.is_empty() {
            return Ok(());
        }
        let mut layers = Vec::with_capacity(sizes.len());
        let mut ck_k = Vec::with_capacity(sizes.len());
        let mut ck_v = Vec::with_capacity(sizes.len());
        for (l, (k_bytes, v_bytes)) in sizes {
            layers.push(l);
            ck_k.push(
                be.alloc(k_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            );
            ck_v.push(
                be.alloc(v_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            );
        }
        *ckpt = Some(MtpDeltaCkpt {
            kbufs: ck_k,
            vbufs: ck_v,
            layers,
            cached_len: 0,
            valid: false,
        });
    }
    let ck = ckpt.as_mut().expect("just ensured Some");
    // Invalid until every copy has landed, so a failed copy cannot leave a half-written snapshot
    // that claims to be restorable.
    ck.valid = false;
    for (i, &l) in ck.layers.iter().enumerate() {
        be.copy_buffer(
            kbufs[l].as_ref(),
            ck.kbufs[i].as_ref(),
            kbufs[l].len_bytes(),
        )
        .map_err(|e| anyhow!("{e}"))?;
        be.copy_buffer(
            vbufs[l].as_ref(),
            ck.vbufs[i].as_ref(),
            vbufs[l].len_bytes(),
        )
        .map_err(|e| anyhow!("{e}"))?;
    }
    ck.cached_len = cached_len;
    ck.valid = true;
    Ok(())
}

/// Copy a valid `ckpt` back over the live DeltaNet state and return the token count it consumed,
/// or `None` (nothing copied) when there is no valid snapshot.
pub(super) fn restore_delta(
    be: &dyn Backend,
    kbufs: &[Box<dyn Buffer>],
    vbufs: &[Box<dyn Buffer>],
    ckpt: &Option<MtpDeltaCkpt>,
) -> AResult<Option<usize>> {
    let Some(ck) = ckpt.as_ref().filter(|ck| ck.valid) else {
        return Ok(None);
    };
    for (i, &l) in ck.layers.iter().enumerate() {
        be.copy_buffer(
            ck.kbufs[i].as_ref(),
            kbufs[l].as_ref(),
            ck.kbufs[i].len_bytes(),
        )
        .map_err(|e| anyhow!("{e}"))?;
        be.copy_buffer(
            ck.vbufs[i].as_ref(),
            vbufs[l].as_ref(),
            ck.vbufs[i].len_bytes(),
        )
        .map_err(|e| anyhow!("{e}"))?;
    }
    Ok(Some(ck.cached_len))
}

/// The token count a valid `ckpt` has consumed, or `None` when there is nothing to restore.
pub(super) fn delta_snapshot_len(ckpt: &Option<MtpDeltaCkpt>) -> Option<usize> {
    ckpt.as_ref().filter(|ck| ck.valid).map(|ck| ck.cached_len)
}

/// Mark `ckpt` unusable: the tokens it consumed are no longer the slot's prefix.
pub(super) fn invalidate_delta(ckpt: &mut Option<MtpDeltaCkpt>) {
    if let Some(ck) = ckpt.as_mut() {
        ck.valid = false;
    }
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
                .map(|b| {
                    be.alloc(b.bytes(), BufferUsage::KvCache)
                        .map_err(|e| anyhow!("{e}"))
                })
                .collect()
        })
        .collect()
}

/// The upload-once half of a [`SeamKv`]: weight buffers + their declared (dtype, numel) specs and
/// the rope_freqs constant. Shared across conversation slots via `Arc`.
pub(crate) struct SeamWeights {
    pub(super) wbufs: Vec<Box<dyn Buffer>>,
    pub(super) wspecs: Vec<(DType, usize)>,
    pub(super) rf_buf: Option<(Box<dyn Buffer>, usize)>,
    /// DeepSeek V2+ YaRN per-pair frequency divisors (`yarn_ff`), uploaded once like `rf_buf`.
    pub(super) yff_buf: Option<(Box<dyn Buffer>, usize)>,
    /// Per-layer: whether `ffn_exp_probs_b.weight` was loaded (DeepSeek V3+ router bias).
    pub(super) layer_has_epb: Vec<bool>,
}

/// What a cold init bound for one backend and derived from the model: the weights and the
/// session-stable derivations, without any KV. A caller that keeps its backend across generations
/// hands this back (`runner::generate_dense_backend_bound`), so the next cold init allocates only
/// its KV and IO buffers. Valid only on the backend that bound it, which is why the CPU path keeps
/// the two together in one `crate::seam::CpuResident`.
pub(crate) struct BoundWeights {
    pub(super) weights: std::sync::Arc<SeamWeights>,
    pub(super) stable: std::sync::Arc<SessionStable>,
}

impl BoundWeights {
    /// The bound weights' identity: equal across two generations exactly when the second reused
    /// the first's.
    #[cfg(test)]
    pub(crate) fn weights_ptr(&self) -> *const SeamWeights {
        std::sync::Arc::as_ptr(&self.weights)
    }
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
    #[cfg(target_os = "macos")]
    pub(crate) fn reset_tokens(&mut self) {
        self.cached.clear();
        self.written_end = 0;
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
        invalidate_delta(&mut self.mtp_delta_ckpt);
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
        if let Err(e) = restore_delta(be, &self.kbufs, &self.vbufs, &self.mtp_delta_ckpt) {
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
    pub(crate) fn fork(&self, be: &dyn Backend, cfg: &Config) -> AResult<SeamKv> {
        let e2b = self.ipl_buf.is_some();
        let npl = cfg.n_embd_per_layer.max(1);
        // Before the cache, so the KV placement under `kv.overflow` sees it: the spill reserve
        // holds one row, the cold slot's, and each fork's row is priced beside its cache instead
        // (`seam::extra_slot_logits_rows`).
        let logits = self.logits.fork_row(be, cfg.vocab * 4)?;
        let mut kbufs: Vec<Box<dyn Buffer>> = Vec::new();
        let mut vbufs: Vec<Box<dyn Buffer>> = Vec::new();
        for l in 0..cfg.n_layer {
            // The same bytes the original allocation asked for, from the same function: a
            // recurrent layer's fixed-size state, else this session's rows (ringed when it was
            // ring-sized) of the layer's per-side width.
            let (k_bytes, v_bytes) = crate::seam::kv_layer_alloc_bytes(
                cfg,
                l,
                self.max_ctx,
                self.kv_ring,
                self.ubatch,
                be.kv_row_align(),
                self.k_fmt,
                self.v_fmt,
            );
            kbufs.push(
                be.alloc(k_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            );
            vbufs.push(
                be.alloc(v_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            );
        }
        let cbufs = alloc_dsv4_comp_bufs(be, cfg, self.max_ctx, self.k_fmt)?;
        // A fork is only usable if its buffers have the SAME geometry as the slot it forked from,
        // and the source's own sizes are right here — so check them instead of trusting two call
        // sites to derive the same width. They did not: the MLA row width was missing from this
        // one, which allocated a third of what the kernels index (docs/backlog.md B41).
        for l in 0..cfg.n_layer {
            let comp = |bufs: &[Box<dyn Buffer>]| -> Vec<usize> {
                bufs.iter().map(|b| b.len_bytes()).collect()
            };
            if comp(&cbufs[l]) != comp(&self.cbufs[l]) {
                return Err(anyhow!(
                    "forked KV slot geometry differs from its source at layer {l}: compressed \
                     buffers {:?} vs {:?}",
                    comp(&cbufs[l]),
                    comp(&self.cbufs[l])
                ));
            }
            for (side, forked, src) in [
                ("k", kbufs[l].len_bytes(), self.kbufs[l].len_bytes()),
                ("v", vbufs[l].len_bytes(), self.vbufs[l].len_bytes()),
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
        Ok(SeamKv {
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
            logits,
            max_ctx: self.max_ctx,
            #[cfg(test)]
            kv_committed: None,
            #[cfg(test)]
            room_after_weights: None,
            #[cfg(test)]
            reclaimable_after_weights: None,
            #[cfg(test)]
            staging_ring: None,
            #[cfg(test)]
            room_after_load: None,
            #[cfg(test)]
            reclaimable_after_load: None,
            #[cfg(test)]
            heaps_after_load: None,
            #[cfg(test)]
            heaps_before_kv: None,
            #[cfg(test)]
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
            self_cond_w: self.self_cond_w.clone(),
            sc_embt: self.sc_embt.clone(),
            // `sc_ping`'s buffers are per-slot device state (bound in the forked slot's own
            // graph executions), unlike the model-derived `self_cond_w`/`sc_embt` above — rebuild
            // lazily on this slot's first Vulkan denoise call, exactly like `denoise_cache`.
            sc_ping: None,
            sc_ping_write: 0,
            sc_temp_inv_buf: None,
            eb_plan: None,
            mtp_delta_ckpt: None,
            delta_snapshot_refused: false,
            // Promotion is a property of the shared backend, so a fork carries its source's state.
            moe_promotion: self.moe_promotion.clone(),
        })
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
        src: &SeamKv,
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
        if self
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
            // three times `n_kv * head_dim` wide and has no V side at all, so both widths come
            // from the shared `crate::seam::kv_row_elems` (docs/backlog.md B41).
            // The backend owns its cache layout (Vulkan's Q8_0 is planar — its scales do not sit
            // in a byte prefix), so it does the copy; `rows_l * row` is the side's capacity.
            let (k_row, v_row) = crate::seam::kv_row_elems(cfg, l);
            let rows_l = crate::seam::kv_rows_at(
                cfg,
                l,
                self.max_ctx,
                self.kv_ring,
                self.ubatch,
                be.kv_row_align(),
            );
            be.copy_kv_prefix(
                src.kbufs[l].as_ref(),
                self.kbufs[l].as_ref(),
                self.k_fmt,
                p * k_row,
                rows_l * k_row,
            )
            .map_err(|e| anyhow!("{e}"))?;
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
mod tests {
    use crate::seam::{kv_fmt_bytes, kv_side_bytes};
    use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
    use infr_core::graph::{AttnMask, Graph, Op};
    use infr_core::tensor::{DType, TensorDesc};

    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HEAD_DIM: usize = 64;
    /// One cache row: `N_KV * HEAD_DIM`, a whole 128-element turbo block.
    const ROW: usize = N_KV * HEAD_DIM;
    /// Rows the cache is sized for, and the shared prefix seeded out of it.
    const CAP_ROWS: usize = 8;
    const PREFIX: usize = 3;

    /// Every KV cache format a session can run with.
    const KV_FORMATS: [DType; 12] = [
        DType::F32,
        DType::F16,
        DType::Bf16,
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Iq4Nl,
        DType::Turbo2,
        DType::Turbo3,
        DType::Turbo4,
    ];

    fn values(n: usize, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + salt * 13) % 23) as f32 - 11.0) * 0.1 * (1.0 + salt as f32))
            .collect()
    }

    fn cache(be: &dyn Backend, fmt: DType) -> Box<dyn Buffer> {
        be.alloc(kv_side_bytes(fmt, CAP_ROWS * ROW), BufferUsage::KvCache)
            .expect("alloc KV side")
    }

    /// Write `rows` rows of `src` into `cache` from row 0 with the backend's own `WriteKv`.
    fn write_rows(be: &dyn Backend, fmt: DType, cache: &dyn Buffer, src: &[f32], rows: usize) {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows * ROW], DType::F32));
        let c = g.input(TensorDesc::new(vec![CAP_ROWS * ROW], fmt));
        g.push(Op::WriteKv {
            src: x,
            cache: c,
            rows: rows as u32,
            row_stride: ROW as u32,
            pos: 0,
        });
        let plan = be.compile(&g).expect("compile WriteKv");
        let xb = be
            .alloc(src.len() * 4, BufferUsage::Activations)
            .expect("alloc src");
        be.upload(xb.as_ref(), bytemuck::cast_slice(src))
            .expect("upload src");
        let mut b = Bindings::new();
        b.bind(x, xb.as_ref()).bind(c, cache);
        be.execute(plan.as_ref(), &b).expect("execute WriteKv");
    }

    /// One decode row of attention over the first `PREFIX` rows of `k`/`v`, as the backend
    /// decodes them.
    fn attend(be: &dyn Backend, fmt: DType, k: &dyn Buffer, v: &dyn Buffer) -> Vec<f32> {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![N_HEAD * HEAD_DIM], DType::F32));
        let kc = g.input(TensorDesc::new(vec![CAP_ROWS * ROW], fmt));
        let vc = g.input(TensorDesc::new(vec![CAP_ROWS * ROW], fmt));
        let dst = g.output(TensorDesc::new(vec![N_HEAD * HEAD_DIM], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: PREFIX as u32,
            n_head: N_HEAD as u32,
            n_kv: N_KV as u32,
            head_dim: HEAD_DIM as u32,
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: (PREFIX - 1) as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let plan = be.compile(&g).expect("compile Attention");
        let qb = be
            .alloc(N_HEAD * HEAD_DIM * 4, BufferUsage::Activations)
            .expect("alloc q");
        be.upload(
            qb.as_ref(),
            bytemuck::cast_slice(&values(N_HEAD * HEAD_DIM, 5)),
        )
        .expect("upload q");
        let ob = be
            .alloc(N_HEAD * HEAD_DIM * 4, BufferUsage::Readback)
            .expect("alloc out");
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref())
            .bind(kc, k)
            .bind(vc, v)
            .bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).expect("execute Attention");
        let mut out = vec![0f32; N_HEAD * HEAD_DIM];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .expect("download out");
        out
    }

    /// For every KV format: seed a slot that holds another conversation's rows (different values,
    /// so different block scales) from a source slot's `PREFIX` rows, and check attention over the
    /// prefix reads the same thing from both. Returns the formats that differ.
    fn seeded_prefix_mismatches(be: &dyn Backend) -> Vec<String> {
        let mut bad = Vec::new();
        for fmt in KV_FORMATS {
            let (src_k, src_v, dst_k, dst_v) = (
                cache(be, fmt),
                cache(be, fmt),
                cache(be, fmt),
                cache(be, fmt),
            );
            write_rows(be, fmt, src_k.as_ref(), &values(PREFIX * ROW, 1), PREFIX);
            write_rows(be, fmt, src_v.as_ref(), &values(PREFIX * ROW, 2), PREFIX);
            write_rows(
                be,
                fmt,
                dst_k.as_ref(),
                &values(CAP_ROWS * ROW, 3),
                CAP_ROWS,
            );
            write_rows(
                be,
                fmt,
                dst_v.as_ref(),
                &values(CAP_ROWS * ROW, 4),
                CAP_ROWS,
            );
            let before = attend(be, fmt, dst_k.as_ref(), dst_v.as_ref());
            for (src, dst) in [(&src_k, &dst_k), (&src_v, &dst_v)] {
                be.copy_kv_prefix(
                    src.as_ref(),
                    dst.as_ref(),
                    fmt,
                    PREFIX * ROW,
                    CAP_ROWS * ROW,
                )
                .expect("seed KV side");
            }
            let want = attend(be, fmt, src_k.as_ref(), src_v.as_ref());
            let got = attend(be, fmt, dst_k.as_ref(), dst_v.as_ref());
            assert_ne!(
                want, before,
                "{fmt:?}: the two conversations attend alike, so a missed copy would not show"
            );
            if got != want {
                let err = want
                    .iter()
                    .zip(&got)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                bad.push(format!("{fmt:?} (max abs diff {err})"));
            }
        }
        bad
    }

    /// The CPU cache stores every format in element order, so a seed moves the byte prefix
    /// [`kv_fmt_bytes`] covers and not one byte more.
    #[test]
    fn cpu_kv_seed_copies_only_the_byte_prefix() {
        let be = infr_cpu::CpuBackend::new();
        for fmt in KV_FORMATS {
            let (src, dst) = (cache(&be, fmt), cache(&be, fmt));
            write_rows(&be, fmt, src.as_ref(), &values(CAP_ROWS * ROW, 1), CAP_ROWS);
            write_rows(&be, fmt, dst.as_ref(), &values(CAP_ROWS * ROW, 2), CAP_ROWS);
            let read = |b: &dyn Buffer| {
                let mut v = vec![0u8; b.len_bytes()];
                be.download(b, &mut v).expect("download KV side");
                v
            };
            let (src_bytes, dst_before) = (read(src.as_ref()), read(dst.as_ref()));
            be.copy_kv_prefix(
                src.as_ref(),
                dst.as_ref(),
                fmt,
                PREFIX * ROW,
                CAP_ROWS * ROW,
            )
            .expect("seed KV side");
            let dst_after = read(dst.as_ref());
            let n = kv_fmt_bytes(fmt, PREFIX * ROW);
            assert_eq!(dst_after[..n], src_bytes[..n], "{fmt:?}: prefix not copied");
            assert_ne!(
                dst_before[n..],
                src_bytes[n..],
                "{fmt:?}: the two caches agree past the prefix, so an over-copy would not show"
            );
            assert_eq!(
                dst_after[n..],
                dst_before[n..],
                "{fmt:?}: the seed copied past the {n}-byte prefix"
            );
        }
    }

    #[test]
    fn seeded_kv_prefix_decodes_like_its_source_cpu() {
        let bad = seeded_prefix_mismatches(&infr_cpu::CpuBackend::new());
        assert!(
            bad.is_empty(),
            "seeded prefix differs from the source: {bad:?}"
        );
    }

    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn seeded_kv_prefix_decodes_like_its_source_vulkan() {
        let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
            return;
        };
        eprintln!("vulkan device: {}", vk.capabilities().name);
        let bad = seeded_prefix_mismatches(&vk);
        assert!(
            bad.is_empty(),
            "seeded prefix differs from the source: {bad:?}"
        );
    }

    /// Delegating `CpuBackend` wrapper that fails `copy_kv_prefix` on the Nth call (1-based),
    /// simulating a mid-layer GPU copy failure after earlier layers were already overwritten.
    struct FailingKvCopyBackend {
        inner: infr_cpu::CpuBackend,
        fail_on_call: usize,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl FailingKvCopyBackend {
        fn new(fail_on_call: usize) -> Self {
            Self {
                inner: infr_cpu::CpuBackend::new(),
                fail_on_call,
                calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    impl Backend for FailingKvCopyBackend {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn capabilities(&self) -> infr_core::backend::Capabilities {
            self.inner.capabilities()
        }
        fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
            None
        }
        fn alloc(&self, bytes: usize, usage: BufferUsage) -> infr_core::Result<Box<dyn Buffer>> {
            self.inner.alloc(bytes, usage)
        }
        fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
            self.inner.upload(dst, src)
        }
        fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
            self.inner.download(src, dst)
        }
        fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn infr_core::backend::Plan>> {
            self.inner.compile(graph)
        }
        fn execute(
            &self,
            plan: &dyn infr_core::backend::Plan,
            bindings: &Bindings,
        ) -> infr_core::Result<()> {
            self.inner.execute(plan, bindings)
        }
        fn sync(&self) -> infr_core::Result<()> {
            self.inner.sync()
        }
        fn copy_kv_prefix(
            &self,
            src: &dyn Buffer,
            dst: &dyn Buffer,
            dtype: DType,
            elems: usize,
            cap: usize,
        ) -> infr_core::Result<()> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            if n == self.fail_on_call {
                return Err(infr_core::Error::backend(format!(
                    "injected copy_kv_prefix failure on call {n}"
                )));
            }
            self.inner.copy_kv_prefix(src, dst, dtype, elems, cap)
        }
    }

    /// Build a minimal 2-layer synthetic llama GGUF + loaded `(Gguf, Config)` for `SeamKv` tests.
    fn two_layer_llama(
        tag: &str,
    ) -> (infr_testkit::gguf::TempGguf, infr_gguf::Gguf, crate::Config) {
        use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
        const NE: usize = 64;
        const NFF: usize = 128;
        const N_HEAD: usize = 2;
        const N_KV: usize = 2;
        const HD: usize = NE / N_HEAD;
        const VOCAB: usize = 32;
        let k = |key: &str| format!("llama.{key}");
        let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
        let mut tensors = vec![
            TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(1.0)),
            TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        ];
        for l in 0..2 {
            tensors.extend([
                TensorSpec::new(format!("blk.{l}.attn_norm.weight"), vec![NE], Fill::Gain),
                TensorSpec::new(format!("blk.{l}.ffn_norm.weight"), vec![NE], Fill::Gain),
                TensorSpec::new(
                    format!("blk.{l}.attn_q.weight"),
                    vec![NE, N_HEAD * HD],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new(
                    format!("blk.{l}.attn_k.weight"),
                    vec![NE, N_KV * HD],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new(
                    format!("blk.{l}.attn_v.weight"),
                    vec![NE, N_KV * HD],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new(
                    format!("blk.{l}.attn_output.weight"),
                    vec![N_HEAD * HD, NE],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new(
                    format!("blk.{l}.ffn_gate.weight"),
                    vec![NE, NFF],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new(
                    format!("blk.{l}.ffn_up.weight"),
                    vec![NE, NFF],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new(
                    format!("blk.{l}.ffn_down.weight"),
                    vec![NFF, NE],
                    Fill::Rand(0.3),
                ),
            ]);
        }
        let model = SyntheticModel {
            meta: vec![
                (
                    "general.architecture".to_string(),
                    Meta::Str("llama".to_string()),
                ),
                u("block_count", 2),
                u("context_length", 64),
                u("embedding_length", NE),
                u("feed_forward_length", NFF),
                u("attention.head_count", N_HEAD),
                u("attention.head_count_kv", N_KV),
                u("rope.dimension_count", HD),
                (k("rope.freq_base"), Meta::F32(1.0e4)),
                (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
            ],
            tensors,
        };
        let tmp = TempGguf::write(tag, &model);
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic gguf");
        let cfg = crate::Config::from_gguf(&g).expect("parse synthetic cfg");
        (tmp, g, cfg)
    }

    /// If `SeamKv::seed_from` fails after copying layer 0 (e.g. on layer 1), layer 0's KV rows
    /// have already been overwritten, so `dst` must be left cleanly empty (`cached.is_empty()` and
    /// `written_end == 0`) rather than advertising its old pre-seed tokens on fallback.
    #[test]
    fn seed_from_clears_dst_state_on_mid_layer_copy_error() {
        let (_tmp, g, cfg) = two_layer_llama("seed-from-mid-layer-err");
        // Fail on the 3rd `copy_kv_prefix` call: layer 0 K (call 1) + layer 0 V (call 2) succeed,
        // then layer 1 K (call 3) fails after layer 0 was overwritten.
        let be = FailingKvCopyBackend::new(3);
        let ec = crate::EngineConfig::default();
        let embd = std::sync::OnceLock::new();
        let mut src_slot = None;
        crate::seam::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be.inner),
            &g,
            &cfg,
            &ec,
            crate::seam::TokenEmbd::new(&embd, &g, &cfg),
            None,
            &[1, 2, 3, 4],
            1,
            |_| {},
            &mut src_slot,
            32,
            crate::seam::ForwardJob::default(),
        )
        .expect("populate src slot");
        let src = src_slot.expect("src initialized");
        assert!(src.cached.len() >= 3);

        let mut dst = src.fork(&be, &cfg).expect("fork dst slot");
        dst.cached = vec![9, 10, 11, 12];
        dst.written_end = 4;

        let err = dst
            .seed_from(&be, &cfg, &src, 3)
            .expect_err("layer 1 copy must fail");
        assert!(
            format!("{err:#}").contains("injected copy_kv_prefix failure on call 3"),
            "{err:#}"
        );
        assert_eq!(
            be.calls.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "layer 0 K+V must have run before layer 1 K failed"
        );
        assert!(
            dst.cached.is_empty(),
            "dst.cached must be empty after mid-layer seed failure, got {:?}",
            dst.cached
        );
        assert_eq!(
            dst.written_end, 0,
            "dst.written_end must be 0 after mid-layer seed failure"
        );
    }
}
