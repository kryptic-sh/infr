//! Per-layer weight handles, and the uploaded weights they index ([`SeamWeights`]).
use infr_core::backend::Buffer;
use infr_core::tensor::{DType, TensorId};
use std::collections::HashMap;

pub(super) use super::recurrent_ckpt::{
    MtpDeltaCkpt, delta_snapshot_len, invalidate_delta, restore_delta, snapshot_delta,
};
pub(super) use super::session_state::alloc_dsv4_comp_bufs;
pub use super::session_state::{SeamKv, SessionStable};

/// FFN weight handles: a dense gated FFN, an ungated ReLU² FFN, a routed-expert bank (router +
/// stacked per-expert weights), diffusion-gemma's dual FFN, or absent (mixer-only layer).
pub(super) enum FfnW {
    None,
    Dense {
        wgate: TensorId,
        wup: TensorId,
        wdown: TensorId,
        gate_b: Option<TensorId>,
        up_b: Option<TensorId>,
        down_b: Option<TensorId>,
    },
    /// Combined gate+up weight `[2*nff, ne]` (one GEMV/GEMM + `GatedActFused`); see `fuse_gu`.
    DenseFused {
        wgu: TensorId,
        wdown: TensorId,
        gu_b: Option<TensorId>,
        down_b: Option<TensorId>,
    },
    /// Ungated ReLU² FFN (`nemotron_h`): `ffn_up` (+ optional bias) -> `Op::ReluSquared` ->
    /// `ffn_down` (+ optional bias).
    DenseReluSquared {
        wup: TensorId,
        wdown: TensorId,
        up_b: Option<TensorId>,
        down_b: Option<TensorId>,
    },
    /// Ungated xIELU FFN (`apertus`): `ffn_up` -> `Op::Xielu` -> `ffn_down`.
    DenseXielu {
        wup: TensorId,
        wdown: TensorId,
    },
    /// Ungated GELU FFN (`nomic-bert-moe` dense layers): `ffn_up` (+ optional bias) -> `Op::Gelu`
    /// -> `ffn_down` (+ optional bias).
    DenseGelu {
        wup: TensorId,
        wdown: TensorId,
        up_b: Option<TensorId>,
        down_b: Option<TensorId>,
    },
    Moe {
        router: TensorId,
        gate_exps: TensorId,
        up_exps: TensorId,
        /// `gate_exps` and `up_exps` are one handle, the layer's `ffn_gate_up_exps` bank
        /// ([`Config::is_fused_exps_layer`](crate::Config::is_fused_exps_layer)).
        fused_gate_up: bool,
        /// Experts have no `ffn_gate_exps` bank (ungated `Op::ReluSquared`); `gate_exps` aliases
        /// `up_exps` and `Op::MoeFfn::ungated` is true (`nemotron_h_moe`).
        ungated: bool,
        down_exps: TensorId,
        /// Per-expert input-side `.scale` `[n_expert]` (`Op::MoeFfn::in_scale`), when non-1.0.
        in_scale: Option<TensorId>,
        /// Per-expert output-side `.scale` `[n_expert]` (`Op::MoeFfn::down_scale`), when non-1.0.
        down_scale: Option<TensorId>,
        /// Optional latent MoE projections (`nemotron_h_moe`, `kimi-k3`):
        /// `ffn_latent_down` / `ffn_routed_down` `[ne, moe_ne]`, optional `ffn_routed_norm`
        /// `[moe_ne]`, and `ffn_latent_up` / `ffn_routed_up` `[moe_ne, ne]`.
        latent_down: Option<TensorId>,
        latent_norm: Option<TensorId>,
        latent_up: Option<TensorId>,
        /// Shared expert (qwen35moe / llama4 / nemotron_h_moe): `Some` when `Config::shexp_ff > 0`.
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
        /// gpt-oss's router and per-expert biases (`Config::gpt_oss`); `None` on every other arch.
        bias: Option<MoeBiasW>,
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
        /// Optional `ffn_gate_up_exps.scale` `[n_expert]` when non-1.0.
        in_scale: Option<TensorId>,
        /// `post_ffw_norm_2`: MoE branch output norm (before summing with the dense branch).
        m_post_norm: TensorId,
    },
}

/// gpt-oss's MoE biases, each a required tensor (`Op::MoeFfn`'s `router_b`, `gate_exps_b`,
/// `up_exps_b` and `down_exps_b`).
#[derive(Clone, Copy)]
pub(super) struct MoeBiasW {
    pub(super) router: TensorId,
    pub(super) gate: TensorId,
    pub(super) up: TensorId,
    pub(super) down: TensorId,
}

/// qwen35moe (Qwen3.6 MoE) Qwen2-MoE-style shared-expert weights (see `FfnW::Moe`'s `shexp`
/// field): a dense SwiGLU FFN run on the same input as the routed bank, gated by a per-token
/// sigmoid on `gate_inp`'s (scalar) output. `Copy` (all `TensorId` fields) so `FfnW::Moe` stays
/// matchable-by-value through a `&LayerW`, exactly like every other all-`TensorId` `FfnW` variant.
#[derive(Clone, Copy)]
pub(super) enum MoeSharedW {
    /// Combined gate+up weight `[2*sff, ne]` (one GEMV/GEMM + `GatedActFused`); see
    /// `shexp_wgu_decision`.
    Fused {
        /// `ffn_gate_inp_shexp.weight` `[ne]`: projects the FFN input to ONE raw (pre-sigmoid) gate
        /// logit per token (`Op::Linear` with `out_f=1`). `Some` for the sigmoid-gated qwen35moe
        /// shared expert; `None` for llama4 (its shared expert is summed in plain — no gate tensor).
        gate_inp: Option<TensorId>,
        wgu: TensorId,
        wdown: TensorId,
    },
    /// Separate gate and up weights (the split form a backend without `combined_gu` uses).
    Split {
        gate_inp: Option<TensorId>,
        wgate: TensorId,
        wup: TensorId,
        wdown: TensorId,
    },
    /// Ungated shared expert (`nemotron_h_moe`): `wup` -> `Op::ReluSquared` -> `wdown`, summed
    /// directly onto the routed output.
    Ungated { wup: TensorId, wdown: TensorId },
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
    pub(super) q_norm_b: Option<TensorId>,
    pub(super) k_norm: Option<TensorId>,
    pub(super) k_norm_b: Option<TensorId>,
    pub(super) wo: TensorId,
    /// LFM3's / step35's `attn_gate.weight` `[n_embd, n_head]`: one sigmoid gate logit per head,
    /// projected from the attention input and applied to that head's output before `wo`
    /// (`Op::HeadGate`). `None` on other archs (or a step35 layer without `attn_gate`).
    pub(super) head_gate: Option<TensorId>,
    /// MiniCPM5-MoE / AFMoE `attn_gate.weight` `[n_embd, n_head * head_dim]`: elementwise
    /// sigmoid output gate projected from `attn_norm(hidden)` and multiplied into the attention
    /// output before `wo` (`Op::GatedAct(Sigmoid)`). `None` on other archs.
    pub(super) wqkv_gate: Option<TensorId>,
    /// gpt-oss's or mistral3's `attn_output.bias` `[n_embd]`, added after `wo`; `None` on every
    /// other arch or a file without one.
    pub(super) out_bias: Option<TensorId>,
    /// gpt-oss's `attn_sinks.weight` `[n_head]` (`Op::Attention::sinks`); `None` on every other
    /// arch.
    pub(super) sinks: Option<TensorId>,
    /// `qwen4exp` QSA lightning indexer weights on full-attention layers; `None` on every other
    /// arch.
    pub(super) qsa: Option<QsaIndexerW>,
}

/// `qwen4exp` QSA lightning indexer weights per full-attention layer.
pub(super) struct QsaIndexerW {
    pub(super) q_proj: TensorId,
    pub(super) k_proj: TensorId,
    pub(super) q_norm: TensorId,
    pub(super) k_norm: TensorId,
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

/// Kimi Delta Attention (KDA) linear-attention mixer weights (`kimi-linear`, `kimi-k3`,
/// `glm5-next`, `bailingmoe3`): optional fused `attn_qkv` (`wk`/`wv` `None`) or split
/// `attn_q`/`k`/`v`, packed f32 Q|K|V conv1d weights, decay projections `f_a` (and optional
/// `f_b`) + `ssm_a` + `dt_bias`, mixing `beta`, output gate `g_a` (and optional `g_b`), per-head
/// `ssm_norm`, and `attn_output`.
pub(super) struct KdaW {
    pub(super) wq: TensorId,
    pub(super) wk: Option<TensorId>,
    pub(super) wv: Option<TensorId>,
    pub(super) conv1d: TensorId,
    pub(super) f_a: TensorId,
    pub(super) f_b: Option<TensorId>,
    pub(super) beta: TensorId,
    pub(super) ssm_a: TensorId,
    pub(super) dt_bias: TensorId,
    pub(super) g_a: TensorId,
    pub(super) g_b: Option<TensorId>,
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
    /// Q low-rank input projection `[n_embd, q_lora_rank]` (absent in lite / mistral-large4).
    pub(super) wq_a: Option<TensorId>,
    /// RMSNorm on the q_lora_rank-dimensional intermediate, between wq_a and wq_b.
    pub(super) q_a_norm: Option<TensorId>,
    /// Q low-rank output `[q_lora_rank, n_head * head_k_mla]` (`wq` for lite / mistral-large4).
    pub(super) wq_b: TensorId,
    /// Combined KV compression + rope projection `[n_embd, kv_lora_rank + n_rot_l]` (`None` on
    /// `mistral-large4` layers whose `kv_source_map[l] != l`).
    pub(super) wkv_a_mqa: Option<TensorId>,
    /// RMSNorm on the KV latent (`kv_lora_rank`-wide) AFTER the split from k_pe (`None` when
    /// `wkv_a_mqa` is absent).
    pub(super) kv_a_norm: Option<TensorId>,
    /// `dots3note` `attn_k_norm.weight` `[qk_rope_dim]`: RMSNorm applied on the shared rope key
    /// `k_pe` BEFORE RoPE (`None` on every other MLA arch).
    pub(super) k_norm: Option<TensorId>,
    /// Absorption weight, per-head `[qk_nope_dim, kv_lora_rank]` as stored in the GGUF (attn_k_b) — wk_b[h]ᵀ maps q_nope to latent.
    pub(super) wk_b: TensorId,
    /// Output weight, per-head `[kv_lora_rank, v_head_dim]` as stored in the GGUF (attn_v_b) — applied AFTER the KQV product.
    pub(super) wv_b: TensorId,
    /// Output projection `[n_head * v_head_dim, n_embd]`.
    pub(super) wo: TensorId,
    /// `hy_v4` `attn_sinks.weight` `[n_head]`, joining MLA softmax max and denominator.
    pub(super) sinks: Option<TensorId>,
    /// `hy_v4` / `kimi-k3` `attn_gate.weight` `[n_embd, n_head * v_head_dim]`, elementwise sigmoid gate.
    pub(super) wqkv_gate: Option<TensorId>,
    /// `bailingmoe3` `attn_gate.weight` `[n_embd, n_head]`, head-wise sigmoid gate (`Op::HeadGate`).
    pub(super) head_gate: Option<TensorId>,
    /// `mistral-large4`: `attn_ssmax.weight` / `.bias` (`[n_head]`) for `Op::Ssmax` on Q.
    pub(super) attn_ssmax_s: Option<TensorId>,
    pub(super) attn_ssmax_b: Option<TensorId>,
    /// deepseek32's / glm-dsa's / hy_v4's / mistral-large4's lightning indexer. `Some` on full
    /// indexer layers; `None` otherwise.
    pub(super) indexer: Option<IndexerW>,
}

/// DeepSeek V3.2's / GLM-DSA's / Mistral Large 4's per-layer lightning-indexer weights.
pub(super) struct IndexerW {
    /// `mistral-large4`: `indexer.q_norm.weight` / `.bias` (`[n_embd]`) mean-centred LayerNorm
    /// applied to the attention-normed input before `indexer.attn_q_b`.
    pub(super) q_norm: Option<TensorId>,
    pub(super) q_norm_b: Option<TensorId>,
    /// `indexer.k_norm.weight` `[indexer_head_size]` — the gain of a mean-centred LayerNorm
    /// (`Op::LayerNorm`), the only non-RMS norm anywhere in the DeepSeek family.
    pub(super) k_norm: TensorId,
    /// `indexer.k_norm.bias` `[indexer_head_size]` — that LayerNorm's bias (`None` for
    /// `hy_v4_flash`, which uses weight-only RMSNorm on `indexer.k_norm`).
    pub(super) k_norm_b: Option<TensorId>,
    /// `hy_v4_flash` / `glm5-next` pooled indexer projections (`indexer_compressor_*`).
    pub(super) pool_value: Option<TensorId>,
    pub(super) pool_gate: Option<TensorId>,
    pub(super) pool_ape: Option<TensorId>,
    pub(super) pool_norm: Option<TensorId>,
    /// `indexer.proj.weight` `[n_embd, indexer_n_head]` — projects the layer input to ONE weight
    /// per indexer head per token (`w` in the score formula), applied to the attn-normed input.
    pub(super) proj: TensorId,
    /// `indexer.attn_k.weight` `[n_embd, indexer_head_size]` — the single shared indexer KEY head
    /// (MQA: one key row per token, dotted against every indexer query head).
    pub(super) attn_k: TensorId,
    /// `indexer.attn_q_b.weight` `[q_lora_rank, indexer_n_head * indexer_head_size]` (or
    /// `[n_embd, ...]` on `mistral-large4`) — the indexer queries.
    pub(super) attn_q_b: TensorId,
    /// `mistral-large4`: `indexer.ssmax.weight` / `.bias` (`[indexer_n_head]`) for `Op::Ssmax` on
    /// indexer Q before RoPE and ReLU.
    pub(super) ssmax_s: Option<TensorId>,
    pub(super) ssmax_b: Option<TensorId>,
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

/// One `qwen4exp` hyper-connection mixer's weights: per-stream RMSNorm gain (`[n_embd, hc]`),
/// low-rank bottleneck projections (`[hc*n_embd, hc_lr]` and `[hc_lr, hc*n_embd]`), and optional
/// stream-injection projection (`[hc*n_embd, hc]`, `None` at the head).
#[derive(Clone, Copy)]
pub(super) struct Qwen4HcMixW {
    pub(super) norm: TensorId,
    pub(super) down: TensorId,
    pub(super) up: TensorId,
    pub(super) inject: Option<TensorId>,
}

/// `qwen4exp` per-layer n-gram hash embedding module weights (on its single PLE layer).
#[derive(Clone, Copy)]
pub(super) struct Qwen4PleW {
    pub(super) key: TensorId,
    pub(super) value: TensorId,
    pub(super) norm_key: TensorId,
    pub(super) norm_query: TensorId,
    pub(super) norm_conv: TensorId,
    /// Zero-tap-expanded depthwise causal conv1d kernel `[hc*ne, (conv_kernel - 1)*ngram + 1]`
    /// f32 (from `blk.{l}.ple_conv1d.weight`).
    pub(super) conv1d: TensorId,
}

/// DeepSeek V4.1 attention-mixer weights, plus optional KV-compression and indexer-source
/// tensors owned by this layer.
pub(super) struct Dsv41W {
    pub(super) sinks: TensorId,
    pub(super) wq_a: TensorId,
    pub(super) q_a_norm: TensorId,
    pub(super) wq_b: TensorId,
    pub(super) wkv: TensorId,
    pub(super) wkv_norm: TensorId,
    pub(super) wo_a: TensorId,
    pub(super) wo_b: TensorId,
    pub(super) kv_comp: Option<Dsv41KvCompW>,
    pub(super) ix_src: Option<Dsv41IxSrcW>,
}

/// DeepSeek V4.1 KV-source compressor and indexer key weights (`dsv41_kv_src[l] == Some(l)`).
pub(super) struct Dsv41KvCompW {
    pub(super) kv: TensorId,
    pub(super) norm: TensorId,
    pub(super) gate: Option<TensorId>,
    pub(super) ix_k: TensorId,
    pub(super) ix_k_norm: TensorId,
}

/// DeepSeek V4.1 indexer-source query/weight projections (`dsv41_topk_src[l] == Some(l)`).
pub(super) struct Dsv41IxSrcW {
    pub(super) attn_q_b: TensorId,
    pub(super) proj: TensorId,
}

/// DeepSeek V4.1 / `hy_v4_flash` Engram PLE module weights on an Engram layer.
#[derive(Clone, Copy)]
pub(super) struct Dsv41EngramW {
    pub(super) kv: TensorId,
    pub(super) kv_b: Option<TensorId>,
    pub(super) gate: TensorId,
    pub(super) lookup_norm: Option<TensorId>,
    pub(super) pre_gamma: Option<TensorId>,
    pub(super) hc_scale: Option<TensorId>,
}

/// `nemotron_h` / `nemotron_h_moe` / `falcon-h1` / `granitehybrid` / `plamo2` Mamba-2 selective
/// state-space mixer weights.
pub(super) struct Mamba2W {
    pub(super) ssm_in: TensorId,
    pub(super) conv1d: TensorId,
    pub(super) conv1d_b: Option<TensorId>,
    pub(super) ssm_x: Option<TensorId>,
    pub(super) ssm_dt: Option<TensorId>,
    pub(super) dt_bias: TensorId,
    pub(super) ssm_a: TensorId,
    pub(super) ssm_d: TensorId,
    pub(super) ssm_dt_norm: Option<TensorId>,
    pub(super) ssm_b_norm: Option<TensorId>,
    pub(super) ssm_c_norm: Option<TensorId>,
    pub(super) ssm_norm: Option<TensorId>,
    pub(super) out: TensorId,
}

/// Gemma 3n per-layer AltUp + LAUREL weights.
#[derive(Clone, Copy)]
pub(super) struct AltupLaurelW {
    pub(super) correct_coef: TensorId,
    pub(super) correct_scale: TensorId,
    pub(super) predict_coef: TensorId,
    pub(super) router: TensorId,
    pub(super) router_norm: TensorId,
    pub(super) laurel_l: TensorId,
    pub(super) laurel_r: TensorId,
    pub(super) laurel_post_norm: TensorId,
}

/// The layer's token mixer: classic attention, parallel GQA attention + Mamba-2 (`falcon-h1`),
/// qwen35 gated-DeltaNet, KDA recurrent attention, Mamba-2 SSM, LFM short convolution, DeepSeek
/// MLA, DeepSeek V4, DeepSeek V4.1, or absent (FFN-only layer on `nemotron_h`).
pub(super) enum MixerW {
    None,
    Attn(AttnW),
    AttnMamba2(AttnW, Mamba2W),
    DeltaNet(DeltaW),
    Kda(KdaW),
    Mamba2(Mamba2W),
    ShortConv(ShortConvW),
    Mla(MlaW),
    Dsv4(Dsv4W),
    Dsv41(Dsv41W),
}

/// Per-layer weight handles captured while building one decode graph (sandwich norms optional).
/// The order they're declared in MUST match the upload order so `weights[i]` binds to `wbufs[i]`.
pub(super) struct LayerW {
    pub(super) attn_norm: Option<TensorId>, // the mixer INPUT norm (`None` on qwen4exp)
    pub(super) attn_norm_b: Option<TensorId>,
    pub(super) attn_res_score: Option<TensorId>,
    pub(super) ffn_res_score: Option<TensorId>,
    pub(super) mixer: MixerW,
    /// DeepSeek V4 / Hy4 / GLM5-Next per-layer hyper-connection triples. `Some` for
    /// `MixerW::Dsv4`, `hy_v4`, and `glm5_next`; `None` for every other arch. They are NOT mixer
    /// weights — one of them wraps the FFN sublayer — which is why they sit on `LayerW` beside
    /// the norms.
    pub(super) hc: Option<LayerHcW>,
    /// `qwen4exp`'s two per-layer hyper-connection mixers (`(attn, ffn)`). `Some` only on
    /// `qwen4exp`, replacing `attn_norm` and `ffn_norm`.
    pub(super) q4_hc: Option<(Qwen4HcMixW, Qwen4HcMixW)>,
    /// `qwen4exp` per-layer n-gram hash embedding module weights (on the configured PLE layer).
    pub(super) q4_ple: Option<Qwen4PleW>,
    /// `deepseek41` Engram PLE module weights (on layers listed in `ple.layers`).
    pub(super) dsv41_engram: Option<Dsv41EngramW>,
    /// bitnet (BitNet b1.58) SubLN: RMSNorm on the concatenated-heads attention output BEFORE the
    /// o-projection (`AttnW::wo`). `Some` only when `Config::sub_norm` (bitnet); `None` elsewhere.
    pub(super) attn_sub_norm: Option<TensorId>,
    pub(super) post_attn: Option<TensorId>,
    pub(super) post_attn_b: Option<TensorId>,
    pub(super) post_attn_2: Option<TensorId>,
    pub(super) post_attn_2_b: Option<TensorId>,
    pub(super) ffn_norm: Option<TensorId>,
    pub(super) ffn_norm_b: Option<TensorId>,
    pub(super) ffn: FfnW,
    /// bitnet SubLN: RMSNorm on the FFN intermediate (`[n_ff]`) BEFORE `ffn_down`. `Some` only for
    /// bitnet; `None` elsewhere.
    pub(super) ffn_sub_norm: Option<TensorId>,
    pub(super) post_ffw: Option<TensorId>,
    pub(super) post_ffw_b: Option<TensorId>,
    /// EAGLE-3 per-layer `attn_norm_2.weight` (`[n_embd]`) normalized over `inp_g`.
    pub(super) attn_norm_2: Option<TensorId>,
    // gemma4 E2B per-layer input embedding: inp_gate, proj, post_norm.
    pub(super) pl_inp_gate: Option<TensorId>,
    pub(super) pl_proj: Option<TensorId>,
    pub(super) pl_post_norm: Option<TensorId>,
    /// Gemma 3n AltUp + LAUREL per-layer weights.
    pub(super) gemma3n: Option<AltupLaurelW>,
}

/// Where each layer's weight specs and the native EXL3 rotation sign vectors sit in a model's
/// weight list, so a graph holding one layer span can declare only the slots it owns.
#[derive(Clone, Debug, Default)]
pub struct WeightLayout {
    /// Per-layer range of the uploaded weights, in layer order.
    pub(super) layers: Vec<std::ops::Range<usize>>,
    /// First weight-list slot of the native EXL3 rotation sign vectors (after every weight).
    pub(super) exl3_sign_start: usize,
    /// Weight-list slot of each native EXL3 weight, in sign-vector order.
    pub(super) exl3_weights: Vec<usize>,
    /// `gemma-embedding`: weight-list slot of optional `dense_2.weight`.
    pub(super) dense_2: Option<usize>,
    /// `gemma-embedding`: weight-list slot of optional `dense_3.weight`.
    pub(super) dense_3: Option<usize>,
    /// Scalar `.scale` tensors (`weight_slot -> s` for `s != 1.0`).
    pub(super) weight_scales: HashMap<usize, f32>,
    /// Per-layer: whether `Op::MoeFfn::in_scale` was uploaded.
    pub(super) layer_has_in_scale: Vec<bool>,
    /// Per-layer: whether `Op::MoeFfn::down_scale` was uploaded (non-dual-MoE `ffn_down_exps.scale`).
    pub(super) layer_has_down_scale: Vec<bool>,
    /// Weight-list slot of `token_embd.weight` when the upload holds it on the device (the tied
    /// LM head's slot, or the untied `gpu_embed` table's): the resident table DiffusionGemma's
    /// device session start reads (see `sc::device_session_start`). `None` when the table stays
    /// host-only.
    pub(super) token_embd: Option<usize>,
}

/// The upload-once half of a [`SeamKv`]: weight buffers + their declared (dtype, numel) specs and
/// the rope_freqs constant. Shared across conversation slots via `Arc`.
pub struct SeamWeights {
    pub(super) wbufs: Vec<Box<dyn Buffer>>,
    pub(super) wspecs: Vec<(DType, usize)>,
    pub(super) rf_buf: Option<(Box<dyn Buffer>, usize)>,
    /// DeepSeek V2+ YaRN per-pair frequency divisors (`yarn_ff`), uploaded once like `rf_buf`.
    pub(super) yff_buf: Option<(Box<dyn Buffer>, usize)>,
    /// Per-layer: whether `ffn_exp_probs_b.weight` was loaded (DeepSeek V3+ router bias).
    pub(super) layer_has_epb: Vec<bool>,
    /// Where each layer's weights and the EXL3 signs live in `wspecs`.
    pub(super) layout: WeightLayout,
}

/// What a cold init bound for one backend and derived from the model: the weights and the
/// session-stable derivations, without any KV. A caller that keeps its backend across generations
/// hands this back (`runner::generate_dense_backend_bound`), so the next cold init allocates only
/// its KV and IO buffers. Valid only on the backend that bound it, which is why the CPU path keeps
/// the two together in one `crate::seam::CpuResident`.
pub struct BoundWeights {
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

/// The layer index of a `blk.{l}.…_exps…` tensor name.
pub(super) fn exps_layer(name: &str) -> Option<usize> {
    if !name.contains("_exps") {
        return None;
    }
    name.strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|l| l.parse::<usize>().ok())
}

/// Whether `name` is a stacked expert-bank weight (`ffn_{gate,up,down}_exps` or fused
/// `ffn_gate_up_exps`) — the ONLY tensors Expert Parallelism shards; everything else is replicated.
pub(super) fn is_expert_bank(name: &str) -> bool {
    name.ends_with("ffn_gate_exps.weight")
        || name.ends_with("ffn_up_exps.weight")
        || name.ends_with("ffn_down_exps.weight")
        || name.ends_with("ffn_gate_up_exps.weight")
}
