//! The MTP head's tensors: found, shape-checked and uploaded.

use super::*;

/// One resolved-and-shape-checked tensor: its GGUF metadata (name/shape/dtype/offset), kept around
/// so the head's `wload` can re-derive the bytes from `.name` without this module re-reading the
/// file or holding a second copy of the mmap slice.
pub type MtpTensor = TensorInfo;

/// The qwen35 MTP head's tensors (see the module doc). Every required field here EXISTED in the
/// GGUF and had the expected shape at [`load_mtp_head`] time; the three `Option` fields are the
/// ones the reference allows to fall back to the main model's tensors when absent (`docs/models/mtp.md`'s
/// confirmed dump: the shipped 4B GGUF omits `embed_tokens`/`shared_head_head` — those two fall
/// back — but DOES ship its own `shared_head_norm`).
pub struct MtpHeadWeights {
    /// The GGUF block index of the head layer (`cfg.n_layer`, i.e. immediately after the trunk).
    pub il: usize,
    // ── standard qwen35 full-attention layer tensors (identical shapes to a trunk full-attn
    //    layer at a `(il+1) % full_attn_interval == 0` index — see `Config::is_qwen35_attn_layer`) ──
    pub attn_norm: MtpTensor,
    /// Interleaved q+gate: `[n_embd, head_dim * n_head * 2]` (see `Config::attn_out_gate`).
    pub attn_q: MtpTensor,
    pub attn_k: MtpTensor,
    pub attn_v: MtpTensor,
    pub attn_q_norm: MtpTensor,
    pub attn_k_norm: MtpTensor,
    pub attn_output: MtpTensor,
    pub post_attention_norm: MtpTensor,
    /// Dense SwiGLU (`qwen35`) or the routed-expert bank + shared expert (`qwen35moe`).
    pub ffn: MtpFfnWeights,
    // ── NextN bridge (the tensors that make this an MTP head, not just another trunk layer) ──
    /// `[2*n_embd, n_embd]`: projects `concat(rmsnorm(embed(t)), rmsnorm(h_target))` down to
    /// `n_embd` before the layer's own attention (see `docs/models/mtp.md`'s forward pseudocode).
    pub eh_proj: MtpTensor,
    pub enorm: MtpTensor,
    pub hnorm: MtpTensor,
    /// Falls back to the main model's `token_embd.weight` when absent (the shipped 4B GGUF has no
    /// `nextn.embed_tokens` — see `docs/models/mtp.md`'s confirmed dump).
    pub embed_tokens: Option<MtpTensor>,
    /// Falls back to the main model's (tied) lm_head when absent.
    pub shared_head_head: Option<MtpTensor>,
    /// Falls back to the main model's `output_norm.weight` when absent.
    pub shared_head_norm: Option<MtpTensor>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn find<'a>(g: &'a Gguf, name: &str) -> Option<&'a TensorInfo> {
    g.tensors().iter().find(|t| t.name == name)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn require(g: &Gguf, cfg: &crate::Config, name: &str) -> Result<MtpTensor> {
    let t = find(g, name).ok_or_else(|| anyhow!("MTP head: missing tensor {name}"))?;
    debug_assert!(
        crate::seam::wshape::expected_weight_shape(cfg, name).is_some(),
        "MTP tensor {name} has no wshape rule"
    );
    crate::seam::wshape::check_weight_shape(cfg, name, &t.shape)?;
    Ok(t.clone())
}

/// Like [`require`] but `None` (not an error) when the tensor is simply absent — the reference's
/// fallback tensors (`nextn.embed_tokens`/`shared_head_head`/`shared_head_norm`). A PRESENT tensor
/// with the wrong shape is still an error (a real corruption, not an intentional omission).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn optional(g: &Gguf, cfg: &crate::Config, name: &str) -> Result<Option<MtpTensor>> {
    match find(g, name) {
        Some(t) => {
            debug_assert!(
                crate::seam::wshape::expected_weight_shape(cfg, name).is_some(),
                "MTP tensor {name} has no wshape rule"
            );
            crate::seam::wshape::check_weight_shape(cfg, name, &t.shape)?;
            Ok(Some(t.clone()))
        }
        None => Ok(None),
    }
}

/// A `qwen35moe` MTP head's shared expert: a dense SwiGLU FFN over the SAME post-attention-normed
/// input as the routed bank, summed with it — per-token sigmoid-gated when the file carries
/// `ffn_gate_inp_shexp` (`seam/runner/ffn.rs`'s `emit_moe` shared-expert arm, which this mirrors).
pub struct MtpSharedExpert {
    /// `ffn_gate_inp_shexp [ne]`: the raw gate logit a per-token sigmoid scales the shared output
    /// by (`Op::Linear` with `out_f = 1`). `None` when `Config::shexp_gated` is off — an ungated
    /// sum, which no qwen35moe file is.
    pub gate_inp: Option<MtpTensor>,
    pub gate: MtpTensor,
    pub up: MtpTensor,
    pub down: MtpTensor,
}

/// The MTP head's FFN: the dense SwiGLU a `qwen35` file carries, or the routed-expert bank (plus
/// its optional shared expert) a `qwen35moe` one does.
#[expect(
    clippy::large_enum_variant,
    reason = "one MtpHeadWeights per loaded model, never in a collection: boxing the MoE arm would only add indirection"
)]
pub enum MtpFfnWeights {
    /// `qwen35`: `ffn_gate`/`ffn_up`/`ffn_down`, one SwiGLU FFN.
    Dense {
        gate: MtpTensor,
        up: MtpTensor,
        down: MtpTensor,
    },
    /// `qwen35moe`: the router and the stacked per-expert banks `Op::MoeFfn` routes over.
    Moe {
        /// `ffn_gate_inp [ne, n_expert]`: the router's projection to one logit per expert.
        router: MtpTensor,
        /// `[ne, n_ff_exp, n_expert]`; expert `e` is the `e`-th equal byte slice (`Op::MoeFfn`).
        gate_exps: MtpTensor,
        up_exps: MtpTensor,
        /// `[n_ff_exp, ne, n_expert]`: each expert's down projection.
        down_exps: MtpTensor,
        /// `None` when `Config::shexp_ff == 0`: the file ships no `ffn_*_shexp` tensors.
        shared: Option<MtpSharedExpert>,
    },
}

/// Locate + shape-check the qwen35 MTP head's tensors (see the module doc). Requires
/// `cfg.n_layer_nextn == 1` (the only supported case — `Config::from_gguf` already rejects
/// anything else) and `cfg.qwen35` (a `qwen35moe` file sets it too). A `qwen35moe` head's FFN is
/// its router, its stacked per-expert banks and, when `Config::shexp_ff > 0`, its shared expert;
/// a dense `qwen35` head's is `ffn_gate`/`ffn_up`/`ffn_down`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn load_mtp_head(g: &Gguf, cfg: &crate::Config) -> Result<MtpHeadWeights> {
    if cfg.hy_v4_flash {
        bail!("hy_v4_flash: the MTP block is not supported yet");
    }
    if !cfg.qwen35 || cfg.n_layer_nextn != 1 {
        bail!(
            "load_mtp_head: requires a qwen35 GGUF with nextn_predict_layers==1 (got qwen35={}, \
             n_layer_nextn={})",
            cfg.qwen35,
            cfg.n_layer_nextn,
        );
    }
    // A Bonsai 2 file's latent embedding and folded weights reach the head through a transform
    // this head's graph does not apply.
    if cfg.hadamard.is_some() {
        bail!("load_mtp_head: the MTP head of a prism.hadamard model is not supported");
    }
    let il = cfg.n_layer; // the MTP head sits immediately after the trunk (see Config::n_layer_nextn)
    let p = |s: &str| format!("blk.{il}.{s}");
    let ffn = match cfg.moe {
        None => MtpFfnWeights::Dense {
            gate: require(g, cfg, &p("ffn_gate.weight"))?,
            up: require(g, cfg, &p("ffn_up.weight"))?,
            down: require(g, cfg, &p("ffn_down.weight"))?,
        },
        Some(_) => {
            // A fused `ffn_gate_up_exps` bank and per-expert `.scale` vectors both have trunk
            // paths (`Op::MoeFfn::fused_gate_up`, `seam/runner/weight_order.rs`'s
            // `upload_moe_scales`) this head's `Op::MoeFfn` does not run: refuse them by name
            // rather than read the separate banks beside them and silently drop the rest.
            // `ffn_gate_inp.scale` is the same trap through `apply_weight_scales`, which rewrites
            // `Op::Linear` only — the trunk wraps its router input in an `Op::Scale` instead.
            for name in [
                p("ffn_gate_up_exps.weight"),
                p("ffn_gate_inp.scale"),
                p("ffn_gate_exps.scale"),
                p("ffn_up_exps.scale"),
                p("ffn_down_exps.scale"),
            ] {
                if find(g, &name).is_some() {
                    bail!("load_mtp_head: {name} is not supported by the MTP head");
                }
            }
            MtpFfnWeights::Moe {
                router: require(g, cfg, &p("ffn_gate_inp.weight"))?,
                gate_exps: require(g, cfg, &p("ffn_gate_exps.weight"))?,
                up_exps: require(g, cfg, &p("ffn_up_exps.weight"))?,
                down_exps: require(g, cfg, &p("ffn_down_exps.weight"))?,
                shared: (cfg.shexp_ff > 0)
                    .then(|| -> Result<MtpSharedExpert> {
                        Ok(MtpSharedExpert {
                            gate_inp: cfg
                                .shexp_gated
                                .then(|| require(g, cfg, &p("ffn_gate_inp_shexp.weight")))
                                .transpose()?,
                            gate: require(g, cfg, &p("ffn_gate_shexp.weight"))?,
                            up: require(g, cfg, &p("ffn_up_shexp.weight"))?,
                            down: require(g, cfg, &p("ffn_down_shexp.weight"))?,
                        })
                    })
                    .transpose()?,
            }
        }
    };
    Ok(MtpHeadWeights {
        il,
        attn_norm: require(g, cfg, &p("attn_norm.weight"))?,
        attn_q: require(g, cfg, &p("attn_q.weight"))?,
        attn_k: require(g, cfg, &p("attn_k.weight"))?,
        attn_v: require(g, cfg, &p("attn_v.weight"))?,
        attn_q_norm: require(g, cfg, &p("attn_q_norm.weight"))?,
        attn_k_norm: require(g, cfg, &p("attn_k_norm.weight"))?,
        attn_output: require(g, cfg, &p("attn_output.weight"))?,
        post_attention_norm: require(g, cfg, &p("post_attention_norm.weight"))?,
        ffn,
        eh_proj: require(g, cfg, &p("nextn.eh_proj.weight"))?,
        enorm: require(g, cfg, &p("nextn.enorm.weight"))?,
        hnorm: require(g, cfg, &p("nextn.hnorm.weight"))?,
        embed_tokens: optional(g, cfg, &p("nextn.embed_tokens.weight"))?,
        shared_head_head: optional(g, cfg, &p("nextn.shared_head_head.weight"))?,
        shared_head_norm: optional(g, cfg, &p("nextn.shared_head_norm.weight"))?,
    })
}

/// The number of weight buffers the head's graph binds for `cfg`, in [`upload_mtp_head_bufs`]'s
/// push order — the length that fn returns and [`build_mtp_graph`](super::graph::build_mtp_graph)'s
/// `wspecs`.
pub(super) fn head_weight_count(cfg: &crate::Config) -> usize {
    // The attention layer's norm + projections + post-attention norm ...
    const ATTN_LAYER: usize = 8;
    // ... the NextN bridge's eh_proj/enorm/hnorm ...
    const BRIDGE: usize = 3;
    // ... and the head norm + lm_head pair that ends the push order.
    const HEAD: usize = 2;
    let ffn = match cfg.moe {
        None => 3,
        Some(_) if cfg.shexp_ff == 0 => 4,
        Some(_) => 4 + 3 + usize::from(cfg.shexp_gated),
    };
    ATTN_LAYER + ffn + BRIDGE + HEAD
}

// ─── The head forward + the draft primitives (issue #33 — see `docs/models/mtp.md`) ───────────────────

/// A weight binder in the shape `seam`'s (module-private) `BindWeight` uses: turns a
/// native-dtype GGUF tensor into a backend buffer + the effective dtype it now holds. Named here
/// (rather than inlined at each call site) purely to keep clippy's `type_complexity` lint quiet —
/// see [`upload_mtp_head_bufs`] / [`MtpHeadSession::build`].
pub(super) type BindWeightFn<'a> =
    dyn Fn(&str, crate::seam::WBytes, DType, usize) -> Result<(Box<dyn Buffer>, DType)> + 'a;

/// [`upload_mtp_head_bufs`]'s return shape: the uploaded weight buffers, index-parallel with
/// their (effective dtype, element count) and any non-1.0 scalar `.scale`.
type WBufs = (Vec<Box<dyn Buffer>>, Vec<(DType, usize)>, Vec<Option<f32>>);

/// Resolve a fallback tensor from the MAIN model (the reference's `layer.nextn.X ? layer.nextn.X :
/// model.Y` — `qwen35.cpp`'s `graph_mtp`) when the head's own `nextn.*` tensor is absent.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn main_output_norm(g: &Gguf, cfg: &crate::Config) -> Result<MtpTensor> {
    require(g, cfg, "output_norm.weight")
}

/// The tied/untied lm_head fallback (`qwen35.cpp`'s `graph_mtp`: `layer.nextn.shared_head_head
/// ? ... :
/// model.output`), mirroring `seam`'s own tied-weight rule (`wload(&["output.weight"])`
/// vs the `token_embd.weight` fallback right above it in that file).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn main_lm_head(g: &Gguf, cfg: &crate::Config) -> Result<MtpTensor> {
    if find(g, "output.weight").is_some() {
        require(g, cfg, "output.weight")
    } else {
        require(g, cfg, "token_embd.weight")
    }
}

/// The main model's `token_embd.weight` fallback (`qwen35.cpp`'s `layer.nextn.embed_tokens ? ... :
/// model.tok_embd`) for [`build_embed_chain_buf`]'s device-side table upload, when the head has no
/// own `nextn.embed_tokens` — mirrors [`main_lm_head`]'s fallback shape.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn main_token_embd(g: &Gguf, cfg: &crate::Config) -> Result<MtpTensor> {
    require(g, cfg, "token_embd.weight")
}

/// Resolve the head's OWN embedding table (`nextn.embed_tokens`, dequantized) when the GGUF ships
/// one — `None` when it doesn't (the shipped 4B GGUF: `docs/models/mtp.md`'s confirmed dump).
/// `MtpHeadSession::build` calls this automatically and falls back to the caller-supplied
/// `token_embd` when `None`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn resolve_own_embed_table(g: &Gguf, head: &MtpHeadWeights) -> Result<Option<Vec<f32>>> {
    match &head.embed_tokens {
        Some(t) => Ok(Some(crate::load_tensor_dequant(g, &t.name)?.0)),
        None => Ok(None),
    }
}

/// Upload the head's graph weights (attention-layer set + FFN + NextN bridge; the order MUST match
/// `HeadWeights::declare` in `graph.rs` 1:1) through the caller's `bind_weight` — the
/// SAME binder shape `seam`'s `BindWeight` uses (zero-copy mmap on CPU, padded upload on
/// Vulkan — see `MtpHeadSession::new_cpu`/`new_vulkan`), so the head's tensors land in memory
/// exactly like the trunk's do. Falls back to the main model's `output_norm`/tied lm_head for the
/// two optional NextN tensors that are absent (`docs/models/mtp.md`'s confirmed dump — `shared_head_norm`
/// IS present in the shipped 4B GGUF, so only the lm_head fallback fires there in practice).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn upload_mtp_head_bufs(
    be: &dyn Backend,
    bind_weight: &BindWeightFn,
    g: &Gguf,
    cfg: &crate::Config,
    head: &MtpHeadWeights,
) -> Result<WBufs> {
    let _ = be; // kept for symmetry with the seam's `LoadCtx`; binder itself owns `be`
    let n_weights = head_weight_count(cfg);
    let mut bufs = Vec::with_capacity(n_weights);
    let mut specs = Vec::with_capacity(n_weights);
    let mut scales = Vec::with_capacity(n_weights);
    let mut push = |t: &MtpTensor| -> Result<()> {
        let tb = g.tensor_bytes_arc(&t.name).map_err(|e| anyhow!("{e}"))?;
        let numel: usize = t.shape.iter().product();
        // The GPU norm kernels read f32 weights, so a norm stored f16 or bf16 is widened here as
        // the trunk's `wload` does.
        let (bytes, dtype) = if t.dtype != DType::F32 && crate::seam::is_norm_weight(&t.name) {
            let wide = crate::seam::widen_to_f32_bytes(t.dtype, &tb)?;
            (crate::seam::WBytes::Owned(wide), DType::F32)
        } else {
            (crate::seam::WBytes::Mmap(tb), t.dtype)
        };
        let scale = crate::seam::read_scalar_weight_scale(g, cfg, &t.name)?;
        let (buf, dt) = bind_weight(&t.name, bytes, dtype, numel)?;
        bufs.push(buf);
        specs.push((dt, numel));
        scales.push(scale);
        Ok(())
    };
    push(&head.attn_norm)?;
    push(&head.attn_q)?;
    push(&head.attn_k)?;
    push(&head.attn_v)?;
    push(&head.attn_q_norm)?;
    push(&head.attn_k_norm)?;
    push(&head.attn_output)?;
    push(&head.post_attention_norm)?;
    match &head.ffn {
        MtpFfnWeights::Dense { gate, up, down } => {
            push(gate)?;
            push(up)?;
            push(down)?;
        }
        MtpFfnWeights::Moe {
            router,
            gate_exps,
            up_exps,
            down_exps,
            shared,
        } => {
            push(router)?;
            push(gate_exps)?;
            push(up_exps)?;
            push(down_exps)?;
            if let Some(s) = shared {
                if let Some(gate_inp) = &s.gate_inp {
                    push(gate_inp)?;
                }
                push(&s.gate)?;
                push(&s.up)?;
                push(&s.down)?;
            }
        }
    }
    push(&head.eh_proj)?;
    push(&head.enorm)?;
    push(&head.hnorm)?;
    match &head.shared_head_norm {
        Some(t) => push(t)?,
        None => push(&main_output_norm(g, cfg)?)?,
    }
    match &head.shared_head_head {
        Some(t) => push(t)?,
        None => push(&main_lm_head(g, cfg)?)?,
    }
    Ok((bufs, specs, scales))
}

/// Resolve + conditionally upload the head's embedding table as a device Weight buffer for
/// [`MtpHeadSession::draft_chain`]'s on-device `Op::EmbedGather` chain (issue #33 follow-up).
/// Source tensor: the head's own `nextn.embed_tokens` when the GGUF ships one, else the main
/// model's `token_embd.weight` (mirrors [`resolve_own_embed_table`]'s fallback — the SAME table
/// [`MtpHeadSession::embed_table`]'s host-side dequantized copy comes from). Uploaded through the
/// caller's `bind_weight` (the SAME per-backend binder the other head weights use — zero-copy
/// mmap on CPU, padded upload on Vulkan), so its device layout matches every other resident weight.
///
/// Gated on `Capabilities::embed_gather && Capabilities::argmax_prob` (both must hold for the
/// chained draft loop's `Op::EmbedGather` + `Op::ArgmaxProb` to run on-device), `cfg.n_embd`
/// 32-aligned, and the table's native dtype passing
/// `infr_core::tensor::embed_gather_supported` — the SAME three gates `seam/runner.rs`'s
/// `gpu_embed` flag checks for the trunk's own embed-gather path, reused verbatim here rather than
/// re-deriving a parallel dtype allowlist. Returns `(None, DType::F32)` when any gate fails —
/// `MtpHeadSession::can_draft_chain` reflects the `None` and `draft_chain` refuses to run, falling
/// back to the host-driven [`draft()`] loop (Metal today: `argmax_prob == false`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn build_embed_chain_buf(
    be: &dyn Backend,
    bind_weight: &BindWeightFn,
    g: &Gguf,
    cfg: &crate::Config,
    head: &MtpHeadWeights,
) -> Result<(Option<Box<dyn Buffer>>, DType)> {
    let t = match &head.embed_tokens {
        Some(t) => t.clone(),
        None => main_token_embd(g, cfg)?,
    };
    let caps = be.capabilities();
    // The fused chain feeds each step's device-produced argmax id (`Op::ArgmaxProb`) straight into
    // the next step's device `Op::EmbedGather` — a pure device submit-batching win over the per-step
    // `draft()`. The scalar CPU-reference interpreter can't round-trip that on-device id chain: it
    // stores an argmax id as a BIT-PATTERN f32 (`f32::from_bits`, so the host readback of the id
    // output is byte-correct) but reads `EmbedGather` ids NUMERICALLY (`id as f32`, matching a
    // host-uploaded i32 ids input), so a chained id decodes to garbage. The chain has no perf value
    // on the reference backend anyway (no real submits to batch), so gate it to GPU backends and let
    // CPU take the canonical per-step `draft()` path (which the MTP acceptance oracle wants regardless).
    let gate = caps.name != "cpu-reference"
        && caps.embed_gather
        && caps.argmax_prob
        && cfg.n_embd.is_multiple_of(32)
        && infr_core::tensor::embed_gather_supported(t.dtype);
    if !gate {
        return Ok((None, DType::F32));
    }
    let tb = g.tensor_bytes_arc(&t.name).map_err(|e| anyhow!("{e}"))?;
    let numel: usize = t.shape.iter().product();
    let (buf, dt) = bind_weight(&t.name, crate::seam::WBytes::Mmap(tb), t.dtype, numel)?;
    Ok((Some(buf), dt))
}
