//! The weights that belong to no layer: the head, the embedding tables, the model-wide MLPs and
//! the vectors the loader makes itself.
use super::{Declarer, Ones, SelfCond, Uploader, declare_hc_triple, declare_q4_hc};
use crate::Config;
use crate::seam::weights::{HcTriple, Qwen4HcMixW};
use anyhow::{Result as AResult, anyhow};
use infr_core::WeightSource;
use infr_core::tensor::{DType, TensorDesc, TensorId};
use std::collections::HashMap;

/// Globals: output_norm, lm_head. lm_head = `output.weight`, or (tied) the quantized
/// `token_embd.weight` mapped from the mmap and dequantized per-row by `Op::Linear` — same f32
/// values as the host `token_embd`, but zero-copy. Then DeepSeek V4's hyper-connection HEAD: the
/// model-level triple that collapses the `hc_mult` parallel residual streams back to one vector
/// before `output_norm`. It is model-level, not per-layer (`output_hc_*`, no `blk.` prefix).
pub(super) fn upload_head(up: &mut Uploader<'_>) -> AResult<()> {
    if up.cx.c.kokoro {
        up.wload(&["position_embd.weight"])?;
        up.wload(&["token_embd_norm.weight"])?;
        up.wload(&["token_embd_norm.bias"])?;
        up.wload(&["token_embd_proj.weight"])?;
        up.wload(&["token_embd_proj.bias"])?;
        return Ok(());
    }
    if up.cx.c.is_bert_encoder() {
        up.wload(&["token_embd_norm.weight"])?;
        up.wload(&["token_embd_norm.bias"])?;
        if up.cx.has_type_embd {
            let info = up.info("token_types.weight")?;
            let tb = up
                .cx
                .g
                .tensor_bytes_arc("token_types.weight")
                .map_err(|e| anyhow!("{e}"))?;
            let all = crate::dequant_block(info.dtype, &tb).map_err(|e| anyhow!("{e}"))?;
            let ne = up.cx.c.n_embd;
            up.vector(&all[..ne])?;
        }
        return Ok(());
    }
    if up.cx.c.gemma_embedding {
        up.wload(&["output_norm.weight"])?;
        if up.cx.c.dense_2_feat_out > 0 {
            up.dense_2 = Some(up.wspecs.len());
            up.wload(&["dense_2.weight"])?;
        }
        if up.cx.c.dense_3_feat_in > 0 {
            up.dense_3 = Some(up.wspecs.len());
            up.wload(&["dense_3.weight"])?;
        }
        return Ok(());
    }
    if up.cx.c.llama_embed {
        up.wload(&["output_norm.weight"])?;
        return Ok(());
    }
    if up.cx.c.gemma_embedding2 {
        up.wload(&["output_norm.weight"])?;
        up.wload(&["output.weight"])?;
        return Ok(());
    }
    if up.cx.c.modern_bert {
        up.wload(&["token_embd_norm.weight"])?;
        up.wload(&["output_norm.weight"])?;
        return Ok(());
    }
    if up.cx.c.eagle3 {
        up.wload(&["fc.weight"])?;
        if up.cx.c.norm_before_fc {
            up.wload(&["enc.output_norm.weight"])?;
        }
        up.wload(&["output_norm.weight"])?;
        if up.cx.has_lm_head {
            up.wload(&["output.weight"])?;
        }
        return Ok(());
    }
    if up.cx.c.dflash {
        up.wload(&["fc.weight"])?;
        up.wload(&["enc.output_norm.weight"])?;
        if up.cx.has_tok_norm {
            up.wload(&["token_embd_norm.weight"])?;
        }
        up.wload(&["output_norm.weight"])?;
        if up.cx.has_lm_head {
            up.wload(&["output.weight"])?;
        }
        return Ok(());
    }
    if up.cx.c.gemma4_assistant {
        up.wload(&["output_norm.weight"])?;
        up.wload(&["token_embd.weight"])?;
        up.wload(&["blk.0.nextn.pre_projection.weight"])?;
        up.wload(&["nextn.post_projection.weight"])?;
        return Ok(());
    }
    if up.cx.c.qwen4exp {
        up.wload(&["output_hc_norm.weight"])?;
        up.wload(&["output_hc_down.weight"])?;
        up.wload(&["output_hc_up.weight"])?;
    } else if up.cx.c.lfm2 {
        up.wload(&["token_embd_norm.weight"])?;
    } else {
        up.wload(&["output_norm.weight"])?;
        if up.cx.c.pockettts {
            up.wload(&["output_norm.bias"])?;
        }
    }
    if up.cx.g.tensors().iter().any(|t| t.name == "output.weight") {
        up.wload(&["output.weight"])?;
    } else {
        up.wload(&["token_embd.weight"])?;
    }
    if (up.cx.c.deepseek4 && !up.cx.c.deepseek41) || up.cx.c.is_hy_v4_core() {
        up.wload(&["output_hc_fn.weight"])?;
        up.wload(&["output_hc_base.weight"])?;
        up.wload(&["output_hc_scale.weight"])?;
    }
    if up.cx.c.attn_res_block_size > 0 || up.cx.c.zonos3 {
        up.wload(&["output_res_score.weight"])?;
    }
    Ok(())
}

pub(super) struct HeadDeclared {
    pub(super) w_out_norm: Option<TensorId>,
    pub(super) w_out_norm_b: Option<TensorId>,
    pub(super) w_lm: Option<TensorId>,
    pub(super) pos_embd: Option<TensorId>,
    pub(super) tok_norm: Option<TensorId>,
    pub(super) tok_norm_b: Option<TensorId>,
    pub(super) tok_embd_proj: Option<TensorId>,
    pub(super) tok_embd_proj_b: Option<TensorId>,
    pub(super) tok_type_b: Option<TensorId>,
    pub(super) fc: Option<TensorId>,
    pub(super) enc_output_norm: Option<TensorId>,
    pub(super) nextn_proj_pre: Option<TensorId>,
    pub(super) nextn_proj_post: Option<TensorId>,
    pub(super) hc_head: Option<HcTriple>,
    pub(super) q4_hc_head: Option<Qwen4HcMixW>,
    pub(super) output_res_score: Option<TensorId>,
}

/// Declare model-wide head / prologue norm & type-embedding weights.
pub(super) fn declare_head(d: &mut Declarer<'_>) -> HeadDeclared {
    if d.cx.c.kokoro {
        let pos_embd = Some(d.wpush());
        let tok_norm = Some(d.wpush());
        let tok_norm_b = Some(d.wpush());
        let tok_embd_proj = Some(d.wpush());
        let tok_embd_proj_b = Some(d.wpush());
        return HeadDeclared {
            w_out_norm: None,
            w_out_norm_b: None,
            w_lm: None,
            pos_embd,
            tok_norm,
            tok_norm_b,
            tok_embd_proj,
            tok_embd_proj_b,
            tok_type_b: None,
            fc: None,
            enc_output_norm: None,
            nextn_proj_pre: None,
            nextn_proj_post: None,
            hc_head: None,
            q4_hc_head: None,
            output_res_score: None,
        };
    }
    if d.cx.c.is_bert_encoder() {
        let tok_norm = Some(d.wpush());
        let tok_norm_b = Some(d.wpush());
        let tok_type_b = d.cx.has_type_embd.then(|| d.wpush());
        return HeadDeclared {
            w_out_norm: None,
            w_out_norm_b: None,
            w_lm: None,
            pos_embd: None,
            tok_norm,
            tok_norm_b,
            tok_embd_proj: None,
            tok_embd_proj_b: None,
            tok_type_b,
            fc: None,
            enc_output_norm: None,
            nextn_proj_pre: None,
            nextn_proj_post: None,
            hc_head: None,
            q4_hc_head: None,
            output_res_score: None,
        };
    }
    if d.cx.c.gemma_embedding {
        let w_out_norm = Some(d.wpush());
        if d.cx.c.dense_2_feat_out > 0 {
            let _ = d.wpush();
        }
        if d.cx.c.dense_3_feat_in > 0 {
            let _ = d.wpush();
        }
        return HeadDeclared {
            w_out_norm,
            w_out_norm_b: None,
            w_lm: None,
            pos_embd: None,
            tok_norm: None,
            tok_norm_b: None,
            tok_embd_proj: None,
            tok_embd_proj_b: None,
            tok_type_b: None,
            fc: None,
            enc_output_norm: None,
            nextn_proj_pre: None,
            nextn_proj_post: None,
            hc_head: None,
            q4_hc_head: None,
            output_res_score: None,
        };
    }
    if d.cx.c.llama_embed {
        let w_out_norm = Some(d.wpush());
        return HeadDeclared {
            w_out_norm,
            w_out_norm_b: None,
            w_lm: None,
            pos_embd: None,
            tok_norm: None,
            tok_norm_b: None,
            tok_embd_proj: None,
            tok_embd_proj_b: None,
            tok_type_b: None,
            fc: None,
            enc_output_norm: None,
            nextn_proj_pre: None,
            nextn_proj_post: None,
            hc_head: None,
            q4_hc_head: None,
            output_res_score: None,
        };
    }
    if d.cx.c.gemma_embedding2 {
        let w_out_norm = Some(d.wpush());
        let w_lm = Some(d.wpush());
        return HeadDeclared {
            w_out_norm,
            w_out_norm_b: None,
            w_lm,
            pos_embd: None,
            tok_norm: None,
            tok_norm_b: None,
            tok_embd_proj: None,
            tok_embd_proj_b: None,
            tok_type_b: None,
            fc: None,
            enc_output_norm: None,
            nextn_proj_pre: None,
            nextn_proj_post: None,
            hc_head: None,
            q4_hc_head: None,
            output_res_score: None,
        };
    }
    if d.cx.c.modern_bert {
        let tok_norm = Some(d.wpush());
        let w_out_norm = Some(d.wpush());
        return HeadDeclared {
            w_out_norm,
            w_out_norm_b: None,
            w_lm: None,
            pos_embd: None,
            tok_norm,
            tok_norm_b: None,
            tok_embd_proj: None,
            tok_embd_proj_b: None,
            tok_type_b: None,
            fc: None,
            enc_output_norm: None,
            nextn_proj_pre: None,
            nextn_proj_post: None,
            hc_head: None,
            q4_hc_head: None,
            output_res_score: None,
        };
    }
    if d.cx.c.eagle3 {
        let fc = Some(d.wpush());
        let enc_output_norm = d.cx.c.norm_before_fc.then(|| d.wpush());
        let w_out_norm = Some(d.wpush());
        let w_lm = d.cx.has_lm_head.then(|| d.wpush());
        return HeadDeclared {
            w_out_norm,
            w_out_norm_b: None,
            w_lm,
            pos_embd: None,
            tok_norm: None,
            tok_norm_b: None,
            tok_embd_proj: None,
            tok_embd_proj_b: None,
            tok_type_b: None,
            fc,
            enc_output_norm,
            nextn_proj_pre: None,
            nextn_proj_post: None,
            hc_head: None,
            q4_hc_head: None,
            output_res_score: None,
        };
    }
    if d.cx.c.dflash {
        let fc = Some(d.wpush());
        let enc_output_norm = Some(d.wpush());
        let tok_norm = d.cx.has_tok_norm.then(|| d.wpush());
        let w_out_norm = Some(d.wpush());
        let w_lm = d.cx.has_lm_head.then(|| d.wpush());
        return HeadDeclared {
            w_out_norm,
            w_out_norm_b: None,
            w_lm,
            pos_embd: None,
            tok_norm,
            tok_norm_b: None,
            tok_embd_proj: None,
            tok_embd_proj_b: None,
            tok_type_b: None,
            fc,
            enc_output_norm,
            nextn_proj_pre: None,
            nextn_proj_post: None,
            hc_head: None,
            q4_hc_head: None,
            output_res_score: None,
        };
    }
    if d.cx.c.gemma4_assistant {
        let w_out_norm = Some(d.wpush());
        let w_lm = Some(d.wpush());
        let nextn_proj_pre = Some(d.wpush());
        let nextn_proj_post = Some(d.wpush());
        return HeadDeclared {
            w_out_norm,
            w_out_norm_b: None,
            w_lm,
            pos_embd: None,
            tok_norm: None,
            tok_norm_b: None,
            tok_embd_proj: None,
            tok_embd_proj_b: None,
            tok_type_b: None,
            fc: None,
            enc_output_norm: None,
            nextn_proj_pre,
            nextn_proj_post,
            hc_head: None,
            q4_hc_head: None,
            output_res_score: None,
        };
    }
    let (w_out_norm, w_out_norm_b, q4_hc_head) = if d.cx.c.qwen4exp {
        (None, None, Some(declare_q4_hc(d, false)))
    } else {
        (Some(d.wpush()), d.cx.c.pockettts.then(|| d.wpush()), None)
    };
    let w_lm = Some(d.wpush());
    // `output_hc_fn` is `{hc_dim, hc}` rather than `{hc_dim, (2+hc)*hc}`: the head has no
    // sublayer to wrap, so its `mixes` IS the `pre` chunk and
    // `Op::HyperConnectMix { gates: None }` reads it at the same `scale[0]`/`base[0..hc]`
    // indices.
    let hc_head = ((d.cx.c.deepseek4 && !d.cx.c.deepseek41) || d.cx.c.is_hy_v4_core())
        .then(|| declare_hc_triple(d));
    let output_res_score = (d.cx.c.attn_res_block_size > 0 || d.cx.c.zonos3).then(|| d.wpush());
    HeadDeclared {
        w_out_norm,
        w_out_norm_b,
        w_lm,
        pos_embd: None,
        tok_norm: None,
        tok_norm_b: None,
        tok_embd_proj: None,
        tok_embd_proj_b: None,
        tok_type_b: None,
        fc: None,
        enc_output_norm: None,
        nextn_proj_pre: None,
        nextn_proj_post: None,
        hc_head,
        q4_hc_head,
        output_res_score,
    }
}

/// The tables the on-device gathers read: the token embedding and gemma4 E2B's per-layer one.
pub(super) fn upload_gather_tables(up: &mut Uploader<'_>) -> AResult<()> {
    let cx = up.cx;
    if cx.c.eagle3 || cx.c.dflash {
        if cx.has_tok_embd {
            if cx.gpu_embed {
                up.wload(&["token_embd.weight"])?;
            } else {
                let t =
                    cx.g.tensors()
                        .iter()
                        .find(|t| t.name == "token_embd.weight")
                        .ok_or_else(|| anyhow!("tensor not found: token_embd.weight"))?;
                crate::seam::wshape::check_weight_shape(cx.c, "token_embd.weight", &t.shape)?;
            }
        }
        return Ok(());
    }
    // GPU embed gather: untied (or LM-headless encoder) models upload token_embd as one extra
    // weight slot (tied models reuse the lm_head slot — same tensor).
    if cx.gpu_embed && (cx.untied_lm || cx.c.is_embedding_only()) {
        up.wload(&["token_embd.weight"])?;
    } else if cx.untied_lm || cx.c.is_embedding_only() {
        // Host-only embedding path (e.g. CPU backend with an untied `output.weight` or encoder):
        // `token_embd.weight` is never uploaded, so validate its shape here rather than waiting
        // for the first host gather.
        let t =
            cx.g.tensors()
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .ok_or_else(|| anyhow!("tensor not found: token_embd.weight"))?;
        crate::seam::wshape::check_weight_shape(cx.c, "token_embd.weight", &t.shape)?;
    }
    // gemma4-E2B on-device per-layer gather: the (large, quantized) per-layer token
    // embedding table.
    if cx.gpu_ple {
        up.wload(&["per_layer_token_embd.weight"])?;
    }
    Ok(())
}

/// `(w_embd, w_ple)`. GPU embed gather table: tied-lm_head models read the `w_lm` slot (same
/// tensor); untied models declare the extra upload here.
///
/// Declarations MIRROR THE UPLOADS (generation-gated `gpu_embed`/`gpu_ple`, NOT the per-build
/// `use_ids`): the handles consume `wspecs` sequentially, so a use_ids=false build (MTP verify,
/// DG denoise) must still declare every uploaded slot or every later weight handle binds one
/// buffer off.
pub(super) fn declare_gather_tables(
    d: &mut Declarer<'_>,
    w_lm: Option<TensorId>,
) -> (Option<TensorId>, Option<TensorId>) {
    let cx = d.cx;
    if cx.c.eagle3 || cx.c.dflash {
        let w_embd = if cx.has_tok_embd && cx.gpu_embed {
            Some(d.wpush())
        } else {
            None
        };
        return (w_embd, None);
    }
    let w_embd = if cx.gpu_embed && (cx.untied_lm || cx.c.is_embedding_only()) {
        Some(d.wpush())
    } else if cx.gpu_embed {
        w_lm // tied: the lm_head slot IS the token_embd table
    } else {
        None
    };
    let w_ple = cx.gpu_ple.then(|| d.wpush());
    (w_embd, w_ple)
}

/// diffusion-gemma: top-level self-conditioning gated MLP. LOADED (occupies a weight-buffer
/// slot like any other tensor) but not read by the causal prefill, which runs with
/// self-conditioning off (see docs/models/diffusion-gemma.md); the canvas denoise graph is its
/// reader.
pub(super) fn upload_self_cond(up: &mut Uploader<'_>) -> AResult<()> {
    if up.cx.c.diffusion_gemma {
        up.wload(&["self_cond_pre_norm.weight"])?;
        up.wload(&["self_cond_gate.weight"])?;
        up.wload(&["self_cond_up.weight"])?;
        up.wload(&["self_cond_down.weight"])?;
    }
    Ok(())
}

/// The MLP's handles and the SC soft-embedding weight. The MLP's handles are declared whenever
/// the model has them and read only when `gpu_sc == Some(true)` (every other build, including the
/// CPU denoise path, which computes SC on the host — see `diffusion_self_cond` — leaves them
/// unread). The soft-embedding weight is declared only when `gpu_sc == Some(true)`.
pub(super) fn declare_self_cond(d: &mut Declarer<'_>) -> SelfCond {
    let c = d.cx.c;
    let mut mlp = || c.diffusion_gemma.then(|| d.wpush());
    let pre_norm = mlp();
    let gate = mlp();
    let up = mlp();
    let down = mlp();
    // The SC soft-embedding table — `token_embd` dequantized to f16. Dense SC binds it as the
    // TRANSPOSED `[n_embd, n_vocab]` weight (`Op::Linear`, the reference's `sc_embT` /
    // `dg_ensure_sc_embT`), the experimental sparse SC (`kernels.exp_sparse_sc`) as the
    // row-major `[n_vocab, n_embd]` gather table (`Op::ExpSparseSoft`). NOT a GGUF tensor
    // (`wpush` doesn't cover it) — built once on the host from the already-dequantized
    // `token_embd` and bound separately by the denoise call site (see `SeamKv::sc_embt` /
    // `SeamKv::sc_sparse_emb`).
    let embt = (d.cx.gpu_sc == Some(true)).then(|| {
        d.g.weight(TensorDesc::new(vec![c.vocab * c.n_embd], DType::F16))
    });
    SelfCond {
        pre_norm,
        gate,
        up,
        down,
        embt,
    }
}

/// gemma4 E2B: the per-layer input-embedding projection weights, native-uploaded like any other
/// weight (model_proj stays bf16 — the seam's native bf16 GEMV/GEMM reads it directly; proj_norm
/// is f32). The GPU graph prologue (in `emit_prologue`) runs the GEMV + RMSNorm.
pub(super) fn upload_per_layer_projection(up: &mut Uploader<'_>) -> AResult<()> {
    let c = up.cx.c;
    let npl = c.n_embd_per_layer;
    if npl > 0 {
        up.wload(&["per_layer_model_proj.weight"])?;
        up.wload(&["per_layer_proj_norm.weight"])?;
        // Sanity-check the two uploads landed with the shapes the GPU prologue assumes
        // (model_proj is `[n_layer*npl, n_embd]`, proj_norm is `[npl]`).
        debug_assert_eq!(up.wspecs[up.wspecs.len() - 2].1, c.n_layer * npl * c.n_embd);
        debug_assert_eq!(up.wspecs[up.wspecs.len() - 1].1, npl);
    }
    Ok(())
}

/// `(model_proj, proj_norm)`.
pub(super) fn declare_per_layer_projection(
    d: &mut Declarer<'_>,
) -> (Option<TensorId>, Option<TensorId>) {
    if d.cx.c.n_embd_per_layer > 0 {
        (Some(d.wpush()), Some(d.wpush()))
    } else {
        (None, None)
    }
}

/// Gemma 3n: model-wide `altup_proj.weight` and `altup_unembd_proj.weight`.
pub(super) fn upload_altup_proj(up: &mut Uploader<'_>) -> AResult<()> {
    if up.cx.c.gemma3n {
        up.wload(&["altup_proj.weight"])?;
        up.wload(&["altup_unembd_proj.weight"])?;
    }
    Ok(())
}

/// `(altup_proj, altup_unembd_proj)`.
pub(super) fn declare_altup_proj(d: &mut Declarer<'_>) -> (Option<TensorId>, Option<TensorId>) {
    if d.cx.c.gemma3n {
        (Some(d.wpush()), Some(d.wpush()))
    } else {
        (None, None)
    }
}

/// The weightless norms' unit weights: `Op::RmsNorm` and `QkNorm` require a weight, so a vector
/// of 1.0 stands for none (`x * s * 1.0 == x * s` in IEEE).
pub(super) fn upload_ones(up: &mut Uploader<'_>) -> AResult<()> {
    let c = up.cx.c;
    // gemma4 / dflash shared-KV weightless per-head V-norm = `QkNorm` with a unit weight (out = x/rms). One
    // ones-vector of the max head dim serves every layer (a narrower layer reads its leading
    // prefix).
    if c.gemma4 || c.gemma3n || (c.dflash && up.cx.has_wv.iter().any(|&w| !w)) {
        up.vector(&vec![1.0f32; c.max_head_dim()])?;
    }
    if c.gemma3n {
        up.vector(&vec![1.0f32; c.hc_mult])?;
    }
    // dual-FFN MoE (diffusion-gemma / gemma4 26B-A4B): weightless FULL-WIDTH (ne-wide) RMSNorm
    // for the MoE router's own input (`rmsnorm_noscale(attn_out)`, see the graph-build wiring) —
    // a SEPARATE ones-vector from the V-norm's above (that one's per-HEAD width; this is the
    // whole residual width).
    if c.dual_moe() || c.zonos3 {
        up.vector(&vec![1.0f32; c.n_embd])?;
    }
    // llama4 `Llama4TextL2Norm`: a WEIGHTLESS per-head RMS/L2-norm on Q and K after rope (rope
    // layers only). One `head_dim`-wide ones-vector serves every rope layer.
    if c.kq_l2norm {
        up.vector(&vec![1.0f32; c.head_dim])?;
    }
    // DeepSeek V4 / Hy4 / GLM5-Next: a weightless RMSNorm over the FLATTENED `hc_mult * n_embd`
    // widened residual row is what feeds every hyper-connection mixing matmul (llama.cpp calls
    // bare `ggml_rms_norm` there). One `hc_mult*n_embd`-wide vector serves all of them.
    if c.deepseek4 || c.is_hy_v4_core() || c.glm5_next {
        up.vector(&vec![1.0f32; c.hc_mult * c.n_embd])?;
    } else if c.qwen4exp {
        up.vector(&vec![1.0f32; c.n_embd])?;
    }
    // `hy_v4_flash` Engram: weightless RMSNorm over each `[head_dim]` looked-up bucket row
    // before multiplying by `engram_lookup_norm`.
    if c.hy_v4_flash
        && let Some(engram) = c.dsv41_engram.as_ref()
    {
        up.vector(&vec![1.0f32; engram.head_dim])?;
    }
    // `cohere2` / `modern-bert` / `jina-bert-v2` (`Config::layer_norm` or biasless q/k LayerNorm):
    // zero bias for mean-centered `Op::LayerNorm`.
    if c.layer_norm || c.jina_bert_v2 {
        up.vector(&vec![0.0f32; c.n_embd])?;
    }
    Ok(())
}

pub(super) fn declare_ones(d: &mut Declarer<'_>) -> Ones {
    let c = d.cx.c;
    let v =
        (c.gemma4 || c.gemma3n || (c.dflash && d.cx.has_wv.iter().any(|&w| !w))).then(|| d.wpush());
    let altup = c.gemma3n.then(|| d.wpush());
    let router = (c.dual_moe() || c.zonos3).then(|| d.wpush());
    let qk = c.kq_l2norm.then(|| d.wpush());
    let hc = (c.deepseek4 || c.qwen4exp || c.is_hy_v4_core() || c.glm5_next).then(|| d.wpush());
    let engram_lookup = (c.hy_v4_flash && c.dsv41_engram.is_some()).then(|| d.wpush());
    let ln_zero = (c.layer_norm || c.jina_bert_v2).then(|| d.wpush());
    Ones {
        v,
        altup,
        router,
        qk,
        hc,
        engram_lookup,
        ln_zero,
    }
}

/// DeepSeek MLA whose YaRN magnitude is not 1: the query rotary gain rows (see
/// [`mla_q_rope_gain_rows`]).
pub(super) fn upload_rope_gain(up: &mut Uploader<'_>) -> AResult<()> {
    let c = up.cx.c;
    if let Some(gain) = mla_q_rope_gain(c) {
        for row in mla_q_rope_gain_rows(c, gain) {
            up.vector(&row)?;
        }
    }
    Ok(())
}

/// `(mla_q_gain, ix_q_gain)`, in [`mla_q_rope_gain_rows`]' order: the MLA head's, then
/// deepseek32's indexer head's.
pub(super) fn declare_rope_gain(d: &mut Declarer<'_>) -> (Option<TensorId>, Option<TensorId>) {
    let c = d.cx.c;
    if mla_q_rope_gain(c).is_none() {
        return (None, None);
    }
    let mla = d.wpush();
    (Some(mla), c.has_indexer().then(|| d.wpush()))
}

/// Prism `prism.hadamard`: one scaled sign vector per transformed input width
/// (`crate::hadamard`).
pub(super) fn upload_hadamard(up: &mut Uploader<'_>) -> AResult<()> {
    if let Some(h) = &up.cx.c.hadamard {
        for v in h.widths().iter().map(|&w| h.scaled_signs(w)) {
            up.vector(&v)?;
        }
    }
    Ok(())
}

/// The sign vectors, in upload order, and the scratch activation a forward transform writes (as
/// wide as its widest input).
pub(super) fn declare_hadamard(d: &mut Declarer<'_>) -> Option<crate::hadamard::HadamardOps> {
    let cx = d.cx;
    cx.c.hadamard.as_ref().map(|h| {
        let signs = h.widths().iter().map(|&w| (w, d.wpush())).collect();
        let widest = h.widths().last().copied().unwrap_or(0);
        crate::hadamard::HadamardOps {
            block: h.block,
            signs,
            latent_embd: h.latent_embd,
            head: h.head,
            out: d
                .g
                .internal(TensorDesc::new(vec![cx.batch * widest], DType::F32)),
        }
    })
}

/// The native EXL3 linears' rotation signs: `suh`, then `svh / 128`, per linear in upload
/// order (`crate::seam::exl3::rotation_signs`).
pub(super) fn upload_exl3_signs(up: &mut Uploader<'_>) -> AResult<()> {
    for name in std::mem::take(&mut up.native_names) {
        let (suh, svh) = crate::seam::exl3::rotation_signs(&name, up.cx.g)?;
        for v in [suh, svh] {
            up.vector(&v)?;
        }
    }
    Ok(())
}

/// Native EXL3 (`exl3::Rotations`): the two sign vectors of every trellis weight, declared after
/// all else in upload order.
pub(super) fn declare_exl3_signs(d: &mut Declarer<'_>) -> HashMap<TensorId, (TensorId, TensorId)> {
    let declared: Vec<(TensorId, usize)> = d
        .weights
        .iter()
        .copied()
        .zip(d.weight_bufs.iter().copied())
        .collect();
    let wspecs = d.cx.wspecs;
    let layout = d.cx.layout;
    crate::seam::exl3::pair_signs(
        &declared,
        wspecs,
        &layout.exl3_weights,
        layout.exl3_sign_start,
        |slot| d.push_slot(slot),
    )
}

/// The gain a DeepSeek MLA model's query rotary columns take for its YaRN magnitude `m`
/// ([`Config::mla_rope_magnitude`]): `m²`, which stands for the `m` ggml's rope puts on the query's
/// and the key's rotary halves both. `None` when `m` is 1, where nothing is emitted and the graph
/// is the one it always was.
fn mla_q_rope_gain(c: &Config) -> Option<f32> {
    let m = c.mla_rope_magnitude();
    (m != 1.0).then_some(m * m)
}

/// The `Op::MulVec` rows that apply [`mla_q_rope_gain`]: 1 on a head's NOPE columns and `gain` on
/// its rotary ones. First the MLA query head (`[nope | rope]`), then, on deepseek32, the lightning
/// indexer's (`[rope | nope]`), whose query and key the reference ropes with the same magnitude.
/// Uploaded in this order after the other synthetic weights, and declared in it by
/// `declare_weights`.
fn mla_q_rope_gain_rows(c: &Config, gain: f32) -> Vec<Vec<f32>> {
    let row = |lead: usize, lead_gain: f32, tail: usize, tail_gain: f32| {
        let mut v = vec![lead_gain; lead];
        v.resize(lead + tail, tail_gain);
        v
    };
    let mut rows = vec![row(c.head_k_mla, 1.0, c.qk_rope_dim, gain)];
    if c.has_indexer() {
        // `Config::from_gguf` refuses a head no wider than the rope; the subtraction stays total
        // for a `Config` built in code.
        rows.push(row(
            c.qk_rope_dim,
            gain,
            c.indexer_head_size.saturating_sub(c.qk_rope_dim),
            1.0,
        ));
    }
    rows
}
