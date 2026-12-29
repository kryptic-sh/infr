//! The mixers' weights: what each kind of layer mixer uploads and declares.
use super::{Declarer, Uploader, blk};
use crate::seam::weights::{
    AttnW, DeltaW, Dsv4CompW, Dsv4CompressorW, Dsv4IndexerW, Dsv4W, Dsv41IxSrcW, Dsv41KvCompW,
    Dsv41W, HcTriple, IndexerW, KdaW, LayerHcW, Mamba2W, MlaW, QsaIndexerW, ShortConvW,
};
use anyhow::Result as AResult;
use infr_core::WeightSource;

/// The q/k/v projections of the classic attention mixer.
pub(super) fn upload_attn_projections(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let cx = up.cx;
    if cx.has_disk_wqkv[l] {
        up.wload_layer(l, "attn_qkv.weight")?;
    } else if cx.fuse_qkv {
        up.wload(&[
            &blk(l, "attn_q.weight"),
            &blk(l, "attn_k.weight"),
            &blk(l, "attn_v.weight"),
        ])?;
    } else {
        up.wload_layer(l, "attn_q.weight")?;
        if cx.has_wk[l] {
            up.wload_layer(l, "attn_k.weight")?;
        }
        if cx.has_wv[l] {
            up.wload_layer(l, "attn_v.weight")?;
        }
    }
    Ok(())
}

/// What the upload order puts after a layer's mixer weights: the attention mixer's q/k/v biases,
/// q/k norms, output projection and head gate. It runs for every mixer, while [`declare_attn`]
/// takes these only for the attention one, so its guards must be false for the others. The
/// `qk_norm` guard does not exclude V4.
pub(super) fn upload_attn_norms_and_output(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    let is_delta = c.is_delta_layer(l);
    let is_kda = c.is_kda_layer(l);
    let is_mamba2 = c.is_mamba2_layer(l);
    let is_nemotron_ffn = c.is_nemotron_ffn_layer(l);
    let is_sc = c.is_shortconv_layer(l);
    let is_mla = c.is_mla_layer(l);
    let is_dsv4 = c.deepseek4;
    let is_attn = !is_delta
        && !is_kda
        && !is_sc
        && !is_mla
        && !is_dsv4
        && (!is_mamba2 || c.falcon_h1)
        && !is_nemotron_ffn;
    // Qwen2/2.5/Nemotron-H/Nomic-BERT q/k/v projection biases (small f32 [out_f] vectors). Loaded
    // AFTER the q/k/v weights so the upload order matches `declare_attn`.
    if c.qkv_bias && is_attn {
        let qkv_bias_name = blk(l, "attn_qkv.bias");
        if up.cx.g.tensors().iter().any(|t| t.name == qkv_bias_name) {
            let info = up.info(&qkv_bias_name)?;
            let tb = up
                .cx
                .g
                .tensor_bytes_arc(&qkv_bias_name)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let vals = crate::dequant_block(info.dtype, &tb).map_err(|e| anyhow::anyhow!("{e}"))?;
            let hd = c.layer_head_dim(l);
            let rd = c.layer_rope_dim(l);
            let nkv = c.layer_n_kv(l);
            let qrow = c.layer_n_head(l) * hd;
            let kvrow = nkv * hd;
            for (suffix, start, len, heads) in [
                ("attn_q.bias", 0usize, qrow, Some(c.layer_n_head(l))),
                ("attn_k.bias", qrow, kvrow, Some(nkv)),
                ("attn_v.bias", qrow + kvrow, kvrow, None),
            ] {
                let mut bytes: Vec<u8> = vals[start..start + len]
                    .iter()
                    .flat_map(|&x| x.to_le_bytes())
                    .collect();
                if c.permute_qk_neox
                    && let Some(h) = heads
                {
                    bytes = super::permute_neox_rows(&bytes, h, hd, rd, 4)?;
                }
                up.upload_owned(&blk(l, suffix), infr_core::tensor::DType::F32, bytes, len)?;
            }
        } else {
            up.wload_layer(l, "attn_q.bias")?;
            up.wload_layer(l, "attn_k.bias")?;
            up.wload_layer(l, "attn_v.bias")?;
        }
    }
    if c.qk_norm && !is_delta && !is_kda && !is_sc && !is_mla && !is_mamba2 && !is_nemotron_ffn {
        if up.cx.has_q_norm[l] {
            up.wload_layer(l, "attn_q_norm.weight")?;
            if up.cx.has_q_norm_b[l] {
                up.wload_layer(l, "attn_q_norm.bias")?;
            }
        }
        if up.cx.has_k_norm[l] {
            up.wload_layer(l, "attn_k_norm.weight")?;
            if up.cx.has_k_norm_b[l] {
                up.wload_layer(l, "attn_k_norm.bias")?;
            }
        }
    }
    // V4's output projection is the low-rank `attn_output_a`/`_b` pair `upload_dsv4` loads; it has
    // no single `attn_output` tensor, so it is excluded here alongside MLA, DeltaNet, Mamba-2,
    // and Nemotron FFN-only layers.
    if is_attn {
        up.wload_layer(l, "attn_output.weight")?;
    }
    if c.is_qwen4exp_attn_layer(l) || c.is_msa_layer(l) {
        for name in [
            "indexer.q_proj.weight",
            "indexer.k_proj.weight",
            "indexer.q_norm.weight",
            "indexer.k_norm.weight",
        ] {
            up.wload_layer(l, name)?;
        }
    }
    // LFM3's and step35's per-head output gate (`attn_gate.weight`).
    if is_attn && up.cx.has_attn_gate[l] {
        up.wload_layer(l, "attn_gate.weight")?;
    }
    // gpt-oss / mistral3 / nemotron_h attention output bias, and gpt-oss / mimo2 sinks.
    if up.cx.has_attn_out_bias[l] {
        up.wload_layer(l, "attn_output.bias")?;
    }
    if up.cx.has_sinks[l] {
        up.wload_layer(l, "attn_sinks.weight")?;
    }
    Ok(())
}

/// The handles of what [`upload_attn_projections`] and [`upload_attn_norms_and_output`] upload
/// for an attention layer.
pub(super) fn declare_attn(d: &mut Declarer<'_>, l: usize) -> AttnW {
    let cx = d.cx;
    let c = cx.c;
    // Fused QKV: ONE concatenated weight handle serves q/k/v (the builder bakes each
    // projection's `w_off` slice); split form declares three.
    let (wq, wk, wv) = if cx.has_disk_wqkv[l] || cx.fuse_qkv {
        let wqkv = d.wpush();
        (wqkv, Some(wqkv), Some(wqkv))
    } else {
        let wq = d.wpush();
        let wk = cx.has_wk[l].then(|| d.wpush());
        let wv = cx.has_wv[l].then(|| d.wpush());
        (wq, wk, wv)
    };
    // Qwen2 q/k/v biases — pushed here to match the upload order (after the q/k/v weights,
    // before qk_norm). Always three separate handles (they add to the SPLIT q/k/v buffers,
    // independent of whether the weights were fused).
    let (qb, kb, vb) = if c.qkv_bias {
        (Some(d.wpush()), Some(d.wpush()), Some(d.wpush()))
    } else {
        (None, None, None)
    };
    let (q_norm, q_norm_b, k_norm, k_norm_b) = if c.qk_norm {
        let q_norm = cx.has_q_norm[l].then(|| d.wpush());
        let q_norm_b = cx.has_q_norm_b[l].then(|| d.wpush());
        let k_norm = cx.has_k_norm[l].then(|| d.wpush());
        let k_norm_b = cx.has_k_norm_b[l].then(|| d.wpush());
        (q_norm, q_norm_b, k_norm, k_norm_b)
    } else {
        (None, None, None, None)
    };
    let wo = d.wpush();
    let qsa = (c.is_qwen4exp_attn_layer(l) || c.is_msa_layer(l)).then(|| QsaIndexerW {
        q_proj: d.wpush(),
        k_proj: d.wpush(),
        q_norm: d.wpush(),
        k_norm: d.wpush(),
    });
    // LFM3's / step35's per-head `attn_gate` vs MiniCPM5-MoE's / AFMoE's elementwise `attn_gate`,
    // loaded right after `attn_output`.
    let (head_gate, wqkv_gate) = if c.minicpm5_moe || c.afmoe {
        (None, cx.has_attn_gate[l].then(|| d.wpush()))
    } else {
        (cx.has_attn_gate[l].then(|| d.wpush()), None)
    };
    // The attention output bias (gpt-oss always, mistral3 / nemotron_h when the file carries one),
    // then gpt-oss's sinks, in upload order.
    let out_bias = cx.has_attn_out_bias[l].then(|| d.wpush());
    let sinks = cx.has_sinks[l].then(|| d.wpush());
    AttnW {
        wq,
        wk,
        wv,
        qb,
        kb,
        vb,
        q_norm,
        q_norm_b,
        k_norm,
        k_norm_b,
        wo,
        head_gate,
        wqkv_gate,
        out_bias,
        sinks,
        qsa,
    }
}

/// MLA: attn_sinks (hy_v4 core), wq_a → q_a_norm → wq_b (or wq for lite), wkv_a_mqa, kv_a_norm,
/// wk_b, wv_b, wo, attn_gate (hy_v4 core), and optional DSA / pooled lightning indexer.
pub(super) fn upload_mla(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    if c.is_hy_v4_core() {
        up.wload_layer(l, "attn_sinks.weight")?;
    }
    if !c.is_lite {
        up.wload_layer(l, "attn_q_a.weight")?;
        up.wload_layer(l, "attn_q_a_norm.weight")?;
    }
    up.wload_layer(
        l,
        if c.is_lite {
            "attn_q.weight"
        } else {
            "attn_q_b.weight"
        },
    )?;
    if c.has_own_kv(l) {
        up.wload_layer(l, "attn_kv_a_mqa.weight")?;
        up.wload_layer(l, "attn_kv_a_norm.weight")?;
    }
    if c.dots3note {
        up.wload_layer(l, "attn_k_norm.weight")?;
    }
    up.wload_layer(l, "attn_k_b.weight")?;
    up.wload_layer(l, "attn_v_b.weight")?;
    up.wload_layer(l, "attn_output.weight")?;
    if c.is_hy_v4_core() || (c.kimi_k3 && up.cx.has_attn_gate[l]) || c.bailingmoe3 || c.dots3note {
        up.wload_layer(l, "attn_gate.weight")?;
    }
    if c.mistral_large4 {
        up.wload_layer(l, "attn_ssmax.weight")?;
        up.wload_layer(l, "attn_ssmax.bias")?;
    }
    if c.has_full_indexer(l) {
        if c.hy_v4_flash {
            for n in [
                "indexer.k_norm.weight",
                "indexer_compressor_value.weight",
                "indexer_compressor_gate.weight",
                "indexer_compressor_ape.weight",
                "indexer_compressor_norm.weight",
                "indexer.proj.weight",
                "indexer.attn_k.weight",
                "indexer.attn_q_b.weight",
            ] {
                up.wload_layer(l, n)?;
            }
        } else {
            // Lightning indexer (`deepseek32` on every layer; `glm-dsa`, DSA `hy_v4`, and
            // `mistral-large4` on full layers): `k_norm` (and `mistral-large4`'s `q_norm`) are
            // mean-centred LayerNorms with both weight and bias.
            if c.mistral_large4 {
                up.wload_layer(l, "indexer.q_norm.weight")?;
                up.wload_layer(l, "indexer.q_norm.bias")?;
            }
            up.wload_layer(l, "indexer.k_norm.weight")?;
            up.wload_layer(l, "indexer.k_norm.bias")?;
            up.wload_layer(l, "indexer.proj.weight")?;
            up.wload_layer(l, "indexer.attn_k.weight")?;
            up.wload_layer(l, "indexer.attn_q_b.weight")?;
            if c.mistral_large4 {
                up.wload_layer(l, "indexer.ssmax.weight")?;
                up.wload_layer(l, "indexer.ssmax.bias")?;
            }
        }
        if c.glm5_next {
            up.wload_layer(l, "indexer_compressor_gate.weight")?;
            up.wload_layer(l, "indexer_compressor_ape.weight")?;
        }
    }
    Ok(())
}

pub(super) fn declare_mla(d: &mut Declarer<'_>, l: usize) -> MlaW {
    let c = d.cx.c;
    let sinks = c.is_hy_v4_core().then(|| d.wpush());
    let (wq_a, q_a_norm) = if c.is_lite {
        (None, None)
    } else {
        (Some(d.wpush()), Some(d.wpush()))
    };
    let wq_b = d.wpush();
    let (wkv_a_mqa, kv_a_norm) = if c.has_own_kv(l) {
        (Some(d.wpush()), Some(d.wpush()))
    } else {
        (None, None)
    };
    let k_norm = c.dots3note.then(|| d.wpush());
    let wk_b = d.wpush();
    let wv_b = d.wpush();
    let wo = d.wpush();
    let wqkv_gate = (c.is_hy_v4_core() || (c.kimi_k3 && d.cx.has_attn_gate[l])).then(|| d.wpush());
    let head_gate = (c.bailingmoe3 || c.dots3note).then(|| d.wpush());
    let (attn_ssmax_s, attn_ssmax_b) = if c.mistral_large4 {
        (Some(d.wpush()), Some(d.wpush()))
    } else {
        (None, None)
    };
    // Lightning-indexer slots, in the SAME order as `upload_mla`.
    let indexer = c.has_full_indexer(l).then(|| {
        if c.hy_v4_flash {
            let k_norm = d.wpush();
            let pool_value = Some(d.wpush());
            let pool_gate = Some(d.wpush());
            let pool_ape = Some(d.wpush());
            let pool_norm = Some(d.wpush());
            let proj = d.wpush();
            let attn_k = d.wpush();
            let attn_q_b = d.wpush();
            IndexerW {
                q_norm: None,
                q_norm_b: None,
                k_norm,
                k_norm_b: None,
                pool_value,
                pool_gate,
                pool_ape,
                pool_norm,
                proj,
                attn_k,
                attn_q_b,
                ssmax_s: None,
                ssmax_b: None,
            }
        } else {
            let (q_norm, q_norm_b) = if c.mistral_large4 {
                (Some(d.wpush()), Some(d.wpush()))
            } else {
                (None, None)
            };
            let k_norm = d.wpush();
            let k_norm_b = Some(d.wpush());
            let proj = d.wpush();
            let attn_k = d.wpush();
            let attn_q_b = d.wpush();
            let (ssmax_s, ssmax_b) = if c.mistral_large4 {
                (Some(d.wpush()), Some(d.wpush()))
            } else {
                (None, None)
            };
            let (pool_gate, pool_ape) = if c.glm5_next {
                (Some(d.wpush()), Some(d.wpush()))
            } else {
                (None, None)
            };
            IndexerW {
                q_norm,
                q_norm_b,
                k_norm,
                k_norm_b,
                pool_value: None,
                pool_gate,
                pool_ape,
                pool_norm: None,
                proj,
                attn_k,
                attn_q_b,
                ssmax_s,
                ssmax_b,
            }
        }
    });
    MlaW {
        wq_a,
        q_a_norm,
        wq_b,
        wkv_a_mqa,
        kv_a_norm,
        k_norm,
        wk_b,
        wv_b,
        wo,
        sinks,
        wqkv_gate,
        head_gate,
        attn_ssmax_s,
        attn_ssmax_b,
        indexer,
    }
}

/// DeepSeek V4: neither MLA nor plain attention — single-head MQA KV, a low-rank grouped output
/// projection, attention sinks, hyper-connections and up to two compressor blocks per layer. See
/// docs/models/deepseek-v4.md § "What V4 changes". The order is
/// `deepseek4.cpp::load_arch_tensors`'. The Q path is deepseek2's LoRA triple verbatim;
/// everything after it is V4's own.
pub(super) fn upload_dsv4(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    up.wload_layer(l, "attn_sinks.weight")?;
    up.wload_layer(l, "attn_q_a.weight")?;
    up.wload_layer(l, "attn_q_a_norm.weight")?;
    up.wload_layer(l, "attn_q_b.weight")?;
    // ONE KV head for every query head (MQA): `attn_kv` is `[n_embd, head_dim]`, not a
    // per-head bank. `attn_kv_a_norm` is `LLM_TENSOR_ATTN_KV_NORM`, which shares its
    // on-disk name with deepseek2's `LLM_TENSOR_ATTN_KV_A_NORM` (docs/models/deepseek.md open
    // question 8) — two enum values, one string, and no way to tell them apart on disk.
    up.wload_layer(l, "attn_kv.weight")?;
    up.wload_layer(l, "attn_kv_a_norm.weight")?;
    // Low-rank GROUPED output projection: `wo_a` over `o_group_count` groups, then
    // `wo_b` back to n_embd. There is no single `attn_output` here.
    up.wload_layer(l, "attn_output_a.weight")?;
    up.wload_layer(l, "attn_output_b.weight")?;
    // Hyper-connections: one (fn, base, scale) triple wrapping the attention sublayer
    // and another wrapping the FFN. Both are per-layer and unconditional.
    for name in [
        "hc_attn_fn.weight",
        "hc_attn_base.weight",
        "hc_attn_scale.weight",
        "hc_ffn_fn.weight",
        "hc_ffn_base.weight",
        "hc_ffn_scale.weight",
    ] {
        up.wload_layer(l, name)?;
    }
    // The per-layer compression ratio decides which tensors this layer HAS: 0 carries
    // no compressor at all, 4 and 128 carry the attention compressor, and 4 alone adds
    // the lightning indexer with its own compressor. `Config::from_gguf` has already
    // refused any other value, so these two comparisons cover every layer.
    let ratio = c.layer_compress_ratio(l);
    if ratio != 0 {
        for name in [
            "attn_compressor_kv.weight",
            "attn_compressor_gate.weight",
            "attn_compressor_ape.weight",
            "attn_compressor_norm.weight",
        ] {
            up.wload_layer(l, name)?;
        }
    }
    if ratio == 4 {
        // V4's indexer has no `attn_k` and no `k_norm`, unlike V3.2's: its keys come out
        // of the compressor below, so `indexer_top_k` counts compressed BLOCKS.
        for name in [
            "indexer.proj.weight",
            "indexer.attn_q_b.weight",
            "indexer_compressor_kv.weight",
            "indexer_compressor_gate.weight",
            "indexer_compressor_ape.weight",
            "indexer_compressor_norm.weight",
        ] {
            up.wload_layer(l, name)?;
        }
    }
    Ok(())
}

pub(super) fn declare_dsv4(d: &mut Declarer<'_>, l: usize) -> (Dsv4W, LayerHcW) {
    let c = d.cx.c;
    let mut mixer = Dsv4W {
        sinks: d.wpush(),
        wq_a: d.wpush(),
        q_a_norm: d.wpush(),
        wq_b: d.wpush(),
        wkv: d.wpush(),
        wkv_norm: d.wpush(),
        wo_a: d.wpush(),
        wo_b: d.wpush(),
        // Declared after the hyper-connection triples below, in upload order.
        comp: None,
    };
    // The attn `(fn, base, scale)` triple, then the ffn one. They upload right after `wo_b`,
    // although they are not mixer weights.
    let hc = LayerHcW {
        attn: declare_hc_triple(d),
        ffn: declare_hc_triple(d),
    };
    // A compressed layer's compressor, then a ratio-4 layer's indexer: `upload_dsv4`'s
    // `ratio != 0` and `ratio == 4` blocks.
    let ratio = c.layer_compress_ratio(l);
    if ratio != 0 {
        let attn = declare_compressor(d);
        let indexer = (ratio == 4).then(|| Dsv4IndexerW {
            proj: d.wpush(),
            attn_q_b: d.wpush(),
            comp: declare_compressor(d),
        });
        mixer.comp = Some(Dsv4CompW { attn, indexer });
    }
    (mixer, hc)
}

pub(super) fn declare_hc_triple(d: &mut Declarer<'_>) -> HcTriple {
    HcTriple {
        w_fn: d.wpush(),
        base: d.wpush(),
        scale: d.wpush(),
    }
}

/// One compressor's four handles, in the upload's `kv, gate, ape, norm` order (a struct
/// expression evaluates its fields in the order written).
fn declare_compressor(d: &mut Declarer<'_>) -> Dsv4CompressorW {
    Dsv4CompressorW {
        kv: d.wpush(),
        gate: d.wpush(),
        ape: d.wpush(),
        norm: d.wpush(),
    }
}

/// DeepSeek V4.1: single-head MQA KV, grouped low-rank output projection, hyper-connections,
/// shared KV compressor (`dsv41_kv_src[l] == Some(l)`), and shared indexer source
/// (`dsv41_topk_src[l] == Some(l)`).
pub(super) fn upload_dsv41(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    up.wload_layer(l, "attn_sinks.weight")?;
    up.wload_layer(l, "attn_q_a.weight")?;
    up.wload_layer(l, "attn_q_a_norm.weight")?;
    up.wload_layer(l, "attn_q_b.weight")?;
    up.wload_layer(l, "attn_kv.weight")?;
    up.wload_layer(l, "attn_kv_a_norm.weight")?;
    up.wload_layer(l, "attn_output_a.weight")?;
    up.wload_layer(l, "attn_output_b.weight")?;
    for name in [
        "hc_attn_fn.weight",
        "hc_attn_base.weight",
        "hc_attn_scale.weight",
        "hc_ffn_fn.weight",
        "hc_ffn_base.weight",
        "hc_ffn_scale.weight",
    ] {
        up.wload_layer(l, name)?;
    }
    if c.dsv41_kv_src.get(l).copied().flatten() == Some(l) {
        up.wload_layer(l, "attn_compressor_kv.weight")?;
        up.wload_layer(l, "attn_compressor_norm.weight")?;
        if c.layer_compress_ratio(l) > 1 {
            up.wload_layer(l, "attn_compressor_gate.weight")?;
        }
        up.wload_layer(l, "indexer.attn_k.weight")?;
        up.wload_layer(l, "indexer.k_norm.weight")?;
    }
    if c.dsv41_topk_src.get(l).copied().flatten() == Some(l) {
        up.wload_layer(l, "indexer.attn_q_b.weight")?;
        up.wload_layer(l, "indexer.proj.weight")?;
    }
    Ok(())
}

pub(super) fn declare_dsv41(d: &mut Declarer<'_>, l: usize) -> (Dsv41W, LayerHcW) {
    let c = d.cx.c;
    let mut mixer = Dsv41W {
        sinks: d.wpush(),
        wq_a: d.wpush(),
        q_a_norm: d.wpush(),
        wq_b: d.wpush(),
        wkv: d.wpush(),
        wkv_norm: d.wpush(),
        wo_a: d.wpush(),
        wo_b: d.wpush(),
        kv_comp: None,
        ix_src: None,
    };
    let hc = LayerHcW {
        attn: declare_hc_triple(d),
        ffn: declare_hc_triple(d),
    };
    if c.dsv41_kv_src.get(l).copied().flatten() == Some(l) {
        let kv = d.wpush();
        let norm = d.wpush();
        let gate = (c.layer_compress_ratio(l) > 1).then(|| d.wpush());
        let ix_k = d.wpush();
        let ix_k_norm = d.wpush();
        mixer.kv_comp = Some(Dsv41KvCompW {
            kv,
            norm,
            gate,
            ix_k,
            ix_k_norm,
        });
    }
    if c.dsv41_topk_src.get(l).copied().flatten() == Some(l) {
        mixer.ix_src = Some(Dsv41IxSrcW {
            attn_q_b: d.wpush(),
            proj: d.wpush(),
        });
    }
    (mixer, hc)
}

/// qwen35 / qwen4exp / qwen3next gated-DeltaNet mixer.
///
/// On `qwen3next`, `ssm_ba.weight` packs `[beta_g | alpha_g]` grouped by k-head `g` (de-interleaved
/// into `alpha` then `beta` to match [`declare_delta_net`]), and an older GGUF may carry `ssm_in`
/// (`[q_g | k_g | v_g | z_g]` grouped by k-head) instead of separate `attn_qkv` + `attn_gate`.
pub(super) fn upload_delta_net(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    if c.qwen3next {
        let qkv_name = blk(l, "attn_qkv.weight");
        let has_split_qkv = up.cx.g.tensors().iter().any(|t| t.name == qkv_name);
        if has_split_qkv {
            up.wload_layer(l, "attn_qkv.weight")?;
            up.wload_layer(l, "attn_gate.weight")?;
        } else {
            upload_qwen3next_ssm_in(up, l)?;
        }
        up.wload_layer(l, "ssm_conv1d.weight")?;
        upload_qwen3next_ssm_ba(up, l)?;
    } else {
        up.wload_layer(l, "attn_qkv.weight")?;
        up.wload_layer(l, "attn_gate.weight")?;
        up.wload_layer(l, "ssm_conv1d.weight")?;
        up.wload_layer(l, "ssm_alpha.weight")?;
        up.wload_layer(l, "ssm_beta.weight")?;
    }
    for name in ["ssm_a", "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight"] {
        up.wload_layer(l, name)?;
    }
    Ok(())
}

fn read_qwen3next_split_source(
    up: &mut Uploader<'_>,
    l: usize,
    role: &str,
    total_rows: usize,
) -> AResult<(String, infr_core::tensor::DType, Vec<u8>, usize)> {
    use anyhow::ensure;
    let c = up.cx.c;
    let name = blk(l, role);
    let (bytes, dt, _numel) = up.read(&[&name])?;
    ensure!(
        dt != infr_core::tensor::DType::Exl3,
        "{name}: packed EXL3 trellis cannot be split by rows"
    );
    let raw = bytes.materialize();
    let row_b = infr_gguf::nbytes(dt, c.n_embd);
    ensure!(
        raw.len() == total_rows * row_b,
        "{name}: expected {} bytes ({total_rows} rows x {row_b} B), got {}",
        total_rows * row_b,
        raw.len()
    );
    Ok((name, dt, raw.into_owned(), row_b))
}

fn upload_qwen3next_ssm_in(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    let (nk, nv, kd, vd) = (
        c.q35_num_k_heads(),
        c.q35_num_v_heads(),
        c.q35_head_k_dim(),
        c.q35_head_v_dim(),
    );
    let r = nv / nk;
    let total_rows = 2 * nk * kd + 2 * nv * vd;
    let (name, dt, raw, row_b) = read_qwen3next_split_source(up, l, "ssm_in.weight", total_rows)?;
    let mut q_rows = Vec::with_capacity(nk * kd * row_b);
    let mut k_rows = Vec::with_capacity(nk * kd * row_b);
    let mut v_rows = Vec::with_capacity(nv * vd * row_b);
    let mut z_rows = Vec::with_capacity(nv * vd * row_b);
    let mut off = 0usize;
    let vz = r * vd * row_b;
    let qk = kd * row_b;
    for _ in 0..nk {
        q_rows.extend_from_slice(&raw[off..off + qk]);
        off += qk;
        k_rows.extend_from_slice(&raw[off..off + qk]);
        off += qk;
        v_rows.extend_from_slice(&raw[off..off + vz]);
        off += vz;
        z_rows.extend_from_slice(&raw[off..off + vz]);
        off += vz;
    }
    let mut qkv_bytes = Vec::with_capacity(q_rows.len() + k_rows.len() + v_rows.len());
    qkv_bytes.extend_from_slice(&q_rows);
    qkv_bytes.extend_from_slice(&k_rows);
    qkv_bytes.extend_from_slice(&v_rows);
    up.upload_owned_scaled(&name, dt, qkv_bytes, c.q35_conv_channels() * c.n_embd)?;
    up.upload_owned_scaled(&name, dt, z_rows, c.ssm_d_inner * c.n_embd)
}

fn upload_qwen3next_ssm_ba(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    let (nk, nv) = (c.q35_num_k_heads(), c.q35_num_v_heads());
    let r = nv / nk;
    let total_rows = 2 * nv;
    let (name, dt, raw, row_b) = read_qwen3next_split_source(up, l, "ssm_ba.weight", total_rows)?;
    let mut alpha_bytes = Vec::with_capacity(nv * row_b);
    let mut beta_bytes = Vec::with_capacity(nv * row_b);
    let grp = r * row_b;
    let mut off = 0usize;
    for _ in 0..nk {
        beta_bytes.extend_from_slice(&raw[off..off + grp]);
        off += grp;
        alpha_bytes.extend_from_slice(&raw[off..off + grp]);
        off += grp;
    }
    // `declare_delta_net` pushes `alpha` before `beta`.
    up.upload_owned_scaled(&name, dt, alpha_bytes, nv * c.n_embd)?;
    up.upload_owned_scaled(&name, dt, beta_bytes, nv * c.n_embd)
}

pub(super) fn declare_delta_net(d: &mut Declarer<'_>) -> DeltaW {
    DeltaW {
        qkv: d.wpush(),
        gate: d.wpush(),
        conv1d: d.wpush(),
        alpha: d.wpush(),
        beta: d.wpush(),
        ssm_a: d.wpush(),
        dt_bias: d.wpush(),
        ssm_norm: d.wpush(),
        out: d.wpush(),
    }
}

/// Kimi-Linear KDA recurrent mixer: fused `attn_qkv` or split `attn_q`/`k`/`v`, three
/// per-branch depthwise causal conv weights packed into one f32 `[3 * d_inner, d_conv]` buffer,
/// `ssm_f_a`/`ssm_f_b`/`ssm_beta`/`ssm_a`/`ssm_dt.bias`/`ssm_g_a`/`ssm_g_b`/`ssm_norm`, and
/// `attn_output`.
pub(super) fn upload_kda(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    if up.cx.has_disk_wqkv[l] {
        up.wload_layer(l, "attn_qkv.weight")?;
    } else {
        up.wload_layer(l, "attn_q.weight")?;
        up.wload_layer(l, "attn_k.weight")?;
        up.wload_layer(l, "attn_v.weight")?;
    }
    let kda_di = c.n_head * c.kda_head_dim;
    let part_elems = kda_di * c.ssm_d_conv;
    let mut conv_bytes = Vec::with_capacity(3 * part_elems * std::mem::size_of::<f32>());
    for role in [
        "ssm_conv1d_q.weight",
        "ssm_conv1d_k.weight",
        "ssm_conv1d_v.weight",
    ] {
        let name = blk(l, role);
        let (bytes, dt, numel) = up.read(&[&name])?;
        anyhow::ensure!(
            dt == infr_core::tensor::DType::F32 && numel == part_elems,
            "{name}: expected {part_elems} f32 conv elements, got {numel} {dt:?}"
        );
        conv_bytes.extend_from_slice(&bytes.materialize());
    }
    up.upload_owned(
        &blk(l, "ssm_conv1d_q.weight"),
        infr_core::tensor::DType::F32,
        conv_bytes,
        3 * part_elems,
    )?;
    if c.bailingmoe3 {
        up.wload_layer(l, "ssm_f_a.weight")?;
        up.wload_layer(l, "ssm_beta.weight")?;
        let name = blk(l, "ssm_a");
        let (bytes, dt, numel) = up.read(&[&name])?;
        anyhow::ensure!(
            dt == infr_core::tensor::DType::F32 && numel == c.n_head,
            "{name}: expected {} f32 elements, got {numel} {dt:?}",
            c.n_head
        );
        // `conversion/bailingmoe3.py` stores `+exp(A_log)` and `bailingmoe3.cpp` multiplies
        // `gate * ssm_a` without a minus sign, whereas `Op::Kda` evaluates
        // `lb * sigmoid((-a_coef) * z)`.
        let raw = bytes.materialize();
        let mut negated = Vec::with_capacity(raw.len());
        for &chunk in raw.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            negated.extend_from_slice(&(-v).to_le_bytes());
        }
        up.upload_owned(&name, infr_core::tensor::DType::F32, negated, numel)?;
        up.wload_layer(l, "ssm_dt.bias")?;
        up.wload_layer(l, "ssm_g_a.weight")?;
    } else {
        for name in [
            "ssm_f_a.weight",
            "ssm_f_b.weight",
            "ssm_beta.weight",
            "ssm_a",
            "ssm_dt.bias",
        ] {
            up.wload_layer(l, name)?;
        }
        if c.kimi_k3 {
            up.wload_layer(l, "ssm_g.weight")?;
        } else {
            up.wload_layer(l, "ssm_g_a.weight")?;
            up.wload_layer(l, "ssm_g_b.weight")?;
        }
    }
    for name in ["ssm_norm.weight", "attn_output.weight"] {
        up.wload_layer(l, name)?;
    }
    Ok(())
}

pub(super) fn declare_kda(d: &mut Declarer<'_>, l: usize) -> KdaW {
    let (wq, wk, wv) = if d.cx.has_disk_wqkv[l] {
        (d.wpush(), None, None)
    } else {
        (d.wpush(), Some(d.wpush()), Some(d.wpush()))
    };
    KdaW {
        wq,
        wk,
        wv,
        conv1d: d.wpush(),
        f_a: d.wpush(),
        f_b: (!d.cx.c.bailingmoe3).then(|| d.wpush()),
        beta: d.wpush(),
        ssm_a: d.wpush(),
        dt_bias: d.wpush(),
        g_a: d.wpush(),
        g_b: (!(d.cx.c.kimi_k3 || d.cx.c.bailingmoe3)).then(|| d.wpush()),
        ssm_norm: d.wpush(),
        out: d.wpush(),
    }
}

/// LFM short-convolution layer: in_proj, conv, out_proj and no attention tensor at all.
pub(super) fn upload_short_conv(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    up.wload_layer(l, "shortconv.in_proj.weight")?;
    up.wload_layer(l, "shortconv.conv.weight")?;
    up.wload_layer(l, "shortconv.out_proj.weight")
}

pub(super) fn declare_short_conv(d: &mut Declarer<'_>) -> ShortConvW {
    ShortConvW {
        in_proj: d.wpush(),
        conv: d.wpush(),
        out_proj: d.wpush(),
    }
}

/// `nemotron_h` / `nemotron_h_moe` / `falcon-h1` / `granitehybrid` / `plamo2` Mamba-2 selective
/// state-space mixer weights.
pub(super) fn upload_mamba2(up: &mut Uploader<'_>, l: usize) -> AResult<()> {
    let c = up.cx.c;
    up.wload_layer(l, "ssm_in.weight")?;
    up.wload_layer(l, "ssm_conv1d.weight")?;
    if up.cx.has_ssm_conv_bias[l] {
        up.wload_layer(l, "ssm_conv1d.bias")?;
    }
    if c.plamo2 {
        for name in [
            "ssm_x.weight",
            "ssm_dt.weight",
            "ssm_dt.bias",
            "ssm_a",
            "ssm_d",
            "ssm_dt_norm",
            "ssm_b_norm",
            "ssm_c_norm",
        ] {
            up.wload_layer(l, name)?;
        }
    } else {
        for name in ["ssm_dt.bias", "ssm_a", "ssm_d"] {
            up.wload_layer(l, name)?;
        }
        if up.cx.has_ssm_norm[l] {
            up.wload_layer(l, "ssm_norm.weight")?;
        }
    }
    up.wload_layer(l, "ssm_out.weight")?;
    Ok(())
}

pub(super) fn declare_mamba2(d: &mut Declarer<'_>, l: usize) -> Mamba2W {
    let c = d.cx.c;
    if c.plamo2 {
        return Mamba2W {
            ssm_in: d.wpush(),
            conv1d: d.wpush(),
            conv1d_b: d.cx.has_ssm_conv_bias[l].then(|| d.wpush()),
            ssm_x: Some(d.wpush()),
            ssm_dt: Some(d.wpush()),
            dt_bias: d.wpush(),
            ssm_a: d.wpush(),
            ssm_d: d.wpush(),
            ssm_dt_norm: Some(d.wpush()),
            ssm_b_norm: Some(d.wpush()),
            ssm_c_norm: Some(d.wpush()),
            ssm_norm: None,
            out: d.wpush(),
        };
    }
    Mamba2W {
        ssm_in: d.wpush(),
        conv1d: d.wpush(),
        conv1d_b: d.cx.has_ssm_conv_bias[l].then(|| d.wpush()),
        ssm_x: None,
        ssm_dt: None,
        dt_bias: d.wpush(),
        ssm_a: d.wpush(),
        ssm_d: d.wpush(),
        ssm_dt_norm: None,
        ssm_b_norm: None,
        ssm_c_norm: None,
        ssm_norm: d.cx.has_ssm_norm[l].then(|| d.wpush()),
        out: d.wpush(),
    }
}
