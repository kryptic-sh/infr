//! A model's weights, as two lists that must stay in one order: [`load_weights`] uploads them and
//! [`declare_weights`] declares a graph's handles over the buffers it made. A weight added, removed
//! or moved in one is added, removed or moved in the other.
use crate::seam::weights::{
    AttnW, DeltaW, Dsv4CompW, Dsv4CompressorW, Dsv4IndexerW, Dsv4W, FfnW, HcTriple, IndexerW,
    LayerHcW, LayerW, MixerW, MlaW, MoeSharedW, ShortConvW,
};
use crate::seam::{BindWeight, WBytes};
use crate::Config;
use anyhow::{anyhow, Result as AResult};
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::graph::Graph;
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// What uploading a model's weights reads: the backend and its binder, the file, the model, and
/// the session's choices that decide which tensors go up and how.
pub(super) struct LoadCtx<'a> {
    pub(super) be: &'a dyn Backend,
    pub(super) bind_weight: &'a BindWeight<'a>,
    pub(super) g: &'a Gguf,
    pub(super) c: &'a Config,
    pub(super) has_wv: &'a [bool],
    pub(super) has_wk: &'a [bool],
    pub(super) has_k_norm: &'a [bool],
    pub(super) fuse_qkv: bool,
    pub(super) fuse_gu: bool,
    pub(super) gpu_embed: bool,
    pub(super) untied_lm: bool,
    pub(super) gpu_ple: bool,
}

/// What declaring a graph's weight handles reads: what the upload recorded and chose, in the same
/// terms, and the two facts of the graph being built that add to it.
pub(super) struct DeclareCtx<'a> {
    pub(super) c: &'a Config,
    pub(super) wspecs: &'a [(DType, usize)],
    pub(super) layer_has_epb: &'a [bool],
    pub(super) has_wv: &'a [bool],
    pub(super) has_wk: &'a [bool],
    pub(super) has_k_norm: &'a [bool],
    pub(super) fuse_qkv: bool,
    pub(super) fuse_gu: bool,
    pub(super) gpu_embed: bool,
    pub(super) untied_lm: bool,
    pub(super) gpu_ple: bool,
    pub(super) gpu_sc: Option<bool>,
    pub(super) batch: usize,
}

/// The weight handles of one graph (`declare_weights`).
pub(super) struct Declared {
    pub(super) weights: Vec<TensorId>,
    pub(super) lw: Vec<LayerW>,
    pub(super) w_out_norm: TensorId,
    pub(super) w_lm: TensorId,
    pub(super) hc_head: Option<HcTriple>,
    pub(super) w_embd: Option<TensorId>,
    pub(super) w_ple: Option<TensorId>,
    pub(super) sc_pre_norm_id: Option<TensorId>,
    pub(super) sc_gate_id: Option<TensorId>,
    pub(super) sc_up_id: Option<TensorId>,
    pub(super) sc_down_id: Option<TensorId>,
    pub(super) sc_embt_id: Option<TensorId>,
    pub(super) mp_w: Option<TensorId>,
    pub(super) pn_w: Option<TensorId>,
    pub(super) v_ones: Option<TensorId>,
    pub(super) router_ones: Option<TensorId>,
    pub(super) qk_ones: Option<TensorId>,
    pub(super) hc_ones: Option<TensorId>,
    pub(super) mla_q_gain: Option<TensorId>,
    pub(super) ix_q_gain: Option<TensorId>,
    pub(super) hadamard: Option<crate::hadamard::HadamardOps>,
    pub(super) exl3_signs: std::collections::HashMap<TensorId, (TensorId, TensorId)>,
}

/// What [`load_weights`] uploaded.
pub(super) struct Loaded {
    /// The weight buffers, in the order [`declare_weights`] declares them.
    pub(super) wbufs: Vec<Box<dyn Buffer>>,
    /// Each buffer's (dtype, numel).
    pub(super) wspecs: Vec<(DType, usize)>,
    /// Which layers carry a router bias.
    pub(super) layer_has_epb: Vec<bool>,
}

/// Upload every weight the forward reads, in the order [`declare_weights`] declares them.
pub(super) fn load_weights(cx: &LoadCtx<'_>) -> AResult<Loaded> {
    let LoadCtx {
        be,
        bind_weight,
        g,
        c,
        has_wv,
        has_wk,
        has_k_norm,
        fuse_qkv,
        fuse_gu,
        gpu_embed,
        untied_lm,
        gpu_ple,
    } = *cx;
    let ne = c.n_embd;
    let npl = c.n_embd_per_layer;
    let e2b = c.n_embd_per_layer > 0;
    let qk_norm = c.qk_norm;
    let gemma4 = c.gemma4;
    let max_hd = c.max_head_dim();
    let exl3_mode = crate::seam::exl3::weight_mode(be.name(), be.capabilities().exl3, c, g)?;
    // ── upload weights in their NATIVE GGUF dtype (no host pre-dequant — the backend dequants
    //    lazily in `bytes_to_f32`, so a quant weight occupies ~quant size, not 8× f32). `wspecs`
    //    records each (dtype, numel) so `declare_weights` can declare the handle with the matching
    //    dtype; its order MUST equal the `g.weight()` order in [`declare_weights`]. ──
    let mut wbufs: Vec<Box<dyn Buffer>> = Vec::new();
    let mut wspecs: Vec<(DType, usize)> = Vec::new();
    let mut layer_has_epb = vec![false; c.n_layer];
    // Load one weight (zero-copy mmap slice — no alloc, no memcpy) or CONCATENATE several into
    // one owned buffer (the combined gate+up upload; same dtype, row-major concat of [nff, ne]
    // tensors = a valid [k*nff, ne] tensor). Records the native dtype + element count so
    // `declare_weights` declares the handle to match.
    // NEOX→NORM row permute (qwen2, `Config::permute_qk_neox`): qwen2's GGUF keeps attn_q/attn_k
    // in the HF rotate-half order (the converter only permutes llama-arch), but the no-qknorm
    // path's `Op::Rope` is the INTERLEAVED rotation. Reordering each head's rows at load —
    // new[2p] = old[p], new[2p+1] = old[p + rd/2], dims past rope_dim pass through — makes NORM
    // rope over the permuted projections equal NEOX over the originals (llama.cpp's convert-time
    // permute), with no kernel variant on any backend. Row reorder is quant-block-safe (blocks
    // run along the input dim, whole rows move). Returns the head count for a q/k tensor, or
    // None (no permute).
    let qk_perm_heads = |name: &str| -> Option<usize> {
        if !c.permute_qk_neox {
            return None;
        }
        if name.ends_with("attn_q.weight") || name.ends_with("attn_q.bias") {
            Some(c.n_head)
        } else if name.ends_with("attn_k.weight") || name.ends_with("attn_k.bias") {
            Some(c.n_kv)
        } else {
            None
        }
    };
    let permute_rows = |src: &[u8], heads: usize, row_b: usize| -> AResult<Vec<u8>> {
        permute_neox_rows(src, heads, c.head_dim, c.rope_dim, row_b)
    };
    // The EXL3 linears kept as packed trellis, in upload order: each gets its two rotation
    // sign vectors after every other weight (`declare_weights` declares them in the same order).
    let mut native_names: Vec<String> = Vec::new();
    let mut wload = |names: &[&str]| -> AResult<()> {
        // Found AND the shape the graph will index it as: a mismatch is refused here, naming
        // both shapes, rather than read out of bounds by the first forward pass.
        let info = |name: &str| {
            let mut t = g
                .tensors()
                .iter()
                .find(|t| t.name == name)
                .cloned()
                .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
            // An EXL3 weight is stored padded; it is loaded at its real shape.
            if t.dtype == DType::Exl3 {
                t.shape = crate::seam::exl3::real_shape(c, name, g)?.to_vec();
            }
            crate::seam::wshape::check_weight_shape(c, name, &t.shape)?;
            Ok::<_, anyhow::Error>(t)
        };
        // Bytes-per-row for the permute: a weight row is `n_embd` elements of the tensor's
        // dtype (block-aligned); a bias "row" is one f32.
        let row_bytes = |name: &str, dt: DType| -> usize {
            if name.ends_with(".bias") {
                4
            } else {
                infr_gguf::nbytes(dt, c.n_embd)
            }
        };
        let first_dtype = info(names[0])?.dtype;
        let (bytes, dt, numel) = if first_dtype == DType::Exl3
            && crate::seam::exl3::takes_trellis(exl3_mode, names[0])
        {
            // A native EXL3 linear keeps its packed trellis: the graph rotates around it
            // (`exl3::Rotations`) and each linear has its own `suh` and `svh`, so there
            // is no fused group, and a q/k row permute cannot be applied to packed tiles.
            let [name] = names else {
                return Err(anyhow!("native EXL3 weights are not fused: {names:?}"));
            };
            if qk_perm_heads(name).is_some() {
                return Err(anyhow!(
                    "{name}: this model permutes q and k rows at load, which a packed EXL3 \
                     trellis cannot take; set `exl3.native` to false to run its dense F16 \
                     weights"
                ));
            }
            let numel = info(name)?.shape.iter().product();
            let tb = g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?;
            native_names.push((*name).to_string());
            (WBytes::Mmap(tb), DType::Exl3, numel)
        } else if matches!(first_dtype, DType::I2S | DType::Exl3) {
            // BitNet i2_s carries a per-TENSOR trailing f32 scale and an interleaved 128-group
            // packing (see `DType::I2S`) — neither composes with the per-row weight streaming
            // the seam does (permute_rows / row_bytes / the CPU Op::Linear all assume one quant
            // block per weight row, and the GPU has no i2_s kernel). Host-dequant to f16 ONCE
            // here; every downstream stage then treats it as a plain f16 weight. The f16
            // footprint (numel*2) is exactly what `weights::tensor_resident_bytes` prices
            // for `I2S`, so the VRAM budget stays honest. An EXL3 trellis (`DType::Exl3`) is
            // not a row format either, and is dequantized the same way, in the dtype the
            // backend's EXL3 mode names (`exl3::weight_mode`, which has refused a backend
            // with none before the first upload).
            let mut cat: Vec<u8> = Vec::new();
            let mut numel = 0usize;
            let mut dense_dt = DType::F16;
            for name in names {
                let i = info(name)?;
                if i.dtype != first_dtype {
                    return Err(anyhow!("wload concat dtype mismatch: {names:?}"));
                }
                numel += i.shape.iter().product::<usize>();
                let f16: Vec<u8> = if first_dtype == DType::Exl3 {
                    let (bytes, dt) = crate::seam::exl3::dense(c, name, g, exl3_mode)?;
                    dense_dt = dt;
                    bytes
                } else {
                    let tb = g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?;
                    let f32v = crate::dequant_block(DType::I2S, &tb).map_err(|e| anyhow!("{e}"))?;
                    f32v.iter()
                        .flat_map(|&x| infr_gguf::dequant::f32_to_f16_sat(x).to_le_bytes())
                        .collect()
                };
                match qk_perm_heads(name) {
                    Some(heads) => cat.extend_from_slice(&permute_rows(
                        &f16,
                        heads,
                        row_bytes(name, dense_dt),
                    )?),
                    None => cat.extend_from_slice(&f16),
                }
            }
            (WBytes::Owned(cat), dense_dt, numel)
        } else if let [name] = names {
            let i = info(name)?;
            // MLA absorbed-form weights: the `mla` kernels (Vulkan/Metal) read wk_b/wv_b as
            // PLAIN f32, but GGUFs carry them quantized (Q5_0/Q4K on V2-Lite). Host-dequant to
            // f32 ONCE here — the same reason the I2S branch above dequants to f16 (no native
            // dequant kernel). Without this the kernel indexes ~1M floats into a ~1/5-size
            // quantized buffer → OOB GPU fault → device lost.
            // The depthwise conv kernels (qwen35's `ssm_conv1d`, LFM's `shortconv.conv`) are
            // read as plain f32 by every GPU conv shader too, so a file that stores one in
            // f16 or bf16 is widened here the same way. So are biases, which Vulkan's
            // `add_bias.comp` and the q/k row permute below read as f32: llama.cpp's
            // converter writes every 1-D tensor as F32, but a safetensors directory keeps
            // the checkpoint's bf16. The norm weights are the same case: the GPU norm
            // kernels read them as plain f32 (`check_norm_weights_f32` refuses anything
            // else), and a directory keeps them f16 or bf16.
            let f32_wide = i.dtype != DType::F32
                && (name.ends_with("ssm_conv1d.weight")
                    || name.ends_with("shortconv.conv.weight")
                    || name.ends_with(".bias")
                    || is_norm_weight(name));
            if f32_wide
                || c.deepseek2
                    && (name.ends_with("attn_k_b.weight") || name.ends_with("attn_v_b.weight"))
            {
                let tb = g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?;
                let numel = i.shape.iter().product();
                let bytes = widen_to_f32_bytes(i.dtype, &tb)?;
                let bytes = match qk_perm_heads(name) {
                    Some(heads) => permute_rows(&bytes, heads, row_bytes(name, DType::F32))?,
                    None => bytes,
                };
                (WBytes::Owned(bytes), DType::F32, numel)
            } else {
                let tb = g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?;
                let numel = i.shape.iter().product();
                match qk_perm_heads(name) {
                    Some(heads) => {
                        let rb = row_bytes(name, i.dtype);
                        (WBytes::Owned(permute_rows(&tb, heads, rb)?), i.dtype, numel)
                    }
                    None => (WBytes::Mmap(tb), i.dtype, numel),
                }
            }
        } else {
            // A fused group (qkv, gate+up). Its components are handed over as VIEWS, not as a
            // concatenated buffer: a binder that pages or streams the group registers their
            // file ranges and never wants the bytes, and materializing here would build — and
            // fault in — a multi-MB copy per group only to drop it. `WBytes::materialize` joins
            // them for the binders that do read bytes.
            //
            // A permuted component (qwen2 q/k) is a load-time REWRITE with no on-disk form, so
            // any group containing one falls back to the owned concat.
            let mut parts = Vec::with_capacity(names.len());
            let mut numel = 0usize;
            let mut permuted = false;
            let dt = info(names[0])?.dtype;
            for name in names {
                let i = info(name)?;
                if i.dtype != dt {
                    return Err(anyhow!("wload concat dtype mismatch: {names:?}"));
                }
                numel += i.shape.iter().product::<usize>();
                parts.push(g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?);
                permuted |= qk_perm_heads(name).is_some();
            }
            if !permuted {
                (WBytes::Concat(parts), dt, numel)
            } else {
                let mut cat = Vec::new();
                for (name, tb) in names.iter().zip(&parts) {
                    match qk_perm_heads(name) {
                        Some(heads) => {
                            cat.extend_from_slice(&permute_rows(tb, heads, row_bytes(name, dt))?)
                        }
                        None => cat.extend_from_slice(tb),
                    }
                }
                (WBytes::Owned(cat), dt, numel)
            }
        };
        // bind_weight returns the EFFECTIVE dtype the buffer holds (the GPU binder may convert float
        // weights to f16), so the graph declares the handle to match what the backend will read.
        let (buf, eff_dt) = bind_weight(names[0], bytes, dt, numel)?;
        wbufs.push(buf);
        wspecs.push((eff_dt, numel));
        Ok(())
    };
    for l in 0..c.n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        // qwen35 gated-DeltaNet linear-attention layer (see docs/models/qwen35.md): a wholly different
        // mixer, no q/k/v/qk_norm/attn_output/bias at all. `false` for every non-qwen35 model.
        let is_delta = c.qwen35 && !c.is_qwen35_attn_layer(l);
        // LFM short-convolution layer: in_proj, conv, out_proj and no attention tensor at all.
        let is_sc = c.is_shortconv_layer(l);
        let is_mla = c.deepseek2;
        // DeepSeek V4: neither MLA nor plain attention — single-head MQA KV, a low-rank grouped
        // output projection, attention sinks, hyper-connections and up to two compressor blocks
        // per layer. `false` for every other arch. See docs/models/deepseek-v4.md
        // § "What V4 changes".
        let is_dsv4 = c.deepseek4;
        wload(&[&p("attn_norm.weight")])?;
        if is_mla {
            // MLA: wq_a → q_a_norm → wq_b (or wq for lite), wkv_a_mqa, kv_a_norm, wk_b, wv_b, wo.
            if !c.is_lite {
                wload(&[&p("attn_q_a.weight")])?;
                wload(&[&p("attn_q_a_norm.weight")])?;
            }
            wload(&[&p(if c.is_lite {
                "attn_q.weight"
            } else {
                "attn_q_b.weight"
            })])?;
            wload(&[&p("attn_kv_a_mqa.weight")])?;
            wload(&[&p("attn_kv_a_norm.weight")])?;
            wload(&[&p("attn_k_b.weight")])?;
            wload(&[&p("attn_v_b.weight")])?;
            wload(&[&p("attn_output.weight")])?;
            if c.deepseek32 {
                // DeepSeek V3.2 lightning indexer (docs/models/deepseek.md § Stage 3), on EVERY
                // layer — `deepseek32.cpp::load_arch_tensors` creates these five outside the
                // dense-lead/MoE branch, so a dense-lead layer carries them too. `k_norm` is a
                // mean-centred LayerNorm, hence a bias tensor alongside the weight under the
                // one GGUF name (the shape of `docs/models/deepseek.md`
                // § "Questions that were open", item 8, and the reason both are listed).
                wload(&[&p("indexer.k_norm.weight")])?;
                wload(&[&p("indexer.k_norm.bias")])?;
                wload(&[&p("indexer.proj.weight")])?;
                wload(&[&p("indexer.attn_k.weight")])?;
                wload(&[&p("indexer.attn_q_b.weight")])?;
            }
        } else if is_dsv4 {
            // `deepseek4.cpp::load_arch_tensors`, in its order. The Q path is deepseek2's LoRA
            // triple verbatim; everything after it is V4's own.
            wload(&[&p("attn_sinks.weight")])?;
            wload(&[&p("attn_q_a.weight")])?;
            wload(&[&p("attn_q_a_norm.weight")])?;
            wload(&[&p("attn_q_b.weight")])?;
            // ONE KV head for every query head (MQA): `attn_kv` is `[n_embd, head_dim]`, not a
            // per-head bank. `attn_kv_a_norm` is `LLM_TENSOR_ATTN_KV_NORM`, which shares its
            // on-disk name with deepseek2's `LLM_TENSOR_ATTN_KV_A_NORM` (docs/models/deepseek.md open
            // question 8) — two enum values, one string, and no way to tell them apart on disk.
            wload(&[&p("attn_kv.weight")])?;
            wload(&[&p("attn_kv_a_norm.weight")])?;
            // Low-rank GROUPED output projection: `wo_a` over `o_group_count` groups, then
            // `wo_b` back to n_embd. There is no single `attn_output` here.
            wload(&[&p("attn_output_a.weight")])?;
            wload(&[&p("attn_output_b.weight")])?;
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
                wload(&[&p(name)])?;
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
                    wload(&[&p(name)])?;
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
                    wload(&[&p(name)])?;
                }
            }
        } else if is_delta {
            wload(&[&p("attn_qkv.weight")])?;
            wload(&[&p("attn_gate.weight")])?;
            wload(&[&p("ssm_conv1d.weight")])?;
            wload(&[&p("ssm_alpha.weight")])?;
            wload(&[&p("ssm_beta.weight")])?;
            wload(&[&p("ssm_a")])?;
            wload(&[&p("ssm_dt.bias")])?;
            wload(&[&p("ssm_norm.weight")])?;
            wload(&[&p("ssm_out.weight")])?;
        } else if is_sc {
            wload(&[&p("shortconv.in_proj.weight")])?;
            wload(&[&p("shortconv.conv.weight")])?;
            wload(&[&p("shortconv.out_proj.weight")])?;
        } else if fuse_qkv {
            wload(&[
                &p("attn_q.weight"),
                &p("attn_k.weight"),
                &p("attn_v.weight"),
            ])?;
        } else {
            wload(&[&p("attn_q.weight")])?;
            if has_wk[l] {
                wload(&[&p("attn_k.weight")])?;
            }
            if has_wv[l] {
                wload(&[&p("attn_v.weight")])?;
            }
        }
        // Qwen2/2.5 q/k/v projection biases (small f32 [out_f] vectors). Loaded AFTER the q/k/v
        // weights so the upload order matches the `wpush` order below.
        if c.qkv_bias {
            wload(&[&p("attn_q.bias")])?;
            wload(&[&p("attn_k.bias")])?;
            wload(&[&p("attn_v.bias")])?;
        }
        if qk_norm && !is_delta && !is_sc && !is_mla {
            wload(&[&p("attn_q_norm.weight")])?;
            if has_k_norm[l] {
                wload(&[&p("attn_k_norm.weight")])?;
            }
        }
        // V4's output projection is the low-rank `attn_output_a`/`_b` pair loaded above; it has
        // no single `attn_output` tensor, so it is excluded here alongside MLA and DeltaNet.
        if !is_delta && !is_sc && !is_mla && !is_dsv4 {
            wload(&[&p("attn_output.weight")])?;
        }
        // LFM3's per-head output gate on every attention layer.
        if c.lfm3 && !is_sc {
            wload(&[&p("attn_gate.weight")])?;
        }
        // bitnet SubLN: the attention-output RMSNorm sits BETWEEN the attention op and `wo` in
        // the graph, but load order is arbitrary as long as `wpush` mirrors it — kept right
        // after `attn_output` (its logical neighbor). `[n_embd]`, resident (small f32 norm).
        if c.sub_norm && !is_delta {
            wload(&[&p("attn_sub_norm.weight")])?;
        }
        if c.sandwich_norm {
            wload(&[&p("post_attention_norm.weight")])?;
        }
        // qwen35 names its post-mixer/pre-FFN norm `post_attention_norm.weight` on BOTH layer
        // kinds (not `ffn_norm.weight`) — same role (`lw.ffn_norm`), different tensor name.
        let ffn_norm_name = if c.qwen35 {
            "post_attention_norm.weight"
        } else {
            "ffn_norm.weight"
        };
        wload(&[&p(ffn_norm_name)])?;
        if c.dual_moe() {
            // Dual FFN: dense GeGLU (n_ff=2112) ∥ 128-expert MoE (fused gate_up_exps + a
            // per-expert down scale), summed — see docs/models/diffusion-gemma.md's FFN wiring. Shared
            // by diffusion-gemma and the autoregressive gemma4 MoE (26B-A4B); identical tensors.
            // `fuse_gu`: one concatenated [2*nff,ne] gate+up tensor (see the comment at its
            // definition) instead of two separate n_ff=2112 tensors.
            if fuse_gu {
                wload(&[&p("ffn_gate.weight"), &p("ffn_up.weight")])?;
            } else {
                wload(&[&p("ffn_gate.weight")])?;
                wload(&[&p("ffn_up.weight")])?;
            }
            wload(&[&p("ffn_down.weight")])?;
            wload(&[&p("post_ffw_norm_1.weight")])?;
            wload(&[&p("pre_ffw_norm_2.weight")])?;
            wload(&[&p("ffn_gate_inp.weight")])?;
            wload(&[&p("ffn_gate_inp.scale")])?;
            wload(&[&p("ffn_gate_up_exps.weight")])?;
            wload(&[&p("ffn_down_exps.weight")])?;
            wload(&[&p("ffn_down_exps.scale")])?;
            wload(&[&p("post_ffw_norm_2.weight")])?;
        } else if c.moe.is_some() && c.is_moe_layer(l) {
            // qwen3moe / qwen35moe / llama4 / deepseek / ernie4_5-moe (MoE layer): router +
            // stacked per-expert gate/up/down banks. The dense layers `Config::is_moe_layer`
            // leaves out (a leading dense block, or off the interleave step) fall through to
            // the dense branches below.
            wload(&[&p("ffn_gate_inp.weight")])?;
            wload(&[&p("ffn_gate_exps.weight")])?;
            wload(&[&p("ffn_up_exps.weight")])?;
            wload(&[&p("ffn_down_exps.weight")])?;
            // Optional per layer where the reference loads it so (`Config::optional_router_bias`:
            // deepseek2, ernie4_5-moe).
            if c.optional_router_bias {
                let ep_name = p("exp_probs_b.bias");
                if g.tensors().iter().any(|t| t.name == ep_name) {
                    wload(&[&ep_name])?;
                    layer_has_epb[l] = true;
                }
            }
            if c.deepseek4 {
                // Hash-routed MoE: the first `hash_layer_count` layers pick their experts from
                // a token-id → expert-id table INSTEAD of scoring the router bias, so the two
                // tensors are mutually exclusive per layer — `deepseek4.cpp` creates exactly
                // one of them. A V4 file is not optional about either (unlike deepseek2's
                // `exp_probs_b`, which the pre-V3 GGUFs simply do not have).
                if c.is_hash_moe_layer(l) {
                    wload(&[&p("ffn_gate_tid2eid.weight")])?;
                } else {
                    wload(&[&p("exp_probs_b.bias")])?;
                    layer_has_epb[l] = true;
                }
            }
            if c.shexp_ff > 0 {
                // Shared expert (qwen35moe / llama4): a dense SwiGLU FFN alongside the routed
                // bank. qwen35moe gates it by a per-token sigmoid (`ffn_gate_inp_shexp`); llama4
                // has no gate tensor and sums it in plain — see `FfnW::Moe`'s `shexp` field.
                if c.shexp_gated {
                    wload(&[&p("ffn_gate_inp_shexp.weight")])?;
                }
                wload(&[&p("ffn_gate_shexp.weight")])?;
                wload(&[&p("ffn_up_shexp.weight")])?;
                wload(&[&p("ffn_down_shexp.weight")])?;
            }
        } else if fuse_gu {
            wload(&[&p("ffn_gate.weight"), &p("ffn_up.weight")])?;
            wload(&[&p("ffn_down.weight")])?;
        } else {
            wload(&[&p("ffn_gate.weight")])?;
            wload(&[&p("ffn_up.weight")])?;
            wload(&[&p("ffn_down.weight")])?;
        }
        // bitnet SubLN: the FFN-intermediate RMSNorm (`[n_ff]`) applied BEFORE `ffn_down` in the
        // graph; loaded here to mirror the `wpush` order below. Only bitnet is dense-gated AND
        // `sub_norm`, so this never fires on a MoE/dual-FFN layer.
        if c.sub_norm {
            wload(&[&p("ffn_sub_norm.weight")])?;
        }
        if c.sandwich_norm {
            wload(&[&p("post_ffw_norm.weight")])?;
        }
        if e2b {
            // gemma4 E2B per-layer input-embedding application weights.
            wload(&[&p("inp_gate.weight")])?;
            wload(&[&p("proj.weight")])?;
            wload(&[&p("post_norm.weight")])?;
        }
    }
    // Globals: output_norm, lm_head. lm_head = `output.weight`, or (tied) the quantized
    // `token_embd.weight` mapped from the mmap and dequantized per-row by `Op::Linear` — same f32
    // values as the host `token_embd`, but zero-copy.
    wload(&["output_norm.weight"])?;
    if g.tensors().iter().any(|t| t.name == "output.weight") {
        wload(&["output.weight"])?;
    } else {
        wload(&["token_embd.weight"])?;
    }
    // DeepSeek V4's hyper-connection HEAD: the model-level triple that collapses the `hc_mult`
    // parallel residual streams back to one vector before `output_norm`. Model-level, not
    // per-layer (`output_hc_*`, no `blk.` prefix) — same standing as `output_norm`/`output`
    // above, which is why they load here rather than in the layer loop.
    if c.deepseek4 {
        wload(&["output_hc_fn.weight"])?;
        wload(&["output_hc_base.weight"])?;
        wload(&["output_hc_scale.weight"])?;
    }
    // GPU embed gather: untied models upload the quantized token_embd as one extra weight
    // slot (tied models reuse the lm_head slot above — same tensor). Order-sensitive:
    // mirrors `declare_weights`'s `w_embd` wpush, right after `w_lm`.
    if gpu_embed && untied_lm {
        wload(&["token_embd.weight"])?;
    } else if untied_lm {
        // Host-only embedding path (e.g. CPU backend with an untied `output.weight`):
        // `wload` never uploads `token_embd.weight`, so validate its shape here rather
        // than waiting for the first host gather.
        let t = g
            .tensors()
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .ok_or_else(|| anyhow!("tensor not found: token_embd.weight"))?;
        crate::seam::wshape::check_weight_shape(c, "token_embd.weight", &t.shape)?;
    }
    // gemma4-E2B on-device per-layer gather: the (large, quantized) per-layer token
    // embedding table. Mirrors `declare_weights`'s `w_ple` wpush.
    if gpu_ple {
        wload(&["per_layer_token_embd.weight"])?;
    }
    // diffusion-gemma: top-level self-conditioning gated MLP. LOADED (occupies a weight-buffer
    // slot like any other tensor) but NOT READ by any Op this phase — Phase 1 is the
    // encoder-only causal prefill, which runs with self-conditioning permanently off (see
    // docs/models/diffusion-gemma.md); the canvas denoise graph (Phase 2+) is the first reader.
    // Loaded BEFORE the e2b block (mutually exclusive with it — no model is both) so the
    // `debug_assert_eq!` below, which indexes `wspecs` directly, isn't straddled by a later
    // `wload` call (the closure's mutable borrow of `wspecs` would conflict with that read).
    if c.diffusion_gemma {
        wload(&["self_cond_pre_norm.weight"])?;
        wload(&["self_cond_gate.weight"])?;
        wload(&["self_cond_up.weight"])?;
        wload(&["self_cond_down.weight"])?;
    }
    // gemma4 E2B: the per-layer input-embedding projection weights, native-uploaded like any
    // other weight (model_proj stays bf16 — the seam's native bf16 GEMV/GEMM reads it directly;
    // proj_norm is f32). The GPU graph prologue (in `emit_prologue`) runs the GEMV + RMSNorm
    // that used to be a host loop. Declared here (in upload order) — `declare_weights` pushes the
    // matching handles right after `w_lm`/before `v_ones`.
    if e2b {
        wload(&["per_layer_model_proj.weight"])?;
        wload(&["per_layer_proj_norm.weight"])?;
        // Sanity-check the two uploads landed with the shapes the GPU prologue assumes
        // (model_proj is `[n_layer*npl, n_embd]`, proj_norm is `[npl]`).
        debug_assert_eq!(wspecs[wspecs.len() - 2].1, c.n_layer * npl * ne);
        debug_assert_eq!(wspecs[wspecs.len() - 1].1, npl);
    }
    // gemma4 weightless per-head V-norm = `QkNorm` with a unit weight (out = x/rms). One ones-vector
    // of the max head dim serves every layer (a narrower layer reads its leading prefix).
    if gemma4 {
        let ones = vec![1.0f32; max_hd];
        let b = be
            .alloc(ones.len() * 4, BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
            .map_err(|e| anyhow!("{e}"))?;
        wbufs.push(b);
        wspecs.push((DType::F32, max_hd));
    }
    // dual-FFN MoE (diffusion-gemma / gemma4 26B-A4B): weightless FULL-WIDTH (ne-wide) RMSNorm
    // for the MoE router's own input (`rmsnorm_noscale(attn_out)`, see the graph-build wiring) —
    // a SEPARATE ones-vector from `v_ones` above (that one's per-HEAD width `max_hd`; this is
    // the whole residual width).
    if c.dual_moe() {
        let ones = vec![1.0f32; ne];
        let b = be
            .alloc(ones.len() * 4, BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
            .map_err(|e| anyhow!("{e}"))?;
        wbufs.push(b);
        wspecs.push((DType::F32, ne));
    }
    // llama4 `Llama4TextL2Norm`: a WEIGHTLESS per-head RMS/L2-norm on Q and K after rope (rope
    // layers only) = `QkNorm` with a unit weight. One `head_dim`-wide ones-vector serves every
    // rope layer (see the matching `qk_ones` handle in `declare_weights`).
    if c.kq_l2norm {
        let ones = vec![1.0f32; c.head_dim];
        let b = be
            .alloc(ones.len() * 4, BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
            .map_err(|e| anyhow!("{e}"))?;
        wbufs.push(b);
        wspecs.push((DType::F32, c.head_dim));
    }
    // DeepSeek V4: a weightless RMSNorm over the FLATTENED `hc_mult * n_embd` widened residual
    // row is what feeds every hyper-connection mixing matmul (llama.cpp calls bare
    // `ggml_rms_norm` there). `Op::RmsNorm` requires a weight, so — exactly like the three
    // ones-vectors above — one `hc_mult*n_embd`-wide vector of 1.0 serves all of them
    // (`x * s * 1.0 == x * s` in IEEE). See the matching `hc_ones` handle in `declare_weights`.
    if c.deepseek4 {
        let ones = vec![1.0f32; c.hc_mult * ne];
        let b = be
            .alloc(ones.len() * 4, BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
            .map_err(|e| anyhow!("{e}"))?;
        wbufs.push(b);
        wspecs.push((DType::F32, c.hc_mult * ne));
    }
    // DeepSeek MLA whose YaRN magnitude is not 1: the query rotary gain rows (see
    // `mla_q_rope_gain_rows`, and the matching `mla_q_gain` / `ix_q_gain` handles in
    // `declare_weights`).
    if let Some(gain) = mla_q_rope_gain(c) {
        for row in mla_q_rope_gain_rows(c, gain) {
            let b = be
                .alloc(row.len() * 4, BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(b.as_ref(), bytemuck::cast_slice(&row))
                .map_err(|e| anyhow!("{e}"))?;
            wbufs.push(b);
            wspecs.push((DType::F32, row.len()));
        }
    }
    // Prism `prism.hadamard`: one scaled sign vector per transformed input width
    // (`crate::hadamard`, and the matching `hadamard` handles in `declare_weights`).
    if let Some(h) = &c.hadamard {
        for v in h.widths().iter().map(|&w| h.scaled_signs(w)) {
            let b = be
                .alloc(v.len() * 4, BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(b.as_ref(), bytemuck::cast_slice(&v))
                .map_err(|e| anyhow!("{e}"))?;
            wbufs.push(b);
            wspecs.push((DType::F32, v.len()));
        }
    }
    // The native EXL3 linears' rotation signs: `suh`, then `svh / 128`, per linear in upload
    // order (`crate::seam::exl3::rotation_signs`; the matching handles are in [`declare_weights`]).
    for name in &native_names {
        let (suh, svh) = crate::seam::exl3::rotation_signs(name, g)?;
        for v in [suh, svh] {
            let b = be
                .alloc(v.len() * 4, BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(b.as_ref(), bytemuck::cast_slice(&v))
                .map_err(|e| anyhow!("{e}"))?;
            wbufs.push(b);
            wspecs.push((DType::F32, v.len()));
        }
    }
    Ok(Loaded {
        wbufs,
        wspecs,
        layer_has_epb,
    })
}

/// Declare the weight handles of one graph, in the order [`load_weights`] uploaded them.
pub(super) fn declare_weights(g: &mut Graph, cx: &DeclareCtx<'_>) -> Declared {
    let DeclareCtx {
        c,
        wspecs,
        layer_has_epb,
        has_wv,
        has_wk,
        has_k_norm,
        fuse_qkv,
        fuse_gu,
        gpu_embed,
        untied_lm,
        gpu_ple,
        gpu_sc,
        batch,
    } = *cx;
    let ne = c.n_embd;
    let e2b = c.n_embd_per_layer > 0;
    let qk_norm = c.qk_norm;
    let gemma4 = c.gemma4;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    // Weights — declared in the SAME order as the upload loop, pulling (dtype, numel) from
    // `wspecs` so each handle carries its native GGUF dtype (the backend dequants on read).
    // `wpush` records the handle in the flat `weights` list (for binding) and returns it.
    let mut weights: Vec<TensorId> = Vec::new();
    let mut wi = 0usize;
    let mut wpush = |g: &mut Graph, weights: &mut Vec<TensorId>| -> TensorId {
        let (dt, n) = wspecs[wi];
        wi += 1;
        let id = g.weight(TensorDesc::new(vec![n], dt));
        weights.push(id);
        id
    };
    let mut lw: Vec<LayerW> = Vec::new();
    for l in 0..c.n_layer {
        let attn_norm = wpush(g, &mut weights);
        // qwen35 gated-DeltaNet layer: 9 mixer weights, no q/k/v/qk_norm/bias/wo at all (mirrors
        // the `wload` skip above). `is_delta` is `false` for every non-qwen35 model.
        let is_delta = c.qwen35 && !c.is_qwen35_attn_layer(l);
        let is_sc = c.is_shortconv_layer(l);
        let is_mla = c.deepseek2;
        let mut mixer = if c.deepseek4 {
            // EXACT order of `wload`'s `is_dsv4` arm — `wpush` consumes `wspecs` sequentially,
            // so one handle out of place binds every later weight in the model one buffer off,
            // silently. The two hyper-connection triples are pushed right after `wo_b` for the
            // same reason (they upload there), even though they are not mixer weights.
            MixerW::Dsv4(Dsv4W {
                sinks: wpush(g, &mut weights),
                wq_a: wpush(g, &mut weights),
                q_a_norm: wpush(g, &mut weights),
                wq_b: wpush(g, &mut weights),
                wkv: wpush(g, &mut weights),
                wkv_norm: wpush(g, &mut weights),
                wo_a: wpush(g, &mut weights),
                wo_b: wpush(g, &mut weights),
                // Declared after the hyper-connection triples below, in upload order.
                comp: None,
            })
        } else if is_mla {
            let (wq_a, q_a_norm) = if c.is_lite {
                (None, None)
            } else {
                (Some(wpush(g, &mut weights)), Some(wpush(g, &mut weights)))
            };
            let wq_b = wpush(g, &mut weights);
            let wkv_a_mqa = wpush(g, &mut weights);
            let kv_a_norm = wpush(g, &mut weights);
            let wk_b = wpush(g, &mut weights);
            let wv_b = wpush(g, &mut weights);
            let wo = wpush(g, &mut weights);
            // DeepSeek V3.2's five lightning-indexer slots, in the SAME order as the `wload`
            // arm above — `wpush` consumes `wspecs` SEQUENTIALLY, so a missing or reordered
            // declaration here would bind every later weight in the layer one buffer off,
            // silently.
            let indexer = c.deepseek32.then(|| IndexerW {
                k_norm: wpush(g, &mut weights),
                k_norm_b: wpush(g, &mut weights),
                proj: wpush(g, &mut weights),
                attn_k: wpush(g, &mut weights),
                attn_q_b: wpush(g, &mut weights),
            });
            MixerW::Mla(MlaW {
                wq_a,
                q_a_norm,
                wq_b,
                wkv_a_mqa,
                kv_a_norm,
                wk_b,
                wv_b,
                wo,
                indexer,
            })
        } else if is_delta {
            let qkv = wpush(g, &mut weights);
            let gate = wpush(g, &mut weights);
            let conv1d = wpush(g, &mut weights);
            let alpha = wpush(g, &mut weights);
            let beta = wpush(g, &mut weights);
            let ssm_a = wpush(g, &mut weights);
            let dt_bias = wpush(g, &mut weights);
            let ssm_norm = wpush(g, &mut weights);
            let out = wpush(g, &mut weights);
            MixerW::DeltaNet(DeltaW {
                qkv,
                gate,
                conv1d,
                alpha,
                beta,
                ssm_a,
                dt_bias,
                ssm_norm,
                out,
            })
        } else if is_sc {
            // `wload`'s `is_sc` arm: in_proj, conv, out_proj.
            MixerW::ShortConv(ShortConvW {
                in_proj: wpush(g, &mut weights),
                conv: wpush(g, &mut weights),
                out_proj: wpush(g, &mut weights),
            })
        } else {
            // Fused QKV: ONE concatenated weight handle serves q/k/v (the builder bakes each
            // projection's `w_off` slice); split form declares three.
            let (wq, wk, wv) = if fuse_qkv {
                let wqkv = wpush(g, &mut weights);
                (wqkv, Some(wqkv), Some(wqkv))
            } else {
                let wq = wpush(g, &mut weights);
                let wk = if has_wk[l] {
                    Some(wpush(g, &mut weights))
                } else {
                    None
                };
                let wv = if has_wv[l] {
                    Some(wpush(g, &mut weights))
                } else {
                    None
                };
                (wq, wk, wv)
            };
            // Qwen2 q/k/v biases — pushed here to match the `wload` order (after the q/k/v
            // weights, before qk_norm). Always three separate handles (they add to the SPLIT
            // q/k/v buffers, independent of whether the weights were fused).
            let (qb, kb, vb) = if c.qkv_bias {
                (
                    Some(wpush(g, &mut weights)),
                    Some(wpush(g, &mut weights)),
                    Some(wpush(g, &mut weights)),
                )
            } else {
                (None, None, None)
            };
            let (q_norm, k_norm) = if qk_norm {
                let q_norm = wpush(g, &mut weights);
                let k_norm = if has_k_norm[l] {
                    Some(wpush(g, &mut weights))
                } else {
                    None
                };
                (Some(q_norm), k_norm)
            } else {
                (None, None)
            };
            let wo = wpush(g, &mut weights);
            // LFM3's `attn_gate`, loaded right after `attn_output`.
            let head_gate = c.lfm3.then(|| wpush(g, &mut weights));
            MixerW::Attn(AttnW {
                wq,
                wk,
                wv,
                qb,
                kb,
                vb,
                q_norm,
                k_norm,
                wo,
                head_gate,
            })
        };
        // DeepSeek V4's two hyper-connection triples, in `wload`'s order: attn `(fn, base,
        // scale)` then ffn `(fn, base, scale)`.
        let hc = c.deepseek4.then(|| LayerHcW {
            attn: HcTriple {
                w_fn: wpush(g, &mut weights),
                base: wpush(g, &mut weights),
                scale: wpush(g, &mut weights),
            },
            ffn: HcTriple {
                w_fn: wpush(g, &mut weights),
                base: wpush(g, &mut weights),
                scale: wpush(g, &mut weights),
            },
        });
        // A compressed V4 layer's compressor, then a ratio-4 layer's indexer: `wload`'s
        // `ratio != 0` and `ratio == 4` blocks, which upload right after the two triples.
        if let MixerW::Dsv4(d) = &mut mixer {
            let ratio = c.layer_compress_ratio(l);
            // One compressor's four handles, in `wload`'s `kv, gate, ape, norm` order (a
            // struct expression evaluates its fields in the order written).
            fn compressor(mut next: impl FnMut() -> TensorId) -> Dsv4CompressorW {
                Dsv4CompressorW {
                    kv: next(),
                    gate: next(),
                    ape: next(),
                    norm: next(),
                }
            }
            if ratio != 0 {
                let attn = compressor(|| wpush(g, &mut weights));
                let indexer = (ratio == 4).then(|| Dsv4IndexerW {
                    proj: wpush(g, &mut weights),
                    attn_q_b: wpush(g, &mut weights),
                    comp: compressor(|| wpush(g, &mut weights)),
                });
                d.comp = Some(Dsv4CompW { attn, indexer });
            }
        }
        // bitnet SubLN attention-output norm — mirrors the `wload` push right after
        // `attn_output.weight` (loaded under the same `c.sub_norm && !is_delta` gate; bitnet
        // has no DeltaNet layers, so `is_delta` is always false there).
        let attn_sub_norm = if c.sub_norm && !is_delta {
            Some(wpush(g, &mut weights))
        } else {
            None
        };
        let post_attn = if c.sandwich_norm {
            Some(wpush(g, &mut weights))
        } else {
            None
        };
        let ffn_norm = wpush(g, &mut weights);
        let ffn = if c.dual_moe() {
            let d_gate = wpush(g, &mut weights);
            // fused: `d_up` is the SAME handle as `d_gate` (one concatenated upload, see the
            // matching `wload` above) — never separately read; mirrors `FfnW::Moe`'s
            // `up_exps: gate_up_exps` pattern for the same reason.
            let d_up = if fuse_gu {
                d_gate
            } else {
                wpush(g, &mut weights)
            };
            FfnW::DiffusionMoe {
                d_gate,
                d_up,
                fused_gu: fuse_gu,
                d_down: wpush(g, &mut weights),
                d_post_norm: wpush(g, &mut weights),
                m_pre_norm: wpush(g, &mut weights),
                router: wpush(g, &mut weights),
                router_scale: wpush(g, &mut weights),
                gate_up_exps: wpush(g, &mut weights),
                down_exps: wpush(g, &mut weights),
                down_scale: wpush(g, &mut weights),
                m_post_norm: wpush(g, &mut weights),
            }
        } else if c.moe.is_some() && c.is_moe_layer(l) {
            FfnW::Moe {
                router: wpush(g, &mut weights),
                gate_exps: wpush(g, &mut weights),
                up_exps: wpush(g, &mut weights),
                down_exps: wpush(g, &mut weights),
                // ONE slot, two possible tensors: `wload`'s deepseek4 arm uploads
                // `ffn_gate_tid2eid.weight` on a hash-routed layer and `exp_probs_b.bias` on
                // every other, exclusively — so exactly one handle is pushed here, in that
                // slot, or every later weight in the model binds one buffer off.
                exp_probs_b: if layer_has_epb[l] {
                    Some(wpush(g, &mut weights))
                } else {
                    None
                },
                tid2eid: if c.is_hash_moe_layer(l) {
                    Some(wpush(g, &mut weights))
                } else {
                    None
                },
                shexp: if c.shexp_ff > 0 {
                    // Order MUST mirror the `wload` above: `gate_inp` (qwen35moe only) precedes
                    // the gate/up/down. llama4 has no gate tensor (`gate_inp = None`).
                    let gate_inp = if c.shexp_gated {
                        Some(wpush(g, &mut weights))
                    } else {
                        None
                    };
                    Some(MoeSharedW {
                        gate_inp,
                        wgate: wpush(g, &mut weights),
                        wup: wpush(g, &mut weights),
                        wdown: wpush(g, &mut weights),
                    })
                } else {
                    None
                },
            }
        } else if fuse_gu {
            FfnW::DenseFused {
                wgu: wpush(g, &mut weights),
                wdown: wpush(g, &mut weights),
            }
        } else {
            FfnW::Dense {
                wgate: wpush(g, &mut weights),
                wup: wpush(g, &mut weights),
                wdown: wpush(g, &mut weights),
            }
        };
        // bitnet SubLN FFN-intermediate norm — mirrors the `wload` push right after `ffn_down`.
        let ffn_sub_norm = if c.sub_norm {
            Some(wpush(g, &mut weights))
        } else {
            None
        };
        let post_ffw = if c.sandwich_norm {
            Some(wpush(g, &mut weights))
        } else {
            None
        };
        let (pl_inp_gate, pl_proj, pl_post_norm) = if e2b {
            (
                Some(wpush(g, &mut weights)),
                Some(wpush(g, &mut weights)),
                Some(wpush(g, &mut weights)),
            )
        } else {
            (None, None, None)
        };
        lw.push(LayerW {
            attn_norm,
            mixer,
            hc,
            attn_sub_norm,
            post_attn,
            ffn_norm,
            ffn,
            ffn_sub_norm,
            post_ffw,
            pl_inp_gate,
            pl_proj,
            pl_post_norm,
        });
    }
    let w_out_norm = wpush(g, &mut weights);
    let w_lm = wpush(g, &mut weights);
    // DeepSeek V4's hyper-connection HEAD triple (`output_hc_fn/base/scale`) — model-level, and
    // uploaded right after the lm_head, so declared right after it too. `output_hc_fn` is
    // `{hc_dim, hc}` rather than `{hc_dim, (2+hc)*hc}`: the head has no sublayer to wrap, so
    // its `mixes` IS the `pre` chunk and `Op::HyperConnectMix { gates: None }` reads it at the
    // same `scale[0]`/`base[0..hc]` indices.
    let hc_head = c.deepseek4.then(|| HcTriple {
        w_fn: wpush(g, &mut weights),
        base: wpush(g, &mut weights),
        scale: wpush(g, &mut weights),
    });
    // GPU embed gather table: tied-lm_head models read the w_lm slot (same tensor); untied
    // models declare the extra upload here (mirrors the wload order).
    // Declarations MIRROR THE UPLOADS (generation-gated `gpu_embed`/`gpu_ple`, NOT the
    // per-build `use_ids`): wpush consumes wspecs sequentially, so a use_ids=false build
    // (MTP verify, DG denoise) must still declare every uploaded slot or every later
    // weight handle binds one buffer off.
    let w_embd = if gpu_embed && untied_lm {
        Some(wpush(g, &mut weights))
    } else if gpu_embed {
        Some(w_lm) // tied: the lm_head slot IS the token_embd table
    } else {
        None
    };
    let w_ple = if gpu_ple {
        Some(wpush(g, &mut weights))
    } else {
        None
    };
    // diffusion-gemma: self-conditioning gated-MLP handles — declared to match `wload`'s
    // upload order (right after lm_head, before the e2b projection weights). Read by the
    // in-graph SC subgraph below when `gpu_sc == Some(true)`; harmlessly unread otherwise
    // (every other build, including the CPU denoise path, which computes SC on the
    // host — see `diffusion_self_cond`).
    let (sc_pre_norm_id, sc_gate_id, sc_up_id, sc_down_id) = if c.diffusion_gemma {
        (
            Some(wpush(g, &mut weights)),
            Some(wpush(g, &mut weights)),
            Some(wpush(g, &mut weights)),
            Some(wpush(g, &mut weights)),
        )
    } else {
        (None, None, None, None)
    };
    // Phase-B perf: the SC soft-embedding weight — `token_embd` dequantized + TRANSPOSED to
    // f16 `[n_embd, n_vocab]` (row e holds embedding dim e across every vocab token; the
    // reference's `sc_embT` / `dg_ensure_sc_embT`). NOT a GGUF tensor (`wpush` doesn't cover
    // it) — built once on the host from the already-dequantized `token_embd` and bound
    // separately by the denoise call site (see `SeamKv::sc_embt`).
    let sc_embt_id = if gpu_sc == Some(true) {
        Some(g.weight(TensorDesc::new(vec![c.vocab * ne], DType::F16)))
    } else {
        None
    };
    // gemma4 E2B per-layer input-embedding projection weights — declared here to match the
    // `wload` upload order (right after lm_head/self_cond, before the gemma4 V-norm ones-vector).
    let (mp_w, pn_w) = if e2b {
        (Some(wpush(g, &mut weights)), Some(wpush(g, &mut weights)))
    } else {
        (None, None)
    };
    let v_ones = if gemma4 {
        Some(wpush(g, &mut weights))
    } else {
        None
    };
    // dual-FFN MoE (diffusion-gemma / gemma4 26B-A4B): weightless full-width (ne) RMSNorm
    // ones-vector for the MoE router's own input — see the matching upload in
    // `generate_dense_backend`'s init block.
    let router_ones = if c.dual_moe() {
        Some(wpush(g, &mut weights))
    } else {
        None
    };
    // llama4 weightless per-head Q/K L2-norm ones-vector (`head_dim`-wide) — upload order
    // matches the `if c.kq_l2norm` block above.
    let qk_ones = if c.kq_l2norm {
        Some(wpush(g, &mut weights))
    } else {
        None
    };
    // DeepSeek V4's `hc_mult*n_embd`-wide ones-vector for the weightless RMSNorm that feeds
    // every hyper-connection mixing matmul — upload order matches the `if c.deepseek4` block
    // at the end of the weight loop above.
    let hc_ones = if c.deepseek4 {
        Some(wpush(g, &mut weights))
    } else {
        None
    };
    // The MLA query rotary gain rows, when the YaRN magnitude is not 1 — upload order matches
    // `mla_q_rope_gain_rows`: the MLA head's, then deepseek32's indexer head's.
    let (mla_q_gain, ix_q_gain) = if mla_q_rope_gain(c).is_some() {
        let mla = wpush(g, &mut weights);
        (Some(mla), c.deepseek32.then(|| wpush(g, &mut weights)))
    } else {
        (None, None)
    };
    // Prism `prism.hadamard`: the sign vectors, in upload order, and the scratch activation
    // a forward transform writes (as wide as its widest input).
    let hadamard = c.hadamard.as_ref().map(|h| {
        let signs = h
            .widths()
            .iter()
            .map(|&w| (w, wpush(g, &mut weights)))
            .collect();
        let widest = h.widths().last().copied().unwrap_or(0);
        crate::hadamard::HadamardOps {
            block: h.block,
            signs,
            latent_embd: h.latent_embd,
            head: h.head,
            out: g.internal(f32d(batch * widest)),
        }
    });
    // Native EXL3 (`exl3::Rotations`): the two sign vectors of every trellis weight, declared
    // after all else in the order the upload loop pushed them.
    let declared = weights.clone();
    let exl3_signs = crate::seam::exl3::pair_signs(&declared, wspecs, || wpush(g, &mut weights));
    Declared {
        weights,
        lw,
        w_out_norm,
        w_lm,
        hc_head,
        w_embd,
        w_ple,
        sc_pre_norm_id,
        sc_gate_id,
        sc_up_id,
        sc_down_id,
        sc_embt_id,
        mp_w,
        pn_w,
        v_ones,
        router_ones,
        qk_ones,
        hc_ones,
        mla_q_gain,
        ix_q_gain,
        hadamard,
        exl3_signs,
    }
}

/// The gain a DeepSeek MLA model's query rotary columns take for its YaRN magnitude `m`
/// ([`Config::mla_rope_magnitude`]): `m²`, which stands for the `m` ggml's rope puts on the query's
/// and the key's rotary halves both. `None` when `m` is 1, where nothing is emitted and the graph is
/// the one it always was.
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
    if c.deepseek32 {
        // A head no wider than the rope is refused by the indexer emit, by name.
        rows.push(row(
            c.qk_rope_dim,
            gain,
            c.indexer_head_size.saturating_sub(c.qk_rope_dim),
            1.0,
        ));
    }
    rows
}

/// The tensor name stems (after any `blk.N.` prefix, before `.weight`) of every norm weight the
/// seam loads and hands to a norm op. An exact list, not a suffix match: a loose
/// `ends_with("norm.weight")` would also catch tensors that merely contain the word.
const NORM_WEIGHT_STEMS: &[&str] = &[
    "attn_norm",
    "attn_q_norm",
    "attn_k_norm",
    "attn_q_a_norm",
    "attn_kv_a_norm",
    "attn_sub_norm",
    "attn_compressor_norm",
    "indexer_compressor_norm",
    "indexer.k_norm",
    "ssm_norm",
    "nextn.enorm",
    "nextn.hnorm",
    "nextn.shared_head_norm",
    "post_attention_norm",
    "ffn_norm",
    "ffn_sub_norm",
    "post_ffw_norm",
    "post_ffw_norm_1",
    "post_ffw_norm_2",
    "pre_ffw_norm_2",
    "post_norm",
    "output_norm",
    "self_cond_pre_norm",
    "per_layer_proj_norm",
];

/// `bytes` of a `dtype` tensor as little-endian f32 bytes. Exact for f16 and bf16, which is what
/// a norm weight from a safetensors directory is.
pub(crate) fn widen_to_f32_bytes(dtype: DType, bytes: &[u8]) -> AResult<Vec<u8>> {
    let f32v = crate::dequant_block(dtype, bytes).map_err(|e| anyhow!("{e}"))?;
    Ok(f32v.iter().flat_map(|&x| x.to_le_bytes()).collect())
}

/// Whether `name` is a norm weight in [`NORM_WEIGHT_STEMS`], per-layer (`blk.N.…`) or global.
pub(crate) fn is_norm_weight(name: &str) -> bool {
    let stem = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .map_or(name, |(_, rest)| rest);
    stem.strip_suffix(".weight")
        .is_some_and(|s| NORM_WEIGHT_STEMS.contains(&s))
}

/// Reorder each head's first `rd` rows from NEOX (rotate-half) order into NORM (interleaved)
/// order: `new[2p] = old[p]`, `new[2p + 1] = old[p + rd/2]`, with dims `rd..hd` unchanged.
pub(super) fn permute_neox_rows(
    src: &[u8],
    heads: usize,
    hd: usize,
    rd: usize,
    row_b: usize,
) -> AResult<Vec<u8>> {
    if rd > hd {
        return Err(anyhow!(
            "NEOX row permute: rope_dim ({rd}) exceeds head_dim ({hd})"
        ));
    }
    if !rd.is_multiple_of(2) {
        return Err(anyhow!("NEOX row permute: rope_dim ({rd}) must be even"));
    }
    let expected = heads
        .checked_mul(hd)
        .and_then(|rows| rows.checked_mul(row_b))
        .ok_or_else(|| anyhow!("NEOX row permute: byte size overflow"))?;
    if src.len() != expected {
        return Err(anyhow!(
            "NEOX row permute: source buffer is {} bytes, expected {expected} \
             (heads={heads} * head_dim={hd} * row_bytes={row_b})",
            src.len()
        ));
    }
    let mut out = vec![0u8; src.len()];
    for h in 0..heads {
        for j in 0..hd {
            let sj = if j < rd {
                if j % 2 == 0 {
                    j / 2
                } else {
                    j / 2 + rd / 2
                }
            } else {
                j
            };
            let (d, s) = ((h * hd + j) * row_b, (h * hd + sj) * row_b);
            out[d..d + row_b].copy_from_slice(&src[s..s + row_b]);
        }
    }
    Ok(out)
}
