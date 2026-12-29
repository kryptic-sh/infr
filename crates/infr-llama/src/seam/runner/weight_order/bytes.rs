//! From a tensor of the file to the bytes its upload takes: the mapped view as it is, or widened,
//! dequantized or with its rows permuted.
use super::{LoadCtx, Uploader};
use crate::seam::WBytes;
use anyhow::{Result as AResult, anyhow};
use infr_core::tensor::DType;
use infr_core::{TensorInfo, WeightSource};

impl Uploader<'_> {
    /// The bytes to upload for `names` (several are one fused group), their dtype and element
    /// count.
    pub(super) fn read(&mut self, names: &[&str]) -> AResult<(WBytes, DType, usize)> {
        let first_dtype = self.info(names[0])?.dtype;
        if first_dtype == DType::Exl3 && crate::seam::exl3::takes_trellis(self.exl3_mode, names[0])
        {
            self.read_trellis(names)
        } else if crate::weights::rewritten_at_load(first_dtype) {
            self.read_dequantized(names, first_dtype)
        } else if let [name] = names {
            self.read_single(name)
        } else {
            self.read_fused(names)
        }
    }

    /// Found AND the shape the graph will index it as: a mismatch is refused here, naming both
    /// shapes, rather than read out of bounds by the first forward pass.
    pub(super) fn info(&self, name: &str) -> AResult<TensorInfo> {
        let LoadCtx { g, c, .. } = *self.cx;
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
        Ok(t)
    }

    /// The `(heads, head_dim, rope_dim)` of a q/k tensor whose rows the load permutes, or `None`
    /// (no permute).
    ///
    /// NEOX→NORM row permute (qwen2, `Config::permute_qk_neox`, and `step35` layers without
    /// Q/K-norm): qwen2's GGUF keeps attn_q/attn_k in the HF rotate-half order (the converter only
    /// permutes llama-arch), and `Op::Rope` runs the INTERLEAVED rotation. Reordering each head's
    /// rows at load — new[2p] = old[p], new[2p+1] = old[p + rd/2], dims past rope_dim pass through
    /// — makes NORM rope over the permuted projections equal NEOX over the originals. Row reorder
    /// is quant-block-safe (blocks run along the input dim, whole rows move). On `step35`,
    /// layers WITH `attn_q_norm`/`attn_k_norm` take `Op::QkNormRope` (which already runs NEOX
    /// directly) so only un-normed projections permute.
    fn qk_perm_spec(&self, name: &str) -> Option<(usize, usize, usize)> {
        let c = self.cx.c;
        if c.step35 {
            let (l, role) = name.strip_prefix("blk.")?.split_once('.')?;
            let l: usize = l.parse().ok()?;
            if matches!(role, "attn_q.weight" | "attn_q.bias") && !self.cx.has_q_norm[l] {
                return Some((c.layer_n_head(l), c.layer_head_dim(l), c.layer_rope_dim(l)));
            }
            if matches!(role, "attn_k.weight" | "attn_k.bias") && !self.cx.has_k_norm[l] {
                return Some((c.layer_n_kv(l), c.layer_head_dim(l), c.layer_rope_dim(l)));
            }
            return None;
        }
        if !c.permute_qk_neox {
            return None;
        }
        let heads = if name.ends_with("attn_q.weight")
            || name.ends_with("attn_q.bias")
            || ((c.full_proj_qk_norm || c.plamo2) && name.ends_with("attn_q_norm.weight"))
        {
            c.n_head
        } else if name.ends_with("attn_k.weight")
            || name.ends_with("attn_k.bias")
            || ((c.full_proj_qk_norm || c.plamo2) && name.ends_with("attn_k_norm.weight"))
        {
            layer_index(name).map_or(c.n_kv, |l| c.layer_n_kv(l))
        } else if c.post_rope_qk_norm
            && (name.ends_with("attn_q_norm.weight") || name.ends_with("attn_k_norm.weight"))
        {
            1
        } else {
            return None;
        };
        Some((heads, c.head_dim, c.rope_dim))
    }

    /// Whether `(name)` is a `bailingmoe3` MLA weight whose trailing rotary rows need a NEOX→NORM
    /// permute when VL `rope.dimension_sections` switches `llama.cpp` to `LLAMA_ROPE_TYPE_MROPE`
    /// (`(heads, nope_rows, rope_dim, in_f)`).
    fn mrope_mla_tail_spec(&self, name: &str) -> Option<(usize, usize, usize, usize)> {
        let c = self.cx.c;
        if !(c.bailingmoe3 && c.rope_sections[0] > 0 && c.rope_sections[1] > 0) {
            return None;
        }
        let l = layer_index(name)?;
        if !c.is_mla_layer(l) {
            return None;
        }
        let role = name.strip_prefix("blk.")?.split_once('.')?.1;
        match role {
            "attn_q.weight" if c.is_lite => {
                Some((c.layer_n_head(l), c.head_k_mla, c.qk_rope_dim, c.n_embd))
            }
            "attn_q_b.weight" if !c.is_lite => Some((
                c.layer_n_head(l),
                c.head_k_mla,
                c.qk_rope_dim,
                c.q_lora_rank,
            )),
            "attn_kv_a_mqa.weight" => Some((1, c.kv_lora_rank, c.qk_rope_dim, c.n_embd)),
            _ => None,
        }
    }

    fn needs_qk_permute(&self, name: &str) -> bool {
        let c = self.cx.c;
        self.qk_perm_spec(name).is_some()
            || self.mrope_mla_tail_spec(name).is_some()
            || (c.permute_qk_neox
                && layer_index(name).is_some()
                && name.ends_with(".attn_qkv.weight"))
    }

    fn permute_weight_bytes(&self, name: &str, src: &[u8], dt: DType) -> AResult<Vec<u8>> {
        if let Some((heads, nope, rd, in_f)) = self.mrope_mla_tail_spec(name) {
            let row_b = infr_gguf::nbytes(dt, in_f);
            return permute_neox_tail_rows(src, heads, nope, rd, row_b);
        }
        let row_b = self.row_bytes(name, dt);
        if name.ends_with(".attn_qkv.weight")
            && let Some(l) = layer_index(name)
        {
            let c = self.cx.c;
            let nkv = c.layer_n_kv(l);
            let hd = c.layer_head_dim(l);
            let rd = c.layer_rope_dim(l);
            let q_bytes = c
                .n_head
                .checked_mul(hd)
                .and_then(|rows| rows.checked_mul(row_b))
                .ok_or_else(|| anyhow!("NEOX QKV row permute: byte size overflow"))?;
            let kv_bytes = nkv
                .checked_mul(hd)
                .and_then(|rows| rows.checked_mul(row_b))
                .ok_or_else(|| anyhow!("NEOX QKV row permute: byte size overflow"))?;
            let expected = kv_bytes
                .checked_mul(2)
                .and_then(|kv2| q_bytes.checked_add(kv2))
                .ok_or_else(|| anyhow!("NEOX QKV row permute: byte size overflow"))?;
            if src.len() != expected {
                return Err(anyhow!(
                    "NEOX QKV row permute ({name}): source buffer is {} bytes, expected {expected}",
                    src.len()
                ));
            }
            let mut out = permute_neox_rows(&src[..q_bytes], c.n_head, hd, rd, row_b)?;
            out.extend_from_slice(&permute_neox_rows(
                &src[q_bytes..q_bytes + kv_bytes],
                nkv,
                hd,
                rd,
                row_b,
            )?);
            out.extend_from_slice(&src[q_bytes + kv_bytes..]);
            return Ok(out);
        }
        let spec = self
            .qk_perm_spec(name)
            .expect("needs_qk_permute guarantees q/k or qkv");
        self.permute_rows(src, spec, row_b)
    }

    fn permute_rows(
        &self,
        src: &[u8],
        spec: (usize, usize, usize),
        row_b: usize,
    ) -> AResult<Vec<u8>> {
        permute_neox_rows(src, spec.0, spec.1, spec.2, row_b)
    }

    /// Bytes-per-row for the permute: a weight row is `n_embd` elements of the tensor's dtype
    /// (block-aligned); a bias or norm-weight "row" is one f32.
    fn row_bytes(&self, name: &str, dt: DType) -> usize {
        if name.ends_with(".bias") || is_norm_weight(name) {
            4
        } else {
            infr_gguf::nbytes(dt, self.cx.c.n_embd)
        }
    }

    /// A native EXL3 linear keeps its packed trellis: the graph rotates around it
    /// (`exl3::Rotations`) and each linear has its own `suh` and `svh`, so there is no fused
    /// group, and a q/k row permute cannot be applied to packed tiles.
    fn read_trellis(&mut self, names: &[&str]) -> AResult<(WBytes, DType, usize)> {
        let [name] = names else {
            return Err(anyhow!("native EXL3 weights are not fused: {names:?}"));
        };
        if self.needs_qk_permute(name) {
            return Err(anyhow!(
                "{name}: this model permutes q and k rows at load, which a packed EXL3 \
                 trellis cannot take; set `exl3.native` to false to run its dense F16 \
                 weights"
            ));
        }
        let numel = self.info(name)?.shape.iter().product();
        let tb = self
            .cx
            .g
            .tensor_bytes_arc(name)
            .map_err(|e| anyhow!("{e}"))?;
        self.native_names.push((*name).to_string());
        Ok((WBytes::Mmap(tb), DType::Exl3, numel))
    }

    /// BitNet i2_s carries a per-TENSOR trailing f32 scale and an interleaved 128-group packing
    /// (see `DType::I2S`) — neither composes with the per-row weight streaming the seam does
    /// (permute_rows / row_bytes / the CPU Op::Linear all assume one quant block per weight row,
    /// and the GPU has no i2_s kernel). Host-dequant to f16 ONCE here; every downstream stage then
    /// treats it as a plain f16 weight. The f16 footprint (numel*2) is exactly what
    /// `weights::tensor_resident_bytes` prices for `I2S`, so the VRAM budget stays honest. An EXL3
    /// trellis (`DType::Exl3`) is not a row format either, and is dequantized the same way, in the
    /// dtype the backend's EXL3 mode names (`exl3::weight_mode`, which has refused a backend with
    /// none before the first upload).
    fn read_dequantized(
        &self,
        names: &[&str],
        first_dtype: DType,
    ) -> AResult<(WBytes, DType, usize)> {
        let LoadCtx { g, c, .. } = *self.cx;
        let mut cat: Vec<u8> = Vec::new();
        let mut numel = 0usize;
        let mut dense_dt = DType::F16;
        for name in names {
            let i = self.info(name)?;
            if i.dtype != first_dtype {
                return Err(anyhow!("wload concat dtype mismatch: {names:?}"));
            }
            numel += i.shape.iter().product::<usize>();
            let f16: Vec<u8> = if first_dtype == DType::Exl3 {
                let (bytes, dt) = crate::seam::exl3::dense(c, name, g, self.exl3_mode)?;
                dense_dt = dt;
                bytes
            } else {
                let tb = g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?;
                let f32v = crate::dequant_block(DType::I2S, &tb).map_err(|e| anyhow!("{e}"))?;
                f32v.iter()
                    .flat_map(|&x| infr_gguf::dequant::f32_to_f16_sat(x).to_le_bytes())
                    .collect()
            };
            if self.needs_qk_permute(name) {
                cat.extend_from_slice(&self.permute_weight_bytes(name, &f16, dense_dt)?);
            } else {
                cat.extend_from_slice(&f16);
            }
        }
        Ok((WBytes::Owned(cat), dense_dt, numel))
    }

    /// One tensor of a row format: mapped as it is, unless it has to be widened to f32 or have
    /// its rows permuted.
    fn read_single(&self, name: &str) -> AResult<(WBytes, DType, usize)> {
        let LoadCtx { g, c, .. } = *self.cx;
        let i = self.info(name)?;
        // MLA absorbed-form weights: the `mla` kernels (Vulkan/Metal) read wk_b/wv_b as PLAIN
        // f32, but GGUFs carry them quantized (Q5_0/Q4K on V2-Lite). Host-dequant to f32 ONCE
        // here — the same reason `read_dequantized` dequants I2S to f16 (no native dequant
        // kernel). Without this the kernel indexes ~1M floats into a ~1/5-size quantized buffer →
        // OOB GPU fault → device lost.
        // The depthwise conv kernels (qwen35's `ssm_conv1d`, LFM's `shortconv.conv`) are read as
        // plain f32 by every GPU conv shader too, so a file that stores one in f16 or bf16 is
        // widened here the same way. So are biases, which Vulkan's `add_bias.comp` and the q/k
        // row permute below read as f32: llama.cpp's converter writes every 1-D tensor as F32,
        // but a safetensors directory keeps the checkpoint's bf16. The norm weights are the same
        // case: the GPU norm kernels read them as plain f32 (`check_norm_weights_f32` refuses
        // anything else), and a directory keeps them f16 or bf16.
        let f32_wide = i.dtype != DType::F32
            && (name.ends_with("ssm_conv1d.weight")
                || name.ends_with("ssm_conv1d_q.weight")
                || name.ends_with("ssm_conv1d_k.weight")
                || name.ends_with("ssm_conv1d_v.weight")
                || name.ends_with("shortconv.conv.weight")
                || name.ends_with(".bias")
                || name.ends_with(".exp_probs_b")
                || name.ends_with("attn_sinks.weight")
                || name.ends_with("engram_gate.weight")
                || name.ends_with("engram_kv_b.weight")
                || name.ends_with("engram_lookup_norm.weight")
                || name.ends_with("engram_hc_scale.weight")
                || is_norm_weight(name));
        // MLA absorbed-form weights: the `single` `mla.comp` kernel (and Metal's `mla_f16kv`)
        // read wk_b/wv_b as PLAIN f32, whereas Vulkan's `three_step`/`flash` route (and CPU's
        // on-demand `weight_reader`) read native `Q8_0` without a 4x widened copy. Keep `Q8_0`
        // un-widened whenever both weights of the layer are `Q8_0` and the backend accepts them
        // natively; widen to f32 otherwise (e.g. `single` route, devices without f16 coopmat,
        // Metal, or non-`Q8_0` formats like V2-Lite's `Q5_0`/`Q4_K`).
        let mla_wide = c.has_mla()
            && crate::weights::mla_weight_widened_f32(
                &i,
                g.tensors(),
                |nh, kv_lora, qk_nope, v_hd| {
                    self.cx.be.mla_native_q8_weights(nh, kv_lora, qk_nope, v_hd)
                },
            );
        if f32_wide || mla_wide {
            let tb = g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?;
            let numel = i.shape.iter().product();
            let bytes = widen_to_f32_bytes(i.dtype, &tb)?;
            let bytes = if self.needs_qk_permute(name) {
                self.permute_weight_bytes(name, &bytes, DType::F32)?
            } else {
                bytes
            };
            Ok((WBytes::Owned(bytes), DType::F32, numel))
        } else {
            let tb = g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?;
            let numel = i.shape.iter().product();
            Ok(if self.needs_qk_permute(name) {
                (
                    WBytes::Owned(self.permute_weight_bytes(name, &tb, i.dtype)?),
                    i.dtype,
                    numel,
                )
            } else {
                (WBytes::Mmap(tb), i.dtype, numel)
            })
        }
    }

    /// Upload `blk.{l}.{name}` as f32 with every element multiplied by `scale`: a load-time
    /// pre-scale for a per-element weight folded into a following norm (DiffusionGemma's
    /// `ffn_gate_inp.scale`, pre-scaled by `1/sqrt(ne)`). The tensor is dequantized to f32
    /// before the multiply and uploaded as an owned f32 vector.
    pub(super) fn wload_scaled_f32_layer(
        &mut self,
        l: usize,
        name: &str,
        scale: f32,
    ) -> AResult<()> {
        let full = super::blk(l, name);
        let i = self.info(&full)?;
        let tb = self
            .cx
            .g
            .tensor_bytes_arc(&full)
            .map_err(|e| anyhow!("{e}"))?;
        let scaled: Vec<f32> = crate::dequant_block(i.dtype, &tb)
            .map_err(|e| anyhow!("{e}"))?
            .iter()
            .map(|&x| x * scale)
            .collect();
        self.vector(&scaled)
    }

    /// A fused group (qkv, gate+up). Its components are handed over as VIEWS, not as a
    /// concatenated buffer: a binder that pages or streams the group registers their file ranges
    /// and never wants the bytes, and materializing here would build — and fault in — a multi-MB
    /// copy per group only to drop it. `WBytes::materialize` joins them for the binders that do
    /// read bytes.
    ///
    /// A permuted component (qwen2 q/k) is a load-time REWRITE with no on-disk form, so any group
    /// containing one falls back to the owned concat.
    fn read_fused(&self, names: &[&str]) -> AResult<(WBytes, DType, usize)> {
        let g = self.cx.g;
        let mut parts = Vec::with_capacity(names.len());
        let mut numel = 0usize;
        let mut permuted = false;
        let dt = self.info(names[0])?.dtype;
        for name in names {
            let i = self.info(name)?;
            if i.dtype != dt {
                return Err(anyhow!("wload concat dtype mismatch: {names:?}"));
            }
            numel += i.shape.iter().product::<usize>();
            parts.push(g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?);
            permuted |= self.needs_qk_permute(name);
        }
        if !permuted {
            return Ok((WBytes::Concat(parts), dt, numel));
        }
        let mut cat = Vec::new();
        for (name, tb) in names.iter().zip(&parts) {
            if self.needs_qk_permute(name) {
                cat.extend_from_slice(&self.permute_weight_bytes(name, tb, dt)?);
            } else {
                cat.extend_from_slice(tb);
            }
        }
        Ok((WBytes::Owned(cat), dt, numel))
    }
}

/// Merged-tensor fallback name (`blk.{l}.attn_qkv_gate.scale`, etc.) for a split weight stem.
fn merged_scale_name(c: &crate::Config, stem: &str) -> Option<String> {
    let (layer, role) = stem.strip_prefix("blk.")?.split_once('.')?;
    let merged = match role {
        "attn_qkv" | "attn_gate" => "attn_qkv_gate",
        "ssm_beta" | "ssm_alpha" => "ssm_beta_alpha",
        "hc_attn_down" | "hc_attn_inject" if c.qwen4exp => "hc_attn_down_inject",
        "hc_ffn_down" | "hc_ffn_inject" if c.qwen4exp => "hc_ffn_down_inject",
        _ => return None,
    };
    Some(format!("blk.{layer}.{merged}.scale"))
}

/// Read the optional F32 `[1]` `.scale` tensor beside `weight_name` (`None` when absent, `1.0`,
/// or a non-matmul/per-expert weight handled separately).
pub fn read_scalar_weight_scale(
    g: &infr_gguf::Gguf,
    c: &crate::Config,
    weight_name: &str,
) -> AResult<Option<f32>> {
    let Some(stem) = weight_name.strip_suffix(".weight") else {
        return Ok(None);
    };
    if matches!(
        stem,
        "token_embd" | "per_layer_token_embd" | "position_embd"
    ) || is_norm_weight(weight_name)
        || stem.ends_with("_exps")
    {
        return Ok(None);
    }
    if c.dual_moe() && stem.ends_with(".ffn_gate_inp") {
        return Ok(None);
    }
    let exact = format!("{stem}.scale");
    let scale_name = if g.tensors().iter().any(|t| t.name == exact) {
        Some(exact)
    } else {
        merged_scale_name(c, stem).filter(|cand| g.tensors().iter().any(|t| t.name == *cand))
    };
    let Some(scale_name) = scale_name else {
        return Ok(None);
    };
    let t = g
        .tensors()
        .iter()
        .find(|t| t.name == scale_name)
        .expect("scale tensor matched");
    if t.dtype != DType::F32 {
        return Err(anyhow!(
            "{scale_name}: weight scale must be F32, got {:?}",
            t.dtype
        ));
    }
    let numel: usize = t.shape.iter().product();
    if numel != 1 {
        return Err(anyhow!(
            "{scale_name}: dense weight scale must hold 1 element, got shape {:?}",
            t.shape
        ));
    }
    let tb = g
        .tensor_bytes_arc(&scale_name)
        .map_err(|e| anyhow!("{e}"))?;
    let vals = crate::dequant_block(DType::F32, &tb).map_err(|e| anyhow!("{e}"))?;
    let s = vals[0];
    if !s.is_finite() {
        return Err(anyhow!("{scale_name}: weight scale {s} must be finite"));
    }
    Ok((s != 1.0).then_some(s))
}

/// Extract the block index from `blk.{l}.<rest>`.
fn layer_index(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
}

/// The tensor name stems (after any `blk.N.` prefix, before `.weight`) of every norm weight the
/// seam loads and hands to a norm op. An exact list, not a suffix match: a loose
/// `ends_with("norm.weight")` would also catch tensors that merely contain the word.
const NORM_WEIGHT_STEMS: &[&str] = &[
    "attn_norm",
    "attn_res_score",
    "attn_q_norm",
    "attn_k_norm",
    "attn_q_a_norm",
    "attn_kv_a_norm",
    "attn_sub_norm",
    "attn_output_norm",
    "layer_output_norm",
    "attn_compressor_norm",
    "indexer_compressor_norm",
    "indexer.q_norm",
    "indexer.k_norm",
    "hc_attn_norm",
    "hc_ffn_norm",
    "output_hc_norm",
    "ple_norm_key",
    "ple_norm_query",
    "ple_norm_conv",
    "engram_lookup_norm",
    "engram_pre_gamma",
    "ssm_norm",
    "nextn.enorm",
    "nextn.hnorm",
    "nextn.hc_head_norm",
    "nextn.shared_head_norm",
    "post_attention_norm",
    "ffn_norm",
    "ffn_res_score",
    "ffn_routed_norm",
    "ffn_sub_norm",
    "post_ffw_norm",
    "post_ffw_norm_1",
    "post_ffw_norm_2",
    "pre_ffw_norm_2",
    "post_norm",
    "output_norm",
    "token_embd_norm",
    "output_res_score",
    "self_cond_pre_norm",
    "per_layer_proj_norm",
];

/// `bytes` of a `dtype` tensor as little-endian f32 bytes. Exact for f16 and bf16, which is what
/// a norm weight from a safetensors directory is.
pub fn widen_to_f32_bytes(dtype: DType, bytes: &[u8]) -> AResult<Vec<u8>> {
    let f32v = crate::dequant_block(dtype, bytes).map_err(|e| anyhow!("{e}"))?;
    Ok(f32v.iter().flat_map(|&x| x.to_le_bytes()).collect())
}

/// Whether `name` is a norm weight in [`NORM_WEIGHT_STEMS`], per-layer (`blk.N.…`) or global.
pub fn is_norm_weight(name: &str) -> bool {
    let stem = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .map_or(name, |(_, rest)| rest);
    matches!(
        stem,
        "ffn_norm"
            | "post_attention_norm"
            | "post_ffw_norm"
            | "ssm_dt_norm"
            | "ssm_b_norm"
            | "ssm_c_norm"
    ) || stem
        .strip_suffix(".weight")
        .is_some_and(|s| NORM_WEIGHT_STEMS.contains(&s))
}

/// Reorder each head's first `rd` rows from NEOX (rotate-half) order into NORM (interleaved)
/// order: `new[2p] = old[p]`, `new[2p + 1] = old[p + rd/2]`, with dims `rd..hd` unchanged.
pub(in crate::seam::runner) fn permute_neox_rows(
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
    permute_neox_window(src, heads, 0, hd, rd, row_b)
}

/// Reorder each head's trailing `rd` rows (`nope..nope + rd`) from NEOX (rotate-half) order into
/// NORM (interleaved) order while keeping the leading `nope` rows unchanged.
fn permute_neox_tail_rows(
    src: &[u8],
    heads: usize,
    nope: usize,
    rd: usize,
    row_b: usize,
) -> AResult<Vec<u8>> {
    permute_neox_window(src, heads, nope, nope + rd, rd, row_b)
}

fn permute_neox_window(
    src: &[u8],
    heads: usize,
    off: usize,
    hd: usize,
    rd: usize,
    row_b: usize,
) -> AResult<Vec<u8>> {
    if off + rd > hd {
        return Err(anyhow!(
            "NEOX row permute: window {off}..{} exceeds head_dim ({hd})",
            off + rd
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
            let sj = if j >= off && j < off + rd {
                let r = j - off;
                off + if r % 2 == 0 { r / 2 } else { r / 2 + rd / 2 }
            } else {
                j
            };
            let (d, s) = ((h * hd + j) * row_b, (h * hd + sj) * row_b);
            out[d..d + row_b].copy_from_slice(&src[s..s + row_b]);
        }
    }
    Ok(out)
}
