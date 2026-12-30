//! Weight-footprint accounting: how many VRAM bytes a model's weights will occupy once resident
//! (dense vs MoE-expert), mirroring the native-dtype upload policy used by the production
//! agnostic-seam loaders.
use infr_core::{TensorInfo, WeightSource};
use infr_gguf::Gguf;

/// VRAM the model's weights will occupy once resident, split dense vs MoE-expert. Experts are
/// tracked separately so a future expert-streaming / partial-offload mode can budget them apart
/// from the always-resident dense weights — for a dense model `expert` is 0.
#[derive(Clone, Copy, Debug)]
pub struct WeightFootprint {
    /// Always-resident weights: projections, embeddings, norms.
    pub dense: u64,
    /// MoE expert weights (GGUF `*_exps` stacked tensors). 0 for dense models.
    pub expert: u64,
}
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl WeightFootprint {
    /// All-resident footprint: dense + every expert kept in VRAM.
    pub fn total(&self) -> u64 {
        self.dense + self.expert
    }

    /// Footprint if experts are STREAMED through an `n_slots`-slot pool of `stride`-byte slots
    /// (a VRAM slot pool) instead of all kept resident: `dense + n_slots·stride`, bounded
    /// regardless of the model's expert count. The MoE loader picks all-resident ([`Self::total`]) when it
    /// fits VRAM, else reserves this and streams. (`stride` = one expert's max packed weight bytes.)
    pub fn streaming_total(&self, n_slots: usize, stride: usize) -> u64 {
        self.dense + n_slots as u64 * stride as u64
    }
}

/// Whether the load rewrites a weight of `dtype` on the host: BitNet `I2S` and `Exl3` are
/// dequantized (`Uploader::read`), a native EXL3 trellis aside.
pub fn rewritten_at_load(dtype: infr_core::DType) -> bool {
    matches!(dtype, infr_core::DType::I2S | infr_core::DType::Exl3)
}

/// Extract the block index from `blk.{l}.<rest>`.
fn blk_layer(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
}

/// Whether `name` is one of an MLA layer's absorbed weights (`attn_k_b.weight` or
/// `attn_v_b.weight`).
pub fn is_mla_absorbed_weight(name: &str) -> bool {
    name.ends_with("attn_k_b.weight") || name.ends_with("attn_v_b.weight")
}

/// Whether layer `layer`'s MLA absorbed weights (`blk.{layer}.attn_k_b.weight` and
/// `blk.{layer}.attn_v_b.weight`) stay in their native `Q8_0` format rather than being widened to
/// `f32` at load. Both weights must be `Q8_0` in the file, carry the 3-D MLA shapes
/// `[qk_nope_dim, kv_lora_rank, n_head]` and `[kv_lora_rank, v_head_dim, n_head]`, and pass
/// `accepts_native_q8(n_head, kv_lora_rank, qk_nope_dim, v_head_dim)`.
pub fn mla_layer_keeps_native_q8(
    tensors: &[TensorInfo],
    layer: usize,
    accepts_native_q8: impl Fn(u32, u32, u32, u32) -> bool,
) -> bool {
    let kb_name = format!("blk.{layer}.attn_k_b.weight");
    let vb_name = format!("blk.{layer}.attn_v_b.weight");
    let Some(kb) = tensors.iter().find(|t| t.name == kb_name) else {
        return false;
    };
    let Some(vb) = tensors.iter().find(|t| t.name == vb_name) else {
        return false;
    };
    if kb.dtype != infr_core::DType::Q8_0 || vb.dtype != infr_core::DType::Q8_0 {
        return false;
    }
    let ([qk_nope, kv_lora, n_head], [v_kv_lora, v_head_dim, v_n_head]) =
        (kb.shape.as_slice(), vb.shape.as_slice())
    else {
        return false;
    };
    if *kv_lora != *v_kv_lora || *n_head != *v_n_head {
        return false;
    }
    let (Ok(n_head), Ok(kv_lora), Ok(qk_nope), Ok(v_head_dim)) = (
        u32::try_from(*n_head),
        u32::try_from(*kv_lora),
        u32::try_from(*qk_nope),
        u32::try_from(*v_head_dim),
    ) else {
        return false;
    };
    accepts_native_q8(n_head, kv_lora, qk_nope, v_head_dim)
}

/// Whether `t` is widened to `f32` at load because it is a non-`F32` MLA absorbed weight whose
/// layer does not take the backend's native `Q8_0` path.
pub fn mla_weight_widened_f32(
    t: &TensorInfo,
    tensors: &[TensorInfo],
    accepts_native_q8: impl Fn(u32, u32, u32, u32) -> bool,
) -> bool {
    if t.dtype == infr_core::DType::F32 || !is_mla_absorbed_weight(&t.name) {
        return false;
    }
    let Some(layer) = blk_layer(&t.name) else {
        return true;
    };
    !mla_layer_keeps_native_q8(tensors, layer, accepts_native_q8)
}

/// Resident VRAM bytes for one tensor: the file's raw bytes, padded to u32, for every dtype —
/// quant blocks, f16 and f32 alike, as `seam::vulkan_moe_binder` uploads them — except BitNet
/// `I2S` and `Exl3` (host-dequantized to f16 at load) and tensors the loader widens to f32
/// (`widened_f32`, notably quantized MLA `attn_k_b`/`attn_v_b` when the backend does not take
/// the native `Q8_0` path). An `Exl3` weight is priced from its stored shape, which ExLlamaV3
/// pads to 128, so the price can exceed the real dense weight by the padding, and as F16, the
/// dense weight of every backend that fits its load against a device (Vulkan). The CPU
/// reference's F32 weight is [`exl3_extra_bytes`] more.
///
/// Not priced: `wload` also widens a few small 1-D/conv tensors to f32 by name (an f16/bf16
/// `ssm_conv1d` or `shortconv.conv` kernel, `.bias` or norm weight), and those still count at
/// their file size here.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn tensor_resident_bytes(
    dtype: infr_core::DType,
    numel: usize,
    nbytes: usize,
    widened_f32: bool,
) -> u64 {
    if widened_f32 {
        (numel * 4) as u64 // widened to f32 at load
    } else if rewritten_at_load(dtype) {
        (numel * 2) as u64 // dequantized to f16
    } else {
        ((nbytes + 3) & !3) as u64 // raw, padded to u32 alignment
    }
}

/// What `mode`'s dense EXL3 weights cost over the F16 [`tensor_resident_bytes`] prices them at.
pub fn exl3_extra_bytes(g: &Gguf, mode: infr_core::Exl3Weights) -> u64 {
    let Some(elem) = mode.element_bytes() else {
        return 0;
    };
    g.tensors()
        .iter()
        .filter(|t| t.dtype == infr_core::DType::Exl3)
        .map(|t| (t.shape.iter().product::<usize>() * (elem - 2)) as u64)
        .sum()
}

/// The EXL3 LM head, which stays a dense F16 weight in [`infr_core::Exl3Weights::Native`] mode:
/// its trellis would need a `W_hat` scratch as large as the dense head at every dispatch too long
/// for the trellis GEMVs, and chunking it by output columns takes a kernel that reads a column
/// range of the trellis.
pub const EXL3_DENSE_HEAD: &str = "output.weight";

/// Whether `t` stays a packed trellis in `mode`: an EXL3 linear other than the LM head in
/// [`infr_core::Exl3Weights::Native`] mode.
fn is_native_trellis(t: &TensorInfo, mode: infr_core::Exl3Weights) -> bool {
    mode == infr_core::Exl3Weights::Native
        && t.dtype == infr_core::DType::Exl3
        && t.name != EXL3_DENSE_HEAD
}

/// The device allocations the load of `t` makes, in bytes, on a backend whose EXL3 mode is
/// `mode` and with `widened_f32` indicating whether the loader widens `t` to `f32`: one for a
/// tensor ([`tensor_resident_bytes`]), except a native trellis, which uploads its packed bytes
/// (padded to u32) and its two rotation sign vectors (`suh`, `in` values, and `svh`, `out`
/// values, f32). The one place native weights are priced; the footprint and the pre-load fit's
/// upload units both read it.
pub fn upload_units_with(
    t: &TensorInfo,
    mode: infr_core::Exl3Weights,
    widened_f32: bool,
) -> Vec<u64> {
    if is_native_trellis(t, mode) {
        let mut units = vec![((t.nbytes + 3) & !3) as u64];
        units.extend(t.shape.iter().map(|&n| n as u64 * 4));
        units
    } else {
        vec![tensor_resident_bytes(
            t.dtype,
            t.shape.iter().product(),
            t.nbytes,
            widened_f32,
        )]
    }
}

/// [`upload_units_with`] for a tensor that is not widened to `f32` at load.
#[cfg(any(test, not(target_os = "macos")))]
pub fn upload_units(t: &TensorInfo, mode: infr_core::Exl3Weights) -> Vec<u64> {
    upload_units_with(t, mode, false)
}

/// The one `W_hat` scratch (F16, the dequantized weight) the native path shares between every
/// trellis linear it dequantizes (a batch too long for the trellis GEMVs): the largest of them,
/// a maximum and not a sum. 0 outside [`infr_core::Exl3Weights::Native`] mode or with no trellis
/// linear among `tensors`.
pub fn exl3_scratch_bytes<'a>(
    tensors: impl IntoIterator<Item = &'a TensorInfo>,
    mode: infr_core::Exl3Weights,
) -> u64 {
    tensors
        .into_iter()
        .filter(|t| is_native_trellis(t, mode))
        .map(|t| t.shape.iter().product::<usize>() as u64 * 2)
        .max()
        .unwrap_or(0)
}

/// The weight footprint of `tensors` on a backend whose EXL3 mode is `mode` and whose native
/// `Q8_0` MLA weight acceptance is `accepts_native_q8` ([`weight_footprint`] is the dense,
/// widened-MLA pricing). In [`infr_core::Exl3Weights::Native`] mode an EXL3 linear other than the
/// LM head costs its [`upload_units_with`], and the model one [`exl3_scratch_bytes`] scratch.
fn footprint_of(
    tensors: &[TensorInfo],
    mode: infr_core::Exl3Weights,
    accepts_native_q8: impl Fn(u32, u32, u32, u32) -> bool,
) -> WeightFootprint {
    let mut fp = WeightFootprint {
        dense: exl3_scratch_bytes(tensors, mode),
        expert: 0,
    };
    for t in tensors {
        let widened = mla_weight_widened_f32(t, tensors, &accepts_native_q8);
        let bytes: u64 = upload_units_with(t, mode, widened).iter().sum();
        if t.name.contains("_exps") {
            fp.expert += bytes;
        } else {
            fp.dense += bytes;
        }
    }
    fp
}

/// The weight footprint of `g` on a backend whose EXL3 mode is `mode`, pricing quantized MLA
/// `attn_k_b`/`attn_v_b` conservatively at their widened `f32` size (the `single` route). Use
/// `weight_footprint_for_backend` when a backend is available so native `Q8_0` MLA routes price
/// their un-widened `Q8_0` size.
pub fn weight_footprint_for(g: &Gguf, mode: infr_core::Exl3Weights) -> WeightFootprint {
    footprint_of(g.tensors(), mode, |_, _, _, _| false)
}

/// The weight footprint of `g` on `be`, accounting for both `be`'s EXL3 mode and whether `be`
/// reads quantized MLA `attn_k_b`/`attn_v_b` natively as `Q8_0` or widens them to `f32`.
pub fn weight_footprint_for_backend(
    g: &Gguf,
    be: &dyn infr_core::backend::Backend,
) -> WeightFootprint {
    footprint_of(
        g.tensors(),
        be.capabilities().exl3,
        |nh, kv_lora, qk_nope, v_hd| be.mla_native_q8_weights(nh, kv_lora, qk_nope, v_hd),
    )
}

/// Sum the resident weight footprint across all tensors (MoE-aware). Enumerating every tensor means
/// stacked expert tensors are counted in full, so this is correct for MoE the moment the arch is
/// supported. `token_embd` counts at its NATIVE upload size like every other tensor: the runner
/// uploads it raw-quant — as the lm head for tied models (no `output.weight`), and as the GPU
/// embed-gather table for untied ones (task #28). This used to count the tied case as a dequanted
/// f16 copy (`numel*2`), overstating a big-vocab model by GiBs — gemma-4-31B (262k vocab, Q6_K
/// embd) carried a phantom +1.6 GiB that alone pushed the dense placement into streaming a model
/// whose weights fit resident. (The rare host-embed fallback paths keep the table off-VRAM, so
/// counting it is the safe over-estimate direction there.)
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn weight_footprint(g: &Gguf) -> WeightFootprint {
    footprint_of(
        g.tensors(),
        infr_core::Exl3Weights::DenseF16,
        |_, _, _, _| false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::{DType, Exl3Weights};

    /// Each dtype is priced at the bytes the seam uploads a tensor of that dtype as (the by-name
    /// f32 widenings are outside this function, see its doc). An f32 weight is uploaded as f32, so
    /// pricing it as f16 halved an all-f32 model's footprint: placement then declared it resident
    /// on a device it does not fit.
    #[test]
    fn resident_bytes_follow_the_file_dtype() {
        assert_eq!(tensor_resident_bytes(DType::F32, 1000, 4000, false), 4000);
        assert_eq!(tensor_resident_bytes(DType::F16, 1000, 2000, false), 2000);
        assert_eq!(tensor_resident_bytes(DType::Q8_0, 64, 68, false), 68);
        // Widened to f32 at load (e.g. quantized MLA `attn_k_b`/`attn_v_b` on the single route).
        assert_eq!(tensor_resident_bytes(DType::Q8_0, 64, 68, true), 256);
        // Padded to whole u32 words, as `pad_to_u32_align` uploads it.
        assert_eq!(tensor_resident_bytes(DType::F16, 3, 6, false), 8);
        assert_eq!(tensor_resident_bytes(DType::Q8_0, 32, 34, false), 36);
        // BitNet's packed ternary is widened to f16 at load.
        assert_eq!(tensor_resident_bytes(DType::I2S, 256, 68, false), 512);
        // So is an EXL3 trellis: the dense weight, not the packed bytes, is what sits in memory.
        assert_eq!(tensor_resident_bytes(DType::Exl3, 256, 96, false), 512);
    }

    fn tensor(name: &str, dtype: DType, shape: &[usize], nbytes: usize) -> TensorInfo {
        TensorInfo {
            name: name.into(),
            shape: shape.to_vec(),
            dtype,
            offset: 0,
            nbytes,
        }
    }

    /// A small EXL3 model: two trellis linears of different sizes, the dense head, an F16
    /// embedding table and a norm.
    fn exl3_model() -> Vec<TensorInfo> {
        vec![
            tensor("token_embd.weight", DType::F16, &[128, 1000], 256_000),
            tensor(
                "blk.0.attn_q.weight",
                DType::Exl3,
                &[256, 128],
                3 * 4096 + 2,
            ),
            tensor("blk.0.ffn_up.weight", DType::Exl3, &[256, 512], 3 * 16384),
            tensor("output.weight", DType::Exl3, &[256, 1000], 3 * 32000),
            tensor("output_norm.weight", DType::F32, &[256], 1024),
        ]
    }

    /// Native pricing: each non-head trellis linear is its u32-padded trellis plus `(in + out) * 4`
    /// of sign vectors, the model carries ONE scratch of the largest `numel * 2` (a maximum, not a
    /// sum), the head is its dense `numel * 2`, and every other tensor its raw bytes.
    #[test]
    fn native_footprint_prices_the_trellis_the_signs_and_one_scratch() {
        let t = exl3_model();
        let trellis = (3 * 4096 + 2 + 3) / 4 * 4 + (256 + 128) * 4;
        let up = 3 * 16384 + (256 + 512) * 4;
        let scratch = 256 * 512 * 2;
        let head = 256 * 1000 * 2;
        let want = 256_000 + trellis + up + scratch + head + 1024;
        assert_eq!(
            footprint_of(&t, Exl3Weights::Native, |_, _, _, _| false).dense,
            want as u64
        );
        // The sum of both linears' `W_hat` would be a different number.
        assert_ne!(scratch, 256 * 512 * 2 + 256 * 128 * 2);
        assert_eq!(
            upload_units(&t[1], Exl3Weights::Native),
            vec![(3 * 4096 + 4) as u64, 1024, 512]
        );
        assert_eq!(
            upload_units(&t[3], Exl3Weights::Native),
            vec![head as u64],
            "the LM head stays dense F16"
        );
        assert_eq!(exl3_scratch_bytes(&t, Exl3Weights::Native), scratch as u64);
    }

    /// Outside native mode there is no scratch and no signs: the footprint is the dense one,
    /// exactly what `weight_footprint` prices.
    #[test]
    fn a_dense_mode_footprint_is_the_dense_one() {
        let t = exl3_model();
        let dense = footprint_of(&t, Exl3Weights::DenseF16, |_, _, _, _| false);
        for mode in [
            Exl3Weights::DenseF16Unpadded,
            Exl3Weights::DenseF32,
            Exl3Weights::Refused,
        ] {
            assert_eq!(
                footprint_of(&t, mode, |_, _, _, _| false).total(),
                dense.total(),
                "{mode:?}"
            );
            assert_eq!(exl3_scratch_bytes(&t, mode), 0);
        }
        let want: u64 = t
            .iter()
            .map(|t| tensor_resident_bytes(t.dtype, t.shape.iter().product(), t.nbytes, false))
            .sum();
        assert_eq!(dense.total(), want);
    }

    /// Quantized MLA `attn_k_b`/`attn_v_b` are priced at their widened `f32` size (`numel * 4`)
    /// when the backend falls back to `mla.comp` (`single`), and at their native `Q8_0` size
    /// (u32-padded) when the backend accepts native `Q8_0` weights (`three_step`/`flash`). A
    /// layer with a mixed pair (one `Q8_0`, one `Q5_0`) widens BOTH weights even on a native
    /// `Q8_0` backend, because the three-step lowering requires both to be `Q8_0`.
    #[test]
    fn mla_absorbed_weights_price_widened_f32_or_native_q8_by_route() {
        let kb_numel = 192 * 512 * 20;
        let vb_numel = 512 * 256 * 20;
        let kb_q8 = kb_numel / 32 * 34;
        let vb_q8 = vb_numel / 32 * 34;
        let tensors = vec![
            tensor("blk.0.attn_k_b.weight", DType::Q8_0, &[192, 512, 20], kb_q8),
            tensor("blk.0.attn_v_b.weight", DType::Q8_0, &[512, 256, 20], vb_q8),
            // Layer 1 has Q8_0 k_b + Q5_0 v_b: three-step refuses mixed dtypes, so both widen.
            tensor("blk.1.attn_k_b.weight", DType::Q8_0, &[192, 512, 20], kb_q8),
            tensor(
                "blk.1.attn_v_b.weight",
                DType::Q5_0,
                &[512, 256, 20],
                vb_numel / 32 * 22,
            ),
        ];

        // Single route (backend refuses native Q8_0): every MLA absorbed weight widens to f32.
        let single_fp = footprint_of(&tensors, Exl3Weights::Refused, |_, _, _, _| false);
        assert_eq!(single_fp.dense, (2 * (kb_numel + vb_numel) * 4) as u64);

        // Three-step / flash route (backend accepts native Q8_0 for this shape): layer 0 stays
        // native Q8_0, while layer 1 (mixed Q8_0/Q5_0) still widens both to f32.
        let native_fp = footprint_of(
            &tensors,
            Exl3Weights::Refused,
            |nh, kv_lora, qk_nope, v_hd| {
                nh == 20 && kv_lora == 512 && qk_nope == 192 && v_hd == 256
            },
        );
        let l0_native = ((kb_q8 + 3) & !3) + ((vb_q8 + 3) & !3);
        let l1_widened = (kb_numel + vb_numel) * 4;
        assert_eq!(native_fp.dense, (l0_native + l1_widened) as u64);
    }
}
