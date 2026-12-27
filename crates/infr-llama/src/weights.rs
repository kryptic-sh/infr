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

/// Resident VRAM bytes for one tensor, by its file dtype alone: the file's raw bytes, padded to
/// u32, for every dtype — quant blocks, f16 and f32 alike, as `seam::vulkan_moe_binder` uploads
/// them — except BitNet `I2S` and `Exl3`, which the runner's `wload` host-dequantizes to f16 at
/// load. An `Exl3` weight is priced from its stored shape, which ExLlamaV3 pads to 128, so the
/// price can exceed the real dense weight by the padding, and as F16, the dense weight of every
/// backend that fits its load against a device (Vulkan). The CPU reference's F32 weight is
/// [`exl3_extra_bytes`] more.
///
/// Not priced: `wload` also widens a few tensors to f32 by NAME (an f16/bf16 `ssm_conv1d` or
/// `shortconv.conv` kernel, `.bias` or norm weight, deepseek2's quantised `attn_k_b`/`attn_v_b`),
/// and those still count at their file size here — small tensors.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn tensor_resident_bytes(dtype: infr_core::DType, numel: usize, nbytes: usize) -> u64 {
    if rewritten_at_load(dtype) {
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
/// `mode`: one for a tensor ([`tensor_resident_bytes`]), except a native trellis, which uploads
/// its packed bytes (padded to u32) and its two rotation sign vectors (`suh`, `in` values, and
/// `svh`, `out` values, f32). The one place native weights are priced; the footprint and the
/// pre-load fit's upload units both read it.
pub fn upload_units(t: &TensorInfo, mode: infr_core::Exl3Weights) -> Vec<u64> {
    if is_native_trellis(t, mode) {
        let mut units = vec![((t.nbytes + 3) & !3) as u64];
        units.extend(t.shape.iter().map(|&n| n as u64 * 4));
        units
    } else {
        vec![tensor_resident_bytes(
            t.dtype,
            t.shape.iter().product(),
            t.nbytes,
        )]
    }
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

/// The weight footprint of `tensors` on a backend whose EXL3 mode is `mode` ([`weight_footprint`]
/// is the dense pricing). In [`infr_core::Exl3Weights::Native`] mode an EXL3 linear other than the
/// LM head costs its [`upload_units`], and the model one [`exl3_scratch_bytes`] scratch.
fn footprint_of(tensors: &[TensorInfo], mode: infr_core::Exl3Weights) -> WeightFootprint {
    let mut fp = WeightFootprint {
        dense: exl3_scratch_bytes(tensors, mode),
        expert: 0,
    };
    for t in tensors {
        let bytes: u64 = upload_units(t, mode).iter().sum();
        if t.name.contains("_exps") {
            fp.expert += bytes;
        } else {
            fp.dense += bytes;
        }
    }
    fp
}

/// The weight footprint of `g` on a backend whose EXL3 mode is `mode`: [`weight_footprint`] for a
/// dense mode, and in [`infr_core::Exl3Weights::Native`] mode each non-head trellis linear priced as
/// its upload units plus one shared `W_hat` scratch.
pub fn weight_footprint_for(g: &Gguf, mode: infr_core::Exl3Weights) -> WeightFootprint {
    footprint_of(g.tensors(), mode)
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
    footprint_of(g.tensors(), infr_core::Exl3Weights::DenseF16)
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
        assert_eq!(tensor_resident_bytes(DType::F32, 1000, 4000), 4000);
        assert_eq!(tensor_resident_bytes(DType::F16, 1000, 2000), 2000);
        assert_eq!(tensor_resident_bytes(DType::Q8_0, 64, 68), 68);
        // Padded to whole u32 words, as `pad_to_u32_align` uploads it.
        assert_eq!(tensor_resident_bytes(DType::F16, 3, 6), 8);
        // BitNet's packed ternary is widened to f16 at load.
        assert_eq!(tensor_resident_bytes(DType::I2S, 256, 68), 512);
        // So is an EXL3 trellis: the dense weight, not the packed bytes, is what sits in memory.
        assert_eq!(tensor_resident_bytes(DType::Exl3, 256, 96), 512);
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
        assert_eq!(footprint_of(&t, Exl3Weights::Native).dense, want as u64);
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
        let dense = footprint_of(&t, Exl3Weights::DenseF16);
        for mode in [
            Exl3Weights::DenseF16Unpadded,
            Exl3Weights::DenseF32,
            Exl3Weights::Refused,
        ] {
            assert_eq!(footprint_of(&t, mode).total(), dense.total(), "{mode:?}");
            assert_eq!(exl3_scratch_bytes(&t, mode), 0);
        }
        let want: u64 = t
            .iter()
            .map(|t| tensor_resident_bytes(t.dtype, t.shape.iter().product(), t.nbytes))
            .sum();
        assert_eq!(dense.total(), want);
    }
}
