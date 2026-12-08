//! Weight-footprint accounting: how many VRAM bytes a model's weights will occupy once resident
//! (dense vs MoE-expert), mirroring the native-dtype upload policy used by the production
//! agnostic-seam loaders.
use infr_core::WeightSource;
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
/// and those still count at their file size here — small tensors; see `docs/backlog.md` B193.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn tensor_resident_bytes(dtype: infr_core::DType, numel: usize, nbytes: usize) -> u64 {
    if matches!(dtype, infr_core::DType::I2S | infr_core::DType::Exl3) {
        (numel * 2) as u64 // dequantized to f16
    } else {
        ((nbytes + 3) & !3) as u64 // raw, padded to u32 alignment
    }
}

/// What `mode`'s dense EXL3 weights cost over the F16 [`tensor_resident_bytes`] prices them at.
pub(crate) fn exl3_extra_bytes(g: &Gguf, mode: infr_core::Exl3Weights) -> u64 {
    let Some(elem) = mode.element_bytes() else {
        return 0;
    };
    g.tensors()
        .iter()
        .filter(|t| t.dtype == infr_core::DType::Exl3)
        .map(|t| (t.shape.iter().product::<usize>() * (elem - 2)) as u64)
        .sum()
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
    let mut dense = 0u64;
    let mut expert = 0u64;
    for t in g.tensors() {
        let numel: usize = t.shape.iter().product();
        let bytes = tensor_resident_bytes(t.dtype, numel, t.nbytes);
        if t.name.contains("_exps") {
            expert += bytes;
        } else {
            dense += bytes;
        }
    }
    WeightFootprint { dense, expert }
}

#[cfg(test)]
mod tests {
    use super::tensor_resident_bytes;
    use infr_core::DType;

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
}
