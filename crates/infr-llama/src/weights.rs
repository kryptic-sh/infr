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
#[cfg_attr(infr_profile, infr_prof::instrument)]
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
/// them — except BitNet `I2S`, which the runner's `wload` host-dequantizes to f16 at load.
///
/// Not priced: `wload` also widens a few tensors to f32 by NAME (an f16/bf16 `ssm_conv1d` or
/// `shortconv.conv` kernel, deepseek2's quantised `attn_k_b`/`attn_v_b`), and those still count
/// at their file size here — small tensors; see `docs/backlog.md` B193.
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub(crate) fn tensor_resident_bytes(dtype: infr_core::DType, numel: usize, nbytes: usize) -> u64 {
    if dtype == infr_core::DType::I2S {
        (numel * 2) as u64 // dequantized to f16
    } else {
        ((nbytes + 3) & !3) as u64 // raw, padded to u32 alignment
    }
}

/// Resident VRAM bytes for tensor `t` of `g`, in the form the runner uploads it: its file form for
/// every tensor ([`tensor_resident_bytes`]) but the one `INFR_HEAD_Q4` re-quantizes at load
/// ([`crate::head_q4`]), which counts at its re-quantized size.
pub(crate) fn upload_resident_bytes(g: &Gguf, t: &infr_core::TensorInfo) -> u64 {
    let (dtype, nbytes) = crate::head_q4::upload_form(g.tensors(), t);
    tensor_resident_bytes(dtype, t.shape.iter().product(), nbytes)
}

/// Sum the resident weight footprint across all tensors (MoE-aware). Enumerating every tensor means
/// stacked expert tensors are counted in full, so this is correct for MoE the moment the arch is
/// supported. `token_embd` counts at its NATIVE upload size like every other tensor: the runner
/// uploads it raw-quant — as the lm head for tied models (no `output.weight`), and as the GPU
/// embed-gather table for untied ones (task #28). This used to count the tied case as a dequanted
/// f16 copy (`numel*2`), overstating a big-vocab model by GiBs — gemma-4-31B (262k vocab, Q6_K
/// embd) carried a phantom +1.6 GiB that alone pushed the dense placement into streaming a model
/// whose weights fit resident. (The rare host-embed fallback paths keep the table off-VRAM, so
/// counting it is the safe over-estimate direction there.) Under `INFR_HEAD_Q4` a tied Q8_0 table
/// counts at the Q4_0 size the runner uploads it as ([`upload_resident_bytes`]).
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub fn weight_footprint(g: &Gguf) -> WeightFootprint {
    let mut dense = 0u64;
    let mut expert = 0u64;
    for t in g.tensors() {
        let bytes = upload_resident_bytes(g, t);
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
    }
}
