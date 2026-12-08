//! EXL3 weights on the CPU backend: each linear is dequantized once at load into the dense F16
//! weight the CPU runs natively, as `wload` does for BitNet `I2S` (plan 31 S7c).
//!
//! The dense weight is the full `W = diag(suh) · H · W_hat · H · diag(svh)` of
//! [`infr_gguf::exl3::dequant_exl3`], rounded to F16, which is the precision ExLlamaV3's own
//! reconstructed weight has. It costs `16 / K` times the packed trellis in RAM (the packed bytes
//! stay mapped beside it); the native trellis dot that removes that cost is not written yet.
//! Vulkan and Metal refuse an EXL3 model until their kernels exist.

use crate::seam::wshape::expected_weight_shape;
use crate::Config;
use anyhow::{anyhow, bail, Result as AResult};
use infr_gguf::exl3::HADAMARD_BLOCK;
use infr_gguf::{Exl3Weight, Gguf};
use std::collections::BTreeMap;

/// The name [`infr_core::backend::Backend::name`] gives the CPU backend: the one backend that
/// runs an EXL3 weight.
const CPU_BACKEND: &str = "cpu";

/// Refuse an EXL3 model on any backend but the CPU, before a weight is uploaded.
pub(super) fn refuse_off_cpu(backend: &str, exl3: &BTreeMap<String, Exl3Weight>) -> AResult<()> {
    match exl3.keys().next() {
        Some(name) if backend != CPU_BACKEND => bail!(
            "the model is EXL3 (e.g. '{name}'), and EXL3 on the {backend} backend is not \
             implemented yet (plan 31 S7d, S7e); run it on the CPU backend"
        ),
        _ => Ok(()),
    }
}

/// A weight's real `[in, out]` (GGUF `ne[0]`, `ne[1]`): the shape the model's metadata implies.
/// ExLlamaV3 zero-pads a linear's widths up to a multiple of [`HADAMARD_BLOCK`], so the stored
/// shape is that shape padded and nothing else; any other mismatch is refused.
pub(super) fn real_shape(c: &Config, name: &str, g: &Gguf) -> AResult<[usize; 2]> {
    let w = g.exl3_weights().get(name).ok_or_else(|| {
        anyhow!("{name} is EXL3, but the model lists no EXL3 linear of that name")
    })?;
    let stored = [w.in_features, w.out_features];
    let Some(want) = expected_weight_shape(c, name) else {
        return Ok(stored);
    };
    match want[..] {
        [i, o]
            if i.next_multiple_of(HADAMARD_BLOCK) == stored[0]
                && o.next_multiple_of(HADAMARD_BLOCK) == stored[1] =>
        {
            Ok([i, o])
        }
        _ => bail!(
            "EXL3 weight {name} is stored as {stored:?}, but this model's metadata implies \
             {want:?} (stored widths are the real ones padded to {HADAMARD_BLOCK})"
        ),
    }
}

/// The dense F16 weight of the EXL3 linear `name`, in the layout the graph indexes: GGUF order,
/// one row of `in` values per output, so the transpose of ExLlamaV3's `[in, out]` `W` with the
/// padding sliced back off. Little-endian bytes.
pub(super) fn dense_f16(c: &Config, name: &str, g: &Gguf) -> AResult<Vec<u8>> {
    let [rows_in, rows_out] = real_shape(c, name, g)?;
    let w = &g.exl3_weights()[name];
    let bytes = |n: &str| g.tensor_bytes_arc(n).map_err(|e| anyhow!("{n}: {e}"));
    let full = infr_gguf::exl3::dequant_exl3(
        &bytes(name)?,
        &bytes(&w.suh)?,
        &bytes(&w.svh)?,
        w.in_features,
        w.out_features,
        usize::from(w.bits),
    )
    .map_err(|e| anyhow!("{name}: {e}"))?;
    let mut out = Vec::with_capacity(rows_in * rows_out * 2);
    for o in 0..rows_out {
        out.extend(
            (0..rows_in)
                .map(|i| infr_gguf::dequant::f32_to_f16_sat(full[i * w.out_features + o]))
                .flat_map(|h| h.to_le_bytes()),
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear() -> BTreeMap<String, Exl3Weight> {
        let w = Exl3Weight {
            in_features: 128,
            out_features: 128,
            bits: 3,
            suh: "blk.0.attn_q.exl3_suh".into(),
            svh: "blk.0.attn_q.exl3_svh".into(),
        };
        BTreeMap::from([("blk.0.attn_q.weight".to_string(), w)])
    }

    /// Only the CPU backend runs an EXL3 model, and a refusal names the backend and the weight.
    #[test]
    fn the_gpu_backends_refuse_an_exl3_model_and_the_cpu_does_not() {
        assert!(refuse_off_cpu("cpu", &linear()).is_ok());
        for backend in ["vulkan", "metal"] {
            let why = refuse_off_cpu(backend, &linear())
                .expect_err("a GPU backend must refuse EXL3")
                .to_string();
            assert!(
                why.contains(backend) && why.contains("blk.0.attn_q.weight"),
                "{why}"
            );
        }
        // A model with no EXL3 weight is none of this module's business on any backend.
        assert!(refuse_off_cpu("vulkan", &BTreeMap::new()).is_ok());
    }
}
