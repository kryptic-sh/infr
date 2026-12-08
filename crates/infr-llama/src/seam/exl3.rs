//! EXL3 weights on the CPU and Vulkan backends: each linear is dequantized once at load into the
//! dense weight the backend runs natively, as `wload` does for BitNet `I2S` (plan 31 S7c, S7d-1).
//!
//! The dense weight is the full `W = diag(suh) · H · W_hat · H · diag(svh)` of
//! [`infr_gguf::exl3::dequant_exl3`]. Production backends round it to F16, which is the precision
//! ExLlamaV3's own reconstructed weight has; the CPU reference mode the tolerance gate scores
//! against keeps the f32 `W` whole, so the reference carries none of the F16 weight's rounding.
//! It costs `16 / K` times the packed trellis in memory for F16 and twice that for F32 (the
//! packed bytes stay mapped beside it); the native trellis kernels that remove that cost are not
//! written yet. Metal refuses an EXL3 model until S7e.

use crate::seam::wshape::expected_weight_shape;
use crate::Config;
use anyhow::{anyhow, bail, Result as AResult};
use infr_core::{DType, Exl3Weights};
use infr_gguf::exl3::HADAMARD_BLOCK;
use infr_gguf::{Exl3Weight, Gguf};
use std::collections::BTreeMap;

/// What `backend` does with the model's EXL3 weights: the mode its capabilities name, or the
/// reason it takes none, before a weight is uploaded. A model with no EXL3 weight is none of this
/// module's business on any backend.
pub(super) fn weight_mode(
    backend: &str,
    mode: Exl3Weights,
    c: &Config,
    g: &Gguf,
) -> AResult<Exl3Weights> {
    refuse_unsupported(backend, mode, g.exl3_weights())?;
    refuse_padded(
        mode,
        g.exl3_weights().iter().map(|(name, w)| {
            let stored = [w.in_features, w.out_features];
            (name.as_str(), stored, real_shape(c, name, g))
        }),
    )?;
    Ok(mode)
}

/// Refuse an EXL3 model on a backend that has no way to run one.
fn refuse_unsupported(
    backend: &str,
    mode: Exl3Weights,
    exl3: &BTreeMap<String, Exl3Weight>,
) -> AResult<()> {
    match exl3.keys().next() {
        // The multi-device wrappers are named `vulkan-<scheme>` (tensor-parallel,
        // expert-parallel, pipeline); one that refuses is not waiting on Metal.
        Some(name) if mode == Exl3Weights::Refused && backend.starts_with("vulkan-") => bail!(
            "the model is EXL3 (e.g. '{name}'), and EXL3 on the {backend} backend is not \
             supported yet (multi-GPU tensor-parallel, expert-parallel and pipeline runs refuse \
             it); run it on a single Vulkan device or on the CPU backend"
        ),
        Some(name) if mode == Exl3Weights::Refused => bail!(
            "the model is EXL3 (e.g. '{name}'), and EXL3 on the {backend} backend is not \
             implemented yet (plan 31 S7e); run it on the CPU or Vulkan backend"
        ),
        _ => Ok(()),
    }
}

/// Refuse, in [`Exl3Weights::DenseF16Unpadded`] mode, a weight whose stored widths are its real
/// ones padded to [`HADAMARD_BLOCK`]: the native GPU path will not pad activations, so the dense
/// path holds the same line. Each item is `(name, stored, real)`, the real shape being the error
/// [`real_shape`] gave when the model's metadata disagrees.
fn refuse_padded<'a>(
    mode: Exl3Weights,
    weights: impl Iterator<Item = (&'a str, [usize; 2], AResult<[usize; 2]>)>,
) -> AResult<()> {
    if mode != Exl3Weights::DenseF16Unpadded {
        return Ok(());
    }
    for (name, stored, real) in weights {
        let real = real?;
        if real != stored {
            bail!(
                "EXL3 weight {name} is stored at {stored:?} for a real shape of {real:?}: \
                 ExLlamaV3 padded it to a multiple of {HADAMARD_BLOCK}, which the GPU backends \
                 do not run (plan 31 S7d); run this model on the CPU backend"
            );
        }
    }
    Ok(())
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

/// The dense weight of the EXL3 linear `name` in `mode`, in the layout the graph indexes: GGUF
/// order, one row of `in` values per output, so the transpose of ExLlamaV3's `[in, out]` `W` with
/// the padding sliced back off. Little-endian bytes, F16 rounded once from the f32 `W` or, in
/// [`Exl3Weights::DenseF32`] mode, the f32 `W` itself.
pub(super) fn dense(
    c: &Config,
    name: &str,
    g: &Gguf,
    mode: Exl3Weights,
) -> AResult<(Vec<u8>, DType)> {
    let Some(elem) = mode.element_bytes() else {
        bail!("{name}: the backend takes no EXL3 weight");
    };
    let dtype = if mode == Exl3Weights::DenseF32 {
        DType::F32
    } else {
        DType::F16
    };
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
    let mut out = Vec::with_capacity(rows_in * rows_out * elem);
    for o in 0..rows_out {
        for i in 0..rows_in {
            let v = full[i * w.out_features + o];
            match dtype {
                DType::F32 => out.extend(v.to_le_bytes()),
                _ => out.extend(infr_gguf::dequant::f32_to_f16_sat(v).to_le_bytes()),
            }
        }
    }
    Ok((out, dtype))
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

    /// A backend that names no EXL3 mode refuses the model, naming the backend and the weight;
    /// every mode that takes one does not, and a model with no EXL3 weight is nobody's business.
    #[test]
    fn a_backend_without_an_exl3_mode_refuses_an_exl3_model() {
        for mode in [
            Exl3Weights::DenseF16,
            Exl3Weights::DenseF16Unpadded,
            Exl3Weights::DenseF32,
        ] {
            assert!(refuse_unsupported("any", mode, &linear()).is_ok());
        }
        let why = refuse_unsupported("metal", Exl3Weights::Refused, &linear())
            .expect_err("a backend with no EXL3 mode must refuse")
            .to_string();
        assert!(
            why.contains("metal") && why.contains("blk.0.attn_q.weight") && why.contains("S7e"),
            "{why}"
        );
        assert!(refuse_unsupported("metal", Exl3Weights::Refused, &BTreeMap::new()).is_ok());
        // A multi-device wrapper is not told to wait for Metal.
        for wrapper in [
            "vulkan-tensor-parallel",
            "vulkan-expert-parallel",
            "vulkan-pipeline",
        ] {
            let why = refuse_unsupported(wrapper, Exl3Weights::Refused, &linear())
                .expect_err("a multi-device wrapper must refuse")
                .to_string();
            assert!(
                why.contains(wrapper)
                    && why.contains("multi-GPU")
                    && why.contains("single Vulkan device")
                    && !why.contains("S7e"),
                "{why}"
            );
        }
    }

    /// Only the unpadded mode refuses a padded width, naming the weight and both shapes.
    #[test]
    fn a_padded_width_is_refused_only_in_the_unpadded_mode() {
        let padded = || [("blk.0.ffn_down.weight", [256, 128], Ok([192, 128]))].into_iter();
        for mode in [
            Exl3Weights::DenseF16,
            Exl3Weights::DenseF32,
            Exl3Weights::Refused,
        ] {
            assert!(refuse_padded(mode, padded()).is_ok(), "{mode:?}");
        }
        let why = refuse_padded(Exl3Weights::DenseF16Unpadded, padded())
            .expect_err("a padded width must be refused")
            .to_string();
        assert!(
            why.contains("blk.0.ffn_down.weight")
                && why.contains("[256, 128]")
                && why.contains("[192, 128]"),
            "{why}"
        );
        let exact = [("blk.0.attn_q.weight", [128, 128], Ok([128, 128]))].into_iter();
        assert!(refuse_padded(Exl3Weights::DenseF16Unpadded, exact).is_ok());
    }
}
