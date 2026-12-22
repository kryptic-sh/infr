//! EXL3 weights on the CPU and Vulkan backends: each linear is dequantized once at load into the
//! dense weight the backend runs natively, as `wload` does for BitNet `I2S`, or, on a backend
//! whose mode is [`Exl3Weights::Native`], stays a packed trellis between the rotations the graph
//! applies around it. [`Exl3Weights::RotatedF16`] builds that same graph over the dense rotated
//! weight.
//!
//! The dense weight is the full `W = diag(suh) · H · W_hat · H · diag(svh)` of
//! [`infr_gguf::exl3::dequant_exl3`]. Production backends round it to F16, which is the precision
//! ExLlamaV3's own reconstructed weight has; the CPU reference mode the tolerance gate scores
//! against keeps the f32 `W` whole, so the reference carries none of the F16 weight's rounding.
//! It costs `16 / K` times the packed trellis in memory for F16 and twice that for F32 (the
//! packed bytes stay mapped beside it); the native mode removes that cost. Metal refuses an EXL3
//! model.

use crate::Config;
use crate::seam::wshape::expected_weight_shape;
use anyhow::{Result as AResult, anyhow, bail};
use infr_core::{DType, Exl3Weights, Graph, Op, TensorId};
use infr_gguf::exl3::HADAMARD_BLOCK;
use infr_gguf::{Exl3Weight, Gguf};
use std::collections::{BTreeMap, HashMap};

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
    refuse_unrotated(mode, g.exl3_weights().keys().map(String::as_str))?;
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
             implemented yet; run it on the CPU or Vulkan backend"
        ),
        _ => Ok(()),
    }
}

use crate::weights::EXL3_DENSE_HEAD as LM_HEAD;

/// Whether the EXL3 weight `name` is loaded in the rotated basis in `mode`, for the graph to
/// rotate around.
pub(super) fn takes_rotations(mode: Exl3Weights, name: &str) -> bool {
    mode.rotates() && name != LM_HEAD
}

/// The projections the native graph rotates around: the dense transformer's own attention and
/// feed-forward linears. Any other EXL3 weight would reach a `Linear` the builder does not wrap in
/// its rotations, and read the product in the wrong basis, so the load refuses it by name.
fn rotated_projection(name: &str) -> bool {
    const STEMS: [&str; 7] = [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ];
    name == LM_HEAD
        || name.strip_prefix("blk.").is_some_and(|rest| {
            rest.split_once('.').is_some_and(|(layer, tail)| {
                layer.parse::<usize>().is_ok()
                    && tail
                        .strip_suffix(".weight")
                        .is_some_and(|stem| STEMS.contains(&stem))
            })
        })
}

/// Refuse, in a mode that [`Exl3Weights::rotates`], an EXL3 weight that is not one of the
/// [`rotated_projection`]s.
fn refuse_unrotated<'a>(
    mode: Exl3Weights,
    mut names: impl Iterator<Item = &'a str>,
) -> AResult<()> {
    if !mode.rotates() {
        return Ok(());
    }
    match names.find(|n| !rotated_projection(n)) {
        Some(name) => bail!(
            "EXL3 weight {name} is not an attention or feed-forward projection of a dense \
             transformer, the only linears the native Vulkan path rotates around; \
             run this model on the CPU backend, or set `exl3.native` to false to run its dense \
             F16 weights"
        ),
        None => Ok(()),
    }
}

/// The graph handles of the rotations a native EXL3 linear sits between: the sign vectors of each
/// rotated-basis weight, and the two scratch activations the rotated product passes through.
pub(super) struct Rotations {
    /// A rotated-basis weight's `(suh, svh / HADAMARD_BLOCK)` handles.
    pub signs: HashMap<TensorId, (TensorId, TensorId)>,
    /// Holds the forward rotation's result, the rotated `Linear`'s input.
    pub x_rot: TensorId,
    /// Holds the rotated `Linear`'s result, the inverse rotation's input.
    pub y_rot: TensorId,
}

impl Rotations {
    /// `dst[m, out_f] = x[m, in_f] · W^T`: a plain `Linear` for a weight with no rotations, else
    /// `W = diag(suh) · H · W_hat · H · diag(svh)` as the graph `Hadamard(forward, suh)`, `Linear`
    /// on the rotated weight (the product `x_rot · W_hat`),
    /// `Hadamard(inverse, svh / HADAMARD_BLOCK)`. The butterflies are unnormalized, so the two
    /// `1 / sqrt(HADAMARD_BLOCK)` of the two `H` are the `1 / HADAMARD_BLOCK` in the second sign
    /// vector.
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a graph handle or an op constant of one emit step"
    )]
    pub fn linear(
        &self,
        g: &mut Graph,
        x: TensorId,
        weight: TensorId,
        dst: TensorId,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let Some(&(suh, svh)) = self.signs.get(&weight) else {
            g.push(Op::Linear {
                x,
                weight,
                dst,
                m: m as u32,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            return;
        };
        let block = HADAMARD_BLOCK as u32;
        g.push(Op::Hadamard {
            x,
            signs: suh,
            dst: self.x_rot,
            rows: m as u32,
            n: in_f as u32,
            block,
            inverse: false,
        });
        g.push(Op::Linear {
            x: self.x_rot,
            weight,
            dst: self.y_rot,
            m: m as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        g.push(Op::Hadamard {
            x: self.y_rot,
            signs: svh,
            dst,
            rows: m as u32,
            n: out_f as u32,
            block,
            inverse: true,
        });
    }
}

/// The sign-vector handles of the rotated-basis weights a graph declares: `weights` pairs each
/// declared weight handle with the upload slot it binds. A weight whose slot is in `exl3_weights`,
/// the ascending slots of every rotated-basis weight in upload order (`Uploader::exl3_weights`),
/// gets the `(suh, svh)` pair the uploader placed at `exl3_sign_start + 2 * rank` and `+ 1`, where
/// `rank` is that slot's position in `exl3_weights`. The loader uploads every such weight's `suh`
/// then `svh` after all other weights, so a partial layer span declares the pairs of the slots
/// it holds and skips those of the slots outside the span.
pub(super) fn pair_signs(
    weights: &[(TensorId, usize)],
    exl3_weights: &[usize],
    exl3_sign_start: usize,
    mut declare: impl FnMut(usize) -> TensorId,
) -> HashMap<TensorId, (TensorId, TensorId)> {
    let mut pairs = HashMap::new();
    for &(w, slot) in weights {
        let Ok(rank) = exl3_weights.binary_search(&slot) else {
            continue;
        };
        let suh = declare(exl3_sign_start + 2 * rank);
        pairs.insert(w, (suh, declare(exl3_sign_start + 2 * rank + 1)));
    }
    pairs
}

/// The scale vectors of a native linear, as the f32 vectors of its two rotations: `suh` (the
/// left rotation's signs, `in` values) and `svh / HADAMARD_BLOCK` (the right rotation's signs
/// with both `1 / sqrt(128)` normalizations folded in, `out` values). Both stored fp16 vectors
/// widen exactly, and the division is by a power of two, so the fold is exact.
pub(super) fn rotation_signs(name: &str, g: &Gguf) -> AResult<(Vec<f32>, Vec<f32>)> {
    let w = g.exl3_weights().get(name).ok_or_else(|| {
        anyhow!("{name} is EXL3, but the model lists no EXL3 linear of that name")
    })?;
    let bytes = |tensor: &str, len: usize| {
        let b = g
            .tensor_bytes_arc(tensor)
            .map_err(|e| anyhow!("{tensor}: {e}"))?;
        if b.len() != len * 2 {
            bail!(
                "{tensor} must hold {len} fp16 values, got {} bytes",
                b.len()
            );
        }
        Ok::<_, anyhow::Error>(b)
    };
    Ok(fold_signs(
        &bytes(&w.suh, w.in_features)?,
        &bytes(&w.svh, w.out_features)?,
    ))
}

/// [`rotation_signs`] over the stored fp16 vectors' little-endian bytes.
fn fold_signs(suh: &[u8], svh: &[u8]) -> (Vec<f32>, Vec<f32>) {
    let widen = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| half::f16::from_le_bytes(b).to_f32())
            .collect()
    };
    let mut svh = widen(svh);
    svh.iter_mut().for_each(|s| *s /= HADAMARD_BLOCK as f32);
    (widen(suh), svh)
}

/// Refuse, in [`Exl3Weights::DenseF16Unpadded`] mode and one that [`Exl3Weights::rotates`], a
/// weight whose stored widths are its real ones padded to [`HADAMARD_BLOCK`]: the GPU paths do not
/// pad activations, and the rotated weight cannot be cut back to its real widths. Each item is
/// `(name, stored, real)`, the real shape being the error [`real_shape`] gave when the model's
/// metadata disagrees.
fn refuse_padded<'a>(
    mode: Exl3Weights,
    weights: impl Iterator<Item = (&'a str, [usize; 2], AResult<[usize; 2]>)>,
) -> AResult<()> {
    if mode != Exl3Weights::DenseF16Unpadded && !mode.rotates() {
        return Ok(());
    }
    for (name, stored, real) in weights {
        let real = real?;
        if real != stored {
            bail!(
                "EXL3 weight {name} is stored at {stored:?} for a real shape of {real:?}: \
                 ExLlamaV3 padded it to a multiple of {HADAMARD_BLOCK}, which the GPU backends \
                 do not run; run this model on the CPU backend"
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
    for v in gguf_order(&full, [rows_in, rows_out], w.out_features) {
        match dtype {
            DType::F32 => out.extend(v.to_le_bytes()),
            _ => out.extend(infr_gguf::dequant::f32_to_f16_sat(v).to_le_bytes()),
        }
    }
    Ok((out, dtype))
}

/// The rotated weight `W_hat` of the EXL3 linear `name` as a dense F16 weight in the layout the
/// graph indexes ([`dense`]'s): the values the GPU's trellis kernels decode, which
/// [`Exl3Weights::RotatedF16`] multiplies between the rotations. Little-endian bytes.
pub(super) fn rotated_dense(c: &Config, name: &str, g: &Gguf) -> AResult<(Vec<u8>, DType)> {
    let real = real_shape(c, name, g)?;
    let w = &g.exl3_weights()[name];
    let trellis = g
        .tensor_bytes_arc(name)
        .map_err(|e| anyhow!("{name}: {e}"))?;
    let what = infr_gguf::exl3::dequant_exl3_rotated(
        &trellis,
        w.in_features,
        w.out_features,
        usize::from(w.bits),
    )
    .map_err(|e| anyhow!("{name}: {e}"))?;
    let out = gguf_order(&what, real, w.out_features)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    Ok((out, DType::F16))
}

/// The `[in, out]` values of `full`, row-major with `stride` outputs to a row, in GGUF order (one
/// row of `rows_in` values per output), cut to `rows_in` by `rows_out`.
fn gguf_order<T: Copy>(
    full: &[T],
    [rows_in, rows_out]: [usize; 2],
    stride: usize,
) -> impl Iterator<Item = T> + '_ {
    (0..rows_out).flat_map(move |o| (0..rows_in).map(move |i| full[i * stride + o]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::TensorDesc;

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
            Exl3Weights::Native,
            Exl3Weights::RotatedF16,
        ] {
            assert!(refuse_unsupported("any", mode, &linear()).is_ok());
        }
        let why = refuse_unsupported("metal", Exl3Weights::Refused, &linear())
            .expect_err("a backend with no EXL3 mode must refuse")
            .to_string();
        assert!(
            why.contains("metal")
                && why.contains("blk.0.attn_q.weight")
                && why.contains("CPU or Vulkan"),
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
                    && !why.contains("CPU or Vulkan"),
                "{why}"
            );
        }
    }

    /// Only the unpadded and rotating modes refuse a padded width, naming the weight and both
    /// shapes.
    #[test]
    fn a_padded_width_is_refused_in_every_mode_that_takes_none() {
        let padded = || [("blk.0.ffn_down.weight", [256, 128], Ok([192, 128]))].into_iter();
        for mode in [
            Exl3Weights::DenseF16,
            Exl3Weights::DenseF32,
            Exl3Weights::Refused,
        ] {
            assert!(refuse_padded(mode, padded()).is_ok(), "{mode:?}");
        }
        for mode in [
            Exl3Weights::DenseF16Unpadded,
            Exl3Weights::Native,
            Exl3Weights::RotatedF16,
        ] {
            let why = refuse_padded(mode, padded())
                .expect_err("a padded width must be refused")
                .to_string();
            assert!(
                why.contains("blk.0.ffn_down.weight")
                    && why.contains("[256, 128]")
                    && why.contains("[192, 128]")
                    && why.contains("CPU backend"),
                "{why}"
            );
            let exact = [("blk.0.attn_q.weight", [128, 128], Ok([128, 128]))].into_iter();
            assert!(refuse_padded(mode, exact).is_ok());
        }
    }

    /// The rotating modes keep every projection of a dense transformer, and the dense head, as the
    /// weights they rotate around, and refuse any other EXL3 weight by name; the other modes ask
    /// nothing.
    #[test]
    fn native_mode_takes_only_the_projections_it_rotates_around() {
        let ok = [
            "blk.0.attn_q.weight",
            "blk.27.attn_k.weight",
            "blk.3.attn_v.weight",
            "blk.3.attn_output.weight",
            "blk.12.ffn_gate.weight",
            "blk.12.ffn_up.weight",
            "blk.12.ffn_down.weight",
            "output.weight",
        ];
        assert!(refuse_unrotated(Exl3Weights::Native, ok.into_iter()).is_ok());
        assert!(refuse_unrotated(Exl3Weights::RotatedF16, ok.into_iter()).is_ok());
        for bad in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.attn_q_a.weight",
            "blk.x.attn_q.weight",
            "blk.0.attn_qkv.weight",
            "token_embd.weight",
        ] {
            let why = refuse_unrotated(Exl3Weights::Native, [bad].into_iter())
                .expect_err("an unrotated weight must be refused")
                .to_string();
            assert!(why.contains(bad) && why.contains("exl3.native"), "{why}");
            assert!(refuse_unrotated(Exl3Weights::RotatedF16, [bad].into_iter()).is_err());
            assert!(refuse_unrotated(Exl3Weights::DenseF16, [bad].into_iter()).is_ok());
        }
        for mode in [Exl3Weights::Native, Exl3Weights::RotatedF16] {
            assert!(takes_rotations(mode, "blk.0.attn_q.weight"));
            assert!(!takes_rotations(mode, "output.weight"));
        }
        assert!(!takes_rotations(
            Exl3Weights::DenseF16Unpadded,
            "blk.0.attn_q.weight"
        ));
    }

    /// A deterministic synthetic EXL3 linear: any `bits * 16` words of a tile are a valid tile, so
    /// pseudo-random bytes are a trellis; the scale vectors are fp16 values of both signs.
    struct Linear {
        in_f: usize,
        out_f: usize,
        bits: usize,
        trellis: Vec<u8>,
        suh: Vec<u8>,
        svh: Vec<u8>,
    }

    fn synthetic_linear(in_f: usize, out_f: usize, bits: usize) -> Linear {
        let mut rng = rngr::Lcg32::new(0x9e37_79b9);
        let mut next = move || rng.next_u32() >> 8;
        let trellis = (0..in_f * out_f / 256 * 16 * bits * 2)
            .map(|_| next() as u8)
            .collect();
        let mut scales = |n: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|_| {
                    let mag = 0.5 + (next() % 16) as f32 / 16.0;
                    let v = if next() % 2 == 0 { mag } else { -mag };
                    half::f16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        let (suh, svh) = (scales(in_f), scales(out_f));
        Linear {
            in_f,
            out_f,
            bits,
            trellis,
            suh,
            svh,
        }
    }

    impl Linear {
        /// `x · W` for `m` rows of `x`, with `W = diag(suh) · H · W_hat · H · diag(svh)` from
        /// `dequant_exl3`, the host definition of the format.
        fn reference(&self, x: &[f32], m: usize) -> Vec<f32> {
            let w = infr_gguf::exl3::dequant_exl3(
                &self.trellis,
                &self.suh,
                &self.svh,
                self.in_f,
                self.out_f,
                self.bits,
            )
            .unwrap();
            // `ref_linear` takes `[out][in]`, ExLlamaV3's `W` is `[in][out]`.
            let wt: Vec<f32> = (0..self.out_f)
                .flat_map(|o| (0..self.in_f).map(move |i| (i, o)))
                .map(|(i, o)| w[i * self.out_f + o])
                .collect();
            infr_testkit::ref_linear(x, &wt, m, self.in_f, self.out_f)
        }

        /// The graph `Rotations::linear` builds for `m` rows over a weight handle of dtype
        /// `weight_dt`: the input, the weight, its two sign vectors and the output.
        fn graph(
            &self,
            m: usize,
            weight_dt: DType,
        ) -> (Graph, TensorId, TensorId, [TensorId; 2], TensorId) {
            let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
            let mut g = Graph::new();
            let x = g.input(f32d(m * self.in_f));
            let w = g.weight(TensorDesc::new(vec![self.in_f * self.out_f], weight_dt));
            let (suh, svh) = (g.weight(f32d(self.in_f)), g.weight(f32d(self.out_f)));
            let width = self.in_f.max(self.out_f);
            let rot = Rotations {
                signs: HashMap::from([(w, (suh, svh))]),
                x_rot: g.internal(f32d(m * width)),
                y_rot: g.internal(f32d(m * width)),
            };
            let y = g.output(f32d(m * self.out_f));
            rot.linear(&mut g, x, w, y, m, self.in_f, self.out_f);
            (g, x, w, [suh, svh], y)
        }

        fn signs(&self) -> [Vec<u8>; 2] {
            let (suh, svh) = fold_signs(&self.suh, &self.svh);
            [suh, svh].map(|v| infr_testkit::f32_bytes(&v))
        }
    }

    fn activations(m: usize, n: usize) -> Vec<f32> {
        (0..m * n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02)
            .collect()
    }

    fn worst_of_rms(got: &[f32], want: &[f32]) -> f64 {
        let rms =
            (want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
        got.iter()
            .zip(want)
            .map(|(g, w)| (f64::from(*g) - f64::from(*w)).abs())
            .fold(0.0, infr_testkit::nan_max64)
            / rms
    }

    /// The graph shape is the weight's product: `Hadamard(forward, suh)`, `Linear` on `W_hat`,
    /// `Hadamard(inverse, svh / HADAMARD_BLOCK)` on the CPU backend, with `W_hat` the dense rotated
    /// weight, gives `x · W` of `dequant_exl3` (the order, the transpose and the normalization).
    #[test]
    fn the_rotated_linear_is_the_products_of_the_dense_weight() {
        let (m, lin) = (3, synthetic_linear(256, 384, 3));
        let x = activations(m, lin.in_f);
        let (g, xi, wi, [suh, svh], yi) = lin.graph(m, DType::F16);
        let what =
            infr_gguf::exl3::dequant_exl3_rotated(&lin.trellis, lin.in_f, lin.out_f, lin.bits)
                .unwrap();
        // The GGUF order the graph's `Linear` reads: one row of `in` values per output.
        let dense: Vec<u8> = (0..lin.out_f)
            .flat_map(|o| (0..lin.in_f).map(move |i| (i, o)))
            .flat_map(|(i, o)| what[i * lin.out_f + o].to_le_bytes())
            .collect();
        let [suh_b, svh_b] = lin.signs();
        let got = infr_testkit::run_graph(
            &infr_cpu::CpuBackend::new(),
            &g,
            &[
                (xi, infr_testkit::f32_bytes(&x)),
                (wi, dense),
                (suh, suh_b),
                (svh, svh_b),
            ],
            yi,
            m * lin.out_f,
        );
        let off = worst_of_rms(&got, &lin.reference(&x, m));
        assert!(
            off < 1e-4,
            "{off:.2e} of the output RMS off the dense weight"
        );
    }

    /// On Vulkan the same graph over the packed trellis matches the host's `x · W` and takes the
    /// kernels the plan names: the trellis GEMV for one row, the multi-row trellis GEMV up to
    /// `EXL3_MROW_MAX` rows, past that the dequantizer and an f16 product of its `W_hat` (the
    /// multi-row f16 GEMV up to `GEMV_MROW_M16_ROWS` rows, the fma GEMM beyond). Which kernels
    /// were built is what shows the route, since the routes agree on the product.
    ///
    /// One bound holds every route, row by row, the two past `EXL3_MROW_MAX` rows too. Each sums
    /// the same `in_f` products per output in f32, of f32 activations and exact f16 weights
    /// widened to f32, and rounds no operand. They differ in the order of the sum, and in whether
    /// a product is rounded before it is added: the trellis GEMVs write `fma`, while the
    /// multi-row f16 GEMV (`native_gemv_bf16.comp`) and the fma GEMM (`native_gemm_fma.comp`)
    /// multiply and then add, which a driver may or may not contract. Nothing is `precise`. With
    /// rounding errors of either sign, the error of an `n`-term f32 sum is about
    /// `u · sqrt(n / 2)` of the output's RMS (`u = 2^-24`), a few times that for the worst output
    /// of a row; the bound leaves room for that, for the rounded products, for the rotations'
    /// butterfly stages and for the host's own sums. It is an estimate of that kind, not the
    /// worst case of every error falling one way.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn the_native_route_runs_the_kernels_its_row_count_names() {
        let lin = synthetic_linear(256, 384, 3);
        let [suh_b, svh_b] = lin.signs();
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Route {
            OneRow,
            MultiRow,
            Dequant,
        }
        let max_mrow = infr_vulkan::EXL3_MROW_MAX;
        let max_gemv = infr_vulkan::GEMV_MROW_M16_ROWS;
        for (m, want) in [
            (1, Route::OneRow),
            (max_mrow, Route::MultiRow),
            (max_mrow + 1, Route::Dequant),
            (max_gemv + 1, Route::Dequant),
        ] {
            let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new())
            else {
                return;
            };
            let x = activations(m, lin.in_f);
            let (g, xi, wi, [suh, svh], yi) = lin.graph(m, DType::Exl3);
            let got = infr_testkit::run_graph(
                &vk,
                &g,
                &[
                    (xi, infr_testkit::f32_bytes(&x)),
                    (wi, lin.trellis.clone()),
                    (suh, suh_b.clone()),
                    (svh, svh_b.clone()),
                ],
                yi,
                m * lin.out_f,
            );
            let built = vk.built_kernel_names();
            eprintln!("m={m} built {built:?}");
            let has = |stem: &str| built.iter().any(|k| k.starts_with(stem));
            let ran = [
                (Route::OneRow, has("exl3_mmv_w") || has("exl3_mmv_had_w")),
                (Route::MultiRow, has("exl3_mmv_mrow_w")),
                (Route::Dequant, has("exl3_dequant")),
            ];
            for (route, ran) in ran {
                assert_eq!(
                    ran,
                    route == want,
                    "m={m} wanted {want:?}, {route:?}: {built:?}"
                );
            }
            if want == Route::Dequant {
                let caps = infr_core::Backend::capabilities(&vk);
                // The multi-row f16 GEMV pins a subgroup width of 32 or 64; a device that can
                // pin neither takes the fma GEMM for those rows too.
                let pins =
                    |w| caps.subgroup_min > 0 && caps.subgroup_min <= w && w <= caps.subgroup_max;
                let product = if m <= max_gemv && (pins(32) || pins(64)) {
                    "native_mrow_f16_m16"
                } else {
                    "native_gemm_fma_f16"
                };
                let products: Vec<_> = built.iter().filter(|k| k.starts_with("native_")).collect();
                assert_eq!(
                    products,
                    [&product],
                    "m={m}: the product of W_hat, {built:?}"
                );
            }
            let off = got
                .chunks(lin.out_f)
                .zip(lin.reference(&x, m).chunks(lin.out_f))
                .map(|(g, w)| worst_of_rms(g, w))
                .fold(0.0, infr_testkit::nan_max64);
            eprintln!("m={m}: {off:.2e} of a row's output RMS off the host");
            assert!(
                off < 1e-5,
                "m={m}: {off:.2e} of a row's output RMS off the host"
            );
        }
    }

    /// A weight is paired with the signs uploaded for it, by position among the rotated-basis
    /// weights: rotated ones interleaved with other weights.
    #[test]
    fn signs_are_paired_with_their_rotated_weight_by_upload_order() {
        let ids: Vec<(TensorId, usize)> = (0..5).map(|i| (TensorId(i), i as usize)).collect();
        let exl3_weights = [1usize, 3, 4];
        let pairs = pair_signs(&ids, &exl3_weights, 10, |slot| TensorId(slot as u32));
        let want = HashMap::from([
            (ids[1].0, (TensorId(10), TensorId(11))),
            (ids[3].0, (TensorId(12), TensorId(13))),
            (ids[4].0, (TensorId(14), TensorId(15))),
        ]);
        assert_eq!(pairs, want);
        // A partial layer span declares only its own slots: slot 1 keeps its rank (0), slot 4
        // keeps its rank among all uploads (2) and pairs with the (14, 15) uploaded for it, and
        // the absent slot 3 gets no pair.
        let partial: Vec<(TensorId, usize)> = vec![(TensorId(1), 1), (TensorId(4), 4)];
        let pairs = pair_signs(&partial, &exl3_weights, 10, |slot| TensorId(slot as u32));
        let want = HashMap::from([
            (TensorId(1), (TensorId(10), TensorId(11))),
            (TensorId(4), (TensorId(14), TensorId(15))),
        ]);
        assert_eq!(pairs, want);
        assert!(!pairs.contains_key(&TensorId(3)));
    }

    /// Three projections of one input (q, k, v: one `in_f`, three outputs) with signs of their
    /// own, in one graph: each output is its own linear's product, so no linear took another's
    /// `suh` or `svh`.
    #[test]
    fn each_projection_of_one_input_takes_its_own_signs() {
        let (m, in_f) = (2, 256);
        let lins: Vec<Linear> = [128, 256, 128]
            .iter()
            .enumerate()
            .map(|(i, &out)| {
                let mut l = synthetic_linear(in_f, out, 3);
                // Distinct signs per linear: the generator is deterministic, so rotate the scales.
                l.suh.rotate_left(2 * (i + 1));
                l.svh.rotate_left(2 * (i + 3));
                l
            })
            .collect();
        let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
        let mut g = Graph::new();
        let x = g.input(f32d(m * in_f));
        let mut signs = HashMap::new();
        let mut handles = Vec::new();
        for l in &lins {
            let w = g.weight(TensorDesc::new(vec![in_f * l.out_f], DType::F16));
            let (suh, svh) = (g.weight(f32d(in_f)), g.weight(f32d(l.out_f)));
            signs.insert(w, (suh, svh));
            handles.push((w, suh, svh));
        }
        let rot = Rotations {
            signs,
            x_rot: g.internal(f32d(m * 256)),
            y_rot: g.internal(f32d(m * 256)),
        };
        let outs: Vec<TensorId> = lins.iter().map(|l| g.output(f32d(m * l.out_f))).collect();
        for ((l, &(w, ..)), &y) in lins.iter().zip(&handles).zip(&outs) {
            rot.linear(&mut g, x, w, y, m, in_f, l.out_f);
        }
        let xs = activations(m, in_f);
        let mut bound = vec![(x, infr_testkit::f32_bytes(&xs))];
        for (l, &(w, suh, svh)) in lins.iter().zip(&handles) {
            let what =
                infr_gguf::exl3::dequant_exl3_rotated(&l.trellis, in_f, l.out_f, l.bits).unwrap();
            let dense: Vec<u8> = (0..l.out_f)
                .flat_map(|o| (0..in_f).map(move |i| (i, o)))
                .flat_map(|(i, o)| what[i * l.out_f + o].to_le_bytes())
                .collect();
            let [suh_b, svh_b] = l.signs();
            bound.extend([(w, dense), (suh, suh_b), (svh, svh_b)]);
        }
        // `run_graph` reads one output: read each in turn on a fresh run.
        for (l, &y) in lins.iter().zip(&outs) {
            let got =
                infr_testkit::run_graph(&infr_cpu::CpuBackend::new(), &g, &bound, y, m * l.out_f);
            let off = worst_of_rms(&got, &l.reference(&xs, m));
            assert!(off < 1e-4, "{off:.2e} of the output RMS off its own weight");
        }
        // The check can fail: another linear's signs on the same weight give another product.
        let (a, b) = (&lins[0], &lins[2]);
        assert_ne!(a.signs(), b.signs());
    }
}
