use super::*;
use crate::linear::score;
use infr_core::decode_spec::{WEIGHT_QUANTS, block_layout, block_spec};
use infr_core::tensor::DType;

/// The spec-driven builder must produce EXACTLY the byte count the spec claims, for every
/// weight quant. A wrong `block_bytes` shows up here first.
#[test]
fn synth_weight_sizes_match_the_spec() {
    for &dt in WEIGHT_QUANTS {
        let (be, bb) = block_layout(dt);
        let n = be * 7;
        assert_eq!(
            synth_weight(dt, n, 1).len(),
            7 * bb,
            "{dt:?}: synth_weight byte count"
        );
    }
}

/// **The spec↔oracle cross-check.** Feeding the oracle a spec-sized buffer must yield exactly
/// `n_blocks * block_elems` finite values — which independently confirms BOTH halves of the
/// geometry (`block_bytes`, because the oracle consumes the buffer in whole blocks, and
/// `block_elems`, because that is the output length) against the hand-written decoders.
#[test]
fn oracle_agrees_with_the_spec_geometry_for_every_weight_quant() {
    for &dt in WEIGHT_QUANTS {
        let (be, _) = block_layout(dt);
        let n = be * 5;
        let out = dequant_oracle(dt, &synth_weight(dt, n, 7));
        assert_eq!(
            out.len(),
            n,
            "{dt:?}: oracle decoded a different element count"
        );
        assert!(
            out.iter().all(|v| v.is_finite()),
            "{dt:?}: oracle produced a non-finite value from a spec-synthesized block"
        );
    }
}

/// **The scale-slot cross-check.** Doubling the value written to a format's `D` slot must
/// (near-)double the decoded magnitude. If the declared offset pointed at a payload field
/// instead of the real scale, the decoded magnitude would be unchanged (or move randomly) —
/// so this is what actually pins `ScaleSlot::offset` for every format against the decoders.
///
/// Exact doubling is not required: MXFP4's E8M0 only represents powers of two, NVFP4's UE4M3
/// rounds, and IQ1_M's `d` goes through f16. The assertion is that the magnitude tracks the
/// scale within 25%, which no wrong offset would satisfy.
#[test]
fn spec_scale_slots_are_the_real_scales() {
    for &dt in WEIGHT_QUANTS {
        let s = block_spec(dt);
        let (d, min) = synth_scales(dt);
        let n = s.block_elems * 4;
        let base = synth_weight(dt, n, 11);
        // Same payload bytes, `d` (and the affine `min`) doubled.
        let mut scaled = base.clone();
        for blk in scaled.chunks_exact_mut(s.block_bytes) {
            s.write_scales(blk, d * 2.0, min * 2.0);
        }
        let a = dequant_oracle(dt, &base);
        let b = dequant_oracle(dt, &scaled);
        let ma = a.iter().map(|v| v.abs()).fold(0.0, nan_max);
        let mb = b.iter().map(|v| v.abs()).fold(0.0, nan_max);
        assert!(
            ma > 1e-9,
            "{dt:?}: synthesized block decodes to all-zero — synth_scales is degenerate"
        );
        let ratio = mb / ma;
        assert!(
            (1.75..=2.25).contains(&ratio),
            "{dt:?}: doubling the declared D slot changed the decoded magnitude by {ratio:.3}x \
             (expected ~2x) — ScaleSlot::offset does not point at this format's real scale"
        );
    }
}

/// The reference GEMV is the plain triple loop, in f64. Pinned against a hand-computed case so
/// a "clever" rewrite cannot silently change what every backend is measured against.
#[test]
fn ref_linear_is_the_plain_dot_product() {
    let x = [1.0f32, 2.0, 3.0, 4.0]; // m=2, in_f=2
    let w = [1.0f32, 10.0, 100.0, 1000.0]; // out_f=2, in_f=2
    assert_eq!(
        ref_linear(&x, &w, 2, 2, 2),
        vec![21.0, 2100.0, 43.0, 4300.0]
    );
}

/// `weight_quant_cases` covers the full roster with distinct seeds (so two formats never share
/// a payload) and rejects a shape that does not divide by the largest block.
#[test]
fn weight_quant_cases_cover_the_roster() {
    let cases = weight_quant_cases(2, 256, 8);
    assert_eq!(cases.len(), WEIGHT_QUANTS.len());
    for (c, &dt) in cases.iter().zip(WEIGHT_QUANTS) {
        assert_eq!(c.dtype, dt);
    }
    let seeds: std::collections::HashSet<u32> = cases.iter().map(|c| c.seed).collect();
    assert_eq!(seeds.len(), cases.len(), "case seeds must be distinct");
}

/// A vacuous case (all-zero oracle) must FAIL, not silently pass — the classic way a parity
/// suite lies about coverage.
#[test]
fn vacuous_case_is_not_a_pass() {
    let r = CaseReport {
        dtype: DType::Q4K,
        m: 1,
        in_f: 256,
        out_f: 8,
        abs: 0.0,
        rel: 0.0,
        ref_mag: 0.0,
        tol: 1e-2,
    };
    assert!(!r.ok(), "an all-zero oracle must not count as agreement");
}

/// A backend whose output is NaN — everywhere or in one element — must FAIL. The error used to be
/// folded with `f32::max`, which drops NaN operands and scored all-NaN as exact.
#[test]
fn a_nan_output_is_not_a_pass() {
    let case = LinearCase::new(DType::Q4K, 1, 256, 4);
    let want = [1.0f32, -2.0, 0.5, 3.0];
    assert!(
        score(case, &want, &want, 1e-2).ok(),
        "exact output must pass"
    );
    let all_nan = score(case, &want, &[f32::NAN; 4], 1e-2);
    assert!(!all_nan.ok(), "all-NaN output passed: {}", all_nan.line());
    let one_nan = score(case, &want, &[1.0, f32::NAN, 0.5, 3.0], 1e-2);
    assert!(!one_nan.ok(), "one-NaN output passed: {}", one_nan.line());
}

/// `synth_weight` also synthesizes valid BitNet `I2S` bytes (packed ternary codes plus the
/// single trailing per-tensor f32 scale) matching `infr_gguf::nbytes` and `dequant_oracle`.
#[test]
fn synth_weight_i2s_matches_nbytes_and_decodes_to_ternary_values() {
    assert!(synth_weight(DType::I2S, 0, 1).is_empty());
    let n = infr_gguf::dequant::I2S_GROUP_ELEMS * 3;
    let bytes = synth_weight(DType::I2S, n, 7);
    assert_eq!(bytes.len(), infr_gguf::nbytes(DType::I2S, n));
    let out = dequant_oracle(DType::I2S, &bytes);
    assert_eq!(out.len(), n);
    let (d, _) = synth_scales(DType::I2S);
    assert!(
        out.iter()
            .all(|&v| v.is_finite() && (v == -d || v == 0.0 || v == d)),
        "I2S synthetic weights must decode to finite ternary values ±{d} or 0"
    );
    assert!(
        out.iter().any(|&v| v != 0.0),
        "I2S synthetic weights must not be all-zero"
    );
}

/// Either operand NaN gives NaN, in both argument orders, so a fold cannot shed one.
#[test]
fn nan_max_propagates_nan() {
    assert!(nan_max(f32::NAN, 1.0).is_nan() && nan_max(1.0, f32::NAN).is_nan());
    assert!(nan_max64(f64::NAN, 1.0).is_nan() && nan_max64(1.0, f64::NAN).is_nan());
    assert!([1.0, f32::NAN, 2.0].into_iter().fold(0.0, nan_max).is_nan());
    assert_eq!(nan_max(1.0, 2.0), 2.0);
    assert_eq!(nan_max64(3.0, -1.0), 3.0);
}

#[test]
fn nan_plants_covers_the_first_middle_last_and_every_place() {
    let places = nan_plants(&[1.0, 2.0, 3.0, 4.0, 5.0]).map(|p| {
        p.iter()
            .enumerate()
            .filter(|(_, v)| v.is_nan())
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
    });
    assert_eq!(places, [vec![0], vec![2], vec![4], vec![0, 1, 2, 3, 4]]);
}
