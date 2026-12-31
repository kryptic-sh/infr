//! `Linear` over the codebook i-quants.

use super::linear::{
    check_linear_add_fusion, check_linear_woff, check_quant_linear_parity,
    check_quant_linear_parity_impl, check_quant_linear_parity_no_smm,
    check_quant_linear_parity_no_smm_kernel, check_quant_linear_parity_tol,
};
use super::quant_synth::{
    synth_iq_block, synth_iq1m, synth_iq1s, synth_iq2xxs, synth_iq3xxs, synth_iq4nl, synth_iq4xs,
};
use super::*;

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq4nl_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 94usize);
    check_quant_linear_parity(DType::Iq4Nl, synth_iq4nl(out_f * in_f, 121), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq4nl_multirow_matches_dequant_reference() {
    let (m, in_f, out_f) = (8usize, 256usize, 94usize);
    check_quant_linear_parity(DType::Iq4Nl, synth_iq4nl(out_f * in_f, 118), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq4nl_small_multirow_matches_dequant_reference() {
    let (m, in_f, out_f) = (4usize, 256usize, 128usize);
    check_quant_linear_parity(DType::Iq4Nl, synth_iq4nl(out_f * in_f, 117), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq4nl_split_k_matches_dequant_reference() {
    // m=9 keeps clear of the 2..=8 `_mrv` band and, with SMM off, lands on `cmm_ks` (m <= 64).
    let (m, in_f, out_f) = (9usize, 256usize, 64usize);
    check_quant_linear_parity_no_smm_kernel(
        DType::Iq4Nl,
        synth_iq4nl(out_f * in_f, 124),
        m,
        in_f,
        out_f,
        1e-3,
        true,
        "linear_iq4nl_cmm_ks",
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_iq4nl_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    check_linear_add_fusion(DType::Iq4Nl, synth_iq4nl(out_f * in_f, 120), in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq4xs_matches_dequant_reference() {
    let (m, in_f, out_f) = (2usize, 256usize, 96usize);
    check_quant_linear_parity(DType::Iq4Xs, synth_iq4xs(out_f * in_f, 122), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq4xs_split_k_matches_dequant_reference() {
    // m=9 keeps clear of the 2..=8 `_mrv` band and, with SMM off, lands on `cmm_ks` (m <= 64).
    let (m, in_f, out_f) = (9usize, 256usize, 64usize);
    check_quant_linear_parity_no_smm_kernel(
        DType::Iq4Xs,
        synth_iq4xs(out_f * in_f, 125),
        m,
        in_f,
        out_f,
        1e-3,
        true,
        "linear_iq4xs_cmm_ks",
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_iq4xs_gemv() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    check_linear_woff(
        DType::Iq4Xs,
        synth_iq4xs(256 * in_f, 123),
        1,
        in_f,
        &slices,
        false,
        1e-3,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq2xxs_matches_dequant_reference() {
    // f32 routes: GEMV (m=1) and RT (m=2, out_f%64!=0). 5e-3: the decode is bit-exact vs
    // dequant_block (verified by inspection), but IQ2_XXS's signed grid values cancel heavily in
    // the dot product, so the f32 kernel (16-lane tree reduction) reassociates away from
    // ref_linear's sequential f32 sum more than the denser K-quants do — the benign class the
    // deep-k 2.5e-3 tolerances already document.
    for (m, in_f, out_f) in [(1usize, 256usize, 96usize), (2, 256, 96)] {
        check_quant_linear_parity_tol(
            DType::Iq2Xxs,
            synth_iq2xxs(out_f * in_f, 210),
            m,
            in_f,
            out_f,
            5e-3,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq2xxs_gemm_matches_dequant_reference() {
    // m=4 with default SMM runs pure-f32; m=4 with smm=false keeps `cmm_ks` covered (f16 ref);
    // m=18 routes to `cmm` when out_f % 64 == 0 (else `hmm`).
    check_quant_linear_parity_impl(
        DType::Iq2Xxs,
        synth_iq2xxs(128 * 512, 211),
        4,
        512,
        128,
        2.5e-3,
        false,
    );
    check_quant_linear_parity_no_smm(
        DType::Iq2Xxs,
        synth_iq2xxs(128 * 512, 211),
        4,
        512,
        128,
        2.5e-3,
        true,
    );
    check_quant_linear_parity_impl(
        DType::Iq2Xxs,
        synth_iq2xxs(128 * 512, 211),
        18,
        512,
        128,
        2.5e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_iq2xxs_gemv() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    check_linear_woff(
        DType::Iq2Xxs,
        synth_iq2xxs(256 * in_f, 211),
        1,
        in_f,
        &slices,
        false,
        1e-3,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq3xxs_matches_dequant_reference() {
    for (m, in_f, out_f) in [(1usize, 256usize, 96usize), (2, 256, 96)] {
        check_quant_linear_parity_tol(
            DType::Iq3Xxs,
            synth_iq3xxs(out_f * in_f, 310),
            m,
            in_f,
            out_f,
            5e-3,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq3xxs_gemm_matches_dequant_reference() {
    // m=4 with default SMM runs pure-f32; m=4 with smm=false keeps `cmm_ks` covered (f16 ref);
    // m=18 routes to `cmm` when out_f % 64 == 0 (else `hmm`).
    check_quant_linear_parity_impl(
        DType::Iq3Xxs,
        synth_iq3xxs(128 * 512, 311),
        4,
        512,
        128,
        2.5e-3,
        false,
    );
    check_quant_linear_parity_no_smm(
        DType::Iq3Xxs,
        synth_iq3xxs(128 * 512, 311),
        4,
        512,
        128,
        2.5e-3,
        true,
    );
    check_quant_linear_parity_impl(
        DType::Iq3Xxs,
        synth_iq3xxs(128 * 512, 311),
        18,
        512,
        128,
        2.5e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_iq3xxs_gemv() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    check_linear_woff(
        DType::Iq3Xxs,
        synth_iq3xxs(256 * in_f, 312),
        1,
        in_f,
        &slices,
        false,
        1e-3,
    );
}

fn iq_parity_suite(dtype: DType, bpb: usize, d: f32, seed: u32) {
    // f32 routes: GEMV (m=1), RT (m=2, out_f%64!=0). 5e-3 for the signed-codebook reassociation.
    for (m, in_f, out_f) in [(1usize, 256usize, 96usize), (2, 256, 96)] {
        check_quant_linear_parity_tol(
            dtype,
            synth_iq_block(out_f * in_f, seed, bpb, d),
            m,
            in_f,
            out_f,
            5e-3,
        );
    }
    // m=4 with default SMM runs pure-f32; m=4 with smm=false keeps `cmm_ks` covered (f16 ref);
    // m=18 routes to `cmm` when out_f % 64 == 0 (else `hmm`).
    check_quant_linear_parity_impl(
        dtype,
        synth_iq_block(128 * 512, seed + 1, bpb, d),
        4,
        512,
        128,
        2.5e-3,
        false,
    );
    check_quant_linear_parity_no_smm(
        dtype,
        synth_iq_block(128 * 512, seed + 1, bpb, d),
        4,
        512,
        128,
        2.5e-3,
        true,
    );
    check_quant_linear_parity_impl(
        dtype,
        synth_iq_block(128 * 512, seed + 1, bpb, d),
        18,
        512,
        128,
        2.5e-3,
        true,
    );
    // w_off (fused-QKV slices) through the GEMV.
    check_linear_woff(
        dtype,
        synth_iq_block(256 * 256, seed + 2, bpb, d),
        1,
        256,
        &[128usize, 64, 64],
        false,
        1e-3,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq2xs_matches_dequant_reference() {
    iq_parity_suite(DType::Iq2Xs, 74, 0.015, 410);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq2s_matches_dequant_reference() {
    iq_parity_suite(DType::Iq2S, 82, 0.015, 420);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq3s_matches_dequant_reference() {
    iq_parity_suite(DType::Iq3S, 110, 0.002, 430);
}

// Same coverage as `iq_parity_suite` (GEMV m=1, RT m=2, cmm m=4, hmm m=18, fused-QKV w_off), but
// the IQ1 synth builders differ per format (IQ1_M packs d into trailing scales), so take the
// builder as a closure. Tolerances match the signed-codebook reassociation the other grid i-quants
// document.
fn iq1_parity_suite(dtype: DType, seed: u32, synth: impl Fn(usize, u32) -> Vec<u8>) {
    for (m, in_f, out_f) in [(1usize, 256usize, 96usize), (2, 256, 96)] {
        check_quant_linear_parity_tol(dtype, synth(out_f * in_f, seed), m, in_f, out_f, 5e-3);
    }
    check_quant_linear_parity_impl(
        dtype,
        synth(128 * 512, seed + 1),
        4,
        512,
        128,
        2.5e-3,
        false,
    );
    check_quant_linear_parity_no_smm(dtype, synth(128 * 512, seed + 1), 4, 512, 128, 2.5e-3, true);
    check_quant_linear_parity_impl(
        dtype,
        synth(128 * 512, seed + 1),
        18,
        512,
        128,
        2.5e-3,
        true,
    );
    check_linear_woff(
        dtype,
        synth(256 * 256, seed + 2),
        1,
        256,
        &[128usize, 64, 64],
        false,
        1e-3,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq1s_matches_dequant_reference() {
    iq1_parity_suite(DType::Iq1S, 440, synth_iq1s);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_iq1m_matches_dequant_reference() {
    iq1_parity_suite(DType::Iq1M, 450, synth_iq1m);
}
