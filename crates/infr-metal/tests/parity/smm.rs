//! Register-tiled small-M `simdgroup_float8x8` (`*_smm_rt1` / `*_smm_rt2`) parity and dispatch
//! checks against exact f32 dequantized references across all reachable quantized bases.

use super::linear::{check_linear_woff, ref_linear};
use super::quant_synth::{
    quantize_q4_0, quantize_q8_0, synth_iq_block, synth_iq1m, synth_iq1s, synth_iq2xxs,
    synth_iq3xxs, synth_iq4nl, synth_iq4xs, synth_mxfp4, synth_nvfp4, synth_q1_0_codec,
    synth_q2_0_codec, synth_q4_1, synth_q4k, synth_q5_0, synth_q5_1, synth_q5k, synth_q6k,
    synth_tq1_0_codec, synth_tq2_0,
};
use super::*;
use infr_gguf::dequant::dequant_block;
use infr_testkit::synth_weight;

fn run_smm_case(
    be: &MetalBackend,
    dtype: DType,
    wbytes: Vec<u8>,
    (m, in_f, out_f): (usize, usize, usize),
    expect_kern: &str,
    tol: f32,
) {
    let xs = rand_f32(m * in_f, 701);
    let wref = dequant_block(dtype, &wbytes).unwrap();
    let reference = ref_linear(&xs, &wref, m, in_f, out_f);

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, in_f], dtype));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let bound = vec![(x, f32_bytes(&xs)), (w, wbytes)];
    be.observe_dispatches(true);
    let mtl = run(be, &g, &bound, dst, m * out_f);
    be.assert_kernel_dispatched(expect_kern);
    for (i, (&r, &mm)) in reference.iter().zip(mtl.iter()).enumerate() {
        let err = (r - mm).abs() / r.abs().max(1.0);
        assert!(
            err <= tol,
            "{dtype:?} m={m} out_f={out_f} ({expect_kern}) elem {i}: ref={r} metal={mm} err={err} > {tol}"
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_smm_matches_dequant_reference() {
    let be = MetalBackend::new().expect("metal backend");
    let (in_f, out_f) = (256usize, 95usize);

    // Every native quant base (28 total) across rt1 (m=4 or 5, 8) and rt2 (m=9, 16), with odd
    // out_f=95 exercising tail-row clamping. `IQ4_NL` and `Q5_K` keep `_rt` at m=4, so their rt1
    // check starts at m=5.
    let cases: &[(DType, &str, Vec<u8>, f32, usize)] = &[
        (
            DType::Q4K,
            "linear_q4k",
            synth_q4k(out_f * in_f, 710),
            1e-3,
            4,
        ),
        (
            DType::Q6K,
            "linear_q6k",
            synth_q6k(out_f * in_f, 711),
            1e-3,
            4,
        ),
        (
            DType::Q5K,
            "linear_q5k",
            synth_q5k(out_f * in_f, 712),
            1e-3,
            5,
        ),
        (
            DType::Q3K,
            "linear_q3k",
            synth_weight(DType::Q3K, out_f * in_f, 713),
            1e-3,
            4,
        ),
        (
            DType::Q2K,
            "linear_q2k",
            synth_weight(DType::Q2K, out_f * in_f, 714),
            1e-3,
            4,
        ),
        (
            DType::Q8_0,
            "linear_q8_0",
            quantize_q8_0(&rand_f32(out_f * in_f, 715)),
            1e-3,
            4,
        ),
        (
            DType::Q4_0,
            "linear_q4_0",
            quantize_q4_0(&rand_f32(out_f * in_f, 716)),
            1e-3,
            4,
        ),
        (
            DType::Q4_1,
            "linear_q4_1",
            synth_q4_1(out_f * in_f, 740),
            1e-3,
            4,
        ),
        (
            DType::Q5_0,
            "linear_q5_0",
            synth_q5_0(out_f * in_f, 717),
            1e-3,
            4,
        ),
        (
            DType::Q5_1,
            "linear_q5_1",
            synth_q5_1(out_f * in_f, 741),
            1e-3,
            4,
        ),
        (
            DType::Mxfp4,
            "linear_mxfp4",
            synth_mxfp4(out_f * in_f, 742),
            1e-3,
            4,
        ),
        (
            DType::Nvfp4,
            "linear_nvfp4",
            synth_nvfp4(out_f * in_f, 743),
            1e-3,
            4,
        ),
        (
            DType::Q2_0,
            "linear_q2_0",
            synth_q2_0_codec(64, out_f * in_f, 744),
            1e-3,
            4,
        ),
        (
            DType::Pq2_0,
            "linear_pq2_0",
            synth_q2_0_codec(128, out_f * in_f, 745),
            1e-3,
            4,
        ),
        (
            DType::Tq2_0,
            "linear_tq2_0",
            synth_tq2_0(out_f * in_f, 746),
            1e-3,
            4,
        ),
        (
            DType::Tq1_0,
            "linear_tq1_0",
            synth_tq1_0_codec(256, out_f * in_f, 747),
            1e-3,
            4,
        ),
        (
            DType::Ptq1_0,
            "linear_ptq1_0",
            synth_tq1_0_codec(128, out_f * in_f, 748),
            1e-3,
            4,
        ),
        (
            DType::Q1_0,
            "linear_q1_0",
            synth_q1_0_codec(128, out_f * in_f, 749),
            1e-3,
            4,
        ),
        (
            DType::Pq1_0,
            "linear_pq1_0",
            synth_q1_0_codec(64, out_f * in_f, 750),
            1e-3,
            4,
        ),
        (
            DType::Iq4Nl,
            "linear_iq4nl",
            synth_iq4nl(out_f * in_f, 718),
            1e-3,
            5,
        ),
        (
            DType::Iq4Xs,
            "linear_iq4xs",
            synth_iq4xs(out_f * in_f, 719),
            1e-3,
            4,
        ),
        (
            DType::Iq2Xxs,
            "linear_iq2xxs",
            synth_iq2xxs(out_f * in_f, 720),
            2.5e-3,
            4,
        ),
        (
            DType::Iq3Xxs,
            "linear_iq3xxs",
            synth_iq3xxs(out_f * in_f, 721),
            2.5e-3,
            4,
        ),
        (
            DType::Iq3S,
            "linear_iq3s",
            synth_iq_block(out_f * in_f, 751, 110, 0.002),
            2.5e-3,
            4,
        ),
        (
            DType::Iq2S,
            "linear_iq2s",
            synth_iq_block(out_f * in_f, 722, 82, 0.015),
            2.5e-3,
            4,
        ),
        (
            DType::Iq2Xs,
            "linear_iq2xs",
            synth_iq_block(out_f * in_f, 723, 74, 0.015),
            2.5e-3,
            4,
        ),
        (
            DType::Iq1S,
            "linear_iq1s",
            synth_iq1s(out_f * in_f, 724),
            2.5e-3,
            4,
        ),
        (
            DType::Iq1M,
            "linear_iq1m",
            synth_iq1m(out_f * in_f, 725),
            2.5e-3,
            4,
        ),
    ];

    for (dtype, base, wbytes, tol, m_lo) in cases {
        for (m, suffix) in [
            (*m_lo, "smm_rt1"),
            (8, "smm_rt1"),
            (9, "smm_rt2"),
            (16, "smm_rt2"),
        ] {
            let kern = format!("{base}_{suffix}");
            run_smm_case(&be, *dtype, wbytes.clone(), (m, in_f, out_f), &kern, *tol);
        }
    }

    // Factored `quik4` (`Q2K`) and `quik6` (`Q5K`) via `kquant_native = false`. (`linear_quik8`
    // has no reachable dtype because `Q6K` and `Q8_0` are always native.)
    let mut quik_cfg = Config::default();
    quik_cfg.kernels.metal.kquant_native = false;
    let be_quik = MetalBackend::new_with(Arc::new(quik_cfg)).expect("metal backend");
    for (dtype, base, wbytes) in [
        (
            DType::Q2K,
            "linear_quik4",
            synth_weight(DType::Q2K, out_f * in_f, 752),
        ),
        (DType::Q5K, "linear_quik6", synth_q5k(out_f * in_f, 753)),
    ] {
        for (m, suffix) in [(4usize, "smm_rt1"), (12, "smm_rt2")] {
            let kern = format!("{base}_{suffix}");
            run_smm_case(
                &be_quik,
                dtype,
                wbytes.clone(),
                (m, in_f, out_f),
                &kern,
                1e-3,
            );
        }
    }

    // Measured m=4 `_rt` exceptions stay on `_rt`.
    run_smm_case(
        &be,
        DType::Q5K,
        synth_q5k(out_f * in_f, 712),
        (4, in_f, out_f),
        "linear_q5k_rt",
        1e-3,
    );
    run_smm_case(
        &be,
        DType::Iq4Nl,
        synth_iq4nl(out_f * in_f, 718),
        (4, in_f, out_f),
        "linear_iq4nl_rt",
        1e-3,
    );

    // Fused-QKV slice offsets (`w_off != 0`) through SMM with exact f32 reference.
    check_linear_woff(
        DType::Q4K,
        synth_q4k(256 * in_f, 730),
        4,
        in_f,
        &[128usize, 64, 64],
        false,
        1e-3,
    );
    check_linear_woff(
        DType::Q8_0,
        quantize_q8_0(&rand_f32(256 * in_f, 731)),
        12,
        in_f,
        &[128usize, 64, 64],
        false,
        1e-3,
    );

    // `kernels.metal.smm = false` falls back to `_mrv` at m=4 for Q4_K.
    let mut cfg = Config::default();
    cfg.kernels.metal.smm = false;
    let be_off = MetalBackend::new_with(Arc::new(cfg)).expect("metal backend");
    run_smm_case(
        &be_off,
        DType::Q4K,
        synth_q4k(out_f * in_f, 710),
        (4, in_f, out_f),
        "linear_q4k_mrv",
        1e-3,
    );
}
