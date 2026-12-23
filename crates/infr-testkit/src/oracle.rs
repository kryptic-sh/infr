//! The host references a backend is scored against.

use infr_core::tensor::DType;

/// Host decode oracle: `infr_gguf::dequant::dequant_block`. Named so a parity test reads as
/// "compare against the oracle", and so there is exactly one place to change if the oracle moves.
pub fn dequant_oracle(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    infr_gguf::dequant::dequant_block(dtype, bytes)
        .unwrap_or_else(|e| panic!("host dequant oracle failed for {dtype:?}: {e}"))
}

/// Reference GEMV/GEMM: `dst[r, o] = Σ_i x[r, i] · w[o, i]`, `w` row-major `[out_f, in_f]`.
/// Accumulated in f64 and rounded once, so the reference itself contributes no reassociation
/// error to the comparison — the measured gap is the DEVICE's, not the oracle's.
pub fn ref_linear(x: &[f32], w: &[f32], m: usize, in_f: usize, out_f: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * out_f];
    for r in 0..m {
        for o in 0..out_f {
            let mut acc = 0f64;
            for i in 0..in_f {
                acc += x[r * in_f + i] as f64 * w[o * in_f + i] as f64;
            }
            out[r * out_f + o] = acc as f32;
        }
    }
    out
}
