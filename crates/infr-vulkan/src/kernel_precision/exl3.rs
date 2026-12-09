//! The EXL3 trellis families of the per-kernel GPU harness (plan 23 S5h). EXL3 multiplies in the
//! rotated basis: `Hadamard(forward, suh)`, the `Linear` on the rotated weight `W_hat`, then
//! `Hadamard(inverse, svh / 128)`. One row runs the trellis GEMV (`exl3_mmv_*`), more rows
//! dequantize `W_hat` once (`exl3_dequant_*`) and take the f16-weight GEMM the weight would take as
//! an F16 one (`native_gemm_fma_f16`, or with `exl3.prefill_coopmat` on the cooperative-matrix
//! tile): that GEMM is S5d's `float_gemm_fma` and `float_gemm_coopmat` case, so only its inputs
//! are EXL3's.
//!
//! **The dequant is exact.** Each element of `W_hat` is a 16-bit window of the tile's bit ring
//! (integer shifts), hashed through the 3inst codebook (integer multiply, add, mask and xor), and
//! the sum of the two f16 halves of the result rounded to f16 once: integer arithmetic and one
//! correctly rounded operation. So every build (`_t2`, `_t4`, `_t8`, the tiles per workgroup) is
//! held to `infr_gguf::exl3::dequant_exl3_rotated`, bit for bit, at several bit widths. That is
//! the spec's exactness, not a model of an order.
//!
//! **Plan 23 S10** ([`measure_exl3_prefill_coopmat`]): `exl3.prefill_coopmat` (off by default
//! since `18d0cdb9`) keeps EXL3's prefill off the f16-operand coopmat GEMM, which rounds the
//! activations to f16 where the fma GEMM keeps them f32: a change of declared data type. The
//! measurement runs both GEMMs on what EXL3 hands them, `W_hat` from the host decoder and rotated
//! activations with an outlier, each against S5d's bound for the kernel that ran (the floor
//! `Order::CoopmatRdna3` on the RX 7900 XTX), and, since that bound is taken over the operands as
//! the kernel's descriptor rounds them and so cannot see the f16 rounding, each leg's offset from
//! one reference: the f64 product over the f32 activations.
//!
//! **Planted fault**: the dequant decoded at the wrong bit width disagrees with the GPU.
//!
//! **Not yet covered** (`B-S5H-LEFT`): the trellis GEMV and the Hadamard transforms, which a
//! change in flight reshapes (the rotations folded into the GEMV and its reduce, whose new stem
//! `exl3_reduce_had` is not on this tree yet).

use super::direct::{down, record, run_direct_family, up, zeros, DirectCase, Judged};
use super::moe::OUTLIER_SWEEP;
use super::{expected_stem, run, score_run, Case, Inputs, Lcg};
use half::f16;
use infr_core::backend::BufferUsage;
use infr_core::tensor::DType;

/// The case ids of these families, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 1] = ["exl3_dequant"];

/// A trellis of `in_f × out_f` weights at `bits` bits each: any bits are a valid trellis.
fn trellis(in_f: usize, out_f: usize, bits: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    (0..in_f * out_f * bits / 8)
        .map(|_| rng.bits() as u8)
        .collect()
}

/// Run the dequant build of `tiles` tiles per workgroup: `W_hat`'s f16 bits.
fn run_dequant(
    be: &crate::VulkanBackend,
    t: &[u8],
    (in_f, out_f, bits, tiles): (usize, usize, usize, usize),
) -> Result<Vec<u16>, String> {
    let bt = up(be, t, BufferUsage::Activations);
    let dst = zeros(be, in_f * out_f * 2);
    record(be, |rec| {
        rec.exl3_dequant_tiles(bt.as_ref(), dst.as_ref(), in_f, out_f, bits, tiles)
            .map_err(|e| e.to_string())
    })?;
    Ok(bytemuck::cast_slice(&down(be, dst.as_ref(), in_f * out_f * 2)).to_vec())
}

/// The host decoder's `W_hat` bits at `bits` bits, in the GPU's layout: `exl3_dequant` stores
/// `[out][in]` (the f16 GEMM's weight), `dequant_exl3_rotated` returns `[in][out]`.
fn host_what(t: &[u8], in_f: usize, out_f: usize, bits: usize) -> Vec<u16> {
    let w = infr_gguf::exl3::dequant_exl3_rotated(t, in_f, out_f, bits).expect("a whole trellis");
    (0..in_f * out_f)
        .map(|i| w[(i % in_f) * out_f + i / in_f].to_bits())
        .collect()
}

/// `got` against `want`, bit for bit.
fn judge_exact(got: &[u16], want: &[u16]) -> Judged {
    let bad = got.iter().zip(want).filter(|(a, b)| a != b).count();
    Judged {
        score: None,
        rms: false,
        fail: (bad > 0).then(|| format!("{bad} of {} elements differ from the host", want.len())),
        note: format!("{} elements bit for bit", want.len()),
        order: Vec::new(),
    }
}

const DEQUANT_IN: usize = 256;
const DEQUANT_OUT: usize = 128;

fn dequant_case(bits: usize, tiles: usize) -> DirectCase {
    let stem = match tiles {
        2 => "exl3_dequant_t2",
        4 => "exl3_dequant_t4",
        _ => "exl3_dequant_t8",
    };
    DirectCase {
        family: "exl3_dequant",
        label: format!("bits={bits} in={DEQUANT_IN} out={DEQUANT_OUT}"),
        stems: vec![stem],
        judged: stem,
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let t = trellis(
                DEQUANT_IN,
                DEQUANT_OUT,
                bits,
                bits as u64 * 97 + tiles as u64,
            );
            let got = run_dequant(be, &t, (DEQUANT_IN, DEQUANT_OUT, bits, tiles))?;
            Ok(judge_exact(
                &got,
                &host_what(&t, DEQUANT_IN, DEQUANT_OUT, bits),
            ))
        }),
    }
}

fn cases() -> Vec<DirectCase> {
    let mut out = Vec::new();
    for tiles in [2, 4, 8] {
        for bits in [1, 2, 3, 4, 5, 8] {
            out.push(dequant_case(bits, tiles));
        }
    }
    out
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn exl3_dequant_matches_its_emulation() {
    run_direct_family("exl3_dequant", cases());
}

/// The dequant decoded at the wrong bit width: the GPU's 4-bit `W_hat` against the host's decode
/// of the same bytes at 2 bits (the geometry holds: twice the elements).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_trellis_width_disagrees_with_the_gpu() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted trellis width: no Vulkan device");
        return;
    };
    let t = trellis(DEQUANT_IN, DEQUANT_OUT, 4, 5);
    let got = run_dequant(&be, &t, (DEQUANT_IN, DEQUANT_OUT, 4, 4)).unwrap();
    judge_exact(&got, &host_what(&t, DEQUANT_IN, DEQUANT_OUT, 4))
        .verdict()
        .expect("the right width matches");
    let wrong = host_what(&t, 2 * DEQUANT_IN, DEQUANT_OUT, 2);
    let err = judge_exact(&got, &wrong[..got.len()])
        .verdict()
        .expect_err("a wrong width must disagree");
    say!("planted wrong trellis width, caught: {err}");
}

// ─── plan 23 S10 ──────────────────────────────────────────────────────────────────────────────

/// The rotation block of EXL3 (`infr_gguf::exl3::HADAMARD_BLOCK`).
const BLOCK: usize = infr_gguf::exl3::HADAMARD_BLOCK;

/// The column of row 0 that carries the planted outlier, before the rotation spreads it over its
/// block.
const OUTLIER_COLUMN: usize = 5;

/// The prefill rows the measurement runs.
const PREFILL_ROWS: usize = 64;

/// `m` rows of `k` activations rotated as EXL3's forward Hadamard leaves them: values over three
/// decades with signs, row 0 carrying one activation of `magnitude` (an invented first-token
/// outlier, as [`super::moe::OUTLIER`] is), each row times random signs and through the normalized
/// 128-block Walsh-Hadamard transform, in f64 then rounded once.
fn rotated(m: usize, k: usize, seed: u64, magnitude: f32) -> Vec<f32> {
    let mut rng = Lcg(seed);
    let mut x: Vec<f64> = (0..m * k)
        .map(|_| f64::from(rng.value(false, 3.0)) * if rng.bits() & 1 == 0 { 1.0 } else { -1.0 })
        .collect();
    x[OUTLIER_COLUMN] = f64::from(magnitude);
    for blk in x.chunks_mut(BLOCK) {
        let mut len = 1;
        while len < BLOCK {
            for i in (0..BLOCK).filter(|i| i % (2 * len) < len) {
                let (a, b) = (blk[i], blk[i + len]);
                blk[i] = a + b;
                blk[i + len] = a - b;
            }
            len *= 2;
        }
    }
    x.iter()
        .map(|v| (v / (BLOCK as f64).sqrt()) as f32)
        .collect()
}

/// MEASUREMENT for plan 23 S10, `exl3.prefill_coopmat`: the f16-weight GEMM EXL3's prefill takes,
/// on `W_hat` from the host decoder (2 and 4 bits) and rotated activations with an outlier at each
/// magnitude of [`OUTLIER_SWEEP`], on the cooperative-matrix tile (what the workaround avoids) and
/// on the fma tile (what it takes). Each leg is held to S5d's bound for the kernel that ran (the
/// worst fraction of the bound and the RMS over its own order's floor, `Order::CoopmatRdna3` on an
/// RDNA3 device), and both report their offset from one reference, the f64 product over the f32
/// activations, over all rows and over the outlier's row: the only figure that sees the coopmat
/// leg's f16 activations. A device without cooperative matrices prints the coopmat leg as
/// skipped. Gates only that every run passes its own bound.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn measure_exl3_prefill_coopmat() {
    for magnitude in OUTLIER_SWEEP {
        for bits in [2usize, 4] {
            for k in [512usize, super::LONG_K] {
                if !prefill_legs(magnitude, bits, k) {
                    return;
                }
            }
        }
    }
}

/// Both legs of [`measure_exl3_prefill_coopmat`] at one shape; `false` where no device opens.
fn prefill_legs(magnitude: f32, bits: usize, k: usize) -> bool {
    let n = super::N;
    let t = trellis(k, n, bits, (bits * k) as u64);
    let what = infr_gguf::exl3::dequant_exl3_rotated(&t, k, n, bits).unwrap();
    // The Linear's weight is `[n, k]`: W_hat transposed.
    let wt: Vec<f16> = (0..n * k).map(|i| what[(i % k) * n + i / k]).collect();
    let inp = Inputs {
        x: rotated(PREFILL_ROWS, k, k as u64 + bits as u64, magnitude),
        w: wt.iter().map(|h| h.to_f32()).collect(),
        w_bytes: wt.iter().flat_map(|h| h.to_le_bytes()).collect(),
    };
    let reference: Vec<f64> = (0..PREFILL_ROWS * n)
        .map(|i| {
            let (row, col) = (i / n, i % n);
            inp.x[row * k..][..k]
                .iter()
                .zip(&inp.w[col * k..][..k])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        })
        .collect();
    let offset = |got: &[f32], rows: usize| {
        let (mut e2, mut r2) = (0f64, 0f64);
        for (&g, &w) in got.iter().zip(&reference).take(rows * n) {
            e2 += (f64::from(g) - w).powi(2);
            r2 += w * w;
        }
        (e2 / r2).sqrt()
    };
    for no_coopmat in [false, true] {
        let case = Case {
            no_coopmat,
            ..Case::new(DType::F16, PREFILL_ROWS, k)
        };
        let Some(r) = run(&case, &inp.x, &inp.w_bytes) else {
            say!("SKIPPED exl3.prefill_coopmat: no Vulkan device");
            return false;
        };
        if !no_coopmat && !r.coopmat {
            say!(
                "SKIPPED exl3.prefill_coopmat's coopmat leg on {}: no cooperative matrices",
                r.device
            );
            continue;
        }
        let expect = expected_stem(&case, r.coopmat);
        let (s, order) = score_run(&case, &r, &r.got, &inp, expect).unwrap();
        say!(
            "exl3.prefill_coopmat outlier {magnitude} bits={bits} k={k} {expect:<26} on {}: \
             worst {:.4} of its bound, RMS {:.3}x its floor ({order:?}); offset from the f32 \
             activations' product {:.3e} over all rows, {:.3e} over the outlier's row",
            r.device,
            s.worst_ratio,
            s.rms_over_floor(),
            offset(&r.got, PREFILL_ROWS),
            offset(&r.got, 1),
        );
        s.verdict()
            .unwrap_or_else(|why| panic!("bits={bits} k={k} {expect}: {why}"));
    }
    true
}
