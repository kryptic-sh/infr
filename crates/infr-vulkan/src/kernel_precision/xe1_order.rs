//! The Xe1 matrix unit's accumulate ([`Order::CoopmatXe1`]) against the card, bit for bit, through
//! the quantized 8x8x16 GEMM (`gemm.cm8`), which reads f16 activations and f16 weights.

use super::*;

/// The stem the cases dispatch.
const STEM: &str = "native_gemm_warp_q8_0_cm8";

/// Rows, output columns and the rows whose every output is compared.
const SHAPE: (usize, usize, usize) = (64, 128, 8);

/// The elements of a Q8_0 block.
const Q8_0_BLOCK_K: usize = 32;

/// The bytes of a Q8_0 block: an f16 scale, then one code an element.
const Q8_0_BLOCK_BYTES: usize = 2 + Q8_0_BLOCK_K;

/// Activations rounded to f16 and the bytes of a Q8_0 weight, `m × k` and `n × k`, by the name of
/// the set. Their magnitudes span four decades but for the sets that say otherwise. `set` is its
/// place among the sets, so that no two draw the same numbers.
fn operands(set: usize, name: &str, k: usize) -> (Vec<f32>, Vec<u8>) {
    let (m, n, _) = SHAPE;
    let mut rng = Lcg::new(0x0e1_0000 ^ (k * 31 + set) as u64);
    let decades = match name {
        "narrow" => 0.5,
        "wide" => 7.0,
        _ => X_DECADES,
    };
    let mut x: Vec<f32> = (0..m * k).map(|_| rng.value(false, decades)).collect();
    let mut blocks: Vec<[u8; Q8_0_BLOCK_BYTES]> = (0..n * k / Q8_0_BLOCK_K)
        .map(|_| {
            let mut block = [0u8; Q8_0_BLOCK_BYTES];
            // The codes reach 127, so the scale is centred on 1/64.
            let scale = f16::from_f32(rng.value(false, decades) / 64.0);
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for code in &mut block[2..] {
                *code = ((rng.bits() % 255) as i32 - 127) as i8 as u8;
            }
            block
        })
        .collect();
    let half = k / 2;
    match name {
        // The second half takes the first back, but for one term in eight.
        "cancelling" => {
            for row in x.chunks_mut(k) {
                row.copy_within(..half, half);
            }
            for row in blocks.chunks_mut(k / Q8_0_BLOCK_K) {
                let (first, second) = row.split_at_mut(half / Q8_0_BLOCK_K);
                for (a, b) in first.iter().zip(second) {
                    *b = *a;
                    for (i, code) in b[2..].iter_mut().enumerate() {
                        if i % 8 != 3 {
                            *code = (*code as i8).wrapping_neg() as u8;
                        }
                    }
                }
            }
        }
        // A sum far above what comes after it, and one far below.
        "large sum first" => x.chunks_mut(k).for_each(|row| {
            row[..16].iter_mut().for_each(|v| *v *= 512.0);
            row[16..].iter_mut().for_each(|v| *v /= 512.0);
        }),
        "small sum first" => x.chunks_mut(k).for_each(|row| {
            row[..k - 16].iter_mut().for_each(|v| *v /= 512.0);
            row[k - 16..].iter_mut().for_each(|v| *v *= 512.0);
        }),
        // One small product, then, a weight block on, one factor pair that is large by its exponent
        // alone: a subnormal or a zero beside a large partner. Counting the subnormal at f16's
        // least normal exponent, or the zero at all, would cut the low bits of the first sum.
        "subnormal factor" | "zero activation" | "zero weight" => {
            let step = Q8_0_BLOCK_K;
            for (i, row) in x.chunks_mut(k).enumerate() {
                row[1..].fill(0.0);
                row[0] = (1.0 + (i * 2 + 1) as f32 / 1024.0) * 2f32.powi(-6);
                row[step] = match name {
                    "subnormal factor" => (1 + i % 63) as f32 * 2f32.powi(-24),
                    "zero activation" => 0.0,
                    _ => 2f32.powi(15),
                };
            }
            for (o, row) in blocks.chunks_mut(k / step).enumerate() {
                let scale = |e: i32| f16::from_f32((1.0 + o as f32 / 1024.0) * 2f32.powi(e));
                row[0][..2].copy_from_slice(&scale(-12).to_le_bytes());
                row[0][2] = 65 + (o % 31) as u8 * 2;
                row[1][..2].copy_from_slice(&scale(4).to_le_bytes());
                row[1][2] = if name == "zero weight" {
                    0
                } else {
                    64 + (o % 63) as u8
                };
            }
        }
        "zeros" => x.iter_mut().skip(1).step_by(3).for_each(|v| *v = 0.0),
        "f16 subnormals" => x.iter_mut().skip(1).step_by(2).for_each(|v| *v *= 2e-7),
        _ => {}
    }
    x.iter_mut()
        .for_each(|v| *v = emulate::round(Round::F16, *v));
    (x, blocks.concat())
}

/// What a run's first rows are against the model.
pub(super) struct Compared {
    /// Outputs equal to the modelled sum, bit for bit.
    pub(super) same: usize,
    /// Outputs equal to a plain f32 sum in K order.
    pub(super) sequential: usize,
    /// The first output that is not the modelled sum: its row, its column, the card's, the model's.
    pub(super) first: Option<(usize, usize, f32, f32)>,
}

/// The first `rows` rows of `run`, over activations `x` and weights `w` that are already rounded,
/// `k` a row and `n` weight rows, against [`Order::CoopmatXe1`].
pub(super) fn compare_with_the_model(
    run: &Run,
    x: &[f32],
    w: &[f32],
    (rows, k, n): (usize, usize, usize),
) -> Compared {
    let order = Order::CoopmatXe1 {
        splits: 1,
        fresh_bk: None,
    };
    let mut out = Compared {
        same: 0,
        sequential: 0,
        first: None,
    };
    for row in 0..rows {
        for o in 0..n {
            let (xs, ws) = (&x[row * k..(row + 1) * k], &w[o * k..(o + 1) * k]);
            let (got, want) = (run.got[row * n + o], dot_in_order(order, xs, ws));
            let plain = dot_in_order(Order::Sequential, xs, ws);
            out.sequential += usize::from(got.to_bits() == plain.to_bits());
            if got.to_bits() == want.to_bits() {
                out.same += 1;
            } else {
                out.first.get_or_insert((row, o, got, want));
            }
        }
    }
    out
}

/// Every compared output is the modelled sum, on sets that spread, cancel, start large and start
/// small, and hold zeros and f16 subnormals, also beside a partner that is large by its exponent;
/// and a plain f32 sum in K order is not a model of the unit: it matches less than half of them.
/// Infinities, NaN and results under f32's least normal value are not covered.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_xe1_matrix_unit_adds_in_the_modelled_order() {
    let (m, n, rows) = SHAPE;
    let sets = [
        ("spread", 512),
        ("spread", LONG_K),
        ("narrow", 512),
        ("wide", 512),
        ("cancelling", 512),
        ("large sum first", 512),
        ("small sum first", 512),
        ("zeros", 512),
        ("f16 subnormals", 512),
        ("subnormal factor", 512),
        ("zero activation", 512),
        ("zero weight", 512),
    ];
    let (mut plain, mut compared) = (0, 0);
    for (set, (name, k)) in sets.into_iter().enumerate() {
        let (x, w_bytes) = operands(set, name, k);
        let op = LinearRun {
            dtype: DType::Q8_0,
            m,
            k,
            n,
            w_off: 0,
            no_coopmat: false,
            tune: &[("gemm.cm8", "true"), ("gemm.quant_coopmat", "true")],
        };
        let Some(r) = run_linear(&op, &x, &w_bytes) else {
            infr_testkit::note_skip(&"the Xe1 unit's order: no Vulkan device");
            return;
        };
        if r.arch != crate::tuning::arch_name(crate::caps::DeviceArch::IntelXe1) || !r.f16_cm8 {
            infr_testkit::note_skip(&format_args!(
                "the Xe1 unit's order on {}: another unit, or no 8x8x16 tile",
                r.device
            ));
            return;
        }
        check_dispatch(&r.tags, STEM).unwrap_or_else(|why| panic!("{name}: {why}"));
        let w: Vec<f32> = infr_testkit::dequant_oracle(DType::Q8_0, &w_bytes)
            .into_iter()
            .map(|v| emulate::round(Round::F16, v))
            .collect();
        let Compared {
            same,
            sequential,
            first,
        } = compare_with_the_model(&r, &x, &w, (rows, k, n));
        plain += sequential;
        compared += rows * n;
        say!("ORDER {name} k={k}: {same} of {} equal the model", rows * n);
        assert_eq!(
            same,
            rows * n,
            "{name} k={k}: the first other (row, output, card, model) is {first:?}. The model was \
             fitted on an Arc A750 under Mesa ANV: on another card or driver this says that the \
             unit adds otherwise there, not that it is faulty"
        );
    }
    say!("RAN the Xe1 unit's order: {compared} outputs, a plain f32 sum equals {plain}");
    assert!(
        plain * 2 < compared,
        "a plain sum equals {plain} of {compared}"
    );
}
