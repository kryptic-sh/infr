//! The seeded operands of the cases: the generator, and the weight as each dtype stores it.

use super::*;

/// A seeded generator of values spread over several decades.
pub(super) struct Lcg(rngr::Lcg64);

impl Lcg {
    pub(super) fn new(seed: u64) -> Self {
        Self(rngr::Lcg64::new(seed))
    }

    pub(super) fn bits(&mut self) -> u64 {
        self.0.next_u64() >> 24
    }

    /// A value of `decades` decades of magnitude centred on 1, with a random sign, or the
    /// magnitude alone for `same_sign`.
    pub(super) fn value(&mut self, same_sign: bool, decades: f32) -> f32 {
        let u = (self.bits() & 0xFF_FFFF) as f32 / (1u64 << 24) as f32;
        let mag = 10f32.powf((u - 0.5) * decades);
        if same_sign || self.bits() & 1 == 0 {
            mag
        } else {
            -mag
        }
    }
}

/// The decades the activations span, `[1e-2, 1e2)`: what a model's activations do between and
/// within layers.
pub(super) const X_DECADES: f32 = 4.0;

/// The decades the weights span.
pub(super) const W_DECADES: f32 = 4.0;

/// A case's operands: the activations and the weight as the dtype stores it.
pub(super) struct Inputs {
    pub(super) x: Vec<f32>,
    /// The weight's values after the dtype's rounding, which is what the GPU reads.
    pub(super) w: Vec<f32>,
    pub(super) w_bytes: Vec<u8>,
}

/// The weight `w` as `dtype` stores it: its values after the rounding, and the bytes.
pub(super) fn pack_weight(dtype: DType, w: &[f32]) -> (Vec<f32>, Vec<u8>) {
    match dtype {
        DType::F32 => (w.to_vec(), infr_testkit::f32_bytes(w)),
        DType::F16 => {
            let w: Vec<f32> = w.iter().map(|&v| emulate::round(Round::F16, v)).collect();
            let bytes = infr_testkit::f16_bytes(&w);
            (w, bytes)
        }
        DType::Bf16 => {
            let w: Vec<f32> = w.iter().map(|&v| emulate::round(Round::Bf16, v)).collect();
            let bytes = w
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
                .collect();
            (w, bytes)
        }
        dt => panic!("no float case over {dt:?} weights"),
    }
}

/// Zero one 32-element block of the `m × k` activations, in row `min(m, 2) − 1`, so a kernel
/// meets a block that adds nothing.
pub(super) fn zero_block(x: &mut [f32], m: usize, k: usize) {
    let row = m.min(2) - 1;
    x[row * k + 32..row * k + 64].fill(0.0);
}

/// Put one activation far past the rest, so that one term leads an output's sum.
pub(super) fn add_outlier(x: &mut [f32]) {
    x[7] = 4096.0;
}

/// Seeded operands. The activations carry an all-zero block of 32 (row 1, or row 0 for one row)
/// and one outlier 40 times the largest ordinary value; the weight an all-zero block and an
/// outlier of its own. `same_sign` makes every product positive and leaves the blocks and
/// outliers out, so an output is its own `Σ|t|` and a rounding of the output shows against the
/// bound.
pub(super) fn inputs(dtype: DType, m: usize, k: usize, same_sign: bool) -> Inputs {
    let mut rng = Lcg::new(0x5eed ^ (m * 131 + k) as u64 ^ dtype as u64);
    // Positive products sum to `k` times their mean, which an f16 store must not overflow: the
    // activations are scaled down, and the outliers left out.
    let scale = if same_sign { 1e-2 } else { 1.0 };
    let mut x: Vec<f32> = (0..m * k)
        .map(|_| rng.value(same_sign, X_DECADES) * scale)
        .collect();
    let mut w: Vec<f32> = (0..N * k)
        .map(|_| rng.value(same_sign, W_DECADES))
        .collect();
    if !same_sign {
        zero_block(&mut x, m, k);
        add_outlier(&mut x);
        w[k + 64..k + 96].fill(0.0);
        w[2 * k + 5] = 2048.0;
    }
    let (w, w_bytes) = pack_weight(dtype, &w);
    Inputs { x, w, w_bytes }
}
