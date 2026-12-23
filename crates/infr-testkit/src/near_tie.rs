//! Quantizer blocks whose codes hang on the last bit of the scale.

/// Where a quantizer's rounding is decided by the last bit of a scale.
#[derive(Clone, Copy, Debug)]
pub enum NearTie {
    /// `d = amax / steps` and the code is `round(v * (1 / d))` (int8, `steps` 127) or
    /// `trunc(v * (1 / d) + 8.5)` (`q4_0`, 8) or `+ 16.5` (`q5_0`, 16).
    Scale(u32),
    /// `d = (max - min) / steps` and `code = trunc((v - min) * (1 / d) + 0.5)`: `q4_1` (15),
    /// `q5_1` (31).
    Range(u32),
    /// `iq4_nl`: `d = max / -127` and the code is the nearer codebook entry to `(1 / d) * v`.
    Iq4Nl,
}

/// The `iq4_nl` codebook, the values `infr_cpu::kvquant` and the shaders quantize against.
const IQ4_NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// One 32-element quantizer block whose code is decided by the last bit of the scale.
///
/// Its extreme is a random value that is not a power of two, so the host's scale and reciprocal
/// are inexact, and the other elements are placed so the host's scaled value lands within a few
/// ULP of the point where the code changes: `f32((k + 0.5) * d)` for [`NearTie::Scale`],
/// `f32(min + (k + 0.5) * d)` for [`NearTie::Range`], and `f32(m * d)` for the midpoint `m`
/// between two codebook entries for [`NearTie::Iq4Nl`]. A scale or reciprocal that differs from
/// the host's in its last bit (a driver's `/`, which Vulkan lets be 2.5 ULP off), or a product
/// fused with the add or subtract that follows it, then moves such an element across the point and
/// changes its code. Blocks from different `seed`s differ. Count the near-ties with [`near_ties`].
pub fn near_tie_block(seed: u32, kind: NearTie) -> Vec<f32> {
    let mut lcg = rngr::Lcg32::new(seed.wrapping_mul(2654435761).wrapping_add(12345));
    let mut next = move || lcg.next_u32() >> 8;
    // In [16, 1040), so the elements are far from f16's subnormals and its limit.
    let big = 16.0 + (next() % (1 << 16)) as f32 / (1 << 6) as f32 + (next() % 1000) as f32 * 1e-4;
    match kind {
        NearTie::Scale(steps) => {
            let d = big / steps as f32;
            let mut block = vec![big];
            block.extend((1..32).map(|_| {
                // |k + 0.5| < steps, so the extreme stays the maximum
                let k = (next() % (2 * steps)) as i32 - steps as i32;
                ((k as f64 + 0.5) * d as f64) as f32
            }));
            block
        }
        NearTie::Range(steps) => {
            let min = -big;
            let max = big * (0.25 + (next() % 1000) as f32 / 1000.0);
            let d = (max - min) / steps as f32;
            let mut block = vec![min, max];
            block.extend((2..32).map(|_| {
                let k = next() % steps; // (k + 0.5) * d < the range, so max stays the maximum
                (min as f64 + (k as f64 + 0.5) * d as f64) as f32
            }));
            block
        }
        NearTie::Iq4Nl => {
            let d = big / -127.0; // the block's extreme is positive: d = max / values[0]
            let mut block = vec![big];
            block.extend((1..32).map(|_| {
                let i = (next() % 15) as usize;
                let mid = (IQ4_NL_VALUES[i] as f64 + IQ4_NL_VALUES[i + 1] as f64) / 2.0;
                (mid * d as f64) as f32
            }));
            block
        }
    }
}

/// How many elements of the quantizer block `x` the host's scaled value puts within 4 ULP of the
/// point where its code changes (a rounding tie, or a codebook midpoint): the elements whose code
/// a last-bit difference in the scale, the reciprocal or a fused product can change.
pub fn near_ties(x: &[f32], kind: NearTie) -> usize {
    fn near(scaled: f32, points: impl IntoIterator<Item = f32>) -> bool {
        let ulp = f32::from_bits(scaled.abs().to_bits() + 1) - scaled.abs();
        points.into_iter().any(|p| (scaled - p).abs() <= 4.0 * ulp)
    }
    match kind {
        NearTie::Scale(steps) => {
            let amax = x.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let inv = 1.0 / (amax / steps as f32);
            x.iter()
                .filter(|&&v| {
                    let y = v * inv;
                    near(y, std::iter::once(y.trunc() + 0.5f32.copysign(y)))
                })
                .count()
        }
        NearTie::Range(steps) => {
            let min = x.iter().fold(f32::MAX, |m, &v| m.min(v));
            let max = x.iter().fold(f32::MIN, |m, &v| m.max(v));
            let inv = 1.0 / ((max - min) / steps as f32);
            x.iter()
                .filter(|&&v| {
                    let y = (v - min) * inv;
                    near(y, std::iter::once(y.trunc() + 0.5))
                })
                .count()
        }
        NearTie::Iq4Nl => {
            let (mut amax, mut ext) = (0f32, 0f32);
            for &v in x {
                if v.abs() > amax {
                    amax = v.abs();
                    ext = v;
                }
            }
            let inv = 1.0 / (ext / IQ4_NL_VALUES[0] as f32);
            x.iter()
                .filter(|&&v| {
                    let y = inv * v;
                    near(
                        y,
                        IQ4_NL_VALUES
                            .windows(2)
                            .map(|w| (w[0] as f32 + w[1] as f32) / 2.0),
                    )
                })
                .count()
        }
    }
}
