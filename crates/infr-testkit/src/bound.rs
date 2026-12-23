//! The per-kernel accuracy bound: a GPU kernel's output against an f64 reference over the same
//! operands, held to a rounding-error bound derived from the kernel's own sum, not to a tolerance
//! chosen to make a run pass.
//!
//! Two checks, both on `err = |got - want|` and `mag = Σ|t_i|`, the sum of the magnitudes of the
//! terms of the dot product:
//!
//! - **The bound.** `err <= BOUND_FACTOR · γ(k) · mag` plus whatever a narrow store of the output
//!   adds (the caller's `slack`). An f32 sum of `k` products, added in any order, lies within
//!   `γ(k) · mag` of the exact one (Higham, *Accuracy and Stability of Numerical Algorithms*,
//!   §4.2), so a kernel summing in an order of its own, or on a tile, is still inside it. The
//!   factor of two is the margin for a fused multiply-add and a split-K reduction.
//! - **The RMS.** The worst-case bound is loose by about `√k`: a dropped rounding or a bias is a
//!   fraction of it and passes. The root mean square of `err / (u · mag)` over the outputs must
//!   stay at or under [`RMS_MULTIPLE`] times the case's noise floor (see [`Score::with_floor`]),
//!   the RMS of a host f32 sum in the kernel's own reduction order. A kernel that rounds to f16
//!   sits orders of magnitude above that. A narrow store's slack is taken off each error before
//!   it is normalised, so a correct f16 store is not failed by the RMS.

use std::fmt;

/// f32's unit roundoff, 2^-24.
pub const F32_UNIT: f64 = f32::EPSILON as f64 / 2.0;

/// How many `γ(k) · mag` an output may lie from the reference.
pub const BOUND_FACTOR: f64 = 2.0;

/// How many times a case's noise floor a kernel's RMS may reach. The floor is the RMS of
/// `err / (u · mag)` of a host f32 sum over the same operands, in the reduction order of the
/// kernel's class (sequential, lanes with a tree, and so on). A kernel whose order matches its
/// class differs from the floor only by sampling: its roundings are another draw of the same
/// distribution, and over at least 128 outputs the RMS of two draws agrees within a few tens of
/// percent, so 2 is an allowance for that and not a fitted tolerance. A kernel that rounds an
/// accumulator to f16 sits thousands of times above it.
pub const RMS_MULTIPLE: f64 = 2.0;

/// The least floor the multiple applies to, in units of `u · mag`. A case whose host sum rounds
/// almost nothing (few terms, exactly representable products) has a floor near zero, and a
/// kernel that sums in another order cannot be held to a multiple of zero: this is a tenth of
/// the unit roundoff of the sum.
pub const RMS_FLOOR_EPSILON: f64 = 0.1;

/// `γ(k) = k·u / (1 − k·u)`: an f32 sum of `k + 1` terms, added in any order, lies within
/// `γ(k)·Σ|term|` of the exact sum (Higham, §4.2).
pub fn gamma(k: usize) -> f64 {
    let ku = k as f64 * F32_UNIT;
    ku / (1.0 - ku)
}

/// What [`score`] measured over a set of outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Score {
    /// The most any output's error reached, as a multiple of its bound (at most 1 passes).
    pub worst_ratio: f64,
    /// The index of that output.
    pub worst_index: usize,
    /// The RMS of `err / (u · mag)` over the outputs that have a nonzero `mag`.
    pub rms_ratio: f64,
    /// The mean of the signed `(got - want) / (u · mag)` over the same outputs: near zero for
    /// rounding that errs both ways, near `±rms_ratio` for a bias.
    pub mean_ratio: f64,
    /// The case's noise floor: the RMS ratio of a host f32 sequential sum (0 until
    /// [`Score::with_floor`] sets it).
    pub rms_floor: f64,
    /// Outputs scored.
    pub n: usize,
}

impl Score {
    /// This score against the noise floor `rms_floor`.
    pub fn with_floor(self, rms_floor: f64) -> Self {
        Self { rms_floor, ..self }
    }

    /// The most the RMS may reach: [`RMS_MULTIPLE`] times the floor, which is at least
    /// [`RMS_FLOOR_EPSILON`].
    pub fn rms_limit(&self) -> f64 {
        RMS_MULTIPLE * self.rms_floor.max(RMS_FLOOR_EPSILON)
    }

    /// The RMS as a multiple of the floor (of [`RMS_FLOOR_EPSILON`] where the floor is under it).
    pub fn rms_over_floor(&self) -> f64 {
        self.rms_ratio / self.rms_floor.max(RMS_FLOOR_EPSILON)
    }

    /// How far the worst output is past its bound, as a failure message words it. The ratio is
    /// infinite for a NaN or an infinity, and for any error where the bound is zero.
    pub fn worst_output(&self) -> String {
        if self.worst_ratio.is_infinite() {
            return format!(
                "output {} is not finite, or differs where its bound allows no difference",
                self.worst_index
            );
        }
        format!(
            "output {} is {:.3}x its bound",
            self.worst_index, self.worst_ratio
        )
    }

    /// The worst output's ratio to its bound, as a report words it.
    pub fn worst_in_bound(&self) -> String {
        if self.worst_ratio.is_infinite() {
            return format!(
                "no finite ratio to the bound at output {}",
                self.worst_index
            );
        }
        format!(
            "worst {:.4} of the bound at output {}",
            self.worst_ratio, self.worst_index
        )
    }

    /// Both checks, or the first that fails.
    pub fn verdict(&self) -> Result<(), String> {
        if self.n == 0 {
            return Err("no output was scored".into());
        }
        if self.worst_ratio > 1.0 {
            return Err(format!("{} ({self})", self.worst_output()));
        }
        if self.rms_ratio > self.rms_limit() {
            return Err(format!(
                "the RMS error is {:.3}x u·Σ|t|, over {RMS_MULTIPLE}x the floor of {:.3} ({self})",
                self.rms_ratio, self.rms_floor
            ));
        }
        Ok(())
    }
}

impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let worst = self.worst_in_bound();
        // An output that is not finite leaves no RMS or mean to print.
        if !self.rms_ratio.is_finite() {
            return write!(f, "{worst}, RMS not finite, over {} outputs", self.n);
        }
        write!(
            f,
            "{worst}, RMS {:.4} ({:.2}x floor {:.4}) and mean {:+.4} of u·Σ|t|, over {} outputs",
            self.rms_ratio,
            self.rms_over_floor(),
            self.rms_floor,
            self.mean_ratio,
            self.n
        )
    }
}

/// `got` against the f64 reference `want`, each output a dot product of `k` terms whose
/// magnitudes sum to `mag`. `slack(want)` is what a narrow store of the output adds to its bound
/// (one ulp of the stored type at the reference value), and zero for a kernel that stores f32.
/// For a kernel with a narrow store the slack is one ulp of the stored type, which dwarfs the f32
/// accumulation error, so it takes the RMS and mean off to nothing: only the worst-case bound
/// holds there, and the RMS check is blind to a kernel that stores narrow.
/// An output with `mag == 0` must equal its reference exactly. A NaN anywhere is an infinite
/// ratio, so no ratio here is NaN and the comparisons against the limits need no NaN arm.
pub fn score(
    got: &[f32],
    want: &[f64],
    mag: &[f64],
    k: usize,
    slack: &dyn Fn(f64) -> f64,
) -> Score {
    let factor = BOUND_FACTOR * gamma(k);
    let slack: Vec<f64> = want.iter().map(|&w| slack(w)).collect();
    let bound: Vec<f64> = mag
        .iter()
        .zip(&slack)
        .map(|(&m, &s)| factor * m + s)
        .collect();
    score_each(got, want, mag, &bound, &slack)
}

/// [`score`] for an output whose bound is not a single dot product's: each output `i` is held to
/// `bound[i]`, and its RMS error is taken in units of `u · mag[i]` after `slack[i]` (the part of
/// the bound that is not accumulation error, such as a narrow store's ulp) comes off it.
pub fn score_each(got: &[f32], want: &[f64], mag: &[f64], bound: &[f64], slack: &[f64]) -> Score {
    assert!(
        got.len() == want.len()
            && got.len() == mag.len()
            && got.len() == bound.len()
            && got.len() == slack.len(),
        "{} outputs, {} references, {} magnitudes, {} bounds, {} slacks",
        got.len(),
        want.len(),
        mag.len(),
        bound.len(),
        slack.len()
    );
    let (mut worst_ratio, mut worst_index) = (0.0f64, 0usize);
    let (mut sq, mut signed, mut counted) = (0.0f64, 0.0f64, 0usize);
    for (i, ((&g, &w), &m)) in got.iter().zip(want).zip(mag).enumerate() {
        let err = (f64::from(g) - w).abs();
        let bound = bound[i];
        let ratio = if err.is_nan() {
            f64::INFINITY
        } else if bound > 0.0 {
            err / bound
        } else if err == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        if ratio > worst_ratio {
            (worst_ratio, worst_index) = (ratio, i);
        }
        if m > 0.0 {
            // What a narrow store of the output may add is not error: take it off first.
            let allowed = slack[i];
            let unit = if err.is_nan() {
                f64::INFINITY
            } else {
                (err - allowed).max(0.0) / (F32_UNIT * m)
            };
            sq += unit * unit;
            let diff = f64::from(g) - w;
            signed += diff.signum() * (diff.abs() - allowed).max(0.0) / (F32_UNIT * m);
            counted += 1;
        }
    }
    Score {
        worst_ratio,
        worst_index,
        rms_ratio: if counted == 0 {
            0.0
        } else {
            (sq / counted as f64).sqrt()
        },
        mean_ratio: if counted == 0 {
            0.0
        } else {
            signed / counted as f64
        },
        rms_floor: 0.0,
        n: got.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `Σ|t|` of every output of [`case`].
    const MAG: f64 = 1000.0;

    /// Reference values, magnitudes and a `got` equal to them.
    fn case(n: usize) -> (Vec<f32>, Vec<f64>, Vec<f64>) {
        let want: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
        let got = want.iter().map(|&w| w as f32).collect();
        (got, want, vec![MAG; n])
    }

    /// An output that is not finite, and any error where the bound is zero, has an infinite
    /// ratio: it fails, and the message says why instead of printing the ratio.
    #[test]
    fn an_infinite_ratio_is_worded_without_a_number() {
        for (got, bound) in [(1.0, 0.0), (f32::INFINITY, 1.0), (f32::NAN, 1.0)] {
            let s = score_each(&[got], &[0.0], &[bound], &[bound], &[0.0]);
            let why = s.verdict().expect_err("an infinite ratio");
            assert!(
                why.contains("is not finite, or differs where its bound allows no difference"),
                "{got} within {bound}: {why}"
            );
            assert!(
                why.contains("no finite ratio"),
                "{got} within {bound}: {why}"
            );
            for number in ["infx", "inf of", "RMS inf", "NaN"] {
                assert!(!why.contains(number), "{got} within {bound}: {why}");
            }
        }
    }

    #[test]
    fn gamma_matches_its_definition_and_grows_with_k() {
        // k·u/(1-k·u) at k = 1 is just over u.
        assert!((gamma(1) / F32_UNIT - 1.0).abs() < 1e-6);
        assert!(gamma(512) > 511.0 * F32_UNIT && gamma(512) < 513.0 * F32_UNIT);
    }

    #[test]
    fn an_exact_output_passes_and_one_past_the_bound_fails() {
        let (mut got, want, mag) = case(64);
        let none = |_: f64| 0.0;
        assert!(score(&got, &want, &mag, 512, &none).verdict().is_ok());
        // One f32 ulp at 33 is 2^-18, far under 2·γ(512)·1000 ≈ 0.12: still inside.
        got[32] = f32::from_bits(got[32].to_bits() + 1);
        assert!(score(&got, &want, &mag, 512, &none).verdict().is_ok());
        // One and a half bounds at one output.
        let bound = BOUND_FACTOR * gamma(512) * MAG;
        got[32] = (want[32] + 1.5 * bound) as f32;
        let s = score(&got, &want, &mag, 512, &none);
        assert!(s.verdict().is_err() && s.worst_index == 32, "{s}");
    }

    #[test]
    fn the_rms_check_sees_what_the_worst_case_bound_does_not() {
        // Every output 0.4 of its bound off: the bound passes, but that is about 400 units of
        // u·Σ|t|, far past the limit the epsilon sets with a floor of zero.
        let (_, want, mag) = case(64);
        let off = 0.4 * BOUND_FACTOR * gamma(512) * MAG;
        let got: Vec<f32> = want.iter().map(|&w| (w + off) as f32).collect();
        let s = score(&got, &want, &mag, 512, &|_| 0.0);
        assert!(s.worst_ratio < 1.0, "{s}");
        assert!(s.rms_ratio > s.rms_limit(), "{s}");
        assert!(s.verdict().is_err());
    }

    #[test]
    fn the_rms_limit_follows_the_floor_and_never_drops_under_the_epsilon() {
        let (_, want, mag) = case(64);
        // Every output 2 units of u·Σ|t| off.
        let got: Vec<f32> = want
            .iter()
            .map(|&w| (w + 2.0 * F32_UNIT * MAG) as f32)
            .collect();
        let s = score(&got, &want, &mag, 512, &|_| 0.0);
        assert!(s.clone().with_floor(0.0).verdict().is_err());
        assert!(s.clone().with_floor(0.9).verdict().is_err());
        assert!(s.with_floor(1.1).verdict().is_ok());
    }

    #[test]
    fn a_narrow_stores_slack_is_off_the_rms_too() {
        // Outputs rounded to a grid of 0.5 (a narrow store), against a slack of that grid's step:
        // every error is inside it, so neither check may fail, with the same outputs failing
        // both without the slack.
        let (_, want, mag) = case(64);
        let got: Vec<f32> = want.iter().map(|&w| (w + 0.25) as f32).collect();
        let none = score(&got, &want, &mag, 512, &|_| 0.0);
        assert!(none.verdict().is_err(), "{none}");
        let admitted = score(&got, &want, &mag, 512, &|_| 0.5);
        assert!(admitted.verdict().is_ok(), "{admitted}");
        assert_eq!(admitted.rms_ratio, 0.0);
        assert_eq!(admitted.mean_ratio, 0.0);
        // An error past the slack still counts, by the part past it.
        let past = score(&got, &want, &mag, 512, &|_| 0.2);
        assert!(
            past.rms_ratio > 0.0 && past.rms_ratio < none.rms_ratio,
            "{past}"
        );
    }

    #[test]
    fn a_nan_or_an_empty_run_fails() {
        let (mut got, want, mag) = case(8);
        got[3] = f32::NAN;
        assert!(score(&got, &want, &mag, 16, &|_| 0.0).verdict().is_err());
        assert!(score(&[], &[], &[], 16, &|_| 0.0).verdict().is_err());
    }

    #[test]
    fn slack_widens_only_the_bound_it_is_given() {
        let want = vec![100.0f64];
        let got = [100.5f32];
        let mag = [1.0];
        assert!(score(&got, &want, &mag, 16, &|_| 0.0).verdict().is_err());
        assert!(score(&got, &want, &mag, 16, &|_| 0.5).worst_ratio <= 1.0);
    }

    #[test]
    fn score_each_holds_each_output_to_its_own_bound() {
        // Both outputs 0.5 off: the first against a bound of 1 passes, the second against 0.25
        // is twice its bound, and the worst is reported at it.
        let want = vec![10.0f64, 20.0];
        let got = [10.5f32, 20.5];
        let mag = [1.0, 1.0];
        let s = score_each(&got, &want, &mag, &[1.0, 0.25], &[0.0, 0.0]);
        assert_eq!(s.worst_index, 1, "{s}");
        assert!((s.worst_ratio - 2.0).abs() < 1e-12, "{s}");
        let s = score_each(&got, &want, &mag, &[0.25, 1.0], &[0.0, 0.0]);
        assert_eq!(s.worst_index, 0, "{s}");
        // A slack comes off only its own output's RMS term.
        let off = score_each(&got, &want, &mag, &[1.0, 1.0], &[0.5, 0.0]);
        let both = score_each(&got, &want, &mag, &[1.0, 1.0], &[0.0, 0.0]);
        let half = 0.5 / F32_UNIT;
        assert!((both.rms_ratio - half).abs() < 1e-6 * half, "{both}");
        assert!(
            (off.rms_ratio - half / 2f64.sqrt()).abs() < 1e-6 * half,
            "{off}"
        );
    }

    #[test]
    #[should_panic(expected = "bounds")]
    fn score_each_refuses_vectors_of_different_lengths() {
        score_each(&[1.0], &[1.0], &[1.0], &[], &[0.0]);
    }
}
