//! How far a GPU may be from the CPU reference, per path class.

use super::metrics::RunScore;

pub use super::check::{Check, Limit};
mod table_rows;

pub use table_rows::{DEEP_TABLE, TABLE};

/// The kind of arithmetic a GPU configuration runs, which decides how far from the CPU reference
/// it can legitimately land.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathClass {
    /// Float activations end to end: f32 or f16 weights, or quantized weights with every
    /// int8-activation kernel off (`kernels.vulkan` `i8_dot`, `mmq`, `mrow` off, and the tuning
    /// parameters `mmv_mw.decode_int8` and `gemm_i8cm_kq.enabled` pinned off), and
    /// the f16 KV cache. What is left is the GPU's own float
    /// rounding: f16 activations into the coopmat GEMMs, f16 attention, reduction order.
    Float,
    /// Quantized weights through the int8-activation kernels (the production default): the int8
    /// cooperative-matrix and dp4a prefill GEMMs, the `mmq` GEMMs, the int8 multi-row and decode
    /// GEMVs. Each quantizes its activations per 32-element block, which the CPU reference does
    /// not, so the distance is dominated by that quantization.
    Int8,
    /// [`PathClass::Float`] with the whole cooperative-matrix tier off as well
    /// (`kernels.vulkan.coopmat`), so the batched prefill's GEMMs take f32 operands on every
    /// device. A model has a row here when its Float row is dominated by the f16 operands of the
    /// cooperative-matrix prefill GEMMs and so cannot be tight; this class is then its fine check
    /// of what still runs. With the tier off and `gemm.kq_fma` off (its default with an
    /// accelerated int8 dot), the kernels that serve those GEMMs are not built either
    /// (`splitk_reduce` and `store_f16`, on the RX 7900 XTX under RADV), so on a device with the
    /// tier they, like the GEMMs, are scored only under the model's Float row; with `gemm.kq_fma`
    /// enabled, its split-K path builds `splitk_reduce` as well.
    FloatNoCoopmat,
    /// [`PathClass::Float`] with an 8-bit KV cache (`q8_0` K and V), scored against the CPU
    /// reference running the same cache format.
    KvQ8,
}

/// The largest distance a configuration of one [`PathClass`] may show against the CPU reference,
/// per metric, over one run's positions of one phase (prefill or decode).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    /// Largest KL(reference ‖ test) at any position.
    pub kl_max: f64,
    /// Largest mean KL over the run's positions.
    pub kl_mean: f64,
    /// Smallest top-k probability cosine at any position.
    pub topk_cos_min: f64,
    /// Largest centred logit deviation, relative to the reference row's range.
    pub logit_dev_max: f64,
    /// The reference top-2 margin (nats) above which top-1 must agree.
    pub near_tie: f64,
    /// Largest number of tokens the test may rank above the reference's top-1.
    pub rank_max: usize,
}

/// How many leading positions of a sequence are scored as their own phase with their own bound
/// ([`Entry::first`]). Position 0's hidden state carries a model's largest activations, the
/// quantized paths miss it by far the most (Qwen3's, gemma-3's and LFM3's worst int8 KL is at
/// position 0 or 1), and a bound set over every position together would be that row's bound.
pub const FIRST_ROWS: usize = 2;

/// Fewest positions per phase (prefill or decode, every prompt of a case together) whose
/// reference margin clears [`Tolerance::near_tie`]: a phase where (almost) every position is a
/// near tie would leave its top-1 check vacuous. The first-rows phase has too few rows to be held
/// to it.
pub const MIN_TOP1_SCORED: usize = 16;

/// One row of the tolerance table: a model (its GGUF file name, or a synthetic model's name in
/// the GPU tolerance tests) and a path class, with the bound for the first [`FIRST_ROWS`]
/// positions and the bound for every other position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    pub model: &'static str,
    pub class: PathClass,
    /// Every position from [`FIRST_ROWS`] on, prefill and decode.
    pub steady: Tolerance,
    /// The first [`FIRST_ROWS`] positions.
    pub first: Tolerance,
    /// A routed-expert (MoE) model's row: the reference margin, in selection score
    /// (`seam::Routing::scores`), above which the backend's own router must select the experts
    /// the reference's did, at every position and layer (`metrics::RouteScore`). `None` for a
    /// model with no router-selected layer.
    pub route_near_tie: Option<f64>,
}

/// The [`TABLE`] entry for `model` and `class`, if the table has one.
pub fn lookup(model: &str, class: PathClass) -> Option<&'static Entry> {
    lookup_in(TABLE, model, class)
}

/// The entry of `rows` ([`TABLE`] or [`DEEP_TABLE`]) for `model` and `class`, if it has one.
pub fn lookup_in(rows: &'static [Entry], model: &str, class: PathClass) -> Option<&'static Entry> {
    rows.iter().find(|e| e.model == model && e.class == class)
}

/// The [`TABLE`] entry for `model` and `class`, for a caller that has already established the
/// model's rows ([`lookup`] is the question).
///
/// # Panics
///
/// If the table has no such entry.
pub fn tolerance(model: &str, class: PathClass) -> &'static Entry {
    lookup(model, class).unwrap_or_else(|| panic!("no tolerance for {model} {class:?}"))
}

impl Tolerance {
    /// Every limit of this tolerance against `s`, in a fixed order, each with the measured
    /// value.
    ///
    /// # Panics
    ///
    /// If `s` was not scored with this tolerance's near-tie threshold.
    pub fn checks(&self, s: &RunScore) -> [Check; 6] {
        assert_eq!(
            s.near_tie, self.near_tie,
            "scored at another near-tie threshold"
        );
        [
            Check::at_most("kl_max", s.kl.worst.value, self.kl_max),
            Check::at_most("kl_mean", s.kl.mean(), self.kl_mean),
            Check::at_least("topk_cos_min", s.topk_cos.worst.value, self.topk_cos_min),
            Check::at_most("logit_dev_max", s.logit_dev.worst.value, self.logit_dev_max),
            Check::at_most("top1_misses", s.top1_misses.len() as f64, 0.0),
            Check::at_most(
                "rank_max",
                s.ref_top1_rank.worst.value,
                self.rank_max as f64,
            ),
        ]
    }

    /// Every metric of `s` that is outside this tolerance, described; empty when the run passes.
    /// These are the [`checks`](Self::checks) that do not pass, so the two cannot disagree.
    ///
    /// # Panics
    ///
    /// If `s` was not scored with this tolerance's near-tie threshold.
    pub fn violations(&self, s: &RunScore) -> Vec<String> {
        // One description per check, in the order `checks` gives them.
        let describe: [&dyn Fn() -> String; 6] = [
            &|| {
                format!(
                    "KL {:.4e} at position {} over {:.4e}",
                    s.kl.worst.value, s.kl.worst.pos, self.kl_max
                )
            },
            &|| format!("mean KL {:.4e} over {:.4e}", s.kl.mean(), self.kl_mean),
            &|| {
                format!(
                    "top-k cosine {:.6} at position {} under {:.6}",
                    s.topk_cos.worst.value, s.topk_cos.worst.pos, self.topk_cos_min
                )
            },
            &|| {
                format!(
                    "logit deviation {:.4e} at position {} over {:.4e}",
                    s.logit_dev.worst.value, s.logit_dev.worst.pos, self.logit_dev_max
                )
            },
            &|| {
                format!(
                    "top-1 differs at positions {:?}, each with a reference margin over {} nats",
                    s.top1_misses, self.near_tie
                )
            },
            &|| {
                format!(
                    "the reference's top-1 ranked {} at position {} (at most {} above it allowed)",
                    s.ref_top1_rank.worst.value, s.ref_top1_rank.worst.pos, self.rank_max
                )
            },
        ];
        self.checks(s)
            .iter()
            .zip(describe)
            .filter(|(c, _)| !c.pass)
            .map(|(_, d)| d())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: Tolerance = Tolerance {
        kl_max: 1e-3,
        kl_mean: 1e-4,
        topk_cos_min: 0.999,
        logit_dev_max: 1e-2,
        near_tie: 0.5,
        rank_max: 1,
    };

    /// A run of `n` positions of a 4-token row, the test row `t` against the reference `r`.
    fn run(r: [f32; 4], t: [f32; 4], n: usize) -> RunScore {
        let mut s = RunScore::new(TOL.near_tie);
        for pos in 0..n {
            s.add_rows(&r, &t, 4, &[pos]).unwrap();
        }
        s
    }

    const R: [f32; 4] = [4.0, 1.0, 0.0, -1.0];

    #[test]
    fn a_matching_run_passes() {
        assert!(TOL.violations(&run(R, R, 3)).is_empty());
    }

    /// Each limit is checked on its own: with every other limit open, a run past that one fails,
    /// naming it, and nothing else.
    #[test]
    fn each_limit_fails_alone() {
        let open = Tolerance {
            kl_max: 1e9,
            kl_mean: 1e9,
            topk_cos_min: 0.0,
            logit_dev_max: 1e9,
            near_tie: TOL.near_tie,
            rank_max: 9,
        };
        // A small distance that keeps the top-1, and a flip of it by more than the near tie.
        let near = [4.0, 1.1, 0.0, -1.0];
        let flip = [4.0, 4.8, 0.0, -1.0];
        let cases: [(&str, Tolerance, [f32; 4]); 6] = [
            (
                "KL",
                Tolerance {
                    kl_max: 0.0,
                    ..open
                },
                near,
            ),
            (
                "mean KL",
                Tolerance {
                    kl_mean: 0.0,
                    ..open
                },
                near,
            ),
            (
                "top-k cosine",
                Tolerance {
                    topk_cos_min: 1.0,
                    ..open
                },
                near,
            ),
            (
                "logit deviation",
                Tolerance {
                    logit_dev_max: 0.0,
                    ..open
                },
                near,
            ),
            (
                "ranked",
                Tolerance {
                    rank_max: 0,
                    near_tie: 1e9,
                    ..open
                },
                flip,
            ),
            ("top-1 differs", open, flip),
        ];
        assert!(open.violations(&run(R, near, 2)).is_empty());
        for (name, tol, t) in cases {
            let mut s = RunScore::new(tol.near_tie);
            for pos in 0..2 {
                s.add_rows(&R, &t, 4, &[pos]).unwrap();
            }
            let v = tol.violations(&s);
            assert!(v.len() == 1 && v[0].contains(name), "{name}: {v:?}");
            let failing = tol.checks(&s).iter().filter(|c| !c.pass).count();
            assert_eq!(failing, 1, "{name}: one failing check per violation");
        }
    }

    /// A check passes on its bound and fails past it, on either side; an empty run's NaN mean
    /// crosses nothing; and the worse of two is the failing one, then the one further out.
    #[test]
    fn a_check_fails_past_its_bound() {
        assert!(Check::at_most("m", 1.0, 1.0).pass);
        assert!(!Check::at_most("m", 1.5, 1.0).pass);
        assert!(Check::at_least("m", 1.0, 1.0).pass);
        assert!(!Check::at_least("m", 0.5, 1.0).pass);
        assert!(Check::at_most("m", f64::NAN, 1.0).pass);
        assert!(
            TOL.checks(&RunScore::new(TOL.near_tie))
                .iter()
                .all(|c| c.pass)
        );
        let (ok, bad, worse) = (
            Check::at_most("m", 0.5, 1.0),
            Check::at_most("m", 1.5, 1.0),
            Check::at_most("m", 2.0, 1.0),
        );
        assert_eq!(ok.worse(bad), bad);
        assert_eq!(bad.worse(ok), bad);
        assert_eq!(bad.worse(worse), worse);
        assert_eq!(ok.worse(Check::at_most("m", 0.25, 1.0)), ok);
        let low = Check::at_least("m", 0.5, 1.0);
        assert_eq!(Check::at_least("m", 2.0, 1.0).worse(low), low);
    }

    /// The table is well formed: one row per (model, class), every limit in its range.
    #[test]
    fn the_table_is_well_formed() {
        for rows in [TABLE, DEEP_TABLE] {
            assert!(!rows.is_empty());
            well_formed(rows);
        }
        // Every deep row is of a model and class the short prompts hold too.
        for e in DEEP_TABLE {
            assert!(
                lookup(e.model, e.class).is_some(),
                "{} {:?}",
                e.model,
                e.class
            );
        }
    }

    /// The checks of [`the_table_is_well_formed`] on one table.
    fn well_formed(rows: &'static [Entry]) {
        for (i, e) in rows.iter().enumerate() {
            for t in [&e.steady, &e.first] {
                assert!(
                    t.kl_mean > 0.0 && t.kl_mean <= t.kl_max,
                    "{} {:?}: mean above max",
                    e.model,
                    e.class
                );
                assert!(
                    t.topk_cos_min > 0.0 && t.topk_cos_min < 1.0,
                    "{} {:?}",
                    e.model,
                    e.class
                );
                assert!(
                    t.logit_dev_max > 0.0 && t.near_tie > 0.0,
                    "{} {:?}",
                    e.model,
                    e.class
                );
            }
            // The first rows are never held tighter than the rest.
            assert!(
                e.first.kl_max >= e.steady.kl_max,
                "{} {:?}",
                e.model,
                e.class
            );
            assert!(e.route_near_tie.is_none_or(|t| t > 0.0), "{}", e.model);
            assert!(
                rows[..i]
                    .iter()
                    .all(|o| (o.model, o.class) != (e.model, e.class)),
                "{} {:?} listed twice",
                e.model,
                e.class
            );
            assert_eq!(lookup_in(rows, e.model, e.class), Some(e));
        }
    }
}
