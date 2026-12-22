//! One measured value held to one bound: the line every verdict is made of.

/// Which side of a bound a measured value must stay on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Limit {
    /// The value may be at most this.
    AtMost(f64),
    /// The value must be at least this.
    AtLeast(f64),
}

/// One limit a run was held to, with what was measured: a line of a verdict.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Check {
    /// The metric's stable name (`kl_max`, `kl_mean`, `topk_cos_min`, `logit_dev_max`,
    /// `top1_misses`, `rank_max`; the counts of [`super::gate`] and [`super::greedy`] add their
    /// own).
    pub metric: &'static str,
    pub measured: f64,
    pub limit: Limit,
    pub pass: bool,
    /// Whether failing this check fails the run: `false` for a tolerance row's limit where the
    /// emulated gate decides instead (a device switched over, [`super::switch_over`], or
    /// [`super::gate::GateMode::Emulated`]), which is measured and shown only.
    pub binding: bool,
}

impl Check {
    /// A value that may be at most `bound`.
    pub fn at_most(metric: &'static str, measured: f64, bound: f64) -> Self {
        Self {
            metric,
            measured,
            limit: Limit::AtMost(bound),
            // "Not over the bound": an empty run's mean is NaN and crosses nothing.
            pass: measured.partial_cmp(&bound) != Some(std::cmp::Ordering::Greater),
            binding: true,
        }
    }

    /// A value that must be at least `bound`.
    pub fn at_least(metric: &'static str, measured: f64, bound: f64) -> Self {
        Self {
            metric,
            measured,
            limit: Limit::AtLeast(bound),
            pass: measured.partial_cmp(&bound) != Some(std::cmp::Ordering::Less),
            binding: true,
        }
    }

    /// The worse of two checks of one metric against one bound: a failing one before a passing
    /// one, then the value further toward the bound's wrong side.
    ///
    /// # Panics
    ///
    /// In a debug build, if the two are not of one metric and one bound.
    pub fn worse(self, o: Self) -> Self {
        debug_assert_eq!((self.metric, self.limit), (o.metric, o.limit));
        let further = match self.limit {
            Limit::AtMost(_) => o.measured > self.measured,
            Limit::AtLeast(_) => o.measured < self.measured,
        };
        if (self.pass && !o.pass) || (self.pass == o.pass && further) {
            o
        } else {
            self
        }
    }
}
