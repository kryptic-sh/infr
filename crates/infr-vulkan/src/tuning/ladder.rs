//! Ladder values: a tuning value whose step is chosen by how far a measured axis has grown.
//!
//! A ladder is a list of `(threshold, value)` steps over one scalar the parameter's consumer
//! supplies: a ratio to `device.llc_bytes` for `attn_split.decode_gqa_heads`, and, for a later
//! adopter, the context's depth in tokens or the model's size. The consumer names the axis and the
//! unit its thresholds are counted in; [`Ladder::eval`] itself knows only the arithmetic.
//!
//! A parameter's value is a [`Schedule`]: the device's built-in ladder ([`Schedule::Auto`]), one
//! fixed step, or a ladder a row, config, environment or command line supplies. The written form is
//! `1@0;2@1;4@4` — a value, `@`, and the axis multiple the step starts at — with up to three
//! decimal places in a threshold (`2@1.5`). Steps are separated by `;` because the tuning lists
//! (`INFR_TUNE`, `--set kernels.vulkan.tune=…`) already split their own entries on `,`. The first
//! threshold is 0 and thresholds ascend.
//!
//! Rows, config, environment and the command line all go through [`Schedule::parse`], and the
//! resolved value prints back through [`fmt::Display`], so a value round-trips and the tuning hash
//! sees one spelling of it.

use std::borrow::Cow;
use std::fmt;

/// Steps from a threshold to a value, thresholds ascending and the first one 0.
///
/// A threshold is stored in thousandths of the consumer's unit, so `2@1.5` is a 1500 threshold and
/// a decimal threshold round-trips exactly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Ladder {
    steps: Cow<'static, [(u64, u64)]>,
}

impl Ladder {
    /// A ladder from `(threshold in thousandths, value)` steps. The caller keeps them ascending
    /// and starting at 0; [`Self::parse`] checks that for a written ladder.
    pub(crate) const fn from_steps(steps: &'static [(u64, u64)]) -> Self {
        Self {
            steps: Cow::Borrowed(steps),
        }
    }

    /// The value in force at `measure`, where a step's threshold is counted in `unit`s of it: a
    /// step fires once `measure` has reached `threshold * unit`. `unit` must not be 0 (a consumer
    /// with no figure to compare against decides for itself, as `attn_decode_gqa_heads` does).
    pub(crate) fn eval(&self, measure: u64, unit: u64) -> u64 {
        let measure = u128::from(measure) * 1000;
        self.steps
            .iter()
            .rev()
            .find(|(at, _)| measure >= u128::from(*at) * u128::from(unit))
            .map_or(self.steps[0].1, |&(_, value)| value)
    }

    /// Every value the steps name, in order, with repeats.
    pub(crate) fn values(&self) -> impl Iterator<Item = u64> + '_ {
        self.steps.iter().map(|&(_, value)| value)
    }

    /// Parse `value@threshold;value@threshold;...`.
    fn parse(spec: &str) -> Result<Self, String> {
        if spec.trim().is_empty() {
            return Err("a ladder needs at least one step".to_string());
        }
        let mut steps = Vec::new();
        for part in spec.split(';') {
            let part = part.trim();
            let (value, at) = part
                .split_once('@')
                .ok_or_else(|| format!("expected `<value>@<threshold>` (got {part:?})"))?;
            let value = value
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("expected an unsigned step value (got {value:?})"))?;
            let at = parse_threshold(at.trim())?;
            steps.push((at, value));
        }
        let first = steps
            .first()
            .ok_or_else(|| "a ladder needs at least one step".to_string())?;
        if first.0 != 0 {
            return Err("a ladder's first threshold must be 0".to_string());
        }
        for pair in steps.windows(2) {
            if pair[0].0 >= pair[1].0 {
                return Err(format!(
                    "a ladder's thresholds must ascend (got {} after {})",
                    show_threshold(pair[1].0),
                    show_threshold(pair[0].0)
                ));
            }
        }
        Ok(Self {
            steps: Cow::Owned(steps),
        })
    }
}

/// A decimal threshold in thousandths: `4`, `1.5`, `0.25`.
fn parse_threshold(raw: &str) -> Result<u64, String> {
    let (whole, fraction) = match raw.split_once('.') {
        Some((whole, fraction)) => (whole, fraction),
        None => (raw, ""),
    };
    if whole.is_empty() || !whole.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "expected a non-negative decimal threshold (got {raw:?})"
        ));
    }
    if fraction.len() > 3 || !fraction.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "a threshold has up to three decimal places (got {raw:?})"
        ));
    }
    let whole = whole
        .parse::<u64>()
        .map_err(|_| format!("threshold {raw:?} is too large"))?;
    let mut milli = 0u64;
    for (i, b) in fraction.bytes().enumerate() {
        milli += u64::from(b - b'0') * 10u64.pow(2 - i as u32);
    }
    whole
        .checked_mul(1000)
        .and_then(|v| v.checked_add(milli))
        .ok_or_else(|| format!("threshold {raw:?} is too large"))
}

fn show_threshold(at: u64) -> String {
    if at.is_multiple_of(1000) {
        return (at / 1000).to_string();
    }
    let mut s = format!("{}.{:03}", at / 1000, at % 1000);
    while s.ends_with('0') {
        s.pop();
    }
    s
}

impl fmt::Display for Ladder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, (at, value)) in self.steps.iter().enumerate() {
            if i > 0 {
                f.write_str(";")?;
            }
            write!(f, "{value}@{}", show_threshold(*at))?;
        }
        Ok(())
    }
}

/// A ladder-valued tuning parameter's resolved value.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum Schedule {
    /// The parameter's built-in ladder, the generic default.
    #[default]
    Auto,
    /// One value at every size.
    Fixed(u64),
    /// A ladder from a row, config, environment or command line.
    Ladder(Ladder),
}

impl Schedule {
    /// Parse `auto`, a fixed number, or `value@threshold;...`.
    pub(crate) fn parse(raw: &str) -> Result<Self, String> {
        let raw = raw.trim();
        if raw.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) {
            return raw
                .parse::<u64>()
                .map(Self::Fixed)
                .map_err(|_| format!("{raw:?} is too large"));
        }
        Ladder::parse(raw).map(Self::Ladder)
    }

    /// The value in force at `measure`: the fixed value, or the ladder's step (the built-in one for
    /// [`Self::Auto`]). `unit` is the consumer's axis unit (see [`Ladder::eval`]).
    pub(crate) fn eval(&self, auto: &Ladder, measure: u64, unit: u64) -> u64 {
        match self {
            Self::Auto => auto.eval(measure, unit),
            Self::Fixed(v) => *v,
            Self::Ladder(l) => l.eval(measure, unit),
        }
    }

    /// Whether this value never moves with the measure.
    pub(crate) fn is_fixed(&self) -> bool {
        matches!(self, Self::Fixed(_))
    }

    /// The values a fixed or ladder schedule names, in order; empty for `auto`.
    pub(crate) fn values(&self) -> Vec<u64> {
        match self {
            Self::Auto => Vec::new(),
            Self::Fixed(v) => vec![*v],
            Self::Ladder(l) => l.values().collect(),
        }
    }
}

impl fmt::Display for Schedule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Fixed(v) => write!(f, "{v}"),
            Self::Ladder(l) => l.fmt(f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ladder(spec: &str) -> Ladder {
        Ladder::parse(spec).unwrap_or_else(|e| panic!("{spec:?}: {e}"))
    }

    /// The written form and the parsed ladder round-trip, decimal thresholds included.
    #[test]
    fn a_ladder_round_trips_through_its_spelling() {
        for spec in [
            "1@0",
            "1@0;2@1;4@4",
            "1@0;2@1.5;4@2.25",
            "1@0;2@0.001;4@1.05",
        ] {
            let l = ladder(spec);
            assert_eq!(l.to_string(), spec, "{spec}");
            assert_eq!(ladder(&l.to_string()), l, "{spec}");
        }
    }

    /// A step fires at its threshold and at every size past it, on the consumer's unit.
    #[test]
    fn a_ladder_chooses_the_step_the_measure_has_reached() {
        let l = ladder("1@0;2@1;4@4");
        assert_eq!(l.eval(0, 100), 1);
        assert_eq!(l.eval(99, 100), 1);
        assert_eq!(l.eval(100, 100), 2);
        assert_eq!(l.eval(399, 100), 2);
        assert_eq!(l.eval(400, 100), 4);
        assert_eq!(l.eval(10_000, 100), 4);
        // The threshold is a multiple of the unit: the same shape over tokens.
        let tokens = ladder("1@0;2@1000;4@4000");
        assert_eq!(tokens.eval(1024, 1), 2);
        assert_eq!(tokens.eval(4096, 1), 4);
        assert_eq!(tokens.eval(999, 1), 1);
    }

    /// A fixed schedule ignores the measure; a ladder with no figure to compare against is the
    /// consumer's problem, but the arithmetic is the last step's (unit 0).
    #[test]
    fn fixed_ignores_the_measure() {
        let auto = ladder("1@0;2@1;4@4");
        assert_eq!(Schedule::Fixed(2).eval(&auto, 0, 0), 2);
        assert_eq!(Schedule::Fixed(2).eval(&auto, u64::MAX, 1), 2);
        assert_eq!(Schedule::Auto.eval(&auto, 400, 100), 4);
        assert_eq!(Schedule::Ladder(ladder("1@0;4@2")).eval(&auto, 200, 100), 4);
    }

    /// Malformed ladders are refused with a message that says what was wrong.
    #[test]
    fn a_malformed_ladder_is_refused() {
        for (spec, want) in [
            ("", "at least one step"),
            ("1", "expected `<value>@<threshold>`"),
            ("x@0", "unsigned step value"),
            ("1@-1", "non-negative decimal"),
            ("1@1.2345", "up to three decimal places"),
            ("1@1;2@0", "must be 0"),
            ("1@0;2@0", "must ascend"),
            ("1@0;2@1;4@1", "must ascend"),
        ] {
            let e = Ladder::parse(spec).unwrap_err();
            assert!(e.contains(want), "{spec:?}: {e:?} does not say {want:?}");
        }
    }

    #[test]
    fn a_schedule_parses_auto_fixed_and_a_ladder() {
        assert_eq!(Schedule::parse("auto").unwrap(), Schedule::Auto);
        assert_eq!(Schedule::parse("AUTO").unwrap(), Schedule::Auto);
        assert_eq!(Schedule::parse("2").unwrap(), Schedule::Fixed(2));
        assert_eq!(
            Schedule::parse("1@0;2@1;4@4").unwrap(),
            Schedule::Ladder(ladder("1@0;2@1;4@4"))
        );
        assert_eq!(
            Schedule::parse(" 1@0 ; 2@1 ").unwrap().to_string(),
            "1@0;2@1"
        );
        assert!(Schedule::parse("2").unwrap().is_fixed());
        assert!(!Schedule::parse("1@0;2@1").unwrap().is_fixed());
    }
}
