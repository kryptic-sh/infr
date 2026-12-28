//! What a parameter descriptor is made of: its kind, type, value and axis, [`Param`] itself, and
//! the helpers the descriptor lists use.

use crate::tuning::ladder::Schedule;
use crate::tuning::{DeviceFacts, MMQ_DTYPES, MMV_MW_DTYPES, Q2_DTYPES, Tuning};

/// How a parameter acts on the kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A number or word the host uses to choose a dispatch or size a budget: a threshold, a split
    /// count, a band, a queue family, a share of VRAM.
    Host,
    /// Selects which BUILD of a kernel runs (no new build appears; it picks among existing ones).
    Variant,
    /// A pinned subgroup width.
    Pin,
    /// A specialization constant of a kernel (`shaders/params.glsl`): one build serves every value.
    Spec,
    /// Must equal a literal compiled into a shader: reported, not settable, held by a drift test.
    Fixed,
}

impl Kind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::Variant => "variant",
            Self::Pin => "pin",
            Self::Spec => "spec",
            Self::Fixed => "fixed",
        }
    }
}

/// A boolean tuning value as every setting spells it: `true`/`false`, `1`/`0`, `yes`/`no`,
/// `on`/`off`. Public so a reader of a pinned value (the tolerance gate's known-defect scoping)
/// parses it the way the resolver does.
pub fn parse_bool(raw: &str) -> Result<bool, String> {
    match raw {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!("expected true or false (got {other:?})")),
    }
}

/// A parameter's type and declared range.
#[derive(Clone, Copy, Debug)]
pub enum Ty {
    /// An unsigned integer in `min..=max`. `max` may be spelled `max`.
    Uint { min: u64, max: u64 },
    /// `true`/`false` (also `1`/`0`, `yes`/`no`, `on`/`off`).
    Bool,
    /// One of a fixed set of integers.
    Set(&'static [u64]),
    /// One of a fixed set of build names, or `none` for no build.
    Names(&'static [&'static str]),
    /// Exactly one of a fixed set of words.
    Choice(&'static [&'static str]),
    /// `auto`, a fixed number, or a ladder (`value@threshold;...`) whose step values are the set.
    Schedule(&'static [u64]),
}

impl Ty {
    /// The declared range in words, for `infr tune list`.
    pub(crate) fn describe(self) -> String {
        match self {
            Self::Uint { min, max } => format!("{min}..={}", show_uint(max)),
            Self::Bool => "true|false".to_string(),
            Self::Set(v) => v.iter().map(u64::to_string).collect::<Vec<_>>().join("|"),
            Self::Names(names) => format!("{}|none", names.join("|")),
            Self::Choice(words) => words.join("|"),
            Self::Schedule(values) => format!(
                "auto|{}|<value>@<threshold>[;<value>@<threshold>]",
                values
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join("|")
            ),
        }
    }

    /// Parse a value as typed by a user or a row, and check it is in range.
    pub(crate) fn parse(self, raw: &str) -> Result<Value, String> {
        let raw = raw.trim();
        match self {
            Self::Uint { min, max } => {
                let v = if raw.eq_ignore_ascii_case("max") {
                    max
                } else {
                    raw.parse::<u64>()
                        .map_err(|_| format!("expected an unsigned integer (got {raw:?})"))?
                };
                if v < min || v > max {
                    return Err(format!(
                        "{} is out of range {min}..={}",
                        show_uint(v),
                        show_uint(max)
                    ));
                }
                Ok(Value::Uint(v))
            }
            Self::Bool => parse_bool(raw).map(Value::Bool),
            Self::Set(set) => {
                let v = raw
                    .parse::<u64>()
                    .map_err(|_| format!("expected an unsigned integer (got {raw:?})"))?;
                if set.contains(&v) {
                    Ok(Value::Uint(v))
                } else {
                    Err(match set {
                        [a, b] => format!("must be {a} or {b} (got {v})"),
                        _ => format!("must be one of {} (got {v})", self.describe()),
                    })
                }
            }
            Self::Names(names) => {
                if raw == "none" || names.contains(&raw) {
                    Ok(Value::Text(raw.to_string()))
                } else {
                    Err(format!("must be one of {} (got {raw:?})", self.describe()))
                }
            }
            Self::Choice(words) => {
                if words.contains(&raw) {
                    Ok(Value::Text(raw.to_string()))
                } else {
                    Err(format!("must be one of {} (got {raw:?})", self.describe()))
                }
            }
            Self::Schedule(values) => {
                let schedule = Schedule::parse(raw)?;
                for v in schedule.values() {
                    if !values.contains(&v) {
                        return Err(format!(
                            "a step must be one of {} (got {v})",
                            self.describe()
                        ));
                    }
                }
                Ok(Value::Text(schedule.to_string()))
            }
        }
    }

    /// Whether `v` is a value of this type in range (what a resolved value must satisfy).
    #[cfg(test)]
    pub(crate) fn admits(self, v: &Value) -> bool {
        match (self, v) {
            (Self::Uint { min, max }, Value::Uint(x)) => (min..=max).contains(x),
            (Self::Set(set), Value::Uint(x)) => set.contains(x),
            (Self::Bool, Value::Bool(_)) => true,
            (Self::Names(names), Value::Text(s)) => s == "none" || names.contains(&s.as_str()),
            (Self::Choice(words), Value::Text(s)) => words.contains(&s.as_str()),
            (Self::Schedule(_), Value::Text(s)) => self.parse(s).is_ok(),
            _ => false,
        }
    }
}

/// `u64::MAX` (and `usize::MAX`, the same on every target this builds for) prints as `max`.
fn show_uint(v: u64) -> String {
    if v == u64::MAX || v == usize::MAX as u64 {
        "max".to_string()
    } else {
        v.to_string()
    }
}

/// A parameter value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Uint(u64),
    Bool(bool),
    Text(String),
}

impl Value {
    pub(super) fn uint(&self) -> u64 {
        match self {
            Self::Uint(v) => *v,
            other => unreachable!("validated as an integer, got {other:?}"),
        }
    }
    pub(super) fn flag(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            other => unreachable!("validated as a boolean, got {other:?}"),
        }
    }
    pub(super) fn text(&self) -> &str {
        match self {
            Self::Text(s) => s,
            other => unreachable!("validated as text, got {other:?}"),
        }
    }
    pub(crate) fn u32(&self) -> u32 {
        u32::try_from(self.uint()).expect("range-checked to fit u32")
    }
    pub(super) fn usize(&self) -> usize {
        usize::try_from(self.uint()).expect("range-checked to fit usize")
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Uint(v) => f.write_str(&show_uint(*v)),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Text(s) => f.write_str(s),
        }
    }
}

/// What a parameter is keyed on beyond the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// One value per device.
    None,
    /// One value per quant format of [`MMV_MW_DTYPES`] (`family.param@q4_k`).
    Dtype,
    /// One value per quant format of [`MMQ_DTYPES`] (`gemm.mmq_lo@q2_0`).
    MmqDtype,
    /// One value per quant format of [`Q2_DTYPES`] (`gemm.q2_warp@q2_0`).
    Q2Dtype,
}

impl Axis {
    /// The qualifier spellings, in storage order (empty for [`Axis::None`]).
    pub(crate) fn qualifiers(self) -> Vec<&'static str> {
        match self {
            Self::None => Vec::new(),
            Self::Dtype => MMV_MW_DTYPES.iter().map(|&(n, _)| n).collect(),
            Self::MmqDtype => MMQ_DTYPES.iter().map(|&(n, _)| n).collect(),
            Self::Q2Dtype => Q2_DTYPES.iter().map(|&(n, _)| n).collect(),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::None => "-",
            Self::Dtype | Self::MmqDtype | Self::Q2Dtype => "dtype",
        }
    }
}

/// The qualifier index a parameter's accessors take: `None` on an unqualified parameter, the
/// position in [`Axis::qualifiers`] otherwise.
pub type Qual = Option<usize>;

/// One tunable parameter.
#[derive(Clone, Copy)]
pub struct Param {
    pub family: &'static str,
    pub name: &'static str,
    pub kind: Kind,
    pub ty: Ty,
    pub axis: Axis,
    /// What it controls, one line.
    pub doc: &'static str,
    /// The generic default's rule, in words.
    pub rule: &'static str,
    /// The generic default on a device.
    pub default: fn(&DeviceFacts, Qual) -> Value,
    /// Read it back out of the typed set.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the tuning tests read a parameter back")
    )]
    pub get: fn(&Tuning, Qual) -> Value,
    /// Write it into the typed set. Never called for a [`Kind::Fixed`] parameter.
    pub set: fn(&mut Tuning, Qual, &Value),
}

impl Param {
    /// `family.param`.
    pub(crate) fn key(&self) -> String {
        format!("{}.{}", self.family, self.name)
    }
}

pub(super) const fn uint(min: u64, max: u64) -> Ty {
    Ty::Uint { min, max }
}

pub(super) const U32: u64 = u32::MAX as u64;
pub(super) const USIZE: u64 = usize::MAX as u64;

pub(super) fn fixed_set(_: &mut Tuning, _: Qual, _: &Value) {
    unreachable!("a fixed parameter is never set")
}
