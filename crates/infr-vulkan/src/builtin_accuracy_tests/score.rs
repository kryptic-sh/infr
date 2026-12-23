//! The comparison of a probe's words with the references, input by input.

use super::cases::{Args, Bound, Case, SIGN};
use super::{KEY, host};
use rayon::prelude::*;

/// The signed ulp error's bins: below -2, -2, -1, 0, +1, +2, above +2.
pub(super) const BINS: usize = 7;

/// A float's position on the number line, one per value, both zeros at 0.
pub(super) fn ordinal(v: f32) -> i64 {
    let b = v.to_bits();
    let magnitude = i64::from(b & !SIGN);
    if b & SIGN == 0 { magnitude } else { -magnitude }
}

/// Bit for bit, any NaN equal to any NaN.
pub(super) fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Unequal by the sign of a zero alone: one value, two encodings.
pub(super) fn zero_sign_only(a: f32, b: f32) -> bool {
    a == 0.0 && b == 0.0 && a.to_bits() != b.to_bits()
}

pub(super) fn is_subnormal_or_edge(v: f32) -> bool {
    v != 0.0 && v.abs() <= f32::MIN_POSITIVE
}

/// The error of `got` in ulp of the exact value (Vulkan's measure), and absolute. An exact value
/// past binary32 counts as `2^128`, which infinity also stands for.
pub(super) fn errors(got: f32, exact: f64) -> (f64, f64) {
    if got.is_nan() {
        return (f64::INFINITY, f64::INFINITY);
    }
    let top = 2f64.powi(128);
    let exact = exact.clamp(-top, top);
    let exponent = if exact == 0.0 {
        -126
    } else {
        (((exact.abs().to_bits() >> 52) & 0x7ff) as i32 - 1023).max(-126)
    };
    let ulp = 2f64.powi(exponent - 23);
    let absolute = (host::widen(got) - exact).abs();
    (absolute / ulp, absolute)
}

/// An error that is no number is an unbounded one: it must not lose the comparison for the
/// worst.
fn not_nan(v: f64) -> f64 {
    if v.is_nan() { f64::INFINITY } else { v }
}

/// The error of `got` as a share of `bound` at the first argument `x`: over 1 is out of bound.
fn share(bound: Bound, x: f32, got: f32, want: f32, exact: f64) -> Option<f64> {
    let (ulp, absolute) = errors(got, exact);
    Some(not_nan(match bound {
        Bound::Ulp(limit) => ulp / limit(x),
        Bound::Exp => exp_share(x, got, want, exact, ulp),
        Bound::Absolute(limit) => absolute / limit,
        Bound::None => return None,
    }))
}

/// [`super::cases::EXP`]'s rule, as a share: 0 where a range rule passes the result.
fn exp_share(x: f32, got: f32, want: f32, exact: f64, ulp: f64) -> f64 {
    let allowance = 3.0 + 2.0 * f64::from(x.abs());
    let flushed = (0.0..=f32::MIN_POSITIVE).contains(&got);
    // The ulp of the exact value itself, past binary32 too, which `errors` clamps.
    let step = |exact: f64| {
        let exponent = ((exact.to_bits() >> 52) & 0x7ff) as i32 - 1023;
        2f64.powi(exponent.max(-126) - 23)
    };
    if want == 0.0 {
        if flushed { 0.0 } else { f64::INFINITY }
    } else if exact >= 2f64.powi(128) {
        if got == f32::INFINITY || got == f32::MAX {
            0.0
        } else {
            // Unbounded where the exact value is past `f64` too.
            (exact - f64::from(got)) / step(exact) / allowance
        }
    } else if flushed && exact - allowance * step(exact) < f64::from(f32::MIN_POSITIVE) {
        0.0
    } else {
        ulp / allowance
    }
}

/// The first input a candidate differs from the GPU on, by its index in the run.
#[derive(Clone, Copy, Debug)]
pub(super) struct Miss {
    pub(super) index: u64,
    pub(super) args: Args,
    pub(super) got: f32,
    pub(super) candidate: f32,
}

/// The inputs a candidate differs from the GPU on by a zero's sign alone. Counted only until a
/// miss in value, so the count is whole where there is none.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Zeros {
    pub(super) count: u64,
    pub(super) first: Option<Miss>,
}

fn earlier(a: Option<Miss>, b: Option<Miss>) -> Option<Miss> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if y.index < x.index { y } else { x }),
        (x, y) => x.or(y),
    }
}

/// Compare a candidate's result: a zero of the other sign is counted apart and does not drop it.
fn compare(miss: &mut Option<Miss>, zeros: &mut Zeros, found: Miss) {
    if same(found.got, found.candidate) {
        return;
    }
    if zero_sign_only(found.got, found.candidate) {
        zeros.count += 1;
        zeros.first.get_or_insert(found);
    } else {
        *miss = Some(found);
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Worst {
    pub(super) error: f64,
    pub(super) index: u64,
    pub(super) args: Args,
    pub(super) got: f32,
    pub(super) want: f32,
}

#[derive(Clone, Debug)]
pub(super) struct Tally {
    pub(super) inputs: u64,
    pub(super) bit_equal: u64,
    /// The inputs whose correctly rounded result is not exactly 0 and has a magnitude that is
    /// neither 1 nor infinite, and how many of them the GPU rounds correctly.
    pub(super) varying: u64,
    pub(super) varying_equal: u64,
    pub(super) unwritten: u64,
    pub(super) nan: u64,
    pub(super) bins: [u64; BINS],
    pub(super) worst: Option<Worst>,
    /// The worst absolute error: from the exact value, or from the correctly rounded one where
    /// a case has no exact value.
    pub(super) absolute: Option<Worst>,
    /// The worst error as a share of the bound: over 1 fails.
    pub(super) over: Option<Worst>,
    /// The first miss in value, one per candidate, the GPU's first, then the host's.
    pub(super) misses: Vec<Option<Miss>>,
    /// Beside `misses`.
    pub(super) zeros: Vec<Zeros>,
}

pub(super) fn larger(a: Option<Worst>, b: Option<Worst>) -> Option<Worst> {
    match (a, b) {
        (Some(a), Some(b)) => Some(
            if b.error > a.error || (b.error == a.error && b.index < a.index) {
                b
            } else {
                a
            },
        ),
        (a, b) => a.or(b),
    }
}

impl Tally {
    pub(super) fn new(candidates: usize) -> Self {
        Self {
            inputs: 0,
            bit_equal: 0,
            varying: 0,
            varying_equal: 0,
            unwritten: 0,
            nan: 0,
            bins: [0; BINS],
            worst: None,
            absolute: None,
            over: None,
            misses: vec![None; candidates],
            zeros: vec![Zeros::default(); candidates],
        }
    }

    /// Score one input: `words` are the probe's, one per expression.
    pub(super) fn add(&mut self, case: &Case, index: u64, args: Args, want: f32, words: &[u32]) {
        self.inputs += 1;
        if words.contains(&0) {
            self.unwritten += 1;
            return;
        }
        let gpu = |k: usize| f32::from_bits(words[k] ^ KEY);
        let got = gpu(0);
        let varying = !(want == 0.0 || want.abs() == 1.0 || want.is_infinite());
        self.varying += u64::from(varying);
        let others = words.len() - 1;
        let found = |candidate: f32| Miss {
            index,
            args,
            got,
            candidate,
        };
        let candidates = self.misses.iter_mut().zip(&mut self.zeros);
        for (k, (miss, zeros)) in candidates.enumerate() {
            if miss.is_some() {
                continue;
            }
            let candidate = if k < others {
                gpu(k + 1)
            } else {
                (case.host[k - others].1)(args)
            };
            compare(miss, zeros, found(candidate));
        }
        if same(got, want) {
            self.bit_equal += 1;
            self.varying_equal += u64::from(varying);
            return;
        }
        if got.is_nan() != want.is_nan() {
            self.nan += 1;
        }
        let steps = ordinal(got) - ordinal(want);
        self.bins[(steps.clamp(-3, 3) + 3) as usize] += 1;
        let worst = |error: f64| {
            Some(Worst {
                error,
                index,
                args,
                got,
                want,
            })
        };
        let Some(exact) = &case.exact else {
            self.worst = larger(self.worst, worst(steps.unsigned_abs() as f64));
            let apart = (host::widen(got) - host::widen(want)).abs();
            self.absolute = larger(self.absolute, worst(not_nan(apart)));
            return;
        };
        let exact = exact(args);
        let (ulp, absolute) = errors(got, exact);
        self.worst = larger(self.worst, worst(ulp));
        self.absolute = larger(self.absolute, worst(absolute));
        if let Some(share) = share(case.bound, args[0], got, want, exact) {
            self.over = larger(self.over, worst(share));
        }
    }

    pub(super) fn merge(mut self, other: Self) -> Self {
        self.inputs += other.inputs;
        self.bit_equal += other.bit_equal;
        self.varying += other.varying;
        self.varying_equal += other.varying_equal;
        self.unwritten += other.unwritten;
        self.nan += other.nan;
        for (a, b) in self.bins.iter_mut().zip(other.bins) {
            *a += b;
        }
        self.worst = larger(self.worst, other.worst);
        self.absolute = larger(self.absolute, other.absolute);
        self.over = larger(self.over, other.over);
        for (a, b) in self.misses.iter_mut().zip(other.misses) {
            *a = earlier(*a, b);
        }
        for (a, b) in self.zeros.iter_mut().zip(other.zeros) {
            a.count += b.count;
            a.first = earlier(a.first, b.first);
        }
        self
    }
}

/// A case's two classes: subnormal inputs or results apart.
#[derive(Clone)]
pub(super) struct Outcome {
    pub(super) normal: Tally,
    pub(super) subnormal: Tally,
}

impl Outcome {
    pub(super) fn new(candidates: usize) -> Self {
        Self {
            normal: Tally::new(candidates),
            subnormal: Tally::new(candidates),
        }
    }

    pub(super) fn merge(self, other: Self) -> Self {
        Self {
            normal: self.normal.merge(other.normal),
            subnormal: self.subnormal.merge(other.subnormal),
        }
    }

    /// Whether GPU candidate or host candidate `k` has missed in both classes, so that nothing
    /// more can be learnt of it.
    pub(super) fn missed(&self, k: usize) -> bool {
        self.normal.misses[k].is_some() && self.subnormal.misses[k].is_some()
    }

    /// Empty counts that keep the first misses, so a candidate that missed is not evaluated
    /// again.
    fn after(&self) -> Self {
        let carried = |t: &Tally| Tally {
            misses: t.misses.clone(),
            zeros: vec![Zeros::default(); t.zeros.len()],
            ..Tally::new(0)
        };
        Self {
            normal: carried(&self.normal),
            subnormal: carried(&self.subnormal),
        }
    }

    pub(super) fn inputs(&self) -> u64 {
        self.normal.inputs + self.subnormal.inputs
    }

    /// Score `words`, `case.exprs.len()` per input, of the next inputs of the run, `args(i)`.
    pub(super) fn absorb(
        self,
        case: &Case,
        words: &[u32],
        args: impl Fn(usize) -> Args + Sync,
    ) -> Self {
        let per = case.exprs.len();
        let first = self.inputs();
        const PIECE: usize = 4096;
        let chunk = words
            .par_chunks(PIECE * per)
            .enumerate()
            .map(|(piece, words)| {
                let mut out = self.after();
                for (j, words) in words.chunks(per).enumerate() {
                    let i = piece * PIECE + j;
                    let a = args(i);
                    let want = (case.want)(a);
                    let apart = is_subnormal_or_edge(a[0]) || is_subnormal_or_edge(want);
                    let tally = if apart {
                        &mut out.subnormal
                    } else {
                        &mut out.normal
                    };
                    tally.add(case, first + i as u64, a, want, words);
                }
                out
            })
            .reduce(|| self.after(), Self::merge);
        self.merge(chunk)
    }

    pub(super) fn print(&self, case: &Case) {
        for (class, t) in [("normal", &self.normal), ("subnormal", &self.subnormal)] {
            if t.inputs == 0 {
                continue;
            }
            say!(
                "  {class}: inputs {}, bit-equal {} ({:.6}%), unwritten {}, NaN on one side {}",
                t.inputs,
                t.bit_equal,
                t.bit_equal as f64 * 100.0 / t.inputs as f64,
                t.unwritten,
                t.nan
            );
            say!(
                "    of those whose correctly rounded result is not exactly 0, +-1 or +-inf: {}, \
                 bit-equal {} ({:.6}%)",
                t.varying,
                t.varying_equal,
                t.varying_equal as f64 * 100.0 / t.varying.max(1) as f64
            );
            let [under, m2, m1, zero, p1, p2, above] = t.bins;
            say!(
                "    signed ulp from correct rounding, of those that differ: <-2 {under}, \
                 -2 {m2}, -1 {m1}, 0 (another zero or NaN) {zero}, +1 {p1}, +2 {p2}, >+2 {above}"
            );
            say!(
                "    equals on every input: {}  [host] correctly rounded ({} of {} differ)",
                if t.bit_equal == t.inputs {
                    "yes"
                } else {
                    "no "
                },
                t.inputs - t.bit_equal,
                t.inputs
            );
            if let Some(w) = t.absolute {
                say!(
                    "    worst absolute error: {:e} at {}",
                    w.error,
                    at(w.args, w.got, w.want)
                );
            }
            if let Some(w) = t.over {
                say!(
                    "    worst share of the bound: {:.4} at {}",
                    w.error,
                    at(w.args, w.got, w.want)
                );
            }
            if let Some(w) = t.worst {
                let unit = if case.exact.is_some() {
                    "ulp of the exact value"
                } else {
                    "steps from correct rounding"
                };
                say!(
                    "    worst: {:.4} {unit} at {}",
                    w.error,
                    at(w.args, w.got, w.want)
                );
            }
            let names = case.exprs[1..]
                .iter()
                .map(|(n, _)| ("GPU", *n))
                .chain(case.host.iter().map(|(n, _)| ("host", *n)));
            for (((side, name), miss), zeros) in names.zip(&t.misses).zip(&t.zeros) {
                say!("    {}", verdict(side, name, *miss, *zeros));
            }
        }
    }

    pub(super) fn check(&self, case: &Case, expected: u64) {
        let name = &case.name;
        assert_eq!(self.inputs(), expected, "{name}: inputs run");
        assert_eq!(
            self.normal.unwritten + self.subnormal.unwritten,
            0,
            "{name}: results not written"
        );
        if let Some(w) = self.normal.over {
            assert!(
                w.error <= 1.0,
                "{name}: {:.3} times the bound at {}",
                w.error,
                at(w.args, w.got, w.want)
            );
        }
    }
}

/// A candidate's line: equal bit for bit, equal in value, or where it first misses.
pub(super) fn verdict(side: &str, name: &str, miss: Option<Miss>, zeros: Zeros) -> String {
    let first = |m: Miss| at(m.args, m.got, m.candidate);
    match (miss, zeros.first) {
        (Some(m), _) => format!(
            "equals on every input: no   [{side}] {name}; first miss in value (more than a \
             zero's sign) at {}",
            first(m)
        ),
        (None, Some(z)) => format!(
            "equal in value on every input [{side}] {name}; {} differ by a zero's sign only, \
             first at {}",
            zeros.count,
            first(z)
        ),
        (None, None) => format!("equals on every input: yes  [{side}] {name}"),
    }
}

pub(super) fn at(args: Args, got: f32, other: f32) -> String {
    let hex = |v: f32| format!("{v:e} (0x{:08x})", v.to_bits());
    format!(
        "a={} b={} c={}: GPU {}, against {}",
        hex(args[0]),
        hex(args[1]),
        hex(args[2]),
        hex(got),
        hex(other)
    )
}

/// The comparison sees one value a step off: scored against the GPU's own results with the first
/// input's raised one step, exactly that input differs.
pub(super) fn plant(case: &Case, words: &[u32], args: impl Fn(usize) -> Args + Sync) {
    let per = case.exprs.len();
    let n = (words.len() / per).min(1024);
    let bits: Vec<f32> = (0..n)
        .map(|i| f32::from_bits(words[i * per] ^ KEY))
        .collect();
    let planted = Case {
        name: case.name.clone(),
        exprs: vec![case.exprs[0].clone()],
        // The GPU's own result for every input, but a step off for the first.
        want: Box::new(|a: Args| {
            let index = a[1] as usize;
            let v = bits[index];
            match index {
                0 if v.is_nan() => 0.0,
                0 => f32::from_bits(v.to_bits() ^ 1),
                _ => v,
            }
        }),
        exact: None,
        bound: Bound::None,
        host: Vec::new(),
    };
    let own: Vec<u32> = (0..n).map(|i| words[i * per]).collect();
    let got = Outcome::new(0).absorb(&planted, &own, |i| [args(i)[0], i as f32, 0.0]);
    let equal = got.normal.bit_equal + got.subnormal.bit_equal;
    assert_eq!(
        equal,
        n as u64 - 1,
        "{}: a value planted a step off was not reported",
        case.name
    );
}
