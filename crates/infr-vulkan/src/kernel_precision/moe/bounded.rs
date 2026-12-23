//! What the families judged by a per-step bound share: the spec's allowance for each function,
//! the score against it, and the candidate orders' figures.

use super::*;

/// The Vulkan spec's precision of `log` outside `[0.5, 2]`, in ulp of the result.
const LOG_ULPS: f64 = 3.0;

/// The Vulkan spec's precision of `log` inside `[0.5, 2]`, absolute.
const LOG_ABS_NEAR_ONE: f64 = 1.0 / 2_097_152.0;

/// `log`, within the spec's allowance of the logarithm of its argument.
pub(crate) fn ln(x: Bounded) -> Bounded {
    let lo = x.v - x.e;
    assert!(
        lo > 0.0,
        "log of an argument that may not be positive: {x:?}"
    );
    let v = x.v.ln();
    // The logarithm is concave, so the argument's low end moves it most.
    let prop = v - lo.ln();
    let ulps = LOG_ULPS * ulp32(v.abs() + prop);
    let spec = if x.v + x.e >= 0.5 && lo <= 2.0 {
        ulps.max(LOG_ABS_NEAR_ONE)
    } else {
        ulps
    };
    Bounded { v, e: prop + spec }
}

/// `sqrt`, whose precision the spec inherits from `1.0 / inversesqrt(x)`.
pub(crate) fn sqrt(x: Bounded) -> Bounded {
    let r = Bounded::exact(1.0).div(x.rsqrt());
    Bounded {
        v: x.v.sqrt(),
        e: r.e + (r.v - x.v.sqrt()).abs(),
    }
}

/// `1 / (1 + exp(-x))`, as the shaders write the sigmoid.
pub(crate) fn sigmoid(x: Bounded) -> Bounded {
    let one = Bounded::exact(1.0);
    one.div(one.add(x.neg().exp()))
}

/// `got` against `want`, each output's bound its own `e` plus `slack(v)`, with the floor's RMS
/// where a host evaluation is given (and after checking the host sits inside the bound, so a
/// derivation that is too tight fails on the host first).
pub(crate) fn bounded_score(
    got: &[f32],
    want: &[Bounded],
    mag: &[f64],
    slack: &dyn Fn(f64) -> f64,
    floor: Option<&[f32]>,
) -> Score {
    let values: Vec<f64> = want.iter().map(|b| b.v).collect();
    let slacks: Vec<f64> = want.iter().map(|b| slack(b.hi())).collect();
    let bounds: Vec<f64> = want.iter().zip(&slacks).map(|(b, s)| b.e + s).collect();
    let s = bound::score_each(got, &values, mag, &bounds, &slacks);
    match floor {
        Some(f) => {
            let host = bound::score_each(f, &values, mag, &bounds, &slacks);
            assert!(
                host.worst_ratio <= 1.0,
                "the host's own f32 evaluation is outside the bound, so the derivation is too \
                 tight: {host}"
            );
            s.with_floor(host.rms_ratio)
        }
        None => s,
    }
}

/// How many of `got` differ, bit for bit, from `host`.
pub(crate) fn differ(got: &[f32], host: &[f32]) -> (usize, usize) {
    let d = got
        .iter()
        .zip(host)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    (d, got.len())
}

/// Host evaluations of a kernel in the candidate models of its order: each model's name and
/// outputs, the floor the case judges first.
pub(crate) type Floors = Vec<(&'static str, Vec<f32>)>;

/// The order figures of `got` against every model in `floors`.
pub(crate) fn order_figures(
    got: &[f32],
    floors: &[(&'static str, Vec<f32>)],
) -> Vec<(&'static str, usize, usize)> {
    floors
        .iter()
        .map(|(name, host)| {
            let (d, n) = differ(got, host);
            (*name, d, n)
        })
        .collect()
}

/// Summary of which models in `figures` (from [`order_figures`]) matched bit for bit, or the
/// closest model when none did.
pub(crate) fn forms_note(figures: &[(&str, usize, usize)]) -> String {
    let matched: Vec<&str> = figures
        .iter()
        .filter(|&&(_, d, _)| d == 0)
        .map(|&(name, ..)| name)
        .collect();
    if matched.is_empty() {
        let (name, d, n) = figures
            .iter()
            .min_by_key(|&&(_, d, _)| d)
            .expect("at least one form");
        format!("matches none of its forms (closest: {name}, {d} of {n} differ)")
    } else {
        format!("matches the form(s) {}", matched.join(" / "))
    }
}

/// Whether every model in `floors` keeps its RMS within `RMS_MULTIPLE` times the adopted one's
/// (`adopted`, by name), and the ratios, for the note. The adopted floor is one driver's order;
/// Vulkan allows the others (contraction is permitted, not required), so a floor judges a
/// conforming driver only where every candidate fits under the multiple of it. `rms_of` is the
/// RMS ratio a host evaluation scores against the case's reference and bound.
pub(crate) fn conforming_floors(
    floors: &Floors,
    adopted: &str,
    rms_of: &dyn Fn(&[f32]) -> f64,
) -> (String, Option<String>) {
    let base = floors
        .iter()
        .find(|(name, _)| *name == adopted)
        .map(|(_, host)| rms_of(host))
        .expect("the adopted floor is a candidate");
    let ratios: Vec<(&str, f64)> = floors
        .iter()
        .filter(|(name, _)| *name != adopted)
        .map(|(name, host)| (*name, rms_of(host) / base))
        .collect();
    let note = ratios
        .iter()
        .map(|(name, r)| format!("{name} {r:.3}x"))
        .collect::<Vec<_>>()
        .join(", ");
    let over: Vec<String> = ratios
        .iter()
        .filter(|(_, r)| *r > bound::RMS_MULTIPLE)
        .map(|(name, r)| format!("{name} at {r:.3}x"))
        .collect();
    let fail = (!over.is_empty()).then(|| {
        format!(
            "a conforming order's RMS exceeds {} times the adopted floor's ({adopted}): {}",
            bound::RMS_MULTIPLE,
            over.join(", ")
        )
    });
    (format!("other orders' RMS over the floor: {note}"), fail)
}

/// The written order: every product rounded, then added.
pub(crate) const WRITTEN: &str = "as written";
/// The written order with each product fused into the add that takes it (`fma`), as a driver
/// may contract `acc += a * b`.
pub(crate) const FUSED: &str = "fma-contracted";
