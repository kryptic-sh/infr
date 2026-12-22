//! Plan 23 S8: auditable known-defects list keyed by exact model (`TABLE`), exact configuration
//! (`GPU_CONFIGS`), device/capability scope, and narrow failure signature, with staleness checks
//! that fail any entry whose run no longer mixes or no longer fails.
//!
//! No blanket wildcards exist here:
//! - [`DefectMatch::MixedPhase`] matches ONLY when a phase is mixed AND its sorted canonical
//!   `PhaseMath::linear` math names match `linear_math` **exactly**.
//! - [`DefectMatch::Numeric`] matches ONLY when the named phase and metric failed the shadow gate
//!   AND the measured value stays finite and `<= max_measured` (worse regressions fail loudly).
//! - [`DefectMatch::NotEmulated`] matches ONLY when `ShadowVerdict::NotEmulated(reason)` contains
//!   the exact `reason_contains` substring (never broken `inconsistent` / `untagged` reports).
//!
//! Every entry names an open `### B-...` heading in `docs/backlog.md`, held by CI validation
//! ([`validate_table`]).

use super::gate::GPU_CONFIGS;
use super::shadow::{ShadowFailure, ShadowVerdict};
use super::table::TABLE;
use crate::seam::ForcedLogits;
use infr_core::precision::{Int8Act, Math, MathClass};
use std::collections::BTreeSet;

/// Execution environment facts captured from a Vulkan forced run (or constructed in tests) to
/// scope [`KnownDefect`] entries and staleness checks accurately across hardware classes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunEnv {
    /// Whether the backend exposed live 16×16×16 f16 cooperative-matrix kernels
    /// (`Capabilities::f16_coopmat`: `false` on non-coopmat GPUs, forced wave64, and
    /// `INFR_NO_COOPMAT`).
    pub has_f16_coopmat: bool,
    /// Whether the backend's resolved `gemm.float_coopmat` tuning value was on: F16 and BF16
    /// prefill GEMMs run on the cooperative matrices where the device has them. Read from the
    /// backend's tuning, so a device row that turns it off (`radv-rdna4-float-coopmat-off`) shows
    /// here; it is not implied by `has_f16_coopmat`.
    pub float_coopmat: bool,
    /// Whether the backend's resolved `gemm.quant_coopmat` tuning value was on: quantized-weight
    /// prefill GEMMs run on the cooperative matrices where the device has them.
    pub quant_coopmat: bool,
    /// Whether the backend's resolved `gemm.coopmat_fresh_acc` tuning value was on: the f16
    /// coopmat GEMMs accumulate each BK tile from zero and add it in f32
    /// (`radv-rdna4-coopmat-fresh-acc` turns it on for RDNA4 RADV). A run that overrides the row
    /// off shows here; it is not implied by the device.
    pub coopmat_fresh_acc: bool,
    /// Whether the backend ran with packed int8 dot products (`Capabilities::i8_dot`).
    pub has_i8_dot: bool,
    /// Optional GPU architecture bucket (`DeviceFacts::arch`, e.g. `"AmdRdna3"`, `"AmdRdna2"`).
    pub arch: Option<&'static str>,
    /// Optional Vulkan driver id (`DeviceFacts::driver`, e.g. `"MESA_RADV"`, `"AMD_PROPRIETARY"`).
    pub driver: Option<String>,
    /// Optional PCI device id (`DeviceFacts::device_id`).
    pub device_id: Option<u32>,
    /// Optional integrated (`true`) or discrete (`false`) GPU (`DeviceFacts::integrated`).
    pub integrated: Option<bool>,
}

impl RunEnv {
    /// Convenience constructor for a generic f16-coopmat + `i8_dot` device (for tests).
    pub fn coopmat() -> Self {
        Self {
            has_f16_coopmat: true,
            float_coopmat: true,
            quant_coopmat: true,
            coopmat_fresh_acc: false,
            has_i8_dot: true,
            arch: None,
            driver: None,
            device_id: None,
            integrated: None,
        }
    }

    /// Convenience constructor for a generic non-coopmat + `i8_dot` device (for tests).
    pub fn no_coopmat() -> Self {
        Self {
            has_f16_coopmat: false,
            float_coopmat: true,
            quant_coopmat: true,
            coopmat_fresh_acc: false,
            has_i8_dot: true,
            arch: None,
            driver: None,
            device_id: None,
            integrated: None,
        }
    }

    /// Extract environment facts from a completed [`ForcedLogits`] run.
    pub fn from_forced(g: &ForcedLogits) -> Self {
        Self {
            has_f16_coopmat: g.f16_coopmat,
            float_coopmat: g.float_coopmat,
            quant_coopmat: g.quant_coopmat,
            coopmat_fresh_acc: g.coopmat_fresh_acc,
            has_i8_dot: g.i8_dot,
            arch: g.device_arch,
            driver: g.device_driver.clone(),
            device_id: g.device_id,
            integrated: g.device_integrated,
        }
    }
}

/// Device/capability scope for a [`KnownDefect`].
///
/// Entries scoped to a specific capability class or architecture/driver are only expected — and
/// checked for staleness — on runs whose [`RunEnv`] matches that scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceScope {
    /// Applies on every Vulkan device reporting precision.
    Any,
    /// Applies only on devices with live 16×16×16 f16 cooperative matrices (e.g. RX 7900 XTX).
    CoopmatOnly,
    /// Applies only on devices without f16 cooperative matrices (e.g. Raphael iGPU / Xe1 / MX550).
    NoCoopmatOnly,
    /// Narrow scope on specific capability, architecture, driver, device id and/or
    /// integrated-or-discrete facts so defects tied to one hardware unit or driver's default tuning
    /// are strictly staleness-checked on the devices that exhibit them without false-failing
    /// unrelated devices. A field that is `Some` does not match a run whose fact is unknown.
    Targeted {
        coopmat: Option<bool>,
        i8_dot: Option<bool>,
        /// The resolved `gemm.float_coopmat` setting ([`RunEnv::float_coopmat`]), for a defect
        /// that lives in the float coopmat GEMMs and so vanishes where a tuning row turns them off.
        float_coopmat: Option<bool>,
        /// The resolved `gemm.quant_coopmat` setting ([`RunEnv::quant_coopmat`]), for a defect
        /// that lives in the quantized-weight coopmat GEMMs.
        quant_coopmat: Option<bool>,
        /// The resolved `gemm.coopmat_fresh_acc` setting ([`RunEnv::coopmat_fresh_acc`]), for a
        /// defect that only exists where the `_fa` twins are off (a tuning row turns them on, so
        /// the defect is expected only when a run overrides the row off).
        coopmat_fresh_acc: Option<bool>,
        arch: Option<&'static str>,
        driver: Option<&'static str>,
        /// The PCI device id ([`RunEnv::device_id`]), for an entry held to the card
        /// it was measured on.
        device_id: Option<u32>,
        /// Integrated or discrete ([`RunEnv::integrated`]), for an entry held to the kind
        /// of part it was measured on.
        integrated: Option<bool>,
    },
}

impl DeviceScope {
    /// Whether this scope applies to a run executed in `env`.
    pub fn matches(&self, env: &RunEnv) -> bool {
        match *self {
            DeviceScope::Any => true,
            DeviceScope::CoopmatOnly => env.has_f16_coopmat,
            DeviceScope::NoCoopmatOnly => !env.has_f16_coopmat,
            DeviceScope::Targeted {
                coopmat,
                i8_dot,
                float_coopmat,
                quant_coopmat,
                coopmat_fresh_acc,
                arch,
                driver,
                device_id,
                integrated,
            } => {
                coopmat.is_none_or(|want| env.has_f16_coopmat == want)
                    && i8_dot.is_none_or(|want| env.has_i8_dot == want)
                    && float_coopmat.is_none_or(|want| env.float_coopmat == want)
                    && quant_coopmat.is_none_or(|want| env.quant_coopmat == want)
                    && coopmat_fresh_acc.is_none_or(|want| env.coopmat_fresh_acc == want)
                    && arch.is_none_or(|want| env.arch == Some(want))
                    && driver.is_none_or(|want| env.driver.as_deref() == Some(want))
                    && device_id.is_none_or(|want| env.device_id == Some(want))
                    && integrated.is_none_or(|want| env.integrated == Some(want))
            }
        }
    }
}

/// Narrow failure predicate for a [`KnownDefect`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DefectMatch {
    /// Matches ONLY when `phase` (`"prefill"` or `"decode"`) is mixed AND its sorted canonical
    /// `PhaseMath::linear` math names equal `linear_math` **exactly** (e.g.
    /// `&["F32", "Int8/b32"]`, `&["F16-operand", "Int8/b32"]`, `&["F32", "F16-operand"]`).
    MixedPhase {
        phase: &'static str,
        linear_math: &'static [&'static str],
    },
    /// Matches ONLY when `phase` (`"first"`, `"prefill"`, `"decode"`, or `"routing"`) fails shadow
    /// on `metric` (`"kl_max"`, `"kl_mean"`, `"top1"`, or `"route_flips"`) AND the measured value
    /// is finite and `<= max_measured`. For `"top1"`, `widest_miss` (in nats) is bounded by
    /// `max_measured`. Any worse regression (`> max_measured` or non-finite) fails loudly.
    Numeric {
        phase: &'static str,
        metric: &'static str,
        max_measured: f64,
    },
    /// Matches a [`ShadowVerdict::NotEmulated`] refusal ONLY when its reason contains
    /// `reason_contains`.
    NotEmulated { reason_contains: &'static str },
}

/// One auditable known-defect entry in [`KNOWN_DEFECTS`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnownDefect {
    /// Unique short kebab-case identifier for logs and reports.
    pub id: &'static str,
    /// Exact open `### B-...` heading ID in `docs/backlog.md`.
    pub backlog: &'static str,
    /// Exact model name in [`TABLE`].
    pub model: &'static str,
    /// Exact configuration name in [`GPU_CONFIGS`].
    pub config: &'static str,
    /// Device/capability class where this defect occurs and is staleness-checked.
    pub scope: DeviceScope,
    /// Narrow predicate identifying the exact failure signature.
    pub matcher: DefectMatch,
    /// Short explanation of root cause and why the entry exists.
    pub note: &'static str,
}

mod defects;
pub use defects::KNOWN_DEFECTS;
pub(super) use defects::MX550_DEVICE_ID;

/// A shadow failure or `NotEmulated` refusal accounted for by an entry in [`KNOWN_DEFECTS`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchedDefect {
    pub id: &'static str,
    pub backlog: &'static str,
    pub prompt: usize,
    pub detail: String,
}

impl MatchedDefect {
    /// Format in plan 23's canonical `"known, B-..."` form.
    pub fn summary(&self) -> String {
        format!(
            "known, {} ({}) [prompt {}]: {}",
            self.backlog, self.id, self.prompt, self.detail
        )
    }
}

/// An applicable [`KnownDefect`] for `(model, config, env)` that matched zero times during a run:
/// the path no longer mixes or no longer fails, so the entry is stale and must be removed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaleDefect {
    pub id: &'static str,
    pub backlog: &'static str,
    pub model: &'static str,
    pub config: &'static str,
}

impl StaleDefect {
    pub fn summary(&self) -> String {
        format!(
            "stale known defect {} ({}) on {} `{}`: run no longer mixes or no longer fails; \
             remove this entry from KNOWN_DEFECTS",
            self.id, self.backlog, self.model, self.config
        )
    }
}

/// Result of classifying one configuration run's shadow verdicts against a known-defects table.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KnownDefectReport {
    /// Failures and `NotEmulated` refusals accounted for by applicable [`KnownDefect`] entries.
    pub matched_known: Vec<MatchedDefect>,
    /// Unexpected prompt-level bound/mixed/routing failures not matched by any [`KnownDefect`].
    pub unexpected_bound_failures: Vec<String>,
    /// Unexpected `NotEmulated` refusals not matched by any [`KnownDefect`].
    pub unexpected_not_emulated: Vec<String>,
    /// All unexpected failures (`unexpected_bound_failures` + `unexpected_not_emulated` +
    /// run-level vacuity failures).
    pub unexpected_failures: Vec<String>,
    /// Applicable [`KnownDefect`] entries that matched zero times during this run.
    pub stale_defects: Vec<StaleDefect>,
}

/// Classify every shadow failure and `NotEmulated` prompt of one `(model, config)` run against
/// [`KNOWN_DEFECTS`] and report any applicable entries that went stale.
pub fn evaluate_default_run(
    model: &str,
    config: &str,
    env: &RunEnv,
    prompts: &[(usize, ShadowVerdict)],
    vacuity_failures: &[String],
) -> KnownDefectReport {
    evaluate_run(KNOWN_DEFECTS, model, config, env, prompts, vacuity_failures)
}

/// Classify every shadow failure and `NotEmulated` prompt of one `(model, config)` run against
/// `table` and check staleness of every entry applicable to `(model, config, env)`.
pub fn evaluate_run(
    table: &[KnownDefect],
    model: &str,
    config: &str,
    env: &RunEnv,
    prompts: &[(usize, ShadowVerdict)],
    vacuity_failures: &[String],
) -> KnownDefectReport {
    let applicable: Vec<&KnownDefect> = table
        .iter()
        .filter(|d| d.model == model && d.config == config && d.scope.matches(env))
        .collect();
    let mut hit_counts = vec![0usize; applicable.len()];
    let mut report = KnownDefectReport::default();

    for (pi, verdict) in prompts {
        match verdict {
            ShadowVerdict::Pass { .. } => {}
            ShadowVerdict::NotEmulated(reason) => {
                let mut matched_any = false;
                for (idx, d) in applicable.iter().enumerate() {
                    if let DefectMatch::NotEmulated { reason_contains } = d.matcher {
                        if reason.contains(reason_contains) {
                            hit_counts[idx] += 1;
                            matched_any = true;
                            report.matched_known.push(MatchedDefect {
                                id: d.id,
                                backlog: d.backlog,
                                prompt: *pi,
                                detail: format!("not emulated: {reason}"),
                            });
                        }
                    }
                }
                if !matched_any {
                    let msg = format!("{config} prompt {pi} shadow: not emulated ({reason})");
                    report.unexpected_not_emulated.push(msg.clone());
                    report.unexpected_failures.push(msg);
                }
            }
            ShadowVerdict::Fail {
                structured_failures,
                ..
            } => {
                for sf in structured_failures {
                    let mut matched_any = false;
                    match sf {
                        ShadowFailure::InvalidOffset { message, .. } => {
                            // Never excused by a known defect.
                            let msg = format!("{config} prompt {pi} shadow: {message}");
                            report.unexpected_bound_failures.push(msg.clone());
                            report.unexpected_failures.push(msg);
                            continue;
                        }
                        ShadowFailure::Numeric {
                            phase,
                            metric,
                            measured,
                            message,
                        } => {
                            for (idx, d) in applicable.iter().enumerate() {
                                if let DefectMatch::Numeric {
                                    phase: want_phase,
                                    metric: want_metric,
                                    max_measured,
                                } = d.matcher
                                {
                                    if want_phase == *phase
                                        && want_metric == *metric
                                        && measured.is_finite()
                                        && *measured <= max_measured
                                    {
                                        hit_counts[idx] += 1;
                                        matched_any = true;
                                        report.matched_known.push(MatchedDefect {
                                            id: d.id,
                                            backlog: d.backlog,
                                            prompt: *pi,
                                            detail: message.clone(),
                                        });
                                    }
                                }
                            }
                        }
                        ShadowFailure::MixedPhase {
                            phase,
                            linear_math,
                            message,
                        } => {
                            let actual: Vec<String> =
                                linear_math.iter().map(ToString::to_string).collect();
                            for (idx, d) in applicable.iter().enumerate() {
                                if let DefectMatch::MixedPhase {
                                    phase: want_phase,
                                    linear_math: want_math,
                                } = d.matcher
                                {
                                    if want_phase == *phase
                                        && actual.len() == want_math.len()
                                        && actual.iter().zip(want_math).all(|(a, b)| a == b)
                                    {
                                        hit_counts[idx] += 1;
                                        matched_any = true;
                                        report.matched_known.push(MatchedDefect {
                                            id: d.id,
                                            backlog: d.backlog,
                                            prompt: *pi,
                                            detail: message.clone(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                    if !matched_any {
                        let msg = format!("{config} prompt {pi} shadow: {}", sf.message());
                        report.unexpected_bound_failures.push(msg.clone());
                        report.unexpected_failures.push(msg);
                    }
                }
            }
        }
    }

    for vf in vacuity_failures {
        report.unexpected_failures.push(vf.clone());
    }

    for (d, count) in applicable.into_iter().zip(hit_counts) {
        if count == 0 {
            report.stale_defects.push(StaleDefect {
                id: d.id,
                backlog: d.backlog,
                model: d.model,
                config: d.config,
            });
        }
    }

    report
}

/// Canonical `Math` values in `PhaseMath::linear` coarseness order (`Ord`).
const CANONICAL_MATH: [Math; 8] = [
    Math::F32,
    Math::F16Operand,
    Math::Bf16Operand,
    Math::Int8(Int8Act::Block32),
    Math::Int8(Int8Act::Block32Outlier),
    Math::Int8(Int8Act::Block32TwoCode),
    Math::Int8(Int8Act::Row),
    Math::Fp8,
];

fn parse_canonical_math(name: &str) -> Option<(usize, Math)> {
    CANONICAL_MATH
        .iter()
        .enumerate()
        .find(|(_, m)| m.to_string() == name)
        .map(|(i, &m)| (i, m))
}

/// Extract every open `### B-...` heading ID from `docs/backlog.md`.
///
/// A heading is considered open when its line starts with `### B-...` (terminated by whitespace or
/// end of line) and does not carry a strike-through (`~~`) or a closed/retired marker
/// (`(closed`, `, closed`, `closed `, `retired`, `(done)`).
pub fn open_backlog_ids(backlog_md: &str) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for line in backlog_md.lines() {
        let Some(rest) = line.strip_prefix("### ") else {
            continue;
        };
        let id = rest.split_whitespace().next().unwrap_or("");
        if !id.starts_with("B-") {
            continue;
        }
        let lower = rest.trim_end().to_ascii_lowercase();
        let closed = lower.contains("~~")
            || lower.contains("(closed")
            || lower.contains(", closed")
            || lower.contains("closed ")
            || lower.ends_with("closed")
            || lower.contains("retired")
            || lower.contains("(done)");
        if !closed {
            ids.insert(id.to_string());
        }
    }
    ids
}

/// Validate a known-defects table against `TABLE`, `GPU_CONFIGS`, `runs_for`, canonical math
/// names, and open `### B-...` headings in `backlog_md`. Returns a list of violations (empty when
/// valid).
pub fn validate_table(table: &[KnownDefect], backlog_md: &str) -> Vec<String> {
    let open_ids = open_backlog_ids(backlog_md);
    let mut seen_ids = BTreeSet::new();
    let mut errors = Vec::new();

    for (i, d) in table.iter().enumerate() {
        if d.id.is_empty()
            || !d.id.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_' || b == b'.'
            })
        {
            errors.push(format!(
                "entry {i}: id {:?} must be non-empty lowercase ASCII (a-z, 0-9, -, _, .)",
                d.id
            ));
        } else if !seen_ids.insert(d.id) {
            errors.push(format!("entry {i}: duplicate id {:?}", d.id));
        }

        if d.note.trim().is_empty() {
            errors.push(format!("{}: note must not be empty", d.id));
        }

        if !d.backlog.starts_with("B-") || !open_ids.contains(d.backlog) {
            errors.push(format!(
                "{}: backlog ID {:?} does not match an open `### B-...` heading in docs/backlog.md",
                d.id, d.backlog
            ));
        }

        if !TABLE.iter().any(|e| e.model == d.model) {
            errors.push(format!(
                "{}: model {:?} does not exist in TABLE",
                d.id, d.model
            ));
        }

        if !GPU_CONFIGS.iter().any(|c| c.name == d.config) {
            errors.push(format!(
                "{}: config {:?} does not exist in GPU_CONFIGS",
                d.id, d.config
            ));
        } else if let Some(runs) = super::gate::runs_for(d.model) {
            if !runs.iter().any(|(name, _)| *name == d.config) {
                errors.push(format!(
                    "{}: config {:?} is not in runs_for({:?})",
                    d.id, d.config, d.model
                ));
            }
        }

        match d.matcher {
            DefectMatch::MixedPhase { phase, linear_math } => {
                if !matches!(phase, "prefill" | "decode") {
                    errors.push(format!(
                        "{}: MixedPhase phase {:?} must be \"prefill\" or \"decode\"",
                        d.id, phase
                    ));
                }
                if linear_math.len() < 2 {
                    errors.push(format!(
                        "{}: MixedPhase linear_math must have >= 2 entries, got {:?}",
                        d.id, linear_math
                    ));
                }
                let mut prev_rank: Option<usize> = None;
                let mut classes: BTreeSet<MathClass> = BTreeSet::new();
                for &name in linear_math {
                    match parse_canonical_math(name) {
                        Some((rank, m)) => {
                            if let Some(prev) = prev_rank {
                                if rank <= prev {
                                    errors.push(format!(
                                        "{}: MixedPhase linear_math {:?} is not strictly sorted \
                                         in canonical Math coarseness order",
                                        d.id, linear_math
                                    ));
                                }
                            }
                            prev_rank = Some(rank);
                            classes.insert(m.class());
                        }
                        None => errors.push(format!(
                            "{}: MixedPhase linear_math contains unknown Math name {:?}",
                            d.id, name
                        )),
                    }
                }
                if classes.len() < 2 {
                    errors.push(format!(
                        "{}: MixedPhase linear_math {:?} must span >= 2 distinct MathClasses",
                        d.id, linear_math
                    ));
                }
            }
            DefectMatch::Numeric {
                phase,
                metric,
                max_measured,
            } => {
                let valid = match phase {
                    "first" | "prefill" | "decode" => {
                        matches!(metric, "kl_max" | "kl_mean" | "top1")
                    }
                    "routing" => metric == "route_flips",
                    _ => false,
                };
                if !valid {
                    errors.push(format!(
                        "{}: Numeric invalid (phase={phase:?}, metric={metric:?})",
                        d.id
                    ));
                }
                if !max_measured.is_finite() || max_measured <= 0.0 {
                    errors.push(format!(
                        "{}: Numeric max_measured {max_measured:?} must be finite and > 0.0",
                        d.id
                    ));
                }
            }
            DefectMatch::NotEmulated { reason_contains } => {
                if reason_contains.trim().is_empty() {
                    errors.push(format!(
                        "{}: NotEmulated reason_contains must not be empty",
                        d.id
                    ));
                }
                let lower = reason_contains.to_ascii_lowercase();
                if lower.contains("inconsistent")
                    || lower.contains("untagged")
                    || lower.contains("disagree with what wrote their inputs")
                {
                    errors.push(format!(
                        "{}: NotEmulated reason_contains {:?} must never excuse broken \
                         (inconsistent/untagged) precision reports",
                        d.id, reason_contains
                    ));
                }
            }
        }

        for prev in &table[..i] {
            if prev.model == d.model
                && prev.config == d.config
                && prev.scope == d.scope
                && prev.matcher == d.matcher
            {
                errors.push(format!(
                    "{}: duplicates matcher/scope of earlier entry {}",
                    d.id, prev.id
                ));
            }
        }
    }

    errors
}

#[cfg(test)]
mod amd_windows_tests;
#[cfg(test)]
mod tests;
