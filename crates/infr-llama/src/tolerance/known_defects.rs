//! Auditable known-defects list keyed by exact model (`TABLE`), exact configuration
//! (`GPU_CONFIGS`), device/capability scope, and narrow failure signature, with staleness checks
//! that fail any entry whose run no longer mixes or no longer fails.
//!
//! An entry on the int8 route ([`DefectRoute::Int8`]) that does not show in a run with changed
//! Vulkan kernel settings, which dispatched no int8 kernel for it, is not exercised, not stale.
//!
//! No blanket wildcards exist here:
//! - [`DefectMatch::MixedPhase`] matches ONLY when a phase is mixed AND its sorted canonical
//!   `PhaseMath::linear` math names match `linear_math` **exactly**.
//! - [`DefectMatch::Numeric`] matches ONLY when the prompt index is in `prompts`, the named
//!   phase and metric failed the shadow gate AND the measured value stays finite and
//!   `<= max_measured` (worse regressions fail loudly); staleness is checked per scoped prompt.
//! - [`DefectMatch::NotEmulated`] matches ONLY when `ShadowVerdict::NotEmulated(reason)` contains
//!   the exact `reason_contains` substring (never broken `inconsistent` / `untagged` reports).
//!
//! Every entry names an open item of `docs/backlog/README.md`, held by CI validation
//! ([`validate_table`]).

use super::shadow::{ShadowFailure, ShadowVerdict};
use crate::seam::ForcedLogits;

/// Execution environment facts captured from a Vulkan forced run (or constructed in tests) to
/// scope [`KnownDefect`] entries and staleness checks accurately across hardware classes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunEnv {
    /// Whether the backend exposed live 16×16×16 f16 cooperative-matrix kernels
    /// (`Capabilities::f16_coopmat`: `false` on non-coopmat GPUs, forced wave64, and
    /// `INFR_COOPMAT=0`).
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
    /// Whether the GPU is integrated (`DeviceFacts::integrated`), where the backend says.
    pub integrated: Option<bool>,
    /// The PCI device id (`DeviceFacts::device_id`), where the backend says.
    pub device_id: Option<u32>,
    /// What each prompt's dispatch report shows of the int8 route, by prompt index. A prompt
    /// with no record is unknown, and excuses nothing.
    pub int8: Vec<(usize, Int8Phases)>,
    /// Whether the settings under test had a `kernels.vulkan` section other than the shipped
    /// one, so that they may be what kept a run off a route. `false`, also where the settings are
    /// not at hand, excuses nothing.
    pub kernel_settings_changed: bool,
}

impl RunEnv {
    /// What prompt `pi`'s record says of the int8 route.
    fn int8_of(&self, pi: usize) -> Int8Phases {
        self.int8
            .iter()
            .find(|(p, _)| *p == pi)
            .map_or(Int8Phases::UNKNOWN, |&(_, ran)| ran)
    }

    /// Whether prompt `pi`'s run could have shown a defect on `route` that `matcher` describes.
    /// Under the shipped settings it always could: a phase that stopped running int8 there is
    /// the defect gone.
    fn exercises(&self, pi: usize, route: DefectRoute, matcher: &DefectMatch) -> bool {
        match route {
            DefectRoute::Other => true,
            DefectRoute::Int8 => {
                !self.kernel_settings_changed || self.int8_of(pi).could_show(matcher)
            }
        }
    }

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
            integrated: None,
            device_id: None,
            int8: Vec::new(),
            kernel_settings_changed: false,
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
            integrated: None,
            device_id: None,
            int8: Vec::new(),
            kernel_settings_changed: false,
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
            integrated: g.device_integrated,
            device_id: g.device_id,
            int8: Vec::new(),
            kernel_settings_changed: false,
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
    /// Narrow scope on specific capability, architecture, and/or driver facts so defects tied to
    /// one hardware unit or driver's default tuning are strictly staleness-checked on the devices
    /// that exhibit them without false-failing unrelated devices.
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
        /// An integrated GPU, or a discrete one, for a defect of a tuning row whose match says
        /// `integrated`: the rest of the architecture bucket does not run the row.
        integrated: Option<bool>,
        /// The PCI device id, for a defect of a tuning row that names one.
        device_id: Option<u32>,
    },
}

impl DeviceScope {
    /// Whether this scope applies to a run executed in `env`.
    pub fn matches(&self, env: &RunEnv) -> bool {
        match *self {
            Self::Any => true,
            Self::CoopmatOnly => env.has_f16_coopmat,
            Self::NoCoopmatOnly => !env.has_f16_coopmat,
            Self::Targeted {
                coopmat,
                i8_dot,
                float_coopmat,
                quant_coopmat,
                coopmat_fresh_acc,
                arch,
                driver,
                integrated,
                device_id,
            } => {
                coopmat.is_none_or(|want| env.has_f16_coopmat == want)
                    && i8_dot.is_none_or(|want| env.has_i8_dot == want)
                    && float_coopmat.is_none_or(|want| env.float_coopmat == want)
                    && quant_coopmat.is_none_or(|want| env.quant_coopmat == want)
                    && coopmat_fresh_acc.is_none_or(|want| env.coopmat_fresh_acc == want)
                    && arch.is_none_or(|want| env.arch == Some(want))
                    && driver.is_none_or(|want| env.driver.as_deref() == Some(want))
                    && integrated.is_none_or(|want| env.integrated == Some(want))
                    && device_id.is_none_or(|want| env.device_id == Some(want))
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
    /// Matches ONLY when the prompt index is in `prompts`, `phase` (`"first"`, `"prefill"`,
    /// `"decode"`, or `"routing"`) fails shadow on `metric` (`"kl_max"`, `"kl_mean"`, `"top1"`,
    /// or `"route_flips"`), AND the measured value is finite and `<= max_measured`. For `"top1"`,
    /// `widest_miss` (in nats) is bounded by `max_measured`. Any other prompt or any worse
    /// regression (`> max_measured` or non-finite) fails loudly.
    Numeric {
        prompts: &'static [usize],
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
    /// Name of an open item in `docs/backlog/` (its file, without `.md`).
    pub backlog: &'static str,
    /// Exact model name in [`TABLE`](super::table::TABLE).
    pub model: &'static str,
    /// Exact configuration name in [`GPU_CONFIGS`](super::gate::GPU_CONFIGS).
    pub config: &'static str,
    /// Device/capability class where this defect occurs and is staleness-checked.
    pub scope: DeviceScope,
    /// The kernels the defect lives in.
    pub route: DefectRoute,
    /// Narrow predicate identifying the exact failure signature.
    pub matcher: DefectMatch,
    /// Short explanation of root cause and why the entry exists.
    pub note: &'static str,
}

mod defects;
pub use defects::KNOWN_DEFECTS;
mod route;
pub use route::{DefectRoute, Int8Phases, NotExercisedDefect};
mod validate;
pub use validate::{open_backlog_ids, validate_table};

/// A shadow failure or `NotEmulated` refusal accounted for by an entry in [`KNOWN_DEFECTS`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchedDefect {
    pub id: &'static str,
    pub backlog: &'static str,
    pub prompt: usize,
    pub detail: String,
}

impl MatchedDefect {
    /// Format in the canonical `"known, <item>"` form.
    pub fn summary(&self) -> String {
        format!(
            "known, {} ({}) [prompt {}]: {}",
            self.backlog, self.id, self.prompt, self.detail
        )
    }
}

/// An applicable [`KnownDefect`] for `(model, config, env)` (or one of its scoped prompts for
/// [`DefectMatch::Numeric`]) that matched zero times during a run which could have shown it: the
/// path no longer mixes or no longer fails, so the prompt or entry is stale and must be removed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaleDefect {
    pub id: &'static str,
    pub backlog: &'static str,
    pub model: &'static str,
    pub config: &'static str,
    /// The specific scoped prompt that stopped failing for a [`DefectMatch::Numeric`] entry, or
    /// `None` for run-wide matchers ([`DefectMatch::MixedPhase`], [`DefectMatch::NotEmulated`]).
    pub prompt: Option<usize>,
}

impl StaleDefect {
    pub fn summary(&self) -> String {
        match self.prompt {
            Some(prompt) => format!(
                "stale known defect {} ({}) on {} `{}` [prompt {prompt}]: prompt no longer \
                 fails; remove this prompt or entry from KNOWN_DEFECTS",
                self.id, self.backlog, self.model, self.config
            ),
            None => format!(
                "stale known defect {} ({}) on {} `{}`: run no longer mixes or no longer fails; \
                 remove this entry from KNOWN_DEFECTS",
                self.id, self.backlog, self.model, self.config
            ),
        }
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
    /// Applicable [`KnownDefect`] entries that matched zero times in a run whose settings kept it
    /// off their route.
    pub not_exercised: Vec<NotExercisedDefect>,
    /// Matches of [`DefectRoute::Int8`] entries by a prompt whose record rules int8 out where the
    /// defect shows, which proves the entry's route wrong. Each is in [`Self::matched_known`] too.
    pub wrong_route: Vec<MatchedDefect>,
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
    let mut hit_prompts = vec![std::collections::BTreeSet::new(); applicable.len()];
    let mut report = KnownDefectReport::default();

    for (pi, verdict) in prompts {
        match verdict {
            ShadowVerdict::Pass { .. } => {}
            ShadowVerdict::NotEmulated(reason) => {
                let mut matched_any = false;
                for (idx, d) in applicable.iter().enumerate() {
                    if let DefectMatch::NotEmulated { reason_contains } = d.matcher
                        && reason.contains(reason_contains)
                    {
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
                                    prompts: want_prompts,
                                    phase: want_phase,
                                    metric: want_metric,
                                    max_measured,
                                } = d.matcher
                                    && want_prompts.contains(pi)
                                    && want_phase == *phase
                                    && want_metric == *metric
                                    && measured.is_finite()
                                    && *measured <= max_measured
                                {
                                    hit_counts[idx] += 1;
                                    hit_prompts[idx].insert(*pi);
                                    matched_any = true;
                                    let found = MatchedDefect {
                                        id: d.id,
                                        backlog: d.backlog,
                                        prompt: *pi,
                                        detail: message.clone(),
                                    };
                                    if d.route == DefectRoute::Int8
                                        && !env.int8_of(*pi).could_show(&d.matcher)
                                    {
                                        report.wrong_route.push(found.clone());
                                    }
                                    report.matched_known.push(found);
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
                                    && want_phase == *phase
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

    for ((d, count), matched_prompts) in applicable.into_iter().zip(hit_counts).zip(hit_prompts) {
        // The prompt that did not show the entry, and whether its run could have.
        let missed: Vec<(Option<usize>, bool)> = match d.matcher {
            DefectMatch::Numeric {
                prompts: scoped, ..
            } => scoped
                .iter()
                .filter(|p| !matched_prompts.contains(*p))
                .map(|&p| (Some(p), env.exercises(p, d.route, &d.matcher)))
                .collect(),
            DefectMatch::MixedPhase { .. } | DefectMatch::NotEmulated { .. } => {
                // One run that could have shown it is enough, as is knowing of no run at all.
                let could = prompts.is_empty()
                    || prompts
                        .iter()
                        .any(|&(p, _)| env.exercises(p, d.route, &d.matcher));
                (count == 0).then_some((None, could)).into_iter().collect()
            }
        };
        for (prompt, could_show) in missed {
            let (id, backlog, model, config) = (d.id, d.backlog, d.model, d.config);
            if could_show {
                report.stale_defects.push(StaleDefect {
                    id,
                    backlog,
                    model,
                    config,
                    prompt,
                });
            } else {
                report.not_exercised.push(NotExercisedDefect {
                    id,
                    backlog,
                    model,
                    config,
                    prompt,
                });
            }
        }
    }

    report
}

#[cfg(test)]
mod amd_windows_tests;
#[cfg(test)]
mod route_tests;
#[cfg(test)]
mod tests;
