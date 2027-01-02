//! The checks that hold a known-defects table to the tolerance table, the GPU configurations and
//! the backlog.

use super::{DefectMatch, DefectRoute, DeviceScope, KnownDefect};
use crate::EngineConfig;
use crate::tolerance::PathClass;
use crate::tolerance::gate::{GPU_CONFIGS, gpu_config};
use crate::tolerance::table::TABLE;
use infr_core::precision::{Int8Act, Math, MathClass};
use std::collections::BTreeSet;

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

/// The names of the open items in `docs/backlog/README.md`: the file of each list line's link,
/// without `.md`. An item is open while its line is there, so a mention in prose does not count.
pub fn open_backlog_ids(backlog_readme: &str) -> BTreeSet<String> {
    backlog_readme
        .lines()
        .filter(|line| line.starts_with("- ["))
        .filter_map(|line| {
            let (_, link) = line.rsplit_once("](")?;
            let (name, _) = link.split_once(".md)")?;
            Some(name.to_string())
        })
        .collect()
}

/// Validate a known-defects table against `TABLE`, `GPU_CONFIGS`, `runs_for`, canonical math
/// names, and the open items listed in `backlog_readme`. Returns a list of violations (empty when
/// valid).
pub fn validate_table(table: &[KnownDefect], backlog_readme: &str) -> Vec<String> {
    let open_ids = open_backlog_ids(backlog_readme);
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

        if !open_ids.contains(d.backlog) {
            errors.push(format!(
                "{}: backlog item {:?} is not listed in docs/backlog/README.md",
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
        } else if let Some(runs) = crate::tolerance::gate::runs_for(d.model)
            && !runs.iter().any(|(name, _)| *name == d.config)
        {
            errors.push(format!(
                "{}: config {:?} is not in runs_for({:?})",
                d.id, d.config, d.model
            ));
        }

        if d.route == DefectRoute::Int8 {
            // Only a quantized model has an Int8 row, and only its weights take int8 kernels.
            if !TABLE
                .iter()
                .any(|e| e.model == d.model && e.class == PathClass::Int8)
            {
                errors.push(format!(
                    "{}: route Int8 on model {:?}, which has no Int8 row",
                    d.id, d.model
                ));
            }
            if let DeviceScope::Targeted {
                i8_dot: Some(false),
                ..
            } = d.scope
            {
                errors.push(format!("{}: route Int8 scoped to `i8_dot` off", d.id));
            }
        }

        // A configuration that turns the packed int8 dot off never dispatches the int8 route, so
        // such an entry could never go stale.
        if d.route == DefectRoute::Int8
            && let Ok(config) = gpu_config(d.config)
        {
            let mut edited = EngineConfig::default();
            (config.edit)(&mut edited);
            if !edited.kernels.vulkan.i8_dot {
                errors.push(format!(
                    "{}: route Int8 on config {:?}, which runs no int8 kernel",
                    d.id, d.config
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
                            if let Some(prev) = prev_rank
                                && rank <= prev
                            {
                                errors.push(format!(
                                    "{}: MixedPhase linear_math {:?} is not strictly sorted \
                                         in canonical Math coarseness order",
                                    d.id, linear_math
                                ));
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
                if classes.contains(&MathClass::Int8) != (d.route == DefectRoute::Int8) {
                    errors.push(format!(
                        "{}: MixedPhase linear_math {:?} and route {:?} disagree on int8",
                        d.id, linear_math, d.route
                    ));
                }
                if classes.len() < 2 {
                    errors.push(format!(
                        "{}: MixedPhase linear_math {:?} must span >= 2 distinct MathClasses",
                        d.id, linear_math
                    ));
                }
            }
            DefectMatch::Numeric {
                prompts,
                phase,
                metric,
                max_measured,
            } => {
                if prompts.is_empty() {
                    errors.push(format!("{}: Numeric prompts must not be empty", d.id));
                } else {
                    let mut seen_prompts = BTreeSet::new();
                    for &p in prompts {
                        if !seen_prompts.insert(p) {
                            errors.push(format!(
                                "{}: Numeric prompts {prompts:?} contains duplicate prompt {p}",
                                d.id
                            ));
                            break;
                        }
                    }
                }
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
            if prev.model == d.model && prev.config == d.config && prev.scope == d.scope {
                if prev.matcher == d.matcher {
                    errors.push(format!(
                        "{}: duplicates matcher/scope of earlier entry {}",
                        d.id, prev.id
                    ));
                } else if let (
                    DefectMatch::Numeric {
                        prompts: prev_prompts,
                        phase: prev_phase,
                        metric: prev_metric,
                        ..
                    },
                    DefectMatch::Numeric {
                        prompts: cur_prompts,
                        phase: cur_phase,
                        metric: cur_metric,
                        ..
                    },
                ) = (prev.matcher, d.matcher)
                    && prev_phase == cur_phase
                    && prev_metric == cur_metric
                    && cur_prompts.iter().any(|p| prev_prompts.contains(p))
                {
                    errors.push(format!(
                        "{}: Numeric prompts overlap with earlier entry {}",
                        d.id, prev.id
                    ));
                }
            }
        }
    }

    errors
}
