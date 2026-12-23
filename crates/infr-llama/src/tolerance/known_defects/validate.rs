//! The checks that hold a known-defects table to the tolerance table, the GPU configurations and
//! the backlog.

use super::{DefectMatch, KnownDefect};
use crate::tolerance::gate::GPU_CONFIGS;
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
        } else if let Some(runs) = crate::tolerance::gate::runs_for(d.model) {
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
