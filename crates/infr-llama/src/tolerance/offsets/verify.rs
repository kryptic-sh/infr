//! Checking a report's inputs against the live code and its entries against the budgets.
use super::{
    CHECKED_IN_OFFSETS_TOML, DataTypeProfile, OffsetPhase, OffsetReport, SCHEMA_VERSION, budget,
    live_profile_inputs, prompts_digest,
};
use crate::tolerance::gate::{DEEP_DEPTH, DEEP_TAIL, N_DECODE};
use crate::tolerance::table::{FIRST_ROWS, MIN_TOP1_SCORED};
use anyhow::{Context, Result};
use std::collections::BTreeSet;

impl OffsetReport {
    /// Parse [`CHECKED_IN_OFFSETS_TOML`].
    pub fn checked_in() -> Result<Self> {
        Self::from_toml(CHECKED_IN_OFFSETS_TOML)
            .context("parse checked-in tolerance offset report (offsets.toml)")
    }

    /// Check that `[inputs]` and the `(model, prompt, profile, phase)` matrix match the live code
    /// exactly. Returns a list of mismatches (empty when fresh and complete).
    pub fn verify_inputs(&self) -> Vec<String> {
        let mut errs = Vec::new();
        let inp = &self.inputs;
        if inp.schema_version != SCHEMA_VERSION {
            errs.push(format!(
                "schema_version is {}, expected {SCHEMA_VERSION}",
                inp.schema_version
            ));
        }
        if inp.first_rows != FIRST_ROWS {
            errs.push(format!(
                "first_rows is {}, live FIRST_ROWS is {FIRST_ROWS}",
                inp.first_rows
            ));
        }
        if inp.n_decode != N_DECODE {
            errs.push(format!(
                "n_decode is {}, live N_DECODE is {N_DECODE}",
                inp.n_decode
            ));
        }
        if inp.deep_depth != DEEP_DEPTH {
            errs.push(format!(
                "deep_depth is {}, live DEEP_DEPTH is {DEEP_DEPTH}",
                inp.deep_depth
            ));
        }
        if inp.deep_tail != DEEP_TAIL {
            errs.push(format!(
                "deep_tail is {}, live DEEP_TAIL is {DEEP_TAIL}",
                inp.deep_tail
            ));
        }
        let want_digest = prompts_digest();
        if inp.prompts_digest != want_digest {
            errs.push(format!(
                "prompts_digest is {}, live digest is {want_digest} (prompts, deep fixture, or \
                 near-tie margins changed; regenerate offsets.toml)",
                inp.prompts_digest
            ));
        }
        let want_profiles = live_profile_inputs();
        if inp.profiles.len() != want_profiles.len() {
            errs.push(format!(
                "recorded {} profiles, live code defines {}",
                inp.profiles.len(),
                want_profiles.len()
            ));
        } else {
            for (got, want) in inp.profiles.iter().zip(&want_profiles) {
                if got.name != want.name {
                    errs.push(format!(
                        "profile order/name mismatch: recorded {:?}, live {:?}",
                        got.name, want.name
                    ));
                }
                if got.fingerprint != want.fingerprint {
                    errs.push(format!(
                        "profile `{}` fingerprint mismatch: recorded {}, live {}",
                        want.name, got.fingerprint, want.fingerprint
                    ));
                }
                if got.spec != want.spec {
                    errs.push(format!(
                        "profile `{}` spec mismatch:\n  recorded: {:?}\n  live:     {:?}",
                        want.name, got.spec, want.spec
                    ));
                }
            }
        }
        if inp.models.is_empty() {
            errs.push("inputs.model is empty".to_string());
        }
        let mut seen_models = BTreeSet::new();
        for (i, m) in inp.models.iter().enumerate() {
            if !seen_models.insert(m.name.as_str()) {
                errs.push(format!("duplicate inputs.model entry for `{}`", m.name));
            }
            if i > 0 && inp.models[i - 1].name > m.name {
                errs.push(format!(
                    "inputs.model is not sorted (`{}` after `{}`)",
                    m.name,
                    inp.models[i - 1].name
                ));
            }
            if m.prompts.is_empty() {
                errs.push(format!("inputs.model `{}` lists no prompt suites", m.name));
            }
            let mut seen_p = BTreeSet::new();
            for (pi, &p) in m.prompts.iter().enumerate() {
                if !seen_p.insert(p) {
                    errs.push(format!(
                        "inputs.model `{}` lists prompt `{p}` twice",
                        m.name
                    ));
                }
                if pi > 0 && m.prompts[pi - 1] > p {
                    errs.push(format!("inputs.model `{}` prompts are not sorted", m.name));
                }
            }
        }

        // Expected complete `(model, prompt, profile, phase)` matrix.
        let mut expected_keys = BTreeSet::new();
        for m in &inp.models {
            for &prompt in &m.prompts {
                for profile in DataTypeProfile::ALL {
                    for &phase in prompt.expected_phases(m.batched_prefill) {
                        expected_keys.insert((m.name.clone(), prompt, profile, phase));
                    }
                }
            }
        }
        let mut got_keys = BTreeSet::new();
        for (i, e) in self.entries.iter().enumerate() {
            if i > 0 && self.entries[i - 1].sort_key() > e.sort_key() {
                errs.push(format!(
                    "entries are not sorted canonically at index {i} ({} {} {} {})",
                    e.model, e.prompt, e.profile, e.phase
                ));
            }
            let key = (e.model.clone(), e.prompt, e.profile, e.phase);
            if !got_keys.insert(key.clone()) {
                errs.push(format!(
                    "duplicate entry for ({}, {}, {}, {})",
                    key.0, key.1, key.2, key.3
                ));
            }
            if !expected_keys.contains(&key) {
                errs.push(format!(
                    "unexpected entry ({}, {}, {}, {}) not declared in inputs.model",
                    key.0, key.1, key.2, key.3
                ));
            }
        }
        for missing in expected_keys.difference(&got_keys) {
            errs.push(format!(
                "missing entry for ({}, {}, {}, {})",
                missing.0, missing.1, missing.2, missing.3
            ));
        }
        errs
    }

    /// Check every [`OffsetEntry`](super::OffsetEntry) against the live depth-invariant
    /// per-data-type [`BUDGETS`](super::BUDGETS).
    /// Returns a list of budget violations (empty when every entry passes).
    pub fn verify_budgets(&self) -> Vec<String> {
        let mut errs = Vec::new();
        for e in &self.entries {
            let label = format!("{} {} {} {}", e.model, e.prompt, e.profile, e.phase);
            let bud = budget(e.profile, e.phase);
            if e.positions == 0 {
                errs.push(format!("{label}: positions is 0"));
            }
            if !e.kl_max.is_finite() || e.kl_max < 0.0 || e.kl_max > bud.kl_max {
                errs.push(format!(
                    "{label}: kl_max {:.4e} exceeds budget {:.4e}",
                    e.kl_max, bud.kl_max
                ));
            }
            if !e.kl_mean.is_finite() || e.kl_mean < 0.0 || e.kl_mean > bud.kl_mean {
                errs.push(format!(
                    "{label}: kl_mean {:.4e} exceeds budget {:.4e}",
                    e.kl_mean, bud.kl_mean
                ));
            }
            if !e.near_tie_margin.is_finite() || e.near_tie_margin != bud.near_tie {
                errs.push(format!(
                    "{label}: near_tie_margin {} does not match live budget {}",
                    e.near_tie_margin, bud.near_tie
                ));
            }
            if !e.widest_miss.is_finite() || e.widest_miss < 0.0 {
                errs.push(format!("{label}: invalid widest_miss {}", e.widest_miss));
            }
            if e.top1_scored > e.positions {
                errs.push(format!(
                    "{label}: top1_scored ({}) exceeds positions ({})",
                    e.top1_scored, e.positions
                ));
            }
            if matches!(e.phase, OffsetPhase::Prefill | OffsetPhase::Decode)
                && e.top1_scored < MIN_TOP1_SCORED
            {
                errs.push(format!(
                    "{label}: only {} of {} positions clear the {:.3}-nat near-tie margin (at \
                     least {MIN_TOP1_SCORED} needed, or the top-1 check is vacuous)",
                    e.top1_scored, e.positions, e.near_tie_margin
                ));
            }
            if e.top1_agree > e.top1_scored {
                errs.push(format!(
                    "{label}: top1_agree ({}) exceeds top1_scored ({})",
                    e.top1_agree, e.top1_scored
                ));
            } else if e.top1_agree != e.top1_scored {
                errs.push(format!(
                    "{label}: top1 disagreement ({}/{} agree above {:.3}-nat near-tie; widest \
                     miss {:.3} nats)",
                    e.top1_agree, e.top1_scored, e.near_tie_margin, e.widest_miss
                ));
            } else if e.widest_miss.is_finite()
                && e.near_tie_margin.is_finite()
                && e.widest_miss > e.near_tie_margin
            {
                errs.push(format!(
                    "{label}: contradictory entry: top1_agree == top1_scored ({}) but widest_miss \
                     ({:.3} nats) exceeds near_tie_margin ({:.3} nats)",
                    e.top1_scored, e.widest_miss, e.near_tie_margin
                ));
            }
            if e.profile == DataTypeProfile::F32
                && (e.kl_max != 0.0 || e.kl_mean != 0.0 || e.widest_miss != 0.0)
            {
                errs.push(format!(
                    "{label}: f32 reference anchor must be exact 0.0 (got kl_max={:.4e}, \
                     kl_mean={:.4e}, widest_miss={:.4e})",
                    e.kl_max, e.kl_mean, e.widest_miss
                ));
            }
            match (e.route_flips, e.route_scored, e.route_near_tie_share) {
                (None, None, None) => {}
                (Some(flips), Some(scored), Some(share)) => {
                    if e.phase != OffsetPhase::Decode {
                        errs.push(format!(
                            "{label}: MoE routing fields are only allowed on decode entries"
                        ));
                    }
                    if !share.is_finite() || share != bud.route_near_tie_share {
                        errs.push(format!(
                            "{label}: route_near_tie_share {share} does not match live budget {}",
                            bud.route_near_tie_share
                        ));
                    }
                    if scored < MIN_TOP1_SCORED {
                        errs.push(format!(
                            "{label}: only {scored} MoE routing calls clear {share}x uniform share \
                             (at least {MIN_TOP1_SCORED} needed, or the routing check is vacuous)"
                        ));
                    }
                    if flips > scored {
                        errs.push(format!(
                            "{label}: route_flips ({flips}) exceeds route_scored ({scored})"
                        ));
                    } else if flips > 0 {
                        errs.push(format!(
                            "{label}: {flips} MoE routing flips out of {scored} scored calls \
                             above {share}x uniform share"
                        ));
                    }
                }
                _ => {
                    errs.push(format!(
                        "{label}: partial MoE routing fields (route_flips, route_scored, \
                         route_near_tie_share must all be set together)"
                    ));
                }
            }
        }
        errs
    }

    /// Run both [`Self::verify_inputs`] and [`Self::verify_budgets`].
    pub fn verify(&self) -> Vec<String> {
        let mut errs = self.verify_inputs();
        errs.extend(self.verify_budgets());
        errs
    }
}
