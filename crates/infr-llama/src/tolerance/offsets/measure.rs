//! Measuring each data type's emulated run against the f32 reference and building the report.
use super::{
    budget, live_inputs, normalize_zero, DataTypeProfile, ModelInput, OffsetEntry, OffsetPhase,
    OffsetPrompt, OffsetReport,
};
use crate::seam::ForcedLogits;
use crate::tolerance::gate::{score_routing, Case, Event, Log, Reference};
use crate::tolerance::metrics::{RouteScore, RunScore};
use crate::tolerance::oracle::{Emulated, Query, RefCache};
use crate::tolerance::table::FIRST_ROWS;
use anyhow::{anyhow, ensure, Context, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Score `test` against `reference` with independent near-tie thresholds for `first`, `prefill`,
/// and `decode`.
fn score_phases(
    reference: &ForcedLogits,
    test: &ForcedLogits,
    near_first: f64,
    near_prefill: f64,
    near_decode: f64,
) -> Result<(RunScore, RunScore, RunScore)> {
    let v = reference.vocab;
    let decode_pos =
        |run: &ForcedLogits| run.positions.get(run.prefill_rows..).map(<[usize]>::to_vec);
    ensure!(
        decode_pos(test).is_some() && decode_pos(test) == decode_pos(reference),
        "the two runs' decode positions differ"
    );
    let whole = |run: &ForcedLogits| run.logits.len() == run.positions.len() * v;
    ensure!(
        test.vocab == v && whole(test) && whole(reference),
        "the two runs' logit rows are of different shapes"
    );
    let mut first = RunScore::new(near_first);
    let mut prefill = RunScore::new(near_prefill);
    let mut decode = RunScore::new(near_decode);
    for (r, &pos) in test.positions.iter().enumerate() {
        let k = reference
            .positions
            .iter()
            .position(|&q| q == pos)
            .ok_or_else(|| anyhow!("the reference has no row at position {pos}"))?;
        let slot = if pos < FIRST_ROWS {
            &mut first
        } else if r < test.prefill_rows {
            &mut prefill
        } else {
            &mut decode
        };
        slot.add_rows(
            &reference.logits[k * v..(k + 1) * v],
            &test.logits[r * v..(r + 1) * v],
            v,
            &[pos],
        )
        .map_err(|e| anyhow!("{e}"))?;
    }
    Ok((first, prefill, decode))
}

/// Build the f32 CPU reference of `case`, from `cache` when provided, and log the time it took.
fn timed_reference<'a>(
    model_name: &str,
    prompt_kind: OffsetPrompt,
    case: &'a Case,
    cache: Option<&'a RefCache>,
    log: Log,
) -> Result<Reference<'a>> {
    let t_ref = std::time::Instant::now();
    let reference = match cache {
        Some(c) => Reference::cached(case, c)?,
        None => Reference::new(case)?,
    };
    log(Event::Time {
        key: model_name,
        what: if prompt_kind == OffsetPrompt::Short {
            "short f32 reference"
        } else {
            "deep-16k f32 reference"
        },
        seconds: t_ref.elapsed().as_secs_f64(),
    });
    Ok(reference)
}

/// One profile's scores over every prompt of a case, merged per phase.
struct ProfileScores {
    first: RunScore,
    prefill: RunScore,
    decode: RunScore,
    /// `None` when no reference run carries expert selections.
    routing: Option<RouteScore>,
}

/// One `(model_name, prompt_kind)` case with its f32 reference, measured profile by profile.
struct CaseMeasurement<'a> {
    model_name: &'a str,
    prompt_kind: OffsetPrompt,
    reference: Reference<'a>,
}

impl CaseMeasurement<'_> {
    /// Run `profile` over every prompt along the reference and merge the scores.
    fn profile_scores(&self, profile: DataTypeProfile) -> Result<ProfileScores> {
        let &Self {
            model_name,
            prompt_kind,
            ref reference,
        } = self;
        let case = reference.case;
        let emu_table = Arc::new(profile.emulation());
        let b_first = budget(profile, OffsetPhase::First);
        let b_prefill = budget(profile, OffsetPhase::Prefill);
        let b_decode = budget(profile, OffsetPhase::Decode);
        let mut m_first = RunScore::new(b_first.near_tie);
        let mut m_prefill = RunScore::new(b_prefill.near_tie);
        let mut m_decode = RunScore::new(b_decode.near_tie);
        let mut m_routing: Option<RouteScore> = None;

        for (pi, (ids, r)) in case.prompts.iter().zip(&reference.runs).enumerate() {
            let emulated = Emulated {
                emulation: emu_table.clone(),
                shape: r.shape,
            };
            let q = Query::along(r, case.head(ids), r.routing.as_ref(), profile.kv_names());
            let got = reference
                .oracle()
                .run_emulated(&q, &emulated)
                .with_context(|| {
                    format!("{model_name} {prompt_kind} profile {profile} prompt {pi}")
                })?;
            ensure!(
                got.seq == r.seq,
                "{model_name} {prompt_kind} profile {profile} prompt {pi}: emulated run was not \
                 fed the reference's tokens"
            );
            ensure!(
                got.positions == r.positions,
                "{model_name} {prompt_kind} profile {profile} prompt {pi}: emulated run scored \
                 positions {:?} instead of reference {:?}",
                got.positions,
                r.positions
            );
            let (sf, sp, sd) = score_phases(
                r,
                &got,
                b_first.near_tie,
                b_prefill.near_tie,
                b_decode.near_tie,
            )
            .with_context(|| {
                format!("score {model_name} {prompt_kind} profile {profile} prompt {pi}")
            })?;
            m_first.merge(&sf);
            m_prefill.merge(&sp);
            m_decode.merge(&sd);

            if let Some(ref_routing) = &r.routing {
                ensure!(
                    ref_routing.n_expert > 0,
                    "{model_name}: routing reported 0 experts"
                );
                let near_route = b_decode.route_near_tie_share / ref_routing.n_expert as f64;
                let rs = score_routing(r, &got, near_route)
                    .map_err(|e| anyhow!("{model_name} {prompt_kind} {profile} routing: {e}"))?
                    .ok_or_else(|| {
                        anyhow!(
                            "{model_name} {prompt_kind} {profile}: emulated run dropped routing"
                        )
                    })?;
                match &mut m_routing {
                    Some(acc) => acc.merge(&rs),
                    slot => *slot = Some(rs),
                }
            }
        }
        Ok(ProfileScores {
            first: m_first,
            prefill: m_prefill,
            decode: m_decode,
            routing: m_routing,
        })
    }

    /// The report row of one phase's merged `score`; `routing` lands on the decode row only.
    fn offset_entry(
        &self,
        profile: DataTypeProfile,
        phase: OffsetPhase,
        score: &RunScore,
        routing: Option<&RouteScore>,
    ) -> OffsetEntry {
        let bud = budget(profile, phase);
        let (route_flips, route_scored, route_near_tie_share) = if phase == OffsetPhase::Decode {
            match routing {
                Some(rs) => (
                    Some(rs.misses.len()),
                    Some(rs.scored),
                    Some(normalize_zero(bud.route_near_tie_share)),
                ),
                None => (None, None, None),
            }
        } else {
            (None, None, None)
        };
        OffsetEntry {
            model: self.model_name.to_string(),
            prompt: self.prompt_kind,
            profile,
            phase,
            positions: score.positions,
            kl_max: normalize_zero(score.kl.worst.value),
            kl_mean: normalize_zero(score.kl.mean()),
            top1_agree: score.top1_scored - score.top1_misses.len(),
            top1_scored: score.top1_scored,
            near_tie_margin: normalize_zero(bud.near_tie),
            widest_miss: normalize_zero(score.widest_miss),
            route_flips,
            route_scored,
            route_near_tie_share,
        }
    }
}

/// Log the values of one measured entry.
fn log_entry(entry: &OffsetEntry, log: Log) {
    let &OffsetEntry {
        model: ref model_name,
        prompt: prompt_kind,
        profile,
        phase,
        ..
    } = entry;
    log(Event::Values(&format!(
        "offset {model_name} {prompt_kind} {profile} {phase}: \
         pos={} kl_max={:.4e} kl_mean={:.4e} top1={}/{} (near_tie={:.2}, widest_miss={:.3}){}\n",
        entry.positions,
        entry.kl_max,
        entry.kl_mean,
        entry.top1_agree,
        entry.top1_scored,
        entry.near_tie_margin,
        entry.widest_miss,
        match (entry.route_flips, entry.route_scored) {
            (Some(f), Some(s)) => format!(" route_flips={f}/{s}"),
            _ => String::new(),
        },
    )));
}

/// Measure every [`DataTypeProfile`] on one `(model_name, prompt_kind, case)` against its f32 CPU
/// reference, using `cache` when provided.
pub fn measure_case(
    model_name: &str,
    prompt_kind: OffsetPrompt,
    case: &Case,
    cache: Option<&RefCache>,
    log: Log,
) -> Result<(ModelInput, Vec<OffsetEntry>)> {
    let reference = timed_reference(model_name, prompt_kind, case, cache, &mut *log)?;
    let expected = prompt_kind.expected_phases(case.batched_prefill);
    let mut entries = Vec::with_capacity(DataTypeProfile::ALL.len() * expected.len());
    let measurement = CaseMeasurement {
        model_name,
        prompt_kind,
        reference,
    };
    for profile in DataTypeProfile::ALL {
        let t_prof = std::time::Instant::now();
        let scores = measurement.profile_scores(profile)?;

        let phase_scores = [
            (OffsetPhase::First, &scores.first),
            (OffsetPhase::Prefill, &scores.prefill),
            (OffsetPhase::Decode, &scores.decode),
        ];
        for (phase, score) in phase_scores {
            let present = score.positions > 0;
            let want = expected.contains(&phase);
            ensure!(
                present == want,
                "{model_name} {prompt_kind} {profile} {phase}: expected positions={want}, got {}",
                score.positions
            );
            if !present {
                continue;
            }
            let entry = measurement.offset_entry(profile, phase, score, scores.routing.as_ref());
            log_entry(&entry, &mut *log);
            entries.push(entry);
        }
        log(Event::Time {
            key: model_name,
            what: profile.name(),
            seconds: t_prof.elapsed().as_secs_f64(),
        });
    }
    let model_input = ModelInput::of(model_name, vec![prompt_kind], case);
    Ok((model_input, entries))
}

/// Measure all `(model_name, prompt_kind, case)` triples and assemble a deterministically sorted
/// [`OffsetReport`]. A model appearing under both [`OffsetPrompt::Short`] and
/// [`OffsetPrompt::Deep16k`] is merged into one [`ModelInput`] entry after verifying its
/// [`FileIdentity`](crate::tolerance::gate::FileIdentity) matches across both cases.
pub fn build_report(
    cases: &[(&str, OffsetPrompt, &Case)],
    cache: Option<&RefCache>,
    log: Log,
) -> Result<OffsetReport> {
    ensure!(
        !cases.is_empty(),
        "offset report requires at least one case"
    );
    let mut models: BTreeMap<String, ModelInput> = BTreeMap::new();
    let mut entries: Vec<OffsetEntry> = Vec::new();
    for &(name, prompt_kind, case) in cases {
        let (mi, mut rows) = measure_case(name, prompt_kind, case, cache, &mut *log)?;
        match models.get_mut(&mi.name) {
            Some(existing) => {
                ensure!(
                    !existing.prompts.contains(&prompt_kind),
                    "duplicate ({}, {prompt_kind}) case",
                    mi.name
                );
                ensure!(
                    (
                        existing.batched_prefill,
                        &existing.architecture,
                        &existing.model_name,
                        existing.quantized,
                        existing.tensors,
                        existing.tensor_bytes,
                    ) == (
                        mi.batched_prefill,
                        &mi.architecture,
                        &mi.model_name,
                        mi.quantized,
                        mi.tensors,
                        mi.tensor_bytes,
                    ),
                    "model `{}` file identity differed between prompt suites",
                    mi.name
                );
                existing.prompts.push(prompt_kind);
                existing.prompts.sort();
            }
            None => {
                models.insert(mi.name.clone(), mi);
            }
        }
        entries.append(&mut rows);
    }
    entries.sort_by(|a, b| a.sort_key().cmp(&b.sort_key()));
    Ok(OffsetReport {
        inputs: live_inputs(models.into_values().collect()),
        entries,
    })
}
