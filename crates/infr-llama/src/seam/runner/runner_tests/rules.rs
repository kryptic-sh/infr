//! The runner's small rules on their own: how a step ended, the sampler's slots, what a turn
//! records, the token range and the gated plan.
use super::{Config, resident_after_gen, seed_step_uniform, validate_token_ids};

/// **An empty constrained step ends the generation as what it was.** A legal end is a stop;
/// a grammar with nowhere to go is `grammar_stuck` and not a stop; a spent budget is
/// neither, so the server reads it as `length`.
#[test]
fn an_empty_constrained_step_reports_its_own_outcome() {
    use crate::grammar::StepEnd;
    assert_eq!(super::empty_step_outcome(StepEnd::Complete), (true, false));
    assert_eq!(super::empty_step_outcome(StepEnd::Stuck), (false, true));
    assert_eq!(super::empty_step_outcome(StepEnd::NoBudget), (false, false));
}

/// A model with an attention temperature emits `Op::AttnTemp` in its position-0 record-once
/// replay plan (`replay_only == true`), so dynamic-position backends replay it across the floor
/// and backends without a dynamic kernel refuse it at compile time; static batches wholly below
/// the floor still omit the op.
#[test]
fn a_temperature_emits_in_the_replay_plan_from_position_zero() {
    let q = infr_core::tensor::TensorId(0);
    let plain = Config::default();
    assert!(super::attn_temp_op(&plain, q, 64, 0, 1, false).is_none());
    assert!(super::attn_temp_op(&plain, q, 64, 0, 1, true).is_none());
    let temp = Config {
        attn_temp_scale: 0.1,
        attn_temp_floor_scale: 8192,
        ..Config::default()
    };
    assert!(super::attn_temp_op(&temp, q, 64, 0, 1, false).is_none());
    assert!(super::attn_temp_op(&temp, q, 64, 0, 1, true).is_some());
    assert!(super::attn_temp_op(&temp, q, 64, 8192, 1, false).is_some());

    assert!(super::attn_temp_scalar(&plain, 8192, 1, false).is_none());
    assert!(super::attn_temp_scalar(&temp, 8191, 1, false).is_none());
    assert!(super::attn_temp_scalar(&temp, 8192, 1, true).is_none());
    assert!(super::attn_temp_scalar(&temp, 8192, 2, false).is_none());
    let expected = (f64::from(infr_core::math::ln(2.0)) * f64::from(0.1f32) + 1.0) as f32;
    assert_eq!(
        super::attn_temp_scalar(&temp, 8192, 1, false),
        Some(expected)
    );
}

/// The runner cannot tell whether the backend replays its plan (sampler reads slot `pos & 63`) or
/// walks it statically (slot 0) — Metal decides that per graph, and may walk a plan built for
/// replay statically. Each step's draw must reach both, or a temperature > 0 decode samples with a
/// stale or zero uniform.
#[test]
fn a_step_uniform_reaches_both_sampler_slots() {
    let mut ring = [0f32; 64];
    for pos in [1usize, 5, 63, 64, 70, 130] {
        let u = 0.25 + pos as f32 / 1000.0;
        seed_step_uniform(&mut ring, pos, u);
        assert_eq!(ring[pos & 63], u, "replayed sampler's slot at pos {pos}");
        assert_eq!(ring[0], u, "static sampler's slot at pos {pos}");
    }
}

// ── resident_after_gen: which tokens' KV rows are recorded as materialized ────────────────
//
// The runner tracks `last_written` = the highest position whose KV row was actually written
// by a kept token. These tests pin the slicing decision for the scenarios the audit flagged.

#[test]
fn resident_max_new_zero_excludes_unfed_frontier() {
    // max_new == 0: every prompt token is fed EXCEPT the frontier (pos = plen-1), whose KV row is
    // never written (the loop breaks before feeding it). cur == prompt; the last written position
    // is plen-2. Must record prompt[..plen-1], NOT the full prompt, which would corrupt the next
    // session-cache-warming turn.
    let prompt = [10u32, 11, 12, 13];
    let plen = prompt.len();
    let cached = resident_after_gen(&prompt, Some(plen - 2));
    assert_eq!(cached, &prompt[..plen - 1]);
}

#[test]
fn resident_single_token_prompt_max_new_zero_is_empty() {
    // A 1-token prompt with max_new == 0: the sole token is the un-fed frontier, nothing is
    // written this call. `last_written` is None → empty (prompt[..0]).
    let prompt = [42u32];
    assert!(resident_after_gen(&prompt, None).is_empty());
}

#[test]
fn resident_normal_gen_excludes_last_sampled() {
    // A normal decode: the last sampled token is pushed to `out` but never fed, so cur == prompt ++
    // out[..out.len()-1] and last_written == cur.len()-1. Result must equal `prompt ++
    // out[..out.len()-1]`.
    let prompt = [1u32, 2, 3];
    let out = [4u32, 5, 6]; // 6 is the final sampled token, never fed back
    let mut cur = prompt.to_vec();
    cur.extend_from_slice(&out[..out.len() - 1]);
    let last = cur.len() - 1;
    let cached = resident_after_gen(&cur, Some(last));
    let mut expect = prompt.to_vec();
    expect.extend_from_slice(&out[..out.len() - 1]);
    assert_eq!(cached, expect);
}

#[test]
fn resident_constrained_break_excludes_unfed_forced() {
    // A grammar-forced span emitted several tokens at the frontier then broke; none were fed
    // (their KV rows don't exist). cur == prompt ++ prev_fed ++ forced, but last_written
    // points at the frontier (the last fed token), so the forced tokens are excluded.
    let prompt = [1u32, 2];
    let prev_fed = [7u32]; // an earlier accepted+fed generated token
    let forced = [20u32, 21, 22]; // pushed to cur+out at the frontier, then break — never fed
    let mut cur = prompt.to_vec();
    cur.extend_from_slice(&prev_fed);
    let last = cur.len() - 1; // frontier = last fed token's position
    cur.extend_from_slice(&forced);
    let cached = resident_after_gen(&cur, Some(last));
    let mut expect = prompt.to_vec();
    expect.extend_from_slice(&prev_fed);
    assert_eq!(cached, expect);
}

#[test]
fn resident_clamps_to_cur_len() {
    // Defensive: an over-large `last_written` never slices past `cur`.
    assert_eq!(resident_after_gen(&[1, 2, 3], Some(99)), vec![1, 2, 3]);
}

// ── validate_token_ids: OOB embedding-table slicing → clean error, not a panic ────────────

#[test]
fn validate_token_ids_accepts_in_range() {
    assert!(validate_token_ids(&[0, 1, 2, 99], 100).is_ok());
    assert!(validate_token_ids(&[], 100).is_ok());
}

#[test]
fn validate_token_ids_rejects_out_of_vocab() {
    let err = validate_token_ids(&[0, 1, 100], 100).unwrap_err();
    assert!(err.to_string().contains("out of range"));
}

#[test]
fn validate_token_ids_rejects_far_out_of_vocab() {
    assert!(validate_token_ids(&[u32::MAX], 100).is_err());
}

/// `GatedPlan` must acquire `StepGate` before dropping its inner plan on normal drop, on
/// early `?` inside a per-step `GatePass` scope, and on panic unwind — without ever
/// double-acquiring the non-reentrant ticket lock.
#[test]
fn gated_plan_drops_under_step_gate_on_normal_error_and_unwind() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    struct CheckGateOnDrop {
        gate: Arc<crate::sampling::StepGate>,
        saw_held: Arc<AtomicBool>,
    }
    impl Drop for CheckGateOnDrop {
        fn drop(&mut self) {
            self.saw_held.store(self.gate.is_held(), Ordering::SeqCst);
        }
    }

    let gate = Arc::new(crate::sampling::StepGate::new());
    let req = crate::sampling::RequestCtx::with_gate(
        crate::sampling::RequestSampling::default(),
        Arc::clone(&gate),
    );

    // 1. None inner: dropping does not touch the gate at all.
    let tickets_before = gate.tickets_issued();
    {
        let _empty: super::GatedPlan<'_, CheckGateOnDrop> = super::GatedPlan::new(Some(&req), None);
    }
    assert_eq!(gate.tickets_issued(), tickets_before);
    assert!(!gate.is_held());

    // 2. Normal drop acquires gate, drops inner while held, then releases gate.
    let saw_held = Arc::new(AtomicBool::new(false));
    {
        let _plan = super::GatedPlan::new(
            Some(&req),
            Some(CheckGateOnDrop {
                gate: Arc::clone(&gate),
                saw_held: Arc::clone(&saw_held),
            }),
        );
        assert!(
            !gate.is_held(),
            "gate must not be held merely by holding GatedPlan"
        );
    }
    assert!(
        saw_held.load(Ordering::SeqCst),
        "normal drop must hold StepGate"
    );
    assert!(!gate.is_held(), "StepGate must be released after drop");

    // 3. Early `?` inside a decode-step scope holding `_gp`: `_gp` drops first, then
    //    `GatedPlan` acquires the gate cleanly (no deadlock!) and drops inner under it.
    let saw_held = Arc::new(AtomicBool::new(false));
    let early_err = || -> anyhow::Result<()> {
        let _plan = super::GatedPlan::new(
            Some(&req),
            Some(CheckGateOnDrop {
                gate: Arc::clone(&gate),
                saw_held: Arc::clone(&saw_held),
            }),
        );
        {
            let _gp = req.gate_pass();
            assert!(gate.is_held());
            Err::<(), _>(anyhow::anyhow!("injected mid-step error"))?;
        }
        Ok(())
    };
    assert!(early_err().is_err());
    assert!(
        saw_held.load(Ordering::SeqCst),
        "early-? teardown must hold StepGate"
    );
    assert!(!gate.is_held());

    // 4. Panic unwind inside a decode-step scope holding `_gp`: `_gp` drops first during
    //    unwind, then `GatedPlan` acquires the gate cleanly (no deadlock!) and drops inner.
    let saw_held = Arc::new(AtomicBool::new(false));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _plan = super::GatedPlan::new(
            Some(&req),
            Some(CheckGateOnDrop {
                gate: Arc::clone(&gate),
                saw_held: Arc::clone(&saw_held),
            }),
        );
        {
            let _gp = req.gate_pass();
            assert!(gate.is_held());
            panic!("injected mid-step panic");
        }
    }));
    assert!(unwound.is_err());
    assert!(
        saw_held.load(Ordering::SeqCst),
        "panic-unwind teardown must hold StepGate"
    );
    assert!(!gate.is_held());
}
