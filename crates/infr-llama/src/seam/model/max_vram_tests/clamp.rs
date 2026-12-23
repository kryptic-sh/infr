//! The clamped default context against what the session really commits.

use super::harness::{
    in_use, kv_heap_usage, load, qwen35_08b, qwen3_06b, reader, retry_if_moved, slot, sweep,
    MayRetry, MIB, RESIDUAL_SLACK, ROOM_MARGIN, ROOM_STEP,
};
use crate::seam::{kv_bytes_estimate_fmt, kv_recurrent_alloc_bytes, KvAlign, MIN_SESSION_CTX};

/// What one clamped run allocated and committed for its KV cache.
struct ClampedRun {
    /// The room above what was in use that the limit left, in MiB.
    room_mib: u64,
    /// The context the slot was allocated for.
    slot_ctx: usize,
    /// The bytes the slot's KV buffers hold, and how many buffers.
    allocated: u64,
    buffers: u64,
    /// The same buffers each priced at what the backend says the device commits for it
    /// (`Backend::kv_alloc_cost`), as the estimate prices them.
    priced: u64,
    /// The recurrent-state snapshot's bytes: in the estimate, allocated only on first use.
    snapshot: u64,
    estimate: u64,
    /// What the KV allocation committed in this process: the growth of the heap usage the
    /// driver reports for it (`SeamKv::heaps_after_kv` less `heaps_before_kv`), not the
    /// fall of the device's free memory, which on a unified-memory device is system-wide and
    /// moves with other processes. `None` on a device that reports no usage.
    committed: Option<u64>,
}

/// Why a clamped run did not run.
enum RunErr {
    /// The session refused to open because no usable cache fits the room.
    NoUsableCache(String),
    /// Anything else.
    Other(String),
}

impl MayRetry for RunErr {
    fn may_retry(&self) -> bool {
        true
    }
}

impl std::fmt::Display for RunErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunErr::NoUsableCache(m) | RunErr::Other(m) => f.write_str(m),
        }
    }
}

/// Open the default (auto-sized) session of the model at `path` with the device limited to
/// `room_mib` above the bytes in use as [`in_use`] reads them just before, check that the
/// context was clamped below the
/// trained window, generate a few tokens, and report what the slot allocated — or why the
/// session refused to open or the generation failed. Run again when it failed while the
/// device's memory in use moved ([`retry_if_moved`]).
fn clamped_run(path: &std::path::Path, room_mib: u64) -> Result<ClampedRun, RunErr> {
    retry_if_moved(format!("{room_mib} MiB of room"), || {
        clamped_run_once(path, room_mib)
    })
}

/// One [`clamped_run`].
fn clamped_run_once(path: &std::path::Path, room_mib: u64) -> Result<ClampedRun, RunErr> {
    let used = in_use().expect("a backend opened for the sweep");
    let model = load(path, used + room_mib * MIB, None);
    let mut sess = model.vulkan_session_default().map_err(|e| {
        let msg = format!("{room_mib} MiB of room: the default session did not open: {e}");
        // The refuse rung's own wording (`SeamModel::clamp_default_ctx`): the one open failure
        // that means the room is too small rather than that something else broke.
        if e.to_string().contains("no usable KV cache fits") {
            RunErr::NoUsableCache(msg)
        } else {
            RunErr::Other(msg)
        }
    })?;
    let opened_ctx = sess.max_ctx;
    assert!(
        opened_ctx < model.cfg.n_ctx_train,
        "{room_mib} MiB of room: the default context {opened_ctx} was not clamped below the \
         trained {}",
        model.cfg.n_ctx_train
    );
    if let Err(e) =
        model.generate_vulkan_session(&mut sess, "The capital of France is", 4, None, |_| {})
    {
        eprintln!("{room_mib} MiB of room: ctx {opened_ctx}, the run failed: {e}");
        return Err(RunErr::Other(format!("{room_mib} MiB of room: {e}")));
    }
    let (_, kv) = slot(&sess);
    let sizes: Vec<u64> = kv
        .kbufs
        .iter()
        .chain(&kv.vbufs)
        .chain(kv.cbufs.iter().flatten())
        .map(|b| b.len_bytes() as u64)
        .collect();
    let align = KvAlign::of(&sess.be);
    let rounded = |b: usize| align.commit.committed(b as u64);
    let snapshot: u64 = (0..model.cfg.n_layer)
        .filter_map(|l| kv_recurrent_alloc_bytes(&model.cfg, l))
        .map(|(k, v)| rounded(k) + rounded(v))
        .sum();
    let estimate = kv_bytes_estimate_fmt(
        &model.cfg, kv.max_ctx, kv.kv_ring, kv.ubatch, align, kv.k_fmt, kv.v_fmt,
    );
    let run = ClampedRun {
        room_mib,
        slot_ctx: kv.max_ctx,
        allocated: sizes.iter().sum(),
        buffers: sizes.len() as u64,
        priced: sizes.iter().map(|&b| rounded(b as usize)).sum(),
        snapshot,
        estimate,
        committed: kv_heap_usage(kv, sess.vram().uma),
    };
    eprintln!(
        "{room_mib} MiB of room: ctx {opened_ctx} -> {} ({:?}/{:?}), {} KV buffers holding {} \
         (priced {}) + snapshot {snapshot}, estimate {}, committed {}; {} device memory \
         allocations live of {}",
        run.slot_ctx,
        kv.k_fmt,
        kv.v_fmt,
        run.buffers,
        run.allocated,
        run.priced,
        run.estimate,
        match run.committed {
            Some(c) => format!(
                "{c} ({:+} against the buffers, {:+} against their price)",
                c as i64 - run.allocated as i64,
                c as i64 - run.priced as i64
            ),
            None => "unmeasured (no heap usage reported)".to_string(),
        },
        sess.be.device_memory_allocations(),
        sess.be.max_device_memory_allocations(),
    );
    Ok(run)
}

/// The smallest room, from `start` MiB up in [`ROOM_STEP`]s and below `hi`, where the model at
/// `path` runs with a clamped context, with the run that proved it: below it the session
/// refuses to open for want of a usable cache, and a run never keeps less than
/// [`MIN_SESSION_CTX`] (which `clamped_default_ctx_allocates_its_estimate` asserts). The run is
/// returned so that no caller has to run the room again: it sits near where the session is
/// refused, where a rise of the device's memory in use within a run refuses it. Any other
/// failure on the way up is a failure, not a room to step past. Probed rather than computed:
/// where the refusal falls moves with what the device reports in use while the test runs.
fn usable_room(path: &std::path::Path, start: u64, hi: u64) -> (u64, ClampedRun) {
    let mut room = start;
    while room < hi {
        match clamped_run(path, room) {
            Ok(run) => return (room, run),
            Err(RunErr::NoUsableCache(_)) => {}
            Err(e @ RunErr::Other(_)) => panic!("{e}"),
        }
        room += ROOM_STEP;
    }
    panic!("no room from {start} to {hi} MiB gives a usable clamped context");
}

/// Every clamped run both clamped-context tests check: Qwen3-0.6B (attention only) and
/// Qwen3.5-0.8B (recurrent layers beside attention, so a snapshot in the estimate), each over
/// seeded rooms from its [`usable_room`] up. The probe's own run is the tightest result, and
/// the seeded draw starts [`ROOM_MARGIN`] above that room, so the probe's run is the only one
/// between the two. Qwen3-0.6B's loosest room is past the rooms where its KV buffers, when
/// they were sub-allocated from shared blocks, outgrew the room and the guard refused one.
/// `None` when no backend opens.
fn clamped_sweeps() -> Option<Vec<Result<ClampedRun, RunErr>>> {
    reader()?;
    let mut runs = Vec::new();
    for (name, path, start, hi, seed) in [
        ("Qwen3-0.6B", qwen3_06b(), 1150, 2600, 0x5134),
        ("Qwen3.5-0.8B", qwen35_08b(), 1350, 3200, 0x5135),
    ] {
        let Some(path) = path else {
            eprintln!("skip: {name} is not in the HF cache");
            continue;
        };
        let (lo, tightest) = usable_room(&path, start, hi);
        assert!(
            lo + ROOM_MARGIN < hi,
            "{name}: the probed room {lo} MiB leaves no room below {hi} MiB for the sweep"
        );
        runs.push(Ok(tightest));
        runs.extend(
            sweep(lo + ROOM_MARGIN, hi, seed)
                .into_iter()
                .map(|room| clamped_run(&path, room)),
        );
    }
    Some(runs)
}

/// A default context clamped to a limited device loads, generates, keeps a usable context and
/// allocates exactly the KV bytes the fit priced it at, each buffer at what the backend's
/// `kv_alloc_cost` says it commits (plan 13 S2's estimate, whose clamp could only be checked
/// as arithmetic on a device the cached models fit whole).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn clamped_default_ctx_allocates_its_estimate() {
    for run in clamped_sweeps().unwrap_or_default() {
        let run = run.unwrap_or_else(|e| panic!("{e}"));
        assert!(
            run.slot_ctx >= MIN_SESSION_CTX,
            "{} MiB of room: a clamped context of {} tokens",
            run.room_mib,
            run.slot_ctx
        );
        assert_eq!(
            run.priced + run.snapshot,
            run.estimate,
            "{} MiB of room: the clamped slot's KV bytes against the estimate it was fitted with",
            run.room_mib
        );
    }
}

/// A clamped run's KV allocation commits no more in this process than its buffers' price
/// (each buffer at what `Backend::kv_alloc_cost` says it commits, as the estimate prices it)
/// plus [`RESIDUAL_SLACK`] each, at any room: KV buffers are dedicated allocations, each
/// opening only its own memory, so the fit's price is the whole commitment. A buffer that
/// opened more (a shared block, once every buffer below the backend's dedicated threshold
/// did, for every Qwen3.5-0.8B run and every Qwen3-0.6B room here) would commit what neither
/// the fit nor the guard prices.
///
/// The commitment is the growth of the process's own heap usage over the allocation
/// ([`kv_heap_usage`]), which another process cannot move. The device's free memory is not
/// used: on a unified-memory device that figure is system-wide and moves with other
/// processes. Skips the check, saying so, on a device that reports no heap usage, where the
/// commitment cannot be measured.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn clamped_kv_commits_no_more_than_its_buffers_price() {
    let mut failed = Vec::new();
    for run in clamped_sweeps().unwrap_or_default() {
        let run = match run {
            Ok(run) => run,
            Err(e) => {
                failed.push(e.to_string());
                continue;
            }
        };
        let Some(committed) = run.committed else {
            eprintln!(
                "skip: {} MiB of room: no heap usage reported, so the KV commitment is \
                 unmeasured",
                run.room_mib
            );
            continue;
        };
        let bound = run.priced + RESIDUAL_SLACK * run.buffers;
        if committed > bound {
            failed.push(format!(
                "{} MiB of room: the KV allocation committed {committed} bytes for {} in {} \
                 buffers priced {}, {} past the bound",
                run.room_mib,
                run.allocated,
                run.buffers,
                run.priced,
                committed - bound
            ));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
