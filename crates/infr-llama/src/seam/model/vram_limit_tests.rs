//! Memory pressure on a device with room to spare: `kernels.vulkan.vram_limit` caps what the Vulkan
//! backend reports, so the context fit, the KV format rungs and the allocation guard decide against
//! a small device while the run itself uses a real GPU and a real model. Each test runs on the
//! device the test environment names (`INFR_DEV`), skips without a GPU or without its model in the
//! HF cache, and is ignored by default like every other model-gated GPU test.
//!
//! A limit is set as the memory already in use on the device plus the room a test wants, so what
//! other processes hold does not change what a test means.

// The settled reading of the device's memory in use, which the integration tests take too.
#[cfg(test)]
#[path = "../../../tests/support/vram_settle.rs"]
mod vram_settle;

// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its per-run notices as test output.
#[cfg(test)]
pub(super) mod tests {
    use std::sync::Arc;

    use infr_core::backend::Backend;
    use infr_core::{DType, SizeSpec};
    use infr_gguf::Gguf;

    use super::super::{open_backend, DenseVulkanSession, SeamModel};
    use super::vram_settle::settled_use;
    use crate::seam::{
        dense_act_reserve_at, extra_slot_logits_rows, kv_bytes_estimate_fmt,
        kv_recurrent_alloc_bytes, kv_spill_reserve, kv_spill_split, KvAlign, SeamKv,
        MIN_SESSION_CTX,
    };
    use crate::EngineConfig;
    use infr_testkit::settle::SETTLE_SLACK;

    const MIB: u64 = 1 << 20;

    /// What the device's free memory may drop per KV buffer beyond the buffer's price
    /// (`Backend::kv_alloc_cost`): the residual measured on the integrated GPU, about 6 KB a
    /// buffer, which nothing prices (docs/backlog.md B13), with room to spare. The spill-reserve
    /// tests, which read the device's free memory, hold each buffer to it.
    /// [`clamped_kv_commits_no_more_than_its_buffers_price`] reads heap usage, which does not
    /// include that residual, and uses it only as a margin on its bound; a buffer placed in a
    /// shared block would open a whole block instead.
    const RESIDUAL_SLACK: u64 = 16 * 1024;

    /// The room the B12 tests leave Qwen3-0.6B: its trained window fits in neither cache format
    /// beside its weights there, and part of it fits in each. A test run at it skips on a device
    /// without that much free ([`reader_with_room`]).
    const B12_ROOM: u64 = 1880 * MIB;

    /// Rooms drawn per sweep between its tightest and loosest, besides those two.
    const SEEDED_ROOMS: u64 = 3;

    /// How far [`usable_room`] raises a room the session refused.
    const ROOM_STEP: u64 = 32;

    /// How far above [`usable_room`]'s room the rest of a sweep starts. Every run reads the
    /// device's memory in use afresh and sets its limit from that, so nothing carries over from the
    /// probe; a run is refused when the system-wide reading rises within it, between that reading
    /// and the session's fit. The probed room is the worst place for that, since it sits near where
    /// the session is refused, and a run here has slack against the movement a quiet machine shows.
    /// Movement past it is covered by [`retry_if_moved`], not by this margin.
    const ROOM_MARGIN: u64 = ROOM_STEP;

    /// The test environment's configuration (the device it names and the GPU knobs every GPU test
    /// honours) with the device memory capped at `limit` bytes and, when given, an explicit context.
    pub(in crate::seam::model) fn limited_cfg(limit: u64, ctx: Option<usize>) -> Arc<EngineConfig> {
        limited_cfg_with(limit, ctx, |_| {})
    }

    /// [`limited_cfg`] with `edit` applied last.
    pub(in crate::seam::model) fn limited_cfg_with(
        limit: u64,
        ctx: Option<usize>,
        edit: impl FnOnce(&mut EngineConfig),
    ) -> Arc<EngineConfig> {
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.vulkan.vram_limit = Some(SizeSpec::Bytes(limit));
        cfg.device.ctx = ctx.map(|c| SizeSpec::Bytes(c as u64));
        edit(&mut cfg);
        Arc::new(cfg)
    }

    /// The model at `path` loaded under [`limited_cfg`].
    fn load(path: &std::path::Path, limit: u64, ctx: Option<usize>) -> SeamModel {
        SeamModel::load_with(path, None, limited_cfg(limit, ctx)).expect("model load")
    }

    /// The backend this test process reads the device's memory in use with, or `None` (with the
    /// skip line printed) when no backend opens on the test environment's device. Opened once and
    /// never dropped, so every reading and every session counts it alike, and no reader's own
    /// release lands in a later reading.
    pub(in crate::seam::model) fn reader() -> Option<&'static infr_vulkan::VulkanBackend> {
        static READER: std::sync::OnceLock<Option<infr_vulkan::VulkanBackend>> =
            std::sync::OnceLock::new();
        READER
            .get_or_init(|| {
                // Never dropped, so its disk pipeline cache would exit with the crash tripwire
                // armed and the next process would discard the shared blob.
                let cfg = limited_cfg_with(u64::MAX, None, |c| {
                    c.kernels.vulkan.pipeline_cache_disk = false;
                });
                infr_testkit::gpu_or_skip_noted(open_backend(None, cfg))
            })
            .as_ref()
    }

    /// [`settled_use`] on the process's [`reader`], or `None` (with the skip line printed) when no
    /// backend opens on the test environment's device. Every session a test opens is preceded by
    /// one, so what the session before it freed has landed.
    pub(in crate::seam::model) fn in_use() -> Option<u64> {
        Some(settled_use(reader()?))
    }

    /// `Err`, naming the device and what it has free, when the device has no more than `room`
    /// bytes free above the memory in use, read once settled. A limit is the memory in use plus a
    /// room, and a limit at or past the device's own total caps nothing (`VramInfo::capped`), so
    /// a test there would run at the device's smaller room, not at the one it says.
    fn device_holds(reader: &infr_vulkan::VulkanBackend, room: u64) -> Result<(), String> {
        settled_use(reader);
        let free = reader.driver_vram().available;
        if room < free {
            return Ok(());
        }
        Err(format!(
            "{} MiB of room above what is in use: {} has {} MiB free, so a limit there caps \
             nothing",
            room / MIB,
            reader.capabilities().name,
            free / MIB
        ))
    }

    /// [`reader`], or `None`, with a `skip:` line, when no backend opens or when the device does
    /// not hold `room` above what is in use ([`device_holds`]).
    fn reader_with_room(room: u64) -> Option<&'static infr_vulkan::VulkanBackend> {
        let reader = reader()?;
        match device_holds(reader, room) {
            Ok(()) => Some(reader),
            Err(why) => {
                eprintln!("skip: {why}");
                None
            }
        }
    }

    /// How far the device's memory in use may move across a failed run before
    /// [`retry_if_moved`] runs it again. A test's limit is the memory in use plus its room, so
    /// memory another process takes after the reading comes out of the room; the tightest rooms
    /// here sit within a few MiB of where a session is refused, by construction
    /// ([`usable_room`] stops at the first room that runs). Observed on the RX 7900 XTX on
    /// 2026-11-25 with the desktop in use: the readings move in 4 MiB steps, and one such step
    /// across a run at the tightest Qwen3-0.6B room turned its 1080-token q8_0 window into a
    /// refusal; consecutive settled readings that did not step differed by under 100 KB.
    const IN_USE_MOVED: u64 = MIB;

    /// What marks a failure as a wrong result ([`wrong`]), which [`retry_if_moved`] never runs
    /// again.
    const WRONG_RESULT: &str = "wrong result: ";

    /// A failure no movement of the device's memory can explain — a logit or a token that differs
    /// from the reference — marked so [`retry_if_moved`] reports it on the first run.
    fn wrong(msg: impl std::fmt::Display) -> String {
        format!("{WRONG_RESULT}{msg}")
    }

    /// Whether a failed run may be run again when the device's memory moved across it: a session
    /// that did not open or an allocation that was refused may be the movement's doing; a wrong
    /// result ([`wrong`]) never is.
    trait MayRetry {
        fn may_retry(&self) -> bool;
    }

    impl MayRetry for String {
        fn may_retry(&self) -> bool {
            !self.starts_with(WRONG_RESULT)
        }
    }

    impl MayRetry for Vec<String> {
        fn may_retry(&self) -> bool {
            self.iter().all(MayRetry::may_retry)
        }
    }

    /// Run `run`, which opens a session on a limited device, between two [`in_use`] readings, and
    /// once more when it failed while the reading moved by more than [`IN_USE_MOVED`] across it,
    /// saying so; the second result is the one returned. A failure on a device that did not move,
    /// a wrong result ([`MayRetry`]), or a second failure, is returned as it is.
    fn retry_if_moved<T, E: MayRetry>(
        what: impl std::fmt::Display,
        run: impl FnMut() -> Result<T, E>,
    ) -> Result<T, E> {
        retry_if_moved_with(
            || in_use().expect("a backend opened for the test"),
            what,
            run,
        )
    }

    /// [`retry_if_moved`] with the device's memory in use read by `reading`.
    fn retry_if_moved_with<T, E: MayRetry>(
        mut reading: impl FnMut() -> u64,
        what: impl std::fmt::Display,
        mut run: impl FnMut() -> Result<T, E>,
    ) -> Result<T, E> {
        let before = reading();
        let first = run();
        match &first {
            Ok(_) => return first,
            Err(e) if !e.may_retry() => return first,
            Err(_) => {}
        }
        let moved = reading().abs_diff(before);
        if moved <= IN_USE_MOVED {
            return first;
        }
        eprintln!(
            "re-run: {what}: the device's memory in use moved {moved} bytes across a failed run, \
             so it runs once more"
        );
        run()
    }

    /// `Ok` when `holds`, else `Err` with `msg`: an assertion a [`retry_if_moved`] run reports
    /// instead of panicking, so that a run the device's movement failed can run again.
    fn ensure(holds: bool, msg: impl FnOnce() -> String) -> Result<(), String> {
        if holds {
            Ok(())
        } else {
            Err(msg())
        }
    }

    pub(in crate::seam::model) fn qwen3_06b() -> Option<std::path::PathBuf> {
        crate::util::test_qwen3_06b()
    }

    fn qwen35_08b() -> Option<std::path::PathBuf> {
        crate::util::test_hub_gguf("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf")
    }

    /// Qwen3-30B-A3B Q4_K_M, the expert-heavy MoE the paged-default-context tests use: 16.35 GiB
    /// of stacked expert banks and 0.93 GiB of always-resident weights. Deliberately outside the CI
    /// golden set (it is far too big for a runner to download), so it stays optional under
    /// `INFR_TEST_REQUIRE_MODELS`: a test using it self-skips where the model is not cached, and
    /// runs wherever it is.
    fn qwen3_30b() -> Option<std::path::PathBuf> {
        crate::util::test_hub_gguf_optional(
            "unsloth/Qwen3-30B-A3B-GGUF",
            "Qwen3-30B-A3B-Q4_K_M.gguf",
        )
    }

    /// Qwen3-8B Q6_K, the dense model B-VRAM-LIMIT-REFUSES-STREAM refused at a 3 GiB limit: 6.28
    /// GiB as loaded, larger than the limit. Deliberately outside the CI golden set, so it stays
    /// optional under `INFR_TEST_REQUIRE_MODELS` like [`qwen3_30b`].
    fn qwen3_8b() -> Option<std::path::PathBuf> {
        crate::util::test_hub_gguf_optional("unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q6_K.gguf")
    }

    /// The rooms a sweep runs, in MiB, ascending: `lo`, `hi` and [`SEEDED_ROOMS`] drawn between.
    fn sweep(lo: u64, hi: u64, seed: u64) -> Vec<u64> {
        let mut rooms: Vec<u64> = (0..SEEDED_ROOMS)
            .map(|i| lo + infr_testkit::gguf::splitmix64(seed ^ i) % (hi - lo))
            .chain([lo, hi])
            .collect();
        rooms.sort_unstable();
        rooms.dedup();
        rooms
    }

    /// The session's one opened slot.
    fn slot(sess: &DenseVulkanSession) -> (usize, &SeamKv) {
        sess.pool
            .slots
            .iter()
            .enumerate()
            .find_map(|(i, s)| s.as_ref().map(|kv| (i, kv)))
            .expect("the generation opened a slot")
    }

    /// What the KV allocation of `kv` added to this process's heap usage, as the driver reports it
    /// (`heap_deltas`), or `None` where it recorded no readings or the device reports no usage
    /// (every heap reads zero, so a delta would pass the check by measuring nothing).
    fn kv_heap_usage(kv: &SeamKv, uma: bool) -> Option<u64> {
        let (before, after) = (kv.heaps_before_kv.as_ref()?, kv.heaps_after_kv.as_ref()?);
        after
            .iter()
            .any(|h| h.3 > 0)
            .then(|| heap_deltas(uma, before, after).0)
    }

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

    /// How far the context a session opens with may exceed the one it runs with, priced as the KV
    /// cache and activation reserve the difference would have cost: what the device may lose to
    /// another process, or to memory the pre-load fit cannot price, between the session opening and
    /// the KV allocation. A whole arena block of weights the fit failed to price would be past it.
    const AGREEMENT_SLACK: u64 = 16 * MIB;

    /// How one auto-sized session on a limited device ended.
    enum AutoEnd {
        /// The session refused to open. Opening loads no weights, so none were.
        RefusedBeforeLoad(String),
        /// The session opened with `opened` tokens and its first generation failed once the
        /// weights had taken `weights_took` bytes of the device's room.
        RefusedAfterLoad {
            opened: usize,
            weights_took: u64,
            err: String,
        },
        /// The session ran: it opened with `opened` tokens and its slot holds `ctx`, `excess` being
        /// what the cache and activation reserve of the tokens it lost would have cost. `staging`
        /// is the ring's price as the backend reports it (`VulkanBackend::weight_load_cost`), and
        /// `check` is what the fit priced against what the load committed.
        Ran {
            opened: usize,
            ctx: usize,
            k_fmt: DType,
            v_fmt: DType,
            excess: u64,
            staging: u64,
            check: LoadCheck,
        },
    }

    /// What the fit before a weight load priced, against what the load committed, for one session.
    struct LoadCheck {
        /// What the fit held for the load: `held.weights + held.staging`.
        priced: u64,
        /// The arena floor of the resident load and the allowance the fit added to it
        /// (`held.weights - floor`, read from the fit's own figure, so it is the backend's
        /// `memory.weight_overhead_bp` and not the default). `None` for a streamed fit, which
        /// prices its weights another way and is not checked.
        floor_allowance: Option<(u64, u64)>,
        /// What the load committed: the device-local heaps' usage (every heap on a unified-memory
        /// part, as the guard counts them) between the open and where the cold init read
        /// `heaps_after_load`, the ring already freed and no release in the span. `None` when the
        /// runner recorded no readings.
        committed: Option<u64>,
        /// The readings of the row ([`load_readings`]).
        readings: String,
    }

    impl LoadCheck {
        /// The row's failures: `committed` must not pass `priced` (the fit never under-prices),
        /// and `priced` may not pass `committed` by more than the ring's price and the allowance
        /// the fit used. Nothing is checked for a streamed fit; a resident one with no reading
        /// fails, so the check cannot pass by measuring nothing.
        ///
        /// The second bound is narrow, and it is not a check on `memory.weight_overhead_bp`:
        /// `priced - committed` is the allowance plus `floor - committed` plus the staging held,
        /// so it fires only where the load commits less than the floor (an arena that opened
        /// fewer blocks than priced, or a unit the fit counts and the run never uploads) or where
        /// `held.staging` exceeds the ring's price. An allowance set too large widens its own
        /// bound and passes; the probe (`weight_commit_over_floor_by_model`) is what sizes it.
        fn failures(&self, what: &str, staging: u64) -> Vec<String> {
            let (Some((floor, allowance)), committed) = (self.floor_allowance, self.committed)
            else {
                return Vec::new();
            };
            let Some(committed) = committed else {
                return vec![format!(
                    "{what}: the cold init recorded no heap readings, so the load's commitment \
                     is unmeasured"
                )];
            };
            let mut fails = Vec::new();
            if committed > self.priced {
                fails.push(format!(
                    "{what}: the load committed {committed} bytes, past the {} the fit priced \
                     (floor {floor} + allowance {allowance} + staging held {}): an under-priced \
                     load",
                    self.priced,
                    self.priced - floor - allowance
                ));
            }
            if self.priced.saturating_sub(committed) > staging + allowance {
                fails.push(format!(
                    "{what}: the fit priced {} bytes the load did not commit ({committed}), past \
                     the staging ring's {staging} and the {allowance}-byte allowance it used",
                    self.priced - committed
                ));
            }
            fails
        }
    }

    /// Open the default session of the model at `path` with the device limited to `room_mib` above
    /// the bytes in use as [`in_use`] reads them just before, and generate a few tokens, reporting
    /// where it stopped.
    fn auto_run(path: &std::path::Path, room_mib: u64) -> AutoEnd {
        let used = in_use().expect("a backend opened for the sweep");
        let model = load(path, used + room_mib * MIB, None);
        let mut sess = match model.vulkan_session_default() {
            Ok(sess) => sess,
            Err(e) => return AutoEnd::RefusedBeforeLoad(e.to_string()),
        };
        let opened = sess.max_ctx;
        let before = sess.be.alloc_room();
        let driver_free_before = sess.be.driver_vram().available;
        let heaps_before = sess.be.heap_readings();
        let held_before = sess.be.vram().held;
        let held = if sess.ext.0.is_dense_stream_fit() {
            let (weights, staging) =
                crate::seam::dense_stream_load_held(&sess.be, &model.gguf, &model.cfg, &model.ecfg)
                    .expect("a streamed fit has streamable groups");
            super::super::PreloadHeld {
                weights,
                staging,
                reserve: crate::seam::POST_KV_DEVICE_RESERVE,
            }
        } else {
            model.preload_held(&sess.be)
        };
        if let Err(e) =
            model.generate_vulkan_session(&mut sess, "The capital of France is", 4, None, |_| {})
        {
            return AutoEnd::RefusedAfterLoad {
                opened,
                weights_took: (before + held_before)
                    .saturating_sub(sess.be.alloc_room() + sess.be.vram().held),
                err: e.to_string(),
            };
        }
        let (_, kv) = slot(&sess);
        let align = KvAlign::of(&sess.be);
        let cost = |ctx: usize| {
            kv_bytes_estimate_fmt(
                &model.cfg, ctx, kv.kv_ring, kv.ubatch, align, kv.k_fmt, kv.v_fmt,
            ) + dense_act_reserve_at(&model.cfg, ctx, kv.ubatch)
        };
        let room_after = kv.room_after_load.expect("a Vulkan room");
        let check = load_check(
            &model,
            &sess,
            &held,
            LoadReadings {
                used,
                driver_free_before,
                before,
                room_after,
                reclaimable_after: kv.reclaimable_after_load.unwrap_or(0),
                heaps_before,
                held_before,
                heaps_mid: kv.heaps_after_load.clone(),
            },
        );
        AutoEnd::Ran {
            opened,
            ctx: kv.max_ctx,
            k_fmt: kv.k_fmt,
            v_fmt: kv.v_fmt,
            excess: cost(opened).saturating_sub(cost(kv.max_ctx)),
            // From the backend, not from what the fit priced, so a fit that over-prices the ring
            // cannot widen its own bound.
            staging: sess.be.weight_load_cost().staging,
            check,
        }
    }

    /// Each heap's `(size, device-local, heapBudget, heapUsage)`, `VulkanBackend::heap_readings`.
    type Heaps = Vec<(u64, bool, u64, u64)>;

    /// The readings one load is judged on.
    struct LoadReadings {
        /// `in_use()` before the session opened.
        used: u64,
        /// `driver_vram().available` once it had opened.
        driver_free_before: u64,
        /// `alloc_room()` once it had opened, before any weight loaded.
        before: u64,
        /// `Backend::device_alloc_room` where the load ended (`SeamKv::room_after_load`), before
        /// the cold init's release, as `before` is read before any.
        room_after: u64,
        /// `Backend::device_reclaimable` beside `room_after`, before the release.
        reclaimable_after: u64,
        heaps_before: Heaps,
        held_before: u64,
        /// The heaps where the cold init read `room_after` (`SeamKv::heaps_after_load`), `None`
        /// where it recorded none.
        heaps_mid: Option<Heaps>,
    }

    /// The `(usage, budget)` deltas of the heaps the guard counts between two readings: the
    /// device-local ones, or every heap on a unified-memory part. The usage delta is a load's
    /// commitment as the driver counts it, what the weights took and the driver committed around
    /// them. It does not include `heapBudget` moving, which `alloc_room` (the difference of two
    /// room readings) does: a driver whose budget rises during the load makes the room fall by
    /// less than the load committed, so a load can read smaller than the arena's floor
    /// (`docs/kernel-tuning.md`, `memory.weight_overhead_bp`, has the MX550's figures).
    fn heap_deltas(uma: bool, before: &Heaps, after: &Heaps) -> (u64, i64) {
        let (mut usage, mut budget) = (0i64, 0i64);
        for (b, a) in before.iter().zip(after) {
            if uma || b.1 {
                usage += a.3 as i64 - b.3 as i64;
                budget += a.2 as i64 - b.2 as i64;
            }
        }
        (usage.max(0) as u64, budget)
    }

    /// The arena floor of the resident load of `model` on `be`, and the allowance the fit adds to
    /// it at `be`'s `memory.weight_overhead_bp`.
    fn resident_floor(model: &SeamModel, be: &infr_vulkan::VulkanBackend) -> u64 {
        let caps = be.capabilities();
        let units = crate::seam::weight_upload_units(
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            caps.combined_gu,
            caps.exl3,
        );
        crate::seam::weight_arena_floor(&units, be.weight_load_cost())
    }

    /// One session's [`LoadCheck`]: the fit's figures beside the load's measured commitment, with
    /// the readings behind them as one line of the row (diagnostic output).
    ///
    /// `unused` in the row is `(held.weights + held.staging) - took`, where
    /// `took = (before + held_before) - (room_after_load + reclaimable_after_load)` is the
    /// difference of two readings of the guard's room plus what the backend holds that nothing
    /// uses, so a release between them is not counted as the load's. It moves with the
    /// driver's `heapBudget` as well as with the load, which is why the assertions read the usage
    /// delta instead.
    fn load_check(
        model: &SeamModel,
        sess: &DenseVulkanSession,
        held: &super::super::PreloadHeld,
        r: LoadReadings,
    ) -> LoadCheck {
        let priced = held.weights + held.staging;
        let floor = (!sess.ext.0.is_dense_stream_fit()).then(|| resident_floor(model, &sess.be));
        let floor_allowance = floor.map(|floor| (floor, held.weights - floor));
        let uma = sess.be.capabilities().unified_memory;
        let deltas = r
            .heaps_mid
            .as_ref()
            .map(|mid| heap_deltas(uma, &r.heaps_before, mid));
        let took = (r.before + r.held_before).saturating_sub(r.room_after + r.reclaimable_after);
        let split = floor_allowance.map_or(
            "floor n/a (streamed fit) allowance n/a".to_string(),
            |(floor, allowance)| format!("floor {floor} allowance {allowance}"),
        );
        // Per heap, `heapBudget` and `heapUsage` at three points: after the open, where the cold
        // init read `room_after_load` (`-` where it recorded none), and after the generation
        // (the cache, the activations and the first forward are in the device-local heap's
        // figures by then).
        let end = sess.be.heap_readings();
        let cell = |h: Option<&(u64, bool, u64, u64)>| {
            h.map_or("-".to_string(), |h| format!("{}/{}", h.2, h.3))
        };
        let heaps: Vec<String> = r
            .heaps_before
            .iter()
            .enumerate()
            .map(|(i, b)| {
                format!(
                    "heap{i}({}{} MiB) budget/usage open {}/{} weights {} end {}",
                    if b.1 { "local " } else { "" },
                    b.0 >> 20,
                    b.2,
                    b.3,
                    cell(r.heaps_mid.as_ref().and_then(|m| m.get(i))),
                    cell(end.get(i))
                )
            })
            .collect();
        let readings = format!(
            "priced {priced} (weights {} = {split}, staging {}); committed {} budget drift {}; \
             unused {}; {}; held (activations and empty blocks) {} -> {}; in_use {} \
             driver_free_after_open {} before {} room_after_load {} took {took}",
            held.weights,
            held.staging,
            deltas.map_or("n/a".to_string(), |d| d.0.to_string()),
            deltas.map_or("n/a".to_string(), |d| format!("{:+}", d.1)),
            priced as i64 - took as i64,
            heaps.join(", "),
            r.held_before,
            sess.be.vram().held,
            r.used,
            r.driver_free_before,
            r.before,
            r.room_after,
        );
        LoadCheck {
            priced,
            floor_allowance,
            committed: deltas.map(|d| d.0),
            readings,
        }
    }

    /// The two load bounds fail where they should and pass where they should, on figures measured
    /// on the MX550 for Qwen3-0.6B (`docs/kernel-tuning.md`, `memory.weight_overhead_bp`). A bound
    /// that never fires would pass every load.
    #[test]
    fn the_load_bounds_fail_where_they_should() {
        let check = |floor_allowance, committed, priced| LoadCheck {
            priced,
            floor_allowance,
            committed,
            readings: String::new(),
        };
        const FLOOR: u64 = 396_061_696;
        const ALLOWANCE: u64 = 7_921_234;
        const COMMITTED: u64 = 396_361_728;
        // The fit as it is, with the ring in system memory (price 0): both bounds hold.
        let ok = check(Some((FLOOR, ALLOWANCE)), Some(COMMITTED), FLOOR + ALLOWANCE);
        assert!(ok.failures("ok", 0).is_empty());
        // The allowance at 0 prices exactly the floor, and the load commits 300,032 past it: an
        // under-priced load, which the first bound catches.
        let bare = check(Some((FLOOR, 0)), Some(COMMITTED), FLOOR);
        let fails = bare.failures("bare", 0);
        assert_eq!(fails.len(), 1, "{fails:?}");
        assert!(fails[0].contains("under-priced"), "{fails:?}");
        // A fit that prices a whole ring the load never took, with no ring to excuse it, is past
        // the second bound; the ring's own price excuses exactly that much.
        let ring = 128 << 20;
        let held_ring = check(
            Some((FLOOR, ALLOWANCE)),
            Some(COMMITTED),
            FLOOR + ALLOWANCE + ring,
        );
        assert_eq!(held_ring.failures("ring", 0).len(), 1);
        assert!(held_ring.failures("ring", ring).is_empty());
        // One byte past what the ring and the allowance excuse still fails.
        let past = check(
            Some((FLOOR, ALLOWANCE)),
            Some(COMMITTED),
            COMMITTED + ALLOWANCE + 1,
        );
        assert_eq!(past.failures("past", 0).len(), 1);
        // A resident run with no reading fails; a streamed one is not held to the bounds.
        assert_eq!(
            check(Some((FLOOR, ALLOWANCE)), None, FLOOR)
                .failures("none", 0)
                .len(),
            1
        );
        assert!(check(None, Some(COMMITTED), 0)
            .failures("streamed", 0)
            .is_empty());
    }

    /// `heap_deltas` counts the device-local heaps only (every heap on a unified-memory part): the
    /// card's heap and the BAR window, not system memory.
    #[test]
    fn heap_deltas_count_the_heaps_the_guard_counts() {
        // The MX550's heaps: the card's, system memory, and the 246 MiB BAR window, which is
        // device-local too and so counted.
        let open: Heaps = vec![
            (2048 * MIB, true, 1_800 * MIB, 8_781_824),
            (7000 * MIB, false, 6_000 * MIB, 1 << 20),
            (246 * MIB, true, 200 * MIB, 12_582_912),
        ];
        let mut mid = open.clone();
        mid[0].3 += 396_361_728;
        mid[0].2 += 983_040;
        mid[1].3 += 5 << 20;
        mid[2].3 += 4 << 20;
        assert_eq!(
            heap_deltas(false, &open, &mid),
            (396_361_728 + (4 << 20), 983_040)
        );
        // On unified memory every heap is the guard's.
        assert_eq!(
            heap_deltas(true, &open, &mid),
            (396_361_728 + (5 << 20) + (4 << 20), 983_040)
        );
        // A heap that is not device-local leaves the delta alone.
        let mut host_only = open.clone();
        host_only[1].3 += 64 << 20;
        assert_eq!(heap_deltas(false, &open, &host_only), (0, 0));
        // A heap whose usage fell does not make the commitment negative.
        let mut less = open.clone();
        less[0].3 -= 4096;
        assert_eq!(heap_deltas(false, &open, &less).0, 0);
    }

    /// The cold init's context fit reads the room after the weight load has freed its upload
    /// staging ring: the ring holds memory after the last weight upload and none once the
    /// re-clamp reads the room, so the fit does not hold back memory that is about to be freed.
    /// On the MX550 that held-back ring was part of why Qwen3-1.7B was refused at every context.
    /// Skips, saying so, on a device whose load writes its weights without the ring.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn the_context_fit_reads_the_room_with_the_upload_staging_freed() {
        let Some(path) = qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B is not in the HF cache");
            return;
        };
        if reader().is_none() {
            return;
        }
        let model = load(&path, u64::MAX, Some(MIN_SESSION_CTX));
        let mut sess = model.vulkan_session_default().expect("the session opens");
        model
            .generate_vulkan_session(&mut sess, "The capital of France is", 1, None, |_| {})
            .expect("the generation runs");
        let (_, kv) = slot(&sess);
        let (at_load_end, at_fit) = kv
            .staging_ring
            .expect("a single-device Vulkan session records its staging ring");
        if at_load_end == 0 {
            eprintln!(
                "skip: {} wrote the weights without the staging ring",
                sess.be.capabilities().name
            );
            return;
        }
        assert_eq!(
            at_fit, 0,
            "the fit read the room with the {at_load_end}-byte upload staging ring still allocated"
        );
    }

    /// The context the default session opens with is the one it runs with, to within
    /// [`AGREEMENT_SLACK`], across rooms from where nothing fits to where the clamp barely binds,
    /// on both cached models — the rooms where the fit before the load, when it priced neither the
    /// weights' memory past their footprint nor the driver's reserve, promised a context the
    /// measurement after it refused or cut (measured with this test on 2026-11-24: Qwen3-0.6B
    /// refused after a full load at 1000 MiB, run with 524 tokens at 1100 and 980 at 1150;
    /// Qwen3.5-0.8B refused after a full load at 1100 and 1200 MiB; every run cut by about 395 MB
    /// and 413 MB of context). A room that cannot hold a usable context is refused before the
    /// weights load, and no run keeps less than [`MIN_SESSION_CTX`].
    ///
    /// What the fit prices is held to what the load commits, which is the device-local heaps'
    /// usage between the open and where the cold init reads the room, its staging ring freed
    /// (`heap_deltas`), not the difference of the two room readings: `alloc_room` also moves with
    /// the driver's `heapBudget`, which rises during a load on the MX550 and made a load look
    /// smaller than the arena's floor (the figures are in the backlog's
    /// `B-MX550-VRAM-RESERVES`).
    /// Two bounds, on every resident run ([`LoadCheck::failures`]): the load commits no more than
    /// the fit priced (a fit never under-prices), and the fit priced no more than the load
    /// committed beyond the staging ring's price as the backend reports it (`weight_load_cost`'s
    /// `staging`: the ring's bytes, twice them where the guard charges the ring's heap twice, or 0
    /// in system memory) and the allowance the fit itself added (`memory.weight_overhead_bp`).
    /// The budget drift is printed beside them as the driver's observed behaviour. A streamed fit
    /// is not held to either bound. A run with every row streamed or refused fails, so the bounds
    /// cannot pass by never running.
    ///
    /// A room that fails while the device's memory in use moved across its run (another process
    /// on the GPU: observed once on the RX 7900 XTX, 77 MB taken during one run and kept) is run
    /// once more ([`retry_if_moved`]), and fails the test only if it fails again.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn auto_ctx_before_the_load_is_the_ctx_after_it() {
        if reader().is_none() {
            return;
        }
        let mut failed = Vec::new();
        // Rows that ran, and those among them held to the load bounds.
        let (ran_rows, checked_rows) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
        for (name, path, rooms) in [
            (
                "Qwen3-0.6B",
                qwen3_06b(),
                &[
                    1000, 1100, 1150, 1200, 1300, 1400, 1536, 1600, 1800, 2000, 2300, 2600,
                ][..],
            ),
            (
                "Qwen3.5-0.8B",
                qwen35_08b(),
                &[
                    1100, 1200, 1280, 1300, 1350, 1400, 1500, 1700, 2000, 2400, 2800, 3200,
                ][..],
            ),
        ] {
            let Some(path) = path else {
                eprintln!("skip: {name} is not in the HF cache");
                continue;
            };
            // One room's run judged: the row it prints and what it failed.
            let judge = |room: u64, end: AutoEnd| -> (String, Vec<String>) {
                let mut fails = Vec::new();
                let row = match end {
                    AutoEnd::RefusedBeforeLoad(e) => {
                        format!(
                            "refused before the load: {}",
                            e.lines().next().unwrap_or("")
                        )
                    }
                    AutoEnd::RefusedAfterLoad {
                        opened,
                        weights_took,
                        err,
                    } => {
                        fails.push(format!(
                            "{name} at {room} MiB: opened with {opened} tokens, refused after the \
                             weights took {weights_took} bytes: {err}"
                        ));
                        format!("opened {opened}, refused after the load: {err}")
                    }
                    AutoEnd::Ran {
                        opened,
                        ctx,
                        k_fmt,
                        v_fmt,
                        excess,
                        staging,
                        check,
                    } => {
                        ran_rows.set(ran_rows.get() + 1);
                        if ctx < MIN_SESSION_CTX {
                            fails.push(format!("{name} at {room} MiB: ran with {ctx} tokens"));
                        }
                        if excess > AGREEMENT_SLACK {
                            fails.push(format!(
                                "{name} at {room} MiB: opened with {opened} tokens, ran with \
                                 {ctx}: {excess} bytes promised and not held"
                            ));
                        }
                        if check.floor_allowance.is_some() {
                            checked_rows.set(checked_rows.get() + 1);
                        }
                        fails.extend(check.failures(&format!("{name} at {room} MiB"), staging));
                        format!(
                            "opened {opened}, ran {ctx} ({k_fmt:?}/{v_fmt:?}), excess {excess}, \
                             a {staging}-byte ring [{}]",
                            check.readings
                        )
                    }
                };
                (row, fails)
            };
            for &room in rooms {
                let ran = retry_if_moved(format!("{name} at {room} MiB"), || {
                    let (row, fails) = judge(room, auto_run(&path, room));
                    eprintln!("{name} at {room} MiB: {row}");
                    if fails.is_empty() {
                        Ok(())
                    } else {
                        Err(fails)
                    }
                });
                failed.extend(ran.err().unwrap_or_default());
            }
        }
        if ran_rows.get() > 0 && checked_rows.get() == 0 {
            failed.push(format!(
                "{} rows ran and none was a resident load, so the load bounds were never checked",
                ran_rows.get()
            ));
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// What a resident weight load commits beyond the arena's floor, per cached model: the load of
    /// each model that fits the device is run under no limit, and the device-local heaps' usage
    /// between the open and where the cold init reads the room (`heap_deltas`) is printed less
    /// [`resident_floor`], in bytes and in parts per ten thousand of the floor (the unit of
    /// `memory.weight_overhead_bp`), beside the heaps' `heapBudget` drift. It asserts nothing but
    /// that something was measured: it exists to size a device's `memory.weight_overhead_bp` row
    /// from the models that device runs. A model that is not cached, does not fit, or loads
    /// streamed or paged is skipped with a line saying so.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn weight_commit_over_floor_by_model() {
        let Some(reader) = reader() else {
            return;
        };
        let mut measured = 0;
        for (name, repo, file) in [
            (
                "Qwen3-0.6B",
                "unsloth/Qwen3-0.6B-GGUF",
                "Qwen3-0.6B-Q4_K_M.gguf",
            ),
            (
                "Qwen3-1.7B",
                "unsloth/Qwen3-1.7B-GGUF",
                "Qwen3-1.7B-Q4_K_M.gguf",
            ),
            (
                "Qwen3.5-0.8B",
                "unsloth/Qwen3.5-0.8B-GGUF",
                "Qwen3.5-0.8B-Q4_K_M.gguf",
            ),
            (
                "Ternary-Bonsai-1.7B",
                "prism-ml/Ternary-Bonsai-1.7B-gguf",
                "Ternary-Bonsai-1.7B-Q2_0_g64.gguf",
            ),
            (
                "Ternary-Bonsai-4B",
                "prism-ml/Ternary-Bonsai-4B-gguf",
                "Ternary-Bonsai-4B-Q2_0_g64.gguf",
            ),
            (
                "Ternary-Bonsai-8B",
                "prism-ml/Ternary-Bonsai-8B-gguf",
                "Ternary-Bonsai-8B-Q2_0_g64.gguf",
            ),
            (
                "Ternary-Bonsai-2-2B",
                "prism-ml/Ternary-Bonsai-2-2B-gguf",
                "Ternary-Bonsai-2-2B-Q2_0.gguf",
            ),
            (
                "Qwen3-30B-A3B",
                "unsloth/Qwen3-30B-A3B-GGUF",
                "Qwen3-30B-A3B-Q4_K_M.gguf",
            ),
        ] {
            let Some(path) = crate::util::test_hub_gguf_optional(repo, file) else {
                eprintln!("skip: {name} is not in the HF cache");
                continue;
            };
            let file_bytes = std::fs::metadata(&path).map_or(u64::MAX, |m| m.len());
            // What the last session freed has landed before the free figure is read.
            in_use();
            let free = reader.driver_vram().available;
            if file_bytes.saturating_add(256 * MIB) > free {
                eprintln!(
                    "skip: {name} ({file_bytes} bytes) does not fit the {free} bytes the device has free"
                );
                continue;
            }
            let model = load(&path, u64::MAX, Some(MIN_SESSION_CTX));
            let mut sess = match model.vulkan_session_default() {
                Ok(sess) => sess,
                Err(e) => {
                    eprintln!("skip: {name}: the session did not open: {e}");
                    continue;
                }
            };
            if sess.ext.0.is_dense_stream_fit() {
                eprintln!("skip: {name} loads streamed, not resident");
                continue;
            }
            let heaps_before = sess.be.heap_readings();
            if let Err(e) = model.generate_vulkan_session(
                &mut sess,
                "The capital of France is",
                1,
                None,
                |_| {},
            ) {
                eprintln!("skip: {name}: the load failed: {e}");
                continue;
            }
            // A paged fit uploads only the weights it keeps resident, so `resident_floor` (every
            // expert counted) is not its floor.
            if sess.be.moe_paged() || sess.be.dense_paged() {
                eprintln!("skip: {name} loads paged, not resident");
                continue;
            }
            let (_, kv) = slot(&sess);
            let Some(mid) = kv.heaps_after_load.as_ref() else {
                eprintln!("skip: {name}: the cold init recorded no heap readings");
                continue;
            };
            let floor = resident_floor(&model, &sess.be);
            let (committed, budget_drift) =
                heap_deltas(sess.be.capabilities().unified_memory, &heaps_before, mid);
            let over = committed as i64 - floor as i64;
            eprintln!(
                "{name} on {}: floor {floor} committed {committed} over {over:+} bytes = \
                 {:+.2} per ten thousand of the floor; budget drift {budget_drift:+}; \
                 memory.weight_overhead_bp in force {}",
                sess.be.capabilities().name,
                over as f64 * 10_000.0 / floor as f64,
                sess.be.weight_overhead_bp()
            );
            measured += 1;
        }
        assert!(
            measured > 0,
            "no cached model fit and loaded resident, so nothing was measured"
        );
    }

    /// What the resident weight arena really opens for a model's upload units, against the floor
    /// the fit before the load prices it at (`crate::seam::weight_arena_floor`): every unit is
    /// allocated as a weight on a fresh backend, in file order with the concatenated units last,
    /// and the blocks are counted. A unit of at least a block gets a block of its own size and the
    /// rest share blocks of `block_min`, so the count prices the commitment; it is never below
    /// the floor, and above it by no more than first-fit can strand — less than the largest shared
    /// unit in every shared block. The block sizes come from the placement rule, not a read of the
    /// device, so this checks how many blocks the arena opens, not what the driver commits for
    /// each.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn arena_commits_its_floor_for_a_model() {
        use infr_core::backend::BufferUsage;
        for (name, path) in [("Qwen3-0.6B", qwen3_06b()), ("Qwen3.5-0.8B", qwen35_08b())] {
            let Some(path) = path else {
                eprintln!("skip: {name} is not in the HF cache");
                continue;
            };
            let Some(vk) =
                infr_testkit::gpu_or_skip_noted(open_backend(None, limited_cfg(u64::MAX, None)))
            else {
                return;
            };
            let model = load(&path, u64::MAX, None);
            let units = crate::seam::weight_upload_units(
                &model.gguf,
                &model.cfg,
                &model.ecfg,
                vk.capabilities().combined_gu,
                vk.capabilities().exl3,
            );
            let cost = vk.weight_load_cost();
            let floor = crate::seam::weight_arena_floor(&units, cost);
            let round = |u: u64| u.max(1).next_multiple_of(cost.align);
            let (whole, shared): (Vec<u64>, Vec<u64>) = units
                .iter()
                .map(|&u| round(u))
                .partition(|&u| u >= cost.block_min);
            let before = vk.device_memory_allocations();
            let held: Vec<_> = units
                .iter()
                .map(|&u| {
                    vk.alloc(u as usize, BufferUsage::Weights)
                        .expect("a weight allocation")
                })
                .collect();
            let opened = vk.device_memory_allocations() - before;
            drop(held);
            let shared_blocks = opened - whole.len() as u64;
            let committed = whole.iter().sum::<u64>() + shared_blocks * cost.block_min;
            let largest_shared = shared.iter().copied().max().unwrap_or(0);
            let tail_bound = shared_blocks * largest_shared;
            eprintln!(
                "{name}: {} units ({} whole), {opened} blocks; floor {floor}, arena {committed} \
                 ({:+}), bound {tail_bound}; {cost:?}",
                units.len(),
                whole.len(),
                committed as i64 - floor as i64,
            );
            assert!(
                committed >= floor,
                "{name}: the arena committed {committed}, below the floor {floor}"
            );
            assert!(
                committed - floor <= tail_bound,
                "{name}: the arena committed {committed}, {} past the floor {floor}, more than \
                 first-fit can strand ({tail_bound})",
                committed - floor
            );
        }
    }

    /// The KV precision is never lowered to fit an explicit context (decided 2026-12-13): on a
    /// limited device, the trained window Qwen3-0.6B's f16 cache cannot hold beside its weights
    /// ([`B12_ROOM`]), under the default configuration, is kept as asked in f16 with the part of
    /// the cache that does not fit placed in system RAM, where it used to be served in q8_0. The
    /// placement is read off the backend: host bytes beyond zero, device bytes within the room the
    /// weights left. On a unified-memory device, where the spill never arms, the window is refused
    /// before any weight loads, with the ways out named, and is not served in q8_0 either.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn an_explicit_ctx_f16_cannot_hold_is_spilled_in_f16_never_served_in_q8() {
        let Some(path) = qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B is not in the HF cache");
            return;
        };
        let Some(reader) = reader_with_room(B12_ROOM) else {
            return;
        };
        let unified = reader.capabilities().unified_memory;
        let run = || -> Result<(), String> {
            let limit = settled_use(reader) + B12_ROOM;
            let probe = SeamModel::load_with(&path, None, default_spill_cfg(limit, None))
                .expect("model load");
            let want = probe.cfg.n_ctx_train;
            let vk = open_backend(None, probe.ecfg.clone()).expect("backend");
            let _scope = crate::seam::enter_backend_scope(&vk);
            let f16 = probe.kv_fit_ctx(&vk).expect("an attention model");
            drop(vk);
            // What the probe backend freed lands before the session's own backend measures the
            // room.
            settled_use(reader);
            ensure(f16 < want, || {
                format!("{want} tokens fit in f16 ({f16}): nothing would spill")
            })?;

            let model = SeamModel::load_with(&path, None, default_spill_cfg(limit, Some(want)))
                .expect("model load");
            if unified {
                let err = match model.vulkan_session(want) {
                    Ok(_) => return Err(format!("{want} opened on unified memory")),
                    Err(e) => e.to_string(),
                };
                eprintln!("unified memory: {err}");
                return ensure(
                    err.contains(&format!("context {want} cannot be served on this device"))
                        && err.contains("INFR_KV_TYPE_K=q8_0")
                        && err.contains("INFR_DEV=cpu")
                        && err.contains("INFR_KV_OVERFLOW"),
                    || format!("not the refusal naming the ways out: {err}"),
                );
            }
            let ran = spilled_run(&model, |m| m.vulkan_session(want))
                .map_err(|e| format!("ctx {want}: {e}"))?;
            eprintln!(
                "f16 fits {f16}; asked {want}, served {} at {:?}/{:?}",
                ran.ctx, ran.k_fmt, ran.v_fmt
            );
            ensure(ran.ctx == want, || {
                format!(
                    "an explicit context is served as asked: asked {want}, served {}",
                    ran.ctx
                )
            })?;
            ensure((ran.k_fmt, ran.v_fmt) == (DType::F16, DType::F16), || {
                format!("served in {:?}/{:?}, not f16", ran.k_fmt, ran.v_fmt)
            })?;
            ensure(
                ran.counts.host_bytes > 0 && ran.counts.vram_bytes > 0,
                || format!("not a partial spill: {:?}", ran.counts),
            )?;
            ensure(!ran.streamed, || "the weights streamed".to_string())
        };
        retry_if_moved("the explicit window under the default spill", run)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    /// The runner's refusal after the weights load (B12), beside the largest window the pre-load
    /// fit accepts. Part 1: the largest explicit f16 window the fit accepts before the load
    /// (`fits`) runs as asked in f16 — the fit prices what the weights commit, the upload staging
    /// past the reserve and the driver's reserve. Part 2: an explicit f16 window (`over`) whose KV
    /// cache alone fits the whole device's `alloc_room` with 128 MiB + [`SETTLE_SLACK`] to spare
    /// (so `refuse_explicit_ctx` accepts it before the load) but exceeds the room left once the
    /// weights load — with `paging.cache` pinned to 64 MiB so placement completes the load instead
    /// of refusing on the streaming floor before the weights upload — is refused cleanly between
    /// the weight upload and the KV allocation by `refuse_unallocatable_kv(..., "after the
    /// weights", ...)` with the sizes, not by the allocation guard on one layer's buffer
    /// (docs/backlog.md B-PRELOAD-CLAMP). Both windows are sized against a probe with
    /// [`SETTLE_SLACK`] less room than the sessions get, so the desktop sharing the device moving
    /// a few MiB between the readings cannot push either one past its edge.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn explicit_ctx_short_of_the_room_after_the_weights_is_refused() {
        let Some(path) = qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B is not in the HF cache");
            return;
        };
        let Some(reader) = reader_with_room(B12_ROOM) else {
            return;
        };
        let run = || -> Result<(), String> {
            let used = settled_use(reader);
            let limit = used + B12_ROOM;
            let probe = load(&path, limit, None);
            // Both windows are taken at the edge of a room `SETTLE_SLACK` smaller than the
            // sessions get, so the desktop moving between this reading and theirs cannot push
            // either one past its edge.
            let vk = open_backend(None, limited_cfg(limit - SETTLE_SLACK, None)).expect("backend");
            let _scope = crate::seam::enter_backend_scope(&vk);
            let fits = probe.kv_fit_ctx(&vk).expect("an attention model");
            // Largest f16 window whose KV cache alone fits `vk.alloc_room() - 128 MiB`:
            // `refuse_explicit_ctx` checks the cache alone against the device's room, so it
            // accepts `over` with 128 MiB + `SETTLE_SLACK` to spare; once the weights and the
            // 64 MiB streaming cache load (~324 MiB total, well above 144 MiB),
            // `refuse_unallocatable_kv` refuses it right after the weights.
            let target_kv = vk.alloc_room().saturating_sub(128 * MIB);
            let ring = crate::seam::kv_ring_wanted(&probe.cfg, &probe.ecfg);
            let min_ub = crate::seam::ubatch_candidates(&probe.ecfg)
                .into_iter()
                .min()
                .unwrap_or(128);
            let align = KvAlign::of(&vk);
            let kv_of = |ctx: usize| -> u64 {
                kv_bytes_estimate_fmt(&probe.cfg, ctx, ring, min_ub, align, DType::F16, DType::F16)
            };
            let (mut lo, mut hi) = (fits, fits.max(1));
            while kv_of(hi) <= target_kv {
                lo = hi;
                hi *= 2;
            }
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if kv_of(mid) <= target_kv {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let over = lo;
            // The sessions measure their room with one model loaded, their own, as the windows
            // were measured with the probe's: on a unified-memory device a second model's host
            // memory would come out of the room.
            drop((vk, probe));
            // What the probe backend freed lands before the session's own backend measures the
            // room.
            settled_use(reader);
            ensure(fits < over, || {
                format!("the fit ({fits}) must be below the cache-only window ({over})")
            })?;

            let model = load(&path, limit, Some(fits));
            let mut sess = model.vulkan_session(fits).map_err(|e| {
                format!("the pre-load fit did not accept its own largest window {fits}: {e}")
            })?;
            model
                .generate_vulkan_session(&mut sess, "The capital of France is", 4, None, |_| {})
                .map_err(|e| format!("the largest window the fit accepts, {fits}, failed: {e}"))?;
            let (_, kv) = slot(&sess);
            ensure(kv.max_ctx == fits, || {
                format!(
                    "an explicit context is served as asked: asked {fits}, served {}",
                    kv.max_ctx
                )
            })?;
            ensure((kv.k_fmt, kv.v_fmt) == (DType::F16, DType::F16), || {
                format!("served in {:?}/{:?}, not f16", kv.k_fmt, kv.v_fmt)
            })?;
            // Its model too, so the second session measures with one model loaded, as `over`
            // was measured.
            drop((sess, model));
            // What the first session freed lands before the second one's placement measures the
            // room.
            settled_use(reader);

            // The refusal after the weights is the one the spill would have prevented, so the
            // spill is off: this is what a user who set `INFR_KV_OVERFLOW=0` meets.
            let f16 = limited_cfg_with(limit, Some(over), |c| {
                c.kv.overflow = false;
                c.kv.type_k = Some(DType::F16);
                c.kv.type_k_specified = true;
                c.kv.type_v = Some(DType::F16);
                c.kv.type_v_specified = true;
                c.paging.cache = Some(SizeSpec::Bytes(64 * MIB));
            });
            let model = SeamModel::load_with(&path, None, f16).expect("model load");
            let mut sess = model.vulkan_session(over).map_err(|e| {
                format!("the refusal before the load counts the cache alone, yet {over}: {e}")
            })?;
            let Err(err) = model.generate_vulkan_session(
                &mut sess,
                "The capital of France is",
                4,
                None,
                |_| {},
            ) else {
                return Err(format!(
                    "the window {over} ran: it must not once the weights' own memory is counted"
                ));
            };
            eprintln!("fit {fits}; asked {over} in f16: {err}");
            let msg = err.to_string();
            ensure(
                msg.contains(&format!("context {over} cannot be served"))
                    && msg.contains("after the weights"),
                || format!("the refusal after the load, not another failure: {msg}"),
            )
        };
        retry_if_moved("the windows beside the weights", run).unwrap_or_else(|e| panic!("{e}"));
    }

    /// The ladder's order under the default `kv.overflow` (B62, plan 13 S3) on a device whose room
    /// holds Qwen3-0.6B's trained window in neither cache format ([`B12_ROOM`]): the auto-sized
    /// window is clamped to what fits in VRAM before the load and runs at that, with its cache
    /// allocated whole in device memory. Before S3 the fit before the load kept the trained
    /// window under `kv.overflow` (dense placement was then decided for it) and left the re-clamp
    /// after the load to cut it.
    ///
    /// The backend placed none of the cache in system RAM, on either kind of device: on a discrete
    /// one a window the ladder serves whole is allocated as without the flag (B13's few KB a buffer
    /// past its price must not send its last buffers to system RAM), and on a unified-memory one
    /// nothing spills at all. Where the budget is live and not unified, the allocation's commitment
    /// says the same. The explicit window that does not fit, which spills, is
    /// [`overflow_spills_an_explicit_ctx_that_does_not_fit`]'s.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn overflow_clamps_an_auto_sized_ctx() {
        let Some(path) = qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B is not in the HF cache");
            return;
        };
        let Some(reader) = reader_with_room(B12_ROOM) else {
            return;
        };
        let run = || -> Result<(), String> {
            let limit = settled_use(reader) + B12_ROOM;
            let cfg = limited_cfg(limit, None);
            let model = SeamModel::load_with(&path, None, cfg).expect("model load");
            let trained = model.cfg.n_ctx_train;
            let mut sess = model
                .vulkan_session_default()
                .map_err(|e| format!("the auto-sized session did not open: {e}"))?;
            let opened = sess.max_ctx;
            model
                .generate_vulkan_session(&mut sess, "The capital of France is", 4, None, |_| {})
                .map_err(|e| format!("the clamped window {opened} did not run: {e}"))?;
            let vram = sess.vram();
            let (_, kv) = slot(&sess);
            let allocated: u64 = kv
                .kbufs
                .iter()
                .chain(&kv.vbufs)
                .map(|b| b.len_bytes() as u64)
                .sum();
            let committed = kv.kv_committed.filter(|_| vram.live && !vram.uma);
            eprintln!(
                "trained {trained}, opened {opened}, served {} ({:?}/{:?}); KV buffers holding \
                 {allocated}, committed {:?}, unified memory {}",
                kv.max_ctx, kv.k_fmt, kv.v_fmt, kv.kv_committed, vram.uma
            );
            ensure(opened < trained, || {
                format!(
                    "the auto-sized window opened at {opened} of the trained {trained}: kept \
                     whole, not clamped, under kv.overflow"
                )
            })?;
            ensure((MIN_SESSION_CTX..=opened).contains(&kv.max_ctx), || {
                format!("opened with {opened} tokens, served {}", kv.max_ctx)
            })?;
            ensure((kv.k_fmt, kv.v_fmt) == (DType::F16, DType::F16), || {
                format!(
                    "the clamp lowered the precision: served {:?}/{:?}, not f16",
                    kv.k_fmt, kv.v_fmt
                )
            })?;
            let placed = sess.be.kv_spill_counts();
            ensure(placed.host_bufs == 0, || {
                format!("a served cache placed buffers in system RAM: {placed:?}")
            })?;
            match committed {
                Some(c) => ensure(c >= allocated, || {
                    format!(
                        "the clamped cache's allocation took {c} bytes of device memory for \
                         {allocated} bytes of buffers: part of it spilled"
                    )
                }),
                None => {
                    eprintln!("skip: where the clamped cache landed is not read off this budget");
                    Ok(())
                }
            }
        };
        retry_if_moved("the auto-sized window", run).unwrap_or_else(|e| panic!("{e}"));
    }

    /// The prefill chunk the spill tests pin, so their prompts run several chunks on either device
    /// and the chunk cannot move between the runs one test compares.
    const SPILL_UBATCH: usize = 256;

    /// Words in the spill tests' prompt: more than two [`SPILL_UBATCH`] chunks of Qwen3-0.6B
    /// tokens and under [`MIN_SESSION_CTX`] with the decode, which the tests check.
    const SPILL_PROMPT_WORDS: usize = 640;

    /// Tokens the spill tests decode after the prompt.
    const SPILL_DECODE: usize = 8;

    /// [`limited_cfg_with`] at the default `kv.overflow` with the chunk pinned at
    /// [`SPILL_UBATCH`]: what a user who passes nothing about the spill meets.
    fn default_spill_cfg(limit: u64, ctx: Option<usize>) -> Arc<EngineConfig> {
        limited_cfg_with(limit, ctx, |c| {
            c.device.ubatch = Some(SPILL_UBATCH);
            c.device.ubatch_specified = true;
        })
    }

    /// [`limited_cfg_with`] with `kv.overflow` set on explicitly (the default is on, so this only
    /// keeps the test independent of an ambient `INFR_KV_OVERFLOW=0`), the chunk pinned at
    /// [`SPILL_UBATCH`], and, when `kv` is given, both cache sides set to it.
    fn overflow_cfg(limit: u64, ctx: Option<usize>, kv: Option<DType>) -> Arc<EngineConfig> {
        limited_cfg_with(limit, ctx, |c| {
            c.kv.overflow = true;
            c.device.ubatch = Some(SPILL_UBATCH);
            c.device.ubatch_specified = true;
            if let Some(dt) = kv {
                c.kv.type_k = Some(dt);
                c.kv.type_k_specified = true;
                c.kv.type_v = Some(dt);
                c.kv.type_v_specified = true;
            }
        })
    }

    /// What one spilled run allocated, as the backend placed it.
    struct SpilledRun {
        ctx: usize,
        k_fmt: DType,
        v_fmt: DType,
        counts: infr_core::budget::SpillCounts,
        prompt_tokens: usize,
        n_gen: usize,
        /// Whether placement streamed the weights.
        streamed: bool,
    }

    /// Open `open`'s session on `model`, run the spill prompt of several chunks and a short decode
    /// on it, and report where the backend placed the cache. On a device with a live budget that
    /// is not unified memory, also check what the spill left: when any of the cache went to device
    /// memory, the device memory free after it is at least the spill reserve the run was priced
    /// with (`kv_spill_reserve`), short by no more than [`RESIDUAL_SLACK`] a buffer placed there
    /// (what the driver takes per buffer past its price, B13); and the bytes the backend placed in
    /// device memory are the split `kv_spill_split` priced from the room the placement allocated
    /// from (`SeamKv::room_after_weights`, read after the backend gave back what it holds, plus
    /// what it still reports reclaimable), to within one buffer.
    fn spilled_run(
        model: &SeamModel,
        open: impl FnOnce(&SeamModel) -> anyhow::Result<DenseVulkanSession>,
    ) -> Result<SpilledRun, String> {
        let prompt = long_prompt(SPILL_PROMPT_WORDS);
        let prompt_tokens = model.encode(&prompt).expect("encode").len();
        ensure(
            prompt_tokens > 2 * SPILL_UBATCH && prompt_tokens + SPILL_DECODE < MIN_SESSION_CTX,
            || format!("the spill prompt is {prompt_tokens} tokens"),
        )?;
        let mut sess = open(model).map_err(|e| format!("the session did not open: {e}"))?;
        let stats = model
            .generate_vulkan_session(&mut sess, &prompt, SPILL_DECODE, None, |_| {})
            .map_err(|e| format!("the run failed: {e}"))?;
        let (_, kv) = slot(&sess);
        let run = SpilledRun {
            ctx: kv.max_ctx,
            k_fmt: kv.k_fmt,
            v_fmt: kv.v_fmt,
            counts: sess.be.kv_spill_counts(),
            prompt_tokens,
            n_gen: stats.n_gen,
            streamed: sess.be.dense_pager_totals().is_some(),
        };
        let vram = sess.vram();
        let reserve = kv_spill_reserve(
            &model.cfg,
            &model.ecfg,
            kv.max_ctx,
            kv.ubatch,
            sess.be.dense_paged(),
            vram.post_kv_reserve,
        );
        let measured = kv
            .room_after_weights
            .zip(kv.kv_committed)
            .filter(|_| vram.live && !vram.uma);
        if let Some((room, committed)) = measured {
            // The room the placement allocated from, as the runner read it after the release:
            // the guard's, plus what the backend still reports reclaimable. The cache's
            // commitment is a difference of two readings of the same figure.
            let room = room + kv.reclaimable_after_weights.unwrap_or(0);
            let align = KvAlign::of(&sess.be);
            let split = kv_spill_split(
                &model.cfg,
                kv.max_ctx,
                kv.kv_ring,
                kv.ubatch,
                align,
                kv.k_fmt,
                kv.v_fmt,
                1,
                room,
                reserve,
                crate::seam::kv_spill_cap(&model.ecfg),
            );
            let largest = kv
                .kbufs
                .iter()
                .chain(&kv.vbufs)
                .map(|b| align.commit.committed(b.len_bytes() as u64))
                .max()
                .unwrap_or(0);
            let left = room.saturating_sub(committed);
            eprintln!(
                "room after the weights {room}, cache committed {committed}, left {left}, \
                 reserve {reserve}; priced split {split:?}"
            );
            // What the cache itself may not take: a buffer placed in device memory leaves the
            // reserve free. Where the weights already left less than the reserve, the whole cache
            // goes to system RAM.
            ensure(run.counts.vram_bytes <= room, || {
                format!(
                    "the backend placed {} bytes in device memory, more than the {room} the \
                     weights left",
                    run.counts.vram_bytes
                )
            })?;
            ensure(
                run.counts.vram_bufs == 0
                    || left + RESIDUAL_SLACK * run.counts.vram_bufs >= reserve,
                || format!("the spill left {left} bytes free, short of its reserve {reserve}"),
            )?;
            ensure(
                run.counts.vram_bytes.abs_diff(split.vram) <= largest,
                || {
                    format!(
                        "the backend placed {} bytes in device memory, the split priced {}",
                        run.counts.vram_bytes, split.vram
                    )
                },
            )?;
        }
        eprintln!(
            "ctx {} ({:?}/{:?}), ubatch {}, prompt {} tokens, decoded {}, weights streamed {}; \
             {:?}",
            run.ctx,
            run.k_fmt,
            run.v_fmt,
            kv.ubatch,
            run.prompt_tokens,
            run.n_gen,
            run.streamed,
            run.counts
        );
        ensure(kv.ubatch == SPILL_UBATCH, || {
            format!("the pinned {SPILL_UBATCH}-row chunk ran at {}", kv.ubatch)
        })?;
        ensure(stats.n_gen > 0, || "nothing was decoded".to_string())?;
        Ok(run)
    }

    /// B62's first case: under `kv.overflow`, an explicit context neither cache format holds in
    /// device memory beside the weights (Qwen3-0.6B's trained window at [`B12_ROOM`]) opens as
    /// asked and runs a prefill of several chunks and a decode, with part of its cache in system
    /// RAM and nothing later refused ([`spilled_run`]'s checks). In the session's own f16 and with
    /// q8_0 set. On a unified-memory device, where a spill frees nothing, the window is refused
    /// when the session opens, before any weight loads, as it is without `kv.overflow`.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn overflow_spills_an_explicit_ctx_that_does_not_fit() {
        let Some(path) = qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B is not in the HF cache");
            return;
        };
        let Some(reader) = reader_with_room(B12_ROOM) else {
            return;
        };
        let unified = reader.capabilities().unified_memory;
        for kv in [None, Some(DType::Q8_0)] {
            let run = || -> Result<(), String> {
                let limit = settled_use(reader) + B12_ROOM;
                let probe = SeamModel::load_with(&path, None, overflow_cfg(limit, None, kv))
                    .expect("model load");
                let want = probe.cfg.n_ctx_train;
                let vk = open_backend(None, probe.ecfg.clone()).expect("backend");
                let _scope = crate::seam::enter_backend_scope(&vk);
                // The fit in the session's own format: f16, or the q8_0 the user set.
                let fit = probe.kv_fit_ctx(&vk).expect("an attention model");
                drop(vk);
                settled_use(reader);
                ensure(fit < want, || {
                    format!("{want} tokens fit (kv {kv:?}: {fit}): nothing would spill")
                })?;
                let model = SeamModel::load_with(&path, None, overflow_cfg(limit, Some(want), kv))
                    .expect("model load");
                if unified {
                    let err = match model.vulkan_session(want) {
                        Ok(_) => return Err(format!("kv {kv:?}: {want} opened on unified memory")),
                        Err(e) => e.to_string(),
                    };
                    eprintln!("unified memory, kv {kv:?}: {err}");
                    return ensure(
                        err.contains(&format!("context {want} cannot be served on this device")),
                        || format!("kv {kv:?}: not the refusal before the load: {err}"),
                    );
                }
                let ran = spilled_run(&model, |m| m.vulkan_session(want))
                    .map_err(|e| format!("kv {kv:?}, ctx {want}: {e}"))?;
                ensure(ran.ctx == want, || {
                    format!("asked {want}, served {}", ran.ctx)
                })?;
                let fmt = kv.unwrap_or(DType::F16);
                ensure((ran.k_fmt, ran.v_fmt) == (fmt, fmt), || {
                    format!("served {:?}/{:?}, not {fmt:?}", ran.k_fmt, ran.v_fmt)
                })?;
                ensure(
                    ran.counts.host_bytes > 0 && ran.counts.vram_bytes > 0,
                    || format!("not a partial spill: {:?}", ran.counts),
                )?;
                ensure(!ran.streamed, || "the weights streamed".to_string())
            };
            retry_if_moved(format!("the explicit window, kv {kv:?}"), run)
                .unwrap_or_else(|e| panic!("{e}"));
        }
    }

    /// The room above what is in use, in MiB, at which Qwen3-0.6B's f16 cache holds about half the
    /// minimum session context beside its weights under `cfg_at`'s configuration: where the
    /// auto-sized window has nothing usable to clamp to, and a spill at the minimum keeps part of
    /// it in device memory.
    fn half_minimum_room(
        path: &std::path::Path,
        reader: &infr_vulkan::VulkanBackend,
        cfg_at: impl Fn(u64) -> Arc<EngineConfig>,
    ) -> u64 {
        let mut room = 700;
        loop {
            let limit = settled_use(reader) + room * MIB;
            let probe = SeamModel::load_with(path, None, cfg_at(limit)).expect("model load");
            let vk = open_backend(None, probe.ecfg.clone()).expect("backend");
            let _scope = crate::seam::enter_backend_scope(&vk);
            let f16 = probe.kv_fit_ctx(&vk).expect("an attention model");
            if f16 >= MIN_SESSION_CTX / 2 {
                eprintln!("{room} MiB of room: f16 holds {f16} tokens");
                return room;
            }
            room += 8;
            assert!(room < 2000, "no room up to 2000 MiB holds half the minimum");
        }
    }

    /// B62's second case: under `kv.overflow`, an auto-sized context for which not even the minimum
    /// fits in f16 opens at the minimum and runs a prefill of several chunks and a decode, with
    /// part of its cache in system RAM and nothing later refused ([`spilled_run`]'s checks). The
    /// weights stay resident: the spill passes its room and host checks, so the fit keeps it
    /// instead of retaking with the layers streamed (decode re-reads every streamed weight each
    /// token, where a spill costs PCIe in proportion to depth). Goes red when the clamp prefers the
    /// streamed footprint to a spill that passes. On a unified-memory device it is refused when the
    /// session opens, as it is without `kv.overflow`.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn overflow_spills_the_minimum_when_nothing_fits() {
        let Some(path) = qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B is not in the HF cache");
            return;
        };
        let Some(reader) = reader() else {
            return;
        };
        let unified = reader.capabilities().unified_memory;
        let room = half_minimum_room(&path, reader, |limit| default_spill_cfg(limit, None));
        let run = || -> Result<(), String> {
            let limit = settled_use(reader) + room * MIB;
            let model = SeamModel::load_with(&path, None, default_spill_cfg(limit, None))
                .expect("model load");
            if unified {
                let err = match model.vulkan_session_default() {
                    Ok(s) => return Err(format!("opened {} on unified memory", s.max_ctx)),
                    Err(e) => e.to_string(),
                };
                eprintln!(
                    "unified memory, {room} MiB of room: {}",
                    err.lines().next().unwrap_or("")
                );
                return ensure(
                    err.contains("no usable KV cache fits")
                        && err.contains("--ctx N / INFR_CTX=N")
                        && err.contains("INFR_KV_TYPE_K=q8_0")
                        && err.contains("INFR_DEV=cpu")
                        && err.contains("INFR_KV_OVERFLOW"),
                    || format!("not the refusal naming the ways out: {err}"),
                );
            }
            let ran = spilled_run(&model, |m| m.vulkan_session_default())
                .map_err(|e| format!("{room} MiB of room: {e}"))?;
            ensure(ran.ctx == MIN_SESSION_CTX, || {
                format!("{room} MiB of room: served {}, not the minimum", ran.ctx)
            })?;
            ensure(
                ran.counts.host_bytes > 0 && ran.counts.vram_bytes > 0,
                || format!("{room} MiB of room: not a partial spill: {:?}", ran.counts),
            )?;
            ensure(!ran.streamed, || {
                format!("{room} MiB of room: the weights streamed")
            })
        };
        retry_if_moved(format!("the minimum at {room} MiB"), run).unwrap_or_else(|e| panic!("{e}"));
    }

    /// `Ok` when a run's last prompt logits and decoded tokens (`got`) are the reference's
    /// (`want`) bit for bit, else a [`wrong`] result naming how many differ.
    fn same_result(
        name: &str,
        got: (&[f32], &[u32]),
        want: (&[f32], &[u32]),
    ) -> Result<(), String> {
        if got.1 != want.1 {
            return Err(wrong(format!(
                "{name}: decoded {:?}, resident {:?}",
                got.1, want.1
            )));
        }
        let differ = got
            .0
            .iter()
            .zip(want.0)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if got.0.len() != want.0.len() || differ > 0 {
            return Err(wrong(format!(
                "{name}: {differ} of {} logits differ from the resident run's",
                want.0.len()
            )));
        }
        Ok(())
    }

    /// A wrong result fails on its first run even when the device's memory moved across it, where
    /// a failure to open is run once more: a planted logits mismatch, through the comparison the
    /// logits test makes, against readings that move by far more than [`IN_USE_MOVED`].
    #[test]
    fn a_wrong_result_is_never_run_again() {
        let moving = || {
            let mut r = 0u64;
            move || {
                r += 64 * MIB;
                r
            }
        };
        let want = (vec![1.0f32, 2.0, 3.0], vec![7u32, 8]);
        let planted = (vec![1.0f32, 2.0, 3.5], vec![7u32, 8]);
        let mut runs = 0;
        let got = retry_if_moved_with(moving(), "planted", || {
            runs += 1;
            same_result("planted", (&planted.0, &planted.1), (&want.0, &want.1))
        });
        assert_eq!(runs, 1, "a logits mismatch was run again: {got:?}");
        assert!(got.is_err_and(|e| e.contains("1 of 3 logits differ")));
        let mut runs = 0;
        let got = retry_if_moved_with(moving(), "planted", || {
            runs += 1;
            same_result("planted", (&want.0, &[7, 9]), (&want.0, &want.1))
        });
        assert_eq!(runs, 1, "a token mismatch was run again: {got:?}");
        let mut runs = 0;
        let _ = retry_if_moved_with(moving(), "open", || -> Result<(), String> {
            runs += 1;
            Err("the session did not open".to_string())
        });
        assert_eq!(
            runs, 2,
            "a failure to open while memory moved runs once more"
        );
        let mut runs = 0;
        let _ = retry_if_moved_with(
            || 0,
            "open",
            || -> Result<(), String> {
                runs += 1;
                Err("the session did not open".to_string())
            },
        );
        assert_eq!(
            runs, 1,
            "a failure on a device that did not move is not run again"
        );
    }

    /// A change to a test's configuration.
    type ConfigEdit = Box<dyn Fn(&mut EngineConfig)>;

    /// Qwen3-0.6B's trained window under `cfg`'s device, generated straight through the runner for
    /// the spill prompt with EOS ignored: the last prompt token's logits, the greedy tokens decoded
    /// after it, and where the backend placed the cache.
    fn spill_logits(
        path: &std::path::Path,
        cfg: Arc<EngineConfig>,
    ) -> Result<(Vec<f32>, Vec<u32>, infr_core::budget::SpillCounts), String> {
        let model = SeamModel::load_with(path, None, cfg).expect("model load");
        let ctx = model.cfg.n_ctx_train;
        let prompt = model
            .encode(&long_prompt(SPILL_PROMPT_WORDS))
            .expect("encode");
        let vk = open_backend(None, model.ecfg.clone()).expect("backend");
        let _scope = crate::seam::enter_backend_scope(&vk);
        let bind =
            crate::seam::vulkan_moe_binder(&vk, &model.gguf, &model.cfg, &model.ecfg, true, ctx)
                .map_err(|e| format!("placement: {e}"))?;
        let (mut logits, mut ids, mut state) = (Vec::new(), Vec::new(), None);
        crate::seam::generate_dense_backend(
            &vk,
            &*bind,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            model.embd(),
            model.per_layer_embd(),
            &prompt,
            SPILL_DECODE,
            |id| ids.push(id),
            &mut state,
            ctx,
            None,
            None,
            None,
            Some(&mut logits),
            None,
            None,
            None,
        )
        .map_err(|e| format!("the run failed: {e}"))?;
        let counts = vk.kv_spill_counts();
        eprintln!("decoded {ids:?}; {counts:?}");
        Ok((logits, ids, counts))
    }

    /// A spilled cache gives the logits a cache wholly in device memory gives: Qwen3-0.6B's trained
    /// window, the spill prompt prefilled in several chunks and a few tokens decoded, the last
    /// prompt token's logits and the decoded tokens compared bit for bit against the same run with
    /// the cache resident. The spilled layers read every row of the prompt from system RAM. Spilled
    /// once by `kv.overflow_vram_mb` capping the cache's device memory at half of it, on a device
    /// with room for all of it, and once by the room itself ([`B12_ROOM`]), through the placement
    /// and reserve the spill tests check. Not on a unified-memory device, where nothing spills.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn spilled_kv_gives_the_logits_of_a_resident_one() {
        let Some(path) = qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B is not in the HF cache");
            return;
        };
        let Some(reader) = reader() else {
            return;
        };
        if reader.capabilities().unified_memory {
            eprintln!("skip: nothing spills on a unified-memory device");
            return;
        }
        let trained = SeamModel::load_with(&path, None, limited_cfg(u64::MAX, None))
            .expect("model load")
            .cfg
            .n_ctx_train;
        // Every leg: the trained window set explicitly (so no leg clamps it), the chunk pinned,
        // EOS ignored, and f16 set on both sides (so no leg's placement may pick q8_0).
        let leg_cfg = |limit: u64, edit: &dyn Fn(&mut EngineConfig)| {
            limited_cfg_with(limit, Some(trained), |c| {
                c.device.ubatch = Some(SPILL_UBATCH);
                c.device.ubatch_specified = true;
                c.sampling.ignore_eos = true;
                c.kv.type_k = Some(DType::F16);
                c.kv.type_k_specified = true;
                c.kv.type_v = Some(DType::F16);
                c.kv.type_v_specified = true;
                edit(c);
            })
        };
        let leg = |limit: u64, edit: &dyn Fn(&mut EngineConfig)| {
            let cfg = leg_cfg(limit, edit);
            settled_use(reader);
            spill_logits(&path, cfg)
        };
        // Both spilled legs compare with the resident run, which must hold the whole trained
        // window beside the weights: priced by the fit the session opens with, on the device
        // unlimited. The second runs at a limit of the memory in use plus the room itself, which
        // the device must have free for the limit to cap it (`device_holds`).
        let fits = {
            let probe =
                SeamModel::load_with(&path, None, leg_cfg(u64::MAX, &|_| {})).expect("model load");
            let vk = open_backend(None, probe.ecfg.clone()).expect("backend");
            let _scope = crate::seam::enter_backend_scope(&vk);
            probe.kv_fit_ctx(&vk).expect("an attention model")
        };
        if fits < trained {
            eprintln!(
                "skip: {} holds {fits} tokens of f16 cache beside the weights, short of the \
                 trained {trained} the resident run keeps",
                reader.capabilities().name
            );
            return;
        }
        if let Err(why) = device_holds(reader, B12_ROOM) {
            eprintln!("skip: {why}");
            return;
        }
        let (want_logits, want_ids, resident) =
            leg(u64::MAX, &|_| {}).unwrap_or_else(|e| panic!("the resident run: {e}"));
        assert_eq!(
            resident.host_bufs, 0,
            "the resident run spilled to host: {resident:?}"
        );
        assert_eq!(
            resident.host_bytes, 0,
            "the resident run spilled to host: {resident:?}"
        );
        assert_eq!(
            want_ids.len(),
            SPILL_DECODE,
            "the resident run decoded {want_ids:?}"
        );
        let model = SeamModel::load_with(&path, None, limited_cfg(u64::MAX, None)).expect("load");
        let cache = kv_bytes_estimate_fmt(
            &model.cfg,
            trained,
            false,
            SPILL_UBATCH,
            KvAlign::NONE,
            DType::F16,
            DType::F16,
        );
        let half_mib = cache / 2 / MIB;
        let legs: [(&str, u64, ConfigEdit); 2] = [
            (
                "capped at half the cache",
                u64::MAX,
                Box::new(move |c: &mut EngineConfig| {
                    c.kv.overflow = true;
                    c.kv.overflow_vram_mb = Some(half_mib);
                }),
            ),
            (
                "spilled by the room",
                0,
                Box::new(|c: &mut EngineConfig| c.kv.overflow = true),
            ),
        ];
        for (name, limit, edit) in legs {
            let run = || -> Result<(), String> {
                let limit = if limit == 0 {
                    settled_use(reader) + B12_ROOM
                } else {
                    limit
                };
                let (logits, ids, counts) = leg(limit, &*edit)?;
                ensure(counts.host_bytes > 0 && counts.vram_bytes > 0, || {
                    format!("{name}: not a partial spill: {counts:?}")
                })?;
                same_result(name, (&logits, &ids), (&want_logits, &want_ids))
            };
            retry_if_moved(name, run).unwrap_or_else(|e| panic!("{e}"));
        }
    }

    /// What `kv.overflow` cannot serve is refused before a weight is uploaded, with the sizes: an
    /// explicit window on a device whose room, with the whole cache spilled, still leaves the
    /// streamed weights less than the streaming floor (Qwen3-0.6B at 500 MiB of room). On a
    /// unified-memory device, where nothing spills, the refusal is the one without the flag.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn overflow_refuses_what_cannot_stream_before_the_load() {
        let Some(path) = qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B is not in the HF cache");
            return;
        };
        let Some(reader) = reader() else {
            return;
        };
        let unified = reader.capabilities().unified_memory;
        let want = 4096;
        let run = || -> Result<(), String> {
            let limit = settled_use(reader) + 500 * MIB;
            let model = SeamModel::load_with(&path, None, overflow_cfg(limit, Some(want), None))
                .expect("model load");
            let err = match model.vulkan_session(want) {
                Err(e) => e.to_string(),
                Ok(mut sess) => {
                    // The room plus what the backend holds that nothing uses, on both sides: the
                    // refusal releases that before it refuses, which a bare room reads as taken.
                    let room = |be: &infr_vulkan::VulkanBackend| be.alloc_room() + be.vram().held;
                    let before = room(&sess.be);
                    let err = match model.generate_vulkan_session(&mut sess, "Hi", 1, None, |_| {})
                    {
                        Ok(_) => return Err(format!("{want} ran at 500 MiB of room")),
                        Err(e) => e.to_string(),
                    };
                    let after = room(&sess.be);
                    ensure(after + SETTLE_SLACK >= before, || {
                        format!("the refusal came after {} bytes were taken", before - after)
                    })?;
                    err
                }
            };
            eprintln!("{err}");
            let wording = if unified {
                format!("context {want} cannot be served on this device")
            } else {
                "even with its whole KV cache".to_string()
            };
            ensure(
                err.contains(&wording) && (err.contains(" GB") || err.contains(" GiB")),
                || format!("not the refusal with the sizes: {err}"),
            )
        };
        retry_if_moved("the window that cannot stream", run).unwrap_or_else(|e| panic!("{e}"));
    }

    /// The room above what is in use, in bytes, at which a backend holds what `need` prices, read
    /// off one limited backend: the probe's room plus `need` less the room the backend reports.
    /// The probe loads `path` under `kv.overflow` with the chunk pinned and `want` tokens (and
    /// `kv` as the cache format, when given); `need` is handed the model, the backend, the weights
    /// at the least the arena commits for them and the upload staging past the reserve
    /// (`resident_load_held`). The
    /// probe's room is held to what the device has free, since a limit past it caps nothing and the
    /// backend would hold less than the room the sum assumes.
    fn room_for_need(
        path: &std::path::Path,
        reader: &infr_vulkan::VulkanBackend,
        want: usize,
        kv: Option<DType>,
        need: impl FnOnce(&SeamModel, &infr_vulkan::VulkanBackend, u64, u64) -> u64,
    ) -> u64 {
        const PROBE_ROOM: u64 = 2048 * MIB;
        let used = settled_use(reader);
        let probe_room = PROBE_ROOM.min(reader.driver_vram().available);
        let limit = used + probe_room;
        let model = SeamModel::load_with(path, None, overflow_cfg(limit, Some(want), kv))
            .expect("model load");
        let vk = open_backend(None, model.ecfg.clone()).expect("backend");
        let _scope = crate::seam::enter_backend_scope(&vk);
        let (held, staging) =
            crate::seam::resident_load_held(&vk, &model.gguf, &model.cfg, &model.ecfg);
        let need = need(&model, &vk, held, staging);
        (probe_room + need).saturating_sub(vk.alloc_room())
    }

    /// The room above what is in use, in bytes, at which a backend holds the loaded weights, the
    /// spill reserve at `want` tokens, the second slot's logits row and one and a half f16 caches
    /// of `want` tokens: one cache fits whole beside the weights, with about half a cache to
    /// spare, and two do not. Priced as placement prices it after the load, so without the upload
    /// staging, which the load frees before the caches are placed. See [`room_for_need`].
    fn two_slot_spill_room(
        path: &std::path::Path,
        reader: &infr_vulkan::VulkanBackend,
        want: usize,
    ) -> u64 {
        room_for_need(
            path,
            reader,
            want,
            Some(DType::F16),
            |model, vk, weights, _staging| {
                let reserve = kv_spill_reserve(
                    &model.cfg,
                    &model.ecfg,
                    want,
                    SPILL_UBATCH,
                    false,
                    crate::seam::backend_post_kv_reserve(vk),
                );
                let cache = kv_bytes_estimate_fmt(
                    &model.cfg,
                    want,
                    false,
                    SPILL_UBATCH,
                    KvAlign::of(vk),
                    DType::F16,
                    DType::F16,
                );
                let caches = cache + cache / 2;
                weights + reserve + extra_slot_logits_rows(&model.cfg, 2) + caches
            },
        )
    }

    /// Two serve slots on one backend under `kv.overflow`, with an f16 window per slot that one
    /// cache holds beside the weights and two do not (the room is [`two_slot_spill_room`]; the
    /// test skips where the device does not have that much free). The engine opens with at least a
    /// whole cache's buffers in device memory (the first slot's, which the ladder serves whole and
    /// allocates first, with no reserve; the backend's tally does not say which slot a buffer
    /// belongs to), the second slot's fork spills past the one spill reserve the backend holds,
    /// the room left after both is at least that reserve, and both slots then run the spill prompt
    /// at once, taking turns on the GPU. One reserve serves every slot because the slots take
    /// turns step by step (`sampling::StepGate`), and a step's activations are released with it.
    /// The room is derived, not a fixed constant, and the premise is read off the placement itself.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn overflow_spills_a_second_slot_past_the_reserve() {
        let Some(path) = qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B is not in the HF cache");
            return;
        };
        let Some(reader) = reader() else {
            return;
        };
        if reader.capabilities().unified_memory {
            eprintln!("skip: nothing spills on a unified-memory device");
            return;
        }
        let want = 4096;
        let room = two_slot_spill_room(&path, reader, want);
        if let Err(why) = device_holds(reader, room) {
            eprintln!("skip: {why}");
            return;
        }
        let run = || -> Result<(), String> {
            let limit = settled_use(reader) + room;
            let two_slot_cfg = overflow_cfg(limit, Some(want), Some(DType::F16));
            let model = SeamModel::load_with(&path, None, two_slot_cfg).expect("model load");
            let cfg = model.cfg.clone();
            let ecfg = model.ecfg.clone();
            let engine =
                crate::parallel::ParallelSeam::new(model, 2, Some(SizeSpec::Bytes(want as u64)))
                    .map_err(|e| format!("the two-slot engine did not open: {e}"))?;
            let be = engine.backend();
            let placed = be.kv_spill_counts();
            let reserve = kv_spill_reserve(
                &cfg,
                &ecfg,
                want,
                SPILL_UBATCH,
                false,
                crate::seam::backend_post_kv_reserve(be),
            );
            let left = be.alloc_room();
            eprintln!(
                "two slots of {want}: {placed:?}; {left} left, reserve {reserve}, room {room}"
            );
            ensure(placed.host_bytes > 0, || {
                format!("nothing spilled: {placed:?}")
            })?;
            // The forks' spill is announced at startup (slot 0's own is reported by the backend
            // before them), naming the PCIe cost and the way to refuse instead.
            let note = engine.fork_spill_note();
            ensure(
                note.is_some_and(|n| n.contains("PCIe") && n.contains("INFR_KV_OVERFLOW=0")),
                || format!("the forks spilled and said nothing: {note:?}"),
            )?;
            ensure(placed.vram_bufs >= 2 * cfg.n_layer as u64, || {
                format!("less than a whole cache in device memory: {placed:?}")
            })?;
            ensure(left + RESIDUAL_SLACK * placed.vram_bufs >= reserve, || {
                format!("the slots left {left} bytes free, short of the reserve {reserve}")
            })?;
            let greedy = crate::sampling::RequestSampling {
                temp: Some(0.0),
                ..Default::default()
            };
            let prompt = long_prompt(SPILL_PROMPT_WORDS);
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..2)
                    .map(|_| {
                        let req = engine.request_ctx(greedy.clone());
                        let (engine, prompt) = (&engine, &prompt);
                        s.spawn(move || engine.generate(prompt, SPILL_DECODE, None, &req, |_| {}))
                    })
                    .collect();
                handles.into_iter().try_for_each(|h| {
                    let stats = h
                        .join()
                        .expect("sequence thread")
                        .map_err(|e| format!("a slot's run failed: {e}"))?;
                    ensure(stats.n_gen > 0, || "a slot decoded nothing".to_string())
                })
            })
        };
        retry_if_moved("two slots", run).unwrap_or_else(|e| panic!("{e}"));
    }

    /// How far below the room where placement's spill rung keeps the weights resident the
    /// streamed-spill test runs. Measured on the RX 7900 XTX on 2026-11-25 with Qwen3-1.7B: the
    /// rung took the weights resident from about 1940 MiB of room, and the arenas held their floor
    /// with the whole cache spilled down to about 1810.
    const STREAM_SPILL_BELOW_RESIDENT: u64 = 64 * MIB;

    /// The room above what is in use, in MiB, at which placement's spill rung would keep the model
    /// at `path` resident with `want` tokens spilled, priced as the rung prices it: the weights at
    /// the least the arena commits for them and the upload staging past the reserve
    /// (`resident_load_held`), and the spill reserve at the spilled chunk. Read off one limited
    /// backend: what its room holds less
    /// what the rung needs. The probe's room is held to what the device has free, since a limit
    /// past it caps nothing and the backend would hold less than the room the sum assumes.
    fn spill_resident_room(
        path: &std::path::Path,
        reader: &infr_vulkan::VulkanBackend,
        want: usize,
    ) -> u64 {
        room_for_need(path, reader, want, None, |model, vk, held, staging| {
            let ubatch = crate::seam::spill_ubatch(&model.ecfg);
            held + staging
                + kv_spill_reserve(
                    &model.cfg,
                    &model.ecfg,
                    want,
                    ubatch,
                    false,
                    crate::seam::backend_post_kv_reserve(vk),
                )
        }) / MIB
    }

    /// A model whose weights do not fit the device even without its cache streams them, with the
    /// whole cache in system RAM, when the cache would leave the streaming arenas less than their
    /// floor: Qwen3-1.7B under `kv.overflow`, its trained window set explicitly, the spill prompt
    /// and a short decode, at [`STREAM_SPILL_BELOW_RESIDENT`] below the room where the weights
    /// would stay resident ([`spill_resident_room`]). Skips, saying so, where that room leaves the
    /// arenas short of their floor too (no streamed spill exists between the two on that device),
    /// and where the device does not have that room free ([`device_holds`]). Not on a
    /// unified-memory device, where nothing spills.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn overflow_streams_weights_beside_a_wholly_spilled_cache() {
        let Some(path) =
            crate::util::test_hub_gguf("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_K_M.gguf")
        else {
            eprintln!("skip: Qwen3-1.7B is not in the HF cache");
            return;
        };
        let Some(reader) = reader() else {
            return;
        };
        if reader.capabilities().unified_memory {
            eprintln!("skip: nothing spills on a unified-memory device");
            return;
        }
        let want = SeamModel::load_with(&path, None, overflow_cfg(u64::MAX, None, None))
            .expect("model load")
            .cfg
            .n_ctx_train;
        let resident = spill_resident_room(&path, reader, want);
        let room = resident * MIB - STREAM_SPILL_BELOW_RESIDENT;
        eprintln!(
            "weights resident from {resident} MiB of room; running at {} MiB",
            room / MIB
        );
        if let Err(why) = device_holds(reader, room) {
            eprintln!("skip: {why}");
            return;
        }
        let run = || -> Result<bool, String> {
            let limit = settled_use(reader) + room;
            let model = SeamModel::load_with(&path, None, overflow_cfg(limit, Some(want), None))
                .expect("model load");
            let ran = match spilled_run(&model, |m| m.vulkan_session(want)) {
                Err(e) if e.contains("below the streaming floor") => {
                    eprintln!("skip: no streamed spill below the resident room here: {e}");
                    return Ok(false);
                }
                ran => ran?,
            };
            ensure(ran.ctx == want, || {
                format!("asked {want}, served {}", ran.ctx)
            })?;
            ensure(ran.streamed, || "the weights did not stream".to_string())?;
            ensure(
                ran.counts.host_bytes > 0 && ran.counts.vram_bytes == 0,
                || format!("not a whole spill: {:?}", ran.counts),
            )?;
            Ok(true)
        };
        retry_if_moved("the streamed spill", run).unwrap_or_else(|e| panic!("{e}"));
    }

    /// Set in the child process [`a_streamed_spill_is_priced_before_an_automatic_host_tier`] runs
    /// itself in, under a host memory limit.
    const SPILL_BESIDE_TIER_CHILD: &str = "INFR_TEST_SPILL_BESIDE_TIER_CHILD";

    /// The line the child prints when it ran the whole check, which the parent requires.
    const SPILL_BESIDE_TIER_RAN: &str = "spill beside tier: the child ran the check";

    /// The prefix of the line the child prints, with the reason, when it skipped.
    const SPILL_BESIDE_TIER_SKIP: &str = "spill beside tier: the child skipped: ";

    /// The memory limit of the child's cgroup: what makes the host's spare memory small enough for
    /// a spilled Qwen3-1.7B window to need most of it, on a machine with far more free.
    const SPILL_BESIDE_TIER_HOST: u64 = 8 << 30;

    /// How much of what the host can spare the child leaves to the weights' host tier beside the
    /// spill: the automatic arena it should build, above `infr_core::hostmem`'s worth-building
    /// floor, and the drift in host memory between the child's reading and placement's it absorbs
    /// (half of a drop in available memory comes off the spare).
    const SPILL_BESIDE_TIER_ARENA: u64 = 512 * MIB;

    /// Plan 15 R0: a session whose weights stream with the whole cache in system RAM
    /// (`kv.overflow`) prices the spill before the weights' automatic host tier, so a spill that
    /// fits what the host can spare loads beside an arena sized from what it leaves. Qwen3-1.7B,
    /// as [`overflow_streams_weights_beside_a_wholly_spilled_cache`] runs it, at the window whose
    /// spill leaves [`SPILL_BESIDE_TIER_ARENA`] of the spare, where sizing the arena first takes the
    /// spill's room and refuses the load. The host's memory is made small by running the test
    /// again in a child process under a cgroup limit (`systemd-run --user --scope`,
    /// [`SPILL_BESIDE_TIER_HOST`]); skips, saying so, where that cannot start, where the limit does
    /// not reach the host-memory probe, or where the device does not have the room the window runs
    /// at free ([`device_holds`]). Not on a unified-memory device, where nothing spills. The
    /// parent passes only when the child says it ran the check ([`SPILL_BESIDE_TIER_RAN`]), and
    /// reports a child's skip as a skip.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn a_streamed_spill_is_priced_before_an_automatic_host_tier() {
        const NAME: &str = "seam::model::vram_limit_tests::tests::\
                            a_streamed_spill_is_priced_before_an_automatic_host_tier";
        let Some(path) =
            crate::util::test_hub_gguf("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_K_M.gguf")
        else {
            eprintln!("skip: Qwen3-1.7B is not in the HF cache");
            return;
        };
        if std::env::var_os(SPILL_BESIDE_TIER_CHILD).is_none() {
            let exe = std::env::current_exe().expect("the test binary");
            let limit = format!("MemoryMax={SPILL_BESIDE_TIER_HOST}");
            let out = std::process::Command::new("systemd-run")
                .args(["--user", "--scope", "--quiet", "-p", &limit, "--"])
                .arg(exe)
                .args([NAME, "--exact", "--include-ignored", "--nocapture"])
                .args(["--test-threads", "1"])
                .env(SPILL_BESIDE_TIER_CHILD, "1")
                .stdin(std::process::Stdio::null())
                .output();
            let out = match out {
                Ok(out) => out,
                Err(e) => {
                    eprintln!("skip: systemd-run did not start ({e}), so no host limit");
                    return;
                }
            };
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            eprintln!("child stdout:\n{stdout}\nchild stderr:\n{stderr}");
            assert!(
                !stdout.contains("running 0 tests"),
                "the child's filter {NAME} matched no test"
            );
            if let Some(reason) = stderr
                .lines()
                .find_map(|l| l.strip_prefix(SPILL_BESIDE_TIER_SKIP))
            {
                eprintln!("skip: the child under {limit} skipped: {reason}");
                return;
            }
            if stdout.contains("running 1 test") {
                assert!(
                    stdout.contains("test result: ok. 1 passed")
                        && stderr.lines().any(|l| l == SPILL_BESIDE_TIER_RAN),
                    "the child under {limit} failed, or passed without running the check: {}",
                    out.status
                );
                return;
            }
            eprintln!(
                "skip: systemd-run did not start the child under {limit}: {}",
                out.status
            );
            return;
        }
        let skip = |reason: &str| eprintln!("{SPILL_BESIDE_TIER_SKIP}{reason}");
        let Some(reader) = reader() else {
            skip("no Vulkan backend opened on the test environment's device");
            return;
        };
        if reader.capabilities().unified_memory {
            skip("nothing spills on a unified-memory device");
            return;
        }
        // `MemoryMax` is ignored where the user's systemd does not delegate the memory
        // controller; the probe then reads the whole host, and nothing here would mean anything.
        match infr_plat::mem::available() {
            Some(a)
                if a.source == infr_plat::mem::Source::LinuxCgroupClamped
                    && a.bytes <= SPILL_BESIDE_TIER_HOST => {}
            other => {
                skip(&format!(
                    "the cgroup limit did not reach the host-memory probe ({other:?}); is the \
                     memory controller delegated to the user's systemd?"
                ));
                return;
            }
        }
        let probe = SeamModel::load_with(&path, None, overflow_cfg(u64::MAX, None, None))
            .expect("model load");
        let trained = probe.cfg.n_ctx_train;
        let align = KvAlign::of(reader);
        let (k, v) = (DType::F16, DType::F16);
        let ring = crate::seam::placement_ring(&probe.cfg, &probe.ecfg, k, v);
        // The whole cache in system RAM, as placement prices a streamed spill.
        let host_part = |ctx: usize| {
            kv_spill_split(
                &probe.cfg,
                ctx,
                ring,
                SPILL_UBATCH,
                align,
                k,
                v,
                1,
                0,
                0,
                None,
            )
            .host
        };
        // The streamed weights, near enough to say whether an arena sized before the spill takes
        // its room: every layer tensor.
        let streamable: u64 = infr_core::WeightSource::tensors(&probe.gguf)
            .iter()
            .filter(|t| t.name.starts_with("blk."))
            .map(|t| t.nbytes as u64)
            .sum();
        let available = infr_core::hostmem::available_bytes().expect("a host-memory probe");
        let spare = infr_core::hostmem::spare_bytes(available, 0);
        let target = spare.saturating_sub(SPILL_BESIDE_TIER_ARENA);
        // The longest window whose spill is at most the target.
        let want = {
            let (mut lo, mut hi) = (MIN_SESSION_CTX, trained);
            assert!(
                host_part(lo) <= target && host_part(hi) > target,
                "{available} bytes available: no window between {lo} and {hi} spills {target}"
            );
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if host_part(mid) <= target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        let spill = host_part(want);
        let old_arena = spare.min(streamable);
        eprintln!(
            "{available} bytes available, {spare} spare; ctx {want} spills {spill}; an arena sized \
             first would take {old_arena} and leave {}",
            infr_core::hostmem::spare_bytes(available, old_arena)
        );
        assert!(
            infr_core::hostmem::spare_bytes(available, old_arena) < spill,
            "this window would load with the arena sized first: it tests nothing"
        );
        drop(probe);
        let resident = spill_resident_room(&path, reader, want);
        let room = resident * MIB - STREAM_SPILL_BELOW_RESIDENT;
        if let Err(why) = device_holds(reader, room) {
            skip(&why);
            return;
        }
        let run = || -> Result<(), String> {
            let limit = settled_use(reader) + room;
            let mut cfg = overflow_cfg(limit, Some(want), None);
            // This case is the whole cache in system RAM, as the test above says. The room a
            // small-heap device's reserves leave can now hold a buffer or two, so pin the
            // diagnostic cap at 0 (`kv.overflow_vram_mb`) and keep the cache off the device.
            std::sync::Arc::get_mut(&mut cfg)
                .expect("a fresh config")
                .kv
                .overflow_vram_mb = Some(0);
            let model = SeamModel::load_with(&path, None, cfg).expect("model load");
            let ran = spilled_run(&model, |m| m.vulkan_session(want))?;
            ensure(ran.ctx == want, || {
                format!("asked {want}, served {}", ran.ctx)
            })?;
            ensure(ran.streamed, || "the weights did not stream".to_string())?;
            ensure(
                ran.counts.vram_bytes == 0 && ran.counts.host_bytes == spill,
                || {
                    format!(
                        "placement priced {spill} bytes in system RAM: {:?}",
                        ran.counts
                    )
                },
            )
        };
        retry_if_moved("the spill beside the host tier", run).unwrap_or_else(|e| panic!("{e}"));
        eprintln!("{SPILL_BESIDE_TIER_RAN}");
    }

    /// The device room the paged-default-context tests limit to: below Qwen3-30B-A3B's 17.28 GiB
    /// footprint, above its 0.93 GiB of always-resident weights plus a paged expert tier.
    const PAGED_ROOM: u64 = 10 << 30;

    /// The device room the streamed-default-context tests limit to: below Qwen3-8B Q6_K's 6.28
    /// GiB footprint, above its always-resident weights plus the dense streaming arenas and a
    /// usable window.
    const STREAMED_ROOM: u64 = 3 << 30;

    /// The refusal retake's footprint flag: only the streamed-layers branch prices the layer-major
    /// residual stream the post-load re-clamp prices. A paged MoE keeps its dense half chunk-major,
    /// and the resident retake follows `preload_held`. This is the flag `clamp_default_ctx` hands
    /// `refuse_unhostable_ctx` (and so `preload_spill_split`).
    #[test]
    fn only_the_streamed_retake_prices_the_residual_stream() {
        assert!(super::super::PreloadRetake::StreamedLayers.streams());
        assert!(!super::super::PreloadRetake::Resident.streams());
        assert!(!super::super::PreloadRetake::PagedExperts.streams());
    }

    /// A default context the whole footprint leaves no usable cache for is still servable when the
    /// model's expert banks can page, and the default-context fit now prices that before it
    /// refuses (`SeamModel::paged_preload_fit`). Qwen3-30B-A3B at the 10 GiB room: pricing every
    /// expert resident leaves 0 tokens (the refusal B-VRAM-LIMIT-REFUSES-STREAM saw), while
    /// pricing what stays resident beside the pager's arenas and upload ring leaves a usable
    /// window.
    ///
    /// The paged fit is priced exactly as `paged_load_held` prices it: the resident tensors the
    /// binder does not page (`moe_bank_pages`, the arena floor's units), the pager's arena floor
    /// and upload ring, the upload staging past the reserve and the post-load reserve.
    ///
    /// GPU-free: the arithmetic only, from the model's real geometry.
    #[test]
    fn a_paged_expert_tier_leaves_a_usable_default_context() {
        let Some(path) = qwen3_30b() else {
            eprintln!("skip: Qwen3-30B-A3B is not in the HF cache");
            return;
        };
        let g = Gguf::open(&path).expect("open Qwen3-30B-A3B");
        let cfg = crate::Config::from_gguf(&g).expect("its config");
        let ec = crate::EngineConfig::default();
        let fp = crate::weights::weight_footprint(&g);
        assert!(fp.expert > fp.dense, "not an expert-heavy MoE: {fp:?}");
        let floor = crate::seam::moe_page_floor(&g, &cfg).expect("pageable expert banks");
        assert!(
            floor > 0 && floor < fp.expert,
            "a {floor}-byte pager floor against {} expert bytes",
            fp.expert
        );
        // The binder pages an expert bank in a model layer and nothing else; a bank past the
        // model's layers is uploaded resident, so the fit must price it there.
        assert!(crate::seam::moe_bank_pages(
            "blk.0.ffn_gate_exps.weight",
            &cfg
        ));
        assert!(!crate::seam::moe_bank_pages("blk.0.attn_q.weight", &cfg));
        assert!(!crate::seam::moe_bank_pages(
            &format!("blk.{}.ffn_gate_exps.weight", cfg.n_layer),
            &cfg
        ));
        // A Vulkan load's `weight_load_cost`, whose `staging` is the 4 x 32 MiB upload ring.
        let cost = infr_vulkan::WeightLoadCost {
            align: 256,
            block_min: 64 << 20,
            staging: (4 * 32) << 20,
        };
        let reserve = crate::seam::POST_KV_DEVICE_RESERVE;
        let vram = infr_vulkan::VramInfo {
            total: PAGED_ROOM,
            available: PAGED_ROOM - MIB,
            live: false,
            uma: false,
            limited_from: Some(PAGED_ROOM),
            configured_limit: Some(PAGED_ROOM),
            ..Default::default()
        };
        let fit = |held: u64| {
            crate::seam::kv_fit_ctx_for(
                &cfg,
                &ec,
                held,
                &vram,
                KvAlign::NONE,
                DType::F16,
                DType::F16,
            )
            .expect("an attention model")
        };
        // The upload staging a fit holds back beside the reserve (`staging_past_reserve`).
        let staging = crate::seam::staging_past_reserve(cost.staging, reserve);
        // The resident fit: every tensor, as the arena commits them plus pre-load overhead, plus
        // staging and reserve.
        let resident_units =
            crate::seam::weight_upload_units(&g, &cfg, &ec, true, infr_core::Exl3Weights::Refused);
        let resident = fit(crate::seam::with_preload_weight_overhead(
            crate::seam::weight_arena_floor(&resident_units, cost),
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        )
        .saturating_add(staging)
        .saturating_add(reserve));
        // The paged fit: exactly `paged_load_held`'s bytes, at the session's chunk only — the one
        // the paged placement prices (`SeamModel::paged_preload_fit`).
        let paged_units = crate::seam::weight_upload_units_of(
            &g,
            &cfg,
            &ec,
            true,
            infr_core::Exl3Weights::Refused,
            |name| !crate::seam::moe_bank_pages(name, &cfg),
        );
        let pager_min = floor.saturating_add(crate::seam::pager_ring_over(
            floor,
            ec.paging.ring,
            crate::seam::moe_max_slot(&g, &cfg),
        ));
        let paged_held = crate::seam::with_preload_weight_overhead(
            crate::seam::weight_arena_floor(&paged_units, cost),
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        )
        .saturating_add(crate::seam::with_preload_weight_overhead(
            pager_min,
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        ))
        .saturating_add(staging)
        .saturating_add(reserve);
        let paged = crate::seam::paged_fit_ctx(
            &cfg,
            &ec,
            paged_held,
            &vram,
            KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
        .expect("an attention model");
        eprintln!(
            "{} expert + {} dense bytes: resident fit {resident}, paged fit {paged} \
             ({} held)",
            fp.expert, fp.dense, paged_held
        );
        assert!(
            resident < MIN_SESSION_CTX,
            "pricing every expert resident leaves {resident} tokens, not the refusal this test \
             guards"
        );
        assert!(
            paged >= MIN_SESSION_CTX,
            "pricing the resident weights, the {floor}-byte pager floor and the pager's ring \
             leaves only {paged} tokens"
        );
    }

    /// A dense default context the whole footprint leaves no usable cache for is still servable
    /// when the model's per-layer weights can stream, and the default-context fit now prices that
    /// before it refuses (`SeamModel::streamed_preload_fit`). Qwen3-8B Q6_K at the 3 GiB room:
    /// pricing its 6.28 GiB resident leaves 0 tokens (the refusal B-VRAM-LIMIT-REFUSES-STREAM saw
    /// for the dense half), while pricing what stays resident beside the streaming arenas leaves a
    /// usable window.
    ///
    /// The streamed fit is priced exactly as `dense_stream_load_held` prices it: the tensors no
    /// streamable group covers (`dense_stream_groups`, at their arena floor), the arenas' slot
    /// floor and upload ring (widened to the largest slot), the upload staging past the reserve
    /// and the post-load reserve. GPU-free: the arithmetic only, from the model's real geometry.
    #[test]
    fn a_streamed_dense_tier_leaves_a_usable_default_context() {
        let Some(path) = qwen3_8b() else {
            eprintln!("skip: Qwen3-8B is not in the HF cache");
            return;
        };
        let g = Gguf::open(&path).expect("open Qwen3-8B");
        let cfg = crate::Config::from_gguf(&g).expect("its config");
        assert!(cfg.moe.is_none(), "Qwen3-8B is not a dense model");
        let ec = crate::EngineConfig::default();
        let fp = crate::weights::weight_footprint(&g);
        let groups = crate::seam::dense_stream_groups(&g, &cfg, &ec, true);
        assert!(
            !groups.is_empty(),
            "Qwen3-8B has no streamable weight group"
        );
        let pools = crate::seam::dense_stream_pools(&groups);
        let floor = crate::seam::dense_stream_floor(&pools);
        let max_slot = crate::seam::dense_stream_max_slot(&pools);
        assert!(
            floor > 0 && floor < fp.total(),
            "a {floor}-byte arena floor against {} weight bytes",
            fp.total()
        );
        // A Vulkan load's `weight_load_cost`, whose `staging` is the 4 x 32 MiB upload ring.
        let cost = infr_vulkan::WeightLoadCost {
            align: 256,
            block_min: 64 << 20,
            staging: (4 * 32) << 20,
        };
        let reserve = crate::seam::POST_KV_DEVICE_RESERVE;
        // The upload staging a fit holds back beside the reserve (`staging_past_reserve`).
        let staging = crate::seam::staging_past_reserve(cost.staging, reserve);
        let vram = infr_vulkan::VramInfo {
            total: STREAMED_ROOM,
            available: STREAMED_ROOM - MIB,
            live: false,
            uma: false,
            limited_from: Some(STREAMED_ROOM),
            configured_limit: Some(STREAMED_ROOM),
            ..Default::default()
        };
        let fit = |held: u64| {
            crate::seam::kv_fit_ctx_for(
                &cfg,
                &ec,
                held,
                &vram,
                KvAlign::NONE,
                DType::F16,
                DType::F16,
            )
            .expect("an attention model")
        };
        // The resident fit: every tensor, as the arena commits them plus pre-load overhead, plus
        // staging and reserve.
        let resident_units =
            crate::seam::weight_upload_units(&g, &cfg, &ec, true, infr_core::Exl3Weights::Refused);
        let resident = fit(crate::seam::with_preload_weight_overhead(
            crate::seam::weight_arena_floor(&resident_units, cost),
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        )
        .saturating_add(staging)
        .saturating_add(reserve));
        // The streamed fit: exactly `dense_stream_load_held`'s bytes.
        let streamed: std::collections::HashSet<&str> = groups
            .iter()
            .flat_map(|grp| grp.comps.iter().map(String::as_str))
            .collect();
        let streamed_units = crate::seam::weight_upload_units_of(
            &g,
            &cfg,
            &ec,
            true,
            infr_core::Exl3Weights::Refused,
            |name| !streamed.contains(name),
        );
        let resident_floor = crate::seam::with_preload_weight_overhead(
            crate::seam::weight_arena_floor(&streamed_units, cost),
            infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
        );
        let ring = crate::seam::pager_ring_over(floor, ec.paging.ring, max_slot);
        let streamed_held = resident_floor
            .saturating_add(crate::seam::with_preload_weight_overhead(
                floor.saturating_add(ring),
                infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP,
            ))
            .saturating_add(staging)
            .saturating_add(reserve);
        let streamed_fit = crate::seam::dense_stream_fit_ctx(
            &cfg,
            &ec,
            streamed_held,
            &vram,
            KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
        .expect("an attention model");
        // The rung the fit was admitted at, and the grant placement prices once it is pinned:
        // the streaming budget at that rung must still hold the arenas' slot floor.
        let rung = crate::seam::dense_stream_fit_rung(
            &cfg,
            &ec,
            streamed_held,
            streamed_fit,
            &vram,
            KvAlign::NONE,
            DType::F16,
            DType::F16,
        )
        .expect("the streamed fit holds at a rung");
        let grant = crate::seam::dense_stream_budget_at(
            &cfg,
            &ec,
            resident_floor,
            staging,
            &vram,
            streamed_fit,
            rung,
            KvAlign::NONE,
            DType::F16,
            DType::F16,
        );
        let ring_grant = crate::seam::pager_ring_bytes(grant, ec.paging.ring, max_slot);
        assert!(
            grant.saturating_sub(ring_grant) >= floor,
            "the grant at the fit's {rung}-row rung is {grant} bytes, less a {ring_grant}-byte \
             ring: not the {floor}-byte arena floor the fit held back"
        );
        eprintln!(
            "{} weight bytes: resident fit {resident}, streamed fit {streamed_fit} \
             ({streamed_held} held: {resident_floor} resident + {floor} arena floor + {ring} ring \
             + {staging} staging + {reserve} reserve)",
            fp.total()
        );
        assert!(
            resident < MIN_SESSION_CTX,
            "pricing every weight resident leaves {resident} tokens, not the refusal this test \
             guards"
        );
        assert!(
            streamed_fit >= MIN_SESSION_CTX,
            "pricing the resident weights, the {floor}-byte arena floor (widest slot {max_slot}, \
             {ring}-byte ring), the {staging}-byte staging and the {reserve}-byte reserve leaves \
             only {streamed_fit} tokens against a {streamed_held}-byte held total"
        );
    }

    /// The regression B-VRAM-LIMIT-REFUSES-STREAM reports: a model larger than the device at
    /// `INFR_VRAM_LIMIT` is refused at its DEFAULT context instead of streamed, while an explicit
    /// `--ctx` of the same model pages and runs. Qwen3-30B-A3B at [`PAGED_ROOM`] opens and
    /// generates with its expert banks paged, the same way the explicit window does, and its
    /// default window is at least [`MIN_SESSION_CTX`].
    ///
    /// Heavy (loads a 17 GiB model twice, sequentially) and model-gated: run it with
    /// `--include-ignored` on a GPU box that has the model.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn default_ctx_pages_a_model_past_the_limit_instead_of_refusing() {
        let Some(path) = qwen3_30b() else {
            eprintln!("skip: Qwen3-30B-A3B is not in the HF cache");
            return;
        };
        let Some(reader) = reader_with_room(PAGED_ROOM) else {
            return;
        };
        let run = || -> Result<(), String> {
            let used = settled_use(reader);
            let model = load(&path, used + PAGED_ROOM, None);
            let mut default = model
                .vulkan_session_default()
                .map_err(|e| format!("the default session was refused instead of streamed: {e}"))?;
            ensure(default.max_ctx >= MIN_SESSION_CTX, || {
                format!("the default session opened with {} tokens", default.max_ctx)
            })?;
            model
                .generate_vulkan_session(&mut default, "The capital of France is", 4, None, |_| {})
                .map_err(|e| format!("the default session did not run: {e}"))?;
            ensure(default.be.moe_paged(), || {
                "the default session kept every expert resident".to_string()
            })?;
            // The post-load re-clamp's window, not only the pre-load clamp's: a re-clamp that
            // cut the accepted context below the minimum would refuse here.
            let ctx = slot(&default).1.max_ctx;
            ensure(ctx >= MIN_SESSION_CTX, || {
                format!(
                    "the re-clamp left a {ctx}-token slot (the clamp opened {})",
                    default.max_ctx
                )
            })?;
            eprintln!(
                "default ctx {ctx} (clamped to {}): experts paged, 4 tokens decoded",
                default.max_ctx
            );
            drop(default);

            let mut explicit = model
                .vulkan_session(4096)
                .map_err(|e| format!("the explicit 4096-token session did not open: {e}"))?;
            model
                .generate_vulkan_session(&mut explicit, "The capital of France is", 4, None, |_| {})
                .map_err(|e| format!("the explicit session did not run: {e}"))?;
            ensure(explicit.be.moe_paged(), || {
                "the explicit session kept every expert resident".to_string()
            })
        };
        retry_if_moved("the paged default context", run).unwrap_or_else(|e| panic!("{e}"));
    }

    /// The dense half of B-VRAM-LIMIT-REFUSES-STREAM: a model larger than the device at
    /// `INFR_VRAM_LIMIT` was refused at its DEFAULT context instead of streamed, while an explicit
    /// `--ctx` of the same model streamed and ran. Qwen3-8B Q6_K at [`STREAMED_ROOM`] opens and
    /// generates with its per-layer weights streamed, the same way the explicit window does, and
    /// its default window is at least [`MIN_SESSION_CTX`].
    ///
    /// Heavy (loads a 6.28 GiB model) and model-gated: run it with `--include-ignored` on a GPU box
    /// that has the model.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn default_ctx_streams_a_dense_model_past_the_limit_instead_of_refusing() {
        let Some(path) = qwen3_8b() else {
            eprintln!("skip: Qwen3-8B is not in the HF cache");
            return;
        };
        let Some(reader) = reader_with_room(STREAMED_ROOM) else {
            return;
        };
        let run = || -> Result<(), String> {
            let used = settled_use(reader);
            let model = load(&path, used + STREAMED_ROOM, None);
            let mut default = model
                .vulkan_session_default()
                .map_err(|e| format!("the default session was refused instead of streamed: {e}"))?;
            ensure(default.max_ctx >= MIN_SESSION_CTX, || {
                format!("the default session opened with {} tokens", default.max_ctx)
            })?;
            model
                .generate_vulkan_session(&mut default, "The capital of France is", 4, None, |_| {})
                .map_err(|e| format!("the default session did not run: {e}"))?;
            ensure(default.dense_pager_totals().is_some(), || {
                "the default session kept every layer resident".to_string()
            })?;
            // The post-load re-clamp's window, not only the pre-load clamp's: a re-clamp that
            // cut the accepted context below the minimum would refuse here.
            let ctx = slot(&default).1.max_ctx;
            ensure(ctx >= MIN_SESSION_CTX, || {
                format!(
                    "the re-clamp left a {ctx}-token slot (the clamp opened {})",
                    default.max_ctx
                )
            })?;
            eprintln!(
                "default ctx {ctx} (clamped to {}): layer weights streamed, 4 tokens decoded",
                default.max_ctx
            );
            Ok(())
        };
        retry_if_moved("the streamed default context", run).unwrap_or_else(|e| panic!("{e}"));
    }

    /// A default context whose PAGED fit lands just above [`MIN_SESSION_CTX`] is accepted by the
    /// pre-load clamp, and the post-load re-clamp keeps it: the room is chosen from the same
    /// arithmetic the engine's pre-load fit prices (`paged_load_held` for the held bytes,
    /// `paged_fit_ctx` at the session's chunk for the fit), and the generation — where the
    /// re-clamp runs, after the weights are resident — must reach its end.
    ///
    /// The re-clamp only shrinks, so this end-to-end run cannot separate the fit from the
    /// re-clamp's measurement on its own: on Qwen3-30B-A3B the arena floor's conservative estimate
    /// (tensors the run never uploads) absorbs the old budget's missed holdbacks. What this adds is
    /// the whole path at a room near the minimum, where a re-clamp refusal would arrive only after
    /// the full weight load; the fit-vs-measurement agreement is pinned arithmetically by
    /// `seam_helper_tests::the_pager_grant_leaves_the_fitted_context_its_room`. Heavy (loads the
    /// model once) and model-gated: run it with `--include-ignored` on a GPU box.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn a_paged_default_context_just_above_the_minimum_generates() {
        let Some(path) = qwen3_30b() else {
            eprintln!("skip: Qwen3-30B-A3B is not in the HF cache");
            return;
        };
        let Some(reader) = reader() else {
            return;
        };
        let g = Gguf::open(&path).expect("open Qwen3-30B-A3B");
        let cfg = crate::Config::from_gguf(&g).expect("its config");
        let ec = limited_cfg(u64::MAX, None);
        let (weights, staging) = crate::seam::paged_load_held(reader, &g, &cfg, &ec)
            .expect("Qwen3-30B-A3B's expert banks page");
        let held = weights
            .saturating_add(staging)
            .saturating_add(crate::seam::POST_KV_DEVICE_RESERVE);
        // The room that makes the paged default fit `target` tokens: the fit is monotone in the
        // allocator's room, so bisect it. Two minimums is just above `MIN_SESSION_CTX` and still
        // inside the band the staging-and-reserve overstatement used to cost.
        let target = 2 * MIN_SESSION_CTX;
        let align = crate::seam::KvAlign::of(reader);
        // Under the pins the engine's session runs with (`vulkan_session_default_on`): the
        // device's own chunk, any MoE chunk cap and its decode-logits pricing. Without them
        // `ubatch_rows` reads the process-wide 1024-row fallback on every device.
        let pins = std::sync::Arc::new(
            crate::seam::PlacementPins::for_model(
                &reader.capabilities(),
                &cfg,
                crate::seam::moe_experts_run_int8(reader),
            )
            .with_decode_logits_of(reader),
        );
        let scope = crate::seam::PlacementScope::enter(pins);
        let (k_fmt, v_fmt) = crate::seam::kv_fit_fmts(&cfg, &ec);
        // Priced as `SeamModel::paged_preload_fit` prices it: `paged_fit_ctx`, at the session's
        // chunk alone. The ladder fit (`kv_fit_ctx_for`) accepts a window at any shorter rung too,
        // so a room bisected with it can hold fewer tokens than it says where the default chunk is
        // tall (1024 rows on a discrete GPU).
        let vram_of = |room: u64| infr_vulkan::VramInfo {
            total: room,
            available: room,
            live: false,
            uma: false,
            ..Default::default()
        };
        let fit = |room: u64| {
            crate::seam::paged_fit_ctx(&cfg, &ec, held, &vram_of(room), align, k_fmt, v_fmt)
                .expect("an attention model")
        };
        let (mut lo, mut hi) = (1u64 << 30, 64u64 << 30);
        assert!(
            fit(lo) < target && fit(hi) >= target,
            "the paged fit never reaches {target} tokens: {} .. {}",
            fit(lo),
            fit(hi)
        );
        while hi - lo > MIB {
            let mid = lo + (hi - lo) / 2;
            if fit(mid) >= target {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let room = hi;
        // The bisection stops within one MiB of the smallest room that fits `target`, so the fit
        // there exceeds `target` by no more than one more MiB of room buys.
        let slack = fit(room + MIB) - fit(room);
        let engine_fit = fit(room);
        assert!(
            (target..=target + slack).contains(&engine_fit),
            "the bisected room of {room} bytes makes the engine's paged pre-load fit {engine_fit} \
             tokens, not within {slack} of the {target} the test sizes it for"
        );
        drop(scope);
        if let Err(why) = device_holds(reader, room) {
            eprintln!("skip: {why}");
            return;
        }
        let run = || -> Result<(), String> {
            let used = settled_use(reader);
            let model = load(&path, used + room, None);
            let mut default = model.vulkan_session_default().map_err(|e| {
                format!("the {target}-token paged default session was refused: {e}")
            })?;
            let clamped = default.max_ctx;
            ensure(clamped >= MIN_SESSION_CTX, || {
                format!("the clamp accepted only {clamped} tokens")
            })?;
            ensure(clamped <= target + slack, || {
                format!("the clamp opened {clamped} tokens, not just above the minimum ({target})")
            })?;
            model
                .generate_vulkan_session(&mut default, "Say hi.", 8, None, |_| {})
                .map_err(|e| {
                    format!(
                        "the {target}-token paged default session was refused after the load: {e}"
                    )
                })?;
            ensure(default.be.moe_paged(), || {
                "the default session kept every expert resident".to_string()
            })?;
            let ctx = slot(&default).1.max_ctx;
            ensure(ctx >= MIN_SESSION_CTX, || {
                format!("the re-clamp served {ctx} tokens (the clamp opened {clamped})")
            })?;
            eprintln!("paged fit {target}, clamped {clamped}, served {ctx}: 8 tokens decoded");
            Ok(())
        };
        retry_if_moved("the just-above-minimum paged default context", run)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    /// gemma-4-12b-it Q4_K_M, the largest dense model the GPU tests use, or `None` (saying so)
    /// when it is not in the HF cache. Not required by `INFR_TEST_REQUIRE_MODELS`: the gate runs
    /// without it on a box that lacks it.
    fn gemma4_12b() -> Option<std::path::PathBuf> {
        let found = infr_hub::Store::discover().ok().and_then(|s| {
            s.snapshot_file("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf")
        });
        if found.is_none() {
            eprintln!("skip: unsloth/gemma-4-12b-it-GGUF is not in the HF cache");
        }
        found
    }

    /// The (room in MiB, pinned chunk) pairs `auto_ctx_prefills_full_chunks_on_a_large_model`
    /// requires to run: every room at the default chunk, and every room but the tightest at a
    /// 1024-row chunk, which ran with windows of 1 241 to 3 072 tokens across runs here, on either
    /// side of the prompt.
    const LARGE_MODEL_MUST_RUN: [(u64, Option<usize>); 7] = [
        (9800, None),
        (10500, None),
        (11500, None),
        (12800, None),
        (10500, Some(1024)),
        (11500, Some(1024)),
        (12800, Some(1024)),
    ];

    /// More tokens than [`long_prompt`]`(1600)` tokenizes to on gemma-4 (1607 measured), with the
    /// tokens decoded after it.
    const PROMPT_TOKENS_MAX: usize = 1700;

    /// A prompt of `words` words, several prefill chunks long at any chunk height the sessions
    /// below run at.
    fn long_prompt(words: usize) -> String {
        let vocab = [
            "river", "mountain", "cloud", "seven", "blue", "market", "window", "paper", "engine",
        ];
        let body: Vec<&str> = (0..words)
            .map(|i| vocab[(i * 7 + i / 3) % vocab.len()])
            .collect();
        format!("Summarize this in one sentence: {}", body.join(" "))
    }

    /// The activation reserve as estimated in bytes ([`crate::seam::dense_act_reserve_at`]) covers
    /// the allocator blocks the VRAM guard charges whole, on a run that opens several of them:
    /// gemma-4-12b's auto-sized session, on a limited device where the context clamps, prefills a
    /// prompt of many chunks and decodes, at the default chunk height and at a pinned 1024-row
    /// chunk (whose activations peaked at 1.12 GB here), with no allocation refused. The fit holds
    /// the reserve back in bytes and the guard charges a new shared block in full, so what covers
    /// the blocks' rounding is the estimate's own margin over the activations it predicts. Every
    /// room in [`LARGE_MODEL_MUST_RUN`] must load, prefill and decode at the chunk height it
    /// names; the tightest room at the pinned chunk may instead leave a window shorter than the
    /// prompt (before the load, or as the re-clamp after it keeps it), which is not run. That more
    /// than one shared block opened is not asserted: the blocks a prefill opens are freed with its
    /// scratch, and the backend keeps no count of the blocks opened.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn auto_ctx_prefills_full_chunks_on_a_large_model() {
        let Some(path) = gemma4_12b() else {
            return;
        };
        let Some(reader) = reader() else {
            return;
        };
        if reader.capabilities().integrated {
            // Measured: about seven minutes on the 2-CU integrated GPU here, past what the gate
            // can spend; the blocks the guard charges are the same on every device.
            eprintln!("skip: a 12B prefill sweep on an integrated GPU (run it on a discrete one)");
            return;
        }
        let prompt = long_prompt(1600);
        let mut ran = Vec::new();
        let mut failed = Vec::new();
        for ubatch in [None, Some(1024)] {
            for room in [9800, 10500, 11500, 12800] {
                // `Ok(true)` when the room ran the prompt, `Ok(false)` when its window is shorter
                // than the prompt (which is not run), `Err` when it failed.
                let run = || -> Result<bool, String> {
                    let used = settled_use(reader);
                    let cfg = limited_cfg_with(used + room * MIB, None, |c| {
                        c.device.ubatch = ubatch;
                        c.device.ubatch_specified = ubatch.is_some();
                    });
                    let model = SeamModel::load_with(&path, None, cfg).expect("model load");
                    let mut sess = match model.vulkan_session_default() {
                        Ok(sess) => sess,
                        Err(e) if e.to_string().contains("no usable KV cache fits") => {
                            eprintln!("{room} MiB, chunk {ubatch:?}: refused before the load");
                            return Ok(false);
                        }
                        Err(e) => {
                            return Err(format!("{room} MiB, chunk {ubatch:?}: did not open: {e}"))
                        }
                    };
                    if sess.max_ctx < PROMPT_TOKENS_MAX {
                        eprintln!(
                            "{room} MiB, chunk {ubatch:?}: a {}-token window, shorter than the \
                             prompt",
                            sess.max_ctx
                        );
                        return Ok(false);
                    }
                    match model.generate_vulkan_session(&mut sess, &prompt, 8, None, |_| {}) {
                        Ok(stats) => {
                            let (_, kv) = slot(&sess);
                            eprintln!(
                                "{room} MiB, chunk {ubatch:?}: ctx {} at a {}-row chunk, \
                                 prefilled {} tokens, decoded {}",
                                kv.max_ctx, kv.ubatch, stats.n_prompt, stats.n_gen
                            );
                            if let Some(pinned) = ubatch {
                                ensure(kv.ubatch == pinned, || {
                                    format!(
                                        "{room} MiB: the pinned chunk {pinned} did not take \
                                         effect ({} rows)",
                                        kv.ubatch
                                    )
                                })?;
                            }
                            Ok(true)
                        }
                        // The window the post-load re-clamp kept, shorter than the prompt: a
                        // context the room cannot hold, not an allocation the guard refused.
                        Err(e) if e.to_string().contains("exceeds the session KV capacity") => {
                            eprintln!("{room} MiB, chunk {ubatch:?}: {e}");
                            Ok(false)
                        }
                        Err(e) => Err(format!("{room} MiB, chunk {ubatch:?}: {e}")),
                    }
                };
                match retry_if_moved(format!("{room} MiB, chunk {ubatch:?}"), run) {
                    Ok(true) => ran.push((room, ubatch)),
                    Ok(false) => {}
                    Err(e) => failed.push(e),
                }
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
        let missing: Vec<_> = LARGE_MODEL_MUST_RUN
            .iter()
            .filter(|must| !ran.contains(must))
            .collect();
        assert!(
            missing.is_empty(),
            "rooms (MiB, pinned chunk) that must run did not: {missing:?}; ran {ran:?}"
        );
    }
}
