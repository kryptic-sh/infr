//! What the tests share: the limited configurations, the loads and readings, the retry when the
//! device's memory moved, and the models.

use super::super::{open_backend, DenseVulkanSession, SeamModel};
use super::vram_settle::settled_use;
use crate::seam::SeamKv;
use crate::EngineConfig;
use infr_core::backend::Backend;
use infr_core::SizeSpec;
use std::sync::Arc;

pub(super) const MIB: u64 = 1 << 20;

/// What the device's free memory may drop per KV buffer beyond the buffer's price
/// (`Backend::kv_alloc_cost`): the residual measured on the integrated GPU, about 6 KB a
/// buffer, which nothing prices (docs/backlog.md B13), with room to spare. The spill-reserve
/// tests, which read the device's free memory, hold each buffer to it.
/// [`clamped_kv_commits_no_more_than_its_buffers_price`] reads heap usage, which does not
/// include that residual, and uses it only as a margin on its bound; a buffer placed in a
/// shared block would open a whole block instead.
pub(super) const RESIDUAL_SLACK: u64 = 16 * 1024;

/// The room the B12 tests leave Qwen3-0.6B: its trained window fits in neither cache format
/// beside its weights there, and part of it fits in each. A test run at it skips on a device
/// without that much free ([`reader_with_room`]).
pub(super) const B12_ROOM: u64 = 1880 * MIB;

/// Rooms drawn per sweep between its tightest and loosest, besides those two.
const SEEDED_ROOMS: u64 = 3;

/// How far [`usable_room`] raises a room the session refused.
pub(super) const ROOM_STEP: u64 = 32;

/// How far above [`usable_room`]'s room the rest of a sweep starts. Every run reads the
/// device's memory in use afresh and sets its limit from that, so nothing carries over from the
/// probe; a run is refused when the system-wide reading rises within it, between that reading
/// and the session's fit. The probed room is the worst place for that, since it sits near where
/// the session is refused, and a run here has slack against the movement a quiet machine shows.
/// Movement past it is covered by [`retry_if_moved`], not by this margin.
pub(super) const ROOM_MARGIN: u64 = ROOM_STEP;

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
pub(super) fn load(path: &std::path::Path, limit: u64, ctx: Option<usize>) -> SeamModel {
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
pub(super) fn device_holds(reader: &infr_vulkan::VulkanBackend, room: u64) -> Result<(), String> {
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
pub(super) fn reader_with_room(room: u64) -> Option<&'static infr_vulkan::VulkanBackend> {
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
pub(super) fn wrong(msg: impl std::fmt::Display) -> String {
    format!("{WRONG_RESULT}{msg}")
}

/// Whether a failed run may be run again when the device's memory moved across it: a session
/// that did not open or an allocation that was refused may be the movement's doing; a wrong
/// result ([`wrong`]) never is.
pub(super) trait MayRetry {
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
pub(super) fn retry_if_moved<T, E: MayRetry>(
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
pub(super) fn retry_if_moved_with<T, E: MayRetry>(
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
pub(super) fn ensure(holds: bool, msg: impl FnOnce() -> String) -> Result<(), String> {
    if holds {
        Ok(())
    } else {
        Err(msg())
    }
}

pub(in crate::seam::model) fn qwen3_06b() -> Option<std::path::PathBuf> {
    crate::util::test_qwen3_06b()
}

pub(super) fn qwen35_08b() -> Option<std::path::PathBuf> {
    crate::util::test_hub_gguf("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf")
}

/// Qwen3-30B-A3B Q4_K_M, the expert-heavy MoE the paged-default-context tests use: 16.35 GiB
/// of stacked expert banks and 0.93 GiB of always-resident weights. Deliberately outside the CI
/// golden set (it is far too big for a runner to download), so it stays optional under
/// `INFR_TEST_REQUIRE_MODELS`: a test using it self-skips where the model is not cached, and
/// runs wherever it is.
pub(super) fn qwen3_30b() -> Option<std::path::PathBuf> {
    crate::util::test_hub_gguf_optional("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q4_K_M.gguf")
}

/// Qwen3-8B Q6_K, the dense model B-VRAM-LIMIT-REFUSES-STREAM refused at a 3 GiB limit: 6.28
/// GiB as loaded, larger than the limit. Deliberately outside the CI golden set, so it stays
/// optional under `INFR_TEST_REQUIRE_MODELS` like [`qwen3_30b`].
pub(super) fn qwen3_8b() -> Option<std::path::PathBuf> {
    crate::util::test_hub_gguf_optional("unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q6_K.gguf")
}

/// The rooms a sweep runs, in MiB, ascending: `lo`, `hi` and [`SEEDED_ROOMS`] drawn between.
pub(super) fn sweep(lo: u64, hi: u64, seed: u64) -> Vec<u64> {
    let mut rooms: Vec<u64> = (0..SEEDED_ROOMS)
        .map(|i| lo + infr_testkit::gguf::splitmix64(seed ^ i) % (hi - lo))
        .chain([lo, hi])
        .collect();
    rooms.sort_unstable();
    rooms.dedup();
    rooms
}

/// The session's one opened slot.
pub(super) fn slot(sess: &DenseVulkanSession) -> (usize, &SeamKv) {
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
pub(super) fn kv_heap_usage(kv: &SeamKv, uma: bool) -> Option<u64> {
    let (before, after) = (kv.heaps_before_kv.as_ref()?, kv.heaps_after_kv.as_ref()?);
    after
        .iter()
        .any(|h| h.3 > 0)
        .then(|| heap_deltas(uma, before, after).0)
}

/// Each heap's `(size, device-local, heapBudget, heapUsage)`, `VulkanBackend::heap_readings`.
pub(super) type Heaps = Vec<(u64, bool, u64, u64)>;

/// The `(usage, budget)` deltas of the heaps the guard counts between two readings: the
/// device-local ones, or every heap on a unified-memory part. The usage delta is a load's
/// commitment as the driver counts it, what the weights took and the driver committed around
/// them. It does not include `heapBudget` moving, which `alloc_room` (the difference of two
/// room readings) does: a driver whose budget rises during the load makes the room fall by
/// less than the load committed, so a load can read smaller than the arena's floor
/// (`docs/kernel-tuning.md`, `memory.weight_overhead_bp`, has the MX550's figures).
pub(super) fn heap_deltas(uma: bool, before: &Heaps, after: &Heaps) -> (u64, i64) {
    let (mut usage, mut budget) = (0i64, 0i64);
    for (b, a) in before.iter().zip(after) {
        if uma || b.1 {
            usage += a.3 as i64 - b.3 as i64;
            budget += a.2 as i64 - b.2 as i64;
        }
    }
    (usage.max(0) as u64, budget)
}

/// A prompt of `words` words, several prefill chunks long at any chunk height the sessions of
/// these tests run at.
pub(super) fn long_prompt(words: usize) -> String {
    let vocab = [
        "river", "mountain", "cloud", "seven", "blue", "market", "window", "paper", "engine",
    ];
    let body: Vec<&str> = (0..words)
        .map(|i| vocab[(i * 7 + i / 3) % vocab.len()])
        .collect();
    format!("Summarize this in one sentence: {}", body.join(" "))
}
