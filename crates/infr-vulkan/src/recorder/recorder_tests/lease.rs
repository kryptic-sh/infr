//! The recorder's command buffers go back to the pools they were leased from.

use super::*;

use crate::gpuav_support;

const BYTES: usize = 1 << 20;

fn backend() -> VulkanBackend {
    VulkanBackend::new_with(std::sync::Arc::new(crate::test_config())).expect("backend")
}

fn buffer(be: &VulkanBackend) -> Box<dyn infr_core::backend::Buffer> {
    be.alloc(BYTES, BufferUsage::Activations).expect("buffer")
}

/// One of each way a recording ends that frees what it made.
fn run_every_path(be: &VulkanBackend, buf: &dyn infr_core::backend::Buffer) {
    let record = || {
        let rec = be.recorder().expect("recorder");
        rec.zero(buf, BYTES / 4);
        rec
    };
    record().finish().expect("finish");
    record()
        .finish_nowait()
        .expect("submit")
        .wait()
        .expect("wait");
    drop(record().finish_nowait().expect("submit"));
    record().discard().expect("discard");
    drop(record());
    let replay = be.recorder_persistent().expect("recorder");
    replay.seed_barrier();
    replay.zero(buf, BYTES / 4);
    let replay = replay.finish_record().expect("record");
    replay.replay().expect("replay");
    replay.replay_n(1).expect("replay");
    replay.replay_n(3).expect("replay");
}

fn all_idle(be: &VulkanBackend) -> bool {
    be.shared.cmd_pools.idle() == be.shared.cmd_pools.live()
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn every_way_a_recording_ends_gives_its_buffer_back() {
    let be = backend();
    let buf = buffer(&be);
    run_every_path(&be, buf.as_ref());
    assert!(all_idle(&be));
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn several_segments_in_flight_have_buffers_of_their_own() {
    let be = backend();
    let (first_buf, second_buf) = (buffer(&be), buffer(&be));
    let submit = |buf: &dyn infr_core::backend::Buffer| {
        let rec = be.recorder().expect("recorder");
        rec.zero(buf, BYTES / 4);
        rec.finish_nowait().expect("submit")
    };
    let (first, second) = (submit(first_buf.as_ref()), submit(second_buf.as_ref()));
    assert_eq!(be.shared.cmd_pools.idle() + 2, be.shared.cmd_pools.live());
    second.wait().expect("the second");
    first.wait().expect("the first");
    assert!(all_idle(&be));
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_segment_dropped_under_a_queue_hold_is_leaked() {
    let be = backend();
    let buf = buffer(&be);
    let rec = be.recorder().expect("recorder");
    rec.zero(buf.as_ref(), BYTES / 4);
    let segment = rec.finish_nowait().expect("submit");
    let held = be.shared.submit_queue.hold();
    drop(segment);
    drop(held);
    // What the leaked buffer uses is still freed by its owner, here `buf`.
    be.sync().expect("sync");
    assert_eq!(be.shared.cmd_pools.idle() + 1, be.shared.cmd_pools.live());
}

/// A backend that cuts a long dispatch into ranges it submits by themselves.
fn cutting_backend() -> VulkanBackend {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.tune = infr_core::config::tune::TuneMap {
        entries: infr_core::config::tune::parse_list("submit.budget_ms=1,submit.prior_gflops=1")
            .expect("tune list"),
    };
    VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap()
}

/// The shape of an attention prefill long enough for `cutting_backend` to cut.
const CUT: (usize, usize, usize, usize, usize) = (448, 2000, 16, 8, 128);

/// The query, key-value and output buffers of [`CUT`].
fn cut_buffers(be: &VulkanBackend) -> [Box<dyn infr_core::backend::Buffer>; 3] {
    let (q_len, kv_len, nh, nkv, hd) = CUT;
    let q = upf16(be, &vec![0.5; q_len * nh * hd]);
    let kv = upf16(be, &vec![0.5; kv_len * nkv * hd]);
    let out = be
        .alloc(q_len * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    [q, kv, out]
}

/// Record and finish the prefill of [`CUT`] over [`cut_buffers`].
fn record_a_cut_attention(
    be: &VulkanBackend,
    [q, kv, out]: &[Box<dyn infr_core::backend::Buffer>; 3],
) -> infr_core::error::Result<()> {
    let (q_len, kv_len, nh, nkv, hd) = CUT;
    let rec = be.recorder().unwrap();
    rec.attention_prefill_nc_fa(
        q.as_ref(),
        kv.as_ref(),
        kv.as_ref(),
        out.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        kv_len - q_len,
        0,
        0.0,
        kv_len * nkv * hd,
    );
    rec.finish()
}

/// The buffers a dispatch cut into ranges submits by itself go back with the recording's last.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_recording_cut_in_the_middle_of_an_op_gives_every_buffer_back() {
    let be = cutting_backend();
    record_a_cut_attention(&be, &cut_buffers(&be)).unwrap();
    assert!(be.segment_cuts().work > 0, "the op was not cut");
    assert!(all_idle(&be));
}

/// Replay a recording of `segments`, the submit after the first `good` failing, and check that
/// the replay returned only once the first segment had run: the event it sets last is set by
/// then.
fn replay_split_failing(segments: usize, good: usize) {
    const BIG: usize = 256 << 20;
    let be = backend();
    let device = &be.shared.device;
    let big = be.alloc(BIG, BufferUsage::Activations).expect("buffer");
    // SAFETY: the create info is a temporary.
    let event = unsafe { device.create_event(&ash::vk::EventCreateInfo::default(), None) }.unwrap();
    let head = be.recorder_persistent().expect("recorder");
    for _ in 0..32 {
        head.zero(big.as_ref(), BIG / 4);
    }
    // SAFETY: the recorder's buffer is recording, and the event outlives the replay.
    unsafe { device.cmd_set_event(head.cmd.get(), event, ash::vk::PipelineStageFlags::TRANSFER) };
    let mut recorded = vec![head.end_segment().expect("segment")];
    for _ in 1..segments {
        let next = be.recorder_persistent().expect("recorder");
        next.seed_barrier();
        recorded.push(next.end_segment().expect("segment"));
    }
    let recording = crate::recorder::RecordedCmd::from_segments(&be, recorded);
    crate::lease::TEST_SUBMITS_LEFT.with(|left| left.set(Some(good)));
    let replayed = recording.replay();
    crate::lease::TEST_SUBMITS_LEFT.with(|left| left.set(None));
    assert!(replayed.is_err());
    // SAFETY: the event is live.
    assert_eq!(unsafe { device.get_event_status(event) }, Ok(true));
    drop(recording);
    assert!(all_idle(&be));
    // SAFETY: the replay waited for the work that sets it.
    unsafe { device.destroy_event(event, None) };
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_split_replay_that_fails_at_its_last_segment_waits_for_the_others() {
    replay_split_failing(2, 1);
}

/// Recording a split decode again, with more segments than the pools keep by themselves, creates
/// no command pool.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_large_recording_made_again_creates_no_command_pool() {
    let be = backend();
    let record = || {
        let segments = (0..crate::lease::MAX_IDLE_POOLS + 8)
            .map(|_| {
                let rec = be.recorder_persistent().expect("recorder");
                rec.seed_barrier();
                rec.end_segment().expect("segment")
            })
            .collect();
        drop(crate::recorder::RecordedCmd::from_segments(&be, segments));
    };
    record();
    let made = be.shared.cmd_pools.created();
    record();
    assert_eq!(be.shared.cmd_pools.created(), made);
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_recording_after_warm_up_creates_no_command_pool() {
    let be = backend();
    let buf = buffer(&be);
    run_every_path(&be, buf.as_ref());
    let made = be.shared.cmd_pools.created();
    for _ in 0..50 {
        run_every_path(&be, buf.as_ref());
    }
    assert_eq!(be.shared.cmd_pools.created(), made);
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_recording_after_warm_up_creates_no_stamp_query_pool() {
    let be = backend();
    let buf = buffer(&be);
    run_every_path(&be, buf.as_ref());
    let made = be.shared.stamp_query_pools.created();
    for _ in 0..50 {
        run_every_path(&be, buf.as_ref());
    }
    assert_eq!(be.shared.stamp_query_pools.created(), made);
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_recorder_dropped_without_finishing_gives_its_buffer_back() {
    let be = backend();
    let buf = buffer(&be);
    let rec = be.recorder().expect("recorder");
    rec.zero(buf.as_ref(), BYTES / 4);
    drop(rec);
    assert!(all_idle(&be));
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_recording_dropped_with_a_submit_not_waited_for_gives_its_buffer_back() {
    let be = backend();
    let buf = buffer(&be);
    let rec = be.recorder_persistent().expect("recorder");
    rec.zero(buf.as_ref(), BYTES / 4);
    let recording = rec.finish_record().expect("record");
    recording.submit_without_waiting();
    drop(recording);
    assert!(all_idle(&be));
}

/// A finish whose wait times out leaves its command buffer to the GPU: it is not handed out
/// again.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_failed_wait_leaves_the_buffer_out_of_the_pools() {
    let be = backend();
    let big = be
        .alloc(256 << 20, BufferUsage::Activations)
        .expect("buffer");
    let rec = be.recorder().expect("recorder");
    for _ in 0..64 {
        rec.zero(big.as_ref(), (256 << 20) / 4);
    }
    be.shared.set_gpu_wait_timeout_ms(1);
    rec.finish().expect_err("a 1 ms bound must time out");
    assert_eq!(be.shared.cmd_pools.idle() + 1, be.shared.cmd_pools.live());
}

/// A finish on a backend that has since been poisoned reports that, and submits nothing.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_finish_on_a_poisoned_backend_submits_nothing() {
    let be = backend();
    let buf = buffer(&be);
    let rec = be.recorder().expect("recorder");
    rec.zero(buf.as_ref(), BYTES / 4);
    be.shared.work_dropped("a planted loss");
    crate::lease::TEST_SUBMITS_LEFT.with(|left| left.set(Some(0)));
    let finished = rec.finish();
    let left = crate::lease::TEST_SUBMITS_LEFT.with(|left| left.replace(None));
    let e = finished.expect_err("submitted").to_string();
    assert!(e.contains("a planted loss"), "{e}");
    assert_eq!(left, Some(0), "a submit was attempted");
}

/// Run `f` with its first queue submit failing, and check that the submit was reached.
fn with_a_failing_submit<T>(f: impl FnOnce() -> T) -> T {
    crate::lease::TEST_SUBMITS_LEFT.with(|left| left.set(Some(0)));
    let out = f();
    let left = crate::lease::TEST_SUBMITS_LEFT.with(|left| left.replace(None));
    assert_eq!(left, None, "no submit was made");
    out
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_finish_whose_submit_fails_gives_its_buffer_back() {
    let be = backend();
    let buf = buffer(&be);
    let record = || {
        let rec = be.recorder().expect("recorder");
        rec.zero(buf.as_ref(), BYTES / 4);
        rec
    };
    let rec = record();
    assert!(with_a_failing_submit(|| rec.finish()).is_err());
    assert!(all_idle(&be));
    let rec = record();
    assert!(with_a_failing_submit(|| rec.finish_nowait()).is_err());
    assert!(all_idle(&be));
    record().finish().expect("the backend is healthy");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_cut_whose_submit_fails_gives_every_buffer_back() {
    let be = cutting_backend();
    let buffers = cut_buffers(&be);
    record_a_cut_attention(&be, &buffers).expect("the backend is healthy");
    assert!(be.segment_cuts().work > 0, "the op was not cut");
    let finished = with_a_failing_submit(|| record_a_cut_attention(&be, &buffers));
    let e = finished.expect_err("recorded").to_string();
    assert!(
        e.contains("a forward segment of"),
        "not the cut's submit: {e}"
    );
    assert!(all_idle(&be));
}

/// A split replay whose middle segment does not submit waits for the first before it returns.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_split_replay_that_fails_at_a_middle_segment_waits_for_the_first() {
    replay_split_failing(3, 1);
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_running_recording_dropped_under_a_queue_hold_is_leaked() {
    let be = backend();
    let buf = buffer(&be);
    let rec = be.recorder_persistent().expect("recorder");
    rec.zero(buf.as_ref(), BYTES / 4);
    let recording = rec.finish_record().expect("record");
    recording.submit_without_waiting();
    let held = be.shared.submit_queue.hold();
    drop(recording);
    drop(held);
    // What the leaked buffer uses is still freed by its owner, here `buf`.
    be.sync().expect("sync");
    assert_eq!(be.shared.cmd_pools.idle() + 1, be.shared.cmd_pools.live());
}

/// A child's last line, which tells its parent the test ran rather than skipped.
const CHILD_RAN: &str = "lease child: ran";

fn record_from_two_threads() {
    let be = backend();
    let bufs = [buffer(&be), buffer(&be)];
    let start = std::sync::Barrier::new(bufs.len());
    std::thread::scope(|s| {
        for buf in &bufs {
            let (be, start) = (&be, &start);
            s.spawn(move || {
                start.wait();
                for _ in 0..50 {
                    run_every_path(be, buf.as_ref());
                }
            });
        }
    });
    assert!(all_idle(&be));
}

/// Run `body` in a process that has the validation layer, and fail on any error it reports. The
/// layer is set up through the loader's environment, before the process's first Vulkan call, so
/// the test named `name` runs itself again as a child that has it.
fn under_validation(name: &str, unverified: &str, body: fn()) {
    if std::env::var_os("INFR_TEST_LEASE_CHILD").is_some() {
        body();
        eprintln!("{CHILD_RAN}");
        return;
    }
    let (_, module) = module_path!()
        .split_once("::")
        .expect("a module path starts with the crate's name");
    let log = gpuav_support::log_path(name);
    let mut command = std::process::Command::new(std::env::current_exe().expect("the test binary"));
    command
        .args([&format!("{module}::{name}"), "--exact", "--ignored"])
        .arg("--nocapture")
        .env("INFR_TEST_LEASE_CHILD", "1")
        .env("VK_LOADER_LAYERS_ENABLE", "VK_LAYER_KHRONOS_validation")
        .env("VK_KHRONOS_VALIDATION_LOG_FILENAME", &log)
        .stdin(std::process::Stdio::null());
    let child = infr_testkit::console::no_console_window(&mut command)
        .output()
        .expect("spawn the child test");
    let stdout = String::from_utf8_lossy(&child.stdout);
    let stderr = String::from_utf8_lossy(&child.stderr);
    eprintln!("child stdout:\n{stdout}\nchild stderr:\n{stderr}");
    // Success alone would also be what a child that matched no test reports.
    if !(child.status.success() && stdout.contains("1 passed")) {
        let _ = std::fs::remove_file(&log);
        panic!("the child failed: {}", child.status);
    }
    // The child has no way to skip, and a run without the layer has checked nothing.
    if !stderr.contains(CHILD_RAN) {
        let _ = std::fs::remove_file(&log);
        panic!("the child did not reach its end");
    }
    assert!(
        gpuav_support::assert_clean(&log, name, unverified),
        "did not verify: no validation layer"
    );
}

/// Two threads record and submit on one backend at once, under the validation layer, whose
/// thread safety checks see a pool or queue the two use together.
#[test]
#[ignore = "requires a Vulkan-capable GPU and the Khronos validation layer"]
fn two_threads_record_and_submit_on_one_backend() {
    under_validation(
        "two_threads_record_and_submit_on_one_backend",
        "that the two threads shared nothing",
        record_from_two_threads,
    );
}

fn drop_a_submitted_recording() {
    let mut cfg = crate::test_config();
    // Descriptor sets from the recording's own pools, which its drop destroys.
    cfg.kernels.vulkan.push_desc = false;
    let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).expect("backend");
    let (gu, y) = (buffer(&be), buffer(&be));
    let rec = be.recorder_persistent().expect("recorder");
    rec.silu_mul_fused(gu.as_ref(), y.as_ref(), 1, BYTES / 8, None);
    let recording = rec.finish_record().expect("record");
    recording.submit_without_waiting();
    drop(recording);
}

/// A recording dropped with a submit nothing has waited for waits before it destroys what the
/// submit uses. The layer counts the submit as running until it sees that wait, however soon the
/// work is done.
#[test]
#[ignore = "requires a Vulkan-capable GPU and the Khronos validation layer"]
fn a_dropped_recording_destroys_nothing_a_submit_still_uses() {
    under_validation(
        "a_dropped_recording_destroys_nothing_a_submit_still_uses",
        "that the drop waited",
        drop_a_submitted_recording,
    );
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_recorder_dropped_unfinished_frees_transients_only_when_live() {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.push_desc = false;
    cfg.prof.ops = true;
    let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).expect("backend");
    let buf = buffer(&be);
    let freed = || crate::TEST_TRANSIENTS_FREED.with(std::cell::Cell::get);
    let before = freed();

    let rec = be.recorder().expect("recorder");
    rec.zero(buf.as_ref(), BYTES / 4);
    drop(rec);
    assert_eq!(freed(), before + 1, "a live recorder drop frees");
    assert!(all_idle(&be));

    let rec = be.recorder().expect("recorder");
    rec.zero(buf.as_ref(), BYTES / 4);
    let _poisoned = be.shared.work_dropped("a planted loss");
    drop(rec);
    assert_eq!(freed(), before + 1, "a poisoned backend leaks");
}

fn drop_unfinished_recorders() {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.push_desc = false;
    cfg.prof.ops = true;
    let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).expect("backend");
    let (gu, y) = (buffer(&be), buffer(&be));
    let w = be
        .alloc(BYTES, BufferUsage::Weights)
        .expect("weights buffer");

    let rec = be.recorder().expect("recorder");
    rec.silu_mul_fused(gu.as_ref(), y.as_ref(), 1, BYTES / 8, None);
    drop(rec);

    // Also drop unfinished after a recorded dispatch + op refusal (no finish/discard).
    let rec = be.recorder().expect("recorder");
    rec.silu_mul_fused(gu.as_ref(), y.as_ref(), 1, BYTES / 8, None);
    let err = rec
        .embed_gather(
            infr_core::DType::F16,
            w.as_ref(),
            y.as_ref(),
            y.as_ref(),
            1,
            8,
            1.0,
        )
        .expect_err("misaligned row must be refused");
    assert!(err.to_string().contains("table row (ne=8)"), "{err}");
    drop(rec);
}

/// Dropping a `Recorder` unfinished (e.g. after an op refusal or early return) destroys its
/// segment query pool, per-op query pool, and descriptor pools cleanly before device teardown.
#[test]
#[ignore = "requires a Vulkan-capable GPU and the Khronos validation layer"]
fn a_recorder_dropped_unfinished_leaks_no_pools_under_validation() {
    under_validation(
        "a_recorder_dropped_unfinished_leaks_no_pools_under_validation",
        "that no query or descriptor pool leaked",
        drop_unfinished_recorders,
    );
}
