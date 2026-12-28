//! Record-once decode replay and the early submit of a static forward.

use super::*;

use crate::gpuav_support;

/// The paged early-submit cadence starts at the configured count, doubles at every cut it
/// opened the next recorder for, starts over when the paging paths opened the recorder (a
/// paged MoE drain or a ring rotation), and never cuts when configured off.
#[test]
fn early_submit_doubles_and_restarts_after_a_foreign_recorder() {
    let mut e = EarlySubmit::doubling(8);
    assert_eq!(e.threshold(10), 8);
    e.cut(11);
    assert_eq!(e.threshold(11), 16);
    e.cut(12);
    assert_eq!(e.threshold(12), 32);
    // `sync_stream` or `rotate_stream` replaced the open recorder: back to the configured count.
    assert_eq!(e.threshold(40), 8);
    e.cut(41);
    assert_eq!(e.threshold(41), 16);

    let mut off = EarlySubmit::doubling(0);
    assert_eq!(off.threshold(1), 0);
    off.cut(2);
    assert_eq!(off.threshold(2), 0);
    assert_eq!(
        crate::segment_cut(1_000_000, 0, 0, 0, off.threshold(2)),
        None
    );

    let mut big = EarlySubmit::doubling(usize::MAX / 2 + 1);
    big.cut(3);
    assert_eq!(big.threshold(3), usize::MAX, "the doubling saturates");
}

/// A resident forward's early submit is due once: after any cut it is off, also for a recorder it
/// did not open, and a count of `0` never cuts.
#[test]
fn a_resident_early_submit_cuts_once_and_never_again() {
    let mut e = EarlySubmit::once(64);
    assert_eq!(e.threshold(10), 64);
    e.cut(11);
    assert_eq!(e.threshold(11), 0);
    assert_eq!(e.threshold(40), 0);
    e.cut(41);
    assert_eq!(e.threshold(41), 0);

    let mut off = EarlySubmit::once(0);
    assert_eq!(off.threshold(1), 0);
}

/// A replay binding mismatch returns `false` on every mismatched call, emits one
/// `tracing::debug!` on the first mismatch for a backend, and stays silent on later mismatches.
#[test]
fn replay_binding_mismatch_logs_once_per_session() {
    use std::sync::atomic::AtomicBool;

    struct StubBuf(usize);
    impl Buffer for StubBuf {
        fn len_bytes(&self) -> usize {
            self.0
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    let (buf_a, buf_b) = (StubBuf(64), StubBuf(65));
    assert!(bound_id(&buf_a) != bound_id(&buf_b));
    let tid = TensorId(0);
    let recorded = vec![(tid, bound_id(&buf_a))];

    let mut same = Bindings::new();
    same.bind(tid, &buf_a);
    let mut rebound = Bindings::new();
    rebound.bind(tid, &buf_b);

    let logged = AtomicBool::new(false);
    let (_, events) = infr_testkit::log_capture::capture(|| {
        assert!(replay_bindings_match(&recorded, &same, &logged, "execute"));
        assert!(!replay_bindings_match(
            &recorded,
            &rebound,
            &logged,
            "execute_chain"
        ));
        assert!(!replay_bindings_match(
            &recorded, &rebound, &logged, "execute"
        ));
    });

    let debug_msgs: Vec<&str> = events
        .iter()
        .filter(|e| e.level == tracing::Level::DEBUG)
        .map(|e| e.message.as_str())
        .collect();
    assert_eq!(
        debug_msgs.len(),
        1,
        "expected exactly one debug log for repeated binding mismatches: {debug_msgs:?}"
    );
    assert!(
        debug_msgs[0].contains("execute_chain") && debug_msgs[0].contains("dropping replay tape"),
        "unexpected debug message: {}",
        debug_msgs[0]
    );
}

/// A one-row decode of a RoPE and the attention it feeds, over KV tensors of `kv_rows` rows, and
/// the ids of its tensors.
pub(super) struct RopeAttention {
    pub(super) g: Graph,
    pub(super) x: TensorId,
    pub(super) qw: TensorId,
    pub(super) pos: TensorId,
    pub(super) kc: TensorId,
    pub(super) vc: TensorId,
    pub(super) dst: TensorId,
}

pub(super) fn rope_attention(nh: usize, nkv: usize, hd: usize, kv_rows: usize) -> RopeAttention {
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let x = g.input(f32d(nh * hd));
    let qw = g.weight(f32d(hd));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let kc = g.input(TensorDesc::new(vec![kv_rows * nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![kv_rows * nkv * hd], DType::F16));
    let qa = g.internal(f32d(nh * hd));
    let dst = g.output(f32d(nh * hd));
    g.push(Op::QkNormRope {
        x,
        weight: qw,
        positions: pos,
        dst: qa,
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e6,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    g.push(Op::Attention {
        q: qa,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: 1,
        kv_len: 1,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    RopeAttention {
        g,
        x,
        qw,
        pos,
        kc,
        vc,
        dst,
    }
}

/// A record-once decode replay freezes the caller's buffers into its descriptors. Executing the
/// plan with a different buffer bound must not replay onto the old one: `execute_chain`
/// declines without running a step, and `execute` rebuilds the recording, writing the result
/// a fresh plan computes into the newly bound buffer.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn replay_follows_rebound_buffers() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    // Rows the self-advancing replay reaches across the executes below.
    const ROWS: usize = 4;
    let (nh, nkv, hd) = (2usize, 1usize, 128usize);
    let RopeAttention {
        g,
        x,
        qw,
        pos,
        kc,
        vc,
        dst,
    } = rope_attention(nh, nkv, hd, ROWS);
    let plan = be_.compile(&g).unwrap();
    let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
    assert!(
        vk_plan.eligible,
        "the graph must take the record-once replay path"
    );
    let buf = |bytes: usize, usage| be_.alloc(bytes, usage).unwrap();
    let up = |b: &dyn Buffer, bytes: &[u8]| be_.upload(b, bytes).unwrap();
    let data = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7 + salt) % 13) as f32 * 0.1 - 0.6)
            .collect()
    };
    let f16s = |v: Vec<f32>| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let xb = buf(nh * hd * 4, BufferUsage::Activations);
    up(xb.as_ref(), bytemuck::cast_slice(&data(nh * hd, 1)));
    let wb = buf(hd * 4, BufferUsage::Weights);
    up(wb.as_ref(), bytemuck::cast_slice(&data(hd, 2)));
    let pb = buf(4, BufferUsage::Staging);
    let kb = buf(ROWS * nkv * hd * 2, BufferUsage::KvCache);
    up(kb.as_ref(), &f16s(data(ROWS * nkv * hd, 3)));
    let vb = buf(ROWS * nkv * hd * 2, BufferUsage::KvCache);
    up(vb.as_ref(), &f16s(data(ROWS * nkv * hd, 4)));
    let sentinel = vec![0xA5u8; nh * hd * 4];
    let out = || {
        let b = buf(nh * hd * 4, BufferUsage::Activations);
        up(b.as_ref(), &sentinel);
        b
    };
    let (ob, other, want) = (out(), out(), out());
    let bind = |out| {
        let mut b = Bindings::new();
        b.bind(x, xb.as_ref())
            .bind(qw, wb.as_ref())
            .bind(pos, pb.as_ref())
            .bind(kc, kb.as_ref())
            .bind(vc, vb.as_ref())
            .bind(dst, out);
        b
    };
    let read = |b: &dyn Buffer| {
        let mut v = vec![0u8; nh * hd * 4];
        be_.download(b, &mut v).unwrap();
        v
    };
    let at = |p: i32| up(pb.as_ref(), bytemuck::cast_slice(&[p]));
    let (recorded, rebound) = (bind(ob.as_ref()), bind(other.as_ref()));
    at(0);
    be_.execute(plan.as_ref(), &recorded).unwrap();
    assert_eq!(
        be_.execute_chain(plan.as_ref(), &rebound, 1).unwrap(),
        None,
        "a chain over rebound buffers must decline"
    );
    assert_eq!(
        read(other.as_ref()),
        sentinel,
        "a declined chain ran a step"
    );
    let p = (ROWS - 1) as i32;
    at(p);
    be_.execute(plan.as_ref(), &rebound).unwrap();
    // The reference: a fresh plan's first execute at the same position.
    let fresh = be_.compile(&g).unwrap();
    at(p);
    be_.execute(fresh.as_ref(), &bind(want.as_ref())).unwrap();
    let got = read(other.as_ref());
    assert_ne!(got, sentinel, "the rebound output was never written");
    assert_eq!(
        got,
        read(want.as_ref()),
        "the rebuilt replay disagrees with a fresh plan"
    );
}

/// Shared harness for grouped decode replay band tests: pins a `1@0;2@1;4@4` ladder over a
/// 1 MiB LLC with `attn_decode.g4_rowsplit` set to `g4_rowsplit`, then steps a two-layer 4:1
/// `hd=128` graph through `steps` (`(pos, expected_heads, expected_recordings, message)`).
fn assert_grouped_decode_tape_bands(g4_rowsplit: bool, steps: &[(i32, [usize; 2], u64, &str)]) {
    let mut cfg = crate::test_config();
    // A ladder over a pinned figure: the depth alone picks the band, and no sweep can run.
    cfg.kernels.vulkan.tune.pin("device.llc_bytes", "1048576");
    cfg.kernels
        .vulkan
        .tune
        .pin("attn_split.decode_gqa_heads", "1@0;2@1;4@4");
    // A fixed chunk floor too, so every device bakes the same chunk plan.
    cfg.kernels
        .vulkan
        .tune
        .pin("attn_split.decode_min_chunk", "512");
    cfg.kernels.vulkan.tune.pin(
        "attn_decode.g4_rowsplit",
        if g4_rowsplit { "true" } else { "false" },
    );
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return; // no GPU — self-skip
    };
    if g4_rowsplit && !be_.tuning().attn_decode_g4_rowsplit {
        infr_testkit::note_skip(
            &"g4_rowsplit replay bands: device cannot pin 32-lane subgroups or runs wave64",
        );
        return;
    }
    let (nh, nkv, hd) = (4usize, 1usize, 128usize);
    // A cache deeper than every position in `steps`, so one baked chunk plan serves them all.
    const ROWS: usize = 16384;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let x = g.input(f32d(nh * hd));
    let qw = g.weight(f32d(hd));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let kc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
    let qa = g.internal(f32d(nh * hd));
    let (d1, d2) = (g.output(f32d(nh * hd)), g.output(f32d(nh * hd)));
    g.push(Op::QkNormRope {
        x,
        weight: qw,
        positions: pos,
        dst: qa,
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e6,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    // Two layers of one shape: same prologue and scratch, still one decision each.
    for dst in [d1, d2] {
        g.push(Op::Attention {
            q: qa,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
    }
    let plan = be_.compile(&g).unwrap();
    let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
    assert!(
        vk_plan.eligible,
        "the graph must take the record-once replay path"
    );
    let buf = |bytes: usize, usage| be_.alloc(bytes, usage).unwrap();
    let up = |b: &dyn Buffer, bytes: &[u8]| be_.upload(b, bytes).unwrap();
    let data = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7 + salt) % 13) as f32 * 0.1 - 0.6)
            .collect()
    };
    let f16s = |v: Vec<f32>| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let xb = buf(nh * hd * 4, BufferUsage::Activations);
    up(xb.as_ref(), bytemuck::cast_slice(&data(nh * hd, 1)));
    let wb = buf(hd * 4, BufferUsage::Weights);
    up(wb.as_ref(), bytemuck::cast_slice(&data(hd, 2)));
    let pb = buf(4, BufferUsage::Staging);
    let kb = buf(ROWS * nkv * hd * 2, BufferUsage::KvCache);
    up(kb.as_ref(), &f16s(data(ROWS * nkv * hd, 3)));
    let vb = buf(ROWS * nkv * hd * 2, BufferUsage::KvCache);
    up(vb.as_ref(), &f16s(data(ROWS * nkv * hd, 4)));
    let (ob1, ob2) = (
        buf(nh * hd * 4, BufferUsage::Activations),
        buf(nh * hd * 4, BufferUsage::Activations),
    );
    let mut b = Bindings::new();
    b.bind(x, xb.as_ref())
        .bind(qw, wb.as_ref())
        .bind(pos, pb.as_ref())
        .bind(kc, kb.as_ref())
        .bind(vc, vb.as_ref())
        .bind(d1, ob1.as_ref())
        .bind(d2, ob2.as_ref());
    let at = |p: i32| up(pb.as_ref(), bytemuck::cast_slice(&[p]));
    // The heads each grouped op's decision chose, in tape order.
    let heads = || -> Vec<usize> {
        let guard = vk_plan.replay.lock().unwrap();
        guard
            .as_ref()
            .expect("a recorded decode tape")
            .gqa
            .iter()
            .map(|d| d.heads)
            .collect()
    };
    for &(p, want_heads, want_recordings, msg) in steps {
        at(p);
        be_.execute(plan.as_ref(), &b).unwrap();
        assert_eq!(heads(), want_heads, "{msg}");
        assert_eq!(be_.decode_recordings(), want_recordings, "{msg}");
    }
}

/// S2's grouped decode tape keeps one group decision per grouped attention op, and a live
/// depth that crosses a band of `attn_split.decode_gqa_heads`'s ladder drops the tape and
/// records it again at the new depth — the decision follows the live count, not the figure it
/// was recorded at.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_grouped_decode_tape_records_one_decision_per_op_and_re_records_across_a_band() {
    assert_grouped_decode_tape_bands(
        false,
        &[
            // 4096 rows: two caches' worth of K/V a layer, the ladder's 2-head band.
            (
                4095,
                [2, 2],
                1,
                "one decision per grouped attention op, in the 2-head band",
            ),
            // 16384 rows: eight caches' worth, past the 4-cache G=4 step.
            (
                16383,
                [4, 4],
                2,
                "the crossing depth must drop the tape and record it again in the 4-head band",
            ),
        ],
    );
}

/// With `attn_decode.g4_rowsplit` enabled on a 4:1 `hd=128` layer, the 1-head band stays at 1,
/// the 2-head band is raised to 4, and both `execute`'s liveness check (`exec.rs::gqa_current`)
/// and the transition into the 4-head band keep the recorded 4-head tape without re-recording.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_grouped_decode_tape_with_g4_rowsplit_keeps_four_heads_across_bands() {
    assert_grouped_decode_tape_bands(
        true,
        &[
            // 1024 rows: half a cache, in the 1-head band (untouched by g4_rowsplit).
            (1023, [1, 1], 1, "1-head band stays 1 with g4_rowsplit on"),
            // 4096 rows: two caches, in the 2-head band — g4_rowsplit raises it to 4.
            (4095, [4, 4], 2, "2-head band is raised to 4 by g4_rowsplit"),
            // 4097 rows: still in the 2-head band; gqa_current must agree with 4 and keep the tape.
            (
                4096,
                [4, 4],
                2,
                "gqa_current must keep the 4-head tape inside the 2-head band",
            ),
            // 16384 rows: eight caches, in the 4-head band; still 4 heads, no re-record.
            (
                16383,
                [4, 4],
                2,
                "crossing from the raised 2-head band to the 4-head band must not re-record",
            ),
        ],
    );
}

/// A graph holding an `Op::AttnTemp` replays via `attn_temp_dyn` when its shape is a single-token
/// decode, and is refused with `MixedAttnTempPos` when two `AttnTemp` ops carry different
/// positions.
#[test]
fn attn_temp_eligibility_accepts_single_pos_and_refuses_mixed_pos() {
    let mut r = rope_attention(2, 1, 8, 4);
    r.g.push(Op::AttnTemp {
        x: r.dst,
        dst: r.dst,
        rows: 1,
        n: 16,
        pos: 0,
        floor_scale: 8,
        scale: 0.1,
        offset: 0,
    });
    assert!(
        graph_decode_eligible(&r.g),
        "single-pos AttnTemp decode graph must be eligible"
    );
    r.g.push(Op::AttnTemp {
        x: r.dst,
        dst: r.dst,
        rows: 1,
        n: 16,
        pos: 1,
        floor_scale: 8,
        scale: 0.1,
        offset: 0,
    });
    assert!(matches!(
        compile_refusal(&r.g),
        Some(DecodeRefusal::MixedAttnTempPos {
            pos: 1,
            prev: 0,
            ..
        })
    ));
}

/// The child's last line, which tells its parent the decodes ran rather than skipped.
const LIVE_PARAMS_CHILD_RAN: &str = "recorder leak child: ran";

/// A static decode whose live `params` cannot be set up returns that error and frees the recorder
/// it had already opened. A leaked recorder changes no output and no error text: only the Khronos
/// validation layer sees it, as a live object when the device is destroyed. The layer is set up
/// through the loader's environment, before the process's first Vulkan call, so the test runs
/// itself again as a child that has it.
#[test]
#[ignore = "requires a Vulkan-capable GPU and the Khronos validation layer"]
fn a_failed_live_params_setup_leaves_no_vulkan_object_behind() {
    const NAME: &str = "a_failed_live_params_setup_leaves_no_vulkan_object_behind";
    if std::env::var_os("INFR_TEST_RECORDER_LEAK_CHILD").is_some() {
        return decode_around_a_failed_live_params_setup();
    }
    let (_, module) = module_path!()
        .split_once("::")
        .expect("a module path starts with the crate's name");
    let log = gpuav_support::log_path("recorder-leak");
    let mut command = std::process::Command::new(std::env::current_exe().expect("the test binary"));
    command
        .args([&format!("{module}::{NAME}"), "--exact", "--ignored"])
        .arg("--nocapture")
        .env("INFR_TEST_RECORDER_LEAK_CHILD", "1")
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
    if !stderr.contains(LIVE_PARAMS_CHILD_RAN) {
        let _ = std::fs::remove_file(&log);
        infr_testkit::note_skip(&"the child opened no Vulkan device, so nothing was checked");
        return;
    }
    gpuav_support::assert_clean(&log, NAME, "that the failed decode freed its recorder");
}

/// A decode that succeeds, one whose live `params` fail, one more that succeeds, then the backend
/// dropped with everything on it.
fn decode_around_a_failed_live_params_setup() {
    let mut cfg = infr_testkit::env_config();
    cfg.kernels.vulkan.replay = false;
    // Give the recorder a descriptor pool to leak: with push descriptors and no timestamp queue
    // it owns only a command buffer, which goes with the backend's command pool.
    cfg.kernels.vulkan.push_desc = false;
    let opened = VulkanBackend::new_with(std::sync::Arc::new(cfg));
    let Some(be_) = infr_testkit::gpu_or_skip_noted(opened) else {
        return; // no GPU — self-skip
    };
    let (nh, nkv, hd) = (2usize, 1usize, 128usize);
    let t = rope_attention(nh, nkv, hd, 1);
    let plan = be_.compile(&t.g).unwrap();
    let zeroed = |bytes: usize, usage| {
        let b = be_.alloc(bytes, usage).unwrap();
        be_.upload(b.as_ref(), &vec![0u8; bytes]).unwrap();
        b
    };
    let x = zeroed(nh * hd * 4, BufferUsage::Activations);
    let qw = zeroed(hd * 4, BufferUsage::Weights);
    let pos = zeroed(4, BufferUsage::Staging);
    let kc = zeroed(nkv * hd * 2, BufferUsage::KvCache);
    let vc = zeroed(nkv * hd * 2, BufferUsage::KvCache);
    let dst = zeroed(nh * hd * 4, BufferUsage::Activations);
    let mut bindings = Bindings::new();
    bindings
        .bind(t.x, x.as_ref())
        .bind(t.qw, qw.as_ref())
        .bind(t.pos, pos.as_ref())
        .bind(t.kc, kc.as_ref())
        .bind(t.vc, vc.as_ref())
        .bind(t.dst, dst.as_ref());
    let decode = || be_.execute(plan.as_ref(), &bindings);

    decode().expect("the control decode");
    let injected = "injected: no live decode params";
    crate::adapter::exec::TEST_LIVE_PARAMS_FAILURE.with(|f| f.set(Some(injected)));
    let failed = decode();
    crate::adapter::exec::TEST_LIVE_PARAMS_FAILURE.with(|f| f.set(None));
    let error = failed.expect_err("the live params failed").to_string();
    assert!(error.contains(injected), "another failure: {error}");
    decode().expect("a decode after the failed one");
    eprintln!("{LIVE_PARAMS_CHILD_RAN}");
}

/// The positions a replay may decode to are the rows of the KV cache it reads all of; a window
/// shorter than the cache bounds nothing.
#[test]
fn the_replay_depth_is_the_rows_of_an_unwindowed_cache() {
    let graph = |mask| {
        let mut g = rope_attention(2, 1, 8, 16).g;
        for op in &mut g.ops {
            if let Op::Attention { mask: m, .. } = op {
                *m = mask;
            }
        }
        g
    };
    assert_eq!(replay_depth(&graph(AttnMask::Causal)), 16);
    assert_eq!(replay_depth(&graph(AttnMask::SlidingWindow(8))), usize::MAX);
    assert_eq!(replay_depth(&graph(AttnMask::SlidingWindow(16))), 16);
    check_replay_depth(16, 16).expect("the last row");
    check_replay_depth(17, 16).expect_err("past the last row");
    // The shorter of the two caches is the bound.
    let mut t = rope_attention(2, 1, 8, 16);
    let short = t.g.input(TensorDesc::new(vec![12 * 8], DType::F16));
    for op in &mut t.g.ops {
        if let Op::Attention { v_cache, .. } = op {
            *v_cache = short;
        }
    }
    assert_eq!(replay_depth(&t.g), 12);
    // A window bounds nothing only where K and V wrap at the same row.
    for op in &mut t.g.ops {
        if let Op::Attention { mask, .. } = op {
            *mask = AttnMask::SlidingWindow(8);
        }
    }
    assert_eq!(replay_depth(&t.g), 12);
}

/// A position negative as `i32` is refused, but for the -1 by which `params` say that nothing has
/// been decoded.
#[test]
fn a_negative_decode_position_is_refused() {
    assert_eq!(held_through(0).unwrap(), 1);
    assert_eq!(held_in_params(u32::MAX).unwrap(), 0);
    assert_eq!(held_in_params(4).unwrap(), 5);
    held_through(u32::MAX).expect_err("-1 as a position");
    held_through(-600i32 as u32).expect_err("a negative position");
    held_in_params(-2i32 as u32).expect_err("a last position below -1");
}

/// Rows of the KV cache the decodes of [`decode_over_a_short_cache`] read.
const SHORT_ROWS: usize = 3;

/// Give the cache that keeps `g`'s pace one of `step_ms` a step, measured over one row, in place of
/// what this host happened to time.
fn set_pace(g: &Graph, b: &Bindings, step_ms: u64) {
    let cache = crate::adapter::replay::paced_cache(g).expect("a cache that keeps a pace");
    let cache = b.get(cache).expect("a bound cache");
    let cache = crate::buffer::as_vk_buf(cache).expect("this backend's buffer");
    cache.pace.set(crate::pacing::Pace {
        step_ns: step_ms * 1_000_000,
        depth: 1,
    });
}

/// A backend with `edit` applied to its Vulkan config, and a decode over [`SHORT_ROWS`] KV rows,
/// attending under `attend`, that ends in an argmax: `body` gets the backend, the graph, its
/// bindings and the positions setter.
fn decode_over_a_short_cache(
    attend: AttnMask,
    edit: impl FnOnce(&mut infr_core::config::VulkanCfg),
    body: impl FnOnce(&VulkanBackend, &Graph, &Bindings, &dyn Fn(i32)),
) {
    let mut cfg = crate::test_config();
    edit(&mut cfg.kernels.vulkan);
    let opened = VulkanBackend::new_with(std::sync::Arc::new(cfg));
    let Some(be_) = infr_testkit::gpu_or_skip_noted(opened) else {
        return; // no GPU — self-skip
    };
    let (nh, nkv, hd) = (2usize, 1usize, 128usize);
    let RopeAttention {
        mut g,
        x,
        qw,
        pos,
        kc,
        vc,
        dst,
    } = rope_attention(nh, nkv, hd, SHORT_ROWS);
    for op in &mut g.ops {
        if let Op::Attention { mask, .. } = op {
            *mask = attend;
        }
    }
    let id = g.output(TensorDesc::new(vec![1], DType::I32));
    g.push(Op::Argmax {
        x: dst,
        dst: id,
        n: (nh * hd) as u32,
        rows: 1,
    });
    let zeros = |bytes: usize, usage| {
        let b = be_.alloc(bytes, usage).unwrap();
        be_.upload(b.as_ref(), &vec![0; bytes]).unwrap();
        b
    };
    let xb = zeros(nh * hd * 4, BufferUsage::Activations);
    let wb = zeros(hd * 4, BufferUsage::Weights);
    let pb = zeros(4, BufferUsage::Staging);
    let kb = zeros(SHORT_ROWS * nkv * hd * 2, BufferUsage::KvCache);
    let vb = zeros(SHORT_ROWS * nkv * hd * 2, BufferUsage::KvCache);
    let out = zeros(nh * hd * 4, BufferUsage::Activations);
    let ids = zeros(4, BufferUsage::Activations);
    let mut bindings = Bindings::new();
    bindings
        .bind(x, xb.as_ref())
        .bind(qw, wb.as_ref())
        .bind(pos, pb.as_ref())
        .bind(kc, kb.as_ref())
        .bind(vc, vb.as_ref())
        .bind(dst, out.as_ref())
        .bind(id, ids.as_ref());
    let at = |p: i32| be_.upload(pb.as_ref(), bytemuck::cast_slice(&[p])).unwrap();
    body(&be_, &g, &bindings, &at);
}

/// Give the inputs and the KV cache of [`decode_over_a_short_cache`]'s decode data of their own, so
/// that every position decodes another output, and return the tensor that output lands in.
fn fill_short_decode(be_: &VulkanBackend, g: &Graph, b: &Bindings) -> TensorId {
    let data =
        |n: usize| -> Vec<f32> { (0..n).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect() };
    let mut dst = None;
    for op in &g.ops {
        match op {
            Op::QkNormRope { x, weight, .. } => {
                for (id, n) in [(*x, 256), (*weight, 128)] {
                    let buf = b.get(id).expect("a bound input");
                    be_.upload(buf, bytemuck::cast_slice(&data(n))).unwrap();
                }
            }
            Op::Attention {
                k_cache,
                v_cache,
                dst: d,
                ..
            } => {
                dst = Some(*d);
                for id in [*k_cache, *v_cache] {
                    let half: Vec<u8> = data(SHORT_ROWS * 128)
                        .iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                        .collect();
                    be_.upload(b.get(id).expect("a bound cache"), &half)
                        .unwrap();
                }
            }
            _ => {}
        }
    }
    dst.expect("an attention op")
}

/// A decode recorded whole is recorded again in several segments once decode's own cap has fallen
/// below it, only once, and decodes the same bits.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_decode_recorded_whole_is_cut_again_when_decode_arms() {
    // The outputs of positions 0 to 2, decode's cap set to `armed` after the first, and whether
    // this device gives decode a cap at all.
    let decode = |armed: usize| {
        let mut outs: Vec<Vec<u8>> = Vec::new();
        let mut separate = false;
        decode_over_a_short_cache(
            AttnMask::Causal,
            |_| (),
            |be_, g, b, at| {
                separate = be_.shared.separate_decode_cap;
                let dst = fill_short_decode(be_, g, b);
                let plan = be_.compile(g).unwrap();
                let segments = || {
                    let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
                    let guard = vk_plan.replay.lock().unwrap();
                    guard
                        .as_ref()
                        .expect("a recorded decode")
                        .recorded
                        .segment_count()
                };
                for pos in 0..SHORT_ROWS as i32 {
                    at(pos);
                    be_.execute(plan.as_ref(), b).unwrap();
                    let mut out = vec![0u8; 256 * 4];
                    be_.download(b.get(dst).expect("a bound output"), &mut out)
                        .unwrap();
                    outs.push(out);
                    let segments = segments();
                    if pos == 0 {
                        assert_eq!(segments, 1, "the first recording is whole");
                        be_.shared
                            .decode_dispatch_cap
                            .store(armed, std::sync::atomic::Ordering::Relaxed);
                    } else if separate {
                        assert_eq!(
                            segments > 1,
                            armed > 0,
                            "position {pos}: {segments} segments"
                        );
                        assert_eq!(be_.decode_recordings(), 1 + u64::from(armed > 0));
                    }
                }
            },
        );
        (outs, separate)
    };
    let (whole, separate) = decode(0);
    if !separate {
        infr_testkit::note_skip(&"decode has no cap of its own here");
        return;
    }
    assert_eq!(whole.len(), SHORT_ROWS);
    assert_ne!(whole[0], whole[1], "the positions decode different outputs");
    assert_eq!(decode(1).0, whole, "the split decode gives other bits");
}

/// The pace of a decode is kept with the first cache its attention reads, for both kinds of
/// attention a replayed decode can have.
#[test]
fn the_pace_is_kept_with_the_first_cache_an_attention_reads() {
    let graph = |sparse: bool| {
        let mut g = Graph::new();
        let f32d = |g: &mut Graph, n| g.input(TensorDesc::new(vec![n], DType::F32));
        let mut first = None;
        for _ in 0..2 {
            let (q, dst) = (f32d(&mut g, 64), f32d(&mut g, 64));
            let cache = |g: &mut Graph| g.input(TensorDesc::new(vec![8 * 64], DType::F16));
            let (k_cache, v_cache) = (cache(&mut g), cache(&mut g));
            first = first.or(Some(k_cache));
            let block_idx = g.input(TensorDesc::new(vec![1], DType::I32));
            g.push(if sparse {
                Op::MsaAttention {
                    q,
                    k_cache,
                    v_cache,
                    block_idx,
                    dst,
                    rows: 1,
                    kv_len: 1,
                    n_head: 1,
                    n_kv: 1,
                    head_dim: 64,
                    scale: 0.125,
                    block_size: 1,
                    top_k: 1,
                    pos: 0,
                }
            } else {
                Op::Attention {
                    q,
                    k_cache,
                    v_cache,
                    dst,
                    rows: 1,
                    kv_len: 1,
                    n_head: 1,
                    n_kv: 1,
                    head_dim: 64,
                    scale: 0.125,
                    mask: AttnMask::Causal,
                    pos: 0,
                    sinks: None,
                    key_bias: None,
                    comp: None,
                }
            });
        }
        (g, first)
    };
    for sparse in [false, true] {
        let (g, first) = graph(sparse);
        assert_eq!(
            crate::adapter::replay::paced_cache(&g),
            first,
            "sparse {sparse}"
        );
    }
    assert_eq!(crate::adapter::replay::paced_cache(&Graph::new()), None);
}

/// A chain runs only at its own cache's pace: none on a new cache, then as many steps as the last
/// one's time allows, also after a slow prefill, and what another cache measured does not count.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_chain_is_bounded_by_the_pace_of_its_own_cache() {
    decode_over_a_short_cache(
        AttnMask::Causal,
        |_| (),
        |be_, g, b, at| {
            if !be_.shared.separate_decode_cap {
                infr_testkit::note_skip(&"decode has no cap of its own here");
                return;
            }
            let (k, v) = g
                .ops
                .iter()
                .find_map(|op| match op {
                    Op::Attention {
                        k_cache, v_cache, ..
                    } => Some((*k_cache, *v_cache)),
                    _ => None,
                })
                .expect("an attention op");
            let cell = |b: &Bindings, id| {
                let buf = b.get(id).expect("a bound cache");
                buf.as_any()
                    .downcast_ref::<crate::VkBuffer>()
                    .expect("this backend's buffer")
                    .pace
                    .get()
            };
            let set = |ms: u64| set_pace(g, b, ms);
            // The ids a chain of `n` from position 0 gives, after `ms` a step was measured.
            let chain = |ms: Option<u64>, n: usize| {
                let plan = be_.compile(g).unwrap();
                at(0);
                if let Some(ms) = ms {
                    set(ms);
                }
                let ids = be_.execute_chain(plan.as_ref(), b, n).unwrap();
                (ids.map(|ids| ids.len()), plan)
            };
            // A slow prefill first: it arms its own cap and leaves the chain alone.
            be_.observe_forward(
                3 * infr_core::SUBMIT_DANGER_NS,
                750,
                crate::pacing::Phase::Prefill,
            );
            let (first, plan) = chain(None, 3);
            assert_eq!(first, None, "a new cache has no pace");
            assert_eq!(cell(b, k), None, "a declined chain ran a step");
            // The next run on this backend starts its count over, and keeps what the caps learned.
            let caps = (be_.submit_cap_now(), be_.decode_submit_cap_now());
            assert!(
                caps.0 > 0 && caps.1 == 0,
                "only the prefill armed: {caps:?}"
            );
            assert_eq!(be_.chains_unpaced(), 1, "a declined chain is counted");
            be_.reset_run_state();
            assert_eq!(be_.chains_unpaced(), 0, "the count outlived its run");
            assert_eq!((be_.submit_cap_now(), be_.decode_submit_cap_now()), caps);
            // The declined chain's step alone, then a chain at the pace it measured.
            be_.execute(plan.as_ref(), b).unwrap();
            assert_eq!(cell(b, k).expect("a pace").depth, 1);
            let ids = be_.execute_chain(plan.as_ref(), b, 2).unwrap();
            assert_eq!(ids.map(|ids| ids.len()), Some(2));
            assert_eq!(cell(b, k).expect("a pace").depth, 3);
            // A second reply on the cache chains at once; a slow step cuts it, or ends it.
            assert_eq!(chain(Some(1), 3).0, Some(3));
            // A recording that names no cache to keep a pace with runs no chain, though the cache it
            // decodes into has one: one row held and a chain of two fit the depth.
            let plan = be_.compile(g).unwrap();
            at(0);
            be_.execute(plan.as_ref(), b).unwrap();
            let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
            let mut replay = vk_plan.replay.lock().unwrap();
            replay.as_mut().expect("a recorded decode").paced_cache = None;
            drop(replay);
            let ids = be_.execute_chain(plan.as_ref(), b, 2).unwrap();
            assert_eq!(ids, None, "a chain without a bound");
            assert_eq!(
                chain(Some(200), 3).0,
                Some(2),
                "two steps of 200 ms fit in half a second"
            );
            assert_eq!(chain(Some(300), 3).0, None);
            // One row held of three: three steps would run past the cache, the two that fit the
            // time do not.
            let plan = be_.compile(g).unwrap();
            at(0);
            be_.execute(plan.as_ref(), b).unwrap();
            set(200);
            let ids = be_.execute_chain(plan.as_ref(), b, SHORT_ROWS).unwrap();
            assert_eq!(ids.map(|ids| ids.len()), Some(SHORT_ROWS - 1));
            assert_eq!(be_.max_decode_chain(), usize::MAX, "a pace is no cap");
            // Another session's cache on the same backend: no pace of its own, and it moves only its.
            set(7);
            let mine = cell(b, k);
            let zeros = |id| {
                let bytes = b.get(id).expect("a bound cache").len_bytes();
                let buf = be_.alloc(bytes, BufferUsage::KvCache).unwrap();
                be_.upload(buf.as_ref(), &vec![0; bytes]).unwrap();
                buf
            };
            let (kb, vb) = (zeros(k), zeros(v));
            let mut other = Bindings::new();
            for id in (0..g.tensors.len()).map(|i| TensorId(i as u32)) {
                if let Some(buf) = b.get(id) {
                    other.bind(id, buf);
                }
            }
            other.bind(k, kb.as_ref()).bind(v, vb.as_ref());
            let plan = be_.compile(g).unwrap();
            at(0);
            assert!(
                be_.execute_chain(plan.as_ref(), &other, 2)
                    .unwrap()
                    .is_none()
            );
            be_.execute(plan.as_ref(), &other).unwrap();
            assert!(cell(&other, k).is_some());
            assert_eq!(
                cell(b, k),
                mine,
                "another cache's step moved this one's pace"
            );
        },
    );
}

/// A single replay after a chain decodes the position the chain left off at, with the bits it has
/// after as many single replays.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_chain_hands_over_to_a_single_replay() {
    // The output of the last position, reached by single replays or by a chain and one of them.
    let last = |chained: bool, positions: usize| {
        let mut out = None;
        decode_over_a_short_cache(
            AttnMask::Causal,
            |_| (),
            |be_, g, b, at| {
                if be_.max_decode_chain() < 2 {
                    infr_testkit::note_skip(&"this device chains no decode");
                    return;
                }
                let dst = fill_short_decode(be_, g, b);
                let plan = be_.compile(g).unwrap();
                at(0);
                let single = || be_.execute(plan.as_ref(), b).unwrap();
                if chained {
                    set_pace(g, b, 1);
                    let ids = be_.execute_chain(plan.as_ref(), b, positions - 1).unwrap();
                    assert_eq!(ids.map(|ids| ids.len()), Some(positions - 1));
                } else {
                    (1..positions).for_each(|_| single());
                }
                single();
                let mut bytes = vec![0u8; 256 * 4];
                be_.download(b.get(dst).expect("a bound output"), &mut bytes)
                    .unwrap();
                out = Some(bytes);
            },
        );
        out
    };
    let Some(want) = last(false, SHORT_ROWS) else {
        return;
    };
    assert_ne!(
        last(false, SHORT_ROWS - 1).as_ref(),
        Some(&want),
        "the last two positions decode the same output, so a position off by one would pass"
    );
    assert_eq!(
        last(true, SHORT_ROWS),
        Some(want),
        "the replay after the chain gives other bits"
    );
}

/// The refusal `run` must give, naming `why`.
fn refused<T: std::fmt::Debug>(run: Result<T>, why: &str) {
    let e = run.expect_err("the decode ran").to_string();
    assert!(e.contains(why), "{e}");
}

const PAST: &str = "-row KV cache";
const NEGATIVE: &str = "is negative";

/// A replay and a chain that would decode past the KV cache's rows, or from a negative position,
/// are refused, and one up to the last row runs.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_replay_past_the_kv_cache_is_refused() {
    decode_over_a_short_cache(
        AttnMask::Causal,
        |_| {},
        |be_, g, bindings, at| {
            let plan = be_.compile(g).unwrap();
            for _ in 0..SHORT_ROWS {
                be_.execute(plan.as_ref(), bindings)
                    .expect("within the cache");
            }
            refused(be_.execute(plan.as_ref(), bindings), PAST);
            refused(be_.execute_chain(plan.as_ref(), bindings, 1), PAST);

            let plan = be_.compile(g).unwrap();
            be_.execute(plan.as_ref(), bindings)
                .expect("within the cache");
            // A slow step would cut the chain to one that fits.
            set_pace(g, bindings, 1);
            refused(be_.execute_chain(plan.as_ref(), bindings, SHORT_ROWS), PAST);
            be_.execute_chain(plan.as_ref(), bindings, SHORT_ROWS - 1)
                .expect("a chain to the last row")
                .expect("the plan chains");

            for p in [-1, -600] {
                at(p);
                let plan = be_.compile(g).unwrap();
                refused(be_.execute(plan.as_ref(), bindings), NEGATIVE);
                refused(be_.execute_chain(plan.as_ref(), bindings, 1), NEGATIVE);
            }
        },
    );
}

/// The same bounds on a decode whose position the host gives each step, replayed
/// (`gpu_pos = false`) and recorded anew (`replay = false`).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_host_positioned_decode_past_the_kv_cache_is_refused() {
    let edits: [fn(&mut infr_core::config::VulkanCfg); 2] =
        [|v| v.gpu_pos = false, |v| v.replay = false];
    for edit in edits {
        decode_over_a_short_cache(AttnMask::Causal, edit, |be_, g, bindings, at| {
            let plan = be_.compile(g).unwrap();
            for p in [0, SHORT_ROWS as i32 - 1] {
                at(p);
                be_.execute(plan.as_ref(), bindings)
                    .expect("within the cache");
            }
            at(SHORT_ROWS as i32);
            refused(be_.execute(plan.as_ref(), bindings), PAST);
            for p in [-1, -600] {
                at(p);
                refused(be_.execute(plan.as_ref(), bindings), NEGATIVE);
            }
        });
    }
}

/// Under a window shorter than the cache nothing bounds the depth, and a negative first position is
/// still refused, before anything runs; the plan then takes a valid one.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_windowed_replay_from_a_negative_position_is_refused() {
    use crate::adapter::replay::TEST_STOP_AFTER_FIRST_POSITION as STOP;
    decode_over_a_short_cache(
        AttnMask::SlidingWindow(SHORT_ROWS - 1),
        |_| {},
        |be_, g, bindings, at| {
            let plan = be_.compile(g).unwrap();
            // The negative runs stop after the check, so none of them can reach the device
            // whatever the check answers.
            STOP.with(|s| s.set(true));
            at(0);
            refused(be_.execute(plan.as_ref(), bindings), "test stop");
            for p in [-1, -600] {
                at(p);
                let named = format!("position {p} is negative");
                refused(be_.execute(plan.as_ref(), bindings), &named);
                refused(be_.execute_chain(plan.as_ref(), bindings, 1), &named);
            }
            STOP.with(|s| s.set(false));
            at(0);
            // Past the cache's rows too: the window wraps them.
            for _ in 0..=SHORT_ROWS {
                be_.execute(plan.as_ref(), bindings)
                    .expect("a windowed decode");
            }
        },
    );
}

/// Compile asks [`compile_refusal`], which refuses a batched attention before planning. Its answer
/// ([`graph_decode_eligible`]) must be that of the full [`graph_decode_refusal`], for a replayable
/// graph and for each reason to refuse one.
#[test]
fn the_early_refusal_answers_as_the_full_one() {
    type Change = fn(&mut RopeAttention);
    type Expected = fn(&Option<DecodeRefusal>) -> bool;

    fn attention(r: &mut RopeAttention, change: impl FnOnce(&mut Op)) {
        let op =
            r.g.ops
                .iter_mut()
                .find(|op| matches!(op, Op::Attention { .. }));
        change(op.expect("the fixture has an attention"));
    }
    fn batched(r: &mut RopeAttention) {
        attention(r, |op| {
            if let Op::Attention { rows, .. } = op {
                *rows = 2;
            }
        });
    }
    fn lone_f16_kv_write(r: &mut RopeAttention) {
        let src = r.g.internal(TensorDesc::new(vec![8], DType::F16));
        r.g.ops.insert(
            0,
            Op::WriteKv {
                src,
                cache: r.kc,
                rows: 1,
                row_stride: 8,
                src_off: 0,
                src_stride: 8,
                bias: None,
                pos: 0,
            },
        );
    }

    let cases: [(&str, Change, Expected); 10] = [
        ("replayable", |_| {}, |why| why.is_none()),
        (
            "opted out",
            |r| r.g.no_decode_replay = true,
            |why| matches!(why, Some(DecodeRefusal::GraphOptOut)),
        ),
        ("several rows", batched, |why| {
            matches!(why, Some(DecodeRefusal::AttentionShape { rows: 2, .. }))
        }),
        (
            "an odd head",
            |r| {
                attention(r, |op| {
                    if let Op::Attention { head_dim, .. } = op {
                        *head_dim = 6;
                    }
                });
            },
            |why| matches!(why, Some(DecodeRefusal::AttentionShape { head_dim: 6, .. })),
        ),
        (
            "a lone f16 KV write (plain)",
            |r| {
                let src = r.g.internal(TensorDesc::new(vec![8], DType::F16));
                r.g.ops.insert(
                    0,
                    Op::WriteKv {
                        src,
                        cache: r.kc,
                        rows: 1,
                        row_stride: 8,
                        src_off: 0,
                        src_stride: 0,
                        bias: None,
                        pos: 0,
                    },
                );
            },
            |why| why.is_none(),
        ),
        ("an addressed f16 KV write", lone_f16_kv_write, |why| {
            matches!(
                why,
                Some(DecodeRefusal::NoDynKernel {
                    kind: "AddressedF16WriteKv",
                    ..
                })
            )
        }),
        (
            "a temperature",
            |r| {
                r.g.push(Op::AttnTemp {
                    x: r.dst,
                    dst: r.dst,
                    rows: 1,
                    n: 4,
                    pos: 0,
                    floor_scale: 8,
                    scale: 0.1,
                    offset: 0,
                });
            },
            |why| why.is_none(),
        ),
        (
            "two KV lengths",
            |r| {
                let mut second = r.g.ops.last().expect("the attention").clone();
                if let Op::Attention { kv_len, .. } = &mut second {
                    *kv_len += 1;
                }
                r.g.ops.push(second);
            },
            |why| matches!(why, Some(DecodeRefusal::MixedKvLen { .. })),
        ),
        (
            "a mixed KV cache",
            |r| r.g.tensors[r.kc.0 as usize].desc.dtype = DType::Q8_0,
            |why| matches!(why, Some(DecodeRefusal::KvDtype { .. })),
        ),
        (
            "no rope",
            |r| {
                r.g.ops.remove(0);
            },
            |why| matches!(why, Some(DecodeRefusal::NotADecode)),
        ),
    ];
    for (name, change, expected) in cases {
        let mut r = rope_attention(2, 1, 8, 4);
        change(&mut r);
        let why = graph_decode_refusal(&r.g);
        assert!(expected(&why), "{name}: {why:?}");
        assert_eq!(graph_decode_eligible(&r.g), why.is_none(), "{name}");
    }
}

/// One recording of a decode step with gpt-oss's routed experts, replayed over an input that
/// routes to other experts: the selection, the biases and the expert GEMVs are read on the GPU at
/// replay, so each step's output is a fresh recording's, bit for bit.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_replayed_decode_routes_the_biased_experts_afresh() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    const NE: usize = 64;
    const NFF: usize = 64;
    const N_EXPERT: usize = 6;
    const N_USED: usize = 2;
    // The KV rows: the replayed steps advance through them.
    const ROWS: usize = 4;
    let (nh, nkv, hd) = (2usize, 1usize, 128usize);
    let RopeAttention {
        mut g,
        x,
        qw,
        pos,
        kc,
        vc,
        dst,
    } = rope_attention(nh, nkv, hd, ROWS);
    let f32s = |n: usize, scale: f32, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| scale * (((i * 13 + salt) % 29) as f32 - 14.0))
            .collect()
    };
    let router_w = f32s(N_EXPERT * NE, 0.02, 3);
    let router_bias: Vec<f32> = (0..N_EXPERT).map(|e| 0.1 * e as f32 - 0.25).collect();
    let inputs = [f32s(NE, 0.05, 1), f32s(NE, -0.05, 9)];
    let selected = |x: &[f32]| {
        let logits: Vec<f32> = router_w
            .chunks(NE)
            .zip(&router_bias)
            .map(|(row, b)| row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + b)
            .collect();
        let mut ids: Vec<usize> = (0..N_EXPERT).collect();
        ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        ids.truncate(N_USED);
        ids
    };
    assert_ne!(
        selected(&inputs[0]),
        selected(&inputs[1]),
        "the two steps must route to different experts"
    );

    let mx = g.input(TensorDesc::new(vec![1, NE], DType::F32));
    let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::F32));
    let bank = |g: &mut Graph, rows: usize, width: usize| {
        g.weight(TensorDesc::new(vec![N_EXPERT, rows, width], DType::Mxfp4))
    };
    let gate_exps = bank(&mut g, NFF, NE);
    let up_exps = bank(&mut g, NFF, NE);
    let down_exps = bank(&mut g, NE, NFF);
    let bias = |g: &mut Graph, n: usize| g.weight(TensorDesc::new(vec![n], DType::F32));
    let router_b = bias(&mut g, N_EXPERT);
    let gate_exps_b = bias(&mut g, N_EXPERT * NFF);
    let up_exps_b = bias(&mut g, N_EXPERT * NFF);
    let down_exps_b = bias(&mut g, N_EXPERT * NE);
    let out = g.output(TensorDesc::new(vec![1, NE], DType::F32));
    g.push(Op::MoeFfn {
        x: mx,
        router_x: mx,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        dst: out,
        ne: NE as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: NFF as u32,
        scale: 1.0,
        act: Activation::SwigluOai,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: Some(router_b),
        gate_exps_b: Some(gate_exps_b),
        up_exps_b: Some(up_exps_b),
        down_exps_b: Some(down_exps_b),
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    });

    let floats = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();
    let bank_bytes = |seed| infr_testkit::synth_weight(DType::Mxfp4, N_EXPERT * NFF * NE, seed);
    let f16s: Vec<u8> = (0..ROWS * nkv * hd)
        .flat_map(|i| half::f16::from_f32((i % 7) as f32 * 0.1).to_le_bytes())
        .collect();
    let contents: Vec<(TensorId, Vec<u8>, BufferUsage)> = vec![
        (x, floats(&f32s(nh * hd, 0.05, 4)), BufferUsage::Activations),
        (qw, floats(&f32s(hd, 0.05, 5)), BufferUsage::Weights),
        (pos, 0i32.to_le_bytes().to_vec(), BufferUsage::Staging),
        (kc, f16s.clone(), BufferUsage::KvCache),
        (vc, f16s, BufferUsage::KvCache),
        (mx, floats(&inputs[0]), BufferUsage::Activations),
        (router, floats(&router_w), BufferUsage::Weights),
        (gate_exps, bank_bytes(1), BufferUsage::Weights),
        (up_exps, bank_bytes(2), BufferUsage::Weights),
        (down_exps, bank_bytes(3), BufferUsage::Weights),
        (router_b, floats(&router_bias), BufferUsage::Weights),
        (
            gate_exps_b,
            floats(&f32s(N_EXPERT * NFF, 0.3, 6)),
            BufferUsage::Weights,
        ),
        (
            up_exps_b,
            floats(&f32s(N_EXPERT * NFF, 0.25, 7)),
            BufferUsage::Weights,
        ),
        (
            down_exps_b,
            floats(&f32s(N_EXPERT * NE, 0.5, 8)),
            BufferUsage::Weights,
        ),
    ];
    let bufs: Vec<(TensorId, Box<dyn crate::Buffer>)> = contents
        .iter()
        .map(|(id, bytes, usage)| {
            let b = be_.alloc(bytes.len(), *usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            (*id, b)
        })
        .collect();
    let outputs: Vec<Box<dyn crate::Buffer>> = [nh * hd, NE]
        .iter()
        .map(|n| be_.alloc(n * 4, BufferUsage::Activations).unwrap())
        .collect();
    let mut b = Bindings::new();
    for (id, buf) in &bufs {
        b.bind(*id, buf.as_ref());
    }
    b.bind(dst, outputs[0].as_ref())
        .bind(out, outputs[1].as_ref());
    let mx_buf = &bufs.iter().find(|(id, _)| *id == mx).unwrap().1;
    let step = |plan: &dyn infr_core::backend::Plan, input: &[f32]| {
        be_.upload(mx_buf.as_ref(), &floats(input)).unwrap();
        be_.execute(plan, &b).unwrap();
        let mut got = vec![0u8; NE * 4];
        be_.download(outputs[1].as_ref(), &mut got).unwrap();
        got
    };

    let plan = be_.compile(&g).unwrap();
    let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
    assert!(
        vk_plan.eligible,
        "the graph must take the record-once replay path"
    );
    let replayed = inputs.each_ref().map(|x| step(plan.as_ref(), x));
    assert_eq!(
        be_.decode_recordings(),
        1,
        "the second step did not replay the first one's recording"
    );
    assert_ne!(replayed[0], replayed[1], "the two steps read one output");
    for (input, replayed) in inputs.iter().zip(&replayed) {
        let fresh = be_.compile(&g).unwrap();
        assert_eq!(
            &step(fresh.as_ref(), input),
            replayed,
            "the replay disagrees with a fresh recording"
        );
    }
    assert_eq!(be_.decode_recordings(), 3, "a fresh plan records its own");
}

/// A latent-attention layer's decode as the runner orders it: the key row, its rope in place in
/// f32, then `Op::Mla`, which has no dyn kernel.
fn mla_graph() -> Graph {
    let mut g = super::kv_write_fusion::mla_kv_case(false).0;
    let mut t = || g.input(TensorDesc::new(vec![4], DType::F32));
    let (q, k_cache, wk_b, wv_b, dst) = (t(), t(), t(), t(), t());
    g.push(Op::Mla {
        q,
        k_cache,
        wk_b,
        wv_b,
        dst,
        rows: 1,
        kv_len: 1,
        n_head: 1,
        q_head_dim: 4,
        kv_lora_rank: 4,
        qk_nope_dim: 2,
        qk_rope_dim: 2,
        v_head_dim: 4,
        scale: 1.0,
        mask: infr_core::AttnMask::Causal,
        pos: 0,
        theta: 1e4,
        freq_factors: None,
        key_bias: None,
        sinks: None,
    });
    g
}

/// The name a graph with a batched attention is noted under: the attention's shape, or the
/// opt-out or missing kernel that stands ahead of it.
#[test]
fn a_batched_graph_is_noted_under_its_attention_or_what_stands_ahead() {
    let noted = |g: &Graph| compile_refusal(g).map(DecodeRefusal::name);
    let mut batched = rope_attention(2, 1, 8, 4).g;
    for op in &mut batched.ops {
        if let Op::Attention { rows, .. } = op {
            *rows = 2;
        }
    }
    assert_eq!(noted(&batched), Some("AttentionShape"));
    let latent = mla_graph();
    let mla = latent.ops.last().expect("the graph has an Op::Mla").clone();
    batched.ops.push(mla);
    assert_eq!(noted(&batched), Some("Mla"));
    batched.no_decode_replay = true;
    assert_eq!(noted(&batched), Some("GraphOptOut"));
}

/// The name a latent-attention graph is refused under is the one the tolerance gate's cases
/// expect of their models: the op with no dyn kernel, not the f32 key rope that stands before it
/// and is refused on its own.
#[test]
fn a_latent_attention_graph_is_refused_as_mla() {
    let key_row = super::kv_write_fusion::mla_kv_case(false).0;
    let name = |g: &Graph| graph_decode_refusal(g).map(DecodeRefusal::name);
    assert_eq!(name(&key_row), Some("F32Rope"));
    assert_eq!(name(&mla_graph()), Some("Mla"));
}

/// The backend keeps why it refused the last graph it compiled.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn the_backend_keeps_why_it_refused_the_last_graph() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    assert_eq!(be_.decode_refusal(), None);
    be_.compile(&mla_graph()).expect("compile");
    assert_eq!(be_.decode_refusal(), Some("Mla"));
}

/// A decode graph holding `Op::Ssmax` is decode-replay eligible (`ssmax_dyn`) and produces the
/// exact same bits across multiple advancing positions as freshly compiled static executes.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn ssmax_replays_bit_identically_to_static() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    const ROWS: usize = 4;
    let (nh, nkv, hd) = (4usize, 1usize, 64usize);
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let build = |pos_val: u32, kv_len: u32| {
        let mut g = Graph::new();
        let x = g.input(f32d(nh * hd));
        let qw = g.weight(f32d(hd));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
        let s = g.weight(f32d(nh));
        let b = g.weight(f32d(nh));
        let qa = g.internal(f32d(nh * hd));
        let dst = g.output(f32d(nh * hd));
        g.push(Op::QkNormRope {
            x,
            weight: qw,
            positions: pos,
            dst: qa,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::Ssmax {
            x: qa,
            s,
            b,
            dst: qa,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            pos: pos_val,
        });
        g.push(Op::Attention {
            q: qa,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: pos_val,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        (g, x, qw, pos, kc, vc, s, b, dst)
    };
    let (g0, x, qw, pos, kc, vc, s, b, dst) = build(0, 1);
    assert!(
        decode_refusal(&be_, &g0).is_none(),
        "Op::Ssmax decode graph must be replay eligible"
    );

    let f32s = |n: usize, scale: f32, off: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + off) % 13) as f32 - 6.0) * scale)
            .collect()
    };
    let floats = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();
    let f16s: Vec<u8> = (0..ROWS * nkv * hd)
        .flat_map(|i| half::f16::from_f32((i % 7) as f32 * 0.1).to_le_bytes())
        .collect();
    let ss = [-0.45f32, 0.35, -0.25, 0.65];
    let sb = [0.85f32, 1.15, 0.55, 0.95];

    let run_seq = |replay: bool| -> Vec<Vec<u8>> {
        let mut cfg = be_.cfg().clone();
        cfg.kernels.vulkan.replay = replay;
        let be_seq = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        let alloc_upload = |usage: BufferUsage, bytes: &[u8]| {
            let buf = be_seq.alloc(bytes.len(), usage).unwrap();
            be_seq.upload(buf.as_ref(), bytes).unwrap();
            buf
        };
        let xbuf = alloc_upload(BufferUsage::Activations, &floats(&f32s(nh * hd, 0.05, 4)));
        let qwbuf = alloc_upload(BufferUsage::Weights, &floats(&f32s(hd, 0.05, 5)));
        let posbuf = alloc_upload(BufferUsage::Staging, &0i32.to_le_bytes());
        let kcbuf = alloc_upload(BufferUsage::KvCache, &f16s);
        let vcbuf = alloc_upload(BufferUsage::KvCache, &f16s);
        let sbuf = alloc_upload(BufferUsage::Weights, &floats(&ss));
        let bbuf = alloc_upload(BufferUsage::Weights, &floats(&sb));
        let dstbuf = be_seq.alloc(nh * hd * 4, BufferUsage::Readback).unwrap();
        let mut bind = Bindings::new();
        bind.bind(x, xbuf.as_ref())
            .bind(qw, qwbuf.as_ref())
            .bind(pos, posbuf.as_ref())
            .bind(kc, kcbuf.as_ref())
            .bind(vc, vcbuf.as_ref())
            .bind(s, sbuf.as_ref())
            .bind(b, bbuf.as_ref())
            .bind(dst, dstbuf.as_ref());

        let mut outs = Vec::new();
        let replay_plan = replay.then(|| be_seq.compile(&g0).unwrap());
        if let Some(p) = replay_plan.as_ref() {
            let vk_plan = p.as_any().downcast_ref::<VkDecodePlan>().unwrap();
            assert!(vk_plan.eligible, "ssmax decode plan must be eligible");
        }
        for step in 0..3u32 {
            be_seq
                .upload(posbuf.as_ref(), &(step as i32).to_le_bytes())
                .unwrap();
            if let Some(p) = replay_plan.as_ref() {
                be_seq.execute(p.as_ref(), &bind).unwrap();
            } else {
                let (gs, ..) = build(step, step + 1);
                let p = be_seq.compile(&gs).unwrap();
                be_seq.execute(p.as_ref(), &bind).unwrap();
            }
            let mut got = vec![0u8; nh * hd * 4];
            be_seq.download(dstbuf.as_ref(), &mut got).unwrap();
            outs.push(got);
        }
        if replay {
            assert_eq!(
                be_seq.decode_recordings(),
                1,
                "steps 0..3 must replay one recording"
            );
        }
        outs
    };

    let static_outs = run_seq(false);
    let replay_outs = run_seq(true);
    assert_ne!(static_outs[0], static_outs[1], "pos=0 vs pos=1 must differ");
    assert_ne!(static_outs[1], static_outs[2], "pos=1 vs pos=2 must differ");
    for step in 0..3 {
        assert_eq!(
            replay_outs[step], static_outs[step],
            "ssmax decode replay diverged from static at step {step}"
        );
    }
}

/// A decode graph holding `Op::Silu`, `Op::PleGate`, `Op::HyperConnectPreGated`,
/// `Op::HyperConnectPostGated`, `Op::HyperConnectMixIndep`, and `Op::HyperConnectPostIndep` is
/// decode-replay eligible and produces the exact same bits across advancing decode steps as
/// freshly compiled static executes.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn hyper_connect_and_gates_replay_bit_identically_to_static() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    const ROWS: usize = 4;
    let (nh, nkv, hd, hc) = (4usize, 1usize, 64usize, 2usize);
    let ne = nh * hd;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let build = |pos_val: u32, kv_len: u32| {
        let mut g = Graph::new();
        let x_hc = g.input(f32d(hc * ne));
        let gate_hc = g.input(f32d(hc * ne));
        let inj = g.input(f32d(hc));
        let mixes = g.input(f32d(2 * hc));
        let hc_scale_w = g.weight(f32d(2));
        let hc_base_w = g.weight(f32d(2 * hc));
        let ple_k = g.input(f32d(hc * ne));
        let ple_v = g.input(f32d(ne));
        let ple_hs = g.weight(f32d(hc * ne));
        let ple_valid = g.input(f32d(1));
        let qw = g.weight(f32d(hd));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));

        let pre_gated = g.internal(f32d(ne));
        let silu_out = g.internal(f32d(ne));
        let qa = g.internal(f32d(ne));
        let attn_out = g.internal(f32d(ne));
        let post_gated = g.internal(f32d(hc * ne));
        let pre_indep = g.internal(f32d(hc));
        let post_indep = g.internal(f32d(hc));
        let post_indep_out = g.internal(f32d(hc * ne));
        let dst = g.output(f32d(hc * ne));

        g.push(Op::HyperConnectPreGated {
            x: x_hc,
            gate: gate_hc,
            dst: pre_gated,
            rows: 1,
            hc: hc as u32,
            n_embd: ne as u32,
        });
        g.push(Op::Silu {
            x: pre_gated,
            dst: silu_out,
            n: ne as u32,
        });
        g.push(Op::QkNormRope {
            x: silu_out,
            weight: qw,
            positions: pos,
            dst: qa,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::Attention {
            q: qa,
            k_cache: kc,
            v_cache: vc,
            dst: attn_out,
            rows: 1,
            kv_len,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: pos_val,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::HyperConnectPostGated {
            x: attn_out,
            residual: x_hc,
            inject: inj,
            dst: post_gated,
            rows: 1,
            hc: hc as u32,
            n_embd: ne as u32,
        });
        g.push(Op::HyperConnectMixIndep {
            mixes,
            scale: hc_scale_w,
            base: hc_base_w,
            pre: pre_indep,
            post: post_indep,
            rows: 1,
            hc: hc as u32,
            eps: 1e-6,
            magnitude: 2.0,
        });
        g.push(Op::HyperConnectPostIndep {
            x: attn_out,
            residual: post_gated,
            post: post_indep,
            dst: post_indep_out,
            rows: 1,
            hc: hc as u32,
            n_embd: ne as u32,
        });
        g.push(Op::PleGate {
            key: ple_k,
            query: post_indep_out,
            value: ple_v,
            hc_scale: Some(ple_hs),
            valid: Some(ple_valid),
            dst,
            rows: 1,
            hc: hc as u32,
            n_embd: ne as u32,
            copysign: true,
        });
        (
            g, x_hc, gate_hc, inj, mixes, hc_scale_w, hc_base_w, ple_k, ple_v, ple_hs, ple_valid,
            qw, pos, kc, vc, dst,
        )
    };
    let (
        g0,
        x_hc,
        gate_hc,
        inj,
        mixes,
        hc_scale_w,
        hc_base_w,
        ple_k,
        ple_v,
        ple_hs,
        ple_valid,
        qw,
        pos,
        kc,
        vc,
        dst,
    ) = build(0, 1);
    assert!(
        decode_refusal(&be_, &g0).is_none(),
        "hyper-connect + silu + ple_gate decode graph must be replay eligible"
    );

    let f32s = |n: usize, scale: f32, off: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + off) % 13) as f32 - 6.0) * scale)
            .collect()
    };
    let floats = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();
    let f16s: Vec<u8> = (0..ROWS * nkv * hd)
        .flat_map(|i| half::f16::from_f32((i % 7) as f32 * 0.1).to_le_bytes())
        .collect();

    let run_seq = |replay: bool| -> Vec<Vec<u8>> {
        let mut cfg = be_.cfg().clone();
        cfg.kernels.vulkan.replay = replay;
        let be_seq = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        let alloc_upload = |usage: BufferUsage, bytes: &[u8]| {
            let buf = be_seq.alloc(bytes.len(), usage).unwrap();
            be_seq.upload(buf.as_ref(), bytes).unwrap();
            buf
        };
        let x_hc_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(hc * ne, 0.05, 1)));
        let gate_hc_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(hc * ne, 0.1, 2)));
        let inj_b = alloc_upload(BufferUsage::Activations, &floats(&[0.3f32, -0.4]));
        let mixes_b = alloc_upload(
            BufferUsage::Activations,
            &floats(&[0.2f32, -0.1, 0.5, -0.3]),
        );
        let hc_scale_b = alloc_upload(BufferUsage::Weights, &floats(&[0.8f32, 1.2]));
        let hc_base_b = alloc_upload(BufferUsage::Weights, &floats(&[0.1f32, -0.2, 0.3, -0.1]));
        let ple_k_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(hc * ne, 0.07, 3)));
        let ple_v_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(ne, 0.09, 4)));
        let ple_hs_b = alloc_upload(BufferUsage::Weights, &floats(&f32s(hc * ne, 0.03, 5)));
        let ple_valid_b = alloc_upload(BufferUsage::Activations, &floats(&[1.0f32]));
        let qw_b = alloc_upload(BufferUsage::Weights, &floats(&f32s(hd, 0.05, 6)));
        let pos_b = alloc_upload(BufferUsage::Staging, &0i32.to_le_bytes());
        let kc_b = alloc_upload(BufferUsage::KvCache, &f16s);
        let vc_b = alloc_upload(BufferUsage::KvCache, &f16s);
        let dst_b = be_seq.alloc(hc * ne * 4, BufferUsage::Readback).unwrap();
        let mut bind = Bindings::new();
        bind.bind(x_hc, x_hc_b.as_ref())
            .bind(gate_hc, gate_hc_b.as_ref())
            .bind(inj, inj_b.as_ref())
            .bind(mixes, mixes_b.as_ref())
            .bind(hc_scale_w, hc_scale_b.as_ref())
            .bind(hc_base_w, hc_base_b.as_ref())
            .bind(ple_k, ple_k_b.as_ref())
            .bind(ple_v, ple_v_b.as_ref())
            .bind(ple_hs, ple_hs_b.as_ref())
            .bind(ple_valid, ple_valid_b.as_ref())
            .bind(qw, qw_b.as_ref())
            .bind(pos, pos_b.as_ref())
            .bind(kc, kc_b.as_ref())
            .bind(vc, vc_b.as_ref())
            .bind(dst, dst_b.as_ref());

        let mut outs = Vec::new();
        let replay_plan = replay.then(|| be_seq.compile(&g0).unwrap());
        if let Some(p) = replay_plan.as_ref() {
            let vk_plan = p.as_any().downcast_ref::<VkDecodePlan>().unwrap();
            assert!(
                vk_plan.eligible,
                "hyper-connect + gates decode plan must be eligible"
            );
        }
        for step in 0..3u32 {
            be_seq
                .upload(pos_b.as_ref(), &(step as i32).to_le_bytes())
                .unwrap();
            let valid_v = if step == 1 { 0.0f32 } else { 1.0f32 };
            be_seq
                .upload(ple_valid_b.as_ref(), &valid_v.to_le_bytes())
                .unwrap();
            if let Some(p) = replay_plan.as_ref() {
                be_seq.execute(p.as_ref(), &bind).unwrap();
            } else {
                let (gs, ..) = build(step, step + 1);
                let p = be_seq.compile(&gs).unwrap();
                be_seq.execute(p.as_ref(), &bind).unwrap();
            }
            let mut got = vec![0u8; hc * ne * 4];
            be_seq.download(dst_b.as_ref(), &mut got).unwrap();
            outs.push(got);
        }
        if replay {
            assert_eq!(
                be_seq.decode_recordings(),
                1,
                "steps 0..3 must replay one recording"
            );
        }
        outs
    };

    let static_outs = run_seq(false);
    let replay_outs = run_seq(true);
    assert_ne!(
        static_outs[0], static_outs[1],
        "step 0 vs step 1 must differ"
    );
    assert_ne!(
        static_outs[1], static_outs[2],
        "step 1 vs step 2 must differ"
    );
    for step in 0..3 {
        assert_eq!(
            replay_outs[step], static_outs[step],
            "hyper-connect + gates decode replay diverged from static at step {step}"
        );
    }
}

/// A decode graph holding `Op::Kda` (at `kd == 128`, exercising `kda_decode`, with persistent
/// state mutated in place across steps) is decode-replay eligible and produces the exact same
/// output and final state bits across 3 advancing steps as static execution.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kda_replays_bit_identically_to_static() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    const ROWS: usize = 4;
    let (nh, nkv, hd) = (4usize, 1usize, 64usize);
    let (nv, nk, kd, vd) = (4usize, 2usize, 128usize, 128usize);
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);

    for gate_lower_bound in [None, Some(-5.0f32)] {
        let build = |pos_val: u32, kv_len: u32| {
            let mut g = Graph::new();
            let x = g.input(f32d(nh * hd));
            let qw = g.weight(f32d(hd));
            let pos = g.input(TensorDesc::new(vec![1], DType::I32));
            let kc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
            let vc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
            let qa = g.internal(f32d(nh * hd));
            let attn_out = g.output(f32d(nh * hd));

            let kq = g.input(f32d(nk * kd));
            let kk = g.input(f32d(nk * kd));
            let kv = g.input(f32d(nv * vd));
            let kb = g.input(f32d(nv));
            let ka = g.input(f32d(nv * kd));
            let kac = g.weight(f32d(nv));
            let kdt = g.weight(f32d(nv * kd));
            let kstate = g.input(f32d(nv * kd * vd));
            let kdst = g.output(f32d(nv * vd));

            g.push(Op::QkNormRope {
                x,
                weight: qw,
                positions: pos,
                dst: qa,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e6,
                eps: 1e-6,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            g.push(Op::Attention {
                q: qa,
                k_cache: kc,
                v_cache: vc,
                dst: attn_out,
                rows: 1,
                kv_len,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                mask: AttnMask::Causal,
                pos: pos_val,
                sinks: None,
                key_bias: None,
                comp: None,
            });
            g.push(Op::Kda {
                q: kq,
                k: kk,
                v: kv,
                b: kb,
                a: ka,
                a_coef: kac,
                dt_bias: kdt,
                state: kstate,
                dst: kdst,
                rows: 1,
                n_vhead: nv as u32,
                n_khead: nk as u32,
                head_k: kd as u32,
                head_v: vd as u32,
                eps: 1e-6,
                gate_lower_bound,
                src_stride: 0,
            });
            (
                g, x, qw, pos, kc, vc, attn_out, kq, kk, kv, kb, ka, kac, kdt, kstate, kdst,
            )
        };
        let (g0, x, qw, pos, kc, vc, attn_out, kq, kk, kv, kb, ka, kac, kdt, kstate, kdst) =
            build(0, 1);
        assert!(
            decode_refusal(&be_, &g0).is_none(),
            "Op::Kda decode graph must be replay eligible (lb={gate_lower_bound:?})"
        );

        let f32s = |n: usize, scale: f32, off: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 7 + off) % 13) as f32 - 6.0) * scale)
                .collect()
        };
        let floats = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();
        let f16s: Vec<u8> = (0..ROWS * nkv * hd)
            .flat_map(|i| half::f16::from_f32((i % 7) as f32 * 0.1).to_le_bytes())
            .collect();
        let ac_vals: Vec<f32> = f32s(nv, 0.1, 12).iter().map(|v| -v.abs() - 0.1).collect();

        let run_seq = |replay: bool| -> (Vec<Vec<u8>>, Vec<u8>) {
            let mut cfg = be_.cfg().clone();
            cfg.kernels.vulkan.replay = replay;
            let be_seq = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
            let alloc_upload = |usage: BufferUsage, bytes: &[u8]| {
                let buf = be_seq.alloc(bytes.len(), usage).unwrap();
                be_seq.upload(buf.as_ref(), bytes).unwrap();
                buf
            };
            let x_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(nh * hd, 0.05, 1)));
            let qw_b = alloc_upload(BufferUsage::Weights, &floats(&f32s(hd, 0.05, 2)));
            let pos_b = alloc_upload(BufferUsage::Staging, &0i32.to_le_bytes());
            let kc_b = alloc_upload(BufferUsage::KvCache, &f16s);
            let vc_b = alloc_upload(BufferUsage::KvCache, &f16s);
            let attn_b = be_seq.alloc(nh * hd * 4, BufferUsage::Readback).unwrap();
            let kq_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(nk * kd, 0.05, 3)));
            let kk_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(nk * kd, 0.05, 4)));
            let kv_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(nv * vd, 0.05, 5)));
            let kb_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(nv, 0.1, 6)));
            let ka_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(nv * kd, 0.05, 7)));
            let kac_b = alloc_upload(BufferUsage::Weights, &floats(&ac_vals));
            let kdt_b = alloc_upload(BufferUsage::Weights, &floats(&f32s(nv * kd, 0.05, 8)));
            let kst_b = alloc_upload(
                BufferUsage::Activations,
                &floats(&f32s(nv * kd * vd, 0.02, 9)),
            );
            let kdst_b = be_seq.alloc(nv * vd * 4, BufferUsage::Readback).unwrap();

            let mut bind = Bindings::new();
            bind.bind(x, x_b.as_ref())
                .bind(qw, qw_b.as_ref())
                .bind(pos, pos_b.as_ref())
                .bind(kc, kc_b.as_ref())
                .bind(vc, vc_b.as_ref())
                .bind(attn_out, attn_b.as_ref())
                .bind(kq, kq_b.as_ref())
                .bind(kk, kk_b.as_ref())
                .bind(kv, kv_b.as_ref())
                .bind(kb, kb_b.as_ref())
                .bind(ka, ka_b.as_ref())
                .bind(kac, kac_b.as_ref())
                .bind(kdt, kdt_b.as_ref())
                .bind(kstate, kst_b.as_ref())
                .bind(kdst, kdst_b.as_ref());

            let mut outs = Vec::new();
            let replay_plan = replay.then(|| be_seq.compile(&g0).unwrap());
            if let Some(p) = replay_plan.as_ref() {
                let vk_plan = p.as_any().downcast_ref::<VkDecodePlan>().unwrap();
                assert!(vk_plan.eligible, "kda decode plan must be eligible");
            }
            for step in 0..3u32 {
                be_seq
                    .upload(pos_b.as_ref(), &(step as i32).to_le_bytes())
                    .unwrap();
                be_seq
                    .upload(
                        kv_b.as_ref(),
                        &floats(&f32s(nv * vd, 0.05, 5 + step as usize)),
                    )
                    .unwrap();
                if let Some(p) = replay_plan.as_ref() {
                    be_seq.execute(p.as_ref(), &bind).unwrap();
                } else {
                    let (gs, ..) = build(step, step + 1);
                    let p = be_seq.compile(&gs).unwrap();
                    be_seq.execute(p.as_ref(), &bind).unwrap();
                }
                let mut got = vec![0u8; nv * vd * 4];
                be_seq.download(kdst_b.as_ref(), &mut got).unwrap();
                outs.push(got);
            }
            if replay {
                assert_eq!(
                    be_seq.decode_recordings(),
                    1,
                    "steps 0..3 must replay one recording (lb={gate_lower_bound:?})"
                );
            }
            let mut st_out = vec![0u8; nv * kd * vd * 4];
            be_seq.download(kst_b.as_ref(), &mut st_out).unwrap();
            (outs, st_out)
        };

        let (static_outs, static_state) = run_seq(false);
        let (replay_outs, replay_state) = run_seq(true);
        assert_ne!(static_outs[0], static_outs[1], "step 0 vs 1 must differ");
        assert_ne!(static_outs[1], static_outs[2], "step 1 vs 2 must differ");
        for step in 0..3 {
            assert_eq!(
                replay_outs[step], static_outs[step],
                "kda decode replay diverged from static at step {step} (lb={gate_lower_bound:?})"
            );
        }
        assert_eq!(
            replay_state, static_state,
            "kda persistent state diverged under replay (lb={gate_lower_bound:?})"
        );
    }
}

/// Record-once decode replay bit-identity for biased `Op::Conv1dSilu { bias: Some(_) }`,
/// `Op::Mamba2` (both `d_state = 128` fast build and `d_state = 16` general build),
/// `Op::ReluSquared`, and ungated LatentMoE `Op::MoeFfn { ungated: true, router_ne != ne,
/// act: Activation::ReluSquared }`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn mamba2_conv_bias_relu2_and_latent_moe_replay_bit_identically_to_static() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (ne, router_ne, n_expert, n_used, nff) = (32usize, 64usize, 4usize, 2usize, 32usize);
    let (nh, hd, ds, ng, kconv, cap) = (4usize, 8usize, 128usize, 2usize, 4usize, 8usize);
    let cc = nh * hd; // 32
    let f32s = |n: usize, scale: f32, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 13) % 41) as f32 - 20.0) * scale)
            .collect()
    };
    let floats = |v: &[f32]| -> Vec<u8> { bytemuck::cast_slice(v).to_vec() };
    let build = |pos_val: u32, kv_len: u32| {
        let mut g = Graph::new();
        let x_in = g.input(TensorDesc::new(vec![1, cc], DType::F32));
        let conv_w = g.weight(TensorDesc::new(vec![cc, kconv], DType::F32));
        let conv_b = g.weight(TensorDesc::new(vec![cc], DType::F32));
        let conv_st = g.input(TensorDesc::new(vec![kconv - 1, cc], DType::F32));
        let m_b = g.input(TensorDesc::new(vec![1, ng * ds], DType::F32));
        let m_c = g.input(TensorDesc::new(vec![1, ng * ds], DType::F32));
        let m_dt = g.input(TensorDesc::new(vec![1, nh], DType::F32));
        let m_a = g.weight(TensorDesc::new(vec![nh], DType::F32));
        let m_d = g.weight(TensorDesc::new(vec![nh], DType::F32));
        let m_dtb = g.weight(TensorDesc::new(vec![nh], DType::F32));
        let m_st = g.input(TensorDesc::new(vec![nh, hd, ds], DType::F32));
        let r_x = g.input(TensorDesc::new(vec![1, router_ne], DType::F32));
        let router_w = g.weight(TensorDesc::new(vec![n_expert, router_ne], DType::F32));
        let up_exps = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let down_exps = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let qw = g.weight(TensorDesc::new(vec![cc], DType::F32));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(TensorDesc::new(vec![1, cap, cc], DType::F16));
        let vc = g.input(TensorDesc::new(vec![1, cap, cc], DType::F16));

        let conv_out = g.internal(TensorDesc::new(vec![1, cc], DType::F32));
        let m_out = g.internal(TensorDesc::new(vec![1, cc], DType::F32));
        let r2_out = g.internal(TensorDesc::new(vec![1, cc], DType::F32));
        let moe_out = g.internal(TensorDesc::new(vec![1, cc], DType::F32));
        let qr = g.internal(TensorDesc::new(vec![1, cc], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1, cc], DType::F32));

        g.push(Op::Conv1dSilu {
            x: x_in,
            weight: conv_w,
            bias: Some(conv_b),
            state: conv_st,
            dst: conv_out,
            rows: 1,
            channels: cc as u32,
            kernel: kconv as u32,
        });
        g.push(Op::Mamba2 {
            x: conv_out,
            b: m_b,
            c: m_c,
            dt: m_dt,
            a: m_a,
            d: m_d,
            dt_bias: m_dtb,
            state: m_st,
            dst: m_out,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            d_state: ds as u32,
            n_group: ng as u32,
        });
        g.push(Op::ReluSquared {
            x: m_out,
            dst: r2_out,
            n: cc as u32,
        });
        g.push(Op::MoeFfn {
            x: r2_out,
            router_x: r_x,
            router: router_w,
            gate_exps: up_exps,
            up_exps,
            down_exps,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            ungated: true,
            router_ne: router_ne as u32,
            dst: moe_out,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.5,
            act: Activation::ReluSquared,
            gating: infr_core::graph::MoeGating::Sigmoid,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        g.push(Op::QkNormRope {
            x: moe_out,
            weight: qw,
            positions: pos,
            dst: qr,
            rows: 1,
            n_head: 1,
            head_dim: cc as u32,
            rope_dim: cc as u32,
            theta: 10000.0,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::Attention {
            q: qr,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len,
            n_head: 1,
            n_kv: 1,
            head_dim: cc as u32,
            scale: 1.0 / (cc as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: pos_val,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        (
            g, x_in, conv_w, conv_b, conv_st, m_b, m_c, m_dt, m_a, m_d, m_dtb, m_st, r_x, router_w,
            up_exps, down_exps, qw, pos, kc, vc, dst,
        )
    };

    let (g0, ..) = build(0, 1);
    assert!(
        decode_refusal(&be_, &g0).is_none(),
        "Mamba2 + Conv1dSilu(bias) + ReluSquared + LatentMoE decode graph must be replay-eligible"
    );

    let q8_bytes = |v: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity((v.len() / 32) * 34);
        for blk in v.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d = amax / 127.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for &x in blk {
                out.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        out
    };
    let up_q8 = q8_bytes(&f32s(n_expert * nff * ne, 0.04, 11));
    let down_q8 = q8_bytes(&f32s(n_expert * ne * nff, 0.04, 12));
    let f16s: Vec<u8> = (0..cap * cc)
        .flat_map(|i| half::f16::from_f32((i % 7) as f32 * 0.1).to_le_bytes())
        .collect();

    let run_seq = |replay: bool| -> Vec<Vec<u8>> {
        let (
            g0,
            x_in,
            conv_w,
            conv_b,
            conv_st,
            m_b,
            m_c,
            m_dt,
            m_a,
            m_d,
            m_dtb,
            m_st,
            r_x,
            router_w,
            up_exps,
            down_exps,
            qw,
            pos,
            kc,
            vc,
            dst,
        ) = build(0, 1);
        let mut cfg = be_.cfg().clone();
        cfg.kernels.vulkan.replay = replay;
        let be_seq = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        let alloc_upload = |usage: BufferUsage, bytes: &[u8]| {
            let buf = be_seq.alloc(bytes.len(), usage).unwrap();
            be_seq.upload(buf.as_ref(), bytes).unwrap();
            buf
        };
        let x_in_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(cc, 0.08, 1)));
        let conv_w_b = alloc_upload(BufferUsage::Weights, &floats(&f32s(cc * kconv, 0.05, 2)));
        let conv_b_b = alloc_upload(BufferUsage::Weights, &floats(&f32s(cc, 0.03, 3)));
        let conv_st_b = alloc_upload(
            BufferUsage::Activations,
            &floats(&f32s((kconv - 1) * cc, 0.02, 4)),
        );
        let m_b_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(ng * ds, 0.04, 5)));
        let m_c_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(ng * ds, 0.04, 6)));
        let m_dt_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(nh, 0.05, 7)));
        let m_a_b = alloc_upload(
            BufferUsage::Weights,
            &floats(&[-0.6f32, -0.75, -0.9, -1.05]),
        );
        let m_d_b = alloc_upload(BufferUsage::Weights, &floats(&[0.4f32, 0.5, 0.6, 0.7]));
        let m_dtb_b = alloc_upload(BufferUsage::Weights, &floats(&[-1.0f32, -0.5, 0.2, 0.8]));
        let m_st_b = alloc_upload(
            BufferUsage::Activations,
            &floats(&f32s(nh * hd * ds, 0.01, 8)),
        );
        let r_x_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(router_ne, 0.06, 9)));
        let router_w_b = alloc_upload(
            BufferUsage::Weights,
            &floats(&f32s(n_expert * router_ne, 0.05, 10)),
        );
        let up_exps_b = alloc_upload(BufferUsage::Weights, &up_q8);
        let down_exps_b = alloc_upload(BufferUsage::Weights, &down_q8);
        let qw_b = alloc_upload(BufferUsage::Weights, &floats(&f32s(cc, 0.05, 13)));
        let pos_b = alloc_upload(BufferUsage::Staging, &0i32.to_le_bytes());
        let kc_b = alloc_upload(BufferUsage::KvCache, &f16s);
        let vc_b = alloc_upload(BufferUsage::KvCache, &f16s);
        let dst_b = be_seq.alloc(cc * 4, BufferUsage::Readback).unwrap();
        let mut bind = Bindings::new();
        bind.bind(x_in, x_in_b.as_ref())
            .bind(conv_w, conv_w_b.as_ref())
            .bind(conv_b, conv_b_b.as_ref())
            .bind(conv_st, conv_st_b.as_ref())
            .bind(m_b, m_b_b.as_ref())
            .bind(m_c, m_c_b.as_ref())
            .bind(m_dt, m_dt_b.as_ref())
            .bind(m_a, m_a_b.as_ref())
            .bind(m_d, m_d_b.as_ref())
            .bind(m_dtb, m_dtb_b.as_ref())
            .bind(m_st, m_st_b.as_ref())
            .bind(r_x, r_x_b.as_ref())
            .bind(router_w, router_w_b.as_ref())
            .bind(up_exps, up_exps_b.as_ref())
            .bind(down_exps, down_exps_b.as_ref())
            .bind(qw, qw_b.as_ref())
            .bind(pos, pos_b.as_ref())
            .bind(kc, kc_b.as_ref())
            .bind(vc, vc_b.as_ref())
            .bind(dst, dst_b.as_ref());

        let mut outs = Vec::new();
        let replay_plan = replay.then(|| be_seq.compile(&g0).unwrap());
        if let Some(p) = replay_plan.as_ref() {
            let vk_plan = p.as_any().downcast_ref::<VkDecodePlan>().unwrap();
            assert!(
                vk_plan.eligible,
                "Mamba2 + Conv1dSilu(bias) + ReluSquared + LatentMoE decode plan must be eligible"
            );
        }
        for step in 0..3u32 {
            be_seq
                .upload(pos_b.as_ref(), &(step as i32).to_le_bytes())
                .unwrap();
            be_seq
                .upload(
                    x_in_b.as_ref(),
                    &floats(&f32s(cc, 0.08, 20 + step as usize)),
                )
                .unwrap();
            if let Some(p) = replay_plan.as_ref() {
                be_seq.execute(p.as_ref(), &bind).unwrap();
            } else {
                let (gs, ..) = build(step, step + 1);
                let p = be_seq.compile(&gs).unwrap();
                be_seq.execute(p.as_ref(), &bind).unwrap();
            }
            let mut got = vec![0u8; cc * 4];
            be_seq.download(dst_b.as_ref(), &mut got).unwrap();
            outs.push(got);
        }
        if replay {
            assert_eq!(
                be_seq.decode_recordings(),
                1,
                "steps 0..3 must replay one recording"
            );
        }
        outs
    };

    let static_outs = run_seq(false);
    let replay_outs = run_seq(true);
    assert_ne!(
        static_outs[0], static_outs[1],
        "step 0 vs step 1 must differ"
    );
    assert_ne!(
        static_outs[1], static_outs[2],
        "step 1 vs step 2 must differ"
    );
    for step in 0..3 {
        assert_eq!(
            replay_outs[step], static_outs[step],
            "Mamba2 + Conv1dSilu(bias) + ReluSquared + LatentMoE replay diverged at step {step}"
        );
    }
}

/// `Op::AttnRes` + `Op::GatedAct` / `Op::GatedActFused` with `Activation::Situ` (including `-DQ8`
/// consumer fusion) stay decode-replay eligible and produce the exact same bits across advancing
/// decode steps as freshly compiled static executes.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn attn_res_and_situ_replay_bit_identically_to_static() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    const ROWS: usize = 4;
    let (nh, nkv, hd, n_ckpt, nff) = (4usize, 1usize, 64usize, 3usize, 128usize);
    let ne = nh * hd;
    let situ = Activation::Situ {
        beta: 2.0,
        linear_beta: 1.5,
    };
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let build = |pos_val: u32, kv_len: u32| {
        let mut g = Graph::new();
        let bank = g.input(f32d(n_ckpt * ne));
        let cur = g.input(f32d(ne));
        let score_w = g.weight(f32d(ne));
        let qw = g.weight(f32d(hd));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
        let gate_in = g.input(f32d(nff));
        let up_in = g.input(f32d(nff));
        let gu_in = g.input(f32d(2 * nff));

        let ar_out = g.internal(f32d(ne));
        let qa = g.internal(f32d(ne));
        let attn_out = g.internal(f32d(ne));
        let situ_split = g.internal(f32d(nff));
        let situ_fused = g.internal(f32d(nff));
        let combined = g.internal(f32d(nff));
        let dst = g.output(f32d(ne));

        g.push(Op::AttnRes {
            bank,
            cur,
            score_w,
            dst: ar_out,
            rows: 1,
            n_ckpt: n_ckpt as u32,
            n_embd: ne as u32,
            eps: 1e-6,
        });
        g.push(Op::QkNormRope {
            x: ar_out,
            weight: qw,
            positions: pos,
            dst: qa,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::Attention {
            q: qa,
            k_cache: kc,
            v_cache: vc,
            dst: attn_out,
            rows: 1,
            kv_len,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: pos_val,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::GatedAct {
            gate: gate_in,
            up: up_in,
            dst: situ_split,
            rows: 1,
            nff: nff as u32,
            act: situ,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        g.push(Op::GatedActFused {
            gu: gu_in,
            dst: situ_fused,
            rows: 1,
            nff: nff as u32,
            act: situ,
            swiglu_clamp: None,
        });
        g.push(Op::Add {
            a: situ_split,
            b: situ_fused,
            dst: combined,
            n: nff as u32,
        });
        g.push(Op::Add {
            a: attn_out,
            b: ar_out,
            dst,
            n: ne as u32,
        });
        // Fold `combined` into the first `nff` lanes of `dst` so Situ outputs are verified too.
        g.push(Op::Add {
            a: dst,
            b: combined,
            dst,
            n: nff as u32,
        });
        (
            g, bank, cur, score_w, qw, pos, kc, vc, gate_in, up_in, gu_in, dst,
        )
    };
    let (g0, bank, cur, score_w, qw, pos, kc, vc, gate_in, up_in, gu_in, dst) = build(0, 1);
    assert!(
        decode_refusal(&be_, &g0).is_none(),
        "AttnRes + Situ decode graph must be replay eligible"
    );

    let f32s = |n: usize, scale: f32, off: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 11 + off) % 17) as f32 - 8.0) * scale)
            .collect()
    };
    let floats = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();
    let f16s: Vec<u8> = (0..ROWS * nkv * hd)
        .flat_map(|i| half::f16::from_f32((i % 7) as f32 * 0.1).to_le_bytes())
        .collect();

    let run_seq = |replay: bool| -> Vec<Vec<u8>> {
        let mut cfg = be_.cfg().clone();
        cfg.kernels.vulkan.replay = replay;
        let be_seq = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        let alloc_upload = |usage: BufferUsage, bytes: &[u8]| {
            let buf = be_seq.alloc(bytes.len(), usage).unwrap();
            be_seq.upload(buf.as_ref(), bytes).unwrap();
            buf
        };
        let bank_b = alloc_upload(
            BufferUsage::Activations,
            &floats(&f32s(n_ckpt * ne, 0.08, 1)),
        );
        let cur_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(ne, 0.09, 2)));
        let score_b = alloc_upload(BufferUsage::Weights, &floats(&f32s(ne, 0.12, 3)));
        let qw_b = alloc_upload(BufferUsage::Weights, &floats(&f32s(hd, 0.05, 4)));
        let pos_b = alloc_upload(BufferUsage::Staging, &0i32.to_le_bytes());
        let kc_b = alloc_upload(BufferUsage::KvCache, &f16s);
        let vc_b = alloc_upload(BufferUsage::KvCache, &f16s);
        let gate_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(nff, 0.25, 5)));
        let up_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(nff, 0.2, 6)));
        let gu_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(2 * nff, 0.22, 7)));
        let dst_b = be_seq.alloc(ne * 4, BufferUsage::Readback).unwrap();
        let mut bind = Bindings::new();
        bind.bind(bank, bank_b.as_ref())
            .bind(cur, cur_b.as_ref())
            .bind(score_w, score_b.as_ref())
            .bind(qw, qw_b.as_ref())
            .bind(pos, pos_b.as_ref())
            .bind(kc, kc_b.as_ref())
            .bind(vc, vc_b.as_ref())
            .bind(gate_in, gate_b.as_ref())
            .bind(up_in, up_b.as_ref())
            .bind(gu_in, gu_b.as_ref())
            .bind(dst, dst_b.as_ref());

        let mut outs = Vec::new();
        let replay_plan = replay.then(|| be_seq.compile(&g0).unwrap());
        if let Some(p) = replay_plan.as_ref() {
            let vk_plan = p.as_any().downcast_ref::<VkDecodePlan>().unwrap();
            assert!(
                vk_plan.eligible,
                "AttnRes + Situ decode plan must be eligible"
            );
        }
        for step in 0..3u32 {
            be_seq
                .upload(pos_b.as_ref(), &(step as i32).to_le_bytes())
                .unwrap();
            if let Some(p) = replay_plan.as_ref() {
                be_seq.execute(p.as_ref(), &bind).unwrap();
            } else {
                let (gs, ..) = build(step, step + 1);
                let p = be_seq.compile(&gs).unwrap();
                be_seq.execute(p.as_ref(), &bind).unwrap();
            }
            let mut got = vec![0u8; ne * 4];
            be_seq.download(dst_b.as_ref(), &mut got).unwrap();
            outs.push(got);
        }
        if replay {
            assert_eq!(
                be_seq.decode_recordings(),
                1,
                "steps 0..3 must replay one recording"
            );
        }
        outs
    };

    let static_outs = run_seq(false);
    let replay_outs = run_seq(true);
    assert_ne!(
        static_outs[0], static_outs[1],
        "step 0 vs step 1 must differ"
    );
    assert_ne!(
        static_outs[1], static_outs[2],
        "step 1 vs step 2 must differ"
    );
    for step in 0..3 {
        assert_eq!(
            replay_outs[step], static_outs[step],
            "AttnRes + Situ replay diverged at step {step}"
        );
    }
}

/// `Op::GaussianTopk`, `Op::MatchMagnitude`, and `Op::AltupPredict` (`gemma3n`) stay decode-replay
/// eligible and produce bit-identical outputs across advancing decode steps compared to freshly
/// compiled static executes.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn gemma3n_ops_replay_bit_identically_to_static() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    const ROWS: usize = 4;
    let (nh, nkv, hd, na) = (4usize, 1usize, 64usize, 4usize);
    let ne = nh * hd;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let build = |pos_val: u32, kv_len: u32| {
        let mut g = Graph::new();
        let x_streams = g.input(f32d(na * ne));
        let coefs = g.input(f32d(na * na));
        let target = g.input(f32d(ne));
        let qw = g.weight(f32d(hd));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));

        let pred = g.internal(f32d(na * ne));
        let active = g.internal(f32d(ne));
        let qa = g.internal(f32d(ne));
        let attn_out = g.internal(f32d(ne));
        let sparsed = g.internal(f32d(ne));
        let dst = g.output(f32d(ne));

        g.push(Op::AltupPredict {
            x: x_streams,
            coefs,
            dst: pred,
            rows: 1,
            n_altup: na as u32,
            n_embd: ne as u32,
        });
        g.push(Op::CopyStrided {
            src: pred,
            src_off: 0,
            src_stride: (na * ne) as u32,
            dst: active,
            dst_off: 0,
            dst_stride: ne as u32,
            rows: 1,
            n: ne as u32,
        });
        g.push(Op::QkNormRope {
            x: active,
            weight: qw,
            positions: pos,
            dst: qa,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::Attention {
            q: qa,
            k_cache: kc,
            v_cache: vc,
            dst: attn_out,
            rows: 1,
            kv_len,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: pos_val,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::GaussianTopk {
            x: attn_out,
            dst: sparsed,
            rows: 1,
            dim: ne as u32,
            std_mul: 0.5,
        });
        g.push(Op::MatchMagnitude {
            x: sparsed,
            target,
            dst,
            rows: 1,
            dim: ne as u32,
        });
        (g, x_streams, coefs, target, qw, pos, kc, vc, dst)
    };
    let (g0, x_streams, coefs, target, qw, pos, kc, vc, dst) = build(0, 1);
    assert!(
        decode_refusal(&be_, &g0).is_none(),
        "gemma3n ops decode graph must be replay eligible"
    );

    let f32s = |n: usize, scale: f32, off: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + off) % 19) as f32 - 9.0) * scale)
            .collect()
    };
    let floats = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();
    let f16s: Vec<u8> = (0..ROWS * nkv * hd)
        .flat_map(|i| half::f16::from_f32((i % 7) as f32 * 0.1).to_le_bytes())
        .collect();

    let run_seq = |replay: bool| -> Vec<Vec<u8>> {
        let mut cfg = be_.cfg().clone();
        cfg.kernels.vulkan.replay = replay;
        let be_seq = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        let alloc_upload = |usage: BufferUsage, bytes: &[u8]| {
            let buf = be_seq.alloc(bytes.len(), usage).unwrap();
            be_seq.upload(buf.as_ref(), bytes).unwrap();
            buf
        };
        let xs_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(na * ne, 0.1, 1)));
        let coefs_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(na * na, 0.08, 2)));
        let target_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(ne, 0.15, 3)));
        let qw_b = alloc_upload(BufferUsage::Weights, &floats(&f32s(hd, 0.05, 4)));
        let pos_b = alloc_upload(BufferUsage::Staging, &0i32.to_le_bytes());
        let kc_b = alloc_upload(BufferUsage::KvCache, &f16s);
        let vc_b = alloc_upload(BufferUsage::KvCache, &f16s);
        let dst_b = be_seq.alloc(ne * 4, BufferUsage::Readback).unwrap();
        let mut bind = Bindings::new();
        bind.bind(x_streams, xs_b.as_ref())
            .bind(coefs, coefs_b.as_ref())
            .bind(target, target_b.as_ref())
            .bind(qw, qw_b.as_ref())
            .bind(pos, pos_b.as_ref())
            .bind(kc, kc_b.as_ref())
            .bind(vc, vc_b.as_ref())
            .bind(dst, dst_b.as_ref());

        let mut outs = Vec::new();
        let replay_plan = replay.then(|| be_seq.compile(&g0).unwrap());
        if let Some(p) = replay_plan.as_ref() {
            let vk_plan = p.as_any().downcast_ref::<VkDecodePlan>().unwrap();
            assert!(vk_plan.eligible, "gemma3n ops decode plan must be eligible");
        }
        for step in 0..3u32 {
            be_seq
                .upload(pos_b.as_ref(), &(step as i32).to_le_bytes())
                .unwrap();
            if let Some(p) = replay_plan.as_ref() {
                be_seq.execute(p.as_ref(), &bind).unwrap();
            } else {
                let (gs, ..) = build(step, step + 1);
                let p = be_seq.compile(&gs).unwrap();
                be_seq.execute(p.as_ref(), &bind).unwrap();
            }
            let mut got = vec![0u8; ne * 4];
            be_seq.download(dst_b.as_ref(), &mut got).unwrap();
            outs.push(got);
        }
        if replay {
            assert_eq!(
                be_seq.decode_recordings(),
                1,
                "steps 0..3 must replay one recording"
            );
        }
        outs
    };

    let static_outs = run_seq(false);
    let replay_outs = run_seq(true);
    assert_ne!(
        static_outs[0], static_outs[1],
        "step 0 vs step 1 must differ"
    );
    assert_ne!(
        static_outs[1], static_outs[2],
        "step 1 vs step 2 must differ"
    );
    for step in 0..3 {
        assert_eq!(
            replay_outs[step], static_outs[step],
            "gemma3n ops replay diverged at step {step}"
        );
    }
}

/// `Op::AttnTemp` replays via `attn_temp_dyn` (reading `p_pos` from `params`) and produces exact
/// bit-identical outputs across steps below and past `floor_scale` compared to freshly compiled
/// static executes.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn attn_temp_replay_bit_identically_to_static() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    const ROWS: usize = 6;
    const FLOOR_SCALE: u32 = 2;
    const TEMP_SCALE: f32 = 0.25;
    let (nh, nkv, hd) = (4usize, 1usize, 64usize);
    let ne = nh * hd;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let build = |pos_val: u32, kv_len: u32| {
        let mut g = Graph::new();
        let x = g.input(f32d(ne));
        let qw = g.weight(f32d(hd));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
        let qt = g.internal(f32d(ne));
        let qa = g.internal(f32d(ne));
        let dst = g.output(f32d(ne));
        g.push(Op::AttnTemp {
            x,
            dst: qt,
            rows: 1,
            n: ne as u32,
            pos: pos_val,
            floor_scale: FLOOR_SCALE,
            scale: TEMP_SCALE,
            offset: 0,
        });
        g.push(Op::QkNormRope {
            x: qt,
            weight: qw,
            positions: pos,
            dst: qa,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::Attention {
            q: qa,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: pos_val,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        (g, x, qw, pos, kc, vc, dst)
    };
    let (g0, x, qw, pos, kc, vc, dst) = build(0, 1);
    assert!(
        decode_refusal(&be_, &g0).is_none(),
        "AttnTemp decode graph must be replay eligible"
    );

    let f32s = |n: usize, scale: f32, off: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + off) % 19) as f32 - 9.0) * scale)
            .collect()
    };
    let floats = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();
    let f16s: Vec<u8> = (0..ROWS * nkv * hd)
        .flat_map(|i| half::f16::from_f32(((i % 11) as f32 - 5.0) * 0.1).to_le_bytes())
        .collect();

    let run_seq = |replay: bool| -> Vec<Vec<u8>> {
        let mut cfg = be_.cfg().clone();
        cfg.kernels.vulkan.replay = replay;
        let be_seq = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        let alloc_upload = |usage: BufferUsage, bytes: &[u8]| {
            let buf = be_seq.alloc(bytes.len(), usage).unwrap();
            be_seq.upload(buf.as_ref(), bytes).unwrap();
            buf
        };
        let x_b = alloc_upload(BufferUsage::Activations, &floats(&f32s(ne, 0.15, 1)));
        let qw_b = alloc_upload(BufferUsage::Weights, &floats(&f32s(hd, 0.08, 3)));
        let pos_b = alloc_upload(BufferUsage::Staging, &0i32.to_le_bytes());
        let kc_b = alloc_upload(BufferUsage::KvCache, &f16s);
        let vc_b = alloc_upload(BufferUsage::KvCache, &f16s);
        let dst_b = be_seq.alloc(ne * 4, BufferUsage::Readback).unwrap();
        let mut bind = Bindings::new();
        bind.bind(x, x_b.as_ref())
            .bind(qw, qw_b.as_ref())
            .bind(pos, pos_b.as_ref())
            .bind(kc, kc_b.as_ref())
            .bind(vc, vc_b.as_ref())
            .bind(dst, dst_b.as_ref());

        let mut outs = Vec::new();
        let replay_plan = replay.then(|| be_seq.compile(&g0).unwrap());
        if let Some(p) = replay_plan.as_ref() {
            let vk_plan = p.as_any().downcast_ref::<VkDecodePlan>().unwrap();
            assert!(vk_plan.eligible, "AttnTemp decode plan must be eligible");
        }
        // Steps 0..5 cross FLOOR_SCALE=2 twice (k = 0, 0, 1, 1, 2).
        for step in 0..5u32 {
            be_seq
                .upload(pos_b.as_ref(), &(step as i32).to_le_bytes())
                .unwrap();
            if let Some(p) = replay_plan.as_ref() {
                be_seq.execute(p.as_ref(), &bind).unwrap();
            } else {
                let (gs, ..) = build(step, step + 1);
                let p = be_seq.compile(&gs).unwrap();
                be_seq.execute(p.as_ref(), &bind).unwrap();
            }
            let mut got = vec![0u8; ne * 4];
            be_seq.download(dst_b.as_ref(), &mut got).unwrap();
            outs.push(got);
        }
        if replay {
            assert_eq!(
                be_seq.decode_recordings(),
                1,
                "AttnTemp steps 0..5 must replay one recording"
            );
        }
        outs
    };

    let static_outs = run_seq(false);
    let replay_outs = run_seq(true);
    assert_ne!(
        static_outs[1], static_outs[2],
        "crossing floor_scale must change the output"
    );
    assert_ne!(
        static_outs[3], static_outs[4],
        "crossing 2*floor_scale must change the output"
    );
    for step in 0..5 {
        assert_eq!(
            replay_outs[step], static_outs[step],
            "AttnTemp replay diverged at step {step}"
        );
    }
}

/// Standalone f16→f16 `Op::WriteKv` (as emitted by NoPE layers in SmolLM3 / Llama 4) replays via
/// `store_f16_f16_dyn_bda` and produces exact bit-identical outputs across advancing decode steps
/// (including ring-wrapped SWA caches) compared to freshly compiled static executes.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn standalone_f16_write_kv_replay_bit_identically_to_static() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    const KV_ROWS: usize = 5;
    let (nh, nkv, hd) = (4usize, 1usize, 64usize);
    let qrow = nh * hd;
    let kvrow = nkv * hd;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let f16d = |n: usize| TensorDesc::new(vec![n], DType::F16);

    let build = |pos_val: u32, kv_len: u32, mask: AttnMask, cap_rows: usize| {
        let mut g = Graph::new();
        let q_in = g.input(f32d(qrow));
        let k_in = g.input(f32d(kvrow));
        let v_in = g.input(f32d(kvrow));
        let qw = g.weight(f32d(hd));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(f16d(cap_rows * kvrow));
        let vc = g.input(f16d(cap_rows * kvrow));
        let qa = g.internal(f32d(qrow));
        let k16 = g.internal(f16d(kvrow));
        let dst = g.output(f32d(qrow));

        // RoPE on Q satisfies single-token decode while K takes the NoPE f32→f16 Copy + standalone
        // f16→f16 WriteKv path.
        g.push(Op::QkNormRope {
            x: q_in,
            weight: qw,
            positions: pos,
            dst: qa,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::Copy {
            src: k_in,
            src_off: 0,
            dst: k16,
            dst_off: 0,
            n: kvrow as u32,
        });
        g.push(Op::WriteKv {
            src: k16,
            cache: kc,
            rows: 1,
            row_stride: kvrow as u32,
            pos: pos_val,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: v_in,
            cache: vc,
            rows: 1,
            row_stride: kvrow as u32,
            pos: pos_val,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Attention {
            q: qa,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask,
            pos: pos_val,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        (g, q_in, k_in, v_in, qw, pos, kc, vc, dst)
    };

    let f32s = |n: usize, scale: f32, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + salt * 13) % 23) as f32 - 11.0) * scale)
            .collect()
    };
    let floats = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();

    for (label, mask, cap_rows) in [
        ("causal", AttnMask::Causal, KV_ROWS),
        ("swa_ring", AttnMask::SlidingWindow(2), 3),
    ] {
        let (g0, q_in, k_in, v_in, qw, pos, kc, vc, dst) = build(0, 1, mask, cap_rows);
        assert!(
            decode_refusal(&be_, &g0).is_none(),
            "standalone f16 WriteKv ({label}) must be replay eligible"
        );
        let run_seq = |replay: bool| -> Vec<Vec<u8>> {
            let mut cfg = be_.cfg().clone();
            cfg.kernels.vulkan.replay = replay;
            let be_seq = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
            let q_b = be_seq.alloc(qrow * 4, BufferUsage::Activations).unwrap();
            let k_b = be_seq.alloc(kvrow * 4, BufferUsage::Activations).unwrap();
            let v_b = be_seq.alloc(kvrow * 4, BufferUsage::Activations).unwrap();
            let qw_b = be_seq.alloc(hd * 4, BufferUsage::Weights).unwrap();
            be_seq
                .upload(qw_b.as_ref(), &floats(&f32s(hd, 0.1, 1)))
                .unwrap();
            let pos_b = be_seq.alloc(4, BufferUsage::Staging).unwrap();
            let kc_b = be_seq
                .alloc(cap_rows * kvrow * 2, BufferUsage::KvCache)
                .unwrap();
            let vc_b = be_seq
                .alloc(cap_rows * kvrow * 2, BufferUsage::KvCache)
                .unwrap();
            be_seq
                .upload(kc_b.as_ref(), &vec![0u8; cap_rows * kvrow * 2])
                .unwrap();
            be_seq
                .upload(vc_b.as_ref(), &vec![0u8; cap_rows * kvrow * 2])
                .unwrap();
            let dst_b = be_seq.alloc(qrow * 4, BufferUsage::Readback).unwrap();
            let mut bind = Bindings::new();
            bind.bind(q_in, q_b.as_ref())
                .bind(k_in, k_b.as_ref())
                .bind(v_in, v_b.as_ref())
                .bind(qw, qw_b.as_ref())
                .bind(pos, pos_b.as_ref())
                .bind(kc, kc_b.as_ref())
                .bind(vc, vc_b.as_ref())
                .bind(dst, dst_b.as_ref());

            let mut outs = Vec::new();
            let replay_plan = replay.then(|| be_seq.compile(&g0).unwrap());
            if let Some(p) = replay_plan.as_ref() {
                let vk_plan = p.as_any().downcast_ref::<VkDecodePlan>().unwrap();
                assert!(
                    vk_plan.eligible,
                    "standalone f16 WriteKv ({label}) plan must be eligible"
                );
            }
            for step in 0..5u32 {
                be_seq
                    .upload(q_b.as_ref(), &floats(&f32s(qrow, 0.12, step as usize + 2)))
                    .unwrap();
                be_seq
                    .upload(k_b.as_ref(), &floats(&f32s(kvrow, 0.15, step as usize + 5)))
                    .unwrap();
                be_seq
                    .upload(v_b.as_ref(), &floats(&f32s(kvrow, 0.18, step as usize + 9)))
                    .unwrap();
                be_seq
                    .upload(pos_b.as_ref(), &(step as i32).to_le_bytes())
                    .unwrap();
                if let Some(p) = replay_plan.as_ref() {
                    be_seq.execute(p.as_ref(), &bind).unwrap();
                } else {
                    let (gs, ..) = build(step, step + 1, mask, cap_rows);
                    let p = be_seq.compile(&gs).unwrap();
                    be_seq.execute(p.as_ref(), &bind).unwrap();
                }
                let mut got = vec![0u8; qrow * 4];
                be_seq.download(dst_b.as_ref(), &mut got).unwrap();
                outs.push(got);
            }
            if replay {
                assert_eq!(
                    be_seq.decode_recordings(),
                    1,
                    "standalone f16 WriteKv ({label}) steps 0..4 must replay one recording"
                );
            }
            outs
        };

        let static_outs = run_seq(false);
        let replay_outs = run_seq(true);
        for step in 0..5 {
            assert_eq!(
                replay_outs[step], static_outs[step],
                "standalone f16 WriteKv ({label}) replay diverged at step {step}"
            );
        }
    }
}

/// Coupled mainline low-bit KV decode graphs (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`) are
/// replay-eligible when `kv.inline_decode` is on, and refused (`KvDtype`) when off or when sides
/// are mixed / unsupported.
#[test]
fn quant_4bit_kv_replay_eligibility_follows_inline_decode_flag() {
    let build = |kdt: DType, vdt: DType, addressed: bool, cap_rows: usize| -> Graph {
        let mut g = Graph::new();
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 128usize;
        let q_in = g.input(TensorDesc::new(vec![1, nh * hd], DType::F32));
        let k_in = g.input(TensorDesc::new(vec![1, nkv * hd], DType::F32));
        let v_in = g.input(TensorDesc::new(vec![1, nkv * hd], DType::F32));
        let qw = g.weight(TensorDesc::new(vec![hd], DType::F32));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, nkv * hd], kdt));
        let vc = g.input(TensorDesc::new(vec![cap_rows, nkv * hd], vdt));
        let qa = g.internal(TensorDesc::new(vec![1, nh * hd], DType::F16));
        let ka = g.internal(TensorDesc::new(vec![1, nkv * hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![1, nh * hd], DType::F32));
        g.push(Op::QkNormRope {
            x: q_in,
            weight: qw,
            positions: pos,
            dst: qa,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::QkNormRope {
            x: k_in,
            weight: qw,
            positions: pos,
            dst: ka,
            rows: 1,
            n_head: nkv as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::WriteKv {
            src: ka,
            cache: kc,
            rows: 1,
            row_stride: (nkv * hd) as u32,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: v_in,
            cache: vc,
            rows: 1,
            row_stride: (nkv * hd) as u32,
            pos: 0,
            src_off: if addressed { 4 } else { 0 },
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Attention {
            q: qa,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g
    };

    let max_replay_rows = ATTN_PARTIAL_MAX_CHUNK * ATTN_MAX_CHUNKS;
    for dt in [
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Iq4Nl,
    ] {
        let g = build(dt, dt, false, 64);
        assert!(
            matches!(
                compile_refusal_with(&g, false),
                Some(DecodeRefusal::KvDtype { .. })
            ),
            "{dt:?} must be refused when kv.inline_decode is false"
        );
        assert!(
            compile_refusal_with(&g, true).is_none(),
            "{dt:?} must be replay-eligible when kv.inline_decode is true"
        );
        let g_at_max = build(dt, dt, false, max_replay_rows);
        assert!(
            compile_refusal_with(&g_at_max, true).is_none(),
            "{dt:?} at split-K ceiling ({max_replay_rows} rows) must be replay-eligible"
        );
        let g_over_max = build(dt, dt, false, max_replay_rows + 1);
        assert!(
            matches!(
                compile_refusal_with(&g_over_max, true),
                Some(DecodeRefusal::KvDtype { .. })
            ),
            "{dt:?} past split-K ceiling ({} rows) must be refused for replay",
            max_replay_rows + 1
        );
        let g_addr = build(dt, dt, true, 64);
        assert!(
            matches!(
                compile_refusal_with(&g_addr, true),
                Some(DecodeRefusal::NoDynKernel {
                    kind: "AddressedQuantWriteKv",
                    ..
                })
            ),
            "{dt:?} addressed WriteKv must be refused"
        );
    }
    for dt in [DType::F32, DType::Bf16] {
        let g = build(dt, dt, false, 64);
        assert!(
            compile_refusal_with(&g, false).is_none(),
            "{dt:?} must be replay-eligible even when kv.inline_decode is false"
        );
        assert!(
            compile_refusal_with(&g, true).is_none(),
            "{dt:?} must be replay-eligible when kv.inline_decode is true"
        );
    }
    for (kdt, vdt) in [
        (DType::Q4_0, DType::F16),
        (DType::Q4_0, DType::Iq4Nl),
        (DType::Q4_1, DType::Q5_0),
        (DType::F32, DType::Bf16),
        (DType::F32, DType::F16),
    ] {
        let g = build(kdt, vdt, false, 64);
        assert!(
            matches!(
                compile_refusal_with(&g, true),
                Some(DecodeRefusal::KvDtype { .. })
            ),
            "{kdt:?}/{vdt:?} must still be refused"
        );
    }
}

/// Coupled mainline low-bit KV decode graphs (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`) replay
/// through `quant_kv_*_dyn` + `attn_partial_dynac_ml_*_bda` bit-identically to the static inline
/// path across consecutive decode positions (`decode_recordings() == 1`), both on full-context
/// caches and across sliding-window ring wrap.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn quant_4bit_kv_decode_replays_bit_identically_to_static() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 128usize;
    let qrow = nh * hd;
    let kvrow = nkv * hd;
    let build = |dt: DType, pos_val: u32, kv_len: u32, mask: AttnMask, cap_rows: usize| {
        let mut g = Graph::new();
        let q_in = g.input(TensorDesc::new(vec![1, qrow], DType::F32));
        let k_in = g.input(TensorDesc::new(vec![1, kvrow], DType::F32));
        let v_in = g.input(TensorDesc::new(vec![1, kvrow], DType::F32));
        let qw = g.weight(TensorDesc::new(vec![hd], DType::F32));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, kvrow], dt));
        let vc = g.input(TensorDesc::new(vec![cap_rows, kvrow], dt));
        let qa = g.internal(TensorDesc::new(vec![1, qrow], DType::F16));
        let ka = g.internal(TensorDesc::new(vec![1, kvrow], DType::F16));
        let dst = g.output(TensorDesc::new(vec![1, qrow], DType::F32));
        g.push(Op::QkNormRope {
            x: q_in,
            weight: qw,
            positions: pos,
            dst: qa,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::QkNormRope {
            x: k_in,
            weight: qw,
            positions: pos,
            dst: ka,
            rows: 1,
            n_head: nkv as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::WriteKv {
            src: ka,
            cache: kc,
            rows: 1,
            row_stride: kvrow as u32,
            pos: pos_val,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: v_in,
            cache: vc,
            rows: 1,
            row_stride: kvrow as u32,
            pos: pos_val,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Attention {
            q: qa,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask,
            pos: pos_val,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        (g, q_in, k_in, v_in, qw, pos, kc, vc, dst)
    };

    let f32s = |n: usize, scale: f32, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + salt * 13) % 23) as f32 - 11.0) * scale)
            .collect()
    };
    let floats = |v: &[f32]| bytemuck::cast_slice::<f32, u8>(v).to_vec();

    for dt in [
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Iq4Nl,
    ] {
        let (blk_elems, blk_bytes) = infr_core::decode_spec::block_layout(dt);
        for (label, mask, cap_rows, steps) in [
            ("causal", AttnMask::Causal, 128usize, 5u32),
            ("ring", AttnMask::SlidingWindow(4), 6usize, 9u32),
        ] {
            let cache_bytes = (cap_rows * kvrow / blk_elems) * blk_bytes;
            let run_seq = |replay: bool, inline_decode: bool| -> Vec<Vec<u8>> {
                let mut cfg = be_.cfg().clone();
                cfg.kernels.vulkan.replay = replay;
                cfg.kernels.vulkan.tune.pin(
                    "kv.inline_decode",
                    if inline_decode { "true" } else { "false" },
                );
                let be_seq = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
                let (g0, q_in, k_in, v_in, qw, pos, kc, vc, dst) = build(dt, 0, 1, mask, cap_rows);
                let q_b = be_seq.alloc(qrow * 4, BufferUsage::Activations).unwrap();
                let k_b = be_seq.alloc(kvrow * 4, BufferUsage::Activations).unwrap();
                let v_b = be_seq.alloc(kvrow * 4, BufferUsage::Activations).unwrap();
                let qw_b = be_seq.alloc(hd * 4, BufferUsage::Weights).unwrap();
                be_seq
                    .upload(qw_b.as_ref(), &floats(&f32s(hd, 0.1, 1)))
                    .unwrap();
                let pos_b = be_seq.alloc(4, BufferUsage::Staging).unwrap();
                let kc_b = be_seq.alloc(cache_bytes, BufferUsage::KvCache).unwrap();
                let vc_b = be_seq.alloc(cache_bytes, BufferUsage::KvCache).unwrap();
                be_seq
                    .upload(kc_b.as_ref(), &vec![0u8; cache_bytes])
                    .unwrap();
                be_seq
                    .upload(vc_b.as_ref(), &vec![0u8; cache_bytes])
                    .unwrap();
                let dst_b = be_seq.alloc(qrow * 4, BufferUsage::Readback).unwrap();
                let mut bind = Bindings::new();
                bind.bind(q_in, q_b.as_ref())
                    .bind(k_in, k_b.as_ref())
                    .bind(v_in, v_b.as_ref())
                    .bind(qw, qw_b.as_ref())
                    .bind(pos, pos_b.as_ref())
                    .bind(kc, kc_b.as_ref())
                    .bind(vc, vc_b.as_ref())
                    .bind(dst, dst_b.as_ref());

                let replay_plan = (replay && inline_decode).then(|| be_seq.compile(&g0).unwrap());
                if let Some(p) = replay_plan.as_ref() {
                    let vk_plan = p.as_any().downcast_ref::<VkDecodePlan>().unwrap();
                    assert!(
                        vk_plan.eligible,
                        "{dt:?} ({label}) replay plan must be eligible"
                    );
                }
                let mut outs = Vec::new();
                for step in 0..steps {
                    be_seq
                        .upload(q_b.as_ref(), &floats(&f32s(qrow, 0.12, step as usize + 2)))
                        .unwrap();
                    be_seq
                        .upload(k_b.as_ref(), &floats(&f32s(kvrow, 0.15, step as usize + 5)))
                        .unwrap();
                    be_seq
                        .upload(v_b.as_ref(), &floats(&f32s(kvrow, 0.18, step as usize + 9)))
                        .unwrap();
                    be_seq
                        .upload(pos_b.as_ref(), &(step as i32).to_le_bytes())
                        .unwrap();
                    if let Some(p) = replay_plan.as_ref() {
                        be_seq.execute(p.as_ref(), &bind).unwrap();
                    } else {
                        let (gs, ..) = build(dt, step, step + 1, mask, cap_rows);
                        let p = be_seq.compile(&gs).unwrap();
                        be_seq.execute(p.as_ref(), &bind).unwrap();
                    }
                    let mut got = vec![0u8; qrow * 4];
                    be_seq.download(dst_b.as_ref(), &mut got).unwrap();
                    outs.push(got);
                }
                if replay && inline_decode {
                    assert_eq!(
                        be_seq.decode_recordings(),
                        1,
                        "{dt:?} ({label}) steps 0..{steps} must replay one recording"
                    );
                    let built = be_seq.built_kernel_names();
                    assert!(
                        !built.iter().any(|k| k.starts_with("dequant_kv_")),
                        "{dt:?} ({label}) inline replay must not dispatch dequant_kv_*: {built:?}"
                    );
                }
                outs
            };

            let static_inline_outs = run_seq(false, true);
            let replay_outs = run_seq(true, true);
            for step in 0..steps as usize {
                assert_eq!(
                    replay_outs[step], static_inline_outs[step],
                    "{dt:?} ({label}) inline replay diverged from static inline at step {step}"
                );
            }
            if matches!(mask, AttnMask::Causal) {
                let prepass_outs = run_seq(false, false);
                for step in 0..steps as usize {
                    let rf: &[f32] = bytemuck::cast_slice(&replay_outs[step]);
                    let pf: &[f32] = bytemuck::cast_slice(&prepass_outs[step]);
                    let max_diff = rf
                        .iter()
                        .zip(pf.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff < 2e-3,
                        "{dt:?} ({label}) inline replay vs f16 prepass max_diff={max_diff:e} at step {step}"
                    );
                }
            }
        }
    }
}

/// `-DUSE_PARAMS` BDA KV store kernels (`quant_kv_dyn` for `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`IQ4_NL`
/// and `store_kv_dense_dyn` for `F32`/`Bf16`, both f32 and f16 sources) write the exact same KV
/// cache bytes as their static counterparts (`quant_kv` / `store_kv_dense`), both without ring
/// wrap (`cap_rows = 0`) and across ring wrap (`cap_rows = 4`, writing positions `0..7`).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kv_store_dyn_writes_bit_identically_to_static_across_formats_and_ring_wrap() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let row_elems = 256usize;
    let f32s = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 11 + salt * 19) % 37) as f32 - 18.0) * 0.13)
            .collect()
    };
    let f16_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let row_bytes = |dt: DType| -> usize {
        match dt {
            DType::F32 => row_elems * 4,
            DType::Bf16 => row_elems * 2,
            _ => {
                let (blk_elems, blk_bytes) = infr_core::decode_spec::block_layout(dt);
                (row_elems / blk_elems) * blk_bytes
            }
        }
    };

    for dt in [
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Iq4Nl,
        DType::F32,
        DType::Bf16,
    ] {
        let is_dense = matches!(dt, DType::F32 | DType::Bf16);
        let rb = row_bytes(dt);
        for src_f16 in [false, true] {
            for (label, cap_rows, alloc_rows, steps) in [
                ("linear", 0usize, 6usize, 6u32),
                ("ring", 4usize, 4usize, 7u32),
            ] {
                let cache_bytes = alloc_rows * rb;
                let src_bytes = row_elems * if src_f16 { 2 } else { 4 };
                let src_b = be_.alloc(src_bytes, BufferUsage::Activations).unwrap();
                let params_b = be_.alloc(8, BufferUsage::Staging).unwrap();
                let dst_static = be_.alloc(cache_bytes, BufferUsage::KvCache).unwrap();
                let dst_dyn = be_.alloc(cache_bytes, BufferUsage::KvCache).unwrap();
                be_.upload(dst_static.as_ref(), &vec![0xA5u8; cache_bytes])
                    .unwrap();
                be_.upload(dst_dyn.as_ref(), &vec![0xA5u8; cache_bytes])
                    .unwrap();

                let rec_dyn = be_.recorder_persistent().unwrap();
                if is_dense {
                    rec_dyn.store_kv_dense_dyn(
                        dt,
                        src_b.as_ref(),
                        params_b.as_ref(),
                        dst_dyn.as_ref(),
                        row_elems,
                        cap_rows,
                        src_f16,
                    );
                } else {
                    rec_dyn.quant_kv_dyn(
                        dt,
                        src_b.as_ref(),
                        params_b.as_ref(),
                        dst_dyn.as_ref(),
                        row_elems,
                        cap_rows,
                        src_f16,
                    );
                }
                let taped = RecordedCmd::from_segments(&be_, vec![rec_dyn.end_segment().unwrap()]);

                for step in 0..steps {
                    let vals = f32s(row_elems, step as usize + 1);
                    if src_f16 {
                        be_.upload(src_b.as_ref(), &f16_bytes(&vals)).unwrap();
                    } else {
                        be_.upload(src_b.as_ref(), bytemuck::cast_slice(&vals))
                            .unwrap();
                    }
                    let mut pbytes = [0u8; 8];
                    pbytes[0..4].copy_from_slice(&step.to_le_bytes());
                    pbytes[4..8].copy_from_slice(&(step + 1).to_le_bytes());
                    be_.upload(params_b.as_ref(), &pbytes).unwrap();
                    taped.replay().unwrap();

                    let row = if cap_rows > 0 {
                        (step as usize) % cap_rows
                    } else {
                        step as usize
                    };
                    let rec_st = be_.recorder().unwrap();
                    if is_dense {
                        rec_st.store_kv_dense(
                            dt,
                            src_b.as_ref(),
                            dst_static.as_ref(),
                            row_elems,
                            row * row_elems,
                            src_f16,
                        );
                    } else {
                        rec_st.quant_kv(
                            dt,
                            src_b.as_ref(),
                            dst_static.as_ref(),
                            row_elems,
                            row * row_elems,
                            src_f16,
                        );
                    }
                    rec_st.finish().unwrap();

                    let mut got_dyn = vec![0u8; cache_bytes];
                    let mut got_st = vec![0u8; cache_bytes];
                    be_.download(dst_dyn.as_ref(), &mut got_dyn).unwrap();
                    be_.download(dst_static.as_ref(), &mut got_st).unwrap();
                    assert_eq!(
                        got_dyn, got_st,
                        "{dt:?} src_f16={src_f16} ({label}) dyn store diverged from static at step {step}"
                    );
                }
            }
        }
    }
}

/// Fused f16-out `Op::Rope` → `Op::WriteKv` into a sliding-window ring KV cache (both dense and
/// strided, `hd == 64`, `sinks = Some`, wrapping past `cap_rows`) is decode-replay eligible and
/// matches static execution bit-for-bit across the ring wrap.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn rope_f16_ring_kv_replays_bit_identically_to_static() {
    let cfg = infr_testkit::env_config();
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg.clone())))
    else {
        return;
    };
    let (nh, nkv, hd, window, cap_rows) = (16usize, 2usize, 64usize, 4usize, 6usize);
    let (qrow, kvrow) = (nh * hd, nkv * hd);
    let f32s = |n: usize, scale: f32, off: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 17 + off * 7) % 29) as f32 - 14.0) * scale)
            .collect()
    };
    let floats = |v: &[f32]| -> Vec<u8> { bytemuck::cast_slice(v).to_vec() };

    for strided in [false, true] {
        let k_x_stride = if strided { 2 * kvrow } else { 0 };
        let k_in_len = k_x_stride.max(kvrow);
        let build = |pos_val: u32, kv_len: u32| {
            let mut g = Graph::new();
            let q_in = g.input(TensorDesc::new(vec![qrow], DType::F32));
            let k_in = g.input(TensorDesc::new(vec![k_in_len], DType::F32));
            let v_in = g.input(TensorDesc::new(vec![kvrow], DType::F32));
            let pos = g.input(TensorDesc::new(vec![1], DType::I32));
            let kc = g.input(TensorDesc::new(vec![cap_rows * kvrow], DType::F16));
            let vc = g.input(TensorDesc::new(vec![cap_rows * kvrow], DType::F16));
            let sinks = g.weight(TensorDesc::new(vec![nh], DType::F32));
            let q_rot = g.internal(TensorDesc::new(vec![qrow], DType::F16));
            let k_rot = g.internal(TensorDesc::new(vec![kvrow], DType::F16));
            let dst = g.output(TensorDesc::new(vec![qrow], DType::F32));

            g.push(Op::Rope {
                x: q_in,
                positions: pos,
                dst: q_rot,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 150_000.0,
                freq_factors: None,
                neox: false,
                backward: false,
                x_stride: 0,
                x_off: 0,
                bias: None,
            });
            g.push(Op::Rope {
                x: k_in,
                positions: pos,
                dst: k_rot,
                rows: 1,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 150_000.0,
                freq_factors: None,
                neox: false,
                backward: false,
                x_stride: k_x_stride as u32,
                x_off: 0,
                bias: None,
            });
            g.push(Op::WriteKv {
                src: k_rot,
                cache: kc,
                rows: 1,
                row_stride: kvrow as u32,
                pos: pos_val,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::WriteKv {
                src: v_in,
                cache: vc,
                rows: 1,
                row_stride: kvrow as u32,
                pos: pos_val,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::Attention {
                q: q_rot,
                k_cache: kc,
                v_cache: vc,
                dst,
                rows: 1,
                kv_len,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                mask: AttnMask::SlidingWindow(window),
                pos: pos_val,
                sinks: Some(sinks),
                key_bias: None,
                comp: None,
            });
            (g, q_in, k_in, v_in, pos, kc, vc, sinks, dst)
        };

        let (g0, ..) = build(0, 1);
        assert!(
            decode_refusal(&be_, &g0).is_none(),
            "strided={strided}: Op::Rope fused into SWA ring KV cache must be replay eligible"
        );

        let run_seq = |replay: bool| -> Vec<Vec<u8>> {
            let mut c = cfg.clone();
            c.kernels.vulkan.replay = replay;
            let be_seq = VulkanBackend::new_with(std::sync::Arc::new(c)).unwrap();
            let (g0, q_in, k_in, v_in, pos, kc, vc, sinks, dst) = build(0, 1);
            let q_b = be_seq.alloc(qrow * 4, BufferUsage::Activations).unwrap();
            let k_b = be_seq
                .alloc(k_in_len * 4, BufferUsage::Activations)
                .unwrap();
            let v_b = be_seq.alloc(kvrow * 4, BufferUsage::Activations).unwrap();
            let pos_b = be_seq.alloc(4, BufferUsage::Staging).unwrap();
            let kc_b = be_seq
                .alloc(cap_rows * kvrow * 2, BufferUsage::KvCache)
                .unwrap();
            let vc_b = be_seq
                .alloc(cap_rows * kvrow * 2, BufferUsage::KvCache)
                .unwrap();
            let sk_b = be_seq.alloc(nh * 4, BufferUsage::Weights).unwrap();
            be_seq
                .upload(sk_b.as_ref(), &floats(&f32s(nh, 0.25, 3)))
                .unwrap();
            let dst_b = be_seq.alloc(qrow * 4, BufferUsage::Readback).unwrap();
            let mut bind = Bindings::new();
            bind.bind(q_in, q_b.as_ref())
                .bind(k_in, k_b.as_ref())
                .bind(v_in, v_b.as_ref())
                .bind(pos, pos_b.as_ref())
                .bind(kc, kc_b.as_ref())
                .bind(vc, vc_b.as_ref())
                .bind(sinks, sk_b.as_ref())
                .bind(dst, dst_b.as_ref());

            let replay_plan = replay.then(|| be_seq.compile(&g0).unwrap());
            let mut outs = Vec::new();
            // Run 10 steps past `cap_rows = 6` so the ring wraps.
            for step in 0..10u32 {
                be_seq
                    .upload(q_b.as_ref(), &floats(&f32s(qrow, 0.1, step as usize + 1)))
                    .unwrap();
                be_seq
                    .upload(
                        k_b.as_ref(),
                        &floats(&f32s(k_in_len, 0.12, step as usize + 4)),
                    )
                    .unwrap();
                be_seq
                    .upload(v_b.as_ref(), &floats(&f32s(kvrow, 0.14, step as usize + 7)))
                    .unwrap();
                be_seq
                    .upload(pos_b.as_ref(), &(step as i32).to_le_bytes())
                    .unwrap();
                if let Some(p) = replay_plan.as_ref() {
                    be_seq.execute(p.as_ref(), &bind).unwrap();
                } else {
                    let (gs, ..) = build(step, step + 1);
                    let p = be_seq.compile(&gs).unwrap();
                    be_seq.execute(p.as_ref(), &bind).unwrap();
                }
                let mut got = vec![0u8; qrow * 4];
                be_seq.download(dst_b.as_ref(), &mut got).unwrap();
                outs.push(got);
            }
            if replay {
                assert_eq!(
                    be_seq.decode_recordings(),
                    1,
                    "strided={strided}: steps 0..10 across ring wrap must replay one recording"
                );
            }
            outs
        };

        let static_outs = run_seq(false);
        let replay_outs = run_seq(true);
        for step in 0..10 {
            assert_eq!(
                replay_outs[step], static_outs[step],
                "strided={strided}: ring-KV RoPE replay diverged from static at step {step}"
            );
        }
    }
}
