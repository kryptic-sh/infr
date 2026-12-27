//! Decode replay invalidation and re-segmentation when `observe_forward` ratchets the dispatch
//! cap down.

use super::*;

#[test]
fn replay_submit_cap_invalidates_only_when_ratcheted_down() {
    // Same cap (including unlimited = 0) keeps the recording.
    assert!(submit_cap_current(0, 0));
    assert!(submit_cap_current(128, 128));
    assert!(submit_cap_current(16, 16));

    // Arming from unlimited (0) to any bounded cap invalidates the unsplit tape.
    assert!(!submit_cap_current(0, 64));
    assert!(!submit_cap_current(0, 16));

    // Ratcheting down below the recorded cap invalidates.
    assert!(!submit_cap_current(128, 64));
    assert!(!submit_cap_current(64, 16));

    // A looser cap (hypothetically) never violates the tighter segmentation already recorded.
    assert!(submit_cap_current(64, 0));
    assert!(submit_cap_current(16, 64));

    // Integration with `next_submit_cap`: a healthy forward leaves 0 alone, while a slow sample
    // arms or ratchets below the recorded cap and invalidates.
    let danger = infr_core::SUBMIT_DANGER_NS;
    assert!(submit_cap_current(
        0,
        crate::next_submit_cap(0, 40_000_000, 750, false)
    ));
    let armed = crate::next_submit_cap(0, 3 * danger, 750, false);
    assert!(!submit_cap_current(0, armed));
    let tighter = crate::next_submit_cap(128, 30 * danger, 750, false);
    assert!(!submit_cap_current(128, tighter));
}

/// Build a decode-eligible graph with `norms` sequential `Op::RmsNorm` ops (one dispatch each)
/// followed by `Op::Argmax`, so total dispatches exceed `MIN_SPLIT_DISPATCHES` (16) while staying
/// well under `64` and `128`.
fn multi_dispatch_decode_graph(
    norms: usize,
) -> (
    Graph,
    TensorId,
    TensorId,
    TensorId,
    TensorId,
    TensorId,
    TensorId,
    TensorId,
    TensorId,
) {
    let (nh, nkv, hd, rows) = (2usize, 1usize, 128usize, 8usize);
    let dim = nh * hd;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let x = g.input(f32d(dim));
    let qw = g.weight(f32d(hd));
    let nw = g.weight(f32d(dim));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let kc = g.input(TensorDesc::new(vec![rows * nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![rows * nkv * hd], DType::F16));
    let qa = g.internal(f32d(dim));
    let mut cur = g.internal(f32d(dim));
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
        dst: cur,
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
    for _ in 0..norms {
        let next = g.internal(f32d(dim));
        g.push(Op::RmsNorm {
            x: cur,
            weight: nw,
            dst: next,
            rows: 1,
            dim: dim as u32,
            eps: 1e-6,
        });
        cur = next;
    }
    let id = g.output(TensorDesc::new(vec![1], DType::I32));
    g.push(Op::Argmax {
        x: cur,
        dst: id,
        n: dim as u32,
        rows: 1,
    });
    (g, x, qw, nw, pos, kc, vc, id, cur)
}

/// Recording a decode replay under an initial cap, then feeding `observe_forward` a slow sample
/// that ratchets the cap down, invalidates the stale tape: `execute_chain` declines and drops
/// it, and `execute` re-records with the tighter segmentation (`segment_count() > 1`).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn decode_replay_resegments_after_observe_forward_ratchets_cap() {
    for initial_cap in [None, Some(64)] {
        let mut cfg = crate::test_config();
        if let Some(cap) = initial_cap {
            cfg.kernels
                .vulkan
                .tune
                .pin("submit.initial_dispatches", &cap.to_string());
        }
        let Some(be_) =
            infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
        else {
            return;
        };
        let (nh, nkv, hd, rows) = (2usize, 1usize, 128usize, 8usize);
        let dim = nh * hd;
        let (g, x, qw, nw, pos, kc, vc, id, _) = multi_dispatch_decode_graph(24);
        let plan = be_.compile(&g).unwrap();
        let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
        assert!(vk_plan.eligible, "the graph must take the replay path");

        let zeros = |bytes: usize, usage| {
            let b = be_.alloc(bytes, usage).unwrap();
            be_.upload(b.as_ref(), &vec![0u8; bytes]).unwrap();
            b
        };
        let xb = zeros(dim * 4, BufferUsage::Activations);
        let qwb = zeros(hd * 4, BufferUsage::Weights);
        let nwb = zeros(dim * 4, BufferUsage::Weights);
        let pb = zeros(4, BufferUsage::Staging);
        let kb = zeros(rows * nkv * hd * 2, BufferUsage::KvCache);
        let vb = zeros(rows * nkv * hd * 2, BufferUsage::KvCache);
        let idb = zeros(4, BufferUsage::Activations);
        let mut bind = Bindings::new();
        bind.bind(x, xb.as_ref())
            .bind(qw, qwb.as_ref())
            .bind(nw, nwb.as_ref())
            .bind(pos, pb.as_ref())
            .bind(kc, kb.as_ref())
            .bind(vc, vb.as_ref())
            .bind(id, idb.as_ref());
        let at = |p: i32| be_.upload(pb.as_ref(), bytemuck::cast_slice(&[p])).unwrap();

        // Step 0: recorded under the initial cap (0 on dGPU, 128 on iGPU, or 64) -> 1 segment.
        at(0);
        be_.execute(plan.as_ref(), &bind).unwrap();
        assert_eq!(be_.decode_recordings(), 1);
        {
            let guard = vk_plan.replay.lock().unwrap();
            let replay = guard.as_ref().expect("recorded replay");
            assert_eq!(replay.recorded.segment_count(), 1);
        }

        // Step 1: cap has not moved -> reuses the same tape.
        at(1);
        be_.execute(plan.as_ref(), &bind).unwrap();
        assert_eq!(be_.decode_recordings(), 1);

        // A slow sample ratchets `decode_submit_cap` down to 32: `execute` drops the stale
        // recording directly and re-records under the tighter cap.
        at(2);
        be_.observe_forward(5_859_375_000, 750, crate::pacing::Phase::Decode);
        assert_eq!(be_.decode_submit_cap(), 32);
        be_.execute(plan.as_ref(), &bind).unwrap();
        assert_eq!(be_.decode_recordings(), 2);
        {
            let guard = vk_plan.replay.lock().unwrap();
            let replay = guard.as_ref().expect("re-recorded replay");
            assert_eq!(replay.submit_cap, 32);
        }

        // A slower sample ratchets `decode_submit_cap` down to 16 (MIN_SPLIT_DISPATCHES).
        be_.observe_forward(
            30 * infr_core::SUBMIT_DANGER_NS,
            750,
            crate::pacing::Phase::Decode,
        );
        assert_eq!(be_.decode_submit_cap(), 16);

        // `execute_chain` sees the stale cap, declines without running, and drops the tape.
        at(3);
        assert_eq!(
            be_.execute_chain(plan.as_ref(), &bind, 1).unwrap(),
            None,
            "a chain over a stale-cap recording must decline"
        );
        assert!(
            vk_plan.replay.lock().unwrap().is_none(),
            "the stale recording must be dropped"
        );
        assert_eq!(be_.decode_recordings(), 2);

        // Next `execute` records a fresh tape segmented under the tighter cap of 16.
        be_.execute(plan.as_ref(), &bind).unwrap();
        assert_eq!(be_.decode_recordings(), 3);
        {
            let guard = vk_plan.replay.lock().unwrap();
            let replay = guard.as_ref().expect("re-recorded replay");
            assert_eq!(replay.submit_cap, 16);
            assert!(
                replay.recorded.segment_count() > 1,
                "re-recorded tape must be split across multiple segments under cap 16, got {}",
                replay.recorded.segment_count()
            );
        }

        // Subsequent step reuses the re-segmented tape.
        at(4);
        be_.execute(plan.as_ref(), &bind).unwrap();
        assert_eq!(be_.decode_recordings(), 3);
    }
}
