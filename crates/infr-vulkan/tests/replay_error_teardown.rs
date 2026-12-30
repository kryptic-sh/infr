#![cfg(not(target_os = "macos"))]
//! A record-once decode replay that fails part-way through recording must free the command buffer
//! and descriptor pools it already holds — both the open `Recorder` and any already-closed
//! `RecordedSegment`s. An error path that skips tearing down closed segments leaks them silently:
//! the decode just falls over with its error, and the only witness is the Khronos layer reporting
//! the leaked objects when the device is destroyed (see `gpuav_support`).
//!
//! The failure is an op the lowering refuses, a clamped ReLU² gate after the attention. Every
//! tensor is bound, so the recording starts and holds the rope and attention dispatches when it
//! errors. Push descriptors are turned off: with them a recording allocates no descriptor pool,
//! and a dropped command buffer goes with its command pool at device teardown, so the leak would
//! have nothing to show.
//!
//! Run: cargo test -p infr-vulkan --test replay_error_teardown -- --ignored --nocapture
mod gpuav_support;

use std::sync::Arc;

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::{Activation, AttnMask, DType, Graph, Op, TensorDesc};
use infr_vulkan::VulkanBackend;

#[test]
#[ignore = "requires a Vulkan GPU"]
fn failed_replay_recording_frees_its_segment() {
    let log = gpuav_support::enable("replay-error");
    let mut cfg = infr_testkit::env_config();
    cfg.kernels.vulkan.push_desc = false;
    // The leak under test is the replay path's; `INFR_SEAM_REPLAY=0` in the environment would
    // quietly route the execute through the static path instead.
    cfg.kernels.vulkan.replay = true;
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg))) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    // The single-token decode shape the replay path takes (rope + one attention row, f16 KV).
    let (nh, nkv, hd) = (2usize, 1usize, 128usize);
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let x = g.input(f32d(nh * hd));
    let qw = g.weight(f32d(hd));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let kc = g.input(TensorDesc::new(vec![nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![nkv * hd], DType::F16));
    let qa = g.internal(f32d(nh * hd));
    let dst = g.output(f32d(nh * hd));
    let gated = g.output(f32d(nh * hd));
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
    g.push(Op::GatedAct {
        gate: dst,
        up: dst,
        dst: gated,
        rows: 1,
        nff: (nh * hd) as u32,
        act: Activation::ReluSquared,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: Some(infr_core::graph::SwigluClamp::PreAct(1.0)),
    });
    {
        let buf = |bytes: usize, usage| be.alloc(bytes, usage).unwrap();
        let xb = buf(nh * hd * 4, BufferUsage::Activations);
        let wb = buf(hd * 4, BufferUsage::Weights);
        let pb = buf(4, BufferUsage::Staging);
        be.upload(pb.as_ref(), bytemuck::cast_slice(&[0i32]))
            .unwrap();
        let kb = buf(nkv * hd * 2, BufferUsage::KvCache);
        let vb = buf(nkv * hd * 2, BufferUsage::KvCache);
        let ob = buf(nh * hd * 4, BufferUsage::Activations);
        let gb = buf(nh * hd * 4, BufferUsage::Activations);
        let mut bind = Bindings::new();
        bind.bind(x, xb.as_ref())
            .bind(qw, wb.as_ref())
            .bind(pos, pb.as_ref())
            .bind(kc, kb.as_ref())
            .bind(vc, vb.as_ref())
            .bind(dst, ob.as_ref())
            .bind(gated, gb.as_ref());
        let plan = be.compile(&g).unwrap();
        // The static path refuses the gate in the same words, and tears down its own recording.
        assert!(
            be.decode_replay_ready(plan.as_ref(), &bind),
            "the graph must replay, or this run tests another teardown"
        );
        let err = be
            .execute(plan.as_ref(), &bind)
            .expect_err("a clamped ReluSquared gate must fail the recording");
        // Any earlier refusal would leave nothing recorded to tear down.
        assert!(
            err.to_string()
                .contains("GatedAct ReluSquared swiglu_clamp unsupported"),
            "failed for another reason: {err}"
        );
        eprintln!("recording failed as intended: {err}");
    }
    drop(be);
    // The leak is visible only to the layer, so without it this run checked nothing.
    if !gpuav_support::assert_clean(
        &log,
        "failed_replay_recording_frees_its_segment",
        "the segment teardown",
    ) {
        infr_testkit::note_skip(
            &"failed_replay_recording_frees_its_segment needs the Khronos validation layer",
        );
    }
}
