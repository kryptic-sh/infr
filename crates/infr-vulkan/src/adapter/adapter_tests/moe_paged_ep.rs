//! Mixture-of-experts over paged weights and across devices.

use super::quant_blocks::{deq_q8, q8_0};
use super::*;

/// Once EVERY paged expert layer has been promoted the pager session has
/// nothing left to serve, so it drops itself and the record-once decode replay returns — the
/// promoted banks resolve through the alias map, which stays. The graph is a replay-eligible
/// single-token decode (`QkNormRope` + `Attention`) over two paged `MoeFfn` layers on the
/// synthetic harness the A/P promotion test used, run three ways on one device: over resident
/// weights (the reference), over the paged layers' placeholders, and again over the SAME
/// placeholder bindings after both promotions.
///
/// The observables, precisely:
/// - the session survives the first promotion and is gone after the last: `moe_paged()` is
///   true then false, `moe_pager_totals()` `Some` then `None`;
/// - `decode_replay_ready` is false while any layer is paged, and true only after the last
///   promotion — which is the whole point: the replay path comes back;
/// - `decode_replay_ready` drops the recording the resident leg left behind (stamped with the
///   pre-promotion alias revision), and the first promoted execute records a tape stamped
///   with the live revision, which the second execute replays;
/// - both promoted layers' outputs equal the all-resident run bit for bit — the alias resolves
///   the resident bank, so anything else is the promoted bytes not being read;
/// - a further promotion (a stray safe-point call) is a no-op, not an error.
///
/// The paged leg itself is held to the resident reference within the op test's tolerance
/// (3e-3), which is what says the two legs compute the same layers.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn promoting_every_paged_layer_drops_the_pager_and_restores_decode_replay() {
    use crate::pager::{
        ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role, buffer_identity,
    };
    use std::sync::Arc;

    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 2usize, 32usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    // Distinct per-expert router rows, so the top-k selection is unambiguous.
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // Two layers, each with its own gate/up/down bank.
    let layer_banks = |seed: f32| {
        (
            (0..n_expert * nff * ne)
                .map(|i| f(i, seed))
                .collect::<Vec<_>>(),
            (0..n_expert * nff * ne)
                .map(|i| f(i, seed + 0.006))
                .collect::<Vec<_>>(),
            (0..n_expert * ne * nff)
                .map(|i| f(i, seed + 0.012))
                .collect::<Vec<_>>(),
        )
    };
    let (g0, u0, d0) = layer_banks(0.017);
    let (g1, u1, d1) = layer_banks(0.021);
    let (rq, gq0, uq0, dq0) = (q8_0(&router), q8_0(&g0), q8_0(&u0), q8_0(&d0));
    let (gq1, uq1, dq1) = (q8_0(&g1), q8_0(&u1), q8_0(&d1));
    let x: Vec<f32> = (0..ne).map(|i| f(i, 0.11) + 0.05).collect();

    // One graph, built once: only the buffers bound to its weights change between the runs.
    // The rope + attention pair makes it a replay-eligible decode; the two MoeFfn layers are
    // the paged expert banks under test.
    let (rows, nh, nkv, hd) = (1usize, 2usize, 1usize, 128usize);
    const KVROWS: usize = 4;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let qx = g.input(f32d(nh * hd));
    let qw = g.weight(f32d(hd));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let kc = g.input(TensorDesc::new(vec![KVROWS * nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![KVROWS * nkv * hd], DType::F16));
    let qa = g.internal(f32d(nh * hd));
    let ao = g.output(f32d(nh * hd));
    let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
    let (g0i, u0i, d0i) = (
        g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0)),
        g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0)),
        g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0)),
    );
    let (g1i, u1i, d1i) = (
        g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0)),
        g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0)),
        g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0)),
    );
    let (y0i, y1i) = (
        g.output(TensorDesc::new(vec![rows, ne], DType::F32)),
        g.output(TensorDesc::new(vec![rows, ne], DType::F32)),
    );
    g.push(Op::QkNormRope {
        x: qx,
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
    for (dst, (gate_exps, up_exps, down_exps)) in [(y0i, (g0i, u0i, d0i)), (y1i, (g1i, u1i, d1i))] {
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps,
            up_exps,
            down_exps,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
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
            ungated: false,
            router_ne: 0,
        });
    }
    g.push(Op::Attention {
        q: qa,
        k_cache: kc,
        v_cache: vc,
        dst: ao,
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
    let plan = be_.compile(&g).unwrap();
    let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
    assert!(
        vk_plan.eligible,
        "the graph must take the record-once replay path"
    );

    // ── The buffers every leg binds ────────────────────────────────────────────────────────
    let mk = |bytes: &[u8]| {
        let b = be_.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be_.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let (rb, g0b, u0b, d0b) = (mk(&rq), mk(&gq0), mk(&uq0), mk(&dq0));
    let (g1b, u1b, d1b) = (mk(&gq1), mk(&uq1), mk(&dq1));
    let xb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let qx_data: Vec<f32> = (0..nh * hd).map(|i| f(i, 0.13) - 0.2).collect();
    let qxb = be_.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    be_.upload(qxb.as_ref(), bytemuck::cast_slice(&qx_data))
        .unwrap();
    let qwb = mk(bytemuck::cast_slice(&qx_data[..hd]));
    let pb = be_.alloc(4, BufferUsage::Staging).unwrap();
    be_.upload(pb.as_ref(), bytemuck::cast_slice(&[0i32]))
        .unwrap();
    let f16s = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let kv_data: Vec<f32> = (0..KVROWS * nkv * hd).map(|i| f(i, 0.19)).collect();
    let vv_data: Vec<f32> = (0..KVROWS * nkv * hd).map(|i| f(i, 0.23)).collect();
    let kb = be_.alloc(kv_data.len() * 2, BufferUsage::KvCache).unwrap();
    be_.upload(kb.as_ref(), &f16s(&kv_data)).unwrap();
    let vb = be_.alloc(vv_data.len() * 2, BufferUsage::KvCache).unwrap();
    be_.upload(vb.as_ref(), &f16s(&vv_data)).unwrap();
    let aob = be_.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    let y0b = be_.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();
    let y1b = be_.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();

    // A stable set of buffers everything binds: the promoted leg's two executes bind the SAME
    // ones, so the second execute replays the first's recording (a recording freezes buffer
    // identities, not the `Bindings` object).
    let read = |b: &dyn Buffer| {
        let mut y = vec![0f32; rows * ne];
        be_.download(b, bytemuck::cast_slice_mut(&mut y)).unwrap();
        y
    };
    let run = |w: [&dyn Buffer; 6]| -> (Vec<f32>, Vec<f32>) {
        let mut b = Bindings::new();
        b.bind(xi, xb.as_ref())
            .bind(qx, qxb.as_ref())
            .bind(qw, qwb.as_ref())
            .bind(pos, pb.as_ref())
            .bind(kc, kb.as_ref())
            .bind(vc, vb.as_ref())
            .bind(ri, rb.as_ref())
            .bind(g0i, w[0])
            .bind(u0i, w[1])
            .bind(d0i, w[2])
            .bind(g1i, w[3])
            .bind(u1i, w[4])
            .bind(d1i, w[5])
            .bind(y0i, y0b.as_ref())
            .bind(y1i, y1b.as_ref())
            .bind(ao, aob.as_ref());
        be_.execute(plan.as_ref(), &b).unwrap();
        (read(y0b.as_ref()), read(y1b.as_ref()))
    };
    let max_err = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max)
    };
    let first_diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .position(|(a, b)| a.to_bits() != b.to_bits())
    };

    // ── The reference: the same layers over resident weights ──────────────────────────────
    let (want0, want1) = run([
        g0b.as_ref(),
        u0b.as_ref(),
        d0b.as_ref(),
        g1b.as_ref(),
        u1b.as_ref(),
        d1b.as_ref(),
    ]);
    assert!(want0.iter().chain(&want1).all(|v| v.is_finite()));

    // ── Paged: two layers of three roles, two slots per pool so a token's misses evict ────
    let spec = |role, bytes: usize| MoePoolSpec {
        role,
        slot_bytes: bytes / n_expert,
        n_slots: 2,
        host: None,
    };
    be_.init_moe_pager(MoePagerLayout {
        n_blocks: 2 * n_expert,
        pools: vec![
            spec(Role::Gate, gq0.len()),
            spec(Role::Up, uq0.len()),
            spec(Role::Down, dq0.len()),
        ],
        ring_bytes: 0,
    })
    .unwrap();
    let mut placeholders: Vec<Box<dyn Buffer>> = Vec::with_capacity(6);
    let mut ids: Vec<usize> = Vec::with_capacity(6);
    let banks: [(&[u8], Role, u32); 6] = [
        (gq0.as_slice(), Role::Gate, 0),
        (uq0.as_slice(), Role::Up, 0),
        (dq0.as_slice(), Role::Down, 0),
        (gq1.as_slice(), Role::Gate, 1),
        (uq1.as_slice(), Role::Up, 1),
        (dq1.as_slice(), Role::Down, 1),
    ];
    for (bank, role, layer) in banks {
        let placeholder = be_.alloc_uninit(4, BufferUsage::Weights).unwrap();
        let id = buffer_identity(placeholder.as_ref());
        be_.register_paged_expert(
            role,
            id,
            ExpertSource {
                bytes: ExpertBytes::Mmap(Arc::new(bank.to_vec())),
                stride_bytes: bank.len() / n_expert,
                layer_base: layer * n_expert as u32,
            },
            n_expert,
        )
        .unwrap();
        ids.push(id);
        placeholders.push(placeholder);
    }
    let pw: [&dyn Buffer; 6] = [
        placeholders[0].as_ref(),
        placeholders[1].as_ref(),
        placeholders[2].as_ref(),
        placeholders[3].as_ref(),
        placeholders[4].as_ref(),
        placeholders[5].as_ref(),
    ];

    let (paged0, paged1) = run(pw);
    let e0 = max_err(&paged0, &want0);
    let e1 = max_err(&paged1, &want1);
    assert!(
        e0 < 3e-3 && e1 < 3e-3,
        "the paged leg does not compute the resident layers: max |diff| = {e0} / {e1}"
    );
    assert!(
        be_.moe_pager_totals().is_some_and(|(s, _)| s.misses > 0),
        "the paged run never missed — it did not page"
    );
    {
        let guard = be_.moe_pager().lock().unwrap();
        let sess = guard.as_ref().expect("a paged model");
        assert_eq!(sess.layer_sources(&ids[..3]).len(), 3);
        assert_eq!(sess.layer_sources(&ids[3..]).len(), 3);
    }
    assert!(be_.moe_paged());
    assert!(
        !decode_replay_ready(&be_, plan.as_ref()),
        "a still-paged model reported decode replay ready"
    );

    // ── Promote the first layer: the session must survive while a layer is still paged ────
    be_.promote_moe_layer(&ids[..3]).unwrap();
    assert!(
        be_.moe_paged(),
        "the pager session went away with a layer still paged"
    );
    assert!(
        be_.moe_pager_totals().is_some(),
        "the pager session survived but stopped reporting"
    );
    assert!(
        !decode_replay_ready(&be_, plan.as_ref()),
        "a partly promoted model reported decode replay ready"
    );
    {
        let guard = be_.moe_pager().lock().unwrap();
        let sess = guard.as_ref().expect("a paged model");
        assert!(
            sess.layer_sources(&ids[..3]).is_empty(),
            "the promoted layer is still registered with the pager"
        );
        assert_eq!(
            sess.layer_sources(&ids[3..]).len(),
            3,
            "the second layer left the pager before its promotion"
        );
    }
    // A forward with one layer resident through its aliases and the other paged.
    let (mixed0, mixed1) = run(pw);
    let (e0, e1) = (max_err(&mixed0, &want0), max_err(&mixed1, &want1));
    assert!(
        e0 < 3e-3 && e1 < 3e-3,
        "a partly promoted model does not compute the resident layers: {e0} / {e1}"
    );

    // ── Promote the last layer: the session has nothing left to serve and drops ───────────
    be_.promote_moe_layer(&ids[3..]).unwrap();
    assert!(
        !be_.moe_paged(),
        "the pager session was not dropped after the last paged layer"
    );
    assert!(
        be_.moe_pager_totals().is_none(),
        "the dropped session still reports counters"
    );
    assert!(
        be_.paged_moe_layers().is_empty(),
        "a layer still reports as paged after the session dropped"
    );
    // The resident leg's recording was stamped with the pre-promotion revision, so the
    // readiness check drops it and answers "the next execute will record": replay is back.
    assert!(
        decode_replay_ready(&be_, plan.as_ref()),
        "decode replay did not return after every layer was promoted"
    );
    assert!(
        vk_plan.replay.lock().unwrap().is_none(),
        "the pre-promotion recording survived the revision check"
    );

    // ── The promoted run: recorded once at the live revision, then replayed ──────────────
    let _ = run(pw);
    {
        let recorded = vk_plan.replay.lock().unwrap();
        let replay = recorded
            .as_ref()
            .expect("the promoted execute did not record a decode replay");
        assert_eq!(
            replay.aliases_rev,
            be_.weight_aliases().revision(),
            "the recording is not stamped with the live alias revision"
        );
    }
    // The same buffers bound again: `replay_bindings_match` holds, so this is the replay.
    let (got0, got1) = run(pw);
    let (d0, d1) = (first_diff(&got0, &want0), first_diff(&got1, &want1));
    assert_eq!(
        (d0, d1),
        (None, None),
        "the replayed promoted layers do not reproduce the resident run bit for bit"
    );

    // A promotion after the drop is a no-op, not an error: a stray safe-point call must not
    // resurrect the pager or disturb the replay.
    be_.promote_moe_layer(&ids).unwrap();
    assert!(!be_.moe_paged(), "a stray promotion re-installed the pager");
    let _ = run(pw);
}

/// A staged expert miss records its ring→arena copy into the ambient segment. When a later
/// failure discards that segment, the copy never runs, so the expert must be a miss again on
/// the next staging — a hit would serve the slot's previous contents as its weights. Ring
/// bytes consumed are the observable: a miss stages a full slot, a hit stages nothing.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn discarded_segment_forgets_staged_expert() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (slot_bytes, n_expert, buf_id) = (256usize, 2usize, 1usize);
    be_.init_moe_pager(crate::pager::MoePagerLayout {
        n_blocks: n_expert,
        pools: vec![crate::pager::MoePoolSpec {
            role: crate::pager::Role::Gate,
            slot_bytes,
            n_slots: 1,
            host: None,
        }],
        ring_bytes: 0,
    })
    .unwrap();
    let bank: Vec<u8> = (0..n_expert * slot_bytes).map(|i| i as u8).collect();
    be_.register_paged_expert(
        crate::pager::Role::Gate,
        buf_id,
        crate::pager::ExpertSource {
            bytes: crate::pager::ExpertBytes::Mmap(std::sync::Arc::new(bank)),
            stride_bytes: slot_bytes,
            layer_base: 0,
        },
        n_expert,
    )
    .unwrap();
    // Ring bytes `stage_role` consumes staging expert 0 into `rec`.
    let stage = |rec: &Recorder<'_>| -> usize {
        let mut guard = be_.moe_pager().lock().unwrap();
        let sess = guard.as_mut().unwrap();
        sess.begin_batch(buf_id).unwrap();
        let mut cursor = 0usize;
        assert_eq!(
            sess.stage_role(rec, 0, &mut cursor, buf_id, &[0], false)
                .unwrap(),
            1
        );
        cursor
    };
    let rec = be_.recorder().unwrap();
    assert_eq!(stage(&rec), slot_bytes, "first staging must be a miss");
    discard_segment(&be_, rec).unwrap();
    let rec = be_.recorder().unwrap();
    assert_eq!(
        stage(&rec),
        slot_bytes,
        "expert staged into a discarded segment was still treated as resident"
    );
    rec.finish().unwrap();
}

/// Expert parallelism (`crate::ep::ExpertParallelBackend`): a 2-device EXPERT split of the SAME
/// tiny qwen3moe-shaped `MoeFfn` as `moe_ffn_graph_matches_host` must match BOTH the host
/// reference AND the 1-device (world=1) EP run — token/logit-identical to reduction-order
/// tolerance. This is the correctness proof for the EP mechanism (per-band expert compute + the
/// `moe_ep_band_remap` local-id rewrite + the P2P/all-reduce combine) that runs on TINY synthetic
/// experts, so it exercises the whole 2-device path WITHOUT the memory pressure of a real 30B MoE
/// on this box's weak iGPU (which device-losts on the amdgpu submission-memory limit replicating a
/// 30B model — a hardware limit, not an EP-logic one; see `expert_parallel_matches_single_device`
/// in infr-llama for the full-model integration test). Covers rows=1/4 (the small-m id-GEMV
/// expert path) AND rows=16 (the batched dp4a `matmul_mmq_experts` path — its `n_expert_local`
/// bucket dims + bucket-0 drop of out-of-band assignments). `n_expert=4`, world=2 → 2 experts on
/// each device. Both settings of `moe.int8_experts` run: the int8 routes and the f32 id-GEMV.
#[test]
#[ignore = "requires TWO Vulkan GPUs: run with --include-ignored on a multi-GPU box"]
fn ep_matches_single_device_synthetic() {
    let Some(devs) = crate::test_gpus() else {
        return; // no Vulkan — self-skip
    };
    if devs.len() < 2 {
        infr_testkit::note_skip(&"ep_matches_single_device_synthetic needs >=2 Vulkan devices");
        return;
    }
    let (d0, d1) = (devs[0].index, devs[1].index);
    // ne=256 so rows=16 exercises the batched dp4a `matmul_mmq_experts` path (it needs the wider
    // GEMM shape — the tiny ne=32 of `moe_ffn_graph_matches_host` only ever hits the small-m
    // id-GEMV path); rows=1/4 stay on the small-m path. n_expert=4, world=2 → 2 experts/device.
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    // Distinct per-expert router rows so top-k selection is unambiguous (the two devices must
    // agree bit-for-bit on which experts each token routes to — the whole EP premise).
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q8(&gq), deq_q8(&uq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());

    // Run the tiny MoE through an ExpertParallelBackend over `devices` (world=1 = the identity
    // reference; world=2 = the real expert split). Weights: gate/up/down SHARDED by expert
    // across the ranks, router/x REPLICATED; the MoE `dst` is an internal `sub` (all-reduced),
    // copied to the graph output. Returns the downloaded output.
    let run_ep = |devices: &[usize], x: &[f32], rows: usize, int8: bool| -> Vec<f32> {
        let int8_value = if int8 { "true" } else { "false" };
        let cfg = std::sync::Arc::new(infr_testkit::gpu_env::env_config_with_tune(&[(
            "moe.int8_experts",
            int8_value,
        )]));
        let world = devices.len();
        let mut backends = Vec::with_capacity(world);
        for &idx in devices {
            backends.push(VulkanBackend::new_on_with(idx, cfg.clone()).expect("vulkan new_on"));
        }
        let ep =
            crate::ep::ExpertParallelBackend::new(backends, n_expert, true).expect("ep backend");
        // Shard a stacked expert bank by expert across the ranks (contiguous per-expert slices).
        let shard = |full: &[u8]| -> Box<dyn crate::Buffer> {
            let stride = full.len() / n_expert;
            let nl = n_expert / world;
            let bufs: Vec<Box<dyn crate::Buffer>> = (0..world)
                .map(|r| {
                    let slice = &full[r * nl * stride..(r + 1) * nl * stride];
                    let b = ep
                        .rank(r)
                        .alloc_uninit(slice.len(), BufferUsage::Weights)
                        .unwrap();
                    ep.rank(r).upload(b.as_ref(), slice).unwrap();
                    b
                })
                .collect();
            crate::ep::EpBuffer::shard(bufs)
        };
        // Replicate a buffer (same bytes on every rank) through the EP backend's alloc.
        let repl = |bytes: &[u8], usage| {
            let b = ep.alloc(bytes.len(), usage).unwrap();
            ep.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let sub = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: sub,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None, // set per-rank by the EP lowering
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
            ungated: false,
            router_ne: 0,
        });
        g.push(Op::Copy {
            src: sub,
            src_off: 0,
            dst: yi,
            dst_off: 0,
            n: (rows * ne) as u32,
        });
        let xb = repl(bytemuck::cast_slice(x), BufferUsage::Activations);
        let rb = repl(&rq, BufferUsage::Weights);
        let gb = shard(&gq);
        let ub = shard(&uq);
        let db = shard(&dq);
        let yb = ep.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = ep.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        ep.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        ep.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        // Which small-m id-GEMV ran on each rank: int8 quantizes the activations and needs
        // rows > 1, so rows=4 is where the two settings part.
        if rows == 4 {
            for r in 0..world {
                let be_ = ep.rank(r);
                let want_int8 = int8 && be_.tuning().int8_dot_active(be_.caps());
                let built = be_.built_kernel_names();
                let ran = |prefix: &str| built.iter().any(|k| k.starts_with(prefix));
                assert_eq!(
                    (ran("native_mmv_idm_"), ran("native_idm_")),
                    (want_int8, !want_int8),
                    "moe.int8_experts={int8_value} rank {r} built the wrong id-GEMV: {built:?}"
                );
            }
        }
        got
    };

    // The int8 leg compares the two-rank run with the one-rank run, so both devices must be on
    // the same arithmetic.
    let int8_dot = |idx| {
        let be_ = VulkanBackend::new_on(idx).expect("vulkan new_on");
        be_.tuning().int8_dot_active(be_.caps())
    };
    let int8_matches = int8_dot(d0) == int8_dot(d1);
    if !int8_matches {
        infr_testkit::note_skip(
            &"ep_matches_single_device_synthetic: one device has the int8 dot and the other not, \
             so no int8 leg",
        );
    }

    for &rows in &[1usize, 4usize, 16usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        // Host reference (same as moe_ffn_graph_matches_host): full-expert weighted top-k sum.
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], xr);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], xr);
                        silu(g) * u
                    })
                    .collect();
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actv);
                }
            }
        }

        for int8 in [true, false] {
            if int8 && !int8_matches {
                continue;
            }
            let got1 = run_ep(&[d0], &x, rows, int8); // world=1: single-device (identity band, no reduce)
            let got2 = run_ep(&[d0, d1], &x, rows, int8); // world=2: real 2-device expert split
            // THE EP correctness bar: the 2-device expert split reproduces the single-device MoE
            // (same runner path; world=1 is the identity lowering). Holds for BOTH the small-m
            // id-GEMV path (rows=1/4) and the batched dp4a path (rows=16), so it validates the
            // per-band compute + `moe_ep_band_remap` local-id rewrite + the P2P/all-reduce combine
            // on both. Reduction-order tolerance (the cross-rank sum reassociates the weighted
            // accumulate).
            for i in 0..rows * ne {
                assert!(
                    (got2[i] - got1[i]).abs() < 3e-3,
                    "ep world=2 (expert split across two GPUs) diverged from world=1 (single-device) \
                     rows={rows} at {i}: 2-dev {} vs 1-dev {} — the band remap / expert shard / \
                     all-reduce is not reproducing the single-device weighted expert sum",
                    got2[i],
                    got1[i]
                );
            }
            // The small-m id-GEMV runs on f32 activations, as this host reference does, with
            // `moe.int8_experts` off, and at rows=1 under either setting: pin the ACTUAL values
            // there, not just self-consistency. The int8 routes quantize the activations and differ
            // from it by design; their EP correctness is the world-2-vs-world-1 identity above.
            if rows <= 8 && (!int8 || rows == 1) {
                for i in 0..rows * ne {
                    assert!(
                        (got1[i] - want[i]).abs() < 3e-3,
                        "ep small-m mismatch vs host rows={rows} at {i}: got {} want {}",
                        got1[i],
                        want[i]
                    );
                }
            }
            eprintln!(
                "[ep-synth] int8={int8} rows={rows}: 2-device expert split matches single-device \
                 (max |Δ| 2dev-vs-1dev={:.2e})",
                (0..rows * ne)
                    .map(|i| (got2[i] - got1[i]).abs())
                    .fold(0f32, f32::max)
            );
        }
    }
    assert_ne!(
        devs[0].name, devs[1].name,
        "the two devices must be distinct physical GPUs"
    );
}

/// The dual dense ∥ MoE FFN's shape (gemma4 MoE): a dense branch written BEFORE the MoeFfn and
/// summed with its output AFTER it. Expert parallelism cuts the graph right after each MoeFfn
/// and carries cross-cut `Internal` tensors as persistent replicated per-rank buffers, so both
/// `dense = true` and `dense = false` match the plain single-device result.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn ep_carries_scratch_live_across_the_moe_cut() {
    let (ne, n_expert, n_used, nff, rows) = (32usize, 4usize, 2usize, 32usize, 2usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let bank = |s: f32| {
        q8_0(
            &(0..n_expert * nff * ne)
                .map(|i| f(i, s))
                .collect::<Vec<_>>(),
        )
    };
    let (rq, gq, uq, dq) = (q8_0(&router), bank(0.017), bank(0.023), bank(0.029));
    let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
    // y = moe(x) + (dense ? 2x : 0); `dense` adds the branch that crosses the cut as scratch.
    let graph = |dense: bool| {
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let d_out = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let moe_out = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::Scale {
            x: xi,
            dst: d_out,
            s: if dense { 2.0 } else { 0.0 },
            n: (rows * ne) as u32,
        });
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: moe_out,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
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
            ungated: false,
            router_ne: 0,
        });
        if dense {
            g.push(Op::Add {
                a: d_out,
                b: moe_out,
                dst: yi,
                n: (rows * ne) as u32,
            });
        } else {
            g.push(Op::Copy {
                src: moe_out,
                src_off: 0,
                dst: yi,
                dst_off: 0,
                n: (rows * ne) as u32,
            });
        }
        (g, [xi, ri, gi, ui, di, yi])
    };
    // Run `g` on `be` with the same weights; the EP world shards the banks (one band here).
    let run = |be: &dyn Backend,
               ep: Option<&crate::ep::ExpertParallelBackend>,
               g: &Graph,
               ids: [TensorId; 6]| {
        let up = |bytes: &[u8], usage| {
            let b = be.alloc(bytes.len(), usage).unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let bank = |bytes: &[u8]| -> Box<dyn Buffer> {
            if let Some(ep) = ep {
                let b = ep
                    .rank(0)
                    .alloc_uninit(bytes.len(), BufferUsage::Weights)
                    .unwrap();
                ep.rank(0).upload(b.as_ref(), bytes).unwrap();
                crate::ep::EpBuffer::shard(vec![b])
            } else {
                up(bytes, BufferUsage::Weights)
            }
        };
        let bufs = [
            up(bytemuck::cast_slice(&x), BufferUsage::Activations),
            up(&rq, BufferUsage::Weights),
            bank(&gq),
            bank(&uq),
            bank(&dq),
            be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap(),
        ];
        let plan = be.compile(g).unwrap();
        let mut bind = Bindings::new();
        for (t, b) in ids.iter().zip(&bufs) {
            bind.bind(*t, b.as_ref());
        }
        be.execute(plan.as_ref(), &bind).map(|()| {
            let mut y = vec![0f32; rows * ne];
            be.download(bufs[5].as_ref(), bytemuck::cast_slice_mut(&mut y))
                .unwrap();
            y
        })
    };
    let Some(single) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let ep = crate::ep::ExpertParallelBackend::new(
        vec![VulkanBackend::new().expect("vulkan")],
        n_expert,
        false,
    )
    .expect("1-device EP world");

    let (g, ids) = graph(true);
    let got = run(&ep, Some(&ep), &g, ids).expect("EP carries cross-cut dense branch");
    let want = run(&single, None, &g, ids).expect("single-device run");
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert!(
            (a - b).abs() < 1e-5,
            "EP dual cross-cut vs single at {i}: {a} vs {b}"
        );
    }

    let (g, ids) = graph(false);
    let got = run(&ep, Some(&ep), &g, ids).expect("only the MoE output crosses the cut");
    let want = run(&single, None, &g, ids).expect("single-device run");
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert!(
            (a - b).abs() < 1e-5,
            "EP world=1 vs single at {i}: {a} vs {b}"
        );
    }
}

/// Dual-FFN MoE (gemma4 MoE shape: dense branch across the MoE cut, fused `gate_up_exps`,
/// per-expert `in_scale` + `down_scale`) with 2 EP ranks on one device against 1 rank, across
/// both small-m (`rows = 2`) and batched (`rows = 16`).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn ep_dual_ffn_with_scale_tables_2_ranks_on_one_device_matches_1_rank() {
    let Some(devs) = crate::test_gpus() else {
        return; // no Vulkan GPU — self-skip
    };
    let d0 = devs[0].index;
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 2usize, 32usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let in_scale: Vec<f32> = (0..n_expert).map(|e| 0.6 + 0.25 * e as f32).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 1.3 - 0.15 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q8_0(&gate_up), q8_0(&down));

    let run_ep = |world_devs: &[usize], x: &[f32], rows: usize| -> Vec<f32> {
        let ranks: Vec<VulkanBackend> = world_devs
            .iter()
            .map(|&idx| VulkanBackend::new_on(idx).expect("open Vulkan device"))
            .collect();
        let w = ranks.len();
        let nl = n_expert / w;
        let ep = crate::ep::ExpertParallelBackend::new(ranks, n_expert, false).expect("ep");
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let isi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let d_out = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let moe_out = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::Scale {
            x: xi,
            dst: d_out,
            s: 1.75,
            n: (rows * ne) as u32,
        });
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gui,
            up_exps: gui,
            down_exps: di,
            in_scale: Some(isi),
            down_scale: Some(dsi),
            fused_gate_up: true,
            dst: moe_out,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Gelu,
            gating: infr_core::graph::MoeGating::Softmax,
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
            ungated: false,
            router_ne: 0,
        });
        g.push(Op::Add {
            a: d_out,
            b: moe_out,
            dst: yi,
            n: (rows * ne) as u32,
        });

        let upload_rep = |bytes: &[u8], usage| {
            let b = ep.alloc(bytes.len(), usage).unwrap();
            ep.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let upload_shard = |bytes: &[u8]| {
            let stride = bytes.len() / n_expert;
            let bufs: Vec<Box<dyn Buffer>> = (0..w)
                .map(|r| {
                    let s = &bytes[r * nl * stride..(r + 1) * nl * stride];
                    let b = ep
                        .rank(r)
                        .alloc_uninit(s.len(), BufferUsage::Weights)
                        .unwrap();
                    ep.rank(r).upload(b.as_ref(), s).unwrap();
                    b
                })
                .collect();
            crate::ep::EpBuffer::shard(bufs)
        };
        let xb = upload_rep(bytemuck::cast_slice(x), BufferUsage::Activations);
        let rb = upload_rep(&rq, BufferUsage::Weights);
        let gub = upload_shard(&guq);
        let db = upload_shard(&dq);
        let isb = upload_shard(bytemuck::cast_slice(&in_scale));
        let dsb = upload_shard(bytemuck::cast_slice(&down_scale));
        let yb = ep.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();

        let plan = ep.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(isi, isb.as_ref());
        bind.bind(dsi, dsb.as_ref());
        bind.bind(yi, yb.as_ref());
        ep.execute(plan.as_ref(), &bind).unwrap();
        let mut y = vec![0f32; rows * ne];
        ep.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut y))
            .unwrap();
        y
    };

    for rows in [2usize, 16] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let got1 = run_ep(&[d0], &x, rows);
        let got2 = run_ep(&[d0, d0], &x, rows);
        for i in 0..rows * ne {
            assert!(
                (got2[i] - got1[i]).abs() < 3e-3,
                "ep dual-FFN+scales rows={rows} idx {i}: 2-rank {} vs 1-rank {}",
                got2[i],
                got1[i]
            );
        }
    }
}

/// Gemma-4 MoE batched EP (`n_used = 8`, `rows = 16`, `n_pairs = 128`): under 2-way EP,
/// `moe_ep_band_remap` maps every out-of-band `(token, slot)` assignment onto local expert 0
/// with weight 0, so `counts[0]` exceeds `rows.div_ceil(bm) * bm` (`> 32`). The batched expert
/// GEMM M-tile grid must cover all `n_pairs` rows so no local-expert-0 bucket row is left
/// uncomputed (uninitialized VRAM / NaN in `moe_scatter_reduce`).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn ep_batched_gemma4_moe_with_high_n_used_matches_single_rank() {
    let Some(devs) = crate::test_gpus() else {
        return;
    };
    let d0 = devs[0].index;
    let (ne, n_expert, n_used, nff, rows) = (128usize, 16usize, 8usize, 128usize, 16usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.25;
    // Bias expert 0 (in rank 0's band [0..8)) AND experts 8..15 (in rank 1's band [8..16)) so
    // every token selects expert 0 plus 7 out-of-band experts on rank 0: counts[0] = 128 >> 32.
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| {
            let e = i / ne;
            let bias = if e == 0 || e >= 8 { 2.0 } else { -2.0 };
            f(i, 0.037) + bias
        })
        .collect();
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + e as f32 * 0.05).collect();
    let (rq, guq, dq) = (q8_0(&router), q8_0(&gate_up), q8_0(&down));
    let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();

    let run_ep = |devices: &[usize]| -> Vec<f32> {
        let w = devices.len();
        let nl = n_expert / w;
        let backends: Vec<VulkanBackend> = devices
            .iter()
            .map(|&idx| VulkanBackend::new_on(idx).expect("vulkan new_on"))
            .collect();
        let ep =
            crate::ep::ExpertParallelBackend::new(backends, n_expert, false).expect("ep backend");

        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let d_out = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let moe_out = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::Scale {
            x: xi,
            dst: d_out,
            s: 1.25,
            n: (rows * ne) as u32,
        });
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gui,
            up_exps: gui,
            down_exps: di,
            in_scale: None,
            down_scale: Some(dsi),
            fused_gate_up: true,
            dst: moe_out,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Gelu,
            gating: infr_core::graph::MoeGating::Softmax,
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
            ungated: false,
            router_ne: 0,
        });
        g.push(Op::Add {
            a: d_out,
            b: moe_out,
            dst: yi,
            n: (rows * ne) as u32,
        });

        let upload_rep = |bytes: &[u8], usage| {
            let b = ep.alloc(bytes.len(), usage).unwrap();
            ep.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let upload_shard = |bytes: &[u8]| {
            let stride = bytes.len() / n_expert;
            let bufs: Vec<Box<dyn Buffer>> = (0..w)
                .map(|r| {
                    let s = &bytes[r * nl * stride..(r + 1) * nl * stride];
                    let b = ep
                        .rank(r)
                        .alloc_uninit(s.len(), BufferUsage::Weights)
                        .unwrap();
                    ep.rank(r).upload(b.as_ref(), s).unwrap();
                    b
                })
                .collect();
            crate::ep::EpBuffer::shard(bufs)
        };
        let xb = upload_rep(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = upload_rep(&rq, BufferUsage::Weights);
        let gub = upload_shard(&guq);
        let db = upload_shard(&dq);
        let dsb = upload_shard(bytemuck::cast_slice(&down_scale));
        let yb = ep.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();

        let plan = ep.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(dsi, dsb.as_ref());
        bind.bind(yi, yb.as_ref());
        ep.execute(plan.as_ref(), &bind).unwrap();
        let mut y = vec![0f32; rows * ne];
        ep.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut y))
            .unwrap();
        y
    };

    let got1 = run_ep(&[d0]);
    let got2 = run_ep(&[d0, d0]);
    for i in 0..rows * ne {
        assert!(
            got2[i].is_finite() && (got2[i] - got1[i]).abs() < 3e-3,
            "ep batched gemma4 MoE (n_used={n_used}, rows={rows}) idx {i}: 2-rank {} vs 1-rank {}",
            got2[i],
            got1[i]
        );
    }
}

/// gpt-oss MoE (`Activation::SwigluOai`, replicated `router_b`, and band-sharded
/// `gate_exps_b`/`up_exps_b`/`down_exps_b`) with 2 EP ranks on one device against 1 rank, across
/// both small-m (`rows = 2`) and batched (`rows = 16`).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn ep_gpt_oss_biases_2_ranks_on_one_device_matches_1_rank() {
    let Some(devs) = crate::test_gpus() else {
        return; // no Vulkan GPU — self-skip
    };
    let d0 = devs[0].index;
    let (ne, n_expert, n_used, nff) = (64usize, 4usize, 2usize, 64usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne).map(|i| f(i, 0.031)).collect();
    let router_b: Vec<f32> = (0..n_expert).map(|e| -0.3 + 0.25 * e as f32).collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let gate_b: Vec<f32> = (0..n_expert * nff)
        .map(|i| 0.4 * ((i % nff) as f32 / nff as f32 - 0.5) + 0.15 * (i / nff) as f32)
        .collect();
    let up_b: Vec<f32> = (0..n_expert * nff)
        .map(|i| -0.3 * ((i % nff) as f32 / nff as f32 - 0.5) - 0.1 * (i / nff) as f32)
        .collect();
    let down_b: Vec<f32> = (0..n_expert * ne)
        .map(|i| 0.5 * ((i % ne) as f32 / ne as f32 - 0.5) + 0.2 * (i / ne) as f32)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));

    let run_ep = |world_devs: &[usize], x: &[f32], rows: usize, with_biases: bool| -> Vec<f32> {
        let ranks: Vec<VulkanBackend> = world_devs
            .iter()
            .map(|&idx| VulkanBackend::new_on(idx).expect("open Vulkan device"))
            .collect();
        let w = ranks.len();
        let nl = n_expert / w;
        let ep = crate::ep::ExpertParallelBackend::new(ranks, n_expert, false).expect("ep");
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let rbi = with_biases.then(|| g.weight(TensorDesc::new(vec![n_expert], DType::F32)));
        let gbi = with_biases.then(|| g.weight(TensorDesc::new(vec![n_expert, nff], DType::F32)));
        let ubi = with_biases.then(|| g.weight(TensorDesc::new(vec![n_expert, nff], DType::F32)));
        let dbi = with_biases.then(|| g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32)));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::SwigluOai,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: rbi,
            gate_exps_b: gbi,
            up_exps_b: ubi,
            down_exps_b: dbi,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
            ungated: false,
            router_ne: 0,
        });

        let upload_rep = |bytes: &[u8], usage| {
            let b = ep.alloc(bytes.len(), usage).unwrap();
            ep.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let upload_shard = |bytes: &[u8]| {
            let stride = bytes.len() / n_expert;
            let bufs: Vec<Box<dyn Buffer>> = (0..w)
                .map(|r| {
                    let s = &bytes[r * nl * stride..(r + 1) * nl * stride];
                    let b = ep
                        .rank(r)
                        .alloc_uninit(s.len(), BufferUsage::Weights)
                        .unwrap();
                    ep.rank(r).upload(b.as_ref(), s).unwrap();
                    b
                })
                .collect();
            crate::ep::EpBuffer::shard(bufs)
        };

        let xb = upload_rep(bytemuck::cast_slice(x), BufferUsage::Activations);
        let rb = upload_rep(&rq, BufferUsage::Weights);
        let gb = upload_shard(&gq);
        let ub = upload_shard(&uq);
        let db = upload_shard(&dq);
        let rbb =
            with_biases.then(|| upload_rep(bytemuck::cast_slice(&router_b), BufferUsage::Weights));
        let gbb = with_biases.then(|| upload_shard(bytemuck::cast_slice(&gate_b)));
        let ubb = with_biases.then(|| upload_shard(bytemuck::cast_slice(&up_b)));
        let dbb = with_biases.then(|| upload_shard(bytemuck::cast_slice(&down_b)));
        let yb = ep.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();

        let plan = ep.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        if let (Some(id), Some(b)) = (rbi, &rbb) {
            bind.bind(id, b.as_ref());
        }
        if let (Some(id), Some(b)) = (gbi, &gbb) {
            bind.bind(id, b.as_ref());
        }
        if let (Some(id), Some(b)) = (ubi, &ubb) {
            bind.bind(id, b.as_ref());
        }
        if let (Some(id), Some(b)) = (dbi, &dbb) {
            bind.bind(id, b.as_ref());
        }
        bind.bind(yi, yb.as_ref());
        ep.execute(plan.as_ref(), &bind).unwrap();
        let mut y = vec![0f32; rows * ne];
        ep.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut y))
            .unwrap();
        y
    };

    for rows in [2usize, 16usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.13)).collect();
        let got1 = run_ep(&[d0], &x, rows, true);
        let got2 = run_ep(&[d0, d0], &x, rows, true);
        let no_bias = run_ep(&[d0], &x, rows, false);

        let bias_move = got1
            .iter()
            .zip(&no_bias)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            bias_move > 1e-2,
            "gpt-oss biases did not move output (rows={rows}): max diff {bias_move:e}"
        );

        let mut max_diff = 0.0f32;
        for i in 0..rows * ne {
            assert!(
                got2[i].is_finite(),
                "ep gpt-oss (rows={rows}) non-finite at {i}: {}",
                got2[i]
            );
            max_diff = max_diff.max((got2[i] - got1[i]).abs());
        }
        assert!(
            max_diff < 1e-3,
            "ep gpt-oss (rows={rows}) 2-rank vs 1-rank diverged: max |diff|={max_diff:e}"
        );
    }
}

/// Asymmetric EP bands (`[6, 2]` across 2 ranks on one Vulkan device) match a single-rank `[8]`
/// reference within `< 1e-3` across both single-token decode (`rows = 1`) and batched prefill
/// (`rows = 16`).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn ep_asymmetric_bands_2_ranks_on_one_device_matches_1_rank() {
    let Some(devs) = crate::test_gpus() else {
        return; // no Vulkan GPU — self-skip
    };
    let d0 = devs[0].index;
    let (ne, n_expert, n_used, nff) = (64usize, 8usize, 2usize, 64usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne).map(|i| f(i, 0.031)).collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));

    let run_ep = |world_devs: &[usize], bands: &[(usize, usize)], x: &[f32], rows: usize| {
        let ranks: Vec<VulkanBackend> = world_devs
            .iter()
            .map(|&idx| VulkanBackend::new_on(idx).expect("open Vulkan device"))
            .collect();
        let ep = crate::ep::ExpertParallelBackend::new_with_bands(ranks, bands.to_vec(), false)
            .expect("asymmetric ep");
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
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
            ungated: false,
            router_ne: 0,
        });

        let upload_rep = |bytes: &[u8], usage| {
            let b = ep.alloc(bytes.len(), usage).unwrap();
            ep.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let upload_shard = |bytes: &[u8]| {
            let stride = bytes.len() / n_expert;
            let bufs: Vec<Box<dyn Buffer>> = ep
                .bands()
                .iter()
                .enumerate()
                .map(|(r, &(start, count))| {
                    let s = &bytes[start * stride..(start + count) * stride];
                    let b = ep
                        .rank(r)
                        .alloc_uninit(s.len(), BufferUsage::Weights)
                        .unwrap();
                    ep.rank(r).upload(b.as_ref(), s).unwrap();
                    b
                })
                .collect();
            crate::ep::EpBuffer::shard(bufs)
        };

        let xb = upload_rep(bytemuck::cast_slice(x), BufferUsage::Activations);
        let rb = upload_rep(&rq, BufferUsage::Weights);
        let gb = upload_shard(&gq);
        let ub = upload_shard(&uq);
        let db = upload_shard(&dq);
        let yb = ep.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();

        let plan = ep.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        ep.execute(plan.as_ref(), &bind).unwrap();
        let mut y = vec![0f32; rows * ne];
        ep.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut y))
            .unwrap();
        y
    };

    for rows in [1usize, 16usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.13)).collect();
        let got1 = run_ep(&[d0], &[(0, 8)], &x, rows);
        let got2 = run_ep(&[d0, d0], &[(0, 6), (6, 2)], &x, rows);

        let mut max_diff = 0.0f32;
        for i in 0..rows * ne {
            assert!(
                got2[i].is_finite(),
                "asymmetric ep [6, 2] (rows={rows}) non-finite at {i}: {}",
                got2[i]
            );
            max_diff = max_diff.max((got2[i] - got1[i]).abs());
        }
        assert!(
            max_diff < 1e-3,
            "asymmetric ep [6, 2] vs [8] (rows={rows}) diverged: max |diff|={max_diff:e}"
        );
    }
}

/// Primary-offload EP (`ExpertParallelBackend::new_primary_offload`) with asymmetric bands
/// `[6, 2]` matches a single-rank `[8]` reference within `< 1e-3` across both single-token decode
/// (`rows = 1`) and batched prefill (`rows = 16`), while allocating ZERO KV buffers on rank 1.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn ep_primary_offload_asymmetric_bands_matches_single_rank() {
    let Some(devs) = crate::test_gpus() else {
        return; // no Vulkan GPU — self-skip
    };
    let d0 = devs[0].index;
    let d1 = if devs.len() >= 2 { devs[1].index } else { d0 };
    let (ne, n_expert, n_used, nff) = (64usize, 8usize, 2usize, 64usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne).map(|i| f(i, 0.031)).collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));

    let run_ep = |world_devs: &[usize],
                  bands: &[(usize, usize)],
                  primary_offload: bool,
                  x: &[f32],
                  rows: usize| {
        let ranks: Vec<VulkanBackend> = world_devs
            .iter()
            .map(|&idx| VulkanBackend::new_on(idx).expect("open Vulkan device"))
            .collect();
        let ep = if primary_offload {
            crate::ep::ExpertParallelBackend::new_primary_offload(ranks, bands.to_vec(), true)
                .expect("primary-offload ep")
        } else {
            crate::ep::ExpertParallelBackend::new_with_bands(ranks, bands.to_vec(), true)
                .expect("symmetric ep")
        };

        if primary_offload {
            assert!(ep.is_primary_offload());
            // Verify zero KV allocation on offload rank 1 via both `alloc_kv` and `alloc(KvCache)`.
            let kv0 = ep.alloc_kv(4096, 0).expect("alloc_kv");
            let kv0_ep = kv0
                .as_any()
                .downcast_ref::<crate::ep::EpBuffer>()
                .expect("EpBuffer");
            assert!(kv0_ep.is_primary_only());
            assert!(kv0_ep.has_rank(0));
            assert!(!kv0_ep.has_rank(1), "offload rank 1 must allocate zero KV");

            let kv1 = ep
                .alloc(4096, BufferUsage::KvCache)
                .expect("alloc(KvCache)");
            let kv1_ep = kv1
                .as_any()
                .downcast_ref::<crate::ep::EpBuffer>()
                .expect("EpBuffer");
            assert!(kv1_ep.is_primary_only());
            assert!(!kv1_ep.has_rank(1), "offload rank 1 must allocate zero KV");
        }

        // Prefix Scale (primary-only) -> MoeFfn (parallel across ranks) -> residual Add (primary-only)
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let h0 = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let moe_out = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::Scale {
            x: xi,
            dst: h0,
            s: 1.25,
            n: (rows * ne) as u32,
        });
        g.push(Op::MoeFfn {
            x: h0,
            router_x: h0,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: moe_out,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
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
            ungated: false,
            router_ne: 0,
        });
        g.push(Op::Add {
            a: h0,
            b: moe_out,
            dst: yi,
            n: (rows * ne) as u32,
        });

        let upload = |bytes: &[u8], usage| {
            let b = ep.alloc(bytes.len(), usage).unwrap();
            ep.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let upload_shard = |bytes: &[u8]| {
            let stride = bytes.len() / n_expert;
            let bufs: Vec<Box<dyn Buffer>> = ep
                .bands()
                .iter()
                .enumerate()
                .map(|(r, &(start, count))| {
                    let s = &bytes[start * stride..(start + count) * stride];
                    let b = ep
                        .rank(r)
                        .alloc_uninit(s.len(), BufferUsage::Weights)
                        .unwrap();
                    ep.rank(r).upload(b.as_ref(), s).unwrap();
                    b
                })
                .collect();
            crate::ep::EpBuffer::shard(bufs)
        };

        let xb = upload(bytemuck::cast_slice(x), BufferUsage::Activations);
        let rb = upload(&rq, BufferUsage::Weights);
        let gb = upload_shard(&gq);
        let ub = upload_shard(&uq);
        let db = upload_shard(&dq);
        let yb = ep.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();

        let plan = ep.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        ep.execute(plan.as_ref(), &bind).unwrap();
        let mut y = vec![0f32; rows * ne];
        ep.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut y))
            .unwrap();
        y
    };

    for rows in [1usize, 16usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.13)).collect();
        let got1 = run_ep(&[d0], &[(0, 8)], false, &x, rows);
        let got2 = run_ep(&[d0, d1], &[(0, 6), (6, 2)], true, &x, rows);

        let mut max_diff = 0.0f32;
        for i in 0..rows * ne {
            assert!(
                got2[i].is_finite(),
                "primary-offload ep [6, 2] (rows={rows}) non-finite at {i}: {}",
                got2[i]
            );
            max_diff = max_diff.max((got2[i] - got1[i]).abs());
        }
        assert!(
            max_diff < 1e-3,
            "primary-offload ep [6, 2] vs [8] (rows={rows}) diverged: max |diff|={max_diff:e}"
        );
        eprintln!(
            "[ep-primary-offload] Vulkan{d0}+Vulkan{d1} rows={rows}: [6, 2] matches [8] \
             (max |Δ|={max_diff:.2e}, zero KV on rank 1)"
        );
    }
}
