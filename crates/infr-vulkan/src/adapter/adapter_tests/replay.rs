//! Record-once decode replay and the paged early-submit cadence.

use super::*;

/// The paged early-submit cadence starts at the configured count, doubles at every cut it
/// opened the next recorder for, starts over when the paging paths opened the recorder (a
/// paged MoE drain or a ring rotation), and never cuts when configured off.
#[test]
fn early_submit_doubles_and_restarts_after_a_foreign_recorder() {
    let mut e = EarlySubmit::new(8);
    assert_eq!(e.threshold(10), 8);
    e.cut(11);
    assert_eq!(e.threshold(11), 16);
    e.cut(12);
    assert_eq!(e.threshold(12), 32);
    // `sync_stream` or `rotate_stream` replaced the open recorder: back to the configured count.
    assert_eq!(e.threshold(40), 8);
    e.cut(41);
    assert_eq!(e.threshold(41), 16);

    let mut off = EarlySubmit::new(0);
    assert_eq!(off.threshold(1), 0);
    off.cut(2);
    assert_eq!(off.threshold(2), 0);
    assert_eq!(
        crate::segment_cut(1_000_000, 0, 0, 0, off.threshold(2)),
        None
    );

    let mut big = EarlySubmit::new(usize::MAX / 2 + 1);
    big.cut(3);
    assert_eq!(big.threshold(3), usize::MAX, "the doubling saturates");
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
    let (nh, nkv, hd) = (2usize, 1usize, 128usize);
    let RopeAttention {
        g,
        x,
        qw,
        pos,
        kc,
        vc,
        dst,
    } = rope_attention(nh, nkv, hd, 1);
    let plan = be_.compile(&g).unwrap();
    let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
    assert!(
        vk_plan.eligible,
        "the graph must take the record-once replay path"
    );
    // Rows the self-advancing replay reaches across the executes below.
    const ROWS: usize = 4;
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

/// S2's grouped decode tape keeps one group decision per grouped attention op, and a live
/// depth that crosses a band of `attn_split.decode_gqa_heads`'s ladder drops the tape and
/// records it again at the new depth — the decision follows the live count, not the figure it
/// was recorded at.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_grouped_decode_tape_records_one_decision_per_op_and_re_records_across_a_band() {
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
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return; // no GPU — self-skip
    };
    let (nh, nkv, hd) = (4usize, 1usize, 128usize);
    // A cache deeper than both depths below, so one baked chunk plan serves them.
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
    // 4096 rows: two caches' worth of K/V a layer, the ladder's 2-head band.
    at(4095);
    be_.execute(plan.as_ref(), &b).unwrap();
    assert_eq!(
        heads(),
        [2, 2],
        "one decision per grouped attention op, in the 2-head band"
    );
    assert_eq!(be_.decode_recordings(), 1);
    // 16384 rows: eight caches' worth, past the 4-cache G=4 step.
    at(16383);
    be_.execute(plan.as_ref(), &b).unwrap();
    assert_eq!(
        heads(),
        [4, 4],
        "the crossing depth must record the tape again in the 4-head band"
    );
    assert_eq!(
        be_.decode_recordings(),
        2,
        "the band crossing must drop the tape and record it again"
    );
}

/// A graph holding an `Op::AttnTemp` never replays: the op's factor is computed from the
/// position baked into it at record time.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn attn_temp_refuses_decode_replay() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![4], DType::F32));
    g.push(Op::AttnTemp {
        x,
        dst: x,
        rows: 1,
        n: 4,
        pos: 9,
        floor_scale: 8,
        scale: 0.1,
        offset: 0,
    });
    assert!(matches!(
        decode_refusal(&be_, &g),
        Some(DecodeRefusal::NoDynKernel {
            op: 0,
            kind: "AttnTemp"
        })
    ));
}
