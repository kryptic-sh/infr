//! The op tap over a replayed tape ([`crate::op_tap`]).

use super::replay::{RopeAttention, rope_attention};
use super::*;
use crate::op_tap::{self, Tapped};
use infr_core::precision::Phase;
use std::sync::Arc;

const HEADS: usize = 2;
const HD: usize = 128;
/// The KV rows of the caches, past every position the tests decode at.
const ROWS: usize = 8;

fn values(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + salt) % 13) as f32 * 0.1 - 0.6)
        .collect()
}

/// A decode plan over its own buffers, on a backend that records precision, as a tap needs.
struct Decode {
    plan: Box<dyn Plan>,
    graph: RopeAttention,
    buffers: Vec<(TensorId, Box<dyn Buffer>)>,
}

impl Decode {
    fn new(be_: &VulkanBackend) -> Self {
        be_.record_precision();
        be_.op_phase(Phase::Decode);
        let graph = rope_attention(HEADS, 1, HD, ROWS);
        let plan = be_.compile(&graph.g).unwrap();
        let buf = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let f32s = |v: Vec<f32>| -> Vec<u8> { bytemuck::cast_slice(&v).to_vec() };
        let f16s = |v: Vec<f32>| -> Vec<u8> {
            v.iter()
                .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                .collect()
        };
        let buffers = vec![
            (
                graph.x,
                buf(&f32s(values(HEADS * HD, 1)), BufferUsage::Activations),
            ),
            (graph.qw, buf(&f32s(values(HD, 2)), BufferUsage::Weights)),
            (graph.pos, buf(&[0; 4], BufferUsage::Staging)),
            (
                graph.kc,
                buf(&f16s(values(ROWS * HD, 3)), BufferUsage::KvCache),
            ),
            (
                graph.vc,
                buf(&f16s(values(ROWS * HD, 4)), BufferUsage::KvCache),
            ),
            (
                graph.dst,
                buf(&[0; HEADS * HD * 4], BufferUsage::Activations),
            ),
        ];
        Self {
            plan,
            graph,
            buffers,
        }
    }

    fn buffer(&self, id: TensorId) -> &dyn Buffer {
        self.buffers
            .iter()
            .find(|(i, _)| *i == id)
            .expect("a bound tensor")
            .1
            .as_ref()
    }

    fn bindings(&self) -> Bindings<'_> {
        let mut b = Bindings::new();
        for (id, buffer) in &self.buffers {
            b.bind(*id, buffer.as_ref());
        }
        b
    }

    /// One execute at position `pos` with the query input `x`.
    fn step(&self, be_: &VulkanBackend, pos: i32, x: &[f32]) {
        be_.upload(self.buffer(self.graph.pos), bytemuck::cast_slice(&[pos]))
            .unwrap();
        be_.upload(self.buffer(self.graph.x), bytemuck::cast_slice(x))
            .unwrap();
        be_.execute(self.plan.as_ref(), &self.bindings()).unwrap();
    }
}

fn ops(tapped: &Tapped) -> Vec<Vec<usize>> {
    tapped.units.iter().map(|u| u.ops.clone()).collect()
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_tape_recorded_under_another_tap_state_is_recorded_again() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let decode = Decode::new(&be_);
    let x = values(HEADS * HD, 1);

    // Recorded untapped, then executed with the tap on.
    decode.step(&be_, 0, &x);
    assert_eq!(be_.decode_recordings(), 1);
    op_tap::start(|_, _| true);
    decode.step(&be_, 1, &x);
    let tapped = op_tap::take();
    assert_eq!(be_.decode_recordings(), 2, "the untapped tape was replayed");
    assert_eq!(ops(&tapped), [vec![0], vec![1]]);
    assert!(tapped.untapped.is_empty());

    // Recorded tapped, then executed with the tap off: once, and replayed from there.
    decode.step(&be_, 2, &x);
    assert_eq!(be_.decode_recordings(), 3, "the tapped tape was replayed");
    decode.step(&be_, 3, &x);
    assert_eq!(be_.decode_recordings(), 3);

    // Another tap session drops a tapped tape too: its filter is not the tape's.
    op_tap::start(|_, _| true);
    decode.step(&be_, 4, &x);
    op_tap::start(|_, i| i == 1);
    decode.step(&be_, 5, &x);
    assert_eq!(be_.decode_recordings(), 5);
    assert_eq!(ops(&op_tap::take()), [vec![1]]);

    // A chain drops a tape of another state as an execute does.
    decode.step(&be_, 6, &x);
    assert_eq!(be_.decode_recordings(), 6);
    op_tap::start(|_, _| true);
    let chained = be_
        .execute_chain(decode.plan.as_ref(), &decode.bindings(), 1)
        .unwrap();
    assert_eq!(chained, None, "a graph with no sampler chains nothing");
    assert_eq!(be_.decode_recordings(), 7, "the untapped tape was kept");
    op_tap::take();
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn one_taped_replay_executed_twice_captures_each_executes_own_bytes() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let decode = Decode::new(&be_);
    let inputs = [values(HEADS * HD, 1), values(HEADS * HD, 5)];
    let mut outputs = Vec::new();
    op_tap::start(|_, _| true);
    for (pos, x) in inputs.iter().enumerate() {
        decode.step(&be_, pos as i32, x);
        let mut out = vec![0u8; HEADS * HD * 4];
        be_.download(decode.buffer(decode.graph.dst), &mut out)
            .unwrap();
        outputs.push(out);
    }
    let tapped = op_tap::take();
    assert_eq!(be_.decode_recordings(), 1, "one tape, replayed twice");
    assert_eq!(ops(&tapped), [vec![0], vec![1], vec![0], vec![1]]);
    assert_ne!(outputs[0], outputs[1], "the two executes' outputs");
    for (pos, x) in inputs.iter().enumerate() {
        let (rope, attention) = (&tapped.units[2 * pos], &tapped.units[2 * pos + 1]);
        for unit in [rope, attention] {
            assert_eq!(unit.forward, pos as u32);
            assert_eq!(unit.live_pos, Some(pos as u32));
        }
        let read = |id| {
            &rope
                .inputs
                .iter()
                .find(|(i, _)| *i == id)
                .expect("an input of the rope")
                .1
        };
        assert_eq!(
            read(decode.graph.x).as_slice(),
            bytemuck::cast_slice::<f32, u8>(x)
        );
        assert_eq!(
            read(decode.graph.pos).as_slice(),
            (pos as i32).to_le_bytes()
        );
        assert_eq!(*attention.outputs[0].1, outputs[pos]);
    }
}

/// A recurrent state is one tensor its op reads and writes: each replayed forward captures it as
/// the op found it, which is what the forward before left, and as the op left it.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_replayed_state_is_captured_as_each_forward_found_and_left_it() {
    const KERNEL: usize = 4;
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    be_.record_precision();
    be_.op_phase(Phase::Decode);
    let n = HEADS * HD;
    let mut graph = rope_attention(HEADS, 1, HD, ROWS);
    let f32d = |len: usize| TensorDesc::new(vec![len], DType::F32);
    let state = graph.g.input(f32d((KERNEL - 1) * n));
    let weight = graph.g.weight(f32d(n * KERNEL));
    let conv = graph.g.output(f32d(n));
    graph.g.push(Op::Conv1dSilu {
        x: graph.dst,
        weight,
        bias: None,
        state,
        dst: conv,
        rows: 1,
        channels: n as u32,
        kernel: KERNEL as u32,
    });

    let buf = |bytes: &[u8], usage| {
        let b = be_.alloc(bytes.len(), usage).unwrap();
        be_.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let f32s = |v: Vec<f32>| -> Vec<u8> { bytemuck::cast_slice(&v).to_vec() };
    // Values the attention returns, so that the convolution has something to remember.
    let f16s = |salt: usize| -> Vec<u8> {
        values(ROWS * HD, salt)
            .iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let zeros = vec![0u8; (KERNEL - 1) * n * 4];
    let x = buf(&f32s(values(n, 1)), BufferUsage::Activations);
    let qw = buf(&f32s(values(HD, 2)), BufferUsage::Weights);
    let pos = buf(&[0; 4], BufferUsage::Staging);
    let kc = buf(&f16s(3), BufferUsage::KvCache);
    let vc = buf(&f16s(4), BufferUsage::KvCache);
    let dst = buf(&vec![0; n * 4], BufferUsage::Activations);
    let history = buf(&zeros, BufferUsage::Activations);
    let w = buf(&f32s(values(n * KERNEL, 7)), BufferUsage::Weights);
    let out = buf(&vec![0; n * 4], BufferUsage::Activations);
    let mut bindings = Bindings::new();
    for (id, b) in [
        (graph.x, &x),
        (graph.qw, &qw),
        (graph.pos, &pos),
        (graph.kc, &kc),
        (graph.vc, &vc),
        (graph.dst, &dst),
        (state, &history),
        (weight, &w),
        (conv, &out),
    ] {
        bindings.bind(id, b.as_ref());
    }
    let plan = be_.compile(&graph.g).unwrap();

    op_tap::start(|_, i| i == 2);
    let mut left = vec![zeros];
    for step in 0..2i32 {
        be_.upload(pos.as_ref(), bytemuck::cast_slice(&[step]))
            .unwrap();
        be_.execute(plan.as_ref(), &bindings).unwrap();
        let mut now = vec![0u8; (KERNEL - 1) * n * 4];
        be_.download(history.as_ref(), &mut now).unwrap();
        left.push(now);
    }
    let tapped = op_tap::take();
    assert_eq!(be_.decode_recordings(), 1, "one tape, replayed twice");
    assert_eq!(ops(&tapped), [vec![2], vec![2]]);
    assert_ne!(left[0], left[1], "the first forward left the state");
    assert_ne!(left[1], left[2], "the second forward left the state");
    for (step, unit) in tapped.units.iter().enumerate() {
        let of = |list: &[(TensorId, Arc<Vec<u8>>)]| {
            let found = list.iter().find(|(i, _)| *i == state);
            found.expect("the state").1.clone()
        };
        assert_eq!(*of(&unit.inputs), left[step], "read at step {step}");
        assert_eq!(*of(&unit.outputs), left[step + 1], "left at step {step}");
    }
}

/// Build a fused `Linear + Add` over a streamed `f16` weight followed by `rope_attention`, run one
/// forward with the op tap open, and return the tapped record (`None` without `shaderFloat16`).
fn run_streamed_linear_tap(be_: &VulkanBackend) -> Option<Tapped> {
    use crate::pager::{DenseBytes, DensePagerLayout, DensePoolSpec, DenseSource};
    if !be_.caps().f16 {
        infr_testkit::note_skip(
            &"a Linear+Add over an f16 weight stays unfused without shaderFloat16",
        );
        return None;
    }
    be_.record_precision();
    be_.op_phase(Phase::Decode);
    let n = HEADS * HD;
    let mut graph = rope_attention(HEADS, 1, HD, ROWS);
    // The RoPE's input becomes the output of a Linear and its residual Add ahead of it.
    let x = graph.g.input(TensorDesc::new(vec![n], DType::F32));
    let weight = graph.g.weight(TensorDesc::new(vec![n, n], DType::F16));
    let residual = graph.g.input(TensorDesc::new(vec![n], DType::F32));
    let projected = graph.g.internal(TensorDesc::new(vec![n], DType::F32));
    graph.g.tensors[graph.x.0 as usize].kind = infr_core::graph::TensorKind::Internal;
    graph.g.inputs.retain(|&id| id != graph.x);
    graph.g.ops.insert(
        0,
        Op::Linear {
            x,
            weight,
            dst: projected,
            m: 1,
            in_f: n as u32,
            out_f: n as u32,
            w_off: 0,
        },
    );
    graph.g.ops.insert(
        1,
        Op::Add {
            a: projected,
            b: residual,
            dst: graph.x,
            n: n as u32,
        },
    );

    let bytes = n * n * 2;
    let stride = crate::linear::dense_stream_slot_stride(DType::F16, bytes);
    be_.init_dense_pager(DensePagerLayout {
        pools: vec![DensePoolSpec {
            dtype: DType::F16,
            slot_bytes: stride,
            n_slots: 1,
            n_blocks: 1,
            host: None,
        }],
        ring_bytes: 2 * stride,
    })
    .unwrap();
    let placeholder = be_.alloc(4, BufferUsage::Weights).unwrap();
    let w: Arc<dyn AsRef<[u8]> + Send + Sync> =
        Arc::new(infr_testkit::f16_bytes(&values(n * n, 6)));
    be_.register_dense_stream(
        0,
        crate::pager::buffer_identity(placeholder.as_ref()),
        DenseSource {
            bytes: DenseBytes::Mmap(vec![w]),
            block_id: 0,
        },
    )
    .unwrap();

    let buf = |len: usize, usage| {
        let b = be_.alloc(len, usage).unwrap();
        be_.upload(b.as_ref(), &vec![0; len]).unwrap();
        b
    };
    let input = buf(n * 4, BufferUsage::Activations);
    be_.upload(
        input.as_ref(),
        bytemuck::cast_slice::<f32, u8>(&values(n, 1)),
    )
    .unwrap();
    let residual_buf = buf(n * 4, BufferUsage::Activations);
    let qw = buf(HD * 4, BufferUsage::Weights);
    let pos = buf(4, BufferUsage::Staging);
    let kc = buf(ROWS * HD * 2, BufferUsage::KvCache);
    let vc = buf(ROWS * HD * 2, BufferUsage::KvCache);
    let dst = buf(n * 4, BufferUsage::Activations);
    let mut bindings = Bindings::new();
    for (id, b) in [
        (x, &input),
        (weight, &placeholder),
        (residual, &residual_buf),
        (graph.qw, &qw),
        (graph.pos, &pos),
        (graph.kc, &kc),
        (graph.vc, &vc),
        (graph.dst, &dst),
    ] {
        bindings.bind(id, b.as_ref());
    }
    let plan = be_.compile(&graph.g).unwrap();

    op_tap::start(|_, _| true);
    be_.execute(plan.as_ref(), &bindings).unwrap();
    Some(op_tap::take())
}

/// A streamed Linear reads its weight from the arena, so the tap has no bytes to give for it: the
/// buffer bound for the weight is a placeholder.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_replayed_linear_over_a_streamed_weight_is_reported_untapped() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let Some(tapped) = run_streamed_linear_tap(&be_) else {
        return;
    };
    assert_eq!(be_.decode_recordings(), 1, "the forward was not replayed");
    let untapped: Vec<(usize, &str)> = tapped.untapped.iter().map(|u| (u.op, u.why)).collect();
    assert_eq!(
        untapped,
        [(0, "a streamed weight"), (1, "a streamed weight")]
    );
    assert_eq!(ops(&tapped), [vec![2], vec![3]]);
}

/// Same streamed fused Linear+Add on the static lowering (`StaticLowering::record_op`), forced
/// with `kernels.vulkan.replay = false`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_static_linear_over_a_streamed_weight_is_reported_untapped() {
    let mut cfg = infr_testkit::env_config();
    cfg.kernels.vulkan.replay = false;
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg))) else {
        return; // no GPU — self-skip
    };
    let Some(tapped) = run_streamed_linear_tap(&be_) else {
        return;
    };
    assert_eq!(be_.decode_recordings(), 0, "the forward replayed");
    assert_eq!(
        be_.static_executes(),
        1,
        "execute_static did not run the forward"
    );
    let untapped: Vec<(usize, &str)> = tapped.untapped.iter().map(|u| (u.op, u.why)).collect();
    assert_eq!(
        untapped,
        [(0, "a streamed weight"), (1, "a streamed weight")]
    );
    assert_eq!(ops(&tapped), [vec![2], vec![3]]);
}
