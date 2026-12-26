//! The precision log over arena buffers whose bytes an earlier scratch buffer held.

use super::arena_deaths::SlotDeaths;
use super::*;
use crate::precision::Bound;
use crate::precision_spans::Span;
use std::sync::Arc;

/// Prefill rows of the gate: past the multi-row bands, so the int8 GEMV runs them in chunks.
const M: usize = 182;
/// The width of the norm and of the input of q, k, v and the gate. At this width one chunk of the
/// scales, and one of the sums, of the gate's int8 activations is `STORAGE_OFFSET_ALIGN` bytes, so
/// every aligned offset inside them is one a chunk binds at.
const DIM: usize = 256;
/// The outputs of q, k and v, narrow enough that the arena puts the gate's activations over one of
/// their two-code buffers.
const QKV_OUT: usize = 64;
/// The gate's outputs: not a multiple of 64, so no tiled GEMM takes it.
const GATE_OUT: usize = 16;

/// The graph and the ids the run binds and reads.
struct Net {
    g: Graph,
    x: TensorId,
    norm_w: TensorId,
    weights: Vec<(TensorId, Vec<u8>)>,
    sum: Option<TensorId>,
    gate: TensorId,
}

/// `norm -> gate`, with `qkv` also `q`, `k` and `v` of the norm before the gate, summed so that
/// they are read.
fn net(qkv: bool) -> Net {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![M, DIM], DType::F32));
    let norm_w = g.weight(TensorDesc::new(vec![DIM], DType::F32));
    let norm = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
    g.push(Op::RmsNorm {
        x,
        weight: norm_w,
        dst: norm,
        rows: M as u32,
        dim: DIM as u32,
        eps: 1e-5,
    });
    let mut weights = Vec::new();
    let mut linear = |g: &mut Graph, out_f: usize, dst: TensorId, salt: usize| {
        let w = g.weight(TensorDesc::new(vec![out_f, DIM], DType::Q4K));
        let data: Vec<f32> = (0..out_f * DIM)
            .map(|i| (((i * 17 + salt * 31) % 29) as f32 - 14.0) * 0.05)
            .collect();
        weights.push((w, quant_blocks::q4k(&data)));
        g.push(Op::Linear {
            x: norm,
            weight: w,
            dst,
            m: M as u32,
            in_f: DIM as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
    };
    let sum = qkv.then(|| {
        let outs: Vec<TensorId> = (0..3)
            .map(|i| {
                let dst = g.internal(TensorDesc::new(vec![M, QKV_OUT], DType::F32));
                linear(&mut g, QKV_OUT, dst, i);
                dst
            })
            .collect();
        let qk = g.internal(TensorDesc::new(vec![M, QKV_OUT], DType::F32));
        let qkv = g.output(TensorDesc::new(vec![M, QKV_OUT], DType::F32));
        for (a, b, dst) in [(outs[0], outs[1], qk), (qk, outs[2], qkv)] {
            g.push(Op::Add {
                a,
                b,
                dst,
                n: (M * QKV_OUT) as u32,
            });
        }
        qkv
    });
    let gate = g.output(TensorDesc::new(vec![M, GATE_OUT], DType::F32));
    linear(&mut g, GATE_OUT, gate, 7);
    Net {
        g,
        x,
        norm_w,
        weights,
        sum,
        gate,
    }
}

/// The gate's output of one prefill of `net`.
fn run(be_: &VulkanBackend, net: &Net) -> Vec<u32> {
    let upload = |bytes: &[u8], usage| {
        let b = be_.alloc(bytes.len(), usage).expect("alloc");
        be_.upload(b.as_ref(), bytes).expect("upload");
        b
    };
    let f32s = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13) % 31) as f32 - 15.0) * 0.07)
            .collect()
    };
    let x = upload(
        bytemuck::cast_slice(&f32s(M * DIM)),
        BufferUsage::Activations,
    );
    let norm_w = upload(bytemuck::cast_slice(&f32s(DIM)), BufferUsage::Weights);
    let weights: Vec<_> = net
        .weights
        .iter()
        .map(|(id, bytes)| (*id, upload(bytes, BufferUsage::Weights)))
        .collect();
    let out = |n: usize| {
        be_.alloc(n * 4, BufferUsage::Activations)
            .expect("alloc out")
    };
    let gate = out(M * GATE_OUT);
    let sum = net.sum.map(|id| (id, out(M * QKV_OUT)));
    let mut b = Bindings::new();
    b.bind(net.x, x.as_ref());
    b.bind(net.norm_w, norm_w.as_ref());
    for (id, w) in &weights {
        b.bind(*id, w.as_ref());
    }
    b.bind(net.gate, gate.as_ref());
    if let Some((id, buf)) = &sum {
        b.bind(*id, buf.as_ref());
    }
    let plan = be_.compile(&net.g).expect("compile");
    be_.execute(plan.as_ref(), &b).expect("execute");
    let mut raw = vec![0u8; M * GATE_OUT * 4];
    be_.download(gate.as_ref(), &mut raw).expect("download");
    bytemuck::cast_slice(&raw).to_vec()
}

/// A backend that records the precision report of a prefill over an activation arena, with the
/// int8 GEMMs, or `None` where the device lacks the packed int8 dot.
fn backend(pins: &[(&str, &str)]) -> Option<VulkanBackend> {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.replay = false;
    cfg.kernels.vulkan.coopmat = false;
    cfg.kernels.vulkan.tune.pin("memory.act_arena", "true");
    for (name, value) in pins {
        cfg.kernels.vulkan.tune.pin(name, value);
    }
    let be_ = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))?;
    if !be_.caps().i8_dot {
        infr_testkit::note_skip(&"the int8 GEMMs need the packed int8 dot");
        return None;
    }
    be_.record_precision();
    be_.op_phase(infr_core::precision::Phase::Prefill);
    Some(be_)
}

/// The spans the dispatches of `kernel` wrote.
fn written_by<'a>(bound: &'a [Bound], kernel: &'a str) -> impl Iterator<Item = Span> + 'a {
    bound
        .iter()
        .filter(move |b| b.kernel == kernel)
        .flat_map(|b| b.writes.iter().copied())
}

/// Guards the symptom the byte ranges fix: the two-code activations of q, k and v die in the arena
/// before the gate quantizes into bytes they held, and the gate's chunks, which bind inside their
/// own activations, must not be held to what an earlier tenant wrote there.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_dead_two_code_scratch_is_not_read_as_the_chunked_gates_input() {
    let Some(be_) = backend(&[
        ("gemm.mmq_lo", "true"),
        ("mmv_mrow.untiled_int8", "true"),
        ("mmv_mrow.max_m", "16"),
        ("mmv_mrow.min_m", "2"),
        ("mmv_mrow.min_elems", "0"),
        ("mmv_mrow.prefill_int8@q4_k", "true"),
    ]) else {
        return;
    };

    let alone = run(&be_, &net(false));
    let full = net(true);
    be_.precision_log().take_bound();
    let got = run(&be_, &full);
    let bound = be_.precision_log().take_bound();

    let report = be_.precision();
    let gate_index = full.g.ops.len() as u32 - 1;
    let gate_dispatches = |kernel: &str| -> u64 {
        report
            .prefill
            .dispatched
            .iter()
            .filter(|(site, _)| {
                site.graph == infr_core::precision::graph_id(&full.g)
                    && site.index == gate_index
                    && site.kernel.contains(kernel)
            })
            .map(|(_, n)| n)
            .sum()
    };
    let chunks = M.div_ceil(16) as u64;
    assert_eq!(gate_dispatches("mmv_mrow"), chunks, "{report}");
    // The premise: a later chunk binds where a two-code buffer of q, k and v started, at an
    // offset the first chunk does not bind: every chunk also binds `qa`'s start as weight filler.
    let dead: Vec<(u64, u64)> = written_by(&bound, "quant_q8_lo")
        .map(|s| (s.handle, s.start))
        .collect();
    let mut chunk_reads = bound
        .iter()
        .filter(|b| b.kernel.contains("mmv_mrow"))
        .map(|b| b.reads.iter().map(|r| (r.handle, r.start)));
    let first: Vec<(u64, u64)> = chunk_reads.next().expect("a chunk").collect();
    assert!(
        chunk_reads
            .flatten()
            .any(|at| dead.contains(&at) && !first.contains(&at)),
        "no chunk starts where a two-code buffer did: {dead:?}"
    );
    assert!(report.prefill.inconsistent.is_empty(), "{report}");
    assert_eq!(got, alone);
}

/// A copy writes the rows it copies and no more, while the slot it writes is padded to whole row
/// tiles: the padding lies over the int8 codes of a `Linear` two ops before, which must not be
/// read as the copy's.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_dead_int8_scratch_is_not_read_through_a_copys_padding() {
    /// Rows of the quantized `Linear`: enough for the tiled GEMM.
    const ROWS: usize = 128;
    const IN_F: usize = 1024;
    const OUT_F: usize = 64;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ROWS, IN_F], DType::F32));
    let wq = g.weight(TensorDesc::new(vec![OUT_F, IN_F], DType::Q4K));
    let y = g.internal(TensorDesc::new(vec![ROWS, OUT_F], DType::F32));
    g.push(Op::Linear {
        x,
        weight: wq,
        dst: y,
        m: ROWS as u32,
        in_f: IN_F as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    let last = g.internal(TensorDesc::new(vec![1, OUT_F], DType::F32));
    g.push(Op::Copy {
        src: y,
        src_off: ((ROWS - 1) * OUT_F) as u32,
        dst: last,
        dst_off: 0,
        n: OUT_F as u32,
    });
    let wf = g.weight(TensorDesc::new(vec![OUT_F, OUT_F], DType::F32));
    let out = g.output(TensorDesc::new(vec![1, OUT_F], DType::F32));
    g.push(Op::Linear {
        x: last,
        weight: wf,
        dst: out,
        m: 1,
        in_f: OUT_F as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    // One code: a device row turns the two-code activations on, whose quantizer is another.
    let Some(be_) = backend(&[("gemm.mmq_lo", "false")]) else {
        return;
    };

    let data: Vec<f32> = (0..ROWS * IN_F)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let upload = |bytes: &[u8], usage| {
        let b = be_.alloc(bytes.len(), usage).expect("alloc");
        be_.upload(b.as_ref(), bytes).expect("upload");
        b
    };
    let bx = upload(bytemuck::cast_slice(&data), BufferUsage::Activations);
    let bwq = upload(
        &quant_blocks::q4k(&data[..OUT_F * IN_F]),
        BufferUsage::Weights,
    );
    let bwf = upload(
        bytemuck::cast_slice(&data[..OUT_F * OUT_F]),
        BufferUsage::Weights,
    );
    let bout = be_
        .alloc(OUT_F * 4, BufferUsage::Activations)
        .expect("alloc out");
    let mut b = Bindings::new();
    b.bind(x, bx.as_ref());
    b.bind(wq, bwq.as_ref());
    b.bind(wf, bwf.as_ref());
    b.bind(out, bout.as_ref());
    let plan = be_.compile(&g).expect("compile");
    be_.execute(plan.as_ref(), &b).expect("execute");

    let report = be_.precision();
    let bound = be_.precision_log().take_bound();
    // The premise: the f32 `Linear` reads the copy's slot, and past the copied bytes it lies over
    // codes an int8 quantizer wrote.
    let copied = written_by(&bound, "copy_buffer").next().expect("a copy");
    let slot = bound
        .iter()
        .flat_map(|b| &b.reads)
        .find(|r| r.handle == copied.handle && r.start == copied.start && r.len > copied.len)
        .expect("a read of the copy's whole slot");
    let padding = copied.start + copied.len..slot.start + slot.len;
    assert!(
        written_by(&bound, "quant_q8")
            .any(|w| w.start < padding.end && padding.start < w.start + w.len),
        "no int8 codes lay under the padding {padding:?}: {bound:#?}"
    );
    assert!(report.prefill.inconsistent.is_empty(), "{report}");
}

/// A slot is reported dead once, before the first op after its last: the bytes of a tensor are
/// forgotten before the op that books a later tensor over them, so never what that one wrote.
#[test]
fn a_dead_arena_slot_is_reported_before_the_next_op_records() {
    use infr_core::graph::{ArenaPlan, ArenaSlot, ExtraScratchSlot};
    let slot = |tid: u32, offset: usize, first_op: usize, last_op: usize| ArenaSlot {
        tid: TensorId(tid),
        offset,
        size: 254,
        first_op,
        last_op,
        needs_zero_fill: false,
    };
    let plan = ArenaPlan {
        total_bytes: 512,
        alignment: STORAGE_OFFSET_ALIGN,
        // The second takes the first's bytes after it.
        slots: vec![slot(0, 0, 0, 1), slot(1, 0, 2, 3)],
        scratch_slots: vec![ExtraScratchSlot {
            id: 0,
            offset: 256,
            size: 254,
            first_op: 0,
            last_op: 0,
        }],
        live_lower_bound: 0,
    };
    let dead = |deaths: &mut SlotDeaths, op| {
        let mut spans = Vec::new();
        deaths.drain(op, |s| spans.push((s.handle, s.start, s.len)));
        spans
    };
    assert_eq!(
        dead(&mut SlotDeaths::default(), 9),
        [],
        "nothing is tracked with the log off"
    );
    let mut deaths = SlotDeaths::of(&plan, 7);
    assert_eq!(dead(&mut deaths, 0), []);
    assert_eq!(dead(&mut deaths, 1), [(7, 256, 256)]);
    assert_eq!(dead(&mut deaths, 2), [(7, 0, 256)]);
    assert_eq!(dead(&mut deaths, 3), [], "the later tensor is live");
    assert_eq!(dead(&mut deaths, 5), [(7, 0, 256)]);
    assert_eq!(dead(&mut deaths, 6), []);
}
