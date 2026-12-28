//! GPU parity and planted-overlap tests for `Internal` and `ExtraScratch` aliasing.

use super::*;

/// Multi-op transformer-like graph (`RmsNorm -> Linear -> RoPE -> Residual -> RmsNorm ->
/// Gate/Up Linear -> SiLU-Mul -> Down Linear -> Residual Add`) with `Internal` tensors whose
/// disjoint lifetimes reuse arena slots.
struct TransformerBlock {
    g: Graph,
    x: TensorId,
    pos: TensorId,
    w_norm1: TensorId,
    w_q: TensorId,
    w_norm2: TensorId,
    w_gate: TensorId,
    w_up: TensorId,
    w_down: TensorId,
    out: TensorId,
}

impl TransformerBlock {
    const M: usize = 4;
    const DIM: usize = 256;
    const N_HEAD: usize = 4;
    const HEAD_DIM: usize = 64;
    const NFF: usize = 512;

    fn build() -> Self {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![Self::M, Self::DIM], DType::F32));
        let pos = g.input(TensorDesc::new(vec![Self::M], DType::I32));
        let w_norm1 = g.weight(TensorDesc::new(vec![Self::DIM], DType::F32));
        let w_q = g.weight(TensorDesc::new(vec![Self::DIM, Self::DIM], DType::F32));
        let w_norm2 = g.weight(TensorDesc::new(vec![Self::DIM], DType::F32));
        let w_gate = g.weight(TensorDesc::new(vec![Self::NFF, Self::DIM], DType::F32));
        let w_up = g.weight(TensorDesc::new(vec![Self::NFF, Self::DIM], DType::F32));
        let w_down = g.weight(TensorDesc::new(vec![Self::DIM, Self::NFF], DType::F32));
        let out = g.output(TensorDesc::new(vec![Self::M, Self::DIM], DType::F32));

        let norm1 = g.internal(TensorDesc::new(vec![Self::M, Self::DIM], DType::F32));
        let q = g.internal(TensorDesc::new(vec![Self::M, Self::DIM], DType::F32));
        let q_rot = g.internal(TensorDesc::new(vec![Self::M, Self::DIM], DType::F32));
        let h1 = g.internal(TensorDesc::new(vec![Self::M, Self::DIM], DType::F32));
        let norm2 = g.internal(TensorDesc::new(vec![Self::M, Self::DIM], DType::F32));
        let gate = g.internal(TensorDesc::new(vec![Self::M, Self::NFF], DType::F32));
        let up = g.internal(TensorDesc::new(vec![Self::M, Self::NFF], DType::F32));
        let ffn_act = g.internal(TensorDesc::new(vec![Self::M, Self::NFF], DType::F32));
        let ffn_out = g.internal(TensorDesc::new(vec![Self::M, Self::DIM], DType::F32));

        g.push(Op::RmsNorm {
            x,
            weight: w_norm1,
            dst: norm1,
            rows: Self::M as u32,
            dim: Self::DIM as u32,
            eps: 1e-5,
        });
        g.push(Op::Linear {
            x: norm1,
            weight: w_q,
            dst: q,
            m: Self::M as u32,
            in_f: Self::DIM as u32,
            out_f: Self::DIM as u32,
            w_off: 0,
        });
        g.push(Op::Rope {
            x: q,
            positions: pos,
            dst: q_rot,
            rows: Self::M as u32,
            n_head: Self::N_HEAD as u32,
            head_dim: Self::HEAD_DIM as u32,
            rope_dim: Self::HEAD_DIM as u32,
            theta: 10_000.0,
            freq_factors: None,
            x_stride: 0,
            neox: true,
            backward: false,
            x_off: 0,
            bias: None,
        });
        g.push(Op::Add {
            a: x,
            b: q_rot,
            dst: h1,
            n: (Self::M * Self::DIM) as u32,
        });
        g.push(Op::RmsNorm {
            x: h1,
            weight: w_norm2,
            dst: norm2,
            rows: Self::M as u32,
            dim: Self::DIM as u32,
            eps: 1e-5,
        });
        g.push(Op::Linear {
            x: norm2,
            weight: w_gate,
            dst: gate,
            m: Self::M as u32,
            in_f: Self::DIM as u32,
            out_f: Self::NFF as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x: norm2,
            weight: w_up,
            dst: up,
            m: Self::M as u32,
            in_f: Self::DIM as u32,
            out_f: Self::NFF as u32,
            w_off: 0,
        });
        g.push(Op::GatedAct {
            gate,
            up,
            dst: ffn_act,
            rows: Self::M as u32,
            nff: Self::NFF as u32,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        g.push(Op::Linear {
            x: ffn_act,
            weight: w_down,
            dst: ffn_out,
            m: Self::M as u32,
            in_f: Self::NFF as u32,
            out_f: Self::DIM as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: h1,
            b: ffn_out,
            dst: out,
            n: (Self::M * Self::DIM) as u32,
        });

        Self {
            g,
            x,
            pos,
            w_norm1,
            w_q,
            w_norm2,
            w_gate,
            w_up,
            w_down,
            out,
        }
    }

    fn run(&self, be_: &VulkanBackend) -> Vec<f32> {
        let plan = be_.compile(&self.g).expect("compile");
        let bx = upload_f32(
            be_,
            &patterned(Self::M * Self::DIM, 1),
            BufferUsage::Activations,
        );
        let bpos = upload_i32(be_, &[0, 1, 2, 3], BufferUsage::Staging);
        let bwn1 = upload_f32(be_, &patterned(Self::DIM, 2), BufferUsage::Weights);
        let bwq = upload_f32(
            be_,
            &patterned(Self::DIM * Self::DIM, 3),
            BufferUsage::Weights,
        );
        let bwn2 = upload_f32(be_, &patterned(Self::DIM, 4), BufferUsage::Weights);
        let bwg = upload_f32(
            be_,
            &patterned(Self::NFF * Self::DIM, 5),
            BufferUsage::Weights,
        );
        let bwu = upload_f32(
            be_,
            &patterned(Self::NFF * Self::DIM, 6),
            BufferUsage::Weights,
        );
        let bwd = upload_f32(
            be_,
            &patterned(Self::DIM * Self::NFF, 7),
            BufferUsage::Weights,
        );
        let bout = be_
            .alloc(Self::M * Self::DIM * 4, BufferUsage::Activations)
            .expect("alloc out");

        let mut bindings = Bindings::new();
        bindings.bind(self.x, bx.as_ref());
        bindings.bind(self.pos, bpos.as_ref());
        bindings.bind(self.w_norm1, bwn1.as_ref());
        bindings.bind(self.w_q, bwq.as_ref());
        bindings.bind(self.w_norm2, bwn2.as_ref());
        bindings.bind(self.w_gate, bwg.as_ref());
        bindings.bind(self.w_up, bwu.as_ref());
        bindings.bind(self.w_down, bwd.as_ref());
        bindings.bind(self.out, bout.as_ref());

        be_.execute(plan.as_ref(), &bindings).expect("execute");
        download_f32(be_, bout.as_ref(), Self::M * Self::DIM)
    }
}

/// A multi-op transformer block with `Internal` slot reuse produces bit-identical output with
/// `memory.act_arena = false`, `memory.act_arena = true`, and `memory.act_arena = true` + debug
/// NaN junk-fill (`0x7FC0_0000`); a graph with a `needs_zero_fill` `Internal` tensor (`RmsNormAdd`
/// onto an unwritten slot) is also bit-identical across all three modes.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn act_arena_transformer_block_is_bit_identical_with_and_without_junk_fill() {
    let _reset = ResetArenaHooks;
    let block = TransformerBlock::build();

    // Confirm the planner actually reuses arena space on this graph.
    let plan = infr_core::graph::plan_arena(&block.g, STORAGE_OFFSET_ALIGN, |desc| {
        alloc_scratch_bytes(desc).unwrap().next_multiple_of(4)
    });
    assert_eq!(plan.verify_no_overlaps(), Ok(()));
    let separate_bytes: usize = plan.slots.iter().map(|s| s.size).sum();
    assert!(
        plan.total_bytes < separate_bytes,
        "expected arena slot reuse: total={} separate={}",
        plan.total_bytes,
        separate_bytes
    );

    let be_off = backend_with_arena(false);
    let be_on = backend_with_arena(true);

    let ref_out = block.run(&be_off);
    assert!(ref_out.iter().all(|v| v.is_finite()));
    assert!(ref_out.iter().any(|&v| v != 0.0));

    let arena_out = block.run(&be_on);
    let ref_bits: Vec<u32> = ref_out.iter().map(|v| v.to_bits()).collect();
    let arena_bits: Vec<u32> = arena_out.iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        ref_bits, arena_bits,
        "memory.act_arena=true must be bit-identical to separate buffers"
    );

    TEST_ACT_ARENA_JUNK_FILL.with(|c| c.set(true));
    let junk_out = block.run(&be_on);
    TEST_ACT_ARENA_JUNK_FILL.with(|c| c.set(false));
    let junk_bits: Vec<u32> = junk_out.iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        ref_bits, junk_bits,
        "memory.act_arena=true + junk-fill must be bit-identical to separate buffers"
    );

    // Zero-fill path: RmsNormAdd onto an unwritten Internal tensor must be explicitly zeroed.
    let mut zg = Graph::new();
    let zx = zg.input(TensorDesc::new(vec![4, 128], DType::F32));
    let zw = zg.weight(TensorDesc::new(vec![128], DType::F32));
    let zacc = zg.internal(TensorDesc::new(vec![4, 128], DType::F32));
    let zout = zg.output(TensorDesc::new(vec![4, 128], DType::F32));
    zg.push(Op::RmsNormAdd {
        x: zx,
        weight: zw,
        dst: zacc,
        rows: 4,
        dim: 128,
        eps: 1e-5,
        scale: 1.0,
    });
    zg.push(Op::Add {
        a: zacc,
        b: zx,
        dst: zout,
        n: 4 * 128,
    });
    let zplan = infr_core::graph::plan_arena(&zg, STORAGE_OFFSET_ALIGN, |desc| {
        alloc_scratch_bytes(desc).unwrap().next_multiple_of(4)
    });
    assert!(
        zplan.slot_of(zacc).expect("zacc placed").needs_zero_fill,
        "unwritten RmsNormAdd target must require zero-fill"
    );

    let run_z = |be_: &VulkanBackend| {
        let p = be_.compile(&zg).expect("compile");
        let bx = upload_f32(be_, &patterned(4 * 128, 11), BufferUsage::Activations);
        let bw = upload_f32(be_, &patterned(128, 12), BufferUsage::Weights);
        let bo = be_
            .alloc(4 * 128 * 4, BufferUsage::Activations)
            .expect("alloc");
        let mut b = Bindings::new();
        b.bind(zx, bx.as_ref());
        b.bind(zw, bw.as_ref());
        b.bind(zout, bo.as_ref());
        be_.execute(p.as_ref(), &b).expect("execute");
        download_f32(be_, bo.as_ref(), 4 * 128)
    };

    let z_ref: Vec<u32> = run_z(&be_off).iter().map(|v| v.to_bits()).collect();
    let z_arena: Vec<u32> = run_z(&be_on).iter().map(|v| v.to_bits()).collect();
    TEST_ACT_ARENA_JUNK_FILL.with(|c| c.set(true));
    let z_junk: Vec<u32> = run_z(&be_on).iter().map(|v| v.to_bits()).collect();
    TEST_ACT_ARENA_JUNK_FILL.with(|c| c.set(false));
    assert_eq!(z_ref, z_arena, "zero-fill arena output must match baseline");
    assert_eq!(
        z_ref, z_junk,
        "zero-fill arena + junk-fill output must match baseline"
    );
}

/// Forcing two simultaneously-live `Internal` tensors to share an arena offset (planted overlap)
/// disagrees with the separate-buffer output and produces NaN under debug junk-fill, proving both
/// checks catch silent aliasing.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn act_arena_planted_overlap_is_caught_by_parity_and_junk_fill() {
    let _reset = ResetArenaHooks;
    const M: usize = 4;
    const DIM: usize = 128;
    const N: usize = M * DIM;

    //   op 0: t0 = RmsNorm(x0, w0)        [t0: 0..=2]
    //   op 1: t1 = RmsNorm(x1, w1)        [t1: 1..=3]
    //   op 2: mid = Add(t0, x0)           [t0 dies at op 2; mid: 2..=3]
    //   op 3: out = Add(mid, t1)          [t1 read at op 3]
    // Planting t1 onto t0's offset means:
    //   - Without junk-fill: op 1 overwrites t0 with t1, so op 2 reads t1 instead of t0 -> wrong!
    //   - With junk-fill: op 2 kills t0 and fills its slot with 0x7FC0_0000 (quiet NaN), clobbering
    //     t1 before op 3 reads it -> out is NaN!
    let mut g = Graph::new();
    let x0 = g.input(TensorDesc::new(vec![M, DIM], DType::F32));
    let x1 = g.input(TensorDesc::new(vec![M, DIM], DType::F32));
    let w0 = g.weight(TensorDesc::new(vec![DIM], DType::F32));
    let w1 = g.weight(TensorDesc::new(vec![DIM], DType::F32));
    let t0 = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
    let t1 = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
    let mid = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
    let out = g.output(TensorDesc::new(vec![M, DIM], DType::F32));

    g.push(Op::RmsNorm {
        x: x0,
        weight: w0,
        dst: t0,
        rows: M as u32,
        dim: DIM as u32,
        eps: 1e-5,
    });
    g.push(Op::RmsNorm {
        x: x1,
        weight: w1,
        dst: t1,
        rows: M as u32,
        dim: DIM as u32,
        eps: 1e-5,
    });
    g.push(Op::Add {
        a: t0,
        b: x0,
        dst: mid,
        n: N as u32,
    });
    g.push(Op::Add {
        a: mid,
        b: t1,
        dst: out,
        n: N as u32,
    });

    let run = |be_: &VulkanBackend| {
        let plan = be_.compile(&g).expect("compile");
        let bx0 = upload_f32(be_, &patterned(N, 21), BufferUsage::Activations);
        let bx1 = upload_f32(be_, &patterned(N, 29), BufferUsage::Activations);
        let bw0 = upload_f32(be_, &patterned(DIM, 31), BufferUsage::Weights);
        let bw1 = upload_f32(be_, &patterned(DIM, 37), BufferUsage::Weights);
        let bout = be_.alloc(N * 4, BufferUsage::Activations).expect("alloc");
        let mut b = Bindings::new();
        b.bind(x0, bx0.as_ref());
        b.bind(x1, bx1.as_ref());
        b.bind(w0, bw0.as_ref());
        b.bind(w1, bw1.as_ref());
        b.bind(out, bout.as_ref());
        be_.execute(plan.as_ref(), &b).expect("execute");
        download_f32(be_, bout.as_ref(), N)
    };

    let be_off = backend_with_arena(false);
    let be_on = backend_with_arena(true);

    let ref_out = run(&be_off);
    assert!(ref_out.iter().all(|v| v.is_finite()));

    // Clean arena matches baseline.
    let clean_out = run(&be_on);
    assert_eq!(
        ref_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        clean_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Planted overlap without junk-fill: disagrees with separate-buffer baseline.
    TEST_ACT_ARENA_PLANT_OVERLAP.with(|c| c.set(Some((t0, t1))));
    let overlapped_out = run(&be_on);
    assert_ne!(
        ref_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        overlapped_out
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "planted overlap must disagree with separate-buffer reference"
    );

    // Planted overlap with junk-fill: t0's death at op 2 poisons t1 with quiet NaN.
    TEST_ACT_ARENA_JUNK_FILL.with(|c| c.set(true));
    let poisoned_out = run(&be_on);
    assert!(
        poisoned_out.iter().any(|v| v.is_nan()),
        "junk-fill must poison overlapping live slot with NaN"
    );
}

/// Quantized `Q4_K` multi-op blocks (`RmsNorm` with `fuse_q8` -> `Linear(Q4_K)` -> `AddBias` ->
/// `Linear(Q4_K)` -> `Add` -> `Argmax` at `m = 1`, plus `m = 4` prefill) produce bit-identical
/// output across `memory.act_arena = false`, `true`, and `true` + debug NaN junk-fill, while
/// serving all planned op-internal scratch from the arena (`fallback` empty).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn act_arena_quantized_block_serves_op_scratch_from_arena_with_bit_identical_output() {
    let _reset = ResetArenaHooks;
    const DIM: usize = 256;
    const OUT_F: usize = 256;

    let be_off = backend_for_q4k_arena(false);
    let be_on = backend_for_q4k_arena(true);
    let wq_bytes = quant_blocks::q4k(&patterned_pos(OUT_F * DIM, 41));
    let wk_bytes = quant_blocks::q4k(&patterned_pos(OUT_F * DIM, 43));

    for m in [1usize, 4usize] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![m, DIM], DType::F32));
        let w_norm = g.weight(TensorDesc::new(vec![DIM], DType::F32));
        let w_q = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
        let b_q = g.weight(TensorDesc::new(vec![OUT_F], DType::F32));
        let w_k = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
        let norm = g.internal(TensorDesc::new(vec![m, DIM], DType::F32));
        let q = g.internal(TensorDesc::new(vec![m, OUT_F], DType::F32));
        let k = g.internal(TensorDesc::new(vec![m, OUT_F], DType::F32));
        let sum = g.internal(TensorDesc::new(vec![m, OUT_F], DType::F32));
        let out_id = g.output(TensorDesc::new(vec![m], DType::U32));

        g.push(Op::RmsNorm {
            x,
            weight: w_norm,
            dst: norm,
            rows: m as u32,
            dim: DIM as u32,
            eps: 1e-5,
        });
        g.push(Op::Linear {
            x: norm,
            weight: w_q,
            dst: q,
            m: m as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        g.push(Op::AddBias {
            x: q,
            bias: b_q,
            dst: q,
            rows: m as u32,
            n: OUT_F as u32,
        });
        g.push(Op::Linear {
            x: norm,
            weight: w_k,
            dst: k,
            m: m as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: q,
            b: k,
            dst: sum,
            n: (m * OUT_F) as u32,
        });
        g.push(Op::Argmax {
            x: sum,
            dst: out_id,
            n: OUT_F as u32,
            rows: m as u32,
        });

        let run = |be_: &VulkanBackend| -> Vec<u32> {
            let plan = be_.compile(&g).expect("compile");
            let bx = upload_f32(be_, &patterned(m * DIM, 51), BufferUsage::Activations);
            let bwn = upload_f32(be_, &patterned(DIM, 53), BufferUsage::Weights);
            let bwq = upload_bytes(be_, &wq_bytes, BufferUsage::Weights);
            let bbq = upload_f32(be_, &patterned(OUT_F, 59), BufferUsage::Weights);
            let bwk = upload_bytes(be_, &wk_bytes, BufferUsage::Weights);
            let bout = be_
                .alloc((m * 4).max(4), BufferUsage::Activations)
                .expect("alloc out");
            let mut b = Bindings::new();
            b.bind(x, bx.as_ref());
            b.bind(w_norm, bwn.as_ref());
            b.bind(w_q, bwq.as_ref());
            b.bind(b_q, bbq.as_ref());
            b.bind(w_k, bwk.as_ref());
            b.bind(out_id, bout.as_ref());
            be_.execute(plan.as_ref(), &b).expect("execute");
            download_u32(be_, bout.as_ref(), m)
        };

        let ref_ids = run(&be_off);

        TEST_ACT_ARENA_LAST_SCRATCH_STATS.with(|c| c.set(None));
        let arena_ids = run(&be_on);
        assert_eq!(
            ref_ids, arena_ids,
            "m={m}: memory.act_arena=true must match baseline"
        );
        let (hits, fallback) = TEST_ACT_ARENA_LAST_SCRATCH_STATS
            .with(std::cell::Cell::get)
            .expect("scratch stats recorded");
        assert!(
            hits > 0,
            "m={m}: expected ScratchPool to serve op-internal scratch from arena"
        );
        assert_eq!(
            fallback, 0,
            "m={m}: expected zero fallback allocations for planned quantized block"
        );

        TEST_ACT_ARENA_JUNK_FILL.with(|c| c.set(true));
        let junk_ids = run(&be_on);
        TEST_ACT_ARENA_JUNK_FILL.with(|c| c.set(false));
        assert_eq!(
            ref_ids, junk_ids,
            "m={m}: memory.act_arena=true + junk-fill must match baseline"
        );
    }
}

/// Forcing a live `ExtraScratch` slot (`mmv_qa`, live ops `0..=2`) to alias a live `Internal`
/// tensor (`q`, live ops `1..=3`) disagrees with the separate-buffer baseline without junk-fill
/// and produces `NaN` when debug junk-fill poisons the dead scratch slot after op 2.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn act_arena_planted_scratch_overlap_is_caught_by_parity_and_junk_fill() {
    let _reset = ResetArenaHooks;
    const DIM: usize = 256;
    const OUT_F: usize = 256;

    let be_off = backend_for_q4k_arena(false);
    let be_on = backend_for_q4k_arena(true);
    if !be_on.caps().i8_dot {
        return;
    }

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, DIM], DType::F32));
    let w_norm = g.weight(TensorDesc::new(vec![DIM], DType::F32));
    let w_q = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
    let w_k = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
    let b_k = g.weight(TensorDesc::new(vec![OUT_F], DType::F32));
    let norm = g.internal(TensorDesc::new(vec![1, DIM], DType::F32));
    let q = g.internal(TensorDesc::new(vec![1, OUT_F], DType::F32));
    let k = g.internal(TensorDesc::new(vec![1, OUT_F], DType::F32));
    let out = g.output(TensorDesc::new(vec![1, OUT_F], DType::F32));

    // op 0: RmsNorm (fuse_q8 -> ExtraScratch id 0 `mmv_qa`, live 0..=2)
    g.push(Op::RmsNorm {
        x,
        weight: w_norm,
        dst: norm,
        rows: 1,
        dim: DIM as u32,
        eps: 1e-5,
    });
    // op 1: Linear(norm -> q, Q4_K) — q is live 1..=4
    g.push(Op::Linear {
        x: norm,
        weight: w_q,
        dst: q,
        m: 1,
        in_f: DIM as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    // op 2: Linear(norm -> k, Q4_K) — reuses `mmv_qa`, which dies after op 2
    g.push(Op::Linear {
        x: norm,
        weight: w_k,
        dst: k,
        m: 1,
        in_f: DIM as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    // op 3: AddBias(k, b_k -> k) — keeps op 2 and op 4 unfused so op 4 reads q after op 2's death
    g.push(Op::AddBias {
        x: k,
        bias: b_k,
        dst: k,
        rows: 1,
        n: OUT_F as u32,
    });
    // op 4: Add(q, k -> out) — reads q (live through op 4)
    g.push(Op::Add {
        a: q,
        b: k,
        dst: out,
        n: OUT_F as u32,
    });

    let wq_bytes = quant_blocks::q4k(&patterned_pos(OUT_F * DIM, 61));
    let wk_bytes = quant_blocks::q4k(&patterned_pos(OUT_F * DIM, 67));

    let run = |be_: &VulkanBackend| -> Vec<f32> {
        let plan = be_.compile(&g).expect("compile");
        let bx = upload_f32(be_, &patterned(DIM, 71), BufferUsage::Activations);
        let bwn = upload_f32(be_, &patterned(DIM, 73), BufferUsage::Weights);
        let bwq = upload_bytes(be_, &wq_bytes, BufferUsage::Weights);
        let bwk = upload_bytes(be_, &wk_bytes, BufferUsage::Weights);
        let bbk = upload_f32(be_, &patterned(OUT_F, 79), BufferUsage::Weights);
        let bout = be_
            .alloc(OUT_F * 4, BufferUsage::Activations)
            .expect("alloc out");
        let mut b = Bindings::new();
        b.bind(x, bx.as_ref());
        b.bind(w_norm, bwn.as_ref());
        b.bind(w_q, bwq.as_ref());
        b.bind(w_k, bwk.as_ref());
        b.bind(b_k, bbk.as_ref());
        b.bind(out, bout.as_ref());
        be_.execute(plan.as_ref(), &b).expect("execute");
        download_f32(be_, bout.as_ref(), OUT_F)
    };

    let ref_out = run(&be_off);
    assert!(ref_out.iter().all(|v| v.is_finite()));
    let ref_bits: Vec<u32> = ref_out.iter().map(|v| v.to_bits()).collect();

    // Clean arena matches baseline.
    let clean_out = run(&be_on);
    assert_eq!(
        ref_bits,
        clean_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Planted scratch overlap: move ExtraScratch 0 (`mmv_qa`) onto live tensor `q`.
    // Without junk-fill, op 1 overwrites `mmv_qa` with f32 `q` before op 2 reads `mmv_qa`.
    TEST_ACT_ARENA_PLANT_SCRATCH_OVERLAP
        .with(|c| c.set(Some((0, infr_core::graph::ArenaEntryId::Tensor(q)))));
    let overlapped_out = run(&be_on);
    assert_ne!(
        ref_bits,
        overlapped_out
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "planted scratch overlap must disagree with baseline"
    );

    // With junk-fill, op 2 kills `mmv_qa` and poisons `q`'s bytes with quiet NaN before op 3.
    TEST_ACT_ARENA_JUNK_FILL.with(|c| c.set(true));
    let poisoned_out = run(&be_on);
    assert!(
        poisoned_out.iter().any(|v| v.is_nan()),
        "junk-fill on dead ExtraScratch slot must poison overlapping live tensor with NaN"
    );
}
