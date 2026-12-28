//! GPU parity and planted-overlap tests for the planned activation arena (`memory.act_arena`).

use super::*;
use std::sync::Arc;

fn patterned(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 17 + salt * 31) % 29) as f32 - 14.0) * 0.05)
        .collect()
}

fn backend_with_arena(enabled: bool) -> VulkanBackend {
    let mut cfg = crate::test_config();
    cfg.kernels
        .vulkan
        .tune
        .pin("memory.act_arena", if enabled { "true" } else { "false" });
    VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend")
}

fn upload_f32(be_: &VulkanBackend, data: &[f32], usage: BufferUsage) -> Box<dyn Buffer> {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let buf = be_.alloc(bytes.len(), usage).expect("alloc");
    be_.upload(buf.as_ref(), bytes).expect("upload");
    buf
}

fn upload_i32(be_: &VulkanBackend, data: &[i32], usage: BufferUsage) -> Box<dyn Buffer> {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let buf = be_.alloc(bytes.len(), usage).expect("alloc");
    be_.upload(buf.as_ref(), bytes).expect("upload");
    buf
}

fn download_f32(be_: &VulkanBackend, buf: &dyn Buffer, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    be_.download(buf, &mut raw).expect("download");
    bytemuck::cast_slice(&raw).to_vec()
}

struct ResetArenaHooks;

impl Drop for ResetArenaHooks {
    fn drop(&mut self) {
        TEST_ACT_ARENA_JUNK_FILL.with(|c| c.set(false));
        TEST_ACT_ARENA_PLANT_OVERLAP.with(|c| c.set(None));
        TEST_ACT_ARENA_PLANT_SCRATCH_OVERLAP.with(|c| c.set(None));
        TEST_ACT_ARENA_LAST_SCRATCH_STATS.with(|c| c.set(None));
        crate::buffer::TEST_BIND_MAX_BYTES.with(|c| c.set(None));
    }
}

struct DummyBuf(usize);

impl Buffer for DummyBuf {
    fn len_bytes(&self) -> usize {
        self.0
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(super) fn cpu_q8_env<'a>(
    caps: &'a infr_core::backend::Capabilities,
    vk: &'a infr_core::config::VulkanCfg,
    tuning: &'a crate::tuning::Tuning,
) -> arena_scratch::ArenaScratchEnv<'a> {
    arena_scratch::ArenaScratchEnv {
        caps,
        vk,
        kv_inline_decode: false,
        tuning,
        max_shared: 65536,
        max_x: 65535,
        i8_coopmat_ready: false,
        i8cm_kq_ready: false,
        rmsnorm_q8_ok: true,
        rmsnorm_wide_q8_ok: true,
        rmsnorm_gate_q8_ok: true,
        add_rmsnorm_q8_ok: true,
        add_rmsnorm_wide_q8_ok: true,
        hadamard_q8_ok: true,
        hadamard_narrow_q8_ok: true,
        hadamard_s512_q8_ok: true,
        hadamard_s1024_q8_ok: true,
    }
}

/// A multi-op `RmsNorm -> Linear(Q4_K) -> AddBias -> Linear(Q4_K)` decode graph keeps the
/// memoized Q8 activation scratch (`mmv_qa`, `mmv_dact`, `mmv_sact`) alive in a single
/// `ExtraScratch` slot each across `AddBias`, from the `RmsNorm` producer (op 0) through the
/// second `Linear` consumer (op 3), with all three ops mapped to those same slots.
#[test]
fn mmv_memo_chain_spans_producer_to_last_consumer_across_add_bias() {
    const DIM: usize = 256;
    const OUT_F: usize = 256;

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, DIM], DType::F32));
    let w_norm = g.weight(TensorDesc::new(vec![DIM], DType::F32));
    let w_q = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
    let b_q = g.weight(TensorDesc::new(vec![OUT_F], DType::F32));
    let w_k = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
    let norm = g.internal(TensorDesc::new(vec![1, DIM], DType::F32));
    let q = g.internal(TensorDesc::new(vec![1, OUT_F], DType::F32));
    let k = g.internal(TensorDesc::new(vec![1, OUT_F], DType::F32));
    let out = g.output(TensorDesc::new(vec![1, OUT_F], DType::F32));

    // op 0: RmsNorm (fused Q8 producer)
    g.push(Op::RmsNorm {
        x,
        weight: w_norm,
        dst: norm,
        rows: 1,
        dim: DIM as u32,
        eps: 1e-5,
    });
    // op 1: Linear(norm -> q, Q4_K)
    g.push(Op::Linear {
        x: norm,
        weight: w_q,
        dst: q,
        m: 1,
        in_f: DIM as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    // op 2: AddBias(q, b_q -> q) (preserves mmv_memo since dst != norm)
    g.push(Op::AddBias {
        x: q,
        bias: b_q,
        dst: q,
        rows: 1,
        n: OUT_F as u32,
    });
    // op 3: Linear(norm -> k, Q4_K) (reuses mmv_memo from op 0)
    g.push(Op::Linear {
        x: norm,
        weight: w_k,
        dst: k,
        m: 1,
        in_f: DIM as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    // op 4: Add(q, k -> out)
    g.push(Op::Add {
        a: q,
        b: k,
        dst: out,
        n: OUT_F as u32,
    });

    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let tuning = crate::tuning::Tuning {
        mmv_mw_decode_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        mmv_mw_min_elems: 0,
        rmsnorm_fuse_q8: true,
        rmsnorm_fuse_q8_max_dim: 4096,
        rmsnorm_fuse_q8_wide_min_rows: crate::tuning::DEFAULT_RMSNORM_FUSE_Q8_WIDE_MIN_ROWS,
        ..Default::default()
    };
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);

    let extra_plan = arena_scratch::collect_extra_scratch_with(
        env,
        &g,
        &exl3_linear::Exl3Folds::plan(
            &g,
            env.tuning.exl3_mmv_fuse_had,
            env.vk.fuse_add,
            &HashMap::new(),
        ),
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &std::collections::HashSet::new(),
        false,
        |_| false,
        |_| false,
    );

    assert_eq!(
        extra_plan.extra.len(),
        3,
        "expected exactly one Q8 triplet (qa, dact, sact) for the whole memo chain"
    );
    for e in &extra_plan.extra {
        assert_eq!(
            (e.first_op, e.last_op),
            (0, 3),
            "memoized scratch {:?} must span RmsNorm (0) through second Linear (3) across AddBias",
            e
        );
    }

    let nblk = DIM / 32;
    for (tag, bytes) in [
        ("mmv_qa", DIM),
        ("mmv_dact", nblk * 2),
        ("mmv_sact", nblk * 2),
    ] {
        let aligned = bytes.max(4).next_multiple_of(4);
        let s0 = extra_plan.planned[&(0, tag, aligned)];
        let s1 = extra_plan.planned[&(1, tag, aligned)];
        let s3 = extra_plan.planned[&(3, tag, aligned)];
        assert_eq!(s0, s1, "op 1 must share {tag} slot with producer op 0");
        assert_eq!(s0, s3, "op 3 must share {tag} slot across AddBias");
    }

    let arena = infr_core::graph::plan_arena_with_scratch(
        &g,
        STORAGE_OFFSET_ALIGN,
        |desc| alloc_scratch_bytes(desc).unwrap().next_multiple_of(4),
        &extra_plan.extra,
    );
    assert_eq!(arena.verify_no_overlaps(), Ok(()));
    assert_eq!(arena.scratch_slots.len(), 3);
}

/// Multi-row (`m > 1`) Q8 producers (`RmsNorm`, `GatedRmsNorm`, `GatedAct`, `GatedActFused`,
/// `Hadamard`) match the exact pool tags, memo tag, and padded row count of their `Linear`
/// consumers (`mmvr` for `mrow`, `mmq` for `i8cm_kq`, padded `mmq_nc` for plain `NcGemm::Mmq`),
/// resolve identical `ScratchKey`s with 0 `ScratchPool` fallback misses, and skip fusion when
/// `gemm.mmq_lo` is active.
#[test]
fn multi_row_q8_producers_match_consumer_scratch_keys_with_zero_fallbacks() {
    const DIM: usize = 256;
    const OUT_F: usize = 256;
    const N_HEAD: usize = 4;
    const HEAD_DIM: usize = 64;

    let run_pool_check = |extra_plan: &arena_scratch::ExtraScratchPlan,
                          op_pairs: &[(usize, usize)],
                          tags: (&'static str, &'static str, &'static str),
                          alloc_rows: usize,
                          m: usize,
                          memo_tag: &'static str| {
        let nblk = DIM / 32;
        let sizes = [
            (tags.0, (alloc_rows * DIM).max(4).next_multiple_of(4)),
            (tags.1, (alloc_rows * nblk * 2).max(4).next_multiple_of(4)),
            (tags.2, (alloc_rows * nblk * 2).max(4).next_multiple_of(4)),
        ];
        let arena_bufs: Vec<Box<dyn Buffer>> = extra_plan
            .extra
            .iter()
            .map(|e| Box::new(DummyBuf(e.size)) as Box<dyn Buffer>)
            .collect();
        let mut pool = ScratchPool::with_arena(arena_bufs, extra_plan.planned.clone());
        let alloc = |n: usize| -> Result<Box<dyn Buffer>> { Ok(Box::new(DummyBuf(n))) };

        for &(prod_op, cons_op) in op_pairs {
            pool.set_op(prod_op);
            let prod_act = Q8Act {
                qa: pool
                    .get_or_alloc_with(sizes[0].0, sizes[0].1, alloc)
                    .unwrap(),
                dact: pool
                    .get_or_alloc_with(sizes[1].0, sizes[1].1, alloc)
                    .unwrap(),
                sact: pool
                    .get_or_alloc_with(sizes[2].0, sizes[2].1, alloc)
                    .unwrap(),
            };
            let prod_memo = MmvMemo::q8(TensorId(prod_op as u32), m, DIM, memo_tag, &prod_act);

            pool.set_op(cons_op);
            let cons_act = Q8Act {
                qa: pool
                    .get_or_alloc_with(sizes[0].0, sizes[0].1, alloc)
                    .unwrap(),
                dact: pool
                    .get_or_alloc_with(sizes[1].0, sizes[1].1, alloc)
                    .unwrap(),
                sact: pool
                    .get_or_alloc_with(sizes[2].0, sizes[2].1, alloc)
                    .unwrap(),
            };
            let cons_memo = MmvMemo::q8(TensorId(prod_op as u32), m, DIM, memo_tag, &cons_act);

            assert!(
                MmvMemo::can_reuse(Some(prod_memo), cons_memo),
                "consumer op {cons_op} must reuse producer op {prod_op}'s {memo_tag} ScratchKeys"
            );
        }
        assert_eq!(
            pool.fallback_len(),
            0,
            "expected 0 ScratchPool fallback misses for {memo_tag}"
        );
    };

    // 1. `m = 4` `mrow` (`"mmvr"`, unpadded) across all 5 producers.
    {
        const M: usize = 4;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![M, DIM], DType::F32));
        let gu = g.input(TensorDesc::new(vec![M, 2 * DIM], DType::F32));
        let w_norm = g.weight(TensorDesc::new(vec![DIM], DType::F32));
        let w_hnorm = g.weight(TensorDesc::new(vec![HEAD_DIM], DType::F32));
        let signs = g.weight(TensorDesc::new(vec![DIM], DType::F32));
        let w_q = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
        let b_q = g.weight(TensorDesc::new(vec![OUT_F], DType::F32));

        let n0 = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
        let y0 = g.internal(TensorDesc::new(vec![M, OUT_F], DType::F32));
        let y1 = g.internal(TensorDesc::new(vec![M, OUT_F], DType::F32));
        let g1 = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
        let y2 = g.internal(TensorDesc::new(vec![M, OUT_F], DType::F32));
        let g2 = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
        let y3 = g.internal(TensorDesc::new(vec![M, OUT_F], DType::F32));
        let g3 = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
        let y4 = g.internal(TensorDesc::new(vec![M, OUT_F], DType::F32));
        let h0 = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
        let out = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));

        // ops 0..=3: RmsNorm -> Linear -> AddBias -> Linear
        g.push(Op::RmsNorm {
            x,
            weight: w_norm,
            dst: n0,
            rows: M as u32,
            dim: DIM as u32,
            eps: 1e-5,
        });
        g.push(Op::Linear {
            x: n0,
            weight: w_q,
            dst: y0,
            m: M as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        g.push(Op::AddBias {
            x: y0,
            bias: b_q,
            dst: y0,
            rows: M as u32,
            n: OUT_F as u32,
        });
        g.push(Op::Linear {
            x: n0,
            weight: w_q,
            dst: y1,
            m: M as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        // ops 4..=5: GatedRmsNorm -> Linear
        g.push(Op::GatedRmsNorm {
            x: y0,
            weight: w_hnorm,
            gate: y1,
            dst: g1,
            rows: M as u32,
            n_head: N_HEAD as u32,
            head_dim: HEAD_DIM as u32,
            eps: 1e-5,
        });
        g.push(Op::Linear {
            x: g1,
            weight: w_q,
            dst: y2,
            m: M as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        // ops 6..=7: GatedAct(Silu) -> Linear
        g.push(Op::GatedAct {
            gate: y1,
            up: y2,
            dst: g2,
            rows: M as u32,
            nff: DIM as u32,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        g.push(Op::Linear {
            x: g2,
            weight: w_q,
            dst: y3,
            m: M as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        // ops 8..=9: GatedActFused(Gelu) -> Linear
        g.push(Op::GatedActFused {
            gu,
            dst: g3,
            rows: M as u32,
            nff: DIM as u32,
            act: Activation::Gelu,
            swiglu_clamp: None,
        });
        g.push(Op::Linear {
            x: g3,
            weight: w_q,
            dst: y4,
            m: M as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        // ops 10..=11: Hadamard -> Linear
        g.push(Op::Hadamard {
            x: y4,
            signs,
            dst: h0,
            rows: M as u32,
            n: DIM as u32,
            block: 128,
            inverse: false,
        });
        g.push(Op::Linear {
            x: h0,
            weight: w_q,
            dst: out,
            m: M as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });

        let caps = nc_caps(true);
        let cfg = crate::test_config();
        let tuning = crate::tuning::Tuning {
            mmv_mrow_enabled: true,
            mmv_mrow_prefill_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
            mmv_mrow_min_m: 2,
            mmv_mrow_narrow_max_m: 8,
            mmv_mrow_max_m: 16,
            mmv_mrow_max_out_f: 65536,
            mmv_mrow_wide_out_f_max: 65536,
            mmv_mrow_m16_wide_out_f_max: 65536,
            rmsnorm_fuse_q8: true,
            ..Default::default()
        };
        let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);
        let extra_plan = arena_scratch::collect_extra_scratch_with(
            env,
            &g,
            &exl3_linear::Exl3Folds::plan(
                &g,
                env.tuning.exl3_mmv_fuse_had,
                env.vk.fuse_add,
                &HashMap::new(),
            ),
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &std::collections::HashSet::new(),
            false,
            |_| false,
            |_| false,
        );

        // 5 producer chains * 3 buffers each = 15 ExtraScratch intervals.
        assert_eq!(extra_plan.extra.len(), 15);
        run_pool_check(
            &extra_plan,
            &[(0, 1), (0, 3), (4, 5), (6, 7), (8, 9), (10, 11)],
            Q8_TAGS_VERIFY,
            M,
            M,
            "mmvr",
        );
    }

    // 2. `m = 32` `i8cm_kq` (`"mmq"`, unpadded) on a coopmat device.
    {
        const M: usize = 32;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![M, DIM], DType::F32));
        let w_norm = g.weight(TensorDesc::new(vec![DIM], DType::F32));
        let w_q = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
        let norm = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
        let out = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));

        g.push(Op::RmsNorm {
            x,
            weight: w_norm,
            dst: norm,
            rows: M as u32,
            dim: DIM as u32,
            eps: 1e-5,
        });
        g.push(Op::Linear {
            x: norm,
            weight: w_q,
            dst: out,
            m: M as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });

        let mut caps = nc_caps(true);
        caps.coopmat_f16 = Some((16, 16, 16));
        caps.coopmat_i8 = Some((16, 16, 16));
        let cfg = crate::test_config();
        let tuning = crate::tuning::Tuning {
            rmsnorm_fuse_q8: true,
            gemm_quant_coopmat: true,
            ..Default::default()
        };
        let mut env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);
        env.i8cm_kq_ready = true;
        let extra_plan = arena_scratch::collect_extra_scratch_with(
            env,
            &g,
            &exl3_linear::Exl3Folds::plan(
                &g,
                env.tuning.exl3_mmv_fuse_had,
                env.vk.fuse_add,
                &HashMap::new(),
            ),
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &std::collections::HashSet::new(),
            false,
            |_| false,
            |_| false,
        );

        assert_eq!(extra_plan.extra.len(), 3);
        for e in &extra_plan.extra {
            assert_eq!((e.first_op, e.last_op), (0, 1));
        }
        run_pool_check(&extra_plan, &[(0, 1)], Q8_TAGS_MMQ, M, M, "mmq");
    }

    // 3. `m = 32` `NcGemm::Mmq`: plain (`!gemm_mmq_lo`) fuses with `mpad = 64` `"mmq_nc"`;
    //    `gemm_mmq_lo` active does NOT fuse (producer allocates nothing, consumer owns `"mmq_nc_lo"`).
    {
        const M: usize = 32;
        const MPAD: usize = 64;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![M, DIM], DType::F32));
        let w_norm = g.weight(TensorDesc::new(vec![DIM], DType::F32));
        let w_q = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
        let norm = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
        let out = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));

        g.push(Op::RmsNorm {
            x,
            weight: w_norm,
            dst: norm,
            rows: M as u32,
            dim: DIM as u32,
            eps: 1e-5,
        });
        g.push(Op::Linear {
            x: norm,
            weight: w_q,
            dst: out,
            m: M as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });

        let caps = nc_caps(true);
        let cfg = crate::test_config();

        // Plain NcGemm::Mmq -> fused with mpad = 64.
        let tuning_plain = crate::tuning::Tuning {
            rmsnorm_fuse_q8: true,
            gemm_mmq: true,
            gemm_mmq_lo: [false; crate::tuning::MMQ_DTYPES.len()],
            ..Default::default()
        };
        let env_plain = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning_plain);
        let plan_plain = arena_scratch::collect_extra_scratch_with(
            env_plain,
            &g,
            &exl3_linear::Exl3Folds::plan(
                &g,
                env_plain.tuning.exl3_mmv_fuse_had,
                env_plain.vk.fuse_add,
                &HashMap::new(),
            ),
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &std::collections::HashSet::new(),
            false,
            |_| false,
            |_| false,
        );
        assert_eq!(plan_plain.extra.len(), 3);
        for e in &plan_plain.extra {
            assert_eq!((e.first_op, e.last_op), (0, 1));
        }
        run_pool_check(&plan_plain, &[(0, 1)], Q8_TAGS_MMQ, MPAD, M, "mmq_nc");

        // Two-code gemm_mmq_lo active -> producer must NOT fuse (op 0 has no planned scratch).
        let tuning_lo = crate::tuning::Tuning {
            rmsnorm_fuse_q8: true,
            gemm_mmq: true,
            gemm_mmq_lo: [true; crate::tuning::MMQ_DTYPES.len()],
            ..Default::default()
        };
        let env_lo = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning_lo);
        let plan_lo = arena_scratch::collect_extra_scratch_with(
            env_lo,
            &g,
            &exl3_linear::Exl3Folds::plan(
                &g,
                env_lo.tuning.exl3_mmv_fuse_had,
                env_lo.vk.fuse_add,
                &HashMap::new(),
            ),
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &std::collections::HashSet::new(),
            false,
            |_| false,
            |_| false,
        );
        assert!(
            plan_lo.planned.keys().all(|&(op_idx, _, _)| op_idx != 0),
            "producer op 0 must not fuse Q8 when consumer runs two-code gemm.mmq_lo"
        );
        assert_eq!(
            plan_lo.extra.len(),
            5,
            "consumer op 1 allocates its own 5-buffer mmq_nc_lo scratch"
        );
        for e in &plan_lo.extra {
            assert_eq!((e.first_op, e.last_op), (1, 1));
        }
    }
}

/// When `Internal + ExtraScratch` exceeds `maxStorageBufferRange` while `Internal`-only fits,
/// `plan_arena_with_fallback` falls back to `InternalOnly`; when `Internal`-only also exceeds it,
/// it falls back to `Separate`.
#[test]
fn max_storage_buffer_range_falls_back_to_internal_only_arena() {
    let _reset = ResetArenaHooks;

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, 64], DType::F32));
    let mid = g.internal(TensorDesc::new(vec![1, 64], DType::F32));
    let out = g.output(TensorDesc::new(vec![1, 64], DType::F32));
    g.push(Op::Add {
        a: x,
        b: x,
        dst: mid,
        n: 64,
    });
    g.push(Op::Add {
        a: mid,
        b: x,
        dst: out,
        n: 64,
    });

    let internal_plan = infr_core::graph::plan_arena(&g, STORAGE_OFFSET_ALIGN, |desc| {
        alloc_scratch_bytes(desc).unwrap().next_multiple_of(4)
    });
    let internal_bytes = internal_plan.total_bytes.next_multiple_of(4);
    let extra = vec![infr_core::graph::ExtraScratch {
        id: 0,
        size: internal_bytes * 2,
        first_op: 0,
        last_op: 1,
    }];
    let combined_plan = infr_core::graph::plan_arena_with_scratch(
        &g,
        STORAGE_OFFSET_ALIGN,
        |desc| alloc_scratch_bytes(desc).unwrap().next_multiple_of(4),
        &extra,
    );
    let combined_bytes = combined_plan.total_bytes.next_multiple_of(4);
    assert!(combined_bytes > internal_bytes);

    // Ceiling between Internal-only and Combined -> falls back to InternalOnly.
    crate::buffer::TEST_BIND_MAX_BYTES.with(|c| c.set(Some(internal_bytes as u64)));
    match plan_arena_with_fallback(&g, &extra).expect("plan") {
        ArenaPlanOutcome::InternalOnly(plan) => {
            assert!(plan.scratch_slots.is_empty());
            assert_eq!(plan.slots.len(), 1);
            assert_eq!(plan.total_bytes, internal_plan.total_bytes);
        }
        other => panic!("expected InternalOnly fallback, got {other:?}"),
    }

    // Ceiling below Internal-only -> falls back to Separate.
    crate::buffer::TEST_BIND_MAX_BYTES.with(|c| c.set(Some((internal_bytes - 4) as u64)));
    assert!(matches!(
        plan_arena_with_fallback(&g, &extra).expect("plan"),
        ArenaPlanOutcome::Separate
    ));
}

/// `ScratchPool::get_or_alloc_with` serves planned `(op_idx, tag, aligned_bytes)` entries from
/// `arena_slots` and allocates + reuses unplanned entries via `fallback`.
#[test]
fn scratch_pool_unplanned_request_allocates_and_reuses_via_fallback() {
    let mut planned = HashMap::new();
    planned.insert((0usize, "mmv_qa", 256usize), 0usize);
    let mut pool = ScratchPool::with_arena(vec![Box::new(DummyBuf(256))], planned);

    let alloc_calls = std::cell::Cell::new(0usize);
    let alloc = |n: usize| -> Result<Box<dyn Buffer>> {
        alloc_calls.set(alloc_calls.get() + 1);
        Ok(Box::new(DummyBuf(n)))
    };

    // Planned hit at op 0: served from arena_slots without calling allocator.
    pool.set_op(0);
    let k0 = pool
        .get_or_alloc_with("mmv_qa", 256, alloc)
        .expect("arena hit");
    assert_eq!(k0, ScratchKey::Arena(0));
    assert_eq!(pool[&k0].len_bytes(), 256);
    assert_eq!(alloc_calls.get(), 0);
    assert_eq!(pool.arena_hits(), 1);
    assert_eq!(pool.fallback_len(), 0);

    // Unplanned op 1 with same tag/bytes: allocates via fallback.
    pool.set_op(1);
    let k1 = pool
        .get_or_alloc_with("mmv_qa", 256, alloc)
        .expect("fallback alloc");
    assert_eq!(k1, ScratchKey::Pool(("mmv_qa", 256)));
    assert_eq!(pool[&k1].len_bytes(), 256);
    assert_eq!(alloc_calls.get(), 1);
    assert_eq!(pool.fallback_len(), 1);

    // Another unplanned op with same tag/bytes: reuses existing fallback buffer.
    pool.set_op(2);
    let k2 = pool
        .get_or_alloc_with("mmv_qa", 256, alloc)
        .expect("fallback reuse");
    assert_eq!(k2, ScratchKey::Pool(("mmv_qa", 256)));
    assert_eq!(alloc_calls.get(), 1);
    assert_eq!(pool.fallback_len(), 1);

    // Draining moves both fallback and arena_slots into transient.
    let mut transient: Vec<Box<dyn Buffer>> = Vec::new();
    pool.drain_into(&mut transient);
    assert_eq!(transient.len(), 2);
}

/// The padded GEMM destination is one buffer per size, handed out and back: a second take while it
/// is out is refused, and draining the pool keeps it alive.
#[test]
fn scratch_pool_padded_destination_is_one_buffer_taken_and_returned() {
    let mut pool = ScratchPool::unplanned();
    let alloc_calls = std::cell::Cell::new(0usize);
    let alloc = |n: usize| -> Result<Box<dyn Buffer>> {
        alloc_calls.set(alloc_calls.get() + 1);
        Ok(Box::new(DummyBuf(n)))
    };

    let first = pool.take_padded(256, alloc).expect("first take");
    let refused = pool
        .take_padded(256, alloc)
        .err()
        .expect("a taken buffer is not handed out twice");
    assert!(
        refused.to_string().contains("already taken"),
        "wrong refusal: {refused}"
    );
    pool.put_padded(256, first);
    let again = pool.take_padded(256, alloc).expect("take after put");
    assert_eq!(alloc_calls.get(), 1);
    pool.put_padded(256, again);
    let other = pool.take_padded(512, alloc).expect("another size");
    pool.put_padded(512, other);
    assert_eq!(alloc_calls.get(), 2);

    let mut transient: Vec<Box<dyn Buffer>> = Vec::new();
    pool.drain_into(&mut transient);
    assert_eq!(transient.len(), 2);
}

/// When a producer and consumer resolve different `ScratchKey`s for the same `(tid, m, in_f, tag)`
/// (for instance `Arena(s)` vs `Pool(k)`, two distinct `Arena` slots, or mismatched `"mmq_nc_lo"`
/// `lo` keys), `MmvMemo::can_reuse` returns `false`, forcing re-quantization into the consumer's
/// own buffers rather than reading uninitialized memory.
#[test]
fn mmv_memo_scratch_key_mismatch_forces_requantization() {
    let tid = TensorId(7);
    let arena_act = Q8Act {
        qa: ScratchKey::Arena(0),
        dact: ScratchKey::Arena(1),
        sact: ScratchKey::Arena(2),
    };
    let other_arena_act = Q8Act {
        qa: ScratchKey::Arena(3),
        dact: ScratchKey::Arena(1),
        sact: ScratchKey::Arena(2),
    };
    let pool_act = Q8Act {
        qa: ScratchKey::Pool(("mmv_qa", 256)),
        dact: ScratchKey::Pool(("mmv_dact", 16)),
        sact: ScratchKey::Pool(("mmv_sact", 16)),
    };

    let producer_arena = MmvMemo::q8(tid, 1, 256, "mmv", &arena_act);
    let producer_pool = MmvMemo::q8(tid, 1, 256, "mmv", &pool_act);

    // Matching keys allow reuse.
    assert!(MmvMemo::can_reuse(Some(producer_arena), producer_arena));
    assert!(MmvMemo::can_reuse(Some(producer_pool), producer_pool));

    // Arena vs Pool mismatch refuses reuse.
    assert!(!MmvMemo::can_reuse(Some(producer_arena), producer_pool));
    assert!(!MmvMemo::can_reuse(Some(producer_pool), producer_arena));

    // Distinct Arena slot mismatch refuses reuse.
    let consumer_other_arena = MmvMemo::q8(tid, 1, 256, "mmv", &other_arena_act);
    assert!(!MmvMemo::can_reuse(
        Some(producer_arena),
        consumer_other_arena
    ));

    // `"mmq_nc_lo"` mismatch in `lo` (`qlo`/`slo`) refuses reuse even when `qa`/`dact`/`sact` match.
    let lo_arena = MmvMemo::mmq(
        tid,
        64,
        256,
        "mmq_nc_lo",
        ScratchKey::Arena(0),
        ScratchKey::Arena(1),
        ScratchKey::Arena(2),
        Some((ScratchKey::Arena(3), ScratchKey::Arena(4))),
    );
    let lo_pool = MmvMemo::mmq(
        tid,
        64,
        256,
        "mmq_nc_lo",
        ScratchKey::Arena(0),
        ScratchKey::Arena(1),
        ScratchKey::Arena(2),
        Some((
            ScratchKey::Pool(("mmq_qlo", 64 * 256)),
            ScratchKey::Pool(("mmq_slo", 64 * 8 * 4)),
        )),
    );
    assert!(MmvMemo::can_reuse(Some(lo_arena), lo_arena));
    assert!(!MmvMemo::can_reuse(Some(lo_arena), lo_pool));

    // End-to-end ScratchPool divergence: op 0 is planned in arena, op 1 is unplanned (fallback) so
    // it must re-quantize and update the memo, then op 2 (also unplanned) reuses op 1's fallback.
    let mut planned = HashMap::new();
    planned.insert((0usize, "mmv_qa", 256usize), 0usize);
    planned.insert((0usize, "mmv_dact", 16usize), 1usize);
    planned.insert((0usize, "mmv_sact", 16usize), 2usize);
    let mut pool = ScratchPool::with_arena(
        vec![
            Box::new(DummyBuf(256)),
            Box::new(DummyBuf(16)),
            Box::new(DummyBuf(16)),
        ],
        planned,
    );
    let alloc = |n: usize| -> Result<Box<dyn Buffer>> { Ok(Box::new(DummyBuf(n))) };

    let resolve_q8 = |pool: &mut ScratchPool, op_idx: usize| -> Q8Act {
        pool.set_op(op_idx);
        Q8Act {
            qa: pool.get_or_alloc_with("mmv_qa", 256, alloc).unwrap(),
            dact: pool.get_or_alloc_with("mmv_dact", 16, alloc).unwrap(),
            sact: pool.get_or_alloc_with("mmv_sact", 16, alloc).unwrap(),
        }
    };

    let act0 = resolve_q8(&mut pool, 0);
    let memo0 = MmvMemo::q8(tid, 1, 256, "mmv", &act0);

    let act1 = resolve_q8(&mut pool, 1);
    let memo1 = MmvMemo::q8(tid, 1, 256, "mmv", &act1);
    assert!(
        !MmvMemo::can_reuse(Some(memo0), memo1),
        "unplanned op 1 must not reuse op 0's arena memo"
    );

    let act2 = resolve_q8(&mut pool, 2);
    let memo2 = MmvMemo::q8(tid, 1, 256, "mmv", &act2);
    assert!(
        MmvMemo::can_reuse(Some(memo1), memo2),
        "unplanned op 2 shares op 1's persistent fallback buffers and may reuse"
    );
}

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

fn backend_for_q4k_arena(enabled: bool) -> VulkanBackend {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.replay = false;
    cfg.kernels
        .vulkan
        .tune
        .pin("memory.act_arena", if enabled { "true" } else { "false" });
    cfg.kernels
        .vulkan
        .tune
        .pin("mmv_mw.decode_int8@q4_k", "true");
    cfg.kernels.vulkan.tune.pin("mmv_mw.min_elems", "0");
    cfg.kernels.vulkan.tune.pin("mmv_mw.fuse_quant", "false");
    cfg.kernels.vulkan.tune.pin("gemv.kq_warp", "false");
    cfg.kernels.vulkan.tune.pin("gemv.kq_fma", "false");
    cfg.kernels.vulkan.tune.pin("rmsnorm.fuse_q8", "true");
    VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend")
}

fn patterned_pos(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 17 + salt * 31) % 29) as f32 + 1.0) * 0.05)
        .collect()
}

fn upload_bytes(be_: &VulkanBackend, bytes: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
    let buf = be_.alloc(bytes.len(), usage).expect("alloc");
    be_.upload(buf.as_ref(), bytes).expect("upload");
    buf
}

fn download_u32(be_: &VulkanBackend, buf: &dyn Buffer, n: usize) -> Vec<u32> {
    let mut raw = vec![0u8; n * 4];
    be_.download(buf, &mut raw).expect("download");
    bytemuck::cast_slice(&raw).to_vec()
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

/// A small-m Q4_K `Op::MoeFfn` (`rows = 4`, split and fused gate/up, Q4_K down) has every
/// `moe_sm_*` scratch buffer planned into the activation arena — the six base buffers plus the
/// six int8 Q8 scratch buffers gate/up and down take — so `ScratchPool` serves every request from
/// the arena with `fallback_len() == 0`.
#[test]
fn small_m_q4k_moe_scratch_serves_every_moe_sm_tag_from_the_planned_arena() {
    const ROWS: usize = 4;
    const NE: usize = 256;
    const N_EXPERT: usize = 4;
    const N_USED: usize = 2;
    const NFF: usize = 256;
    let n_slots = ROWS * N_USED;
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let tuning = crate::tuning::Tuning {
        moe_small_m: 8,
        moe_int8_experts: true,
        ..Default::default()
    };
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);

    fn fallback_alloc(n: usize) -> Result<Box<dyn Buffer>> {
        panic!("planned arena must serve every moe_sm_* tag (asked for {n} bytes)")
    }

    for fused in [false, true] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![ROWS * NE], DType::F32));
        let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::F32));
        let down = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], DType::Q4K));
        let (gate, up) = if fused {
            let gu = g.weight(TensorDesc::new(vec![N_EXPERT, 2 * NFF, NE], DType::Q4K));
            (gu, gu)
        } else {
            (
                g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K)),
                g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K)),
            )
        };
        let dst = g.output(TensorDesc::new(vec![ROWS * NE], DType::F32));
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps: gate,
            up_exps: up,
            down_exps: down,
            down_scale: None,
            fused_gate_up: fused,
            dst,
            ne: NE as u32,
            n_expert: N_EXPERT as u32,
            n_used: N_USED as u32,
            n_ff_exp: NFF as u32,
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
        });

        let mut expected = vec![
            ("moe_sm_logits", ROWS * N_EXPERT * 4),
            ("moe_sm_ids", n_slots * 4),
            ("moe_sm_wts", n_slots * 4),
        ];
        if fused {
            expected.push(("moe_sm_gu", n_slots * 2 * NFF * 4));
        } else {
            expected.push(("moe_sm_g", n_slots * NFF * 4));
            expected.push(("moe_sm_u", n_slots * NFF * 4));
        }
        expected.extend([
            ("moe_sm_a", n_slots * NFF * 4),
            ("moe_sm_y", n_slots * NE * 4),
            ("moe_sm_qa", ROWS * NE),
            ("moe_sm_qda", ROWS * (NE / 32) * 2),
            ("moe_sm_qsa", ROWS * (NE / 32) * 2),
            ("moe_sm_dqa", n_slots * NFF),
            ("moe_sm_dda", n_slots * (NFF / 32) * 2),
            ("moe_sm_dsa", n_slots * (NFF / 32) * 2),
        ]);

        let extra_plan = arena_scratch::collect_extra_scratch_with(
            env,
            &g,
            &exl3_linear::Exl3Folds::plan(
                &g,
                env.tuning.exl3_mmv_fuse_had,
                env.vk.fuse_add,
                &HashMap::new(),
            ),
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &std::collections::HashSet::new(),
            false,
            |_| false,
            |_| false,
        );
        assert_eq!(
            extra_plan.extra.len(),
            expected.len(),
            "fused={fused}: unexpected planned scratch set"
        );
        for &(tag, bytes) in &expected {
            let aligned = bytes.max(4).next_multiple_of(4);
            assert!(
                extra_plan.planned.contains_key(&(0, tag, aligned)),
                "fused={fused}: {tag} ({aligned} bytes) was not planned"
            );
        }

        let plan = infr_core::graph::plan_arena_with_scratch(
            &g,
            STORAGE_OFFSET_ALIGN,
            |desc| alloc_scratch_bytes(desc).unwrap().next_multiple_of(4),
            &extra_plan.extra,
        );
        assert_eq!(plan.verify_no_overlaps(), Ok(()));
        assert_eq!(plan.scratch_slots.len(), expected.len());
        let arena_bufs: Vec<Box<dyn Buffer>> = plan
            .scratch_slots
            .iter()
            .map(|s| Box::new(DummyBuf(s.size)) as Box<dyn Buffer>)
            .collect();
        let mut pool = ScratchPool::with_arena(arena_bufs, extra_plan.planned.clone());
        pool.set_op(0);
        for &(tag, bytes) in &expected {
            let key = pool
                .get_or_alloc_with(tag, bytes, fallback_alloc)
                .expect("scratch lookup");
            assert!(
                matches!(key, ScratchKey::Arena(_)),
                "fused={fused}: {tag} ({bytes} bytes) fell back to {key:?}"
            );
        }
        assert_eq!(pool.fallback_len(), 0, "fused={fused}: fallback entries");
        assert_eq!(
            pool.arena_hits(),
            expected.len(),
            "fused={fused}: arena hits must cover every moe_sm_* tag"
        );
    }
}

/// The Q8-consumer memo one of the new `-DQ8` producers plans is the decode consumer's
/// `Q8_TAGS_DECODE` triplet (`mmv_qa`, `mmv_dact`, `mmv_sact`) at the producer's op index.
fn assert_planned_split_q8(plan: &arena_scratch::ExtraScratchPlan, width: usize) {
    let nblk = width / 32;
    for (tag, bytes) in [
        ("mmv_qa", width),
        ("mmv_dact", nblk * 2),
        ("mmv_sact", nblk * 2),
    ] {
        let aligned = bytes.max(4).next_multiple_of(4);
        assert!(
            plan.planned.contains_key(&(0, tag, aligned)),
            "{tag} ({aligned} bytes) was not planned for the producer"
        );
    }
}

#[test]
fn new_q8_producers_plan_their_linear_consumer_memo() {
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let tuning = crate::tuning::Tuning {
        mmv_mw_decode_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        mmv_mw_min_elems: 0,
        rmsnorm_fuse_q8: true,
        rmsnorm_fuse_q8_max_dim: 4096,
        rmsnorm_fuse_q8_wide_min_rows: crate::tuning::DEFAULT_RMSNORM_FUSE_Q8_WIDE_MIN_ROWS,
        ..Default::default()
    };
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);
    let collect = |g: &Graph| {
        arena_scratch::collect_extra_scratch_with(
            env,
            g,
            &exl3_linear::Exl3Folds::plan(
                g,
                env.tuning.exl3_mmv_fuse_had,
                env.vk.fuse_add,
                &HashMap::new(),
            ),
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &std::collections::HashSet::new(),
            false,
            |_| false,
            |_| false,
        )
    };

    // GatedAct Sigmoid and Gelu with strided/interleaved gate reads.
    for act in [Activation::Sigmoid, Activation::Gelu] {
        let mut g = Graph::new();
        let gate = g.input(TensorDesc::new(vec![1, 512], DType::F32));
        let up = g.input(TensorDesc::new(vec![1, 256], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![1, 256], DType::F32));
        let w = g.weight(TensorDesc::new(vec![256, 256], DType::Q4K));
        let out = g.output(TensorDesc::new(vec![1, 256], DType::F32));
        g.push(Op::GatedAct {
            gate,
            up,
            dst,
            rows: 1,
            nff: 256,
            act,
            up_off: 0,
            up_stride: 0,
            gate_stride: 512,
            gate_block_width: 128,
            swiglu_clamp: None,
        });
        g.push(Op::Linear {
            x: dst,
            weight: w,
            dst: out,
            m: 1,
            in_f: 256,
            out_f: 256,
            w_off: 0,
        });
        assert_planned_split_q8(&collect(&g), 256);
    }

    // HeadGate -> Linear.
    {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![1, 256], DType::F32));
        let gate = g.input(TensorDesc::new(vec![1, 4], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![1, 256], DType::F32));
        let w = g.weight(TensorDesc::new(vec![256, 256], DType::Q4K));
        let out = g.output(TensorDesc::new(vec![1, 256], DType::F32));
        g.push(Op::HeadGate {
            x,
            gate,
            dst,
            rows: 1,
            n_head: 4,
            head_dim: 64,
        });
        g.push(Op::Linear {
            x: dst,
            weight: w,
            dst: out,
            m: 1,
            in_f: 256,
            out_f: 256,
            w_off: 0,
        });
        assert_planned_split_q8(&collect(&g), 256);
    }

    // ShortConv -> Linear.
    {
        let mut g = Graph::new();
        let bcx = g.input(TensorDesc::new(vec![1, 768], DType::F32));
        let weight = g.weight(TensorDesc::new(vec![256, 4], DType::F32));
        let state = g.input(TensorDesc::new(vec![3, 256], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![1, 256], DType::F32));
        let w = g.weight(TensorDesc::new(vec![256, 256], DType::Q4K));
        let out = g.output(TensorDesc::new(vec![1, 256], DType::F32));
        g.push(Op::ShortConv {
            bcx,
            weight,
            state,
            dst,
            rows: 1,
            channels: 256,
            kernel: 4,
        });
        g.push(Op::Linear {
            x: dst,
            weight: w,
            dst: out,
            m: 1,
            in_f: 256,
            out_f: 256,
            w_off: 0,
        });
        assert_planned_split_q8(&collect(&g), 256);
    }

    // A ShortConv width that is not a 32-multiple plans no Q8 consumer scratch.
    {
        let mut g = Graph::new();
        let bcx = g.input(TensorDesc::new(vec![1, 3 * 48], DType::F32));
        let weight = g.weight(TensorDesc::new(vec![48, 4], DType::F32));
        let state = g.input(TensorDesc::new(vec![3, 48], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![1, 48], DType::F32));
        let w = g.weight(TensorDesc::new(vec![64, 48], DType::Q4K));
        let out = g.output(TensorDesc::new(vec![1, 64], DType::F32));
        g.push(Op::ShortConv {
            bcx,
            weight,
            state,
            dst,
            rows: 1,
            channels: 48,
            kernel: 4,
        });
        g.push(Op::Linear {
            x: dst,
            weight: w,
            dst: out,
            m: 1,
            in_f: 48,
            out_f: 64,
            w_off: 0,
        });
        let plan = collect(&g);
        assert!(
            !plan
                .planned
                .keys()
                .any(|&(op, tag, _)| op == 0 && tag.starts_with("mmv_")),
            "an unaligned ShortConv width must not plan Q8 scratch"
        );
    }
}

/// A small-m Q4_K `Op::MoeFfn` whose `x` is next read by a `Linear` publishes the quantized
/// `x` through `mmv_memo` into that Linear's `Q8Consumer` scratch: both ops map to one
/// `mmvr_*` triplet spanning op 0 to op 1.
#[test]
fn small_m_q4k_moe_publishes_xb_q8_for_a_following_linear() {
    const NE: usize = 256;
    const NFF: usize = 256;
    const N_EXPERT: usize = 4;
    const N_USED: usize = 2;
    const ROWS: usize = 4;

    let tuning =
        crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", "moe.small_m=8")]);
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let up = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let down = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], DType::Q4K));
    let moe_dst = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let w = g.weight(TensorDesc::new(vec![NE, NE], DType::Q4K));
    let lin_dst = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let out = g.output(TensorDesc::new(vec![ROWS, NE], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        down_scale: None,
        fused_gate_up: false,
        dst: moe_dst,
        ne: NE as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: NFF as u32,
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
    });
    g.push(Op::Linear {
        x,
        weight: w,
        dst: lin_dst,
        m: ROWS as u32,
        in_f: NE as u32,
        out_f: NE as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: moe_dst,
        b: lin_dst,
        dst: out,
        n: (ROWS * NE) as u32,
    });

    let extra_plan = arena_scratch::collect_extra_scratch_with(
        env,
        &g,
        &exl3_linear::Exl3Folds::plan(
            &g,
            env.tuning.exl3_mmv_fuse_had,
            env.vk.fuse_add,
            &HashMap::new(),
        ),
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &std::collections::HashSet::new(),
        false,
        |_| false,
        |_| false,
    );
    let key = |tag, bytes: usize| {
        let aligned = bytes.max(4).next_multiple_of(4);
        extra_plan.planned[&(0, tag, aligned)]
    };
    let slot_qa = key("mmvr_qa", ROWS * NE);
    let slot_dact = key("mmvr_dact", ROWS * (NE / 32) * 2);
    let slot_sact = key("mmvr_sact", ROWS * (NE / 32) * 2);
    let consumer_key = |tag, bytes: usize| {
        let aligned = bytes.max(4).next_multiple_of(4);
        extra_plan.planned[&(1, tag, aligned)]
    };
    assert_eq!(consumer_key("mmvr_qa", ROWS * NE), slot_qa);
    assert_eq!(consumer_key("mmvr_dact", ROWS * (NE / 32) * 2), slot_dact);
    assert_eq!(consumer_key("mmvr_sact", ROWS * (NE / 32) * 2), slot_sact);
    for slot in [slot_qa, slot_dact, slot_sact] {
        let e = &extra_plan.extra[slot];
        assert_eq!(e.first_op, 0);
        assert_eq!(e.last_op, 1, "the memo must span into the following Linear");
    }
}

/// A `Linear(x)` before a small-m Q4_K `MoeFfn(x)` has already quantized `x` into the `mmvr_*`
/// consumer scratch: the planner extends that same triplet through the MoeFfn (which reuses it
/// instead of re-quantizing `xb`) and into a following `Linear(x)`.
#[test]
fn small_m_q4k_moe_reuses_a_preceding_linears_xb_q8_memo() {
    const NE: usize = 256;
    const NFF: usize = 256;
    const N_EXPERT: usize = 4;
    const N_USED: usize = 2;
    const ROWS: usize = 4;

    let tuning =
        crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", "moe.small_m=8")]);
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let w0 = g.weight(TensorDesc::new(vec![NE, NE], DType::Q4K));
    let q = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let up = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let down = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], DType::Q4K));
    let moe_dst = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let w1 = g.weight(TensorDesc::new(vec![NE, NE], DType::Q4K));
    let lin_dst = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let comb = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let out = g.output(TensorDesc::new(vec![ROWS, NE], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w0,
        dst: q,
        m: ROWS as u32,
        in_f: NE as u32,
        out_f: NE as u32,
        w_off: 0,
    });
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        down_scale: None,
        fused_gate_up: false,
        dst: moe_dst,
        ne: NE as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: NFF as u32,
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
    });
    g.push(Op::Linear {
        x,
        weight: w1,
        dst: lin_dst,
        m: ROWS as u32,
        in_f: NE as u32,
        out_f: NE as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: moe_dst,
        b: lin_dst,
        dst: comb,
        n: (ROWS * NE) as u32,
    });
    g.push(Op::Add {
        a: comb,
        b: q,
        dst: out,
        n: (ROWS * NE) as u32,
    });

    let extra_plan = arena_scratch::collect_extra_scratch_with(
        env,
        &g,
        &exl3_linear::Exl3Folds::plan(
            &g,
            env.tuning.exl3_mmv_fuse_had,
            env.vk.fuse_add,
            &HashMap::new(),
        ),
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &std::collections::HashSet::new(),
        false,
        |_| false,
        |_| false,
    );
    let size = |tag: &str| match tag {
        "mmvr_qa" => ROWS * NE,
        _ => ROWS * (NE / 32) * 2,
    };
    for tag in ["mmvr_qa", "mmvr_dact", "mmvr_sact"] {
        let aligned = size(tag).max(4).next_multiple_of(4);
        let slot = extra_plan.planned[&(0, tag, aligned)];
        for op in [1usize, 2] {
            assert_eq!(
                extra_plan.planned[&(op, tag, aligned)],
                slot,
                "{tag} at op {op} must reuse the op 0 slot"
            );
        }
        let e = &extra_plan.extra[slot];
        assert_eq!(e.first_op, 0);
        assert_eq!(e.last_op, 2, "{tag} must span op 0 through op 2");
    }
}

/// A prefill `Linear(m > 1) + Add` fusion must plan its `ExtraScratch` (here the `mmvr` Q8
/// triple for the multi-row int8 GEMV) into the activation arena even though the Add is fused:
/// only the decode-only (`m == 1`) fused-add route skips arena scratch planning.
#[test]
fn prefill_fused_add_linear_plans_arena_scratch() {
    const M: usize = 4;
    const DIM: usize = 256;
    const OUT_F: usize = 256;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![M, DIM], DType::F32));
    let w = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
    let dst = g.internal(TensorDesc::new(vec![M, OUT_F], DType::F32));
    let res = g.input(TensorDesc::new(vec![M, OUT_F], DType::F32));
    let out = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: M as u32,
        in_f: DIM as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: res,
        b: dst,
        dst: out,
        n: (M * OUT_F) as u32,
    });
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let tuning = crate::tuning::Tuning {
        mmv_mrow_enabled: true,
        mmv_mrow_prefill_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        mmv_mrow_min_m: 2,
        mmv_mrow_max_m: 16,
        mmv_mrow_narrow_max_m: 4,
        mmv_mrow_max_out_f: 65536,
        mmv_mrow_wide_out_f_max: 65536,
        mmv_mrow_m16_wide_out_f_max: 65536,
        ..Default::default()
    };
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);
    let fused_add = HashMap::from([(0usize, (res, out))]);
    let skip_op = std::collections::HashSet::from([1usize]);
    let extra_plan = arena_scratch::collect_extra_scratch_with(
        env,
        &g,
        &exl3_linear::Exl3Folds::plan(
            &g,
            env.tuning.exl3_mmv_fuse_had,
            env.vk.fuse_add,
            &HashMap::new(),
        ),
        &fused_add,
        &HashMap::new(),
        &HashMap::new(),
        &skip_op,
        false,
        |_| false,
        |_| false,
    );
    let nblk = DIM / 32;
    let expected = [
        ("mmvr_qa", M * DIM),
        ("mmvr_dact", M * nblk * 2),
        ("mmvr_sact", M * nblk * 2),
    ];
    assert_eq!(
        extra_plan.extra.len(),
        expected.len(),
        "prefill fused Linear+Add must plan its Q8 scratch into the arena"
    );
    for &(tag, bytes) in &expected {
        let aligned = bytes.max(4).next_multiple_of(4);
        assert!(
            extra_plan.planned.contains_key(&(0, tag, aligned)),
            "missing planned prefill scratch {tag}"
        );
    }
    assert!(
        !extra_plan
            .planned
            .keys()
            .any(|&(_, tag, _)| matches!(tag, "mmv_qa" | "mmv_dact" | "mmv_sact")),
        "m > 1 fused Linear+Add must not plan decode-only mmv scratch"
    );
    let arena = infr_core::graph::plan_arena_with_scratch(
        &g,
        STORAGE_OFFSET_ALIGN,
        |desc| alloc_scratch_bytes(desc).unwrap().next_multiple_of(4),
        &extra_plan.extra,
    );
    assert_eq!(arena.verify_no_overlaps(), Ok(()));
    assert_eq!(arena.scratch_slots.len(), expected.len());
}

/// A prefill `Linear → Add` fusion is dropped when its fused dispatch would read `x` and write
/// the Add dst into overlapping arena bytes, or when the residual needs zero-fill at the Add;
/// otherwise it stays. The unfused pair writes the same bytes in the same order.
#[test]
fn unfuse_arena_aliasing_adds_drops_overlapping_and_zero_fill_folds() {
    use infr_core::fusion::{FusionCfg, LinearAddCfg, plan_fusions};
    use infr_core::graph::{ArenaPlan, ArenaSlot};
    let mut g = Graph::new();
    let x = g.internal(TensorDesc::new(vec![4, 8], DType::F32));
    let w = g.weight(TensorDesc::new(vec![6, 8], DType::Q4K));
    let dst = g.internal(TensorDesc::new(vec![4, 6], DType::F32));
    let res = g.internal(TensorDesc::new(vec![4, 6], DType::F32));
    let out = g.output(TensorDesc::new(vec![4, 6], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: 4,
        in_f: 8,
        out_f: 6,
        w_off: 0,
    });
    g.push(Op::Add {
        a: res,
        b: dst,
        dst: out,
        n: 24,
    });
    let cfg = FusionCfg {
        linear_add: Some(LinearAddCfg {
            weight_ok: &|_| true,
            enabled: true,
            allow_prefill: true,
        }),
        kv_write: None,
        add_rms_norm: false,
        moe_add: false,
        shared_expert_add: false,
        rmsnorm_act_quant: false,
        mla_indexer: infr_core::fusion::MlaIndexerFolds::default(),
    };
    let slot = |tid, offset, first_op, needs_zero_fill| ArenaSlot {
        tid,
        offset,
        size: 192,
        first_op,
        last_op: 1,
        needs_zero_fill,
    };
    let plan_with = |slots: [ArenaSlot; 3]| {
        let mut arena = ArenaPlan {
            total_bytes: 512,
            alignment: STORAGE_OFFSET_ALIGN,
            slots: slots.to_vec(),
            scratch_slots: Vec::new(),
        };
        arena.slots.sort_by_key(|s| s.tid.0);
        let mut plan = plan_fusions(&g, &cfg);
        assert!(plan.linear_add.contains_key(&0), "prefill pair not planned");
        unfuse_arena_aliasing_adds(&mut plan, &g, &arena);
        plan
    };
    // x and dst share arena bytes: the fused Linear would write dst before reading x.
    let overlap = plan_with([
        slot(x, 0, 0, false),
        slot(out, 0, 0, false),
        slot(res, 256, 0, false),
    ]);
    assert!(overlap.linear_add.is_empty());
    assert!(!overlap.skip.contains(&1));
    // dst and residual do not overlap, but the residual needs zero-fill at op 1 (the Add).
    let zf = plan_with([
        slot(x, 0, 0, false),
        slot(out, 256, 0, false),
        slot(res, 448, 1, true),
    ]);
    assert!(zf.linear_add.is_empty());
    assert!(!zf.skip.contains(&1));
    // Disjoint slots with no zero-fill keep the fused pair.
    let kept = plan_with([
        slot(x, 0, 0, false),
        slot(out, 256, 0, false),
        slot(res, 448, 1, false),
    ]);
    assert!(kept.linear_add.contains_key(&0));
    assert!(kept.skip.contains(&1));
}

/// `unfuse_arena_aliasing_adds` drops a fused `LightningIndexer → TopkMask` when the mask slot
/// overlaps an indexer input or needs zero-fill at the absorbed `TopkMask` op, and keeps a
/// disjoint, no-zero-fill ones.
#[test]
fn unfuse_arena_aliasing_drops_indexer_mask_folds() {
    use infr_core::fusion::{FusionCfg, MlaIndexerFolds, plan_fusions};
    use infr_core::graph::{ArenaPlan, ArenaSlot};
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![2 * 2 * 8], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![8 * 8], DType::F16));
    let weights = g.input(TensorDesc::new(vec![2 * 2], DType::F32));
    let topk = g.internal(TensorDesc::new(vec![2 * 3], DType::I32));
    let mask = g.internal(TensorDesc::new(vec![2 * 6], DType::F32));
    g.push(Op::LightningIndexer {
        q,
        k_cache,
        weights,
        dst: topk,
        rows: 2,
        kv_len: 6,
        n_head: 2,
        head_dim: 8,
        top_k: 3,
        scale: 0.5,
        pos: 4,
        block_ratio: 1,
    });
    g.push(Op::TopkMask {
        idx: topk,
        dst: mask,
        rows: 2,
        kv_len: 6,
        top_k: 3,
    });
    let cfg = FusionCfg {
        linear_add: None,
        kv_write: None,
        add_rms_norm: false,
        moe_add: false,
        shared_expert_add: false,
        rmsnorm_act_quant: false,
        mla_indexer: MlaIndexerFolds {
            indexer_mask: true,
            ..Default::default()
        },
    };
    let slot = |tid, offset, first_op, needs_zero_fill| ArenaSlot {
        tid,
        offset,
        size: 64,
        first_op,
        last_op: 1,
        needs_zero_fill,
    };
    let plan_with = |slots: [ArenaSlot; 4]| {
        let mut arena = ArenaPlan {
            total_bytes: 1024,
            alignment: STORAGE_OFFSET_ALIGN,
            slots: slots.to_vec(),
            scratch_slots: Vec::new(),
        };
        arena.slots.sort_by_key(|s| s.tid.0);
        let mut plan = plan_fusions(&g, &cfg);
        assert!(
            plan.indexer_mask.contains_key(&0),
            "indexer mask pair not planned"
        );
        unfuse_arena_aliasing_adds(&mut plan, &g, &arena);
        plan
    };
    // The mask slot shares bytes with `q`, which the LightningIndexer reads.
    let overlap = plan_with([
        slot(q, 0, 0, false),
        slot(weights, 256, 0, false),
        slot(topk, 512, 0, false),
        slot(mask, 0, 1, false),
    ]);
    assert!(overlap.indexer_mask.is_empty());
    assert!(!overlap.skip.contains(&1));
    // The mask slot needs zero-fill at op 1, the absorbed TopkMask.
    let zf = plan_with([
        slot(q, 0, 0, false),
        slot(weights, 256, 0, false),
        slot(topk, 512, 0, false),
        slot(mask, 768, 1, true),
    ]);
    assert!(zf.indexer_mask.is_empty());
    assert!(!zf.skip.contains(&1));
    // Disjoint slots and no zero-fill keep the fused pair.
    let kept = plan_with([
        slot(q, 0, 0, false),
        slot(weights, 256, 0, false),
        slot(topk, 512, 0, false),
        slot(mask, 768, 1, false),
    ]);
    assert!(kept.indexer_mask.contains_key(&0));
    assert!(kept.skip.contains(&1));
}

/// The arena runtime's zero-fill cursor reports each `needs_zero_fill` slot once in `first_op`
/// order, and reports nothing when no slot needs zero fill.
#[test]
fn zero_fill_due_handles_empty_pending_and_multi_slot_first_op_order() {
    use infr_core::graph::{ArenaPlan, ArenaSlot};
    let plan = |slots: Vec<ArenaSlot>| ArenaPlan {
        total_bytes: 64,
        alignment: STORAGE_OFFSET_ALIGN,
        slots,
        scratch_slots: Vec::new(),
    };
    let slot = |tid: u32, first_op: usize, needs_zero_fill: bool| ArenaSlot {
        tid: TensorId(tid),
        offset: tid as usize * 16,
        size: 16,
        first_op,
        last_op: first_op + 1,
        needs_zero_fill,
    };

    // Empty pending set: no query reports a slot, whatever the op index.
    let mut rt = ArenaRuntime::new(plan(vec![slot(0, 3, false)]));
    let mut due = Vec::new();
    for op_idx in 0..=4 {
        rt.drain_zero_fill_due(op_idx, |s| due.push((op_idx, s.tid)));
    }
    assert!(
        due.is_empty(),
        "a slot without needs_zero_fill was reported"
    );

    // Multiple zero-fill slots, out of slot order: each drains once at the first op index reaching
    // its `first_op`, in `first_op` order.
    let mut rt = ArenaRuntime::new(plan(vec![
        slot(0, 5, true),
        slot(1, 1, false),
        slot(2, 2, true),
        slot(3, 0, true),
    ]));
    let mut due = Vec::new();
    for op_idx in 0..=5 {
        rt.drain_zero_fill_due(op_idx, |s| due.push((op_idx, s.tid)));
    }
    assert_eq!(
        due,
        vec![(0, TensorId(3)), (2, TensorId(2)), (5, TensorId(0))],
        "zero-fill slots must drain by first_op, once each"
    );
    // The cursor has advanced past every slot: another query reports nothing.
    rt.drain_zero_fill_due(5, |s| due.push((5, s.tid)));
    assert_eq!(due.len(), 3);
}

/// `unfuse_arena_aliasing_adds` drops a fused `LightningIndexer → TopkMask` when the mask bytes
/// overlap an arena scratch slot live at the indexer's op, and keeps it when the slot is dead or
/// disjoint.
#[test]
fn unfuse_arena_aliasing_drops_indexer_mask_over_live_scratch() {
    use infr_core::fusion::{FusionCfg, MlaIndexerFolds, plan_fusions};
    use infr_core::graph::{ArenaPlan, ArenaSlot, ExtraScratchSlot};
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![4 * 8], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![8 * 8], DType::F16));
    let weights = g.input(TensorDesc::new(vec![4], DType::F32));
    let topk = g.internal(TensorDesc::new(vec![6], DType::I32));
    let mask = g.internal(TensorDesc::new(vec![12], DType::F32));
    g.push(Op::LightningIndexer {
        q,
        k_cache,
        weights,
        dst: topk,
        rows: 2,
        kv_len: 6,
        n_head: 2,
        head_dim: 8,
        top_k: 3,
        scale: 0.5,
        pos: 4,
        block_ratio: 1,
    });
    g.push(Op::TopkMask {
        idx: topk,
        dst: mask,
        rows: 2,
        kv_len: 6,
        top_k: 3,
    });
    let cfg = FusionCfg {
        linear_add: None,
        kv_write: None,
        add_rms_norm: false,
        moe_add: false,
        shared_expert_add: false,
        rmsnorm_act_quant: false,
        mla_indexer: MlaIndexerFolds {
            indexer_mask: true,
            ..Default::default()
        },
    };
    let slot = |tid, offset, first_op| ArenaSlot {
        tid,
        offset,
        size: 64,
        first_op,
        last_op: 1,
        needs_zero_fill: false,
    };
    let plan_with = |scratch: Vec<ExtraScratchSlot>| {
        let mut arena = ArenaPlan {
            total_bytes: 1024,
            alignment: STORAGE_OFFSET_ALIGN,
            slots: vec![
                slot(q, 0, 0),
                slot(weights, 256, 0),
                slot(topk, 512, 0),
                slot(mask, 768, 1),
            ],
            scratch_slots: scratch,
        };
        arena.slots.sort_by_key(|s| s.tid.0);
        let mut plan = plan_fusions(&g, &cfg);
        assert!(
            plan.indexer_mask.contains_key(&0),
            "indexer mask pair not planned"
        );
        unfuse_arena_aliasing_adds(&mut plan, &g, &arena);
        plan
    };
    let scratch = |offset, first_op, last_op| ExtraScratchSlot {
        id: 0,
        offset,
        size: 64,
        first_op,
        last_op,
    };
    let live_overlap = plan_with(vec![scratch(768, 0, 1)]);
    assert!(live_overlap.indexer_mask.is_empty());
    assert!(!live_overlap.skip.contains(&1));
    let dead_overlap = plan_with(vec![scratch(768, 2, 2)]);
    assert!(dead_overlap.indexer_mask.contains_key(&0));
    let disjoint = plan_with(vec![scratch(896, 0, 1)]);
    assert!(disjoint.indexer_mask.contains_key(&0));
}

/// A fused indexer mask stretches the `lidx_scores` arena scratch through the absorbed `TopkMask`
/// op so the arena keeps the mask slot disjoint from it.
#[test]
fn fused_indexer_mask_stretches_lidx_scratch_through_the_absorbed_topk_mask() {
    use infr_core::fusion::{FusionCfg, MlaIndexerFolds, plan_fusions};
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![2 * 2 * 8], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![8 * 8], DType::F16));
    let weights = g.input(TensorDesc::new(vec![2 * 2], DType::F32));
    let topk = g.internal(TensorDesc::new(vec![2 * 3], DType::I32));
    let mask = g.internal(TensorDesc::new(vec![2 * 6], DType::F32));
    g.push(Op::LightningIndexer {
        q,
        k_cache,
        weights,
        dst: topk,
        rows: 2,
        kv_len: 6,
        n_head: 2,
        head_dim: 8,
        top_k: 3,
        scale: 0.5,
        pos: 4,
        block_ratio: 1,
    });
    g.push(Op::TopkMask {
        idx: topk,
        dst: mask,
        rows: 2,
        kv_len: 6,
        top_k: 3,
    });
    let cfg = crate::test_config();
    let tuning = crate::tuning::Tuning::default();
    let caps = nc_caps(true);
    let env = arena_scratch::ArenaScratchEnv {
        caps: &caps,
        vk: &cfg.kernels.vulkan,
        kv_inline_decode: false,
        tuning: &tuning,
        max_shared: 65536,
        max_x: 65535,
        i8_coopmat_ready: false,
        i8cm_kq_ready: false,
        rmsnorm_q8_ok: true,
        rmsnorm_wide_q8_ok: true,
        rmsnorm_gate_q8_ok: true,
        add_rmsnorm_q8_ok: true,
        add_rmsnorm_wide_q8_ok: true,
        hadamard_q8_ok: true,
        hadamard_narrow_q8_ok: true,
        hadamard_s512_q8_ok: true,
        hadamard_s1024_q8_ok: true,
    };
    let fusion = plan_fusions(
        &g,
        &FusionCfg {
            linear_add: None,
            kv_write: None,
            add_rms_norm: false,
            moe_add: false,
            shared_expert_add: false,
            rmsnorm_act_quant: false,
            mla_indexer: MlaIndexerFolds {
                indexer_mask: true,
                ..Default::default()
            },
        },
    );
    assert!(fusion.indexer_mask.contains_key(&0));
    let exl3 = exl3_linear::Exl3Folds::plan(
        &g,
        env.tuning.exl3_mmv_fuse_had,
        env.vk.fuse_add,
        &HashMap::new(),
    );
    let fused = arena_scratch::collect_extra_scratch_with(
        env,
        &g,
        &exl3,
        &HashMap::new(),
        &HashMap::new(),
        &fusion.indexer_mask,
        &fusion.skip,
        false,
        |_| false,
        |_| false,
    );
    assert_eq!(fused.extra.len(), 1);
    assert_eq!((fused.extra[0].first_op, fused.extra[0].last_op), (0, 1));
    let unfused = arena_scratch::collect_extra_scratch_with(
        env,
        &g,
        &exl3,
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &std::collections::HashSet::new(),
        false,
        |_| false,
        |_| false,
    );
    assert_eq!(unfused.extra.len(), 1);
    assert_eq!(
        (unfused.extra[0].first_op, unfused.extra[0].last_op),
        (0, 0)
    );
}

/// The MTP head's FFN block (`resid + sub -> layer_out`): its down `Linear` absorbs the residual
/// `Add`, so it writes `layer_out` one op before the arena books it from, while its own scratch
/// ends with it. The two must not share bytes.
#[test]
fn a_fused_linear_add_keeps_its_scratch_off_the_adds_output() {
    use infr_core::fusion::{FusionCfg, LinearAddCfg, MlaIndexerFolds, plan_fusions};
    const NE: usize = 256;
    const NFF: usize = 1024;

    // `ReluSquared` never quantizes for its consumer, so the down `Linear` books its own scratch
    // at the fused dispatch. After a `Silu` the `GatedAct` books that scratch over its own op and
    // the `Linear`, which stops short of the `Add` too, but first fit happens to place it off the
    // `Add`'s output, so such an arm cannot show the overlap.
    for (rows, coopmat) in [(1, false), (512, false), (512, true)] {
        let activation = Activation::ReluSquared;
        let mut g = Graph::new();
        let act = |g: &mut Graph, n| g.internal(TensorDesc::new(vec![rows, n], DType::F32));
        let resid = act(&mut g, NE);
        let hn = act(&mut g, NE);
        let gate = act(&mut g, NFF);
        let up = act(&mut g, NFF);
        let actbuf = act(&mut g, NFF);
        let sub = act(&mut g, NE);
        let layer_out = act(&mut g, NE);
        let input = g.input(TensorDesc::new(vec![rows, NE], DType::F32));
        let out = g.output(TensorDesc::new(vec![rows, NE], DType::F32));
        let w_norm = g.weight(TensorDesc::new(vec![NE], DType::F32));
        let w_gate = g.weight(TensorDesc::new(vec![NFF, NE], DType::Q4K));
        let w_up = g.weight(TensorDesc::new(vec![NFF, NE], DType::Q4K));
        let w_down = g.weight(TensorDesc::new(vec![NE, NFF], DType::Q4K));
        let (rows_u, ne, nff) = (rows as u32, NE as u32, NFF as u32);
        let norm = |x, dst| Op::RmsNorm {
            x,
            weight: w_norm,
            dst,
            rows: rows_u,
            dim: ne,
            eps: 1e-5,
        };
        let linear = |x, weight, dst, in_f, out_f| Op::Linear {
            x,
            weight,
            dst,
            m: rows_u,
            in_f,
            out_f,
            w_off: 0,
        };
        g.push(Op::Add {
            a: input,
            b: input,
            dst: resid,
            n: rows_u * ne,
        });
        g.push(norm(resid, hn));
        g.push(linear(hn, w_gate, gate, ne, nff));
        g.push(linear(hn, w_up, up, ne, nff));
        g.push(Op::GatedAct {
            gate,
            up,
            dst: actbuf,
            rows: rows_u,
            nff,
            act: activation,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        g.push(linear(actbuf, w_down, sub, nff, ne));
        g.push(Op::Add {
            a: resid,
            b: sub,
            dst: layer_out,
            n: rows_u * ne,
        });
        g.push(norm(layer_out, out));

        let fusion = plan_fusions(
            &g,
            &FusionCfg {
                linear_add: Some(LinearAddCfg {
                    weight_ok: &|_| true,
                    enabled: true,
                    allow_prefill: true,
                }),
                kv_write: None,
                add_rms_norm: false,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: MlaIndexerFolds::default(),
            },
        );
        assert_eq!(fusion.linear_add.get(&5), Some(&(resid, layer_out)));

        let mut caps = nc_caps(true);
        caps.coopmat_f16 = coopmat.then_some((16, 16, 16));
        let cfg = crate::test_config();
        let tuning = crate::tuning::Tuning {
            mmv_mw_decode_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
            mmv_mw_min_elems: 0,
            mmv_mrow_enabled: false,
            gemm_mmq: true,
            // Quantized weights reach the warp GEMM, and its `lin_a16`, only with this on.
            gemm_quant_coopmat: coopmat,
            rmsnorm_fuse_q8: true,
            rmsnorm_fuse_q8_max_dim: 4096,
            rmsnorm_fuse_q8_wide_min_rows: crate::tuning::DEFAULT_RMSNORM_FUSE_Q8_WIDE_MIN_ROWS,
            ..Default::default()
        };
        let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);
        let extra = arena_scratch::collect_extra_scratch_with(
            env,
            &g,
            &exl3_linear::Exl3Folds::plan(
                &g,
                env.tuning.exl3_mmv_fuse_had,
                env.vk.fuse_add,
                &HashMap::new(),
            ),
            &fusion.linear_add,
            &HashMap::new(),
            &HashMap::new(),
            &fusion.skip,
            false,
            |_| false,
            |_| false,
        );
        assert_eq!(
            coopmat,
            extra.planned.keys().any(|k| k.0 == 5 && k.1 == "lin_a16"),
        );
        let extra = extra.extra;
        let arena = infr_core::graph::plan_arena_with_scratch(
            &g,
            STORAGE_OFFSET_ALIGN,
            |desc| alloc_scratch_bytes(desc).unwrap().next_multiple_of(4),
            &extra,
        );
        assert!(
            arena
                .scratch_slots
                .iter()
                .any(|s| s.first_op <= 5 && s.last_op >= 5),
            "rows {rows} coopmat {coopmat}: no scratch is live at the fused dispatch, so nothing is checked"
        );
        assert_eq!(arena.verify_no_overlaps(), Ok(()));
        assert_eq!(
            arena.verify_absorbed_writes(&g, &fusion.skip),
            Ok(()),
            "rows {rows} coopmat {coopmat}"
        );
    }
}

/// The planner holds a fused `Add` + `RmsNorm` to the same width limit as a lone norm: a row past
/// `rmsnorm.fuse_q8_max_dim` is quantized from `rmsnorm.fuse_q8_wide_min_rows` rows on.
#[test]
fn a_wide_add_rms_norm_plans_q8_from_the_row_limit() {
    const DIM: usize = 2048;
    const OUT_F: usize = 256;

    let tuning = crate::tuning::Tuning {
        mmv_mw_decode_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        mmv_mw_min_elems: 0,
        mmv_mrow_enabled: true,
        mmv_mrow_prefill_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        mmv_mrow_min_m: 2,
        mmv_mrow_narrow_max_m: 8,
        mmv_mrow_max_m: 16,
        mmv_mrow_max_out_f: 65536,
        mmv_mrow_wide_out_f_max: 65536,
        mmv_mrow_m16_wide_out_f_max: 65536,
        rmsnorm_wide: true,
        rmsnorm_fuse_q8: true,
        rmsnorm_fuse_q8_max_dim: 1024,
        rmsnorm_fuse_q8_wide_min_rows: 4,
        ..Default::default()
    };
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);
    for (rows, planned) in [(2usize, false), (4, true)] {
        let mut g = Graph::new();
        let a = g.internal(TensorDesc::new(vec![rows, DIM], DType::F32));
        let b = g.internal(TensorDesc::new(vec![rows, DIM], DType::F32));
        let residual = g.internal(TensorDesc::new(vec![rows, DIM], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![rows, DIM], DType::F32));
        let w = g.weight(TensorDesc::new(vec![DIM], DType::F32));
        let wq = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
        let out = g.output(TensorDesc::new(vec![rows, OUT_F], DType::F32));
        g.push(Op::Add {
            a,
            b,
            dst: residual,
            n: (rows * DIM) as u32,
        });
        g.push(Op::RmsNorm {
            x: residual,
            weight: w,
            dst,
            rows: rows as u32,
            dim: DIM as u32,
            eps: 1e-6,
        });
        g.push(Op::Linear {
            x: dst,
            weight: wq,
            dst: out,
            m: rows as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        let fused = HashMap::from([(0usize, 1usize)]);
        let skip = std::collections::HashSet::from([1usize]);
        let plan = arena_scratch::collect_extra_scratch_with(
            env,
            &g,
            &exl3_linear::Exl3Folds::plan(
                &g,
                env.tuning.exl3_mmv_fuse_had,
                env.vk.fuse_add,
                &fused,
            ),
            &HashMap::new(),
            &fused,
            &HashMap::new(),
            &skip,
            false,
            |_| false,
            |_| false,
        );
        let at_add = plan
            .planned
            .keys()
            .any(|&(op, tag, _)| op == 0 && tag.starts_with("mmv"));
        assert_eq!(at_add, planned, "rows {rows}");
    }
}

/// A norm row wider than `rmsnorm.fuse_q8_max_dim` is quantized in the norm's own dispatch from
/// `rmsnorm.fuse_q8_wide_min_rows` rows on, and the planned arena holds its scratch either way.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_wide_multi_row_norm_fuses_q8_from_the_row_limit() {
    let _reset = ResetArenaHooks;
    const DIM: usize = 2048;
    const OUT_F: usize = 256;

    let mut cfg = crate::test_config();
    cfg.kernels
        .vulkan
        .tune
        .pin("rmsnorm.fuse_q8_wide_min_rows", "4");
    let be_ = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend");
    let wq_bytes = quant_blocks::q4k(&patterned_pos(OUT_F * DIM, 41));

    for (m, fused) in [(2usize, false), (4, true)] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![m, DIM], DType::F32));
        let w_norm = g.weight(TensorDesc::new(vec![DIM], DType::F32));
        let w_q = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
        let norm = g.internal(TensorDesc::new(vec![m, DIM], DType::F32));
        let out = g.output(TensorDesc::new(vec![m, OUT_F], DType::F32));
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
            dst: out,
            m: m as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });

        let plan = be_.compile(&g).expect("compile");
        let bx = upload_f32(&be_, &patterned(m * DIM, 51), BufferUsage::Activations);
        let bwn = upload_f32(&be_, &patterned(DIM, 53), BufferUsage::Weights);
        let bwq = upload_bytes(&be_, &wq_bytes, BufferUsage::Weights);
        let bout = be_
            .alloc(m * OUT_F * 4, BufferUsage::Activations)
            .expect("alloc out");
        let mut b = Bindings::new();
        b.bind(x, bx.as_ref());
        b.bind(w_norm, bwn.as_ref());
        b.bind(w_q, bwq.as_ref());
        b.bind(out, bout.as_ref());
        TEST_ACT_ARENA_LAST_SCRATCH_STATS.with(|c| c.set(None));
        let ((), grids) = crate::recorder::capture_test_grids(|| {
            be_.execute(plan.as_ref(), &b).expect("execute");
        });
        let kernels: Vec<&str> = grids.iter().map(|&(name, _)| name).collect();
        assert_eq!(kernels.contains(&"rmsnorm_q8"), fused, "m={m}: {kernels:?}");
        assert_eq!(kernels.contains(&"quant_q8"), !fused, "m={m}: {kernels:?}");
        let (hits, fallback) = TEST_ACT_ARENA_LAST_SCRATCH_STATS
            .with(std::cell::Cell::get)
            .expect("scratch stats recorded");
        assert!(hits > 0, "m={m}: no scratch served from the arena");
        assert_eq!(fallback, 0, "m={m}: the planner and the lowering disagree");
    }
}
