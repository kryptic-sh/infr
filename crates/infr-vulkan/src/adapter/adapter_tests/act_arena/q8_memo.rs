//! Q8 producer and consumer scratch keys, memo reuse and mismatch, and wide-norm Q8 row-limit planning.

use super::*;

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
        rmsnorm_fuse_q8_max_rows: usize::MAX,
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
            rmsnorm_fuse_q8_max_rows: usize::MAX,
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
            rmsnorm_fuse_q8_max_rows: usize::MAX,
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
    //    `gemm_mmq_lo` active fuses `RmsNorm` into 5-buffer `"mmq_nc_lo"` (`rmsnorm_q8_lo`),
    //    while a producer without a `_q8_lo` build (`HeadGate`) stays unfused.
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
            rmsnorm_fuse_q8_max_rows: usize::MAX,
            gemm_mmq: true,
            gemm_mmq_fallback: true,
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

        // Two-code gemm_mmq_lo active -> RmsNorm fuses into 5-buffer `"mmq_nc_lo"` scratch
        // shared by op 0 (`rmsnorm_q8_lo`) and op 1 (`nc_prefill_gemm`).
        let tuning_lo = crate::tuning::Tuning {
            rmsnorm_fuse_q8: true,
            rmsnorm_fuse_q8_max_rows: usize::MAX,
            gemm_mmq: true,
            gemm_mmq_fallback: true,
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
        assert_eq!(
            plan_lo.extra.len(),
            5,
            "fused rmsnorm_q8_lo and consumer share 5-buffer mmq_nc_lo scratch"
        );
        for e in &plan_lo.extra {
            assert_eq!((e.first_op, e.last_op), (0, 1));
        }

        // A producer without a `_q8_lo` build (`HeadGate`) stays unfused under `gemm.mmq_lo`.
        let mut g_unfused = Graph::new();
        let gx = g_unfused.input(TensorDesc::new(vec![M, DIM], DType::F32));
        let ggate = g_unfused.input(TensorDesc::new(vec![M, DIM / 64], DType::F32));
        let gw = g_unfused.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
        let gdst = g_unfused.internal(TensorDesc::new(vec![M, DIM], DType::F32));
        let gout = g_unfused.output(TensorDesc::new(vec![M, OUT_F], DType::F32));
        g_unfused.push(Op::HeadGate {
            x: gx,
            gate: ggate,
            dst: gdst,
            rows: M as u32,
            n_head: (DIM / 64) as u32,
            head_dim: 64,
        });
        g_unfused.push(Op::Linear {
            x: gdst,
            weight: gw,
            dst: gout,
            m: M as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        let plan_unfused = arena_scratch::collect_extra_scratch_with(
            env_lo,
            &g_unfused,
            &exl3_linear::Exl3Folds::plan(
                &g_unfused,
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
            plan_unfused
                .planned
                .keys()
                .all(|&(op_idx, _, _)| op_idx != 0),
            "non-_q8_lo producer op 0 must not fuse when consumer runs two-code gemm.mmq_lo"
        );
        assert_eq!(plan_unfused.extra.len(), 5);
        for e in &plan_unfused.extra {
            assert_eq!((e.first_op, e.last_op), (1, 1));
        }
    }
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
        rmsnorm_fuse_q8_max_rows: usize::MAX,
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

/// Two untiled Q8_0 `Linear`s on one activation (Qwen3.5's `ssm_alpha` and `ssm_beta`) quantize it
/// once, in the norm before them where there is one, on one code and on two; and the scratch the
/// planner set aside is the scratch the lowering asks for. A mismatch of tags or sizes between the
/// plan, the norm's fusion and the route would leave the output right and only cost a second
/// quantizer pass or memory outside the arena, so no output test shows it.
#[test]
#[ignore = "requires a Vulkan GPU with an accelerated int8 dot"]
fn untiled_linears_on_one_activation_share_its_codes() {
    let _reset = ResetArenaHooks;
    const DIM: usize = 1024;
    const OUT_F: usize = 16;
    const M: usize = 33;
    let wq_bytes = quant_blocks::q8_0(&patterned(OUT_F * DIM, 41));

    for (lo, with_norm) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut cfg = crate::test_config();
        let tune = &mut cfg.kernels.vulkan.tune;
        tune.pin("mmv_mrow.min_elems", "0");
        tune.pin("mmv_mrow.min_m", "2");
        tune.pin("mmv_mrow.max_m", "16");
        tune.pin("gemm.kq_fma", "false");
        tune.pin("mmv_mrow.untiled_int8", "true");
        tune.pin("gemm.mmq_lo", if lo { "true" } else { "false" });
        tune.pin("rmsnorm.fuse_q8", "true");
        let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
        else {
            return;
        };
        if !be_.caps().i8_dot {
            infr_testkit::note_skip(&"device lacks accelerated int8 dot");
            return;
        }
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![M, DIM], DType::F32));
        let w_norm = g.weight(TensorDesc::new(vec![DIM], DType::F32));
        let act = if with_norm {
            let norm = g.internal(TensorDesc::new(vec![M, DIM], DType::F32));
            g.push(Op::RmsNorm {
                x,
                weight: w_norm,
                dst: norm,
                rows: M as u32,
                dim: DIM as u32,
                eps: 1e-5,
            });
            norm
        } else {
            x
        };
        let linears = [(); 2].map(|()| {
            let w = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q8_0));
            let out = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));
            g.push(Op::Linear {
                x: act,
                weight: w,
                dst: out,
                m: M as u32,
                in_f: DIM as u32,
                out_f: OUT_F as u32,
                w_off: 0,
            });
            (w, out)
        });

        let plan = be_.compile(&g).expect("compile");
        let bx = upload_f32(&be_, &patterned(M * DIM, 51), BufferUsage::Activations);
        let bwn = upload_f32(&be_, &patterned(DIM, 53), BufferUsage::Weights);
        let bwq = upload_bytes(&be_, &wq_bytes, BufferUsage::Weights);
        let outs = linears.map(|_| {
            be_.alloc(M * OUT_F * 4, BufferUsage::Activations)
                .expect("alloc out")
        });
        let mut b = Bindings::new();
        b.bind(x, bx.as_ref());
        b.bind(w_norm, bwn.as_ref());
        for ((w, out), buf) in linears.iter().zip(&outs) {
            b.bind(*w, bwq.as_ref());
            b.bind(*out, buf.as_ref());
        }
        TEST_ACT_ARENA_LAST_SCRATCH_STATS.with(|c| c.set(None));
        let ((), grids) = crate::recorder::capture_test_grids(|| {
            be_.execute(plan.as_ref(), &b).expect("execute");
        });
        let kernels: Vec<&str> = grids.iter().map(|&(name, _)| name).collect();
        let (quantizer, gemv) = match (with_norm, lo) {
            (false, false) => ("quant_q8", "native_mmv_mrow_q8_0_m16_rt"),
            (false, true) => ("quant_q8_lo", "native_mmv_mrow_q8_0_m16_rt_lo"),
            (true, false) => ("rmsnorm_q8", "native_mmv_mrow_q8_0_m16_rt"),
            (true, true) => ("rmsnorm_q8_lo", "native_mmv_mrow_q8_0_m16_rt_lo"),
        };
        assert_eq!(kernels, [quantizer, gemv, gemv]);
        let (hits, fallback) = TEST_ACT_ARENA_LAST_SCRATCH_STATS
            .with(std::cell::Cell::get)
            .expect("scratch stats recorded");
        assert!(hits > 0, "{kernels:?}: no scratch served from the arena");
        assert_eq!(
            fallback, 0,
            "{kernels:?}: the planner and the lowering disagree"
        );
    }
}

/// `Op::DeltaNet -> Op::Linear(Q4_K)` plans both DeltaNet's op-local scratch and the fused Q8
/// triplet (`mmv_*` / `mmvr_*`) spanning op 0 through op 1 across decode (`Serial`), `Seq`, and
/// `ChunkedSplit` (including non-coopmat odd `kd`), and declines Q8 fusion when `vd % 32 != 0`
/// or the route's Q8 build is unadmitted.
#[test]
fn deltanet_q8_producer_plans_scratch_and_memo_across_routes() {
    use crate::tuning::DeltaNetPrefill as Mode;

    let build_graph = |rows: usize, nv: usize, nk: usize, kd: usize, vd: usize| {
        let dim = nv * vd;
        let out_f = 256usize;
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nk * kd], DType::F32));
        let k = g.input(TensorDesc::new(vec![rows, nk * kd], DType::F32));
        let v = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
        let b = g.input(TensorDesc::new(vec![rows, nv], DType::F32));
        let a = g.input(TensorDesc::new(vec![rows, nv], DType::F32));
        let a_coef = g.weight(TensorDesc::new(vec![nv], DType::F32));
        let dt_bias = g.weight(TensorDesc::new(vec![nv], DType::F32));
        let state = g.input(TensorDesc::new(vec![nv * kd * vd], DType::F32));
        let dn_out = g.internal(TensorDesc::new(vec![rows, dim], DType::F32));
        let w_out = g.weight(TensorDesc::new(vec![out_f, dim], DType::Q4K));
        let dst = g.output(TensorDesc::new(vec![rows, out_f], DType::F32));
        g.push(Op::DeltaNet {
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst: dn_out,
            rows: rows as u32,
            n_vhead: nv as u32,
            n_khead: nk as u32,
            head_k: kd as u32,
            head_v: vd as u32,
            eps: 1e-6,
            grouped_heads: false,
            src_stride: 0,
        });
        g.push(Op::Linear {
            x: dn_out,
            weight: w_out,
            dst,
            m: rows as u32,
            in_f: dim as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        g
    };

    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let base_tuning = crate::tuning::Tuning {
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
        ..Default::default()
    };

    // (label, mode, rows, nv, nk, kd, vd, expected_dn_local_slots, want_q8_tags)
    let cases = [
        (
            "decode-fast",
            Mode::Seq,
            1,
            4,
            2,
            128,
            64,
            0usize,
            Some(Q8_TAGS_DECODE.0),
        ),
        (
            "seq-multi",
            Mode::Seq,
            4,
            4,
            2,
            128,
            64,
            4,
            Some(Q8_TAGS_VERIFY.0),
        ),
        (
            "chunked-split-odd-kd",
            Mode::ChunkedSplit,
            4,
            4,
            2,
            120,
            64,
            6,
            Some(Q8_TAGS_VERIFY.0),
        ),
        ("unaligned-vd-no-q8", Mode::Seq, 1, 4, 2, 128, 48, 0, None),
    ];

    for (label, mode, rows, nv, nk, kd, vd, dn_local, want_qa_tag) in cases {
        let g = build_graph(rows, nv, nk, kd, vd);
        let tuning = crate::tuning::Tuning {
            deltanet_prefill: mode,
            ..base_tuning.clone()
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
        let arena = infr_core::graph::plan_arena_with_scratch(
            &g,
            STORAGE_OFFSET_ALIGN,
            |desc| alloc_scratch_bytes(desc).unwrap().next_multiple_of(4),
            &extra_plan.extra,
        );
        assert_eq!(arena.verify_no_overlaps(), Ok(()), "{label}: arena overlap");

        let dim = nv * vd;
        let qa_aligned = (rows * dim).max(4).next_multiple_of(4);
        if let Some(qa_tag) = want_qa_tag {
            let s0 = extra_plan
                .planned
                .get(&(0, qa_tag, qa_aligned))
                .copied()
                .unwrap_or_else(|| panic!("{label}: missing {qa_tag} at op 0"));
            let s1 = extra_plan
                .planned
                .get(&(1, qa_tag, qa_aligned))
                .copied()
                .unwrap_or_else(|| panic!("{label}: missing {qa_tag} at op 1"));
            assert_eq!(s0, s1, "{label}: op 0 and op 1 must share {qa_tag}");
            assert_eq!(
                (extra_plan.extra[s0].first_op, extra_plan.extra[s0].last_op),
                (0, 1),
                "{label}: {qa_tag} must span DeltaNet (0) to Linear (1)"
            );
            assert_eq!(
                extra_plan.extra.len(),
                dn_local + 3,
                "{label}: expected {dn_local} DeltaNet local slots + 3 Q8 slots"
            );
        } else {
            // vd=48 is not a multiple of 32, so op 0 must NOT produce Q8.
            assert!(
                !extra_plan
                    .planned
                    .keys()
                    .any(|&(op, tag, _)| op == 0 && (tag == "mmv_qa" || tag == "mmvr_qa")),
                "{label}: op 0 unexpectedly planned Q8 for vd={vd}"
            );
        }
    }
}

/// Three coopmat-warp `Op::Linear` projections sharing one input (Q, K, V, with an `AddBias` on
/// `q` in between) share a single `lin_a16` `ExtraScratch` slot spanning ops 1..=4; an
/// intervening write to `x` (`Scale(x -> x)`) or an in-place `Linear(x -> x)` breaks the memo so
/// later Linears allocate fresh `lin_a16` slots.
#[test]
fn lin_a16_memo_chain_spans_qkv_and_breaks_on_input_write() {
    const M: usize = 64;
    const IN_F: usize = 256;
    const Q_OUT: usize = 256;
    const KV_OUT: usize = 128;

    let mut g = Graph::new();
    let x_in = g.input(TensorDesc::new(vec![M, IN_F], DType::F32));
    let w_norm = g.weight(TensorDesc::new(vec![IN_F], DType::F32));
    let w_q = g.weight(TensorDesc::new(vec![Q_OUT, IN_F], DType::Q4K));
    let b_q = g.weight(TensorDesc::new(vec![Q_OUT], DType::F32));
    let w_k = g.weight(TensorDesc::new(vec![KV_OUT, IN_F], DType::Q4K));
    let w_v = g.weight(TensorDesc::new(vec![KV_OUT, IN_F], DType::Q4K));
    let w_q2 = g.weight(TensorDesc::new(vec![Q_OUT, IN_F], DType::Q4K));
    let w_self = g.weight(TensorDesc::new(vec![IN_F, IN_F], DType::Q4K));
    let w_k2 = g.weight(TensorDesc::new(vec![KV_OUT, IN_F], DType::Q4K));

    let x = g.internal(TensorDesc::new(vec![M, IN_F], DType::F32));
    let q = g.output(TensorDesc::new(vec![M, Q_OUT], DType::F32));
    let k = g.output(TensorDesc::new(vec![M, KV_OUT], DType::F32));
    let v = g.output(TensorDesc::new(vec![M, KV_OUT], DType::F32));
    let q2 = g.output(TensorDesc::new(vec![M, Q_OUT], DType::F32));
    let k2 = g.output(TensorDesc::new(vec![M, KV_OUT], DType::F32));

    // op 0: RmsNorm(x_in -> x)
    g.push(Op::RmsNorm {
        x: x_in,
        weight: w_norm,
        dst: x,
        rows: M as u32,
        dim: IN_F as u32,
        eps: 1e-5,
    });
    // op 1: Linear(x -> q) — first `lin_a16` producer
    g.push(Op::Linear {
        x,
        weight: w_q,
        dst: q,
        m: M as u32,
        in_f: IN_F as u32,
        out_f: Q_OUT as u32,
        w_off: 0,
    });
    // op 2: AddBias(q, b_q -> q) — preserves `lin_a16` memo (dst != x)
    g.push(Op::AddBias {
        x: q,
        bias: b_q,
        dst: q,
        rows: M as u32,
        n: Q_OUT as u32,
    });
    // op 3: Linear(x -> k) — reuses op 1's `lin_a16`
    g.push(Op::Linear {
        x,
        weight: w_k,
        dst: k,
        m: M as u32,
        in_f: IN_F as u32,
        out_f: KV_OUT as u32,
        w_off: 0,
    });
    // op 4: Linear(x -> v) — reuses op 1's `lin_a16`
    g.push(Op::Linear {
        x,
        weight: w_v,
        dst: v,
        m: M as u32,
        in_f: IN_F as u32,
        out_f: KV_OUT as u32,
        w_off: 0,
    });
    // op 5: Scale(x -> x) — overwrites `x`, invalidating the memo
    g.push(Op::Scale {
        x,
        dst: x,
        n: (M * IN_F) as u32,
        s: 0.5,
    });
    // op 6: Linear(x -> q2) — fresh `lin_a16` slot
    g.push(Op::Linear {
        x,
        weight: w_q2,
        dst: q2,
        m: M as u32,
        in_f: IN_F as u32,
        out_f: Q_OUT as u32,
        w_off: 0,
    });
    // op 7: Linear(x -> x) — in-place write to `x`: reuses op 6's `lin_a16`, then clears memo
    g.push(Op::Linear {
        x,
        weight: w_self,
        dst: x,
        m: M as u32,
        in_f: IN_F as u32,
        out_f: IN_F as u32,
        w_off: 0,
    });
    // op 8: Linear(x -> k2) — must allocate a fresh `lin_a16` slot after op 7 overwrote `x`
    g.push(Op::Linear {
        x,
        weight: w_k2,
        dst: k2,
        m: M as u32,
        in_f: IN_F as u32,
        out_f: KV_OUT as u32,
        w_off: 0,
    });

    let mut caps = nc_caps(true);
    caps.coopmat_f16 = Some((16, 16, 16));
    let cfg = crate::test_config();
    let tuning = crate::tuning::Tuning {
        mmv_mrow_enabled: false,
        gemm_quant_coopmat: true,
        gemm_warp_enabled: true,
        gemm_warp_direct_a: false,
        rmsnorm_fuse_q8: false,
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

    let a16_bytes = (M.div_ceil(64) * 64 * IN_F * 2).next_multiple_of(4);
    let s1 = extra_plan.planned[&(1, "lin_a16", a16_bytes)];
    let s3 = extra_plan.planned[&(3, "lin_a16", a16_bytes)];
    let s4 = extra_plan.planned[&(4, "lin_a16", a16_bytes)];
    assert_eq!(s1, s3, "K must share Q's lin_a16 slot across AddBias");
    assert_eq!(s1, s4, "V must share Q's lin_a16 slot");
    assert_eq!(
        (extra_plan.extra[s1].first_op, extra_plan.extra[s1].last_op),
        (1, 4),
        "Q/K/V lin_a16 slot must span ops 1..=4"
    );

    let s6 = extra_plan.planned[&(6, "lin_a16", a16_bytes)];
    let s7 = extra_plan.planned[&(7, "lin_a16", a16_bytes)];
    assert_ne!(s6, s1, "Scale(x -> x) must break the lin_a16 memo");
    assert_eq!(s6, s7, "op 7 reads x before overwriting it and reuses op 6");
    assert_eq!(
        (extra_plan.extra[s6].first_op, extra_plan.extra[s6].last_op),
        (6, 7),
        "post-Scale lin_a16 slot must span ops 6..=7"
    );

    let s8 = extra_plan.planned[&(8, "lin_a16", a16_bytes)];
    assert_ne!(
        s8, s6,
        "in-place Linear(x -> x) must clear the lin_a16 memo"
    );
    assert_eq!(
        (extra_plan.extra[s8].first_op, extra_plan.extra[s8].last_op),
        (8, 8)
    );

    let arena = infr_core::graph::plan_arena_with_scratch(
        &g,
        STORAGE_OFFSET_ALIGN,
        |desc| alloc_scratch_bytes(desc).unwrap().next_multiple_of(4),
        &extra_plan.extra,
    );
    assert_eq!(arena.verify_no_overlaps(), Ok(()));
}

/// `MmvMemo::f16` reuses only on matching `(tid, m, in_f, ScratchKey, srow)` and refuses
/// Arena/Pool, distinct-slot, scaled-vs-unscaled, shape, and Q8-vs-F16 mismatches.
#[test]
fn f16_memo_scratch_key_mismatch_forces_recast() {
    let tid = TensorId(3);
    let arena0 = MmvMemo::f16(tid, 64, 256, ScratchKey::Arena(0), None);
    let arena1 = MmvMemo::f16(tid, 64, 256, ScratchKey::Arena(1), None);
    let scaled0 = MmvMemo::f16(
        tid,
        64,
        256,
        ScratchKey::Arena(0),
        Some(ScratchKey::Arena(1)),
    );
    let scaled1 = MmvMemo::f16(
        tid,
        64,
        256,
        ScratchKey::Arena(0),
        Some(ScratchKey::Arena(2)),
    );
    let pool0 = MmvMemo::f16(
        tid,
        64,
        256,
        ScratchKey::Pool(("lin_a16", 64 * 256 * 2)),
        None,
    );
    let diff_m = MmvMemo::f16(tid, 32, 256, ScratchKey::Arena(0), None);
    let diff_k = MmvMemo::f16(tid, 64, 512, ScratchKey::Arena(0), None);
    let diff_tid = MmvMemo::f16(TensorId(4), 64, 256, ScratchKey::Arena(0), None);
    let q8_same_slot = MmvMemo::q8(
        tid,
        64,
        256,
        "lin_a16",
        &Q8Act {
            qa: ScratchKey::Arena(0),
            dact: ScratchKey::Arena(1),
            sact: ScratchKey::Arena(2),
        },
    );

    assert!(MmvMemo::can_reuse(Some(arena0), arena0));
    assert!(MmvMemo::can_reuse(Some(scaled0), scaled0));
    assert!(MmvMemo::can_reuse(Some(pool0), pool0));
    assert!(!MmvMemo::can_reuse(None, arena0));
    assert!(!MmvMemo::can_reuse(Some(arena0), arena1));
    assert!(!MmvMemo::can_reuse(Some(arena0), scaled0));
    assert!(!MmvMemo::can_reuse(Some(scaled0), scaled1));
    assert!(!MmvMemo::can_reuse(Some(arena0), pool0));
    assert!(!MmvMemo::can_reuse(Some(arena0), diff_m));
    assert!(!MmvMemo::can_reuse(Some(arena0), diff_k));
    assert!(!MmvMemo::can_reuse(Some(arena0), diff_tid));
    assert!(!MmvMemo::can_reuse(Some(q8_same_slot), arena0));
}

/// `MmvMemo::srow` reuses only on matching `(tid, m, in_f, ScratchKey)` and refuses Arena/Pool,
/// distinct-slot, shape, and F16-vs-Srow mismatches; arena scratch planning shares one `lin_srow`
/// slot across consecutive staged coopmat Linears (`Q5_0` and `F16`) reading the same input.
#[test]
fn srow_memo_shares_one_arena_slot_and_refuses_mismatches() {
    let tid = TensorId(5);
    let arena0 = MmvMemo::srow(tid, 64, 256, ScratchKey::Arena(0));
    let arena1 = MmvMemo::srow(tid, 64, 256, ScratchKey::Arena(1));
    let pool0 = MmvMemo::srow(tid, 64, 256, ScratchKey::Pool(("lin_srow", 64 * 4)));
    let f16_same_slot = MmvMemo::f16(
        tid,
        64,
        256,
        ScratchKey::Arena(0),
        Some(ScratchKey::Arena(0)),
    );
    let diff_m = MmvMemo::srow(tid, 32, 256, ScratchKey::Arena(0));
    let diff_k = MmvMemo::srow(tid, 64, 512, ScratchKey::Arena(0));
    let diff_tid = MmvMemo::srow(TensorId(6), 64, 256, ScratchKey::Arena(0));

    assert!(MmvMemo::can_reuse(Some(arena0), arena0));
    assert!(MmvMemo::can_reuse(Some(pool0), pool0));
    assert!(!MmvMemo::can_reuse(None, arena0));
    assert!(!MmvMemo::can_reuse(Some(arena0), arena1));
    assert!(!MmvMemo::can_reuse(Some(arena0), pool0));
    assert!(!MmvMemo::can_reuse(Some(arena0), f16_same_slot));
    assert!(!MmvMemo::can_reuse(Some(arena0), diff_m));
    assert!(!MmvMemo::can_reuse(Some(arena0), diff_k));
    assert!(!MmvMemo::can_reuse(Some(arena0), diff_tid));

    // Arena planning: consecutive Q5_0 (staged warp) and F16 (float coopmat) Linears sharing `x`
    // under `gemm.act_scale = row` must share one `lin_srow` slot spanning both ops.
    for dt in [DType::Q5_0, DType::F16] {
        const M: usize = 64;
        const DIM: usize = 256;
        const OUT_F: usize = 128;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![M, DIM], DType::F32));
        let w1 = g.weight(TensorDesc::new(vec![OUT_F, DIM], dt));
        let w2 = g.weight(TensorDesc::new(vec![OUT_F, DIM], dt));
        let y1 = g.internal(TensorDesc::new(vec![M, OUT_F], DType::F32));
        let y2 = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w1,
            dst: y1,
            m: M as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x,
            weight: w2,
            dst: y2,
            m: M as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });

        let mut caps = nc_caps(true);
        caps.coopmat_f16 = Some((16, 16, 16));
        let cfg = crate::test_config();
        let tuning = crate::tuning::Tuning {
            gemm_quant_coopmat: true,
            gemm_float_coopmat: true,
            gemm_warp_enabled: true,
            gemm_act_scale: crate::kernels::ActScale::Row,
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
        let srow_bytes = (M * 4).next_multiple_of(4);
        let s0 = extra_plan.planned[&(0, "lin_srow", srow_bytes)];
        let s1 = extra_plan.planned[&(1, "lin_srow", srow_bytes)];
        assert_eq!(s0, s1, "{dt:?}: both Linears must share one lin_srow slot");
        assert_eq!(
            (extra_plan.extra[s0].first_op, extra_plan.extra[s0].last_op),
            (0, 1),
            "{dt:?}: lin_srow slot must span ops 0..=1"
        );
    }
}
