//! `maxStorageBufferRange` fallback planning, unplanned `ScratchPool` allocation and reuse, and padded-destination lifetime.

use super::*;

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

/// The 8x8x16 float GEMM pools nothing: an F16 or BF16 prefill Linear whose wide fma tile would
/// reserve split-K partials reserves none once `gemm.float_cm8` takes it, the BF16 one streamed
/// as well as resident.
#[test]
fn float_cm8_linears_reserve_no_scratch() {
    const M: usize = 128;
    const IN_F: usize = 4096;
    const OUT_F: usize = 256;
    let caps = infr_core::backend::Capabilities {
        coopmat_f16: Some(infr_core::backend::COOPMAT_TILE_8),
        coopmat_bf16: Some(infr_core::backend::COOPMAT_TILE_8),
        compute_units: 28,
        ..nc_caps(true)
    };
    let cfg = crate::test_config();
    for dt in [DType::F16, DType::Bf16] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![M, IN_F], DType::F32));
        let w = g.weight(TensorDesc::new(vec![OUT_F, IN_F], dt));
        let y = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst: y,
            m: M as u32,
            in_f: IN_F as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        for streamed in [false, true] {
            let tags = |float_cm8: bool| {
                let set = format!("gemm.float_cm8={float_cm8},gemm.float_cm8_min_grid=0");
                let tuning = crate::tuning::tests::fixture_tuning_env(
                    "intel-arc-a770-anv",
                    &[("INFR_TUNE", set.as_str())],
                );
                let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);
                let plan = arena_scratch::collect_extra_scratch_with(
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
                    |_| streamed,
                    |_| false,
                );
                let mut tags: Vec<_> = plan.planned.keys().map(|&(_, tag, _)| tag).collect();
                tags.sort_unstable();
                tags
            };
            assert_eq!(
                tags(false),
                ["kq_splitk_part"],
                "{dt:?} {streamed}: the fma tile"
            );
            assert!(tags(true).is_empty(), "{dt:?} {streamed}: {:?}", tags(true));
        }
    }
}
