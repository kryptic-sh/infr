//! The GEMV and projection-GEMM shape picks.

use super::*;

/// The GEMV and projection-GEMM shape picks read their tuning parameters: at the defaults they
/// pick what the hardcoded thresholds did, and an override moves the pick.
#[test]
fn gemv_and_proj_shape_picks_follow_tuning() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    use infr_core::DType::Q6K;
    let def = fixture_tuning("unknown");
    let tuned = |tune: &str| fixture_tuning_env("unknown", &[("INFR_TUNE", tune)]);

    // `gemm_proj.warp_min_m`: 768 rows by default, and the output must be whole 256 tiles.
    assert!(gemm_proj_warp(&def, 768, 4096));
    assert!(!gemm_proj_warp(&def, 767, 4096));
    assert!(!gemm_proj_warp(&def, 768, 4160));
    let proj = tuned("gemm_proj.warp_min_m=256");
    assert!(gemm_proj_warp(&proj, 256, 4096));
    assert!(!gemm_proj_warp(&proj, 255, 4096));

    // `gemv_kq_fma.rows` / `min_wg_per_cu`: at in_f = 768 a 4-row workgroup runs 3 k-items
    // over 8 slots and an 8-row one 6, so 8 rows fill the pass better wherever the grid
    // leaves enough workgroups per CU.
    assert_eq!(kq_fma_gemv_rows(&def, 16, 768, 4096), 8);
    // 512 outputs → 64 eight-row workgroups, under 4 per CU on 32 CUs.
    assert_eq!(kq_fma_gemv_rows(&def, 32, 768, 512), 4);
    let wg2 = tuned("gemv_kq_fma.min_wg_per_cu=2");
    assert_eq!(kq_fma_gemv_rows(&wg2, 32, 768, 512), 8);
    assert_eq!(
        kq_fma_gemv_rows(&tuned("gemv_kq_fma.rows=4"), 16, 768, 4096),
        4
    );
    assert_eq!(
        kq_fma_gemv_rows(&tuned("gemv_kq_fma.rows=8"), 32, 768, 512),
        8
    );

    // `gemv_f32.mo_tpo_log2`: 6 for rows of 512+ floats, 5 below, unless pinned.
    assert_eq!(f32_mo_tpo_log2(&def, 512), 6);
    assert_eq!(f32_mo_tpo_log2(&def, 508), 5);
    assert_eq!(f32_mo_tpo_log2(&tuned("gemv_f32.mo_tpo_log2=7"), 512), 7);
    assert_eq!(f32_mo_tpo_log2(&tuned("gemv_f32.mo_tpo_log2=4"), 508), 4);

    // `gemv_id_sg.{min_out, max_out, rows}` govern the expert route on their own: the dense
    // band's parameters no longer move it.
    assert_eq!(native_id_sg_choice(Q6K, 4096, 2048, &def), Some(2));
    assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &def), None);
    assert_eq!(native_id_sg_choice(Q6K, 4096, 16384, &def), None);
    let id = tuned("gemv_id_sg.min_out=512,gemv_id_sg.max_out=16384,gemv_id_sg.rows=4");
    assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &id), Some(4));
    assert_eq!(native_id_sg_choice(Q6K, 4096, 16384, &id), Some(4));
    let dense = tuned("gemv_sg.min_out=512,gemv_sg.rows=4");
    assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &dense), None);
    assert_eq!(native_id_sg_choice(Q6K, 4096, 2048, &dense), Some(2));
}

/// Each entry whose shader keeps a slot per activation row, or reads an expert's weights as words,
/// refuses a dispatch past that limit, before anything is dispatched.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn entries_refuse_a_dispatch_past_the_shader_limits() {
    use infr_core::DType;
    let be = be_with(|_| {});
    let buf = || be.alloc(1 << 16, BufferUsage::KvCache).unwrap();
    let (x, w, y, ids, aux) = (buf(), buf(), buf(), buf(), buf());
    let (x, w, y, ids, aux) = (
        x.as_ref(),
        w.as_ref(),
        y.as_ref(),
        ids.as_ref(),
        aux.as_ref(),
    );
    let addr = w.device_addr().unwrap();
    let (k, n) = (32usize, 64);
    let rec = be.recorder().unwrap();
    // The entry, what its refusal says, and the call.
    type Call<'a> = Box<dyn Fn() + 'a>;
    let entries: Vec<(&str, String, Call)> = vec![
        (
            "linear_native_mrow_at",
            format!("rows={}", GEMV_MROW_ROWS + 1),
            Box::new(|| {
                let rows = GEMV_MROW_ROWS + 1;
                rec.linear_native_mrow_at(DType::Q8_0, addr, 0, x, y, rows, k, n)
            }),
        ),
        (
            "linear_mmv_mrow_at",
            format!("rows={}", MMV_MROW_M16_ROWS + 1),
            Box::new(|| {
                let rows = MMV_MROW_M16_ROWS + 1;
                rec.linear_mmv_mrow_at(DType::Q4K, addr, 0, x, aux, aux, None, y, rows, k, n)
            }),
        ),
        (
            "linear_mmv_mrow_at",
            "fused residual is decode-only (got rows=2)".into(),
            Box::new(|| {
                rec.linear_mmv_mrow_at(DType::Q4K, addr, 0, x, aux, aux, Some(x), y, 2, k, n)
            }),
        ),
        (
            "linear_mmv_mrow_fuseq_at",
            format!("rows={}", MMV_MROW_M4_ROWS + 1),
            Box::new(|| {
                let rows = MMV_MROW_M4_ROWS + 1;
                rec.linear_mmv_mrow_fuseq_at(DType::Q4K, addr, 0, x, None, y, rows, k, n)
            }),
        ),
        (
            "linear_mmv_mrow_fuseq_at",
            "fused residual is decode-only (got rows=2)".into(),
            Box::new(|| rec.linear_mmv_mrow_fuseq_at(DType::Q4K, addr, 0, x, Some(x), y, 2, k, n)),
        ),
        (
            "matmul_mmq_experts",
            "not a multiple of 4".into(),
            Box::new(|| {
                rec.matmul_mmq_experts(
                    DType::Q8_0,
                    "test",
                    x,
                    aux,
                    None,
                    w,
                    0,
                    k,
                    aux,
                    aux,
                    y,
                    1,
                    k,
                    n,
                    1,
                    1,
                )
            }),
        ),
        (
            "linear_native_id",
            "not a multiple of 4".into(),
            Box::new(|| rec.linear_native_id(DType::Q8_0, w, ids, 0, k, x, y, 1, k, n)),
        ),
        (
            "linear_native_id_multi",
            "not a multiple of 4".into(),
            Box::new(|| {
                rec.linear_native_id_multi(DType::Q8_0, w, ids, 1, k, x, false, y, k, n, 1)
            }),
        ),
        (
            "linear_mmv_id_multi_q4k",
            format!("expert stride {k}"),
            Box::new(|| rec.linear_mmv_id_multi_q4k(w, x, aux, aux, ids, 1, k, y, k, n)),
        ),
    ];
    for (entry, says, call) in &entries {
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
            .expect_err(&format!("{entry}: dispatched past `{says}`"));
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        assert!(
            msg.contains(says.as_str()),
            "{entry}: panicked for another reason: {msg}"
        );
    }
    drop(entries);
    rec.finish().unwrap();
}
