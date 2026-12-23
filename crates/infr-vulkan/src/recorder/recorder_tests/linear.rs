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
