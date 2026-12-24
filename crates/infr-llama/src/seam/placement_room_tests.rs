use super::Config;
use super::placement_room as restated;

/// The integration tests price a resident run with `tests/support/placement_room.rs`, which
/// restates private items of this module; each must stay what it restates.
#[test]
fn the_tests_restated_residency_arithmetic_is_the_placements() {
    assert_eq!(restated::ACT_RESERVE_PAD, super::ACT_RESERVE_PAD);
    assert_eq!(
        restated::POST_KV_DEVICE_RESERVE,
        super::POST_KV_DEVICE_RESERVE
    );
    // …which is the generic default the tuning parameters and a bare snapshot carry
    // (`memory.post_kv_reserve_mib`), so a device with no row sizes it exactly as this seam
    // does when no snapshot is available.
    assert_eq!(
        super::POST_KV_DEVICE_RESERVE,
        infr_vulkan::VramInfo::default().post_kv_reserve
    );
    // The restated 2% is the generic `memory.weight_overhead_bp`.
    assert_eq!(
        super::PRELOAD_WEIGHT_OVERHEAD_DENOM / restated::PRELOAD_WEIGHT_OVERHEAD_DIV,
        u64::from(infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP)
    );
    assert_eq!(
        infr_vulkan::VramInfo::default().weight_overhead_bp,
        infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP
    );
    for bytes in [0u64, 1, 25, 26, 1 << 20, 17_340 * (1 << 20)] {
        assert_eq!(
            restated::with_preload_weight_overhead(bytes),
            super::with_preload_weight_overhead(bytes, infr_vulkan::GENERIC_WEIGHT_OVERHEAD_BP)
        );
    }
    // Each at the same vocabulary, which the reserve prices as the decode logits row.
    let vocab = 151_936;
    // (n_ff, n_embd, n_head, head_dim, head_dim_swa, swa_window, experts): a uniform
    // head-dim-128 model, a uniform head-dim-256 sliding-window one, one whose two head dims
    // differ, and two MoE shapes, `experts` being (n_used, n_ff_exp).
    let shapes = [
        (17408, 5120, 40, 128, 128, 0, None),
        (15360, 3840, 16, 256, 256, 1024, None),
        (21504, 5376, 32, 512, 256, 1024, None),
        (6144, 2048, 16, 128, 128, 512, None),
        (12288, 2560, 20, 128, 128, 0, Some((6, 1536))),
        (16384, 5120, 40, 128, 128, 0, Some((1, 8192))),
    ];
    for (n_ff, n_embd, n_head, head_dim, head_dim_swa, swa_window, experts) in shapes {
        let cfg = Config {
            vocab,
            n_ff,
            n_embd,
            n_head,
            head_dim,
            head_dim_swa,
            swa_window,
            moe: experts
                .map(|(n_used, n_ff_exp)| super::seam_helper_tests::test_moe(64, n_used, n_ff_exp)),
            ..Default::default()
        };
        let shape = restated::PlainShape {
            vocab,
            n_ff,
            n_embd,
            n_head,
            head_dim,
            head_dim_swa,
            swa_window,
            experts,
        };
        for (ctx, ubatch) in [(1, 1), (39, 1024), (512, 1024), (4096, 256), (131072, 1024)] {
            assert_eq!(
                restated::dense_act_reserve_at(&shape, ctx, ubatch),
                super::dense_act_reserve_at(&cfg, ctx, ubatch),
                "shape {n_ff}/{n_embd}/{n_head}/{head_dim}/{head_dim_swa}/{swa_window}/\
                 {experts:?} at ctx {ctx}, ubatch {ubatch}"
            );
        }
    }
}
