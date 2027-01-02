//! MoE route, fusion and dtype-table choices that need no device.

use super::*;

/// `small_m_int8_roles`: only `rows > 1` roles in the covered int8 id-GEMV formats (`Q4_K`,
/// `Q5_K`, `MXFP4`, `Q6_K`, `Q8_0`, `Q4_0`, `IQ4_NL`, ...) run the int8 id-GEMV, while SiLU and
/// GELU (split or fused) fuse activation Q8 into `down_q8`.
#[test]
fn small_m_int8_roles_cover_enabled_formats_above_one_row() {
    use crate::adapter::lower::moe::small_m_int8_roles;
    use infr_core::DType;
    let on = nc_caps(true);
    let off = nc_caps(false);
    let covered = |dt| {
        matches!(
            dt,
            DType::Q4K
                | DType::Q5K
                | DType::Mxfp4
                | DType::Q6K
                | DType::Q8_0
                | DType::Q4_0
                | DType::Iq4Nl
        )
    };
    let tuning_for = |experts: bool| crate::tuning::Tuning {
        moe_int8_experts: experts,
        ..Default::default()
    };
    for (rows, fused, gdt, udt, ddt, experts) in [
        (1, false, DType::Q4K, DType::Q4K, DType::Q4K, true),
        (1, false, DType::Q5K, DType::Q5K, DType::Q5K, true),
        (2, false, DType::Q4K, DType::Q4K, DType::Q4K, true),
        (2, true, DType::Q4K, DType::Q4K, DType::Q4K, true),
        (4, false, DType::Q5K, DType::Q5K, DType::Q5K, true),
        (4, true, DType::Q5K, DType::Q5K, DType::Q5K, true),
        (4, true, DType::Mxfp4, DType::Mxfp4, DType::Mxfp4, true),
        (4, false, DType::Q6K, DType::Q6K, DType::Q6K, true),
        (4, false, DType::Q8_0, DType::Q4_0, DType::Iq4Nl, true),
        (4, false, DType::Q3K, DType::Q4K, DType::Q3K, true),
        (4, true, DType::Q3K, DType::Q4K, DType::F16, true),
        (4, false, DType::Q4K, DType::Q4K, DType::Q4K, false),
    ] {
        let tuning = tuning_for(experts);
        let (gu, down) = small_m_int8_roles(rows, &on, &tuning, fused, gdt, udt, ddt);
        assert_eq!(
            gu,
            rows > 1 && experts && (covered(gdt) || (!fused && covered(udt))),
            "gu rows={rows} fused={fused} gdt={gdt:?} udt={udt:?} experts={experts}"
        );
        assert_eq!(
            down,
            rows > 1 && experts && covered(ddt),
            "down rows={rows} ddt={ddt:?} experts={experts}"
        );
        assert_eq!(
            small_m_int8_roles(rows, &off, &tuning, fused, gdt, udt, ddt),
            (false, false),
            "no int8 dot means no int8 small-m role"
        );
    }
    for act in [Activation::Silu, Activation::Gelu] {
        assert!(crate::adapter::lower::moe::fuses_act_q8(
            act, false, false, 8, 256
        ));
    }
    assert!(crate::adapter::lower::moe::fuses_act_q8(
        Activation::ReluSquared,
        true,
        false,
        8,
        256
    ));
}

/// The batched MoE activation→Q8 fusion predicate: only the plain down quantizer (`down_hi`
/// false) with a 32-aligned FFN width fuses, and only for activations that have a `-DQ8` build
/// (gated SiLU / GELU / SwigluOai, or ungated ReluSquared) — never Sigmoid, gated ReluSquared,
/// or an unaligned width.
#[test]
fn batched_moe_act_q8_fusion_requires_plain_down_and_a_q8_activation() {
    use crate::adapter::lower::moe::fuses_act_q8;
    // Split SiLU: fused only when plain down, 32-aligned nff, and `n_pairs * nff` fits u32.
    assert!(fuses_act_q8(Activation::Silu, false, false, 16, 256));
    assert!(!fuses_act_q8(Activation::Silu, false, true, 16, 256));
    assert!(!fuses_act_q8(Activation::Silu, false, false, 16, 48));
    assert!(!fuses_act_q8(Activation::Silu, false, false, 16, 0));
    // Fused gate_up: SiLU and GELU both have fused `-DQ8` builds; GELU split has one too now.
    assert!(fuses_act_q8(Activation::Silu, false, false, 16, 32));
    assert!(fuses_act_q8(Activation::Gelu, false, false, 16, 32));
    assert!(!fuses_act_q8(Activation::Gelu, false, true, 16, 32));
    assert!(fuses_act_q8(Activation::Gelu, false, false, 16, 256));
    assert!(!fuses_act_q8(Activation::Gelu, false, true, 16, 256));
    // Situ fuses via `situ_mul_q8` / `situ_mul_fused_q8` when gated, plain down, 32-aligned.
    let situ = Activation::Situ {
        beta: 2.0,
        linear_beta: 1.5,
    };
    assert!(fuses_act_q8(situ, false, false, 16, 256));
    assert!(!fuses_act_q8(situ, false, true, 16, 256));
    assert!(!fuses_act_q8(situ, false, false, 16, 48));
    assert!(!fuses_act_q8(situ, true, false, 16, 256));
    // Ungated ReluSquared fuses via `relu_squared_q8`; gated ReluSquared and Sigmoid do not.
    assert!(fuses_act_q8(Activation::ReluSquared, true, false, 16, 256));
    assert!(!fuses_act_q8(Activation::ReluSquared, true, true, 16, 256));
    assert!(!fuses_act_q8(Activation::ReluSquared, true, false, 16, 48));
    assert!(!fuses_act_q8(Activation::Silu, true, false, 16, 256));
    assert!(!fuses_act_q8(Activation::Sigmoid, false, false, 16, 256));
    assert!(!fuses_act_q8(
        Activation::ReluSquared,
        false,
        false,
        16,
        256
    ));
    // `n_pairs * nff` overflowing `usize` or `u32` is rejected: the fused kernel's push
    // constant is a u32.
    assert!(!fuses_act_q8(
        Activation::Silu,
        false,
        false,
        usize::MAX,
        32
    ));
    assert!(!fuses_act_q8(
        Activation::Silu,
        false,
        false,
        (u32::MAX as usize / 32) + 1,
        32
    ));
}

/// The drift guard the SSOT lists promise (`infr_core::tensor::MOE_MMQ_DTYPES`'s doc): every
/// dtype claimed by the batched-mmq family must ALSO have the small-m id-GEMV kernels its
/// per-token/decode fallback needs (a format on the fast path but not the slow one would
/// panic at decode time), the paged set must have its paged twins AND mirror the mmq set in
/// full (the pager is the sole MoE offload mechanism — an mmq dtype missing a paged build
/// would silently fall back to the far slower id-GEMV prefill segment when paged), and the
/// subset/sact relations must hold. Pure name-table checks — the per-format GPU parity tests
/// in `moe_batched`, and `moe_act_fusion`'s for the paged arm, exercise the actual
/// `matmul_mmq_experts(_paged)` dispatch arms (whose `_ => unreachable!` is the runtime
/// backstop for a listed-but-unwired format).
#[test]
fn moe_mmq_drift_test() {
    use infr_core::tensor::{MOE_MMQ_DTYPES, MOE_MMQ_PAGED_DTYPES, MOE_MMQ_SACT_DTYPES};
    for &dt in MOE_MMQ_DTYPES {
        assert!(
            crate::linear::native_id_kernel_name(dt).is_some(),
            "{dt:?} is mmq-covered but has no small-m id-GEMV kernel (decode fallback)"
        );
        assert!(
            crate::linear::native_idm_kernel_name(dt).is_some(),
            "{dt:?} is mmq-covered but has no multi-slot idm-GEMV kernel (decode fallback)"
        );
        assert!(
            infr_core::tensor::moe_paged_mmq_ok(dt),
            "{dt:?} is mmq-covered but has no paged (_xpg) batched build — paged prefill \
             would silently degrade to the id-GEMV segment"
        );
    }
    for &dt in MOE_MMQ_PAGED_DTYPES {
        assert!(
            infr_core::tensor::moe_mmq_ok(dt),
            "{dt:?} is paged-mmq but not in MOE_MMQ_DTYPES (subset violated)"
        );
        assert!(
            crate::linear::native_id_paged_kernel_name(dt).is_some()
                && crate::linear::native_idm_paged_kernel_name(dt).is_some(),
            "{dt:?} is paged-mmq but lacks a paged id/idm-GEMV kernel (paged decode fallback)"
        );
    }
    for &dt in MOE_MMQ_SACT_DTYPES {
        assert!(
            infr_core::tensor::moe_mmq_ok(dt),
            "{dt:?} is sact-classified but not in MOE_MMQ_DTYPES (subset violated)"
        );
    }
}

/// Under the all-float lineup (`linear.lineup = float`, default on `!dot_accelerated` cards like
/// `rx580-gcn-radv` and `unknown`, or forced via `INFR_TUNE=linear.lineup=float` on class (c)),
/// `small_m_int8_roles` stays off even when `caps.i8_dot` is true, and `batched_kq_fma_ok` is on
/// out of the box for all 14 covered quantized formats.
#[test]
fn float_lineup_keeps_moe_small_m_off_int8_and_arms_batched_kq_fma() {
    use crate::adapter::lower::moe::{batched_kq_fma_ok, small_m_int8_roles};
    use infr_core::DType;

    let caps_emulated = nc_caps(true);
    let caps_no_dot = nc_caps(false);
    let shared = 64 * 1024;
    let covered = [
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
        DType::Q3K,
        DType::Q2K,
        DType::Iq4Xs,
        DType::Q4_0,
        DType::Q5_0,
        DType::Q8_0,
        DType::Q4_1,
        DType::Q5_1,
        DType::Iq4Nl,
        DType::Q2_0,
        DType::Pq2_0,
    ];

    for id in ["rx580-gcn-radv", "unknown"] {
        let t = crate::tuning::tests::fixture_tuning(id);
        for dt in covered {
            assert_eq!(
                small_m_int8_roles(4, &caps_emulated, &t, false, dt, dt, dt),
                (false, false),
                "{id} {dt:?}: float lineup must block small_m int8 even with caps.i8_dot=true"
            );
            assert_eq!(
                small_m_int8_roles(4, &caps_no_dot, &t, false, dt, dt, dt),
                (false, false),
                "{id} {dt:?}: float lineup must block small_m int8 without i8_dot"
            );
            assert!(
                batched_kq_fma_ok(
                    &t,
                    shared,
                    dt,
                    dt,
                    dt,
                    Activation::Silu,
                    false,
                    false,
                    1024,
                    512,
                    512,
                    16,
                ),
                "{id} {dt:?}: batched fp32 expert GEMM should be armed by default"
            );
        }
    }

    // Class (c) keeps batched_kq_fma off by default and small_m int8 on when caps.i8_dot is true.
    let c_def = crate::tuning::tests::fixture_tuning("rx7900xtx-radv");
    assert_eq!(
        small_m_int8_roles(
            4,
            &caps_emulated,
            &c_def,
            false,
            DType::Q4K,
            DType::Q4K,
            DType::Q4K
        ),
        (true, true)
    );
    assert!(!batched_kq_fma_ok(
        &c_def,
        shared,
        DType::Q4K,
        DType::Q4K,
        DType::Q4K,
        Activation::Silu,
        false,
        false,
        1024,
        512,
        512,
        16,
    ));

    // Forcing `linear.lineup=float` on class (c) flips both cleanly.
    let c_float = crate::tuning::tests::fixture_tuning_env(
        "rx7900xtx-radv",
        &[("INFR_TUNE", "linear.lineup=float")],
    );
    assert_eq!(
        small_m_int8_roles(
            4,
            &caps_emulated,
            &c_float,
            false,
            DType::Q4K,
            DType::Q4K,
            DType::Q4K
        ),
        (false, false)
    );
    assert!(batched_kq_fma_ok(
        &c_float,
        shared,
        DType::Q4K,
        DType::Q4K,
        DType::Q4K,
        Activation::Silu,
        false,
        false,
        1024,
        512,
        512,
        16,
    ));
}

/// `moe.coopmat_experts` gates `Q4_K`/`Q6_K`, `moe.coopmat_mxfp4` gates `MXFP4` and
/// `moe.coopmat_q5_0_q8_0` gates `Q5_0`/`Q8_0` cleanly without cross-bleeding,
/// `linear.lineup = float` turns all of them off, and the built-in
/// `radv-rdna3-moe-coopmat-experts` / `radv-rdna3-moe-coopmat-legacy` rows enable the Q4_K/Q6_K
/// and the Q5_0/Q8_0 tiers on discrete RDNA3 RADV.
#[test]
fn coopmat_experts_and_mxfp4_gate_disjoint_formats() {
    use crate::kernels::{moe_i8cm_kq_coopmat2_ok, native_gemm_i8cm_kq_xp_block_align};
    use crate::tuning::{LinearLineup, Tuning};
    use infr_core::DType;

    let mut caps = nc_caps(true);
    caps.coopmat2 = true;
    caps.coopmat_i8 = Some(infr_core::backend::COOPMAT_TILE_16);

    let only_kq = Tuning {
        gemm_f8cm_coopmat2: true,
        moe_coopmat_experts: true,
        ..Default::default()
    };
    assert!(only_kq.moe_coopmat_for(DType::Q4K));
    assert!(only_kq.moe_coopmat_for(DType::Q6K));
    assert!(!only_kq.moe_coopmat_for(DType::Mxfp4));
    assert!(!only_kq.moe_coopmat_for(DType::Q5_0));
    assert!(!only_kq.moe_coopmat_for(DType::Q8_0));
    assert!(moe_i8cm_kq_coopmat2_ok(&caps, &only_kq, DType::Q4K));
    assert!(moe_i8cm_kq_coopmat2_ok(&caps, &only_kq, DType::Q6K));
    assert!(!moe_i8cm_kq_coopmat2_ok(&caps, &only_kq, DType::Mxfp4));

    let only_mxfp4 = Tuning {
        gemm_f8cm_coopmat2: true,
        moe_coopmat_mxfp4: true,
        ..Default::default()
    };
    assert!(!only_mxfp4.moe_coopmat_for(DType::Q4K));
    assert!(!only_mxfp4.moe_coopmat_for(DType::Q6K));
    assert!(only_mxfp4.moe_coopmat_for(DType::Mxfp4));
    assert!(!only_mxfp4.moe_coopmat_for(DType::Q5_0));
    assert!(!only_mxfp4.moe_coopmat_for(DType::Q8_0));
    assert!(!moe_i8cm_kq_coopmat2_ok(&caps, &only_mxfp4, DType::Q4K));
    assert!(!moe_i8cm_kq_coopmat2_ok(&caps, &only_mxfp4, DType::Mxfp4));

    let only_q58 = Tuning {
        gemm_f8cm_coopmat2: true,
        moe_coopmat_q5_0_q8_0: true,
        ..Default::default()
    };
    assert!(!only_q58.moe_coopmat_for(DType::Q4K));
    assert!(!only_q58.moe_coopmat_for(DType::Q6K));
    assert!(!only_q58.moe_coopmat_for(DType::Mxfp4));
    assert!(only_q58.moe_coopmat_for(DType::Q5_0));
    assert!(only_q58.moe_coopmat_for(DType::Q8_0));
    assert!(!moe_i8cm_kq_coopmat2_ok(&caps, &only_q58, DType::Q4K));
    assert!(!moe_i8cm_kq_coopmat2_ok(&caps, &only_q58, DType::Q5_0));
    assert!(!moe_i8cm_kq_coopmat2_ok(&caps, &only_q58, DType::Q8_0));

    // Alignment requirements stay distinct: Q4_K/Q6_K need k % 256, MXFP4/Q5_0/Q8_0 need
    // k % 64 (32 * BKS=2).
    assert_eq!(native_gemm_i8cm_kq_xp_block_align(DType::Q4K), Some(256));
    assert_eq!(native_gemm_i8cm_kq_xp_block_align(DType::Q6K), Some(256));
    assert_eq!(native_gemm_i8cm_kq_xp_block_align(DType::Mxfp4), Some(32));
    assert_eq!(native_gemm_i8cm_kq_xp_block_align(DType::Q5_0), Some(32));
    assert_eq!(native_gemm_i8cm_kq_xp_block_align(DType::Q8_0), Some(32));

    let mut float_lineup = Tuning {
        linear_lineup: LinearLineup::Float,
        moe_coopmat_experts: true,
        moe_coopmat_mxfp4: true,
        moe_coopmat_q5_0_q8_0: true,
        ..Default::default()
    };
    assert!(!float_lineup.int8_coopmat_allowed());
    float_lineup.linear_lineup = LinearLineup::Auto;
    assert!(float_lineup.int8_coopmat_allowed());

    let rx7900_radv = crate::tuning::tests::fixture_tuning("rx7900xtx-radv");
    assert!(rx7900_radv.moe_coopmat_experts);
    assert!(!rx7900_radv.moe_coopmat_mxfp4);
    assert!(rx7900_radv.moe_coopmat_q5_0_q8_0);
    assert!(rx7900_radv.moe_coopmat_for(DType::Q4K));
    assert!(rx7900_radv.moe_coopmat_for(DType::Q6K));
    assert!(!rx7900_radv.moe_coopmat_for(DType::Mxfp4));
    assert!(rx7900_radv.moe_coopmat_for(DType::Q5_0));
    assert!(rx7900_radv.moe_coopmat_for(DType::Q8_0));

    let rx7900_amdwin = crate::tuning::tests::fixture_tuning("rx7900xtx-amdwin");
    assert!(!rx7900_amdwin.moe_coopmat_experts);
    assert!(!rx7900_amdwin.moe_coopmat_mxfp4);
    assert!(!rx7900_amdwin.moe_coopmat_q5_0_q8_0);
}

/// [`crate::adapter::moe_experts_kq_fma_ok`] — the answer `Backend::moe_experts_kq_fma` gives the
/// seam's prefill chunk cap — is [`crate::adapter::lower::moe::batched_kq_fma_ok`] over the model
/// facts `MoeExpertGemm` carries, for the tunings a non-int8-dot card (fp32 arm on), a
/// dot-accelerated card (off) and a forced-float lineup (on) resolve, across representative bank
/// shapes: split, fused gate+up (whose one GEMM is twice `n_ff_exp`), ungated, an activation the
/// arm does not implement, a format outside the arm, a row count at and below `moe.small_m`,
/// failing widths and too little shared memory. Either side moving alone fails here.
#[test]
fn the_backends_kq_fma_answer_is_the_lowerings_arm_gate() {
    use crate::adapter::lower::moe::batched_kq_fma_ok;
    use crate::adapter::moe_experts_kq_fma_ok;
    use infr_core::DType;
    use infr_core::backend::MoeExpertGemm;

    let shared = 64 * 1024;
    let gemm = |gate_dtype, up_dtype, down_dtype, act, fused_gate_up, ungated, ne, nff, rows| {
        MoeExpertGemm {
            gate_dtype,
            up_dtype,
            down_dtype,
            act,
            fused_gate_up,
            ungated,
            ne,
            nff,
            rows,
        }
    };
    // `(gemm, gate/up GEMM width)`: the width is written out here rather than read back from
    // `MoeExpertGemm::gate_up_width`, so a wrong derivation shows up as a disagreement.
    let cases = [
        // Split SwiGLU Q4_K at a prefill chunk.
        (
            gemm(
                DType::Q4K,
                DType::Q4K,
                DType::Q4K,
                Activation::Silu,
                false,
                false,
                1024,
                512,
                1024,
            ),
            512,
        ),
        // Fused gate|up: one GEMM of twice `n_ff_exp`. `n_ff_exp` alone is half a column tile, so
        // the widths check passes only on the doubled width; the Q8_0 down bank only needs the
        // per-expert width itself.
        (
            gemm(
                DType::Q4K,
                DType::Q4K,
                DType::Q8_0,
                Activation::Silu,
                true,
                false,
                256,
                32,
                64,
            ),
            64,
        ),
        // Mixed banks whose only passing Q4_K block alignment is the row width's: reading the
        // widths the wrong way round (rows against `n_ff_exp`) refuses it.
        (
            gemm(
                DType::Q4K,
                DType::Q8_0,
                DType::Q8_0,
                Activation::Silu,
                false,
                false,
                256,
                64,
                1024,
            ),
            64,
        ),
        // Ungated ReLU² (nemotron_h_moe) and an activation the ungated stage lacks.
        (
            gemm(
                DType::Q4K,
                DType::Q4K,
                DType::Q6K,
                Activation::ReluSquared,
                false,
                true,
                512,
                256,
                512,
            ),
            256,
        ),
        (
            gemm(
                DType::Q4K,
                DType::Q4K,
                DType::Q6K,
                Activation::SwigluOai,
                false,
                true,
                512,
                256,
                512,
            ),
            256,
        ),
        // A format the fp32 arm has no build for.
        (
            gemm(
                DType::Iq2S,
                DType::Iq2S,
                DType::Iq2S,
                Activation::Silu,
                false,
                false,
                1024,
                512,
                1024,
            ),
            512,
        ),
        // Rows the arm declines: at the small-m ceiling, and widths the tile does not divide.
        (
            gemm(
                DType::Q4K,
                DType::Q4K,
                DType::Q4K,
                Activation::Silu,
                false,
                false,
                1024,
                512,
                64,
            ),
            512,
        ),
        (
            gemm(
                DType::Q4K,
                DType::Q4K,
                DType::Q4K,
                Activation::Silu,
                false,
                false,
                96,
                512,
                1024,
            ),
            512,
        ),
    ];
    let tunings = [
        crate::tuning::tests::fixture_tuning("rx580-gcn-radv"),
        crate::tuning::tests::fixture_tuning("rx7900xtx-radv"),
        crate::tuning::tests::fixture_tuning_env(
            "rx7900xtx-radv",
            &[("INFR_TUNE", "linear.lineup=float")],
        ),
        // `moe.small_m` at the chunk cap's own height: the arm serves nothing taller than itself.
        crate::tuning::tests::fixture_tuning_env(
            "rx580-gcn-radv",
            &[("INFR_TUNE", "moe.small_m=64")],
        ),
    ];
    for tuning in &tunings {
        for (g, gu_width) in &cases {
            assert_eq!(
                moe_experts_kq_fma_ok(tuning, shared, g),
                batched_kq_fma_ok(
                    tuning,
                    shared,
                    g.gate_dtype,
                    g.up_dtype,
                    g.down_dtype,
                    g.act,
                    g.fused_gate_up,
                    g.ungated,
                    g.ne,
                    g.nff,
                    *gu_width,
                    g.rows,
                ),
                "{tuning:?} {g:?}"
            );
        }
    }
    // Too little shared memory for the expert tile: refused whatever the tunings say.
    let small_shared = crate::kernels::native_gemm_kq_fma_expert_shared_bytes(
        crate::kernels::KQ_FMA_EXPERT_BM,
        64,
    ) - 1;
    let (fused, _) = cases[1];
    assert!(!moe_experts_kq_fma_ok(&tunings[0], small_shared, &fused));
    assert!(moe_experts_kq_fma_ok(&tunings[0], shared, &fused));
}
