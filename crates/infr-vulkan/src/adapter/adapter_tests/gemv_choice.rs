//! The GEMV choosers and the int8 decode and multi-row tiers: which rows, widths and dtypes take
//! them.

use super::quant_blocks::q4k;
use super::quant_blocks::q8_0;
use super::*;

/// `mmv_mw.fuse_quant` and `gemm.i8_coopmat_q8` default off and take an override, and
/// `mmv_mrow.prefill_int8` reaches the ordinary-prefill arm of the int8 multi-row gate without
/// moving the verify arm.
#[test]
fn int8_gemv_and_gemm_switches_follow_tuning() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let def = fixture_tuning("unknown");
    assert!(!def.mmv_mw_fuse_quant);
    assert!(!def.gemm_i8_coopmat_q8);
    assert!(mrow_int8_dtype_ok(&def, DType::Q4K, false));

    let on = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mw.fuse_quant=true,gemm.i8_coopmat_q8=true,mmv_mrow.prefill_int8@q4_k=false",
        )],
    );
    assert!(on.mmv_mw_fuse_quant);
    assert!(on.gemm_i8_coopmat_q8);
    assert!(!mrow_int8_dtype_ok(&on, DType::Q4K, false));
    assert!(mrow_int8_dtype_ok(&on, DType::Q6K, false));
    // Verify batches follow `mmv_mw.decode_int8`, not this parameter.
    assert!(mrow_int8_dtype_ok(&on, DType::Q4K, true));
}

/// The fp32 K-quant GEMV is chosen for decode and for an MTP verify batch by ONE predicate,
/// so a verify row and the decode row at its position cannot land on different numerics:
/// wherever the decode row takes the fp32 kernel, a verify batch of every row count up to the
/// multi-row bands' takes the twin, at every output width; and where decode does not, neither
/// does verify. An ordinary prefill batch, a verify batch past the bands and a device with
/// the parameter off take neither.
#[test]
fn kq_fma_decode_and_verify_share_one_choice() {
    use infr_core::DType::{Q4K, Q5K, Q6K, Q8_0};
    let max_verify = MROW_BANDS[MROW16_BAND].max_m;
    for dt in [Q4K, Q6K, Q5K, Q8_0] {
        for in_f in [256usize, 768, 2560, 100, 288] {
            for w_off in [0usize, 256, 96] {
                for breaches in [false, true] {
                    let decode = kq_fma_choice(true, dt, 1, in_f, w_off, false, breaches);
                    let takes = matches!(dt, Q4K | Q6K)
                        && in_f.is_multiple_of(256)
                        && w_off.is_multiple_of(256)
                        && !breaches;
                    let what = format!("{dt:?} in_f {in_f} w_off {w_off} breach {breaches}");
                    assert_eq!(decode, takes.then_some(KqFma::Decode), "{what}");
                    // The flag does not change what a decode row takes.
                    assert_eq!(
                        kq_fma_choice(true, dt, 1, in_f, w_off, true, breaches),
                        decode,
                        "{what}"
                    );
                    for m in 2..=max_verify + 2 {
                        let verify = kq_fma_choice(true, dt, m, in_f, w_off, true, breaches);
                        let want = (takes && m <= max_verify).then_some(KqFma::Verify);
                        assert_eq!(verify, want, "{what} m {m}");
                        assert_eq!(
                            kq_fma_choice(true, dt, m, in_f, w_off, false, breaches),
                            None,
                            "{what} m {m}: an ordinary batch took the verify kernel"
                        );
                    }
                    for m in 1..=max_verify {
                        for verify in [false, true] {
                            assert_eq!(
                                kq_fma_choice(false, dt, m, in_f, w_off, verify, breaches),
                                None,
                                "{what} m {m}: taken with the parameter off"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// `gemv.kq_warp` / `gemv.kq_warp_rows` keeps the same decode+MTP-verify symmetry contract as
/// `kq_fma_choice`: decode and verify agree on every `(dt, nr, in_f, w_off, breaches)` tuple,
/// invalid `nr` values decline both, and turning the flag off declines both.
#[test]
fn kq_warp_decode_and_verify_share_one_choice() {
    use crate::kernels::KqWarpAct::F32;
    use infr_core::DType::{Q4K, Q5K, Q6K, Q8_0};
    let max_verify = MROW_BANDS[MROW16_BAND].max_m;
    for nr in [1usize, 2, 3, 4, 8] {
        for dt in [Q4K, Q6K, Q5K, Q8_0] {
            for in_f in [256usize, 768, 2560, 100, 288] {
                for w_off in [0usize, 256, 96] {
                    for breaches in [false, true] {
                        let decode =
                            kq_warp_choice(true, nr, F32, dt, 1, in_f, w_off, false, breaches);
                        let takes = matches!(nr, 2 | 4)
                            && matches!(dt, Q4K | Q6K)
                            && in_f.is_multiple_of(256)
                            && w_off.is_multiple_of(256)
                            && !breaches;
                        let what =
                            format!("{dt:?} nr {nr} in_f {in_f} w_off {w_off} breach {breaches}");
                        assert_eq!(decode, takes.then_some(KqFma::Decode), "{what}");
                        assert_eq!(
                            kq_warp_choice(true, nr, F32, dt, 1, in_f, w_off, true, breaches),
                            decode,
                            "{what}"
                        );
                        for m in 2..=max_verify + 2 {
                            let verify =
                                kq_warp_choice(true, nr, F32, dt, m, in_f, w_off, true, breaches);
                            let want = (takes && m <= max_verify).then_some(KqFma::Verify);
                            assert_eq!(verify, want, "{what} m {m}");
                            assert_eq!(
                                kq_warp_choice(true, nr, F32, dt, m, in_f, w_off, false, breaches),
                                None,
                                "{what} m {m}: an ordinary batch took the verify kernel"
                            );
                        }
                        for m in 1..=max_verify {
                            for verify in [false, true] {
                                assert_eq!(
                                    kq_warp_choice(
                                        false, nr, F32, dt, m, in_f, w_off, verify, breaches
                                    ),
                                    None,
                                    "{what} m {m}: taken with the parameter off"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// `gemv.kq_warp_act = exp_int8` resolves to int8 only where every int8 decode GEMV could run
/// (an accelerated int8 dot, `kernels.vulkan.mmv`, `mmv_mw.decode_int8` for the format, no
/// `moe_float` graph) and to f32 otherwise; `f32` is never changed. The one resolved format
/// then serves decode and verify alike, for both builds of every format and row count.
#[test]
fn kq_warp_int8_act_resolves_and_serves_decode_and_verify() {
    use crate::kernels::KqWarpAct::{ExpInt8, F32};
    use infr_core::DType::{Q4K, Q5K, Q6K};
    let dot = infr_core::backend::Capabilities {
        i8_dot: true,
        ..Default::default()
    };
    let no_dot = infr_core::backend::Capabilities::default();
    let vk = infr_core::config::VulkanCfg::default();
    let mut vk_no_mmv = vk.clone();
    vk_no_mmv.mmv = false;
    let tune = |s: &str| {
        let full = format!("linear.lineup=auto,{s}");
        crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", &full)])
    };
    let int8 =
        tune("gemv.kq_warp_act=exp_int8,mmv_mw.decode_int8@q4_k=true,mmv_mw.decode_int8@q6_k=true");
    let f32_act =
        tune("gemv.kq_warp_act=f32,mmv_mw.decode_int8@q4_k=true,mmv_mw.decode_int8@q6_k=true");
    let q4_off = tune(
        "gemv.kq_warp_act=exp_int8,mmv_mw.decode_int8@q4_k=false,mmv_mw.decode_int8@q6_k=true",
    );
    assert_eq!(int8.gemv_kq_warp_act, ExpInt8);
    assert_eq!(f32_act.gemv_kq_warp_act, F32);

    for dt in [Q4K, Q6K] {
        assert_eq!(
            kq_warp_act_for(&dot, &vk, &int8, dt, false),
            ExpInt8,
            "{dt:?}"
        );
        assert_eq!(
            kq_warp_act_for(&dot, &vk, &f32_act, dt, false),
            F32,
            "{dt:?}"
        );
        assert_eq!(
            kq_warp_act_for(&no_dot, &vk, &int8, dt, false),
            F32,
            "{dt:?}: no i8 dot"
        );
        assert_eq!(
            kq_warp_act_for(&dot, &vk_no_mmv, &int8, dt, false),
            F32,
            "{dt:?}: no mmv"
        );
        assert_eq!(
            kq_warp_act_for(&dot, &vk, &int8, dt, true),
            F32,
            "{dt:?}: moe_float"
        );
    }
    assert_eq!(
        kq_warp_act_for(&dot, &vk, &q4_off, Q4K, false),
        F32,
        "decode_int8@q4_k off"
    );
    assert_eq!(kq_warp_act_for(&dot, &vk, &q4_off, Q6K, false), ExpInt8);
    // A format `mmv_mw.decode_int8` has no qualifier for has no int8 decode arm.
    assert_eq!(
        kq_warp_act_for(&dot, &vk, &int8, infr_core::DType::F16, false),
        F32
    );
    // One it has (Q5_K) resolves to int8, but only Q4_K and Q6_K have a warp build, in either
    // format, so the choice declines it whichever way the activations go.
    assert_eq!(kq_warp_act_for(&dot, &vk, &int8, Q5K, false), ExpInt8);
    for act in [F32, ExpInt8] {
        assert_eq!(
            kq_warp_choice(true, 2, act, Q5K, 1, 256, 0, false, false),
            None
        );
    }

    let max_verify = MROW_BANDS[MROW16_BAND].max_m;
    for dt in [Q4K, Q6K] {
        for nr in [2usize, 4] {
            let decode = kq_warp_choice(true, nr, ExpInt8, dt, 1, 256, 0, false, false);
            assert_eq!(decode, Some(KqFma::Decode), "{dt:?} nr {nr}");
            assert_eq!(
                kq_warp_choice(true, nr, ExpInt8, dt, 1, 256, 0, true, false),
                decode
            );
            for m in 2..=max_verify + 2 {
                assert_eq!(
                    kq_warp_choice(true, nr, ExpInt8, dt, m, 256, 0, true, false),
                    (m <= max_verify).then_some(KqFma::Verify),
                    "{dt:?} nr {nr} m {m}"
                );
                assert_eq!(
                    kq_warp_choice(true, nr, ExpInt8, dt, m, 256, 0, false, false),
                    None,
                    "{dt:?} nr {nr} m {m}: an ordinary batch took the verify kernel"
                );
            }
        }
    }
}

/// `mmv_mw.q2_warp` shares one decode+MTP-verify predicate (`q2_warp_choice`) across every
/// mode (`off`/`nr2`/`k16_nr1`/`k16_nr2`), dtype, `decode_int8`, `moe_float`, `min_elems`,
/// 64-element `in_f`/`w_off` alignment, and `breaches` combination.
#[test]
fn q2_warp_decode_and_verify_share_one_choice() {
    use crate::kernels::Q2WarpMode;
    use infr_core::DType::{Pq1_0, Pq2_0, Ptq1_0, Q1_0, Q2_0, Q4K, Q6K, Q8_0, Tq1_0};
    let dot = infr_core::backend::Capabilities {
        i8_dot: true,
        ..Default::default()
    };
    let no_dot = infr_core::backend::Capabilities::default();
    let vk = infr_core::config::VulkanCfg::default();
    let mut vk_no_mmv = vk.clone();
    vk_no_mmv.mmv = false;
    let max_verify = MROW_BANDS[MROW16_BAND].max_m;

    for (mode_str, want_mode) in [
        ("off", Q2WarpMode::Off),
        ("nr2", Q2WarpMode::Nr2),
        ("k16_nr1", Q2WarpMode::K16Nr1),
        ("k16_nr2", Q2WarpMode::K16Nr2),
    ] {
        let t = crate::tuning::tests::fixture_tuning_env(
            "unknown",
            &[(
                "INFR_TUNE",
                &format!("linear.lineup=auto,mmv_mw.q2_warp={mode_str},mmv_mw.min_elems=4096"),
            )],
        );
        assert_eq!(t.mmv_q2_warp, want_mode);

        for dt in [Q2_0, Pq2_0, Q1_0, Pq1_0, Tq1_0, Ptq1_0, Q4K, Q6K, Q8_0] {
            for (in_f, out_f) in [
                (64usize, 64usize),
                (128, 64),
                (64, 32),
                (96, 64),
                (192, 65),
                (256, 65),
            ] {
                for w_off in [0usize, 256, 128, 64, 32] {
                    for moe_float in [false, true] {
                        for breaches in [false, true] {
                            let align = match dt {
                                Q2_0 | Pq1_0 => Some(64),
                                Pq2_0 | Q1_0 | Ptq1_0 => Some(128),
                                Tq1_0 => Some(256),
                                _ => None,
                            };
                            let takes = want_mode != Q2WarpMode::Off
                                && align.is_some_and(|a| {
                                    in_f.is_multiple_of(a) && w_off.is_multiple_of(a)
                                })
                                && in_f * out_f >= 4096
                                && !moe_float
                                && !breaches;
                            let what = format!(
                                "mode={mode_str} {dt:?} {in_f}x{out_f} w_off={w_off} \
                                 moe_float={moe_float} breaches={breaches}"
                            );
                            let decode = q2_warp_choice(
                                &dot, &vk, &t, dt, 1, in_f, out_f, w_off, false, moe_float,
                                breaches,
                            );
                            assert_eq!(
                                decode,
                                takes.then_some(Q2Warp::Decode(want_mode)),
                                "{what}"
                            );
                            assert_eq!(
                                q2_warp_choice(
                                    &dot, &vk, &t, dt, 1, in_f, out_f, w_off, true, moe_float,
                                    breaches,
                                ),
                                decode,
                                "{what}"
                            );
                            for m in 2..=max_verify + 2 {
                                let verify = q2_warp_choice(
                                    &dot, &vk, &t, dt, m, in_f, out_f, w_off, true, moe_float,
                                    breaches,
                                );
                                let want =
                                    (takes && m <= max_verify).then_some(Q2Warp::Verify(want_mode));
                                assert_eq!(verify, want, "{what} m={m}");
                                assert_eq!(
                                    q2_warp_choice(
                                        &dot, &vk, &t, dt, m, in_f, out_f, w_off, false, moe_float,
                                        breaches,
                                    ),
                                    None,
                                    "{what} m={m}: ordinary prefill took q2_warp verify"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // `decode_int8@q2_0=false`, `decode_int8@pq2_0=false`, `!caps.i8_dot`, and `!vk.mmv`
    // decline both decode and verify.
    let t_nr2 = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "linear.lineup=auto,mmv_mw.q2_warp=nr2,mmv_mw.min_elems=0",
        )],
    );
    let t_q2_off = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "linear.lineup=auto,mmv_mw.q2_warp=nr2,mmv_mw.min_elems=0,mmv_mw.decode_int8@q2_0=false",
        )],
    );
    let t_pq2_off = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "linear.lineup=auto,mmv_mw.q2_warp=nr2,mmv_mw.min_elems=0,mmv_mw.decode_int8@pq2_0=false",
        )],
    );
    assert_eq!(t_nr2.mmv_q2_warp, Q2WarpMode::Nr2);
    for (m, mtp) in [(1usize, false), (4, true)] {
        for (dt, t_off) in [(Q2_0, &t_q2_off), (Pq2_0, &t_pq2_off)] {
            assert!(
                q2_warp_choice(&dot, &vk, &t_nr2, dt, m, 256, 64, 0, mtp, false, false).is_some()
            );
            assert_eq!(
                q2_warp_choice(&dot, &vk, t_off, dt, m, 256, 64, 0, mtp, false, false),
                None,
                "{dt:?} m={m}: decode_int8=false must decline q2_warp"
            );
            assert_eq!(
                q2_warp_choice(&no_dot, &vk, &t_nr2, dt, m, 256, 64, 0, mtp, false, false),
                None,
                "{dt:?} m={m}: !caps.i8_dot must decline q2_warp"
            );
            assert_eq!(
                q2_warp_choice(
                    &dot, &vk_no_mmv, &t_nr2, dt, m, 256, 64, 0, mtp, false, false
                ),
                None,
                "{dt:?} m={m}: !vk.mmv must decline q2_warp"
            );
        }
    }
}

/// The mrow m-ladder moved to the shared `infr_core::tier` policy (candidate F): the two
/// configured bands must reproduce the OLD inline row/width expressions exactly, for every
/// (m, out_f) either could see. A band edit that changes a routing decision fails here.
#[test]
fn mrow_bands_match_inline_formula() {
    use infr_core::tier::{LinearTier, linear_tier};
    // The pre-extraction expressions, verbatim.
    let old_mrow =
        |m: usize, out_f: usize| (2..=4).contains(&m) || ((5..=8).contains(&m) && out_f <= 65536);
    let old_mrow16 = |m: usize, out_f: usize| (9..=16).contains(&m) && out_f <= 65536;
    for m in 0usize..=24 {
        for &out_f in &[
            1usize, 64, 4096, 8191, 8192, 8193, 9216, 24576, 65536, 151_936,
        ] {
            let tier = linear_tier(m, out_f, &MROW_BANDS);
            assert_eq!(
                tier == LinearTier::MultiRow { band: MROW_BAND },
                old_mrow(m, out_f),
                "mrow band m={m} out_f={out_f}"
            );
            assert_eq!(
                tier == LinearTier::MultiRow { band: MROW16_BAND },
                old_mrow16(m, out_f),
                "mrow16 band m={m} out_f={out_f}"
            );
            // m == 1 is the decode GEMV on every width — never a band.
            assert_eq!(m == 1, tier == LinearTier::Decode, "decode m={m}");
        }
    }
}

/// No band hands a kernel more rows than it is built for, which the recorder would refuse. The
/// first band takes either arm, so both kernels' limits bound it.
#[test]
fn mrow_bands_stay_within_the_kernel_row_limits() {
    use crate::recorder::{GEMV_MROW_ROWS, MMV_MROW_M16_ROWS, MMV_MROW_ROWS};
    assert!(MROW_BANDS[MROW_BAND].max_m <= GEMV_MROW_ROWS.min(MMV_MROW_ROWS));
    assert!(MROW_BANDS[MROW16_BAND].max_m <= MMV_MROW_M16_ROWS);
}

/// THE symmetry invariant (the Q5_K token-divergence bug class, guarded at the policy level):
/// for EVERY dtype, the m=1 DECODE tier (`mmv_mw.decode_int8`) and the m>=3 MTP-VERIFY
/// tier (`mrow_int8_dtype_ok(.., verify: true)`) must agree on EVERY (vendor × setting)
/// combination — int8 in both streams or in neither. A dtype that is int8 in one stream and
/// f32-exact in the other flips the occasional greedy argmax between the spec and non-spec
/// streams (this is precisely how the Q5_K attempt broke `mtp_spec_matches_target_only_greedy`,
/// and how the pre-split code's unconditional Q4_K/Q6_K/IQ4_XS mrow tier could have too — see
/// `mrow_int8_dtype_ok`'s doc).
///
/// This is the NEW, stronger invariant post-split: unlike the old test, NO dtype is exempt —
/// `verify` no longer has an unconditional arm for Q4_K/Q6_K/IQ4_XS. ORDINARY prefill (verify:
/// false) is intentionally NOT covered by this loop: it is not held to decode's bits, so it is
/// checked separately below against `mmv_mrow.prefill_int8`'s default instead.
///
/// EVERY dtype with an int8 mrow build must be listed in `POLICY_DTYPES` — the k-quants, IQ4_XS,
/// and the legacy 32-block family.
const POLICY_DTYPES: [DType; 18] = [
    DType::Q2K,
    DType::Q3K,
    DType::Q4K,
    DType::Q5K,
    DType::Q6K,
    DType::Iq4Xs,
    DType::Q8_0,
    DType::Q4_0,
    DType::Q5_0,
    DType::Q4_1,
    DType::Q5_1,
    DType::Iq4Nl,
    DType::Q2_0,
    DType::Pq2_0,
    DType::Q1_0,
    DType::Pq1_0,
    DType::Tq1_0,
    DType::Ptq1_0,
];

#[test]
fn int8_decode_and_mrow_tiers_agree_on_policy_dtypes() {
    // The two vendors differ where the hardware does: wave64 RDNA3 against SIMD8/16 Arc, whose
    // preferred decode subgroup is 16. Identical literals would make every "intel" assertion
    // below a repeat of the "amd" one; distinct ones are what show the policy really is
    // unified rather than keyed, somewhere, off the subgroup.
    let amd = infr_core::backend::Capabilities {
        i8_dot: true,
        subgroup_min: 32,
        subgroup_max: 64,
        sg_pref: 64,
        ..Default::default()
    };
    let intel = infr_core::backend::Capabilities {
        i8_dot: true,
        subgroup_min: 8,
        subgroup_max: 32,
        sg_pref: 16,
        integrated: true,
        ..Default::default()
    };
    // A device without packed int8 dot: the one capability the mmv_mw tier does key off.
    let no_dp4a = infr_core::backend::Capabilities {
        i8_dot: false,
        ..intel.clone()
    };
    // `mmv_mw.decode_int8` at its defaults, every format on, and every format off. A VALUE per
    // sweep step — no process env, no guard, no serialization needed. The decode set reads
    // no capability, so one device's tuning serves both vendors.
    let set = |v: &str| {
        let tune = format!("linear.lineup=auto,mmv_mw.decode_int8={v}");
        crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", &tune)])
    };
    let settings = [
        (
            "default",
            crate::tuning::tests::fixture_tuning_env(
                "unknown",
                &[("INFR_TUNE", "linear.lineup=auto")],
            ),
        ),
        ("true", set("true")),
        ("false", set("false")),
    ];
    for (setting, t) in &settings {
        for dt in POLICY_DTYPES {
            let decode_int8 = t.mmv_decode_int8(dt);
            let verify_int8 = mrow_int8_dtype_ok(t, dt, true);
            assert_eq!(
                decode_int8, verify_int8,
                "decode_int8={setting} {dt:?}: decode int8={decode_int8} but MTP-verify \
                 int8={verify_int8} — ASYMMETRIC (the Q5_K bug class)"
            );
            // By default, ordinary prefill is never more conservative than MTP-verify (the
            // decode set's default is a subset of the prefill set's) — prefill is not held
            // to decode's bits, so it is equal or more permissive. An override can make it stricter.
            let prefill_int8 = mrow_int8_dtype_ok(t, dt, false);
            assert!(
                prefill_int8 || !verify_int8,
                "decode_int8={setting} {dt:?}: verify int8={verify_int8} but prefill \
                 int8={prefill_int8} — prefill is stricter than verify, backwards"
            );
        }
    }
    // The rest of the assertions are on the SHIPPING default.
    let t = &settings[0].1;
    // The shipping generic default: all 13 `MMV_MW_DTYPES` (including IQ4_XS) are ON in both
    // decode and verify.
    for dt in POLICY_DTYPES {
        assert!(t.mmv_decode_int8(dt), "{dt:?} decode");
        assert!(mrow_int8_dtype_ok(t, dt, true), "{dt:?} verify");
    }
    // Every dtype's ORDINARY PREFILL is on by default (`mmv_mrow.prefill_int8`) regardless of
    // the decode/verify policy above — this is the actual point of the split: prefill has no
    // partner to protect.
    for (setting, t) in &settings {
        for dt in POLICY_DTYPES {
            assert!(
                mrow_int8_dtype_ok(t, dt, false),
                "decode_int8={setting} {dt:?} ordinary-prefill mrow must stay on"
            );
        }
    }
    // The int8 decode tier itself, at a projection-sized GEMV: both vendors are offered it for
    // the same formats, and the device without dp4a is offered none — the f32 path — even
    // though the dtype is on the decode list.
    let (in_f, out_f) = (4096, 4096);
    let mut offered = 0;
    for dt in POLICY_DTYPES {
        let pick = mmv_mw_choice(&amd, t, dt, in_f, out_f, false);
        assert_eq!(
            pick,
            mmv_mw_choice(&intel, t, dt, in_f, out_f, false),
            "{dt:?}: the int8 decode tier differs by vendor"
        );
        assert!(
            !mmv_mw_choice(&no_dp4a, t, dt, in_f, out_f, false),
            "{dt:?}: an int8 GEMV offered to a device without packed int8 dot"
        );
        offered += usize::from(pick);
    }
    assert!(
        offered > 0,
        "no dtype reached the int8 tier — the comparison above proved nothing"
    );
    // Every format off: no format reaches the tier, on either vendor.
    for dt in POLICY_DTYPES {
        for caps in [&amd, &intel] {
            assert!(!mmv_mw_choice(caps, &settings[2].1, dt, in_f, out_f, false));
        }
    }
}

/// `mmv_mw_choice` honors `mmv_mw.min_elems`: the shipped `0` default admits small shapes
/// (while still enforcing `caps.i8_dot`, dtype policy, and `in_f % 32 == 0`), an override to
/// `2 << 20` declines smaller projections (e.g. `1024x1024` / `1152x1152`) and admits
/// `>= 2 << 20` (`2048x1024`), and `max` declines even large projections.
#[test]
fn mmv_mw_choice_follows_min_elems() {
    let dot = nc_caps(true);
    let no_dot = nc_caps(false);

    let def =
        crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", "linear.lineup=auto")]);
    assert_eq!(def.mmv_mw_min_elems, 0);
    assert!(mmv_mw_choice(&dot, &def, DType::Q4K, 1024, 1024, false));
    assert!(mmv_mw_choice(&dot, &def, DType::Q4K, 1152, 1152, false));
    assert!(mmv_mw_choice(&dot, &def, DType::Q4K, 256, 256, false));
    assert!(
        !mmv_mw_choice(&dot, &def, DType::Q4K, 1000, 1024, false),
        "in_f % 32 != 0 must stay off even at min_elems=0"
    );
    assert!(
        !mmv_mw_choice(&no_dot, &def, DType::Q4K, 1024, 1024, false),
        "no i8_dot must stay off even at min_elems=0"
    );
    let zero_q8_off = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "linear.lineup=auto,mmv_mw.decode_int8@q8_0=false",
        )],
    );
    assert!(
        !mmv_mw_choice(&dot, &zero_q8_off, DType::Q8_0, 1024, 1024, false),
        "disabled decode dtype must stay off even at min_elems=0"
    );

    let floored = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "linear.lineup=auto,mmv_mw.min_elems=2097152")],
    );
    assert_eq!(floored.mmv_mw_min_elems, 2 << 20);
    assert!(!mmv_mw_choice(
        &dot,
        &floored,
        DType::Q4K,
        1024,
        1024,
        false
    ));
    assert!(!mmv_mw_choice(
        &dot,
        &floored,
        DType::Q4K,
        1152,
        1152,
        false
    ));
    assert!(mmv_mw_choice(&dot, &floored, DType::Q4K, 2048, 1024, false));
    assert!(mmv_mw_choice(&dot, &floored, DType::Q4K, 1024, 2048, false));

    let cap_max = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mw.min_elems=max")],
    );
    assert_eq!(cap_max.mmv_mw_min_elems, usize::MAX);
    assert!(!mmv_mw_choice(
        &dot,
        &cap_max,
        DType::Q4K,
        4096,
        4096,
        false
    ));
}

/// The resolved tuning set of the local integrated GPU (`true`) or the local discrete one.
fn tuned_for(integrated: bool) -> crate::tuning::Tuning {
    crate::tuning::tests::fixture_tuning(if integrated {
        "raphael-igpu-amdwin"
    } else {
        "rx7900xtx-amdwin"
    })
}

/// [`crate::recorder::MmvO4`] on the local integrated GPU (`true`) or the discrete one.
fn o4_of(integrated: bool) -> crate::recorder::MmvO4 {
    crate::recorder::MmvO4::of(&tuned_for(integrated))
}

/// The decode tier offers the int8 mrow kernel only when the EXACT build the recorder will
/// request exists: for every int8 decode dtype, layout knob and residual flag, on a discrete
/// and an integrated device, a `true` from `mmv_mw_choice` must name a variant
/// `mmv_mrow_variant` can load. The residual twins now cover every layout (not only `mmv_mrow.m4`),
/// so a fused decode under `mmv_mrow.m4=false` is offered and must resolve too.
#[test]
fn mmv_choice_offers_only_built_variants() {
    let mut checked_res = 0;
    for integrated in [false, true] {
        let caps = infr_core::backend::Capabilities {
            i8_dot: true,
            integrated,
            ..Default::default()
        };
        for &dt in &POLICY_DTYPES {
            for m4 in [false, true] {
                for o4 in [false, true] {
                    for res in [false, true] {
                        for in_f in [1024usize, 4096] {
                            let out_f = 4096;
                            let mut t = crate::tuning::tests::fixture_tuning_env(
                                if integrated {
                                    "raphael-igpu-amdwin"
                                } else {
                                    "rx7900xtx-amdwin"
                                },
                                &[("INFR_TUNE", "mmv_mw.decode_int8=true")],
                            );
                            t.mmv_mrow_m4 = m4;
                            if !o4 {
                                t.mmv_o4_max_in_f = 0;
                                t.mmv_o4_all_widths = false;
                            }
                            let offered = mmv_mw_choice(&caps, &t, dt, in_f, out_f, res);
                            let built = crate::recorder::mmv_mrow_variant(
                                dt,
                                1,
                                in_f,
                                res,
                                crate::recorder::MmvO4::of(&t),
                            )
                            .is_some();
                            if offered {
                                assert!(
                                    built,
                                    "{dt:?} integrated={integrated} m4={m4} o4={o4} \
                                     res={res} in_f={in_f}: offered a variant the recorder \
                                     has no build for"
                                );
                            }
                            if res && !m4 {
                                assert!(
                                    built,
                                    "{dt:?} integrated={integrated} m4={m4} o4={o4} \
                                     res={res} in_f={in_f}: no residual variant outside mmv_mrow.m4"
                                );
                                checked_res += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        checked_res > 0,
        "no fused decode was checked under mmv_mrow.m4=false — the check above never ran"
    );
}

/// An integrated GPU asks for the four-output (`o4`) int8 GEMV builds at every width, where a
/// discrete one asks for them only below 2048 wide; the m=2..16 tier gates on the plain build
/// alone and `linear_mmv_mrow_at` panics on a missing variant. So for every dtype with an int8
/// mrow build, every layout knob, width class and row tier an integrated device can reach, the
/// SPIR-V lookup must succeed; a fused-residual build must exist wherever the discrete device
/// at the same knobs has one; and the FUSE_QUANT table must cover every dtype it covers at all.
#[test]
fn integrated_mmv_selection_finds_every_build() {
    use crate::recorder::{mmv_mrow_fuseq_variant, mmv_mrow_variant};
    let mut o4_wide = 0;
    let mut fuseq = 0;
    for &dt in &POLICY_DTYPES {
        assert!(
            crate::kernels::native_mmv_mrow_kernel_name(dt).is_some(),
            "{dt:?} is listed in POLICY_DTYPES but has no int8 mrow build"
        );
        for m4 in [false, true] {
            for o4 in [false, true] {
                let mut o4_igpu = o4_of(true);
                let mut o4_dgpu = o4_of(false);
                o4_igpu.m4 = m4;
                o4_dgpu.m4 = m4;
                if !o4 {
                    o4_igpu.max_in_f = 0;
                    o4_igpu.all_widths = false;
                    o4_dgpu.max_in_f = 0;
                    o4_dgpu.all_widths = false;
                }
                // Below, at and above the width where a discrete GPU drops the `o4` build.
                for in_f in [1024usize, 2048, 4096] {
                    for rows in 1..=16 {
                        let Some((name, _, outs)) =
                            mmv_mrow_variant(dt, rows, in_f, false, o4_igpu)
                        else {
                            panic!(
                                "{dt:?} m4={m4} o4={o4} in_f={in_f} rows={rows}: no int8 \
                                 mrow build for an integrated device"
                            );
                        };
                        if o4 && in_f >= 2048 && rows <= 8 {
                            assert_eq!(outs, 4, "{name}: integrated took a two-output build");
                            o4_wide += 1;
                        }
                    }
                    let res_integrated = mmv_mrow_variant(dt, 1, in_f, true, o4_igpu).is_some();
                    let res_discrete = mmv_mrow_variant(dt, 1, in_f, true, o4_dgpu).is_some();
                    assert_eq!(
                        res_integrated, res_discrete,
                        "{dt:?} m4={m4} o4={o4} in_f={in_f}: the fused-residual build \
                         differs between an integrated and a discrete device"
                    );
                    for res in [false, true] {
                        if crate::kernels::native_mmv_mrow_variant_fuseq_spv(dt, false, true, res)
                            .is_some()
                        {
                            assert!(
                                mmv_mrow_fuseq_variant(dt, in_f, res, o4_igpu).is_some(),
                                "{dt:?} o4={o4} in_f={in_f} res={res}: no FUSE_QUANT build \
                                 for an integrated device"
                            );
                            fuseq += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(o4_wide > 0, "no wide integrated lookup took the o4 build");
    assert!(
        fuseq > 0,
        "no dtype has a FUSE_QUANT build — that check never ran"
    );
}

/// `mmv_mrow.q4k_packed_meta` swaps in the packed-metadata twin for every Q4_K and Q5_K
/// `native_mmv_mrow` build: both output layouts, both row caps, fused residual, `_m16`, and
/// `FUSE_QUANT`. Everywhere else — the parameter off or another dtype — the selection is the
/// one the parameter-off lookup makes.
#[test]
fn mmv_q4k_meta_selects_the_packed_twin() {
    use crate::recorder::{MmvO4, mmv_mrow_fuseq_variant, mmv_mrow_variant};
    let mut packed = std::collections::BTreeSet::new();
    let mut packed_m16 = std::collections::BTreeSet::new();
    let mut packed_fuseq = std::collections::BTreeSet::new();
    for integrated in [false, true] {
        // Resolved once: it reads a whole device fixture.
        let o4_base = o4_of(integrated);
        for &dt in &POLICY_DTYPES {
            for m4 in [false, true] {
                for res in [false, true] {
                    for in_f in [1024usize, 4096] {
                        for rows in 1..=16 {
                            let pick = |meta| {
                                let o4 = MmvO4 {
                                    m4,
                                    q4k_packed_meta: meta,
                                    ..o4_base
                                };
                                mmv_mrow_variant(dt, rows, in_f, res, o4)
                                    .map(|(n, _, outs)| (n, outs))
                            };
                            let (scalar, on) = (pick(false), pick(true));
                            let row_m4 = m4 && rows <= 4;
                            let is_k45 = matches!(dt, DType::Q4K | DType::Q5K);
                            let has_twin = is_k45 && scalar.is_some();
                            let at = format!(
                                "{dt:?} integrated={integrated} m4={m4} res={res} \
                                 in_f={in_f} rows={rows}"
                            );
                            if has_twin {
                                let (s, outs) = scalar.unwrap();
                                let want = format!("{s}_packed_meta");
                                assert_eq!(
                                    on.map(|(n, o)| (n.to_string(), o)),
                                    Some((want, outs)),
                                    "{at}: the parameter did not select the packed twin"
                                );
                                if rows > 8 {
                                    packed_m16.insert(format!("{dt:?}"));
                                } else {
                                    packed.insert((format!("{dt:?}"), outs, row_m4, res));
                                }
                            } else {
                                assert_eq!(
                                    on, scalar,
                                    "{at}: the parameter changed a build with no twin"
                                );
                            }
                            if let Some((n, _)) = scalar {
                                assert!(
                                    !n.ends_with("_packed_meta"),
                                    "{at}: the parameter off selected {n}"
                                );
                            }
                        }
                        // FUSE_QUANT builds (Q4_K has packed twins, Q6_K does not).
                        let pick_fq = |meta| {
                            let o4 = MmvO4 {
                                q4k_packed_meta: meta,
                                ..o4_base
                            };
                            mmv_mrow_fuseq_variant(dt, in_f, res, o4).map(|(n, _, outs)| (n, outs))
                        };
                        let (fq_scalar, fq_on) = (pick_fq(false), pick_fq(true));
                        if dt == DType::Q4K {
                            let (s, outs) = fq_scalar.unwrap();
                            let want = format!("{s}_packed_meta");
                            assert_eq!(
                                fq_on.map(|(n, o)| (n.to_string(), o)),
                                Some((want, outs)),
                                "{dt:?} fuseq integrated={integrated} res={res} in_f={in_f}"
                            );
                            packed_fuseq.insert((outs, res));
                        } else {
                            assert_eq!(fq_on, fq_scalar);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        packed.len(),
        16,
        "expected all 16 (dtype, outs, m4, res) Q4_K/Q5_K packed twins, got {packed:?}"
    );
    assert_eq!(
        packed_m16.into_iter().collect::<Vec<_>>(),
        ["Q4K", "Q5K"],
        "expected Q4_K and Q5_K _m16 packed twins"
    );
    assert_eq!(
        packed_fuseq.into_iter().collect::<Vec<_>>(),
        [(2, false), (2, true), (4, false), (4, true)],
        "expected all 4 Q4_K FUSE_QUANT packed twins"
    );
}

/// `mmv_mrow.m1_decode` swaps the one-row build in for a one-row dispatch of Q4_K or Q6_K, in the
/// same layout, header and residual form, and changes no other pick: not more rows, not another
/// format, and nothing with `mmv_mrow.m4` off.
#[test]
fn mmv_m1_decode_selects_the_one_row_twin() {
    use crate::recorder::{MmvO4, mmv_mrow_variant};
    let mut one_row = std::collections::BTreeSet::new();
    // Resolved once per device: each reads a whole device fixture.
    let o4_bases = [false, true].map(o4_of);
    for knobs in 0..16u32 {
        let [integrated, mmv_m4, res, meta] = [1, 2, 4, 8].map(|bit| knobs & bit != 0);
        let o4_base = o4_bases[usize::from(integrated)];
        for &dt in &POLICY_DTYPES {
            for (in_f, rows) in [1024usize, 4096]
                .into_iter()
                .flat_map(|k| (1..=16).map(move |r| (k, r)))
            {
                let pick = |m1_decode| {
                    let o4 = MmvO4 {
                        m4: mmv_m4,
                        q4k_packed_meta: meta,
                        m1_decode,
                        ..o4_base
                    };
                    mmv_mrow_variant(dt, rows, in_f, res, o4).map(|(n, _, outs)| (n, outs))
                };
                let (off, on) = (pick(false), pick(true));
                let at = format!("{dt:?} knobs={knobs:#b} in_f={in_f} rows={rows}");
                if rows == 1 && mmv_m4 && matches!(dt, DType::Q4K | DType::Q6K) {
                    let (four, outs) = off.expect("a four-row build");
                    let want = four.replace("_m4", "_m1");
                    assert_ne!(four, want, "{at}");
                    assert_eq!(on, Some((want.as_str(), outs)), "{at}");
                    one_row.insert(want);
                } else {
                    assert_eq!(on, off, "{at}");
                }
            }
        }
    }
    assert_eq!(one_row.len(), 12, "{one_row:?}");
}

/// Who gets the packed-metadata build: on by default across every device class (even with
/// `INFR_TUNE_ROWS=0`), and toggled either way round when `mmv_mrow.q4k_packed_meta` is set.
#[test]
fn mmv_q4k_packed_meta_default_and_overrides() {
    use crate::tuning::tests::fixture_tuning_env;
    const IGPU: &str = "raphael-igpu-amdwin";
    const DGPU: &str = "rx7900xtx-amdwin";
    const INTEL_IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    // A Q4_K decode GEMV that takes the four-output build on both device classes.
    let name = |t: &crate::tuning::Tuning| {
        crate::recorder::mmv_mrow_variant(DType::Q4K, 1, 1024, false, crate::recorder::MmvO4::of(t))
            .map(|(n, _, _)| n)
    };
    // (fixture, environment layer, the parameter it should resolve to)
    type Case = (&'static str, &'static [(&'static str, &'static str)], bool);
    let cases: [Case; 7] = [
        (IGPU, &[], true),
        (DGPU, &[], true),
        (INTEL_IGPU, &[], true),
        (MX550, &[], true),
        (IGPU, &[("INFR_TUNE_ROWS", "0")], true),
        (
            IGPU,
            &[("INFR_TUNE", "mmv_mrow.q4k_packed_meta=false")],
            false,
        ),
        (
            DGPU,
            &[("INFR_TUNE", "mmv_mrow.q4k_packed_meta=true")],
            true,
        ),
    ];
    for (id, env, want) in cases {
        let t = fixture_tuning_env(id, env);
        assert_eq!(
            t.mmv_q4k_packed_meta, want,
            "{id} {env:?}: resolved parameter"
        );
        let want_name = if want {
            "native_mmv_mrow_q4k_o4_m4_packed_meta"
        } else {
            "native_mmv_mrow_q4k_o4_m4"
        };
        assert_eq!(name(&t), Some(want_name), "{id} {env:?}: selected build");
    }
}

/// A recorded dispatch: its kernel and its grid.
type Dispatch = (&'static str, [u32; 3]);

/// Lowers a `Linear` of weight `dt` with 16 outputs (Qwen3.5's `ssm_alpha`) at each of `rows`, with
/// `mmv_mrow.untiled_int8` as given and `pins` on top, and returns the backend with the int8
/// multi-row GEMV dispatches the recorder was asked for, one list per row count. `None` skips. The
/// route is the `Linear`'s own lowering, so a predicate that returns no chunk shows here, not only
/// in `untiled_int8_chunk`'s tests.
fn untiled_linear_dispatches(
    dt: DType,
    untiled_int8: bool,
    pins: &[(&str, &str)],
    rows: &[usize],
) -> Option<(VulkanBackend, Vec<Vec<Dispatch>>)> {
    let (in_f, out_f) = (UNTILED_IN_F, UNTILED_OUT_F);
    let w: Vec<f32> = (0..in_f * out_f)
        .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
        .collect();
    let wq = match dt {
        DType::Q8_0 => q8_0(&w),
        DType::Q4K => q4k(&w),
        other => panic!("no weights for {other:?}"),
    };
    let mut cfg = crate::test_config();
    let tune = &mut cfg.kernels.vulkan.tune;
    tune.pin("mmv_mrow.min_elems", "0");
    tune.pin("mmv_mrow.min_m", "2");
    // The fp32 K-quant tile's demotion would otherwise take the route off, and the callers' chunk
    // and build names assume the m16 band's height.
    tune.pin("gemm.kq_fma", "false");
    tune.pin("mmv_mrow.max_m", "16");
    tune.pin(
        "mmv_mrow.untiled_int8",
        if untiled_int8 { "true" } else { "false" },
    );
    for &(key, value) in pins {
        tune.pin(key, value);
    }
    let be_ = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))?;
    if !be_.caps().i8_dot {
        infr_testkit::note_skip(&"device lacks accelerated int8 dot");
        return None;
    }
    let lists = rows
        .iter()
        .map(|&m| {
            let mut g = Graph::new();
            let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
            let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
            let yi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
            g.push(Op::Linear {
                x: xi,
                weight: wi,
                dst: yi,
                m: m as u32,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            let x: Vec<f32> = (0..m * in_f).map(|i| (i as f32 * 0.013).cos()).collect();
            let xb = be_.alloc(m * in_f * 4, BufferUsage::Activations).unwrap();
            be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
            let wb = be_.alloc(wq.len(), BufferUsage::Weights).unwrap();
            be_.upload(wb.as_ref(), &wq).unwrap();
            let yb = be_.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
            let plan = be_.compile(&g).unwrap();
            let mut bind = Bindings::new();
            bind.bind(xi, xb.as_ref());
            bind.bind(wi, wb.as_ref());
            bind.bind(yi, yb.as_ref());
            let (res, mut grids) =
                crate::recorder::capture_test_grids(|| be_.execute(plan.as_ref(), &bind));
            res.unwrap();
            grids.retain(|(name, _)| name.starts_with("native_mmv_mrow"));
            grids
        })
        .collect();
    Some((be_, lists))
}

const UNTILED_IN_F: usize = 1024;
const UNTILED_OUT_F: usize = 16;

/// With `mmv_mrow.untiled_int8` on, a Q8_0 `Linear` of 34 or 33 rows runs the row-tile build of the
/// int8 multi-row GEMV once, its two-code twin where `gemm.mmq_lo` is on, over a grid of two full
/// 16-row tiles and a short one; with it off, no such dispatch is recorded.
#[test]
#[ignore = "requires a Vulkan GPU with an accelerated int8 dot"]
fn an_untiled_q8_linear_dispatches_the_int8_gemv_once() {
    for (untiled_int8, lo) in [(true, false), (true, true), (false, false), (false, true)] {
        let pins = [("gemm.mmq_lo", if lo { "true" } else { "false" })];
        let Some((_, lists)) =
            untiled_linear_dispatches(DType::Q8_0, untiled_int8, &pins, &[34, 33])
        else {
            return;
        };
        let name = if lo {
            "native_mmv_mrow_q8_0_m16_rt_lo"
        } else {
            "native_mmv_mrow_q8_0_m16_rt"
        };
        // Three tiles of 16 outputs, two to a workgroup.
        let want = [(name, [3 * 8, 1, 1])];
        for got in lists {
            assert_eq!(got, &want[..usize::from(untiled_int8)], "two codes: {lo}");
        }
    }
}

/// With `mmv_mrow.untiled_int8` on, a `Linear` of a format without a row-tile build runs the int8
/// multi-row GEMV once per chunk of `mmv_mrow.max_m` rows (two full chunks and a tail of two or of
/// one row), each with the grid and the build `mmv_mrow_variant` gives its row count; with it off,
/// no such dispatch is recorded.
#[test]
#[ignore = "requires a Vulkan GPU with an accelerated int8 dot"]
fn an_untiled_linear_without_a_row_tile_build_runs_in_chunks() {
    let dt = DType::Q4K;
    let tails = [2usize, 1];
    for untiled_int8 in [true, false] {
        let Some((be_, lists)) =
            untiled_linear_dispatches(dt, untiled_int8, &[], &tails.map(|t| 32 + t))
        else {
            return;
        };
        let o4 = crate::recorder::MmvO4::of(be_.tuning());
        for (got, tail) in lists.into_iter().zip(tails) {
            if !untiled_int8 {
                assert!(got.is_empty(), "tail {tail}: {got:?} with the route off");
                continue;
            }
            let want = [16, 16, tail].map(|rows| {
                let (name, _, outs) =
                    crate::recorder::mmv_mrow_variant(dt, rows, UNTILED_IN_F, false, o4)
                        .expect("an int8 build for every chunk's row count");
                (name, [(UNTILED_OUT_F as u32).div_ceil(outs), 1, 1])
            });
            assert_eq!(got, want, "tail {tail}: chunk dispatches");
            // The full chunks are the m16 build, the tail is not.
            assert!(want[0].0.contains("_m16"), "{want:?}");
            assert!(!want[2].0.contains("_m16"), "{want:?}");
        }
    }
}

/// Lowers `Linear`s of up to [`MMV_MROW_M16_ROWS`] rows, with and without a fused residual and
/// past the multi-row bands in chunks, and reads back the width each dispatch's pipeline was
/// created with: past [`MMV_MROW_ROWS`] rows an ordinary graph takes `mmv_mrow.m16_width`, while a
/// verify graph of any height, the row-tile build and every shorter dispatch take
/// `device.sg_pref`. One backend runs the verify and the ordinary graph in each order, so one name
/// holds a pipeline of each width.
#[test]
#[ignore = "requires a Vulkan GPU with an accelerated int8 dot and two pinnable subgroup widths"]
fn an_int8_gemv_past_eight_rows_takes_its_own_width_except_in_a_verify_batch() {
    use crate::recorder::{MMV_MROW_M16_ROWS, MMV_MROW_ROWS};
    let in_f = 1024usize;
    let w: Vec<f32> = (0..in_f * 64)
        .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
        .collect();
    let x: Vec<f32> = (0..(2 * MMV_MROW_M16_ROWS + 2) * in_f)
        .map(|i| (i as f32 * 0.013).cos())
        .collect();
    let Some(probe) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(
        std::sync::Arc::new(crate::test_config()),
    )) else {
        return;
    };
    let facts = &probe.tuning_report().device;
    let pinnable = facts.subgroup_min..=facts.subgroup_max;
    // `device.sg_pref` takes 16 or 32; the other parameter gets the narrowest other width, so
    // that neither can pass for the other.
    let sg = if pinnable.contains(&16) { 16 } else { 32 };
    let other = [8, 16, 32, 64]
        .into_iter()
        .find(|w| *w != sg && pinnable.contains(w));
    let (Some(own), true, false) = (other, probe.caps().i8_dot, facts.wave64) else {
        eprintln!("skip: device lacks the int8 dot or two pinnable widths");
        return;
    };
    drop(probe);
    // (weight, rows, outputs, fused residual, `gemm.mmq_lo`, the dispatches' rows; none for the
    // row-tile build, whose two-code twin `gemm.mmq_lo` picks). Q8_0 has a row-tile build, so the
    // chunked cases are Q4_K's.
    type Case = (DType, usize, usize, bool, bool, &'static [usize]);
    const R: usize = MMV_MROW_ROWS;
    const R16: usize = MMV_MROW_M16_ROWS;
    let cases: [Case; 9] = [
        (DType::Q8_0, R, 64, false, false, &[R]),
        (DType::Q8_0, R + 1, 64, false, false, &[R + 1]),
        (DType::Q8_0, R16, 64, false, false, &[R16]),
        (DType::Q8_0, R + 1, 64, true, false, &[R + 1]),
        (DType::Q4K, 2 * R16 + 2, 16, false, false, &[R16, R16, 2]),
        (DType::Q4K, 2 * R16 + 1, 16, false, false, &[R16, R16, 1]),
        (DType::Q4K, R16 + 11, 16, false, false, &[R16, 11]),
        (DType::Q8_0, 2 * R16 + 2, 16, false, false, &[]),
        (DType::Q8_0, 2 * R16 + 2, 16, false, true, &[]),
    ];
    for (dt, m, out_f, residual, lo, dispatched) in cases {
        for order in [[false, true], [true, false]] {
            let mut cfg = crate::test_config();
            for (key, value) in [
                ("mmv_mrow.min_elems", "0"),
                ("mmv_mrow.min_m", "2"),
                ("mmv_mrow.max_m", &MMV_MROW_M16_ROWS.to_string()),
                ("mmv_mrow.untiled_int8", "true"),
                ("mmv_mw.decode_int8", "true"),
                ("gemm.kq_fma", "false"),
                ("gemm.mmq_lo", if lo { "true" } else { "false" }),
            ] {
                cfg.kernels.vulkan.tune.pin(key, value);
            }
            cfg.kernels
                .vulkan
                .tune
                .pin("device.sg_pref", &sg.to_string());
            cfg.kernels
                .vulkan
                .tune
                .pin("mmv_mrow.m16_width", &own.to_string());
            cfg.kernels.vulkan.fuse_add = true;
            let be_ =
                VulkanBackend::new_with(std::sync::Arc::new(cfg)).expect("VulkanBackend::new_with");
            let mut want = std::collections::BTreeMap::<_, std::collections::BTreeSet<_>>::new();
            for verify in order {
                let mut g = Graph::new();
                g.mtp_verify = verify;
                let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
                let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
                let ri = residual.then(|| g.input(TensorDesc::new(vec![m, out_f], DType::F32)));
                let dst = TensorDesc::new(vec![m, out_f], DType::F32);
                let yi = if residual {
                    g.internal(dst.clone())
                } else {
                    g.output(dst.clone())
                };
                g.push(Op::Linear {
                    x: xi,
                    weight: wi,
                    dst: yi,
                    m: m as u32,
                    in_f: in_f as u32,
                    out_f: out_f as u32,
                    w_off: 0,
                });
                let sum = ri.map(|r| {
                    let sum = g.output(dst);
                    g.push(Op::Add {
                        a: yi,
                        b: r,
                        dst: sum,
                        n: (m * out_f) as u32,
                    });
                    sum
                });
                let upload = |bytes: &[u8], usage| {
                    let b = be_.alloc(bytes.len(), usage).unwrap();
                    be_.upload(b.as_ref(), bytes).unwrap();
                    b
                };
                let xb = upload(
                    bytemuck::cast_slice(&x[..m * in_f]),
                    BufferUsage::Activations,
                );
                let weights = &w[..out_f * in_f];
                let wq = if dt == DType::Q4K {
                    q4k(weights)
                } else {
                    q8_0(weights)
                };
                let wb = upload(&wq, BufferUsage::Weights);
                let rb = upload(
                    bytemuck::cast_slice(&x[..m * out_f]),
                    BufferUsage::Activations,
                );
                let yb = be_.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
                let plan = be_.compile(&g).unwrap();
                let mut bind = Bindings::new();
                bind.bind(xi, xb.as_ref());
                bind.bind(wi, wb.as_ref());
                if let (Some(r), Some(sum)) = (ri, sum) {
                    bind.bind(r, rb.as_ref());
                    bind.bind(sum, yb.as_ref());
                } else {
                    bind.bind(yi, yb.as_ref());
                }
                be_.execute(plan.as_ref(), &bind).unwrap();

                let o4 = crate::recorder::MmvO4::of(be_.tuning());
                for &rows in dispatched {
                    let (name, ..) =
                        crate::recorder::mmv_mrow_variant(dt, rows, in_f, residual, o4)
                            .expect("an int8 build for every row count");
                    let width = if rows > MMV_MROW_ROWS && !verify {
                        own
                    } else {
                        sg
                    };
                    want.entry(name).or_default().insert(width);
                }
                if dispatched.is_empty() {
                    let rt = if lo {
                        "native_mmv_mrow_q8_0_m16_rt_lo"
                    } else {
                        "native_mmv_mrow_q8_0_m16_rt"
                    };
                    want.entry(rt).or_default().insert(sg);
                }
                for (name, widths) in &want {
                    let built: std::collections::BTreeSet<u32> = be_
                        .built_kernel_params(name)
                        .into_iter()
                        .map(|p| p.sg)
                        .collect();
                    assert_eq!(
                        &built, widths,
                        "m = {m}, out_f = {out_f}, residual = {residual}, lo = {lo}, order = {order:?}, \
                         after verify = {verify}: {name}"
                    );
                }
            }
        }
    }
}
