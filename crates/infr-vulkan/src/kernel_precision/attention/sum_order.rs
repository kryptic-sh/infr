//! The order `mla_sg` (and its `_ff`, `_bias`, and `_ff_bias` variants) adds its two running
//! sums in: the weighted V `sv` and the weights `l`.
//!
//! Where the V columns the output reads are all ones, `sv` and `l` are the same recurrence over
//! the same weights, so `sv / l` is 1 but for the normalisation's own rounding, whatever the
//! scores are. A driver that adds one of the two in another order than the other, such as a batch
//! into `l` key by key while `sv` takes the batch's sum, moves it by the rounding difference of a
//! long sum.
//!
//! The test does not see a driver that regroups both sums the same way, which leaves them equal:
//! `attn_mla_matches_its_emulation` holds that, by the RMS against its floor. Nor does it see the
//! order inside one batch, which the kernel leaves to the driver.

use super::*;

/// Query rows of each case, each with its own scores, so that more weight sums are compared.
const ROWS: usize = 4;

/// The most `sv / l` may sit from 1: the normalisation's own rounding, as the cases' bound
/// allows it ([`NORM_ULPS`]).
const RATIO_LIMIT: f64 = NORM_ULPS * ULP;

fn sum_order_cases() -> [AttnCase; 4] {
    let mla = |(ff, bias): (bool, bool), stem| AttnCase {
        family: "attn_mla",
        kind: Kind::Mla { sg: true, ff, bias },
        rows: ROWS,
        kv: DEEP,
        nh: MLA_NH,
        nkv: 1,
        hd: MLA_LORA,
        stem,
        no_coopmat: false,
        ramp: false,
        tune: MLA_SG_TUNE,
    };
    [
        mla((false, false), "mla_sg"),
        mla((true, false), "mla_sg_ff"),
        mla((false, true), "mla_sg_bias"),
        mla((true, true), "mla_sg_ff_bias"),
    ]
}

/// Latent attention operands whose output is `sv / l`: the first `MLA_VHD` latent columns of
/// every key are 1, and `wv_b` hands latent column `d` to output `d`. The other columns stay
/// random, so the scores differ from key to key; when `key_bias` is used, keep every key finite
/// so all `DEEP` keys participate in the sums.
fn ratio_inputs(case: &AttnCase) -> MlaInputs {
    let mut inp = mla_inputs(case, 0x1a7);
    for key in inp.cache.chunks_mut(MLA_LORA + MLA_ROPE).take(case.kv) {
        key[..MLA_VHD].fill(1.0);
    }
    inp.wv.fill(0.0);
    for head in inp.wv.chunks_mut(MLA_LORA * MLA_VHD) {
        for d in 0..MLA_VHD {
            head[d + d * MLA_LORA] = 1.0;
        }
    }
    if let Some(kb) = &mut inp.key_bias {
        let mut rng = Lcg::new(0x1a7 ^ 0xb1a5);
        for x in kb.iter_mut() {
            *x = ((rng.bits() & 0xFF_FFFF) as f32 / (1u64 << 24) as f32) * 3.0 - 1.5;
        }
    }
    inp
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mla_sg_adds_sv_and_l_in_one_order() {
    for case in sum_order_cases() {
        let inp = CaseInputs::Mla(ratio_inputs(&case));
        let Some(r) = run_case(&case, &inp, scale_f32(case.hd)) else {
            infr_testkit::note_skip(&format_args!("{}'s sum order: no Vulkan device", case.stem));
            return;
        };
        if let Some(why) = unreachable_reason(&case, &r) {
            infr_testkit::note_skip(&format_args!(
                "{}'s sum order on {}: {why}",
                case.stem, r.device
            ));
            return;
        }
        check_dispatch(&r.tags, case.stem).expect("the mla_sg dispatch");
        assert_eq!(r.got.len(), ROWS * MLA_NH * MLA_VHD);
        let off = |x: &f32| (f64::from(*x) - 1.0).abs();
        let worst = r.got.iter().map(off).fold(0.0, f64::max);
        let over = r.got.iter().filter(|x| off(x) > RATIO_LIMIT).count();
        say!(
            "{} sv/l on {}: worst |sv/l - 1| {worst:.3e}, limit {RATIO_LIMIT:.3e}, {over} of {} \
             over",
            case.stem,
            r.device,
            r.got.len()
        );
        // A NaN is not over any limit, so it is counted apart.
        assert!(
            over == 0 && r.got.iter().all(|x| x.is_finite()),
            "{}'s `sv` and `l` were added in different orders: worst |sv/l - 1| {worst:.3e}, \
             {over} of {} outputs over {RATIO_LIMIT:.3e}",
            case.stem,
            r.got.len()
        );
    }
}

/// Every sum-order case's inputs make the sums round: in host f32, a `sv` that takes each batch's
/// sum over an `l` that takes the batch key by key leaves the limit in most heads.
#[test]
fn the_sum_order_inputs_make_l_round() {
    let freqs = infr_core::math::rope_freqs(10_000.0, MLA_ROPE);
    let (key_len, qd) = (MLA_LORA + MLA_ROPE, MLA_NOPE + MLA_ROPE);
    let scale = mla_scale() as f32;
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0.0f32, |s, (a, b)| s + a * b);
    for case in sum_order_cases() {
        let inp = ratio_inputs(&case);
        // One query row of the case (row 0), every head.
        let abs_pos = case.pos() as f32;
        let mut moved = 0;
        for h in 0..case.nh {
            let qhead = &inp.q[h * qd..][..qd];
            let qn = &qhead[..MLA_NOPE];
            let q_pe = &qhead[MLA_NOPE..];
            let mut sq = vec![0.0f32; key_len];
            for (lat, x) in sq.iter_mut().take(MLA_LORA).enumerate() {
                *x = dot(&inp.wk[(h * MLA_LORA + lat) * MLA_NOPE..][..MLA_NOPE], qn);
            }
            for p in 0..MLA_ROPE / 2 {
                let (s, c) = infr_core::math::rope_sin_cos(
                    abs_pos,
                    freqs[p],
                    inp.freq_factors.as_deref().map(|f| f[p]),
                );
                let (i0, i1) = (2 * p, 2 * p + 1);
                let (a, b) = (q_pe[i0], q_pe[i1]);
                sq[MLA_LORA + i0] = a * c - b * s;
                sq[MLA_LORA + i1] = a * s + b * c;
            }
            let s: Vec<f32> = (0..case.kv)
                .map(|j| {
                    let mut sc = dot(&sq, &inp.cache[j * key_len..][..key_len]) * scale;
                    if let Some(kb) = &inp.key_bias {
                        sc += kb[j];
                    }
                    sc
                })
                .collect();
            let (mut m, mut batched, mut keyed) = (f32::NEG_INFINITY, 0.0f32, 0.0f32);
            for batch in s.chunks(MLA_SG_BATCH) {
                let m_new = batch.iter().fold(m, |a, &x| a.max(x));
                let alpha = if m_new > m { (m - m_new).exp() } else { 1.0 };
                let p: Vec<f32> = batch.iter().map(|&x| (x - m_new).exp()).collect();
                batched = batched * alpha + p.iter().fold(0.0f32, |a, &x| a + x);
                keyed = p.iter().fold(keyed * alpha, |a, &x| a + x);
                m = m_new;
            }
            let off = (f64::from(batched * (1.0 / keyed)) - 1.0).abs();
            say!(
                "{} head {h}: |sv/l - 1| with l key by key {off:.3e}",
                case.stem
            );
            moved += usize::from(off > RATIO_LIMIT);
        }
        assert!(
            moved * 2 > case.nh,
            "{}: only {moved} of {} heads would show an `l` added key by key",
            case.stem,
            case.nh
        );
    }
}
