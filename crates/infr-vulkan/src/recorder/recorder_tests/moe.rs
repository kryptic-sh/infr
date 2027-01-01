//! Mixture of experts: the top-k router, the coopvec GEMV, the EP band and the mmq table.

use super::*;

/// `Recorder::moe_ep_band_remap` against the host remap it implements, over a packed
/// assignment count whose last workgroup is ragged. Every id starts nonzero and outside
/// `[0, hi - lo)`, and every weight nonzero, so an assignment the grid leaves out keeps a value
/// the remap never produces; the recorded grid is pinned to one thread per assignment in
/// `MOE_EP_BAND_REMAP_WG`-wide workgroups, so a grid too large fails too.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_ep_band_remap_matches_host() {
    // 13 rows of top-8: 104 assignments in two workgroups, the last ragged.
    const N: usize = 13 * 8;
    const N_EXPERT: u32 = 32;
    let (lo, hi) = (8u32, 16u32);
    let be = be_with(|_| {});
    // Ids 1..N_EXPERT: in band for some assignments, below and above it for others.
    let ids: Vec<u32> = (0..N as u32)
        .map(|i| 1 + (i * 7) % (N_EXPERT - 1))
        .collect();
    let wts: Vec<f32> = (0..N).map(|i| 0.1 + i as f32 * 0.01).collect();
    let in_band = |id: u32| (lo..hi).contains(&id);
    assert!(ids.iter().any(|&id| in_band(id)) && ids.iter().any(|&id| !in_band(id)));
    let want_ids: Vec<u32> = ids
        .iter()
        .map(|&id| if in_band(id) { id - lo } else { 0 })
        .collect();
    let want_wts: Vec<f32> = ids
        .iter()
        .zip(&wts)
        .map(|(&id, &w)| if in_band(id) { w } else { 0.0 })
        .collect();
    // The remap's own guard: no starting value equals what the remap writes there.
    assert!(ids.iter().zip(&want_ids).all(|(a, b)| a != b));
    let idb = be.alloc(N * 4, BufferUsage::Activations).unwrap();
    be.upload(idb.as_ref(), bytemuck::cast_slice(&ids)).unwrap();
    let wb = upf32(&be, &wts);
    let (_, grids) = record_counting_grids(&be, None, |r| {
        r.moe_ep_band_remap(idb.as_ref(), wb.as_ref(), N, lo, hi)
    });
    let bits = |v: &[f32]| v.iter().map(|w| w.to_bits()).collect::<Vec<_>>();
    // Ids are read back through the f32 helper's bytes: the remap writes them exactly.
    let got_ids = bits(&download_f32(&be, idb.as_ref(), N));
    let got_wts = download_f32(&be, wb.as_ref(), N);
    assert_eq!(got_ids, want_ids);
    // Exact: the remap copies a weight or writes 0.0.
    assert_eq!(bits(&got_wts), bits(&want_wts));
    let groups = N.div_ceil(MOE_EP_BAND_REMAP_WG) as u32;
    assert_eq!(grids, [("moe_ep_band_remap", [groups, 1, 1])]);
}

/// #4 drift guard: the ONE unified [`moe_mmq_desc`] table must produce, for every dtype in
/// `MOE_MMQ_DTYPES`, the SAME `(kernel_name, nbind)` the two old hand-synced match tables did —
/// resident (`_xp`/`_xp32` + Q4_K/Q6_K wide `_xp128`/`_xp32w`) and paged (`_xpg`/`_xpg32`,
/// `nb = resident_nb + 1`). Golden is an independent stem+nb copy so a name/nb edit in
/// `moe_mmq_desc` is caught here rather than at a mid-inference `unreachable!`. Each entry's
/// SPIR-V is compared with the built `<name>.spv`, so a name over another kernel's code is caught
/// too.
#[test]
fn moe_mmq_table_matches_frozen_names() {
    use infr_core::DType as D;
    // (dtype, kernel stem, resident binding count) — the frozen snapshot of both old tables.
    let golden: &[(D, &str, usize)] = &[
        (D::Q4_0, "q4_0", 6),
        (D::Q4_1, "q4_1", 7),
        (D::Q5_0, "q5_0", 6),
        (D::Q5_1, "q5_1", 7),
        (D::Q8_0, "q8_0", 6),
        (D::Q2K, "q2_k", 6),
        (D::Q3K, "q3_k", 6),
        (D::Q4K, "q4k", 7),
        (D::Q5K, "q5k", 7),
        (D::Q6K, "q6k", 6),
        (D::Iq4Nl, "iq4_nl", 6),
        (D::Iq4Xs, "iq4_xs", 6),
        (D::Iq2S, "iq2_s", 6),
        (D::Iq3S, "iq3_s", 6),
        (D::Mxfp4, "mxfp4", 6),
        (D::Nvfp4, "nvfp4", 6),
        (D::Q2_0, "q2_0", 6),
        (D::Pq2_0, "pq2_0", 6),
        (D::Q1_0, "q1_0", 6),
        (D::Pq1_0, "pq1_0", 6),
        (D::Tq1_0, "tq1_0", 6),
        (D::Ptq1_0, "ptq1_0", 6),
        (D::Tq2_0, "tq2_0", 6),
    ];
    // Golden and MOE_MMQ_DTYPES must cover exactly the same set.
    assert_eq!(golden.len(), infr_core::tensor::MOE_MMQ_DTYPES.len());
    for dt in infr_core::tensor::MOE_MMQ_DTYPES {
        assert!(
            golden.iter().any(|(g, _, _)| g == dt),
            "MOE_MMQ_DTYPES member {dt:?} missing from golden"
        );
    }
    let wide = [D::Q4K, D::Q6K];
    for &(dt, stem, nb) in golden {
        let d = moe_mmq_desc(dt).unwrap_or_else(|| panic!("moe_mmq_desc None for {dt:?}"));
        assert_eq!(d.resident_nb, nb, "{dt:?} resident_nb");
        assert_eq!(
            d.xp.0,
            format!("native_gemm_mmq_{stem}_xp").as_str(),
            "{dt:?} xp"
        );
        assert_eq!(
            d.xp32.0,
            format!("native_gemm_mmq_{stem}_xp32").as_str(),
            "{dt:?} xp32"
        );
        // paged variants + the +1 LUT binding are applied by the caller; names must match.
        assert_eq!(
            d.xpg.0,
            format!("native_gemm_mmq_{stem}_xpg").as_str(),
            "{dt:?} xpg"
        );
        assert_eq!(
            d.xpg32.0,
            format!("native_gemm_mmq_{stem}_xpg32").as_str(),
            "{dt:?} xpg32"
        );
        if wide.contains(&dt) {
            let (w128, w32w) = d.xp_wide.expect("Q4_K/Q6_K carry xp_wide");
            assert_eq!(
                w128.0,
                format!("native_gemm_mmq_{stem}_xp128").as_str(),
                "{dt:?} xp128"
            );
            assert_eq!(
                w32w.0,
                format!("native_gemm_mmq_{stem}_xp32w").as_str(),
                "{dt:?} xp32w"
            );
            let hi = d.xp_hi.as_ref().expect("Q4_K/Q6_K carry xp_hi");
            for (got, tile) in [
                (hi.xp, "xp"),
                (hi.xp32, "xp32"),
                (hi.xp128, "xp128"),
                (hi.xp32w, "xp32w"),
            ] {
                assert_eq!(
                    got.0,
                    format!("native_gemm_mmq_{stem}_{tile}_hi").as_str(),
                    "{dt:?} {tile}_hi"
                );
            }
        } else {
            assert!(d.xp_wide.is_none(), "{dt:?} must not carry xp_wide");
            assert!(d.xp_hi.is_none(), "{dt:?} must not carry xp_hi");
        }
        let mut kernels = vec![d.xp, d.xp32, d.xpg, d.xpg32];
        if let Some((big, small)) = d.xp_wide {
            kernels.extend([big, small]);
        }
        if let Some(hi) = &d.xp_hi {
            kernels.extend([hi.xp, hi.xp32, hi.xp128, hi.xp32w]);
        }
        for (name, spv) in kernels {
            let path = std::path::Path::new(env!("OUT_DIR")).join(format!("{name}.spv"));
            let built = std::fs::read(&path).unwrap_or_else(|e| panic!("{name}.spv: {e}"));
            assert!(
                crate::kernels::spv_words(&built) == spv,
                "{dt:?}: the SPIR-V under `{name}` is not the built {name}.spv"
            );
        }
    }
    // A dtype outside the mmq set maps to None (drives the callers' `unreachable!`).
    assert!(moe_mmq_desc(D::F32).is_none());
}

/// One `moe_f16_coopvec_gemv_matches_host` case and the launch shape it is there to take.
#[derive(Clone, Copy)]
struct CoopvecMoeCase {
    in_f: usize,
    out_f: usize,
    n_used: usize,
    rows: usize,
    x_per_slot: bool,
    /// `WIDE_SPLIT_AT` for the run (`None`: the real `MAX_GROUP_COUNT_X`).
    split_at: Option<u32>,
    /// The `(x, y)` workgroup grid the dispatch takes.
    grid: (u32, u32),
}

/// The fused gate/up shape (`out_f = 2 * n_ff`, shared input) and the down shape (per-slot
/// input), at one workgroup, several in one row, a 2-D split that divides exactly, and one
/// with a padding workgroup.
const COOPVEC_MOE_CASES: &[CoopvecMoeCase] = &[
    // 1 token x 4 slots x 64 tiles = 256 invocations: 4 workgroups in one row.
    CoopvecMoeCase {
        in_f: 128,
        out_f: 1024,
        n_used: 4,
        rows: 1,
        x_per_slot: false,
        split_at: None,
        grid: (4, 1),
    },
    // 3 x 2 x 32 = 192: 3 workgroups.
    CoopvecMoeCase {
        in_f: 128,
        out_f: 512,
        n_used: 2,
        rows: 3,
        x_per_slot: false,
        split_at: None,
        grid: (3, 1),
    },
    // 3 x 4 x 32 = 384: 6 workgroups, split 2 x 3 exactly.
    CoopvecMoeCase {
        in_f: 128,
        out_f: 512,
        n_used: 4,
        rows: 3,
        x_per_slot: false,
        split_at: Some(2),
        grid: (2, 3),
    },
    // 1 x 2 x 8 = 16: one partly filled workgroup.
    CoopvecMoeCase {
        in_f: 256,
        out_f: 128,
        n_used: 2,
        rows: 1,
        x_per_slot: true,
        split_at: None,
        grid: (1, 1),
    },
    // 5 x 4 x 8 = 160: 3 workgroups, split 2 x 2 with one padding workgroup.
    CoopvecMoeCase {
        in_f: 256,
        out_f: 128,
        n_used: 4,
        rows: 5,
        x_per_slot: true,
        split_at: Some(2),
        grid: (2, 2),
    },
];

/// The launch shapes `moe_f16_coopvec_gemv_matches_host` relies on, held on the host with the
/// recorder's own arithmetic (`idm_f16_coopvec_groups`, `Recorder::wide_grid`), so a case
/// that stops taking its shape fails here rather than only on a coopvec GPU.
#[test]
fn coopvec_moe_cases_take_their_grids() {
    let (mut single, mut row, mut exact_split, mut padded_split) = (false, false, false, false);
    for c in COOPVEC_MOE_CASES {
        let groups = crate::kernels::idm_f16_coopvec_groups(c.rows, c.n_used, c.out_f);
        let max_x = c.split_at.unwrap_or(Recorder::MAX_GROUP_COUNT_X);
        let grid = Recorder::wide_grid(groups, max_x);
        assert_eq!(
            grid, c.grid,
            "in_f={} out_f={} n_used={} rows={}: {groups} workgroups",
            c.in_f, c.out_f, c.n_used, c.rows
        );
        assert_eq!(
            c.split_at.is_some(),
            grid.1 > 1,
            "a lowered split point is only set where it splits"
        );
        single |= groups == 1;
        row |= groups > 1 && grid.1 == 1;
        exact_split |= grid.1 > 1 && grid.0 * grid.1 == groups;
        padded_split |= grid.1 > 1 && grid.0 * grid.1 > groups;
    }
    assert!(single && row && exact_split && padded_split);
}

/// `moe.coopvec`: the `VK_NV_cooperative_vector` MoE expert GEMV over an F16 bank against an
/// f64 host reference on the unrounded f32 activations (what the float `native_idm_f16` path
/// and the CPU compute). It is meant to catch an addressing error (wrong expert, 16-row tile,
/// K step or activation row: each an O(1) error per output), not to grade rounding. The bound
/// is the kernel's own rounding: `x` converted to f16 (a relative error of at most 2^-10 per
/// term, since an undecorated `OpFConvert` need not round to nearest) plus an f32
/// accumulation over `in_f` terms (`in_f * 2^-23` relative), both of the row's `sum |x * w|`.
///
/// Covers shared input (the fused gate/up shape, `out_f = 2 * n_ff`) and per-slot input (the
/// down shape), one token and several, and the launch shapes [`COOPVEC_MOE_CASES`] lists: a
/// single workgroup, several in one row, and the 2-D grid split (`WIDE_SPLIT_AT` lowered)
/// both dividing exactly and with a padding workgroup. `coopvec_moe_cases_take_their_grids`
/// holds those launch shapes on the host. Skips without `caps.coopvec_f16_f32` (no device on
/// the dev box has it): the test an NVIDIA run validates the build with.
#[test]
#[ignore = "requires a Vulkan GPU with VK_NV_cooperative_vector"]
fn moe_f16_coopvec_gemv_matches_host() {
    let be = be_with(|v| v.tune.pin("moe.coopvec", "true"));
    if !(be.caps().f16 && be.caps().coopvec_f16_f32) {
        infr_testkit::note_skip(
            &"moe_f16_coopvec_gemv_matches_host needs VK_NV_cooperative_vector with an \
             F16-input / F32-result entry",
        );
        return;
    }
    let n_expert = 8usize;
    for case in COOPVEC_MOE_CASES {
        let CoopvecMoeCase {
            in_f,
            out_f,
            n_used,
            rows,
            x_per_slot,
            split_at: split,
            grid,
        } = *case;
        let stride = in_f * out_f;
        let w = r16(&(0..n_expert * stride)
            .map(|i| (((i * 7 + 3) % 31) as f32 - 15.0) * 0.01)
            .collect::<Vec<_>>());
        let wbits: Vec<u16> = w
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        let wbuf = be.alloc(wbits.len() * 2, BufferUsage::Weights).unwrap();
        be.upload(wbuf.as_ref(), bytemuck::cast_slice(&wbits))
            .unwrap();
        let n_x = if x_per_slot { rows * n_used } else { rows };
        let x: Vec<f32> = (0..n_x * in_f)
            .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.0317)
            .collect();
        let ids: Vec<u32> = (0..rows * n_used)
            .map(|i| ((i * 3 + 1) % n_expert) as u32)
            .collect();
        let xb = upf32(&be, &x);
        let idb = be.alloc(ids.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(idb.as_ref(), bytemuck::cast_slice(&ids)).unwrap();
        let y = be
            .alloc(rows * n_used * out_f * 4, BufferUsage::Readback)
            .unwrap();
        WIDE_SPLIT_AT.with(|c| c.set(split));
        WIDE_SPLITS.with(|c| c.set(0));
        let rec = be.recorder().unwrap();
        rec.linear_native_id_multi(
            infr_core::DType::F16,
            wbuf.as_ref(),
            idb.as_ref(),
            n_used,
            stride,
            xb.as_ref(),
            x_per_slot,
            y.as_ref(),
            in_f,
            out_f,
            rows,
        );
        rec.finish().unwrap();
        WIDE_SPLIT_AT.with(|c| c.set(None));
        let splits = WIDE_SPLITS.with(std::cell::Cell::get);
        assert_eq!(splits > 0, grid.1 > 1, "2-D split taken: {splits}");
        let mut bytes = vec![0u8; rows * n_used * out_f * 4];
        be.download(y.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let rel = 2f64.powi(-10) + in_f as f64 * 2f64.powi(-23);
        for sg in 0..rows * n_used {
            let xo = if x_per_slot { sg } else { sg / n_used } * in_f;
            let wo = ids[sg] as usize * stride;
            for o in 0..out_f {
                let (mut want, mut mag) = (0f64, 0f64);
                for k in 0..in_f {
                    let p = x[xo + k] as f64 * w[wo + o * in_f + k] as f64;
                    want += p;
                    mag += p.abs();
                }
                let err = (got[sg * out_f + o] as f64 - want).abs();
                assert!(
                    err <= rel * mag,
                    "in_f={in_f} out_f={out_f} rows={rows} x_per_slot={x_per_slot} \
                     slot {sg} out {o}: got {} want {want} (err {err:e}, bound {:e})",
                    got[sg * out_f + o],
                    rel * mag
                );
            }
        }
    }
    assert!(
        be.shared
            .kernels
            .lock()
            .unwrap()
            .contains_key("native_idm_f16_coopvec"),
        "the F16 bank did not take the coopvec build (is the weight arena 64-byte aligned?)"
    );
}

/// `moe_topk`'s softmax weight branch must shift by the max unbiased logit over the WHOLE
/// selection, not over the first pick.
///
/// A router bias breaks the "first pick carries the largest logit" assumption — selection is by
/// `prob + bias`, weights come from the unbiased logits — so the first pick can be an expert
/// whose logit is far BELOW another selected one. Shifting by the first pick's logit then makes
/// `exp(logit - shift)` overflow to `+inf`, and under `norm_w` the renormalization divides
/// `inf/inf` = NaN. The gap here (0 vs 100) is synthetic: this is the hazard the shift protects
/// against, made large enough to actually cross f32's `exp` range (~88.7), so the test fails
/// with a NaN weight on a kernel that shifts by the wrong max.
///
/// Under renormalization the shift otherwise cancels algebraically, so a moderate gap could not
/// tell the two maxima apart at all.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_topk_softmax_bias_shifts_by_selection_max() {
    let be = be_with(|_| {});
    let (n_tokens, n_expert, n_used) = (1usize, 8usize, 2usize);
    // Expert 0 wins selection on bias alone; expert 1 carries the far larger logit.
    let mut logits = vec![-50.0f32; n_expert];
    logits[0] = 0.0;
    logits[1] = 100.0;
    let mut bias = vec![0.0f32; n_expert];
    bias[0] = 200.0;
    let blog = upf32(&be, &logits);
    let bbias = upf32(&be, &bias);
    let bids = be
        .alloc(n_tokens * n_used * 4, BufferUsage::Readback)
        .unwrap();
    let bwts = be
        .alloc(n_tokens * n_used * 4, BufferUsage::Readback)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.moe_topk(
        blog.as_ref(),
        bids.as_ref(),
        bwts.as_ref(),
        bbias.as_ref(),
        n_tokens,
        n_expert,
        n_used,
        1.0,            // scale
        0,              // gating: softmax
        true,           // norm_w — the branch that used to read the first-pick max
        true,           // has_bias
        0,              // n_expert_groups
        0,              // n_expert_groups_used
        bbias.as_ref(), // hash_ids: unused dummy (hash == false)
        false,          // hash
    )
    .unwrap();
    rec.finish().unwrap();
    let mut idb = vec![0u8; n_tokens * n_used * 4];
    be.download(bids.as_ref(), &mut idb).unwrap();
    let ids: &[u32] = bytemuck::cast_slice(&idb);
    let mut wb = vec![0u8; n_tokens * n_used * 4];
    be.download(bwts.as_ref(), &mut wb).unwrap();
    let wts: &[f32] = bytemuck::cast_slice(&wb);
    // Selection is by `prob + bias`: expert 0's ~0 + 200 beats expert 1's ~1, then the rest.
    assert_eq!(ids, &[0u32, 1], "selection order changed: {ids:?}");
    // Weights come from the UNBIASED logits, renormalized over the selection: expert 1's 100
    // dominates expert 0's 0, so the pair is ~[0, 1].
    assert!(
        wts.iter().all(|w| w.is_finite()),
        "softmax overflowed — weights {wts:?} (shift taken from the first pick, not the \
         selection max)"
    );
    assert!(
        wts[0] < 1e-30,
        "expected ~0 for the low-logit pick: {wts:?}"
    );
    assert!(
        (wts[1] - 1.0).abs() < 1e-6,
        "expected ~1 for the high-logit pick: {wts:?}"
    );
}

/// `moe_topk`'s workgroup arg-max must pick (highest score, then LOWEST expert id) in slot
/// order — the order the host router and the CPU interpreter use — whichever lane, chunk and
/// subgroup the candidates live in. 160 experts put each lane on two chunks (`t`, `t+128`),
/// and the tied maxima sit in different subgroups at every subgroup size the device may pick
/// (ids 3, 70, 130 tie; 40 and 100 tie one step lower), so a reduction that drops the id
/// tie-break, or keeps only one subgroup's candidate, picks a different id or order. A second
/// row runs the biased-softmax selection (ERNIE 4.5's `sel_by_prob` path) on well-separated
/// scores, with the weights checked against the renormalized softmax.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_topk_selects_by_score_then_lowest_id() {
    let be = be_with(|_| {});
    let (n_expert, n_used) = (160usize, 6usize);
    let run = |logits: &[f32], bias: &[f32], has_bias: bool| -> (Vec<u32>, Vec<f32>) {
        let blog = upf32(&be, logits);
        let bbias = upf32(&be, bias);
        let bids = be.alloc(n_used * 4, BufferUsage::Readback).unwrap();
        let bwts = be.alloc(n_used * 4, BufferUsage::Readback).unwrap();
        let rec = be.recorder().unwrap();
        rec.moe_topk(
            blog.as_ref(),
            bids.as_ref(),
            bwts.as_ref(),
            bbias.as_ref(),
            1,
            n_expert,
            n_used,
            1.0,
            0, // softmax
            true,
            has_bias,
            0,
            0,
            bbias.as_ref(),
            false,
        )
        .unwrap();
        rec.finish().unwrap();
        let mut idb = vec![0u8; n_used * 4];
        be.download(bids.as_ref(), &mut idb).unwrap();
        let mut wb = vec![0u8; n_used * 4];
        be.download(bwts.as_ref(), &mut wb).unwrap();
        (
            bytemuck::cast_slice::<u8, u32>(&idb).to_vec(),
            bytemuck::cast_slice::<u8, f32>(&wb).to_vec(),
        )
    };

    // Ties on raw logits (no bias: softmax selection ranks the logits themselves).
    let mut logits: Vec<f32> = (0..n_expert).map(|e| (e as f32 * 0.37).sin()).collect();
    for e in [3usize, 70, 130] {
        logits[e] = 5.0;
    }
    for e in [100usize, 40] {
        logits[e] = 4.0;
    }
    logits[159] = 3.0;
    let (ids, wts) = run(&logits, &vec![0.0; n_expert], false);
    assert_eq!(ids, [3, 70, 130, 40, 100, 159], "tie order: {ids:?}");
    let ex: Vec<f32> = ids
        .iter()
        .map(|&e| (logits[e as usize] - 5.0).exp())
        .collect();
    let sum: f32 = ex.iter().sum();
    for (w, e) in wts.iter().zip(&ex) {
        assert!((w - e / sum).abs() < 1e-6, "weights {wts:?}");
    }

    // Biased softmax (ERNIE 4.5): the bias reorders the selection, the weights stay unbiased.
    let logits: Vec<f32> = (0..n_expert).map(|e| (e as f32 * 0.21).cos()).collect();
    let mut bias = vec![0.0f32; n_expert];
    for (rank, e) in [150usize, 7, 128, 64, 1, 99].into_iter().enumerate() {
        bias[e] = 10.0 - rank as f32;
    }
    let (ids, wts) = run(&logits, &bias, true);
    assert_eq!(ids, [150, 7, 128, 64, 1, 99], "biased order: {ids:?}");
    let mx = ids
        .iter()
        .map(|&e| logits[e as usize])
        .fold(f32::MIN, f32::max);
    let ex: Vec<f32> = ids
        .iter()
        .map(|&e| (logits[e as usize] - mx).exp())
        .collect();
    let sum: f32 = ex.iter().sum();
    for (w, e) in wts.iter().zip(&ex) {
        assert!((w - e / sum).abs() < 1e-6, "biased weights {wts:?}");
    }
}

/// First run of digits after `marker` — `128` from `layout(local_size_x = 128,`, `8` from
/// `#define MAX_CHUNKS 8u`.
fn glsl_u32_after(src: &str, marker: &str) -> usize {
    let rest = src
        .split_once(marker)
        .unwrap_or_else(|| panic!("`{marker}` not found in the shader source"))
        .1;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits
        .parse()
        .unwrap_or_else(|e| panic!("no u32 after `{marker}`: {e}"))
}

/// `MOE_TOPK_MAX_EXPERTS` is the host's copy of `moe_topk.comp`'s `ssel_adj` capacity, and
/// nothing in the toolchain ties the two together. Drift in the dangerous direction is exactly
/// The shared array was sized 256 while the selection scan indexed every expert up to the
/// chunked headroom, so a 512-expert model wrote and read past it — undefined behaviour, not a
/// refusal. Read both numbers back out of the shader text, and check the array is still
/// declared THROUGH them rather than with a bare literal this test could not see.
#[test]
fn moe_topk_shader_ceiling_matches_host() {
    let src = include_str!("../../../shaders/moe_topk.comp");
    let lanes = glsl_u32_after(src, "layout(local_size_x = ");
    let chunks = glsl_u32_after(src, "#define MAX_CHUNKS ");
    assert_eq!(
        lanes * chunks,
        MOE_TOPK_MAX_EXPERTS,
        "moe_topk.comp's ssel_adj capacity drifted from the host guard"
    );
    assert!(
        src.contains("shared float ssel_adj[gl_WorkGroupSize.x * MAX_CHUNKS];"),
        "moe_topk.comp's ssel_adj is no longer sized by the scan's own headroom"
    );
}

/// `MOE_TOPK_MAX_GROUPS` is the host's copy of the shader's per-group array size; read it back
/// out of the shader text, and check both arrays are still declared through it.
#[test]
fn moe_topk_group_bound_matches_host() {
    let src = include_str!("../../../shaders/moe_topk.comp");
    assert_eq!(
        glsl_u32_after(src, "#define MOE_TOPK_MAX_GROUPS "),
        MOE_TOPK_MAX_GROUPS as usize,
        "moe_topk.comp's MOE_TOPK_MAX_GROUPS drifted from the host guard"
    );
    for decl in [
        "float gscore[MOE_TOPK_MAX_GROUPS];",
        "bool chosen[MOE_TOPK_MAX_GROUPS];",
    ] {
        assert!(
            src.contains(decl),
            "moe_topk.comp no longer declares `{decl}`"
        );
    }
}

/// Group-limited routing past the shader's group arrays, or with a group count that leaves
/// experts outside every group, is refused at record time; a count that fits and divides is
/// not.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_topk_refuses_groups_it_cannot_route() {
    let be = be_with(|_| {});
    let dummy = be.alloc(4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    let call = |n_expert: usize, groups: u32| {
        rec.moe_topk(
            dummy.as_ref(),
            dummy.as_ref(),
            dummy.as_ref(),
            dummy.as_ref(),
            1,
            n_expert,
            1,
            1.0,
            0,
            false,
            false,
            groups,
            1,
            dummy.as_ref(),
            false,
        )
    };
    let over = MOE_TOPK_MAX_GROUPS + 1;
    let err = call(over as usize * 2, over).unwrap_err().to_string();
    assert!(err.contains("MOE_TOPK_MAX_GROUPS"), "{err}");
    let err = call(12, 5).unwrap_err().to_string();
    assert!(err.contains("not divisible by n_expert_groups"), "{err}");
    if let Err(e) = call(MOE_TOPK_MAX_GROUPS as usize * 4, MOE_TOPK_MAX_GROUPS) {
        assert!(
            !e.to_string().contains("n_expert_groups"),
            "the ceiling itself must not be refused: {e}"
        );
    }
}

/// The host guard refuses above the ceiling rather than dispatching a shader that would run
/// off `ssel_adj`, and does NOT refuse AT it — an off-by-one there would reject a model the
/// kernel fits.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_topk_refuses_above_the_expert_ceiling() {
    let be = be_with(|_| {});
    let dummy = be.alloc(4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    let call = |n_expert: usize| {
        rec.moe_topk(
            dummy.as_ref(),
            dummy.as_ref(),
            dummy.as_ref(),
            dummy.as_ref(),
            1,
            n_expert,
            1,
            1.0,
            0,
            false,
            false,
            0,
            0,
            dummy.as_ref(),
            false,
        )
    };
    let err = call(MOE_TOPK_MAX_EXPERTS + 1).unwrap_err().to_string();
    assert!(
        err.contains("MOE_TOPK_MAX_EXPERTS"),
        "expected the ceiling refusal, got {err}"
    );
    // At the ceiling the dispatch may still fail on these dummy buffers, but never with the
    // refusal above.
    if let Err(e) = call(MOE_TOPK_MAX_EXPERTS) {
        assert!(
            !e.to_string().contains("MOE_TOPK_MAX_EXPERTS"),
            "the ceiling itself must not be refused: {e}"
        );
    }
}

#[test]
fn moe_mmq_tile_choice_respects_tuning_overrides() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    use infr_core::DType::{Q4K, Q8_0};
    let def = fixture_tuning("unknown");

    // Defaults: avg_rows <= 24 selects BM=32; small_tile takes wide_bn unconditionally on
    // Q4_K/Q6_K; BM=64 takes wide_bn iff k <= 1024.
    assert_eq!(
        moe_mmq_tile_choice(&def, Q4K, 24, 2048, 256, 8, 8),
        (true, true)
    );
    assert_eq!(
        moe_mmq_tile_choice(&def, Q4K, 25, 2048, 256, 8, 8),
        (false, false)
    );
    assert_eq!(
        moe_mmq_tile_choice(&def, Q4K, 25, 1024, 256, 8, 8),
        (false, true)
    );
    assert_eq!(
        moe_mmq_tile_choice(&def, Q8_0, 24, 1024, 256, 8, 8),
        (true, false)
    );

    // Disabling wide_bn_small_tile keeps BM=32 on BN=64 even at shallow k.
    let no_small_wide = fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "moe_mmq.wide_bn_small_tile=false")],
    );
    assert_eq!(
        moe_mmq_tile_choice(&no_small_wide, Q4K, 24, 512, 256, 8, 8),
        (true, false)
    );
    assert_eq!(
        moe_mmq_tile_choice(&no_small_wide, Q4K, 25, 512, 256, 8, 8),
        (false, true)
    );

    // Raising wide_bn_max_k and disabling bm32 (0 disables even when avg_rows == 0).
    let tuned = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "moe_mmq.bm32_max_avg_rows=0,moe_mmq.wide_bn_max_k=2048",
        )],
    );
    assert_eq!(
        moe_mmq_tile_choice(&tuned, Q4K, 1, 2048, 256, 64, 2),
        (false, true)
    );
    assert_eq!(
        moe_mmq_tile_choice(&tuned, Q4K, 1, 2049, 256, 64, 2),
        (false, false)
    );
}

/// `moe_mmq.bm32_max_avg_rows = 0` disables the `BM=32` tile on every route, including the decode
/// shapes whose mean rows per active expert rounds down to `0`: the mmq and the int8 coopmat
/// expert GEMM choosers share this rule (`moe_mmq_tile_choice`, `matmul_i8cm_kq_experts`).
#[test]
fn moe_mmq_small_tile_disables_bm32_at_zero_even_at_zero_rows() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let def = fixture_tuning("unknown");
    assert_eq!(def.moe_mmq_bm32_max_avg_rows, 24);
    assert!(moe_mmq_small_tile(&def, 0));
    assert!(moe_mmq_small_tile(&def, 24));
    assert!(!moe_mmq_small_tile(&def, 25));

    // One decode row routed to 2 of 8 experts: `1 * 2 / 8` floors to 0, the shape the unguarded
    // `avg_rows <= threshold` comparison picked BM=32 for.
    let avg_rows = moe_mmq_avg_rows(1, 8, 2);
    assert_eq!(avg_rows, 0, "1 row over 8 experts with top-2 floors to 0");
    assert!(moe_mmq_small_tile(&def, avg_rows));

    let off = fixture_tuning_env("unknown", &[("INFR_TUNE", "moe_mmq.bm32_max_avg_rows=0")]);
    assert_eq!(off.moe_mmq_bm32_max_avg_rows, 0);
    assert!(
        !moe_mmq_small_tile(&off, avg_rows),
        "0 disables BM=32 even at avg_rows == 0"
    );
    assert!(!moe_mmq_small_tile(&off, 0));
    assert!(!moe_mmq_small_tile(&off, 1));

    let tuned = fixture_tuning_env("unknown", &[("INFR_TUNE", "moe_mmq.bm32_max_avg_rows=8")]);
    assert!(moe_mmq_small_tile(&tuned, 8));
    assert!(!moe_mmq_small_tile(&tuned, 9));
}

/// `moe_mmq.bm16_max_avg_rows` admits the 16-row tile only when set (0 disables, the default)
/// and at or below the threshold; the `_xp16` kernel build exists on the int8 coopmat
/// Q4_K/Q6_K expert GEMMs only, while `Q5_0`/`Q8_0` (and `MXFP4`) carry the 64/32-row builds
/// only.
#[test]
fn moe_mmq_bm16_tile_needs_its_threshold_and_an_i8cm_kq_build() {
    use crate::caps::I8cmLayout;
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    use infr_core::DType::{Mxfp4, Q4K, Q5_0, Q6K, Q8_0};

    let def = fixture_tuning("unknown");
    assert_eq!(def.moe_mmq_bm16_max_avg_rows, 0);
    assert!(!moe_mmq_bm16_ok(&def, 256, 128, 8));
    assert!(
        !moe_mmq_bm16_ok(&def, 0, 128, 8),
        "0 disables the 16-row tile"
    );

    // 256 rows × top-8 over 128 experts is 16 rows per expert (DiffusionGemma's denoise).
    let on = fixture_tuning_env("unknown", &[("INFR_TUNE", "moe_mmq.bm16_max_avg_rows=16")]);
    assert!(moe_mmq_bm16_ok(&on, 256, 128, 8));
    assert!(
        !moe_mmq_bm16_ok(&on, 272, 128, 8),
        "17 rows per expert is past the threshold"
    );

    for (dt, name) in [
        (Q4K, "native_gemm_i8cm_q4k_xp16"),
        (Q6K, "native_gemm_i8cm_q6k_xp16"),
    ] {
        assert!(crate::kernels::native_gemm_i8cm_kq_xp16_ok(dt));
        assert_eq!(
            crate::kernels::native_gemm_i8cm_kq_xp_spv(dt, 16, I8cmLayout::Rdna3Interleaved)
                .map(|(n, _)| n),
            Some(name)
        );
    }
    assert!(!crate::kernels::native_gemm_i8cm_kq_xp16_ok(Mxfp4));
    assert!(
        crate::kernels::native_gemm_i8cm_kq_xp_spv(Mxfp4, 16, I8cmLayout::Rdna3Interleaved)
            .is_none()
    );
    for (dt, xp, xp32) in [
        (
            Mxfp4,
            "native_gemm_i8cm_mxfp4_xp",
            "native_gemm_i8cm_mxfp4_xp32",
        ),
        (
            Q5_0,
            "native_gemm_i8cm_q5_0_xp",
            "native_gemm_i8cm_q5_0_xp32",
        ),
        (
            Q8_0,
            "native_gemm_i8cm_q8_0_xp",
            "native_gemm_i8cm_q8_0_xp32",
        ),
    ] {
        assert!(
            !crate::kernels::native_gemm_i8cm_kq_xp16_ok(dt),
            "{dt:?} has no 16-row tile"
        );
        assert!(
            crate::kernels::native_gemm_i8cm_kq_xp_spv(dt, 16, I8cmLayout::Rdna3Interleaved)
                .is_none(),
            "{dt:?} has no 16-row tile build"
        );
        for (tile, want) in [(64usize, xp), (32, xp32)] {
            assert_eq!(
                crate::kernels::native_gemm_i8cm_kq_xp_spv(dt, tile, I8cmLayout::Rdna3Interleaved)
                    .map(|(n, _)| n),
                Some(want)
            );
            let (gfx12, _) =
                crate::kernels::native_gemm_i8cm_kq_xp_spv(dt, tile, I8cmLayout::Gfx12Blocked)
                    .expect("i8cm gfx12 build");
            assert_eq!(gfx12, format!("{want}_gfx12"));
        }
    }
}

/// `moe_paged_hit` gates the layer's id-GEMV indirect args on every routed expert being resident
/// in every role's frozen LUT window, and records the miss flag the host reads to decide a
/// rollback. A full hit writes the exact grids the direct path would dispatch; one NOT_RESIDENT
/// entry in either role zeroes every role's x group count and sets the layer's miss slot (leaving
/// other layers' slots untouched).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_paged_hit_gates_indirect_args_and_reports_misses() {
    let be = be_with(|_| {});
    let (n_slots, n_expert) = (2usize, 4usize);
    let (gate_w, up_w, down_w) = (0u32, 4u32, 8u32);
    let grid = |x: u32| -> [u32; 2] { [x, 2] };
    let run = |roles: u32, tape_vals: &[u32], ids: &[u32]| -> (Vec<u32>, Vec<u32>) {
        let ids_b = be.alloc(ids.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(ids_b.as_ref(), bytemuck::cast_slice(ids))
            .unwrap();
        let tape_b = be.alloc(tape_vals.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(tape_b.as_ref(), bytemuck::cast_slice(tape_vals))
            .unwrap();
        let args = be.alloc(2 * 12 * 4, BufferUsage::Activations).unwrap();
        let miss = be.alloc(8, BufferUsage::Readback).unwrap();
        be.upload(miss.as_ref(), &[0u8; 8]).unwrap();
        let rec = be.recorder().unwrap();
        rec.moe_paged_hit(
            ids_b.as_ref(),
            tape_b.as_ref(),
            args.as_ref(),
            miss.as_ref(),
            n_slots,
            n_expert,
            gate_w,
            up_w,
            down_w,
            roles,
            0,
            0,
            grid(4),
            grid(5),
            grid(6),
        );
        rec.finish().unwrap();
        let mut ab = vec![0u32; 12];
        be.download(args.as_ref(), bytemuck::cast_slice_mut(&mut ab))
            .unwrap();
        let mut mb = vec![0u32; 2];
        be.download(miss.as_ref(), bytemuck::cast_slice_mut(&mut mb))
            .unwrap();
        (ab, mb)
    };
    let residents = {
        let mut t = vec![0u32; 12];
        for (i, v) in t.iter_mut().enumerate() {
            *v = (i % n_expert) as u32;
        }
        t
    };
    let gz_pad = |args: &[u32]| {
        for d in 0..3 {
            assert_eq!(args[d * 4 + 2], 1, "role {d}'s gz word");
            assert_eq!(args[d * 4 + 3], 0, "role {d}'s pad word");
        }
    };
    let (args, miss) = run(3, &residents, &[1, 3]);
    assert_eq!(miss, [0, 0], "a full hit must clear the miss flag");
    assert_eq!(
        &args[0..12],
        &[4, 2, 1, 0, 5, 2, 1, 0, 6, 2, 1, 0],
        "a full hit must publish each role's grid"
    );
    gz_pad(&args);

    // Fused gate_up (roles = 2): the up args slot stays the unused [0, 1, 1, 0] grid even when
    // its own grid was supplied.
    let (args, miss) = run(2, &residents, &[1, 3]);
    assert_eq!(miss, [0, 0], "a full hit must clear the miss flag");
    assert_eq!(
        &args[0..12],
        &[4, 2, 1, 0, 0, 1, 1, 0, 6, 2, 1, 0],
        "roles = 2 must leave the up args slot at its unused grid"
    );
    gz_pad(&args);

    let mut missing = residents.clone();
    missing[down_w as usize + 3] = infr_core::pager::NOT_RESIDENT;
    let (args, miss) = run(3, &missing, &[1, 3]);
    assert_eq!(miss, [1, 0], "a miss must set only its layer's slot");
    for d in 0..3 {
        assert_eq!(
            args[d * 4],
            0,
            "role {d}'s x group count must be zeroed on a miss"
        );
    }
    gz_pad(&args);

    // An expert id past n_expert is a miss without reading past any tape window.
    let (args, miss) = run(3, &residents, &[1, n_expert as u32]);
    assert_eq!(
        miss,
        [1, 0],
        "an out-of-range expert id must set only its layer's slot"
    );
    assert_eq!(
        &args[0..12],
        &[0, 2, 1, 0, 0, 1, 1, 0, 0, 2, 1, 0],
        "an out-of-range expert id must zero every role's x grid"
    );
    gz_pad(&args);

    let (args, miss) = run(2, &residents, &[n_expert as u32, 1]);
    assert_eq!(miss, [1, 0], "a roles = 2 miss must set its layer's slot");
    assert_eq!(
        &args[0..12],
        &[0, 2, 1, 0, 0, 1, 1, 0, 0, 2, 1, 0],
        "a roles = 2 miss must zero the role grids it uses and keep up unused"
    );
    gz_pad(&args);
}

/// The barrier that orders the hit check's arguments before an indirect read is recorded though
/// another pass, and its barrier, comes between the check and the id-GEMVs.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_barrier_between_the_hit_check_and_the_gemvs_covers_the_indirect_read() {
    let be = be_with(|_| {});
    let buf = |words: usize| be.alloc(words * 4, BufferUsage::Activations).unwrap();
    let (ids, tape, args, miss, y) = (buf(1), buf(3), buf(12), buf(1), buf(64));
    let rec = be.recorder().unwrap();
    rec.moe_paged_hit(
        ids.as_ref(),
        tape.as_ref(),
        args.as_ref(),
        miss.as_ref(),
        1,
        1,
        0,
        1,
        2,
        3,
        0,
        0,
        [1, 1],
        [1, 1],
        [1, 1],
    );
    assert_eq!(rec.indirect_barriers.get(), 0);
    // Two writes of one buffer: a barrier between them.
    rec.scale(y.as_ref(), 2.0, 64);
    rec.scale(y.as_ref(), 2.0, 64);
    assert_eq!(rec.indirect_barriers.get(), 1);
    rec.finish().unwrap();
}

/// `moe_paged_hit` refuses any binding short of the window it indexes, before recording any
/// dispatch, and only requires the up window when `roles >= 3`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_paged_hit_refuses_bindings_short_of_their_windows() {
    let be = be_with(|_| {});
    let buf = |bytes: usize| be.alloc(bytes.max(4), BufferUsage::Activations).unwrap();
    let call = |roles: u32,
                gate_w: u32,
                up_w: u32,
                down_w: u32,
                sizes: [usize; 4]|
     -> std::result::Result<(), String> {
        let ids_b = buf(sizes[0]);
        let tape_b = buf(sizes[1]);
        let args_b = buf(sizes[2]);
        let miss_b = buf(sizes[3]);
        let rec = be.recorder().unwrap();
        rec.moe_paged_hit(
            ids_b.as_ref(),
            tape_b.as_ref(),
            args_b.as_ref(),
            miss_b.as_ref(),
            2,
            4,
            gate_w,
            up_w,
            down_w,
            roles,
            0,
            1,
            [4, 2],
            [5, 2],
            [6, 2],
        );
        let result = rec.take_failure().map_err(|e| e.to_string());
        rec.discard().unwrap();
        result
    };
    // Extents: ids 8, tape covers gate 16 / up 32 / down 48 bytes, args 48, miss at slot 1 is 8.
    assert!(
        call(3, 0, 4, 8, [8, 48, 48, 8]).is_ok(),
        "a call whose bindings cover every window must record cleanly"
    );
    assert!(
        call(2, 0, 12, 4, [8, 48, 48, 8]).is_ok(),
        "roles = 2 does not read the up window"
    );
    for (what, result) in [
        ("ids", call(3, 0, 4, 8, [4, 48, 48, 8])),
        ("tape", call(3, 12, 4, 0, [8, 48, 48, 8])),
        ("tape", call(3, 0, 12, 4, [8, 48, 48, 8])),
        ("tape", call(3, 0, 4, 12, [8, 48, 48, 8])),
        ("args", call(3, 0, 4, 8, [8, 48, 44, 8])),
        ("miss", call(3, 0, 4, 8, [8, 48, 48, 4])),
    ] {
        let why = result.expect_err("the short binding must fail the recording");
        assert!(
            why.contains(&format!("moe_paged_hit: {what} holds")),
            "{what}: unexpected error {why}"
        );
    }
}
