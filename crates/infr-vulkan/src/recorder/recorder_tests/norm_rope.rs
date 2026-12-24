//! Norms and rope.

use super::*;

/// `kernels.vulkan.force_wave64` puts a device that can pin 32 on the wave64 path a GCN part
/// takes: no cooperative-matrix tier, the subgroup range a wave64-only part reports, and a
/// subgroup reduction (rmsnorm: `subgroupAdd`, `subgroupElect`, `gl_SubgroupID`,
/// `gl_NumSubgroups`) still matching the host. Skips on a device that cannot pin 64.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn force_wave64_takes_the_wave64_path() {
    let c = VulkanBackend::new().unwrap().capabilities();
    if !(c.subgroup_min <= 64 && 64 <= c.subgroup_max) {
        eprintln!(
            "skipped: subgroup range [{}, {}]",
            c.subgroup_min, c.subgroup_max
        );
        return;
    }
    let be = be_with(|v| v.force_wave64 = true);
    assert!(be.shared.wave64);
    let c = be.capabilities();
    assert_eq!((c.subgroup_min, c.subgroup_max), (64, 64));
    assert_eq!(
        (c.coopmat_f16, c.coopmat_f8, c.coopmat_i8, c.coopmat_bf16),
        (None, None, None, None),
        "a coopmat fragment spans the whole 64-lane subgroup"
    );
    assert!(
        !c.f4_coopmat,
        "a coopmat fragment spans the whole 64-lane subgroup"
    );
    // 3 rows of 1000: every 256-lane workgroup reduces across all of its subgroups.
    let (rows, dim, eps) = (3usize, 1000usize, 1e-5f32);
    let x: Vec<f32> = (0..rows * dim)
        .map(|i| ((i * 37 % 101) as f32) * 0.02 - 1.0)
        .collect();
    let w: Vec<f32> = (0..dim).map(|i| 1.0 + (i % 7) as f32 * 0.05).collect();
    let got = be.rmsnorm(&x, &w, rows, dim, eps).unwrap();
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let ms = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (ms + eps).sqrt();
        for i in 0..dim {
            let want = row[i] * scale * w[i];
            let g = got[r * dim + i];
            assert!((g - want).abs() < 1e-4, "row {r} col {i}: {g} vs {want}");
        }
    }
}

/// A device whose compute limits hold the 256-thread `rmsnorm` but not the 1024-wide `rmsnorm_wide`
/// (its workgroup size, or the subgroups it takes at the pinned width) decodes a wide hidden norm
/// (`rows == 1`, `dim >= 2048`) on the narrow kernel — the selection asks the same predicate the
/// pipeline build enforces — and gets the right answer, where choosing the wide kernel regardless
/// would be refused at build.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn rmsnorm_falls_back_to_the_narrow_kernel_on_a_small_device() {
    let be = be_with(|_| {});
    let device = be.shared.kernel_limits;
    let narrow_x = crate::caps::KernelLimits {
        workgroup_invocations: 256,
        workgroup_size: [256, 256, 64],
        ..device
    };
    // 16 subgroups hold the narrow kernel at either width, and the wide one only at 64 lanes.
    let few_subgroups = crate::caps::KernelLimits {
        workgroup_subgroups: 16,
        ..device
    };
    let shape = crate::spec::Shape::Pinned(32);
    let wave64 = be.shared.wave64;
    let wide_spv = crate::kernels::rmsnorm_wide_spv();
    assert!(!narrow_x.admits(wide_spv, shape, wave64));
    assert_eq!(few_subgroups.admits(wide_spv, shape, wave64), wave64);
    let (dim, eps) = (4096usize, 1e-6f32);
    let x: Vec<f32> = (0..dim).map(|i| ((i % 23) as f32 - 11.0) * 0.07).collect();
    let w: Vec<f32> = (0..dim).map(|i| 1.0 + (i % 7) as f32 * 0.01).collect();
    let (bx, bw) = (upf32(&be, &x), upf32(&be, &w));
    let by = be.alloc(dim * 4, BufferUsage::Readback).unwrap();
    // The subgroup-count limits first: the narrow build they dispatch stays in the cache, and a
    // cache hit is not checked again.
    for small in [few_subgroups, narrow_x] {
        assert!(small.admits(crate::kernels::rmsnorm_spv(), shape, wave64));
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(Some(small)));
        let rec = be.recorder().unwrap();
        rec.rmsnorm(bx.as_ref(), bw.as_ref(), by.as_ref(), 1, dim, eps);
        rec.finish().unwrap();
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
        let mut got = vec![0f32; dim];
        be.download(by.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let ms = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / dim as f64;
        let inv = 1.0 / (ms + f64::from(eps)).sqrt();
        let err = got
            .iter()
            .zip(x.iter().zip(&w))
            .map(|(g, (xv, wv))| (f64::from(*g) - f64::from(*xv) * inv * f64::from(*wv)).abs())
            .fold(0f64, infr_testkit::nan_max64);
        assert!(err < 1e-5, "narrow rmsnorm at dim {dim}: max_err={err:e}");
    }
}

/// Every recorder rope dispatch site against `ops::tests::host_rope`, through `dispatch_wide`
/// at two shapes: one whose last workgroup is ragged, and, with the split point lowered, one
/// whose grid takes the 2-D split and ends in a padding workgroup. Each output starts NaN, so a
/// (token, head) pair the grid leaves out fails the bound; the grid each site recorded is
/// pinned to one thread per pair in `ROPE_WG`-wide workgroups, so a grid too large fails too.
/// `elementwise_ops_split_wide_grids` cannot catch a short grid: both of its runs use one.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn rope_recorder_matches_host() {
    use crate::ops::tests::host_rope;
    const HD: usize = 16;
    // Short of HD, so the pass-through tail is covered too.
    const RD: usize = 12;
    const THETA: f32 = 1e4;
    // The device's pow/sin/cos against the host's, at positions under 32, on inputs in
    // [-1, 1]: the eager `rope_matches_host`'s bound.
    const TOL_F32: f32 = 1e-4;
    // The f16 builds also round outputs under 2 in magnitude to half precision, half an ulp
    // of which is 2^-11 (4.9e-4) in [1, 2).
    const TOL_F16: f32 = 1e-3;
    const POS: usize = 2;
    // The record-once builds read their position from `params`.
    const P_POS: u32 = 3;
    #[derive(Clone, Copy)]
    enum Out {
        F32,
        F16,
        F16At,
    }
    type RopeOp<'a> = Box<dyn Fn(&Recorder, &dyn Buffer, usize, usize) + 'a>;

    let be = be_with(|_| {});
    let ff: Vec<f32> = (0..RD / 2).map(|i| 1.0 + 0.5 * i as f32).collect();
    let ffb = upf32(&be, &ff);
    let params = be.alloc(8, BufferUsage::Activations).unwrap();
    be.upload(params.as_ref(), bytemuck::cast_slice(&[P_POS, 0]))
        .unwrap();
    let (ffb, params) = (ffb.as_ref(), params.as_ref());
    let rf = be.rope_freq_table(THETA, RD).unwrap();
    let rf = rf.as_ref();
    // (tokens, heads, split point): 143 pairs in three workgroups, the last ragged; then 645
    // pairs in 11 workgroups, split at three into a 3 x 4 grid with one padding workgroup.
    for (t, nh, split) in [(13usize, 11usize, None), (5, 129, Some(3u32))] {
        let n = t * nh * HD;
        let x: Vec<f32> = (0..n)
            .map(|i| ((i * 37) % 101) as f32 * 0.02 - 1.0)
            .collect();
        let xb = upf32(&be, &x);
        let xb = xb.as_ref();
        let rope = |neox, back, ff: bool| -> RopeOp {
            Box::new(move |r, y, t, nh| {
                let ff = ff.then_some(ffb);
                r.rope(xb, y, t, nh, HD, RD, THETA, rf, POS, ff, neox, back)
            })
        };
        let cases: Vec<(&str, Out, u32, bool, bool, bool, RopeOp)> = vec![
            (
                "rope",
                Out::F32,
                POS as u32,
                false,
                false,
                false,
                rope(false, false, false),
            ),
            (
                "rope_neox",
                Out::F32,
                POS as u32,
                false,
                true,
                false,
                rope(true, false, false),
            ),
            (
                "rope_back",
                Out::F32,
                POS as u32,
                false,
                false,
                true,
                rope(false, true, false),
            ),
            (
                "rope_ff",
                Out::F32,
                POS as u32,
                true,
                false,
                false,
                rope(false, false, true),
            ),
            (
                "rope_ff_neox",
                Out::F32,
                POS as u32,
                true,
                true,
                false,
                rope(true, false, true),
            ),
            (
                "rope_ff_back",
                Out::F32,
                POS as u32,
                true,
                false,
                true,
                rope(false, true, true),
            ),
            (
                "rope_f16",
                Out::F16,
                POS as u32,
                false,
                false,
                false,
                Box::new(|r, y, t, nh| r.rope_f16(xb, y, t, nh, HD, RD, THETA, rf, POS, 0, None)),
            ),
            (
                "rope_f16_ff",
                Out::F16,
                POS as u32,
                true,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    r.rope_f16(xb, y, t, nh, HD, RD, THETA, rf, POS, 0, Some(ffb))
                }),
            ),
            (
                "rope_f16_dyn",
                Out::F16,
                P_POS,
                false,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    r.rope_f16_dyn(xb, params, y, t, nh, HD, RD, THETA, rf, 0, None)
                }),
            ),
            (
                "rope_f16_dyn_ff",
                Out::F16,
                P_POS,
                true,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    r.rope_f16_dyn(xb, params, y, t, nh, HD, RD, THETA, rf, 0, Some(ffb))
                }),
            ),
            (
                "rope_f16_bda",
                Out::F16At,
                POS as u32,
                false,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    let a = y.device_addr().unwrap();
                    r.rope_f16_at(xb, y, a, t, nh, HD, RD, THETA, rf, POS, 0, None)
                }),
            ),
            (
                "rope_f16_ff_bda",
                Out::F16At,
                POS as u32,
                true,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    let a = y.device_addr().unwrap();
                    r.rope_f16_at(xb, y, a, t, nh, HD, RD, THETA, rf, POS, 0, Some(ffb))
                }),
            ),
            (
                "rope_f16_dyn_bda",
                Out::F16At,
                P_POS,
                false,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    let a = y.device_addr().unwrap();
                    r.rope_f16_dyn_at(xb, params, y, a, t, nh, HD, RD, THETA, rf, 0, None)
                }),
            ),
            (
                "rope_f16_dyn_ff_bda",
                Out::F16At,
                P_POS,
                true,
                false,
                false,
                Box::new(|r, y, t, nh| {
                    let a = y.device_addr().unwrap();
                    r.rope_f16_dyn_at(xb, params, y, a, t, nh, HD, RD, THETA, rf, 0, Some(ffb))
                }),
            ),
        ];
        for (name, out, pos0, with_ff, neox, back, op) in &cases {
            let (y, tol) = match out {
                Out::F32 => (nan_buffer(&be, n * 4, BufferUsage::Activations), TOL_F32),
                Out::F16 => (nan_buffer(&be, n * 2, BufferUsage::Activations), TOL_F16),
                Out::F16At => (nan_buffer(&be, n * 2, BufferUsage::KvCache), TOL_F16),
            };
            let (n_split, grids) = record_counting_grids(&be, split, |r| op(r, y.as_ref(), t, nh));
            assert_eq!(n_split > 0, split.is_some(), "{name} {t}x{nh}: split taken");
            let got = match out {
                Out::F32 => download_f32(&be, y.as_ref(), n),
                Out::F16 | Out::F16At => download_f16(&be, y.as_ref(), n),
            };
            let ff = with_ff.then_some(&ff[..]);
            let want = host_rope(&x, t, nh, HD, RD, THETA, *pos0 as usize, ff, *neox, *back);
            let worst = got
                .iter()
                .zip(&want)
                .fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            eprintln!("{name} {t}x{nh}: worst |gpu - host| {worst:.3e}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= tol,
                    "{name} {t}x{nh}: element {i} (token {}, head {}): {g} vs {w}",
                    i / (nh * HD),
                    i / HD % nh,
                );
            }
            let groups = (t * nh).div_ceil(ROPE_WG) as u32;
            assert_eq!(
                grids,
                [(*name, wide_grid(groups, split))],
                "{name} {t}x{nh}"
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "one run's inputs, shape and build, which the tests vary one at a time"
)]
fn run_qk_norm_rope(
    rows: usize,
    nheads: usize,
    hd: usize,
    rope_dim: usize,
    theta: f32,
    rope_pos: usize,
    out_base: usize,
    with_ff: bool,
) {
    let be = VulkanBackend::new().unwrap();
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let x = synth(rows * nheads * hd, 1);
    let nw: Vec<f32> = synth(hd, 2).iter().map(|v| v + 1.05).collect(); // ~gemma norm weights near 1
                                                                      // proportional-rope freq_factors: first quarter rotate (1.0), rest unrotated (1e30) — like gemma4
    let ff: Vec<f32> = (0..rope_dim / 2)
        .map(|p| if p < rope_dim / 4 { 1.0 } else { 1e30 })
        .collect();
    let bx = upf32(&be, &x);
    let bnw = upf32(&be, &nw);
    let bff = upf32(&be, &ff);
    let y_len = (out_base + rows) * nheads * hd;
    let by = be.alloc(y_len * 2, BufferUsage::Readback).unwrap(); // f16 out
    let rec = be.recorder().unwrap();
    rec.qk_norm_rope(
        bx.as_ref(),
        bnw.as_ref(),
        by.as_ref(),
        rows,
        nheads,
        hd,
        rope_dim,
        theta,
        &*be.rope_freq_table(theta, rope_dim).unwrap(),
        rope_pos,
        out_base,
        1e-6,
        if with_ff { Some(bff.as_ref()) } else { None },
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; y_len * 2];
    be.download(by.as_ref(), &mut bytes).unwrap();
    let got: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| half::f16::from_bits(u16::from_le_bytes(c)).to_f32())
        .collect();
    let want = qk_norm_rope_cpu(
        &x,
        &nw,
        rows,
        nheads,
        hd,
        rope_dim,
        theta,
        rope_pos,
        out_base,
        1e-6,
        if with_ff { Some(&ff) } else { None },
    );
    // compare only the rows the kernel actually wrote (out_base..out_base+rows)
    let mut err = 0f32;
    for r in 0..rows {
        for h in 0..nheads {
            for i in 0..hd {
                let idx = ((out_base + r) * nheads + h) * hd + i;
                err = infr_testkit::nan_max(err, (got[idx] - want[idx]).abs());
            }
        }
    }
    println!(
        "qk_norm_rope rows={rows} nheads={nheads} hd={hd} rope_dim={rope_dim} ff={with_ff} max_err={err:e}"
    );
    assert!(err < 1e-2, "qk_norm_rope mismatch: {err}");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn qk_norm_rope_matches_cpu() {
    run_qk_norm_rope(8, 4, 128, 128, 1e6, 0, 0, false); // qwen3 hd=128
    run_qk_norm_rope(8, 4, 256, 256, 1e4, 0, 0, false); // gemma3 hd=256
    run_qk_norm_rope(17, 16, 256, 256, 1e4, 5, 0, false); // gemma4 SWA Q (out_base=0)
    run_qk_norm_rope(17, 8, 256, 256, 1e4, 5, 5, false); // gemma4 SWA K (out_base=pos)
    run_qk_norm_rope(17, 16, 512, 512, 1e6, 5, 0, false); // gemma4 full Q
    run_qk_norm_rope(17, 1, 512, 512, 1e6, 5, 5, false); // gemma4 full K
    run_qk_norm_rope(17, 16, 512, 512, 1e6, 5, 0, true); // gemma4 full Q + freq_factors
    run_qk_norm_rope(17, 1, 512, 512, 1e6, 5, 5, true); // gemma4 full K + freq_factors
}
