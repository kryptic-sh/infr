//! Norms and rope.

use super::*;
use crate::kernel_precision::{DIV_ULPS, ROUNDED_ULPS, RSQRT_ULPS, store_ulp};
use crate::precision_table::Store;

/// `kernels.vulkan.force_wave64` puts a device that can pin 32 on the wave64 path a GCN part
/// takes: no cooperative-matrix tier, the subgroup range a wave64-only part reports, and a
/// subgroup reduction (rmsnorm: `subgroupAdd`, `subgroupElect`, `gl_SubgroupID`,
/// `gl_NumSubgroups`) still matching the host. Skips on a device that cannot pin 64.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn force_wave64_takes_the_wave64_path() {
    let c = VulkanBackend::new().unwrap().capabilities();
    if !(c.subgroup_min <= 64 && 64 <= c.subgroup_max) {
        infr_testkit::note_skip(&format_args!(
            "subgroup range [{}, {}]",
            c.subgroup_min, c.subgroup_max
        ));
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
/// at two shapes: one unsplit, and, with the split point lowered, one whose grid takes the 2-D
/// split and ends in padding workgroups. Each output starts NaN, so a (token, head) pair the grid
/// leaves out fails the bound; the grid each site recorded is pinned to one workgroup per pair,
/// so a grid too large fails too. `elementwise_ops_split_wide_grids` cannot catch a short grid:
/// both of its runs use one.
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
    // (tokens, heads, split point): 143 pairs in 143 workgroups unsplit; then 645 pairs in 645
    // workgroups, split at four into a 4 x 162 grid with three padding workgroups.
    for (t, nh, split) in [(13usize, 11usize, None), (5, 129, Some(4u32))] {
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
            let groups = (t * nh) as u32;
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
        0,
        0,
        0,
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

/// What an f32 → f16 store on `be` may do where Vulkan leaves it to the implementation.
struct F16Store {
    /// Declared by infr only where its probe saw truncation and the device allows the
    /// declaration (`spirv.rs`).
    rounds_to_nearest: bool,
    /// A subnormal result may read back as zero: no shader declares `DenormPreserve`.
    flushes_subnormals: bool,
}

/// Ask the backend's own `store_f16`: two values three quarters of an f16 step past ±1, and
/// values f16 holds only as subnormals.
fn probe_f16_store(be: &VulkanBackend) -> F16Store {
    // f16 has 10 fraction bits, so its step at 1 is 2^-10.
    let step = 2f32.powi(-10);
    let past = 1.0 + 0.75 * step;
    // The ends and the middle of f16's subnormal range: its least step, 2^-24, up to half its
    // least normal value, 2^-14.
    let subnormals = [-24, -20, -15].map(|e| 2f32.powi(e));
    let values: Vec<f32> = [past]
        .into_iter()
        .chain(subnormals)
        .flat_map(|v| [v, -v])
        .collect();
    let n = values.len();
    let src = upf32(be, &values);
    let dst = nan_buffer(be, n * 2, BufferUsage::Activations);
    let rec = be.recorder().unwrap();
    rec.store_f16(src.as_ref(), dst.as_ref(), n, 0);
    rec.finish().unwrap();
    let got = download_f16(be, dst.as_ref(), n);
    F16Store {
        rounds_to_nearest: got[..2] == [1.0 + step, -(1.0 + step)],
        flushes_subnormals: got[2..] != values[2..],
    }
}

/// One case of the fused QK norm and rope: q of `rows` rows and `nheads` heads of `hd`, its
/// first `rope_dim` elements rotated from position `pos` on.
#[derive(Clone, Copy, Debug)]
struct QkRopeCase {
    rows: usize,
    nheads: usize,
    hd: usize,
    rope_dim: usize,
    theta: f32,
    pos: u32,
    eps: f32,
}

/// Every output of a [`QkRopeCase`] in f64, with what f32 arithmetic may add to its error.
struct QkRopeHost {
    want: Vec<f64>,
    /// `|a| + |b|` of the two normalised inputs of an output's rotation, or `|value|` of an
    /// unrotated one.
    mag: Vec<f64>,
    f32_err: Vec<f64>,
}

/// The f64 result of `case` over `x` (each head's q followed by its gate) and the norm weights
/// `nw`. The angle is the one the kernels share with the CPU reference, `pos as f32 * freq` in
/// f32, so the bound holds the arithmetic on it and not the angle's own rounding.
fn qk_norm_rope_f64(case: QkRopeCase, x: &[f32], nw: &[f32]) -> QkRopeHost {
    let QkRopeCase {
        rows,
        nheads,
        hd,
        rope_dim,
        theta,
        pos,
        eps,
    } = case;
    // Error counts in ulps, each at most `f32::EPSILON` of its value. An add or multiply costs
    // `ROUNDED_ULPS`, which assumes round to nearest, as does taking the host's `pos * freq`
    // for the device's angle.
    let unit = f64::from(f32::EPSILON);
    // The shaders' `local_size_x`.
    const THREADS: usize = 64;
    // The sum of squares, all of one sign: the square, the adds of one thread's `hd / THREADS`
    // terms and the levels of the reduction tree over the threads.
    let sum = ((hd / THREADS) as f64 + f64::from(THREADS.ilog2())) * ROUNDED_ULPS;
    // The divide by `hd`, then `+ eps`.
    let mean = sum + DIV_ULPS + ROUNDED_ULPS;
    // `inversesqrt` halves its argument's error and adds its own.
    let scale = mean / 2.0 + RSQRT_ULPS;
    // `x * scale * nw`.
    let input = scale + 2.0 * ROUNDED_ULPS;
    // Sine and cosine are each within `ROPE_SINCOS_ABS`; a rotated output then takes a multiply
    // per term and one add (a contraction into `fma` only drops a rounding).
    let rotated = input + crate::ops::ROPE_SINCOS_ABS / unit + 2.0 * ROUNDED_ULPS;

    let freqs = infr_core::math::rope_freqs(theta, rope_dim);
    let half = rope_dim / 2;
    let n = rows * nheads * hd;
    let (mut want, mut mag, mut f32_err) = (vec![0f64; n], vec![0f64; n], vec![0f64; n]);
    for r in 0..rows {
        for h in 0..nheads {
            let q = &x[(r * nheads + h) * 2 * hd..][..hd];
            let mean_sq = q.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / hd as f64;
            let norm = 1.0 / (mean_sq + f64::from(eps)).sqrt();
            let v: Vec<f64> = q
                .iter()
                .zip(nw)
                .map(|(&q, &w)| f64::from(q) * norm * f64::from(w))
                .collect();
            let base = (r * nheads + h) * hd;
            for i in rope_dim..hd {
                want[base + i] = v[i];
                mag[base + i] = v[i].abs();
                f32_err[base + i] = input * unit * v[i].abs();
            }
            for p in 0..half {
                let (a, b) = (v[p], v[p + half]);
                let angle = f64::from((pos + r as u32) as f32 * freqs[p]);
                let (s, c) = angle.sin_cos();
                for (i, out) in [(p, a * c - b * s), (p + half, a * s + b * c)] {
                    want[base + i] = out;
                    mag[base + i] = a.abs() + b.abs();
                    f32_err[base + i] = rotated * unit * (a.abs() + b.abs());
                }
            }
        }
    }
    QkRopeHost { want, mag, f32_err }
}

/// A recorder entry for the fused QK norm and rope, by the kernel it dispatches.
#[derive(Clone, Copy)]
enum QkRopeBuild {
    Plain,
    PlainDyn,
    Interleaved,
    InterleavedDyn,
}

impl QkRopeBuild {
    const ALL: [Self; 4] = [
        Self::Plain,
        Self::PlainDyn,
        Self::Interleaved,
        Self::InterleavedDyn,
    ];

    fn kernel(self) -> &'static str {
        match self {
            Self::Plain => "qk_norm_rope",
            Self::PlainDyn => "qk_norm_rope_dyn",
            Self::Interleaved => "qk_norm_rope_interleaved",
            Self::InterleavedDyn => "qk_norm_rope_interleaved_dyn",
        }
    }

    /// Run `case` over `x` and `nw` and return q's f16 outputs, holding the dispatch to this
    /// build's kernel.
    fn run(self, be: &VulkanBackend, case: QkRopeCase, x: &[f32], nw: &[f32]) -> Vec<f32> {
        let QkRopeCase {
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            pos,
            eps,
        } = case;
        let (x, nw) = (upf32(be, x), upf32(be, nw));
        let (x, nw) = (x.as_ref(), nw.as_ref());
        let params = be.alloc(8, BufferUsage::Activations).unwrap();
        be.upload(params.as_ref(), bytemuck::cast_slice(&[pos, 0]))
            .unwrap();
        let params = params.as_ref();
        let freqs = be.rope_freq_table(theta, rope_dim).unwrap();
        let freqs = freqs.as_ref();
        let n = rows * nheads * hd;
        let y = nan_buffer(be, n * 2, BufferUsage::Activations);
        let (head, row) = (2 * hd, nheads * 2 * hd);
        let at = pos as usize;
        let (_, grids) = record_counting_grids(be, None, |rec| {
            let y = y.as_ref();
            match self {
                Self::Plain => rec.qk_norm_rope(
                    x, nw, y, rows, nheads, hd, rope_dim, theta, freqs, at, 0, eps, None, 0, row,
                    head,
                ),
                Self::PlainDyn => rec.qk_norm_rope_dyn(
                    x, nw, params, None, y, rows, nheads, hd, rope_dim, theta, freqs, 0, eps, 0, 0,
                    row, head,
                ),
                Self::Interleaved => rec.qk_norm_rope_interleaved(
                    x, nw, y, rows, nheads, hd, rope_dim, theta, freqs, at, 0, eps, row,
                ),
                Self::InterleavedDyn => rec.qk_norm_rope_interleaved_dyn(
                    x, nw, params, y, rows, nheads, hd, rope_dim, theta, freqs, 0, eps, row,
                ),
            }
        });
        let groups = (rows * nheads) as u32;
        assert_eq!(grids, [(self.kernel(), wide_grid(groups, None))]);
        download_f16(be, y.as_ref(), n)
    }
}

/// Each output of the fused QK norm and rope's f16 builds without frequency factors that write
/// a bound buffer (static or dynamic position, packed or interleaved source), over q beside its
/// gate, is within the f16 store's rounding and the f32 arithmetic's own error of the f64 result
/// at the shared angle, near the origin and deep in a context.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn qk_norm_rope_builds_match_f64_at_the_shared_angle() {
    let be = be_with(|_| {});
    let store = probe_f16_store(&be);
    // How much of an f16 step the store may be off by.
    let steps = if store.rounds_to_nearest { 0.5 } else { 1.0 };
    // f16's least normal value.
    let min_normal = f64::from(half::f16::MIN_POSITIVE);
    let mut rng = rngr::XorShift64::new(0x716b_726f_7065);
    let mut uniform = |n: usize, mid: f32| -> Vec<f32> {
        (0..n).map(|_| mid + 2.0 * rng.next_f32() - 1.0).collect()
    };
    let (rows, nheads, eps) = (64usize, 8usize, 1e-6f32);
    for (hd, rope_dim, theta) in [(256, 64, 1e7f32), (128, 128, 1e6), (256, 256, 1e6)] {
        for pos in [0u32, 16, 200, 2048, 16384, 32704] {
            let case = QkRopeCase {
                rows,
                nheads,
                hd,
                rope_dim,
                theta,
                pos,
                eps,
            };
            let x = uniform(rows * nheads * 2 * hd, 0.0);
            // Norm weights uniform in [0, 2).
            let nw = uniform(hd, 1.0);
            let host = qk_norm_rope_f64(case, &x, &nw);
            let slack: Vec<f64> = host
                .want
                .iter()
                .zip(&host.f32_err)
                .map(|(w, e)| {
                    let top = w.abs() + e;
                    let rounding = steps * store_ulp(Store::F16, top);
                    // An output that may be subnormal may be lost whole where the store
                    // flushes.
                    if store.flushes_subnormals && w.abs() - e < min_normal {
                        rounding.max(top)
                    } else {
                        rounding
                    }
                })
                .collect();
            let bound: Vec<f64> = slack
                .iter()
                .zip(&host.f32_err)
                .map(|(s, e)| s + e)
                .collect();
            for build in QkRopeBuild::ALL {
                let got = build.run(&be, case, &x, &nw);
                // The per-output bound only: an f16 store hides what an RMS of f32 error
                // would show (see `infr_testkit::bound::score`).
                let score =
                    infr_testkit::bound::score_each(&got, &host.want, &host.mag, &bound, &slack);
                let name = build.kernel();
                eprintln!(
                    "{name} {case:?} steps {steps} flush {}: {}",
                    store.flushes_subnormals,
                    score.worst_in_bound()
                );
                let i = score.worst_index;
                assert!(
                    score.worst_ratio <= 1.0,
                    "{name} {case:?}: {}: {} vs {}, bound {:e}",
                    score.worst_output(),
                    got[i],
                    host.want[i],
                    bound[i],
                );
            }
        }
    }
}
