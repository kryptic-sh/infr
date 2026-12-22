//! The subgroup decode GEMV (`native_gemv_sg.comp`, Q6_K) at every width the device can pin,
//! natively and on the wave64 path, at every `gemv_sg.rows`, plain and with a fused residual.
//! The cases drive the recorder's routed dispatchers, so the route that picks the build is run,
//! and check that the kernel cache then holds one pipeline of the name, under the case's width and
//! rows. That is the cache's key, not what the dispatch ran: `spec_tests`' probe reads the lanes a
//! specialization really runs.
//!
//! **The reference and the bound** are the float GEMV's: the exact sum of the f32 activations
//! times the decoded weights (plus the residual), [`bound::score`]'s `2·γ(k)`, and the RMS
//! against a host f32 sum in the width's own order ([`Order::LaneBlocks`], fused). The order sets
//! the RMS floor; `measure_reduction_orders` reports both readings of it, fused and not.
//!
//! **What may not move the output's bits**, on one device: the rows of a workgroup (an output's
//! own accumulator and reduction are the same at each), and whether 32 lanes are a native subgroup
//! or the `wave64.glsl` emulation of one.

use super::direct::{down_f32, record, run_direct_family, up, up_f32, DirectCase, Judged};
use super::elementwise::backend;
use super::{reference_n, Lcg, X_DECADES};
use crate::precision::F32_LINEAR;
use crate::spec::{KernelParams, EMULATED_WIDTH};
use crate::spec_tests::tests::backend_at_width;
use crate::work::{Family, Split};
use crate::VulkanBackend;
use infr_core::backend::BufferUsage;
use infr_core::emulate::order::{decode, dot_in_order, Order};
use infr_core::tensor::DType;
use infr_testkit::bound;

/// The case ids of this family, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 1] = ["sg_gemv"];

/// One width at one rows-per-workgroup, and the tuning pins that select it. The band is pinned
/// open so the small `out_f` of a case takes the route.
#[derive(Clone, Copy)]
struct Build {
    width: u32,
    rows: u32,
    tune: &'static [(&'static str, &'static str)],
}

macro_rules! builds {
    ($(($w:literal, $r:literal)),* $(,)?) => {
        [$(Build {
            width: $w,
            rows: $r,
            tune: &[
                ("gemv_sg.width", stringify!($w)),
                ("gemv_sg.rows", stringify!($r)),
                ("gemv_sg.min_out", "0"),
            ],
        }),*]
    };
}

const BUILDS: [Build; 12] = builds!(
    (8, 2),
    (8, 4),
    (8, 8),
    (16, 2),
    (16, 4),
    (16, 8),
    (32, 2),
    (32, 4),
    (32, 8),
    (64, 2),
    (64, 4),
    (64, 8),
);

/// `(in_f, out_f)`: whole 32-element sub-blocks, at least one per lane of the widest width and
/// some lanes a block short of others, and `out_f` short of a whole number of workgroups.
const SHAPES: [(usize, usize); 2] = [(2048, 131), (4096, 67)];

/// Floats allocated past `out_f`, holding [`SENTINEL`] so a store out of range shows.
const GUARD: usize = 64;

/// A value no case computes.
const SENTINEL: f32 = -7.5e30;

/// Q6_K blocks (llama.cpp's layout: 210 bytes per 256 elements) of random codes and half scales
/// with a fixed super scale of 2^-8, `n` of them.
fn q6k_weights(n: usize, rng: &mut Lcg) -> Vec<u8> {
    let mut w: Vec<u8> = (0..n * 210).map(|_| rng.bits() as u8).collect();
    for blk in w.as_chunks_mut::<210>().0 {
        blk[208..210].copy_from_slice(&[0x00, 0x1C]);
    }
    w
}

/// The f32 values the shader decodes `bytes` to, element by element.
fn q6k_values(bytes: &[u8]) -> Vec<f32> {
    decode(DType::Q6K, bytes)
        .iter()
        .flat_map(|b| {
            b.q.iter()
                .enumerate()
                .map(|(e, &q)| b.s[e / 16] * f32::from(q))
        })
        .collect()
}

/// The case's inputs: activations, weight bytes and residual, seeded by the shape alone, so every
/// build reads the same ones.
fn inputs(in_f: usize, out_f: usize) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
    let mut rng = Lcg::new(0x56e3 ^ (in_f * 7 + out_f) as u64);
    let x: Vec<f32> = (0..in_f).map(|_| rng.value(false, X_DECADES)).collect();
    let w = q6k_weights(in_f * out_f / 256, &mut rng);
    let r: Vec<f32> = (0..out_f).map(|_| rng.value(false, X_DECADES)).collect();
    (x, w, r)
}

/// Run the route on `be` and return its `out_f` outputs, after checking that nothing past them was
/// written and that the one pipeline of `stem` in the cache is keyed `want`.
fn run(
    be: &VulkanBackend,
    res: bool,
    (in_f, out_f): (usize, usize),
    stem: &str,
    want: KernelParams,
) -> Result<Vec<f32>, String> {
    let (x, w_bytes, residual) = inputs(in_f, out_f);
    let w = up(be, &w_bytes, BufferUsage::Weights);
    let addr = w.device_addr().ok_or("the weight has no device address")?;
    let xb = up_f32(be, &x, BufferUsage::Activations);
    let rb = up_f32(be, &residual, BufferUsage::Activations);
    let y = up_f32(be, &vec![SENTINEL; out_f + GUARD], BufferUsage::Activations);
    record(be, |rec| {
        if res {
            rec.linear_add_native_at(
                DType::Q6K,
                addr,
                xb.as_ref(),
                rb.as_ref(),
                y.as_ref(),
                1,
                in_f,
                out_f,
            );
        } else {
            rec.linear_native_routed_at(
                DType::Q6K,
                addr,
                0,
                xb.as_ref(),
                y.as_ref(),
                1,
                in_f,
                out_f,
            );
        }
        Ok(())
    })?;
    let built = be.built_kernel_params(stem);
    if built != [want] {
        return Err(format!("`{stem}` was built with {built:?}, not {want:?}"));
    }
    let mut got = down_f32(be, y.as_ref(), out_f + GUARD);
    if let Some(at) = got[out_f..]
        .iter()
        .position(|v| v.to_bits() != SENTINEL.to_bits())
    {
        return Err(format!("wrote output {}, past {out_f}", out_f + at));
    }
    got.truncate(out_f);
    Ok(got)
}

fn stem_of(res: bool) -> &'static str {
    if res {
        "native_q6k_sg_res"
    } else {
        "native_q6k_sg"
    }
}

fn case(build: Build, res: bool, shape: (usize, usize)) -> DirectCase {
    let stem = stem_of(res);
    let (in_f, out_f) = shape;
    DirectCase {
        family: "sg_gemv",
        label: format!(
            "width={} rows={} {in_f}x{out_f}{}",
            build.width,
            build.rows,
            if res { " res" } else { "" }
        ),
        stems: vec![stem],
        judged: stem,
        tune: build.tune,
        prec: Some(F32_LINEAR),
        run: Box::new(move |be| {
            let params = KernelParams {
                sg: build.width,
                rows: build.rows,
            };
            let got = run(be, res, shape, stem, params)?;
            let (x, w_bytes, residual) = inputs(in_f, out_f);
            let w = q6k_values(&w_bytes);
            let (mut want, mut mag) = reference_n(&F32_LINEAR, &x, &w, (1, in_f, out_f))?;
            let host = |fused: bool| -> Vec<f32> {
                let order = Order::LaneBlocks {
                    lanes: build.width as usize,
                    fused,
                };
                (0..out_f)
                    .map(|o| {
                        let dot = dot_in_order(order, &x, &w[o * in_f..(o + 1) * in_f]);
                        if res {
                            residual[o] + dot
                        } else {
                            dot
                        }
                    })
                    .collect()
            };
            if res {
                for (o, &r) in residual.iter().enumerate() {
                    want[o] += f64::from(r);
                    mag[o] += f64::from(r.abs());
                }
            }
            let differ = |host: &[f32]| {
                got.iter()
                    .zip(host)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            };
            let (fused, unfused) = (host(true), host(false));
            let floor = bound::score(&fused, &want, &mag, in_f, &|_| 0.0).rms_ratio;
            Ok(Judged {
                score: Some(bound::score(&got, &want, &mag, in_f, &|_| 0.0).with_floor(floor)),
                rms: true,
                fail: None,
                note: String::new(),
                order: vec![
                    ("lane blocks", differ(&unfused), out_f),
                    ("lane blocks fused", differ(&fused), out_f),
                ],
            })
        }),
    }
}

/// The cases of every build the device can run on the path the configuration asks for: its own,
/// or the wave64 path under `kernels.vulkan.force_wave64`. The widths it refuses are printed. The
/// two paths are compared in [`rows_and_the_emulation_leave_the_output_bits_alone`].
fn cases() -> Vec<DirectCase> {
    if backend(&[]).is_none() {
        return Vec::new();
    }
    let force_wave64 = infr_testkit::env_config().kernels.vulkan.force_wave64;
    let mut widths = Vec::new();
    for b in BUILDS.iter().step_by(3) {
        if backend_at_width(b.width, force_wave64).is_some() {
            widths.push(b.width);
        }
    }
    BUILDS
        .iter()
        .filter(|b| widths.contains(&b.width))
        .flat_map(|&b| {
            [false, true]
                .into_iter()
                .flat_map(move |res| SHAPES.map(|s| case(b, res, s)))
        })
        .collect()
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn sg_gemv_matches_its_emulation_at_every_width() {
    let cases = cases();
    if cases.is_empty() {
        say!("SKIPPED sg_gemv: no Vulkan device");
        return;
    }
    run_direct_family("sg_gemv", cases);
}

/// The measurement of [`super::measure_reduction_orders`] for this family.
pub(super) fn measure_sg_gemv_orders() {
    super::direct::measure_direct_orders("sg_gemv", cases());
}

/// The rows of a workgroup do not move an output's bits at any width, and neither does the wave64
/// path: there 32 lanes run as the `wave64.glsl` emulation, and the default width is the whole
/// wave, natively, with `W64` off.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn rows_and_the_emulation_leave_the_output_bits_alone() {
    if backend(&[]).is_none() {
        say!("SKIPPED: no Vulkan device");
        return;
    }
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let pinnable = |width: u32| backend_at_width(width, false).is_some();
    let (mut emulated_compared, mut wave64_default_compared) = (false, false);
    for res in [false, true] {
        for shape in SHAPES {
            // `pin_width` false leaves `gemv_sg.width` at its default.
            let out = |build: Build, force_wave64: bool, pin_width: bool| {
                let mut cfg = infr_testkit::env_config();
                cfg.kernels.vulkan.force_wave64 = force_wave64;
                for (key, value) in build.tune {
                    if pin_width || *key != "gemv_sg.width" {
                        cfg.kernels.vulkan.tune.pin(key, value);
                    }
                }
                let be = VulkanBackend::new_with(std::sync::Arc::new(cfg))
                    .unwrap_or_else(|e| panic!("width {}: {e}", build.width));
                let want = KernelParams {
                    sg: build.width,
                    rows: build.rows,
                };
                bits(
                    run(&be, res, shape, stem_of(res), want)
                        .unwrap_or_else(|e| panic!("width {}: {e}", build.width)),
                )
            };
            for group in BUILDS.chunks(3) {
                let width = group[0].width;
                if !pinnable(width) {
                    continue;
                }
                let first = out(group[0], false, true);
                for &b in &group[1..] {
                    assert_eq!(
                        out(b, false, true),
                        first,
                        "width {width} {shape:?} res={res}: rows {} moved bits",
                        b.rows
                    );
                }
                let wave64 = backend_at_width(width, true).is_some();
                if width == EMULATED_WIDTH && wave64 {
                    for &b in group {
                        assert_eq!(
                            out(b, true, true),
                            first,
                            "{shape:?} res={res} rows {}: the emulation moved bits",
                            b.rows
                        );
                    }
                    emulated_compared = true;
                }
                // The wave64 path's default is the 64-lane kernel.
                if width == 64 && wave64 {
                    for &b in group {
                        assert_eq!(
                            out(b, true, false),
                            first,
                            "{shape:?} res={res} rows {}: the wave64 default moved bits",
                            b.rows
                        );
                    }
                    wave64_default_compared = true;
                }
            }
        }
    }
    assert_eq!(
        wave64_default_compared,
        pinnable(64),
        "the wave64 default was compared wherever 64 can be pinned"
    );
    say!(
        "rows leave the bits alone; compared on the wave64 path: emulated 32 {emulated_compared}, \
         default 64 {wave64_default_compared}"
    );
}

/// Specialized pipelines are cut into ranges through their own `DISPATCH_BASE` twin: the route's
/// dispatch, tagged so the work bound cuts it, leaves the bits of the whole grid at a width and
/// rows that are not the source's defaults.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_cut_dispatch_runs_the_specialization_it_was_cut_from() {
    if backend(&[]).is_none() {
        say!("SKIPPED: no Vulkan device");
        return;
    }
    let mut ran = 0;
    for &build in BUILDS.iter().filter(|b| b.rows == 8) {
        if backend_at_width(build.width, false).is_none() {
            continue;
        }
        let (in_f, out_f) = SHAPES[0];
        let want = KernelParams {
            sg: build.width,
            rows: build.rows,
        };
        let run_under = |budget: &str| {
            let mut cfg = infr_testkit::env_config();
            cfg.kernels.vulkan.force_wave64 = false;
            for (key, value) in build.tune {
                cfg.kernels.vulkan.tune.pin(key, value);
            }
            cfg.kernels.vulkan.tune.pin("submit.budget_ms", budget);
            cfg.kernels.vulkan.tune.pin("submit.prior_gflops", "1");
            let be = VulkanBackend::new_with(std::sync::Arc::new(cfg))
                .unwrap_or_else(|e| panic!("width {}: {e}", build.width));
            let (x, w_bytes, _) = inputs(in_f, out_f);
            let w = up(&be, &w_bytes, BufferUsage::Weights);
            let addr = w.device_addr().expect("a device address");
            let xb = up_f32(&be, &x, BufferUsage::Activations);
            let y = up_f32(&be, &vec![SENTINEL; out_f], BufferUsage::Activations);
            record(&be, |rec| {
                rec.work_next(Family::Gemv, 1 << 32, Split::WideGrid);
                rec.linear_native_routed_at(
                    DType::Q6K,
                    addr,
                    0,
                    xb.as_ref(),
                    y.as_ref(),
                    1,
                    in_f,
                    out_f,
                );
                Ok(())
            })
            .unwrap_or_else(|e| panic!("width {}: {e}", build.width));
            assert_eq!(be.built_kernel_params(stem_of(false)), [want]);
            let bits: Vec<u32> = down_f32(&be, y.as_ref(), out_f)
                .into_iter()
                .map(f32::to_bits)
                .collect();
            (bits, be.work_splits())
        };
        let (whole, uncut) = run_under("0");
        let (cut, splits) = run_under("1");
        assert_eq!(uncut, 0, "width {}: the whole run was cut", build.width);
        assert!(
            splits > 0,
            "width {}: the dispatch was not cut",
            build.width
        );
        assert_eq!(cut, whole, "width {} rows {}", build.width, build.rows);
        ran += 1;
    }
    assert!(ran > 0, "no width ran");
    say!("cut and whole dispatches agree at {ran} widths, 8 rows");
}
