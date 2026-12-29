#![cfg(not(target_os = "macos"))]
//! Small-m Linear cost on the Vulkan seam — the spec-decode verify / short-suffix-prefill shape
//! (m = 2..8 rows). Today the adapter routes any m>1 to the tiled coopmat GEMM, whose grid is only
//! n/64 workgroups at a single M-tile (underfills a 48-WGP GPU); the alternative GEMV re-streams
//! the weight per row. This bench bounds the multi-row-GEMV opportunity: ideal mrv ≈ the m=1 GEMV
//! cost (weights streamed once, grid stays out_f-wide).
//! Run: INFR_MEASURE=1 cargo test -p infr-vulkan --test small_m_bench -- --include-ignored
//! --nocapture --test-threads=1
mod bench_support;

use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn small_m_linear_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = bench_support::backend();
    let caps = be.capabilities();
    let shapes = if caps.integrated {
        [
            (512usize, 256usize, "qkv"),
            (512, 512, "o"),
            (512, 1024, "gate+up"),
            (1024, 256, "down"),
        ]
    } else {
        [
            (4096, 6144, "qkv"),
            (4096, 4096, "o"),
            (4096, 24576, "gate+up"),
            (12288, 4096, "down"),
        ]
    };
    let reps = 8usize;
    for (k, n, label) in shapes {
        let a = be.alloc(8 * k * 4, BufferUsage::Activations).unwrap();
        be.upload(
            a.as_ref(),
            bytemuck::cast_slice(&infr_testkit::gen_f32(8 * k, 7)),
        )
        .unwrap();
        // matmul_native writes a full padded M tile.
        let c = be.alloc(64 * n * 4, BufferUsage::Activations).unwrap();
        let weights = infr_testkit::synth_weight(infr_core::DType::Q4K, n * k, 42);
        let wbytes = weights.len();
        let w = be.alloc(wbytes, BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &weights).unwrap();
        println!("--- {label} [k={k} n={n}] weight {} MiB ---", wbytes >> 20);
        for m in [1usize, 2, 4, 8] {
            let time = |route: &str, f: &dyn Fn(&infr_vulkan::Recorder)| {
                let timing =
                    bench_support::time(&be, &format!("{label} m={m} {route}"), reps, f).unwrap();
                match timing.mean_us() {
                    Some(us) => format!(
                        "{us:8.1} us ({:5.0} GB/s)",
                        wbytes as f64 / (us * 1e-6) / 1e9
                    ),
                    None => format!("unavailable ({:?})", timing.outcome),
                }
            };
            // Do not substitute a fallback and label it coopmat GEMM.
            if m > 1 && !caps.f16_coopmat() {
                println!("  m={m}: gemm unsupported (requires f16_coopmat)");
            }
            let gemm_us = if m > 1 && caps.f16_coopmat() {
                time("gemm", &|rec| {
                    rec.matmul_native(
                        infr_core::DType::Q4K,
                        a.as_ref(),
                        w.as_ref(),
                        c.as_ref(),
                        m,
                        k,
                        n,
                    )
                })
            } else {
                "not applicable".to_owned()
            };
            // GEMV route (re-streams the weight per row at m>1).
            let gemv_us = time("gemv", &|rec| {
                rec.linear_native(
                    infr_core::DType::Q4K,
                    w.as_ref(),
                    0,
                    a.as_ref(),
                    c.as_ref(),
                    m,
                    k,
                    n,
                )
            });
            // Multi-row GEMV (weight streamed once for all m rows).
            let mrow_us = if m > 1 {
                time("mrow", &|rec| {
                    rec.linear_native_mrow(
                        infr_core::DType::Q4K,
                        w.as_ref(),
                        0,
                        a.as_ref(),
                        None,
                        c.as_ref(),
                        m,
                        k,
                        n,
                    )
                })
            } else {
                "not applicable".to_owned()
            };
            println!("  m={m}: gemm {gemm_us}   gemv {gemv_us}   mrow {mrow_us}");
        }
    }
}

/// Whether `got` is `want` to f32 reassociation tolerance. A value that is not finite, on either
/// side, never is.
fn within_reassociation(want: f32, got: f32) -> bool {
    want.is_finite() && got.is_finite() && (want - got).abs() <= 1e-4 * want.abs().max(1.0)
}

#[test]
fn the_reassociation_bound_is_relative_above_one_and_absolute_below() {
    // (want, a difference inside the bound, one outside it).
    for (want, inside, outside) in [(0.5f32, 0.9e-4f32, 1.1e-4f32), (100.0, 0.9e-2, 1.1e-2)] {
        for sign in [1.0f32, -1.0] {
            assert!(within_reassociation(want, want + sign * inside), "{want}");
            assert!(!within_reassociation(want, want + sign * outside), "{want}");
        }
    }
}

#[test]
fn a_value_that_is_not_finite_is_not_within_reassociation() {
    assert!(within_reassociation(2.0, 2.0));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (want, got) in [(bad, 2.0), (2.0, bad), (bad, bad)] {
            assert!(!within_reassociation(want, got), "{want} against {got}");
        }
    }
}

/// The multi-row GEMV must match m independent single-row GEMV dispatches to reassociation-only
/// error: the same dqblk decode feeds vec4 pairwise dots (4 independent FMA chains per sub-block —
/// the flat-in-m latency win), so the accumulation ORDER differs from the GEMV's sequential scalar
/// chain. Same contract as the attention kernels ("reassociation-only vs the oracle") and Metal's
/// spec-verify GEMMs.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mrow_matches_single_row_gemv() {
    let Some(be) = bench_support::optional_backend() else {
        return;
    };
    // k=512 → 2 Q4_K super-blocks per row; n=192 not a multiple of 64 (mrow has no tile
    // constraint); m sweeps the whole supported range.
    let (k, n) = (512usize, 192usize);
    let wbytes = n * k / 256 * 144;
    // Deterministic pseudo-random weight bytes, with SANE super-block scales: raw random bytes can
    // decode the f16 d/dmin to ±1e4-class values, whose huge canceling dot terms amplify pure
    // reassociation error past any fixed tolerance (real checkpoints have no such blocks). Pin
    // d = dmin = 2^-8 (f16 0x1C00) per 144-byte super-block; the 6-bit scales/mins and nibbles
    // stay pseudo-random.
    let mut wsrc: Vec<u8> = (0..wbytes)
        .map(|i| ((i as u32).wrapping_mul(2654435761) >> 24) as u8)
        .collect();
    for blk in wsrc.as_chunks_mut::<144>().0.iter_mut() {
        blk[0..2].copy_from_slice(&[0x00, 0x1C]); // d    = 2^-8
        blk[2..4].copy_from_slice(&[0x00, 0x1C]); // dmin = 2^-8
    }
    let w = be.alloc(wbytes, BufferUsage::Weights).unwrap();
    be.upload(w.as_ref(), &wsrc).unwrap();
    for m in 2usize..=8 {
        let xs: Vec<f32> = (0..m * k)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.021)
            .collect();
        let x = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
        let y_ref = be.alloc(m * n * 4, BufferUsage::Activations).unwrap();
        let y_mrow = be.alloc(m * n * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.linear_native(
            infr_core::DType::Q4K,
            w.as_ref(),
            0,
            x.as_ref(),
            y_ref.as_ref(),
            m,
            k,
            n,
        );
        rec.finish().unwrap();
        let rec = be.recorder().unwrap();
        rec.linear_native_mrow(
            infr_core::DType::Q4K,
            w.as_ref(),
            0,
            x.as_ref(),
            None,
            y_mrow.as_ref(),
            m,
            k,
            n,
        );
        rec.finish().unwrap();
        let read = |b: &dyn infr_core::backend::Buffer| -> Vec<f32> {
            let mut out = vec![0u8; m * n * 4];
            be.download(b, &mut out).unwrap();
            bytemuck::cast_slice::<u8, f32>(&out).to_vec()
        };
        let (r, g) = (read(y_ref.as_ref()), read(y_mrow.as_ref()));
        for i in 0..m * n {
            assert!(
                within_reassociation(r[i], g[i]),
                "m={m} row={} col={}: gemv {} vs mrow {}",
                i / n,
                i % n,
                r[i],
                g[i]
            );
        }
    }
    eprintln!("mrow matches single-row GEMV at reassociation tolerance for m=2..8");
}

/// The multi-row int8 dp4a GEMV (`linear_mmv_mrow`, all layout variants: 2-out / OUTS4
/// small-in_f, MRV=4 rows<=4 / MRV=8) must match m independent `linear_mmv` (m=1 decode GEMV)
/// dispatches over the SAME quantized activations to f32 reassociation tolerance: the per-block
/// dp4a sums are exact integers and the per-block f32 terms are identical values — only the
/// K-accumulation/reduction order differs. (The f32 dequant GEMV is NOT the oracle here: int8
/// activation quantization alone puts ~1e-2 mean relative noise between the two families.)
/// k=1536 exercises the OUTS4 layout (in_f < 2048, 48 sub-blocks); k=2048 the 2-output layout;
/// n=66 exercises both layouts' tail guards (66 % 4 == 2 -> OUTS4's per-output `live` mask; odd
/// out_f pairs the 2-out `has1`). m sweeps 2..16 (MRV=4 vs 8 variants, plus the rows 9..=16
/// MRV=16 tier — m>8 always takes the 2-output m16 variant regardless of in_f, so the k=1536
/// OUTS4-shaped case covers that pairing too).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_mrow_matches_single_row_mmv() {
    let Some(be) = bench_support::optional_backend() else {
        return;
    };
    for (dt, blk_bytes, dpin) in [
        (
            infr_core::DType::Q4K,
            144usize,
            &[(0usize, [0x00u8, 0x1C]), (2, [0x00, 0x1C])][..],
        ),
        (infr_core::DType::Q6K, 210, &[(208, [0x00, 0x1C])][..]),
    ] {
        for (k, n) in [(1536usize, 66usize), (2048, 66)] {
            let wbytes = n * k / 256 * blk_bytes;
            let mut wsrc: Vec<u8> = (0..wbytes)
                .map(|i| ((i as u32).wrapping_mul(2654435761) >> 24) as u8)
                .collect();
            // Pin the f16 super-block scales to 2^-8 (see mrow_matches_single_row_gemv's doc).
            for blk in wsrc.chunks_exact_mut(blk_bytes) {
                for (off, val) in dpin {
                    blk[*off..off + 2].copy_from_slice(val);
                }
            }
            let w = be.alloc(wbytes, BufferUsage::Weights).unwrap();
            be.upload(w.as_ref(), &wsrc).unwrap();
            let nblk = k / 32;
            for m in 2usize..=16 {
                let xs: Vec<f32> = (0..m * k)
                    .map(|i| ((i % 97) as f32 - 48.0) * 0.021)
                    .collect();
                let x = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
                be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
                let qa = be.alloc(m * k, BufferUsage::Activations).unwrap();
                let dact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
                let sact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
                let y_mmv = be.alloc(m * n * 4, BufferUsage::Activations).unwrap();
                let rec = be.recorder().unwrap();
                rec.quant_q8(x.as_ref(), qa.as_ref(), dact.as_ref(), sact.as_ref(), m, k);
                rec.linear_mmv_mrow(
                    dt,
                    w.as_ref(),
                    0,
                    qa.as_ref(),
                    dact.as_ref(),
                    sact.as_ref(),
                    None,
                    y_mmv.as_ref(),
                    m,
                    k,
                    n,
                );
                rec.finish().unwrap();
                let mut got = vec![0u8; m * n * 4];
                be.download(y_mmv.as_ref(), &mut got).unwrap();
                let got = bytemuck::cast_slice::<u8, f32>(&got).to_vec();
                // Oracle: each row through the m=1 decode GEMV (identical per-row quantization —
                // quant_q8 is per-(row, block) independent).
                for r in 0..m {
                    let xr = be.alloc(k * 4, BufferUsage::Activations).unwrap();
                    be.upload(xr.as_ref(), bytemuck::cast_slice(&xs[r * k..(r + 1) * k]))
                        .unwrap();
                    let qar = be.alloc(k, BufferUsage::Activations).unwrap();
                    let dar = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
                    let sar = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
                    let yr = be.alloc(n * 4, BufferUsage::Activations).unwrap();
                    let rec = be.recorder().unwrap();
                    rec.quant_q8(xr.as_ref(), qar.as_ref(), dar.as_ref(), sar.as_ref(), 1, k);
                    rec.linear_mmv(
                        dt,
                        w.as_ref(),
                        0,
                        qar.as_ref(),
                        dar.as_ref(),
                        sar.as_ref(),
                        yr.as_ref(),
                        k,
                        n,
                    );
                    rec.finish().unwrap();
                    let mut refb = vec![0u8; n * 4];
                    be.download(yr.as_ref(), &mut refb).unwrap();
                    let want = bytemuck::cast_slice::<u8, f32>(&refb);
                    for o in 0..n {
                        let (wv, gv) = (want[o], got[r * n + o]);
                        assert!(
                            within_reassociation(wv, gv),
                            "{dt:?} k={k} n={n} m={m} row={r} col={o}: mmv {wv} vs mmv_mrow {gv}"
                        );
                    }
                }
            }
        }
    }
    eprintln!("mmv_mrow == m=1 mmv GEMV at reassociation tolerance (Q4K/Q6K, both layouts)");
}

/// The `Q6_K` builds that quantize inside the multi-row int8 GEMV (`linear_mmv_mrow_fuseq`), in
/// both output layouts, must give what `quant_q8` and `linear_mmv_mrow` give.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn q6k_fused_quantize_mrow_matches_quantize_then_mrow() {
    let (m, k, n) = (4usize, 2048usize, 66usize);
    let nblk = k / 32;
    let mut wsrc: Vec<u8> = (0..n * k / 256 * 210)
        .map(|i| ((i as u32).wrapping_mul(2654435761) >> 24) as u8)
        .collect();
    // The super-block scale, pinned to 2^-8.
    for blk in wsrc.as_chunks_mut::<210>().0 {
        blk[208..210].copy_from_slice(&[0x00, 0x1C]);
    }
    let xs: Vec<f32> = (0..m * k)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.021)
        .collect();
    for (o4, kernel) in [
        (false, "native_mmv_mrow_q6k_m4_fuseq"),
        (true, "native_mmv_mrow_q6k_o4_m4_fuseq"),
    ] {
        let be = bench_support::backend_with(|vk| {
            vk.mmv_o4 = o4;
            vk.tune.pin("mmv_mrow.o4_all_widths", &o4.to_string());
            vk.tune.pin("mmv_mrow.o4_max_in_f", "0");
        });
        if !be.capabilities().i8_dot {
            infr_testkit::note_skip(&"the int8 mrow GEMV needs packed int8 dot");
            return;
        }
        let w = be.alloc(wsrc.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &wsrc).unwrap();
        let x = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
        let qa = be.alloc(m * k, BufferUsage::Activations).unwrap();
        let dact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
        let run = |fused: bool| {
            let y = be.alloc(m * n * 4, BufferUsage::Activations).unwrap();
            be.upload(y.as_ref(), bytemuck::cast_slice(&vec![f32::NAN; m * n]))
                .unwrap();
            let dtype = infr_core::DType::Q6K;
            let rec = be.recorder().unwrap();
            if fused {
                rec.linear_mmv_mrow_fuseq(
                    dtype,
                    w.as_ref(),
                    0,
                    x.as_ref(),
                    None,
                    y.as_ref(),
                    m,
                    k,
                    n,
                );
            } else {
                rec.quant_q8(x.as_ref(), qa.as_ref(), dact.as_ref(), sact.as_ref(), m, k);
                rec.linear_mmv_mrow(
                    dtype,
                    w.as_ref(),
                    0,
                    qa.as_ref(),
                    dact.as_ref(),
                    sact.as_ref(),
                    None,
                    y.as_ref(),
                    m,
                    k,
                    n,
                );
            }
            rec.finish().unwrap();
            let mut got = vec![0f32; m * n];
            be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            got
        };
        let (want, got) = (run(false), run(true));
        let built = be.built_kernel_names();
        assert!(built.contains(&kernel), "`{kernel}` did not run: {built:?}");
        let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        assert!(scale > 0.0, "{kernel}: the reference output is all zero");
        for (i, (g, v)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - v).abs() <= 1e-3 * scale,
                "{kernel}: at {i} fused {g} vs quantize then mrow {v}"
            );
        }
    }
}

/// A backend on the test environment's device with the tuning parameter `gemv.kq_fma` forced:
/// it decides whether a one-row f32 GEMV runs `native_gemv_f32_mo` or `native_gemv_f32_v4`, and
/// each of the two needs a test that runs it on every device, whatever the device's default.
fn backend_with_kq_fma(on: bool) -> Option<VulkanBackend> {
    let value = if on { "true" } else { "false" };
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[("gemv.kq_fma", value)]);
    let be = infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)));
    if be.is_none() {
        infr_testkit::note_skip(&"no Vulkan device");
    }
    be
}

/// Every f32 GEMV build must match a host f64 reference to f32 reassociation tolerance
/// (vec4-lane accumulation + pairwise horizontal add reorders the K sum vs the scalar kernels —
/// tolerance-level only): the `native_gemv_f32` family with `gemv.kq_fma` off (`native_gemv_f32_v4`
/// rows=1, `native_gemv_f32_mrow4_v4` rows<=4, `native_gemv_f32_mrow8_v4`, and the in_f % 4 != 0
/// scalar kernels, which pin the whole dispatch table), and with it on the one-row shapes again,
/// now on `native_gemv_f32_mo` at both of its threads-per-output settings. Each side asserts the
/// kernels it BUILT, so a shape that quietly took another kernel fails here.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn linear_f32_v4_matches_host() {
    // (rows, in_f, out_f, the kernel the shape must reach with `gemv.kq_fma` off).
    let off: &[(usize, usize, usize, &str)] = &[
        (4, 1536, 256, "native_gemv_f32_mrow4_v4"), // the E2B per-layer proj shape
        (2, 256, 1536, "native_gemv_f32_mrow4_v4"), // transposed direction
        (6, 1536, 256, "native_gemv_f32_mrow8_v4"),
        (1, 1536, 256, "native_gemv_f32_v4"),
        (1, 2560, 64, "native_gemv_f32_v4"), // the ERNIE-4.5 MoE router shape
        (1, 1000, 96, "native_gemv_f32_v4"), // in_f/4 = 250: a ragged last 64-lane stride
        (1, 250, 64, "native_gemv_f32"),     // in_f % 4 != 0 → 1-row scalar kernel
        (4, 250, 64, "native_gemv_f32_mrow8"), // in_f % 4 != 0 → scalar mrow8 fallback
    ];
    // ... and with it on: 64 threads per output, 32 for a short row, a ragged last stride, and
    // the shapes the parameter leaves alone.
    let on: &[(usize, usize, usize, &str)] = &[
        (1, 1536, 256, "native_gemv_f32_mo"),
        (1, 2560, 64, "native_gemv_f32_mo"),
        (1, 256, 1536, "native_gemv_f32_mo"), // in_f/4 = 64: 32 threads per output
        (1, 1000, 97, "native_gemv_f32_mo"),  // ragged stride, and a ragged last workgroup
        (1, 250, 64, "native_gemv_f32"),
        (4, 1536, 256, "native_gemv_f32_mrow4_v4"),
    ];
    for (kq_fma, cases) in [(false, off), (true, on)] {
        let Some(be) = backend_with_kq_fma(kq_fma) else {
            return;
        };
        f32_gemv_cases_match_host(&be, cases);
        let built = be.built_kernel_names();
        for (.., kernel) in cases {
            assert!(
                built.contains(kernel),
                "gemv.kq_fma={kq_fma}: `{kernel}` was never built ({built:?})"
            );
        }
        let other = if kq_fma {
            "native_gemv_f32_v4"
        } else {
            "native_gemv_f32_mo"
        };
        assert!(
            !built.contains(&other),
            "gemv.kq_fma={kq_fma}: `{other}` was built too ({built:?})"
        );
    }
    eprintln!("linear_f32 (mo, v4 and scalar variants) == host reference");
}

/// `native_gemv_f32_mo` at a vocabulary-sized output: 262144 outputs at 4 per workgroup is one more
/// workgroup than the guaranteed grid width holds in one dimension, so the dispatch must split
/// (`Recorder::dispatch_wide`) and the kernel recover its flat index. Every output is checked.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn linear_f32_mo_covers_a_vocabulary_wide_output() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    const IN_F: usize = 8;
    const OUT_F: usize = 262_144;
    let ws: Vec<f32> = (0..OUT_F * IN_F)
        .map(|i| ((i % 113) as f32 - 56.0) * 0.017)
        .collect();
    let xs: Vec<f32> = (0..IN_F).map(|i| (i as f32 - 3.0) * 0.23).collect();
    let w = be.alloc(OUT_F * IN_F * 4, BufferUsage::Weights).unwrap();
    be.upload(w.as_ref(), bytemuck::cast_slice(&ws)).unwrap();
    let x = be.alloc(IN_F * 4, BufferUsage::Activations).unwrap();
    be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
    let addr = w.device_addr().expect("weight device address");
    // 64 threads per output (4 outputs per workgroup, 65536 workgroups), and one output per
    // workgroup (262144 workgroups).
    for tpo_log2 in [6u32, 8] {
        let y = be.alloc(OUT_F * 4, BufferUsage::Activations).unwrap();
        be.upload(y.as_ref(), bytemuck::cast_slice(&vec![f32::NAN; OUT_F]))
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.linear_f32_mo_at(addr, x.as_ref(), y.as_ref(), IN_F, OUT_F, tpo_log2);
        rec.finish().unwrap();
        let mut got = vec![0f32; OUT_F];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for o in 0..OUT_F {
            let want: f64 = (0..IN_F)
                .map(|i| ws[o * IN_F + i] as f64 * xs[i] as f64)
                .sum();
            let want = want as f32;
            assert!(
                (want - got[o]).abs() <= 1e-4 * want.abs().max(1.0),
                "tpo_log2={tpo_log2} output {o} of {OUT_F}: host {want} vs gpu {}",
                got[o]
            );
        }
    }
}

/// Run each `(rows, in_f, out_f, kernel)` f32 GEMV on `be`, assert it is the kernel the recorder
/// names for the shape, and compare every output with a host f64 reference.
fn f32_gemv_cases_match_host(be: &VulkanBackend, cases: &[(usize, usize, usize, &str)]) {
    for &(rows, in_f, out_f, kernel) in cases {
        let ws: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i % 113) as f32 - 56.0) * 0.017)
            .collect();
        let xs: Vec<f32> = (0..rows * in_f)
            .map(|i| ((i % 89) as f32 - 44.0) * 0.023)
            .collect();
        let w = be.alloc(out_f * in_f * 4, BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), bytemuck::cast_slice(&ws)).unwrap();
        let x = be.alloc(rows * in_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
        let y = be
            .alloc(rows * out_f * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        assert_eq!(
            rec.linear_f32_kernel(rows, in_f),
            kernel,
            "rows={rows} in_f={in_f} did not reach the kernel it covers"
        );
        rec.linear_f32(w.as_ref(), x.as_ref(), y.as_ref(), rows, in_f, out_f);
        rec.finish().unwrap();
        let mut out = vec![0u8; rows * out_f * 4];
        be.download(y.as_ref(), &mut out).unwrap();
        let got = bytemuck::cast_slice::<u8, f32>(&out);
        for r in 0..rows {
            for o in 0..out_f {
                let mut acc = 0f64;
                for i in 0..in_f {
                    acc += ws[o * in_f + i] as f64 * xs[r * in_f + i] as f64;
                }
                let want = acc as f32;
                let g = got[r * out_f + o];
                let tol = 1e-4 * want.abs().max(1.0);
                assert!(
                    (want - g).abs() <= tol,
                    "rows={rows} in_f={in_f} out_f={out_f} r={r} o={o}: host {want} vs gpu {g}"
                );
            }
        }
    }
}
