//! The 8x8x16 float prefill GEMM (`gemm.float_cm8`): which Linears take it, its parity with the
//! host, and that nothing is written past its output.

use super::quant_blocks::q4k;
use super::*;

/// Device capabilities whose f16 and bf16 cooperative-matrix tiles are both `tile`.
fn tile_caps(tile: (u32, u32, u32)) -> infr_core::backend::Capabilities {
    infr_core::backend::Capabilities {
        coopmat_f16: Some(tile),
        coopmat_bf16: Some(tile),
        ..nc_caps(true)
    }
}

/// `gemm.float_cm8` takes F16 and BF16 prefill Linears on an 8x8x16 tile, and nothing else: not
/// one row, not another format, not another tile, not under `gemm.cm8` alone, and not where
/// `gemm.float_coopmat` or the caller turned the coopmat tier off.
#[test]
fn float_cm8_takes_only_float_prefill_under_its_own_switch() {
    use infr_core::backend::{COOPMAT_TILE_8, COOPMAT_TILE_16};
    let tuning = |float_cm8, cm8| crate::tuning::Tuning {
        gemm_float_cm8: float_cm8,
        gemm_cm8: cm8,
        ..Default::default()
    };
    let on = tuning(true, false);
    let vk = infr_core::config::VulkanCfg::default();
    let caps = tile_caps(COOPMAT_TILE_8);
    let ok = |caps: &infr_core::backend::Capabilities,
              tuning: &crate::tuning::Tuning,
              float_coopmat: bool,
              coopmat: bool,
              dt: DType,
              m: usize| {
        let seen = gemm_route_caps(caps, dt, float_coopmat, true, coopmat);
        float_cm8_ok(
            caps,
            &vk,
            tuning,
            &Graph::new(),
            seen.as_ref(),
            dt,
            (m, 256, 256),
        )
    };
    for dt in [DType::F16, DType::Bf16] {
        assert!(ok(&caps, &on, true, true, dt, 2), "{dt:?}");
        assert!(ok(&caps, &on, true, true, dt, 512), "{dt:?}");
        assert!(!ok(&caps, &on, true, true, dt, 1), "{dt:?} decode");
        assert!(!ok(&caps, &on, false, true, dt, 512), "{dt:?} switch off");
        assert!(!ok(&caps, &on, true, false, dt, 512), "{dt:?} caller off");
        let cm8_only = tuning(false, true);
        assert!(!ok(&caps, &cm8_only, true, true, dt, 512), "{dt:?} cm8");
        let full = tile_caps(COOPMAT_TILE_16);
        assert!(!ok(&full, &on, true, true, dt, 512), "{dt:?} 16x16x16");
    }
    // An 8x8x16 f16 tile says nothing about bf16.
    let f16_only = infr_core::backend::Capabilities {
        coopmat_bf16: None,
        ..caps.clone()
    };
    assert!(!ok(&f16_only, &on, true, true, DType::Bf16, 512));
    for dt in [DType::F32, DType::Q4K, DType::Q6K, DType::Q8_0] {
        assert!(!ok(&caps, &on, true, true, dt, 512), "{dt:?}");
    }
}

/// `gemm.float_cm8` leaves an MTP verify batch of up to 16 rows on a graph with routed experts to the
/// f32 routes, as [`moe_verify_keep_float`] does with the other tiled GEMMs: one-row decode keeps its
/// activations in f32, and the two have to choose the same tokens. A longer batch, another graph
/// and `mmv_mw.moe_float` off take the kernel.
#[test]
fn float_cm8_leaves_a_routed_verify_batch_in_f32() {
    let caps = tile_caps(infr_core::backend::COOPMAT_TILE_8);
    let vk = infr_core::config::VulkanCfg::default();
    let tuning = |moe_float| crate::tuning::Tuning {
        gemm_float_cm8: true,
        mmv_mw_moe_float: moe_float,
        ..Default::default()
    };
    let graph = |mtp_verify, routed| {
        let mut g = Graph::new();
        g.mtp_verify = mtp_verify;
        g.part_of_routed = routed;
        g
    };
    for dt in [DType::F16, DType::Bf16] {
        // The shape of an output head: enough outputs for the grid's floor at any row count.
        let ok = |g: &Graph, moe_float, m| {
            float_cm8_ok(
                &caps,
                &vk,
                &tuning(moe_float),
                g,
                None,
                dt,
                (m, 1024, 32768),
            )
        };
        let verify = graph(true, true);
        for m in [2, 9, 12, 16] {
            assert!(!ok(&verify, true, m), "{dt:?} verify of {m} rows");
            assert!(ok(&graph(false, true), true, m), "{dt:?} prefill of {m}");
            assert!(ok(&graph(true, false), true, m), "{dt:?} dense, {m} rows");
            assert!(ok(&verify, false, m), "{dt:?} moe_float off, {m} rows");
        }
        assert!(ok(&verify, true, 17), "{dt:?} verify of 17 rows");
    }
}

/// `gemm.float_cm8_min_grid` counts 64x64 tiles, each side rounded up.
#[test]
fn the_float_cm8_floor_counts_whole_tiles() {
    use infr_core::backend::COOPMAT_TILE_8;
    let caps = tile_caps(COOPMAT_TILE_8);
    let tuning = crate::tuning::Tuning {
        gemm_float_cm8: true,
        ..crate::tuning::tests::fixture_tuning("intel-arc-a770-anv")
    };
    assert_eq!(tuning.gemm_float_cm8_min_grid, 64);
    let vk = infr_core::config::VulkanCfg::default();
    for dt in [DType::F16, DType::Bf16] {
        let ok = |m, out_f| {
            float_cm8_ok(
                &caps,
                &vk,
                &tuning,
                &Graph::new(),
                None,
                dt,
                (m, 256, out_f),
            )
        };
        // 512 rows are 8 tiles: 256 outputs make 32 of them, 512 make 64.
        assert!(!ok(512, 256) && ok(512, 512), "{dt:?}");
        assert!(ok(1024, 256) && !ok(960, 256), "{dt:?}");
        assert!(ok(961, 193) && !ok(961, 192), "{dt:?}");
    }
}

/// `gemm.float_cm8` declines a weight at the u32 addressing cap (lowered here through
/// `bda_chunk_elems`), whatever its shape, and takes one an element below it.
#[test]
fn float_cm8_declines_a_breaching_weight() {
    let caps = tile_caps(infr_core::backend::COOPMAT_TILE_8);
    let tuning = crate::tuning::Tuning {
        gemm_float_cm8: true,
        ..Default::default()
    };
    for dt in [DType::F16, DType::Bf16] {
        for (in_f, out_f) in [(128usize, 128usize), (128, 70), (36, 128)] {
            let ok = |cap: usize| {
                let vk = infr_core::config::VulkanCfg {
                    bda_chunk_elems: Some(cap as u64),
                    ..Default::default()
                };
                float_cm8_ok(
                    &caps,
                    &vk,
                    &tuning,
                    &Graph::new(),
                    None,
                    dt,
                    (65, in_f, out_f),
                )
            };
            let elems = in_f * out_f;
            assert!(ok(elems + 1) && !ok(elems), "{dt:?} {in_f}x{out_f}");
        }
    }
}

/// `gemm.float_cm8` leaves a quantized Linear's activation route as it was, though it selects the
/// tile the `_cm8` quantized builds run on. `tile8_routes` holds the same for the tile alone.
#[test]
fn float_cm8_leaves_a_quantized_linear_alone() {
    let consumer = |tile, float_cm8| {
        let caps = infr_core::backend::Capabilities {
            coopmat_f16: tile,
            ..nc_caps(true)
        };
        let vk = infr_core::config::VulkanCfg::default();
        // The two-code GEMM, which the fixture's row turns on, quantizes for itself and would leave
        // no route to compare.
        let set = format!("gemm.float_cm8={float_cm8},gemm.mmq_lo@q4_k=false");
        let tuning = crate::tuning::tests::fixture_tuning_env(
            "intel-arc-a770-anv",
            &[("INFR_TUNE", set.as_str())],
        );
        linear_q8_consumer_for(
            &caps,
            &vk,
            &tuning,
            Recorder::MAX_GROUP_COUNT_X,
            false,
            false,
            &Graph::new(),
            DType::Q4K,
            true,
            128,
            256,
            256,
            0,
            false,
        )
    };
    let tile = Some(infr_core::backend::COOPMAT_TILE_8);
    let default = consumer(None, false);
    assert!(default.is_some(), "the int8 GEMM takes this shape");
    assert_eq!(consumer(tile, true), default);
}

/// A backend on the `INFR_DEV` device with `gemm.float_cm8` on and `extra` pinned; `None` without
/// a GPU, or on one without a usable 8x8x16 f16 tile. The parameter has to be set first: a
/// backend selects that tile only under a parameter that uses it, so another one's capabilities may
/// say nothing about the device.
fn float_cm8_backend(extra: &[(&str, &str)]) -> Option<VulkanBackend> {
    float_cm8_backend_on(crate::test_config(), extra)
}

/// [`float_cm8_backend`] on a configuration of the test's own.
fn float_cm8_backend_on(
    mut cfg: infr_core::config::Config,
    extra: &[(&str, &str)],
) -> Option<VulkanBackend> {
    cfg.kernels.vulkan.tune.pin("gemm.float_cm8", "true");
    // The tests' shapes are small grids; a test of the floor sets its own.
    cfg.kernels.vulkan.tune.pin("gemm.float_cm8_min_grid", "0");
    for &(k, v) in extra {
        cfg.kernels.vulkan.tune.pin(k, v);
    }
    let be_ = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))?;
    if !be_.caps().f16_coopmat_8x8() {
        eprintln!("skip: this device has no usable 8x8x16 f16 cooperative matrix");
        return None;
    }
    Some(be_)
}

/// The float formats `be_` has an 8x8x16 tile for, reporting BF16 when it is not one of them.
fn float_cm8_dtypes(be_: &VulkanBackend, test: &str) -> Vec<DType> {
    let mut out = vec![DType::F16];
    if be_.caps().bf16_coopmat_8x8() {
        out.push(DType::Bf16);
    } else {
        infr_testkit::not_exercised(test, "no 8x8x16 bf16 cooperative matrix");
    }
    out
}

/// `w` rounded to `dt`: its bytes, and the values those bytes hold.
fn encode(dt: DType, w: &[f32]) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(w.len() * 2);
    let mut exact = Vec::with_capacity(w.len());
    for &v in w {
        let (b, e) = match dt {
            DType::F16 => {
                let h = half::f16::from_f32(v);
                (h.to_le_bytes(), h.to_f64())
            }
            DType::Bf16 => {
                let h = half::bf16::from_f32(v);
                (h.to_le_bytes(), h.to_f64())
            }
            _ => panic!("{dt:?} is no 16-bit float"),
        };
        bytes.extend_from_slice(&b);
        exact.push(e);
    }
    (bytes, exact)
}

/// `x · Wᵀ` in f64, over the rows of `w` from `w_base`.
fn host_linear(x: &[f32], w: &[f64], w_base: usize, m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0f64; m * n];
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let rows = m.div_ceil(threads);
    std::thread::scope(|s| {
        for (out, x) in out.chunks_mut(rows * n).zip(x.chunks(rows * k)) {
            s.spawn(move || {
                for (out, x) in out.chunks_mut(n).zip(x.chunks(k)) {
                    for (c, o) in out.iter_mut().enumerate() {
                        let w = &w[w_base + c * k..][..k];
                        *o = x.iter().zip(w).map(|(&a, &w)| f64::from(a) * w).sum();
                    }
                }
            });
        }
    });
    out
}

/// Hold `got` to `want`: every element finite, the L2 error of the whole output relative to
/// `want`'s, and the worst single element over `want`'s RMS, which a wrong lane or edge column
/// moves long before it shows in the L2.
fn assert_close(got: &[f32], want: &[f64], rel_l2_max: f64, worst_max: f64, says: &str) {
    assert_eq!(got.len(), want.len(), "{says}");
    let (mut err2, mut ref2, mut worst) = (0f64, 0f64, 0f64);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{says}: element {i} is {g}");
        let d = (f64::from(g) - w).abs();
        err2 += d * d;
        ref2 += w * w;
        worst = worst.max(d);
    }
    let rel_l2 = (err2 / ref2).sqrt();
    let worst_of_rms = worst / (ref2 / want.len() as f64).sqrt();
    eprintln!("{says}: rel L2 {rel_l2:.3e}, worst {worst_of_rms:.3e} of the RMS");
    assert!(
        rel_l2 < rel_l2_max && worst_of_rms < worst_max,
        "{says}: rel L2 {rel_l2:.3e} (bound {rel_l2_max:.1e}), worst {worst_of_rms:.3e} of the RMS \
         (bound {worst_max:.1e})"
    );
}

/// The bounds of a run whose activations round to `dt`: (relative L2, worst over RMS). The weight
/// decodes exactly, so the error is the activation's cast, at most 1 ULP whichever way the driver
/// rounds (2^-10 for f16, 2^-7 for bf16), and f32 accumulation, at most k * 2^-24: 6% of an f16
/// ULP at k = 1024. The L2 bound is about two ULPs, the element bound about ten (eight for bf16).
/// The `-DWIDE_READS` build rounds to bf16 itself, to nearest: an eighth of an ULP, and half of
/// one, where truncation moves the output by a third.
fn rounding_bounds(dt: DType, k: usize, w_base: usize) -> (f64, f64) {
    let wide_reads = k.is_multiple_of(8) && w_base.is_multiple_of(2);
    if dt == DType::Bf16 && wide_reads {
        (1.0e-3, 4.0e-3)
    } else if dt == DType::Bf16 {
        (1.5e-2, 6.0e-2)
    } else {
        (2.0e-3, 1.0e-2)
    }
}

/// Activations and weights whose products and sums round.
fn rounding_x(len: usize) -> Vec<f32> {
    (0..len).map(|i| ((i % 89) as f32 - 44.0) * 0.013).collect()
}

fn rounding_w(len: usize) -> Vec<f32> {
    (0..len).map(|i| (i as f32 * 0.031).sin() * 0.4).collect()
}

/// `Recorder::matmul_float_cm8_at` on its own, into a buffer with a guard behind the last of its
/// `m * n` floats: the first `m * n`, after checking that the guard is untouched. Called here and
/// not through the adapter, whose padded destination would hide a write past the end. The weight's
/// rows ahead of `w_base` hold values that no output may contain.
fn run_float_cm8(
    be_: &VulkanBackend,
    dt: DType,
    (m, k, n, w_base): (usize, usize, usize, usize),
    x: &[f32],
    w: &[f32],
    says: &str,
) -> (Vec<f32>, Vec<f64>) {
    const GUARD: usize = 64;
    let sentinel = f32::from_bits(0xDEAD_BEEF);
    let (bytes, exact) = encode(dt, w);
    let xb = be_.alloc(m * k * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(x)).unwrap();
    // Whole words, as a resident weight is uploaded.
    let bytes = crate::linear::pad_to_u32_align(&bytes);
    let wb = be_.alloc(bytes.len(), BufferUsage::Weights).unwrap();
    be_.upload(wb.as_ref(), &bytes).unwrap();
    let out = be_
        .alloc((m * n + GUARD) * 4, BufferUsage::Activations)
        .unwrap();
    be_.upload(
        out.as_ref(),
        bytemuck::cast_slice(&vec![sentinel; m * n + GUARD]),
    )
    .unwrap();
    let rec = be_.recorder().unwrap();
    rec.matmul_float_cm8_at(
        dt,
        xb.as_ref(),
        wb.device_addr().unwrap(),
        w_base,
        out.as_ref(),
        m,
        k,
        n,
    );
    rec.finish().unwrap();
    let mut got = vec![0f32; m * n + GUARD];
    be_.download(out.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    let hit = got[m * n..]
        .iter()
        .position(|v| v.to_bits() != sentinel.to_bits());
    assert_eq!(hit, None, "{says}: wrote past the {m}x{n} output");
    got.truncate(m * n);
    (got, host_linear(x, &exact, w_base, m, k, n))
}

/// The kernel matches a host reference and writes nothing past its output, on whole tiles and on
/// every kind of tail: rows, columns (a multiple of 4, which stores fragments straight to the
/// output, and not), k (whole fragments short of a tile, and odd) and a weight that starts at an
/// even or an odd element.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_cm8_matches_host_reference_across_dividing_and_tail_shapes() {
    const NAME: &str = "float_cm8_matches_host_reference_across_dividing_and_tail_shapes";
    // (m, k, n, w_base), `w_base` a whole number of weight rows as `Op::Linear` promises.
    const SHAPES: &[(usize, usize, usize, usize)] = &[
        (64, 64, 64, 0),
        (128, 256, 256, 0),
        (512, 1024, 3072, 0),
        (17, 64, 64, 0),
        (65, 128, 128, 0),
        (32, 64, 68, 0),
        (33, 64, 70, 0),
        (65, 64, 130, 0),
        (64, 64, 67, 0),
        (33, 48, 64, 0),
        (33, 33, 65, 0),
        (65, 64, 70, 128),
        (33, 33, 65, 33),
        // k that is no multiple of 8 keeps the build that reads one element at a time.
        (64, 68, 64, 0),
        (65, 130, 130, 0),
        (33, 36, 70, 36),
    ];
    let Some(be_) = float_cm8_backend(&[]) else {
        return;
    };
    for dt in float_cm8_dtypes(&be_, NAME) {
        for &shape in SHAPES {
            let (m, k, n, w_base) = shape;
            let (rel_l2, worst) = rounding_bounds(dt, k, w_base);
            // An F16 Linear has no weight offset.
            if dt == DType::F16 && w_base != 0 {
                continue;
            }
            let says = format!("{dt:?} m={m} k={k} n={n} w_base={w_base}");
            let mut w = rounding_w(w_base + n * k);
            for (i, v) in w[..w_base].iter_mut().enumerate() {
                *v = 3.0 + (i % 7) as f32;
            }
            let (got, want) = run_float_cm8(&be_, dt, shape, &rounding_x(m * k), &w, &says);
            assert_close(&got, &want, rel_l2, worst, &says);
        }
        // Operands exact in f16 and bf16: the cast adds nothing, whichever way it rounds, so only
        // f32 accumulation is left.
        let shape = (32, 64, 68, 0);
        let (m, k, n, _) = shape;
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i % 15) as f32 - 7.0) * 0.125)
            .collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.125)
            .collect();
        let says = format!("{dt:?} exact operands");
        let (got, want) = run_float_cm8(&be_, dt, shape, &x, &w, &says);
        assert_close(&got, &want, 1.0e-5, 1.0e-4, &says);
        let (built, stem) = (
            be_.built_kernel_names(),
            match dt {
                DType::Bf16 => "native_gemm_warp_bf16_cm8_sg8",
                _ => "native_gemm_warp_f16_cm8_sg8",
            },
        );
        for name in [stem.to_string(), format!("{stem}_wr")] {
            assert!(
                built.contains(&name.as_str()),
                "{name} never ran: {built:?}"
            );
        }
    }
}

/// `x · Wᵀ + r` through the adapter as a `Linear` and the `Add` of its result, the pair the prefill
/// fusion records in one dispatch where the Linear's kernel has a residual build: its output and
/// the kernels `be_` has built.
fn run_linear_add(
    be_: &VulkanBackend,
    dt: DType,
    (m, in_f, out_f): (usize, usize, usize),
    x: &[f32],
    r: &[f32],
    wb: Vec<u8>,
) -> (Vec<f32>, Vec<&'static str>) {
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let ri = g.input(TensorDesc::new(vec![m, out_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
    let ti = g.internal(TensorDesc::new(vec![m, out_f], DType::F32));
    let yi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: ti,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: ti,
        b: ri,
        dst: yi,
        n: (m * out_f) as u32,
    });
    let bound = [
        (xi, infr_testkit::f32_bytes(x)),
        (ri, infr_testkit::f32_bytes(r)),
        (wi, wb),
    ];
    let got = infr_testkit::run_graph(be_, &g, &bound, yi, m * out_f);
    (got, be_.built_kernel_names())
}

/// A prefill Linear whose result is added to a residual keeps `gemm.float_cm8`: the fusion, whose
/// kernels are the fma tiles', leaves it alone, and the sum matches the host. A Q4_K pair keeps the
/// fused kernels it has without the parameter, though that selects the tile the quantized `_cm8`
/// builds run on.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_linear_with_a_residual_keeps_float_cm8_and_a_quantized_one_keeps_its_fusion() {
    const NAME: &str =
        "a_linear_with_a_residual_keeps_float_cm8_and_a_quantized_one_keeps_its_fusion";
    let Some(probe) = float_cm8_backend(&[]) else {
        return;
    };
    let dtypes = float_cm8_dtypes(&probe, NAME);
    drop(probe);
    let shape @ (m, in_f, out_f) = (128usize, 256usize, 256usize);
    let x = rounding_x(m * in_f);
    let r: Vec<f32> = (0..m * out_f)
        .map(|i| (i as f32 * 0.7).cos() * 5.0)
        .collect();
    let weights = rounding_w(out_f * in_f);
    for dt in dtypes {
        let (wb, exact) = encode(dt, &weights);
        let mut want = host_linear(&x, &exact, 0, m, in_f, out_f);
        for (w, &r) in want.iter_mut().zip(&r) {
            *w += f64::from(r);
        }
        let be_ = float_cm8_backend(&[]).expect("same device");
        let (got, built) = run_linear_add(&be_, dt, shape, &x, &r, wb);
        assert!(
            built.iter().any(|k| k.contains("_cm8")),
            "{dt:?} built {built:?}"
        );
        assert!(
            !built.iter().any(|k| k.starts_with("native_gemm_fma")),
            "{dt:?} built {built:?}"
        );
        let (rel_l2, worst) = rounding_bounds(dt, in_f, 0);
        assert_close(
            &got,
            &want,
            rel_l2,
            worst,
            &format!("{dt:?} with a residual"),
        );
    }
    let on = float_cm8_backend(&[]).expect("same device");
    let (got, built) = run_linear_add(&on, DType::Q4K, shape, &x, &r, q4k(&weights));
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.tune.pin("gemm.float_cm8", "false");
    let off = VulkanBackend::new_with(std::sync::Arc::new(cfg)).expect("same device");
    let (want, default) = run_linear_add(&off, DType::Q4K, shape, &x, &r, q4k(&weights));
    assert_eq!(built, default);
    assert!(
        built.iter().any(|k| k.starts_with("native_gemm")),
        "{built:?}"
    );
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

/// `gemm.cm8` has float builds of its own, at a subgroup of 16. With both parameters on,
/// `gemm.float_cm8` takes every float Linear it covers, one with a residual included, and leaves
/// what its floor declines to the other.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_cm8_comes_before_the_float_builds_of_gemm_cm8() {
    const NAME: &str = "float_cm8_comes_before_the_float_builds_of_gemm_cm8";
    let Some(probe) = float_cm8_backend(&[("gemm.cm8", "true")]) else {
        return;
    };
    let dtypes = float_cm8_dtypes(&probe, NAME);
    if !probe.tuning().gemm_cm8 {
        infr_testkit::not_exercised(NAME, "gemm.cm8 cannot pin its subgroup of 16");
        return;
    }
    drop(probe);
    let shape @ (m, in_f, out_f) = (128usize, 256usize, 256usize);
    let x = rounding_x(m * in_f);
    let r = vec![0.0; m * out_f];
    let weights = rounding_w(out_f * in_f);
    for dt in dtypes {
        let (wb, exact) = encode(dt, &weights);
        let want = host_linear(&x, &exact, 0, m, in_f, out_f);
        let (rel_l2, worst) = rounding_bounds(dt, in_f, 0);
        // The grid is 2 x 4 tiles.
        for (floor, ours) in [("8", true), ("9", false)] {
            for add in [false, true] {
                let sets = [("gemm.cm8", "true"), ("gemm.float_cm8_min_grid", floor)];
                let be_ = float_cm8_backend(&sets).expect("same device");
                let (got, built) = if add {
                    run_linear_add(&be_, dt, shape, &x, &r, wb.clone())
                } else {
                    run_linear(&be_, dt, shape, &x, wb.clone())
                };
                let what = format!("{dt:?} floor {floor} add={add}: {built:?}");
                let cm8: Vec<_> = built.iter().filter(|k| k.contains("_cm8")).collect();
                assert_eq!(cm8.len(), 1, "{what}");
                assert_eq!(cm8[0].contains("_cm8_sg8"), ours, "{what}");
                if ours {
                    assert_close(&got, &want, rel_l2, worst, &what);
                }
            }
        }
    }
}

/// GPU time of the 8x8x16 float GEMM against the wide fma GEMM it would replace, on
/// ERNIE-4.5-0.3B's prefill shapes, the arms alternated A B B A.
#[test]
#[ignore = "benchmark, requires a Vulkan GPU with an 8x8x16 float cooperative matrix"]
fn float_cm8_vs_fma_wide_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    const REPS: usize = 10;
    const OPS: usize = 4;
    let Some(be_) = float_cm8_backend(&[]) else {
        return;
    };
    for dt in float_cm8_dtypes(&be_, "float_cm8_vs_fma_wide_bench") {
        for (m, k, n) in [
            (512usize, 1024usize, 256usize),
            (512, 1024, 2048),
            (512, 1024, 6144),
            (512, 2048, 1024),
            (512, 3072, 1024),
            (1024, 1024, 6144),
            (1024, 3072, 1024),
        ] {
            let alloc = |bytes| be_.alloc(bytes, BufferUsage::Activations).unwrap();
            let (x, out) = (alloc(m * k * 4), alloc(m * n * 4));
            be_.upload(x.as_ref(), bytemuck::cast_slice(&rounding_x(m * k)))
                .unwrap();
            let bytes = encode(dt, &rounding_w(n * k)).0;
            let w = be_.alloc(bytes.len(), BufferUsage::Weights).unwrap();
            be_.upload(w.as_ref(), &bytes).unwrap();
            let addr = w.device_addr().unwrap();
            // Microseconds of one GEMM, the mean of a short segmented run.
            let time = |cm8: bool| -> f64 {
                let report = crate::bench::run(&be_, OPS, |rec, _| {
                    if cm8 {
                        rec.matmul_float_cm8_at(dt, x.as_ref(), addr, 0, out.as_ref(), m, k, n);
                    } else {
                        rec.matmul_fma_wide_at(
                            dt,
                            128,
                            x.as_ref(),
                            addr,
                            0,
                            out.as_ref(),
                            None,
                            m,
                            k,
                            n,
                        );
                    }
                    Ok(())
                })
                .unwrap();
                report.gpu_ns as f64 / OPS as f64 / 1e3
            };
            for cm8 in [false, true, true, false] {
                time(cm8); // clocks
            }
            let mut us = [Vec::new(), Vec::new()];
            for rep in 0..REPS {
                let first = rep % 2 == 1;
                for cm8 in [first, !first] {
                    us[usize::from(cm8)].push(time(cm8));
                }
            }
            let median = |v: &mut Vec<f64>| {
                v.sort_unstable_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let [fma, cm8] = &mut us;
            let (fma, cm8) = (median(fma), median(cm8));
            println!(
                "{dt:?} m={m} k={k} n={n}: fma_wide t128 {fma:.1} us, 8x8x16 {cm8:.1} us, speedup \
                 {:.3} (medians)",
                fma / cm8
            );
        }
    }
}

/// One `[m, in_f] x [out_f, in_f]ᵀ` `Op::Linear` of `dt` weights `wb` through the adapter: its
/// output and the kernels `be_` has built.
fn run_linear(
    be_: &VulkanBackend,
    dt: DType,
    (m, in_f, out_f): (usize, usize, usize),
    x: &[f32],
    wb: Vec<u8>,
) -> (Vec<f32>, Vec<&'static str>) {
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
    let bound = [(xi, infr_testkit::f32_bytes(x)), (wi, wb)];
    let got = infr_testkit::run_graph(be_, &g, &bound, yi, m * out_f);
    (got, be_.built_kernel_names())
}

/// Through the adapter, `gemm.float_cm8` runs an F16 and a BF16 prefill Linear on its own kernels
/// and no fma GEMM, `gemm.float_coopmat` off sends both back to the fma GEMM, and a Q4_K Linear
/// never reaches a `_cm8` build. Each case has a backend of its own, whose built kernels are that
/// case's alone.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_cm8_graph_dispatches_cm8_pipeline_and_respects_float_coopmat_off() {
    const NAME: &str = "float_cm8_graph_dispatches_cm8_pipeline_and_respects_float_coopmat_off";
    let Some(probe) = float_cm8_backend(&[]) else {
        return;
    };
    let dtypes = float_cm8_dtypes(&probe, NAME);
    drop(probe);
    let is_fma = |k: &&str| k.starts_with("native_gemm_fma");
    let shape @ (m, in_f, out_f) = (65usize, 128usize, 128usize);
    let x = rounding_x(m * in_f);
    for dt in dtypes {
        let stem = match dt {
            DType::Bf16 => "native_gemm_warp_bf16_cm8_sg8_wr",
            _ => "native_gemm_warp_f16_cm8_sg8_wr",
        };
        let weights = rounding_w(out_f * in_f);
        let (wb, exact) = encode(dt, &weights);
        let want = host_linear(&x, &exact, 0, m, in_f, out_f);
        let (rel_l2, worst) = rounding_bounds(dt, in_f, 0);

        let be_ = float_cm8_backend(&[]).expect("same device");
        let (got, built) = run_linear(&be_, dt, shape, &x, wb.clone());
        assert!(built.contains(&stem), "{dt:?} built {built:?}");
        assert!(!built.iter().any(is_fma), "{dt:?} built {built:?}");
        assert_close(&got, &want, rel_l2, worst, &format!("{dt:?} graph"));

        let be_ = float_cm8_backend(&[("gemm.float_coopmat", "false")]).expect("same device");
        let (got, built) = run_linear(&be_, dt, shape, &x, wb);
        assert!(
            !built.iter().any(|k| k.contains("_cm8")),
            "{dt:?} float_coopmat off built {built:?}"
        );
        assert!(
            built.iter().any(is_fma),
            "{dt:?} float_coopmat off built {built:?}"
        );
        assert_close(&got, &want, rel_l2, worst, &format!("{dt:?} fma graph"));

        // 65 rows of 128 outputs are 4 tiles: a floor of 4 takes them, one of 5 does not.
        for (floor, cm8) in [("4", true), ("5", false)] {
            let sets = [("gemm.float_cm8_min_grid", floor)];
            let be_ = float_cm8_backend(&sets).expect("same device");
            let (_, built) = run_linear(&be_, dt, shape, &x, encode(dt, &weights).0);
            assert_eq!(
                built.iter().any(|k| k.contains("_cm8")),
                cm8,
                "{dt:?} floor {floor} built {built:?}"
            );
            assert_eq!(built.iter().any(is_fma), !cm8, "{dt:?} floor {floor}");
        }
    }
    let shape @ (m, in_f, out_f) = (128usize, 256usize, 256usize);
    let be_ = float_cm8_backend(&[]).expect("same device");
    let wb = q4k(&rounding_w(out_f * in_f));
    let (_, built) = run_linear(&be_, DType::Q4K, shape, &rounding_x(m * in_f), wb);
    assert!(
        built.iter().any(|k| k.starts_with("native_gemm")),
        "Q4_K built no GEMM: {built:?}"
    );
    assert!(
        !built.iter().any(|k| k.contains("_cm8")),
        "Q4_K built {built:?}"
    );
}

/// A resident F16 weight at the addressing cap whose shape no fma GEMM tile divides keeps the GEMV
/// with `gemm.float_cm8` on, as with it off: taking the Linear would fail it, since a tiled GEMM
/// refuses such a weight. BF16 has no such shape: its GEMV refuses a width that is no multiple of
/// 64 there, and the fma GEMM claims the others.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_breaching_f16_weight_keeps_the_gemv_under_float_cm8() {
    const DT: DType = DType::F16;
    if float_cm8_backend(&[]).is_none() {
        return;
    }
    let shape @ (m, in_f, out_f) = (65usize, 128usize, 70usize);
    let x = rounding_x(m * in_f);
    let (wb, exact) = encode(DT, &rounding_w(out_f * in_f));
    let want = host_linear(&x, &exact, 0, m, in_f, out_f);
    for (cap, cm8) in [(in_f * out_f, false), (in_f * out_f + 1, true)] {
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.bda_chunk_elems = Some(cap as u64);
        let be_ = float_cm8_backend_on(cfg, &[]).expect("same device");
        let (got, built) = run_linear(&be_, DT, shape, &x, wb.clone());
        assert_eq!(
            built.iter().any(|k| k.contains("_cm8")),
            cm8,
            "cap {cap} built {built:?}"
        );
        let (rel_l2, worst) = rounding_bounds(DT, in_f, 0);
        assert_close(&got, &want, rel_l2, worst, &format!("F16 cap {cap}"));
    }
}
