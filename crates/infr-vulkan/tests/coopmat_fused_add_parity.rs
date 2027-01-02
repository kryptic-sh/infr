#![cfg(not(target_os = "macos"))]
//! GPU parity for the fused coopmat prefill `Linear(m > 1) + Add` residual epilogues
//! (`-DUSE_RES` builds of `native_gemm_warp`, `native_gemm_i8cm_kq`, and
//! `native_gemm_warp_cm8`) against the unfused `Linear` followed by `Add`, with the `_res`
//! dispatch checked through [`VulkanBackend::built_kernel_names`].

use std::sync::Arc;

use infr_core::backend::{Backend, Bindings, BufferUsage, DeviceMemory};
use infr_core::config::Config;
use infr_core::{DType, Graph, Op, TensorDesc};
use infr_vulkan::VulkanBackend;

const M: usize = 48;
const K: usize = 512;
const N: usize = 256;

fn config(fuse_add: bool, tune: &[(&str, &str)]) -> Config {
    let mut cfg = infr_testkit::gpu_env::env_config_with_tune(tune);
    cfg.kernels.vulkan.fuse_add = fuse_add;
    cfg
}

/// Whether a Q4_K Linear takes the 8x8x16 `_cm8` GEMM on `be`: the device was given that tile, and
/// `gemm.cm8` is on and was not switched off for want of its pin (its source then says so). The
/// tile alone does not tell, since another parameter may have asked for it.
fn takes_cm8_gemm(be: &VulkanBackend) -> bool {
    let params = &be.tuning_report().params;
    let gemm = params.iter().find(|p| p.key == "gemm.cm8");
    let gemm = gemm.expect("gemm.cm8 in the tuning report");
    be.capabilities().f16_coopmat_8x8() && gemm.value == "true" && !gemm.source.contains("; off: ")
}

fn synth_bytes(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let h = (i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7;
            (h % 0x40) as u8
        })
        .collect()
}

fn q4k_weight(n: usize, k: usize, seed: usize) -> Vec<u8> {
    let (epb, bpb) = infr_gguf::block_layout(DType::Q4K);
    assert_eq!(n * k % epb, 0);
    synth_bytes(n * k / epb * bpb, seed)
}

/// Run the `Linear(m, k -> n) -> Add(residual)` graph on `be`; `fuse_add` in the backend's
/// config picks the fused `_res` epilogue versus the separate `Add`.
fn run_linear_add_m(be: &VulkanBackend, dt: DType, m: usize, seed: usize) -> Vec<u8> {
    let w = q4k_weight(N, K, seed);
    let x: Vec<f32> = (0..m * K)
        .map(|i| ((i as f32 * 0.11 + seed as f32).sin()) * 0.5)
        .collect();
    let res: Vec<f32> = (0..m * N)
        .map(|i| ((i as f32 * 0.07 + 0.3).cos()) * 0.5)
        .collect();

    let wb = be.alloc(w.len(), BufferUsage::Weights).unwrap();
    be.upload(wb.as_ref(), &w).unwrap();
    let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let rb = be.alloc(res.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(rb.as_ref(), bytemuck::cast_slice(&res)).unwrap();
    let yb = be.alloc(m * N * 4, BufferUsage::Readback).unwrap();

    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, K], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![N * K], dt));
    let ri = g.input(TensorDesc::new(vec![m, N], DType::F32));
    let mid = g.internal(TensorDesc::new(vec![m, N], DType::F32));
    let yi = g.output(TensorDesc::new(vec![m, N], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: mid,
        m: m as u32,
        in_f: K as u32,
        out_f: N as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: mid,
        b: ri,
        dst: yi,
        n: (m * N) as u32,
    });
    let plan = be.compile(&g).expect("compile Linear+Add");
    let mut binds = Bindings::new();
    binds.bind(xi, xb.as_ref());
    binds.bind(wi, wb.as_ref());
    binds.bind(ri, rb.as_ref());
    binds.bind(yi, yb.as_ref());
    be.execute(plan.as_ref(), &binds)
        .expect("execute Linear+Add");
    let mut out = vec![0u8; m * N * 4];
    be.download(yb.as_ref(), &mut out).unwrap();
    out
}

fn run_linear_add(be: &VulkanBackend, dt: DType, seed: usize) -> Vec<u8> {
    run_linear_add_m(be, dt, M, seed)
}

fn is_res_kernel(name: &str) -> bool {
    name.ends_with("_res") || name.ends_with("_res_gfx12")
}

fn has_res_kernel(be: &VulkanBackend, needle: &str) -> bool {
    be.built_kernel_names()
        .iter()
        .any(|n| n.contains(needle) && is_res_kernel(n))
}

/// Fused and unfused share the same GEMM accumulation, so their outputs should agree to f32
/// rounding of the residual add alone; compare numerically with a tight tolerance.
fn assert_close(got: &[u8], want: &[u8], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: output byte length differs");
    let mut worst = (0.0f32, 0usize, 0.0f32, 0.0f32);
    for (i, (g, w)) in got
        .as_chunks::<4>()
        .0
        .iter()
        .zip(want.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let g = f32::from_ne_bytes(*g);
        let w = f32::from_ne_bytes(*w);
        let diff = (g - w).abs();
        // A NaN compares false with everything: keep it as the worst, so that it fails.
        if diff.is_nan() || diff > worst.0 {
            worst = (diff, i, g, w);
        }
    }
    let (diff, i, g, w) = worst;
    assert!(
        diff <= 1e-5 * w.abs().max(1.0),
        "{what}: element {i} differs: fused {g} vs unfused {w} (abs diff {diff})"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn coopmat_fused_add_warptile_matches_unfused() {
    let tune = [("gemm_i8cm_kq.enabled", "false")];
    let Some(be_fused) =
        infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(config(true, &tune))))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !be_fused.capabilities().f16_coopmat() || be_fused.capabilities().f16_coopmat_8x8() {
        infr_testkit::note_skip(&format!(
            "NOT RUN coopmat_fused_add_warptile_matches_unfused: needs 16x16x16 f16 coopmat \
             without the 8x8x16 tile (got f16_coopmat={} f16_coopmat_8x8={})",
            be_fused.capabilities().f16_coopmat(),
            be_fused.capabilities().f16_coopmat_8x8()
        ));
        return;
    }
    let be_unfused = VulkanBackend::new_with(Arc::new(config(false, &tune))).unwrap();

    let got = run_linear_add(&be_fused, DType::Q4K, 3);
    let want = run_linear_add(&be_unfused, DType::Q4K, 3);

    let names = be_fused.built_kernel_names();
    assert!(
        names
            .iter()
            .any(|n| n.starts_with("native_gemm_warp") && n.contains("q4k") && is_res_kernel(n)),
        "fused Linear+Add did not dispatch the warptile _res kernel: {names:?}"
    );
    let unfused_names = be_unfused.built_kernel_names();
    assert!(
        !unfused_names.iter().any(|n| is_res_kernel(n)),
        "fuse_add=false still dispatched a _res kernel: {unfused_names:?}"
    );
    assert_close(
        &got,
        &want,
        "warptile fused Linear+Add differs from unfused Linear+Add",
    );
    println!("ok: native_gemm_warp _res Linear+Add matches unfused Linear+Add");
}

#[test]
#[ignore = "requires a Vulkan GPU with int8 cooperative matrix"]
fn coopmat_fused_add_i8cm_kq_matches_unfused() {
    let tune = [("gemm_i8cm_kq.enabled", "true")];
    let Some(be_fused) =
        infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(config(true, &tune))))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if takes_cm8_gemm(&be_fused) {
        infr_testkit::note_skip(
            &"NOT RUN coopmat_fused_add_i8cm_kq_matches_unfused: gemm.cm8's 8x8x16 GEMM takes \
              Q4_K ahead of the int8 coopmat K-quant GEMM on this device",
        );
        return;
    }
    let be_unfused = VulkanBackend::new_with(Arc::new(config(false, &tune))).unwrap();

    let got = run_linear_add(&be_fused, DType::Q4K, 5);
    let want = run_linear_add(&be_unfused, DType::Q4K, 5);

    let names = be_fused.built_kernel_names();
    if !names.iter().any(|n| n.contains("native_gemm_i8cm")) {
        infr_testkit::note_skip(&format!(
            "NOT RUN coopmat_fused_add_i8cm_kq_matches_unfused: the int8 coopmat K-quant GEMM is \
             not armed on this device (built kernels: {names:?})"
        ));
        return;
    }
    assert!(
        has_res_kernel(&be_fused, "native_gemm_i8cm_q4k"),
        "fused Linear+Add did not dispatch a native_gemm_i8cm_q4k _res kernel: {names:?}"
    );
    assert!(
        !names
            .iter()
            .any(|n| n.contains("native_gemm_warp") && is_res_kernel(n)),
        "warptile _res kernel ran beside the int8 coopmat route: {names:?}"
    );
    let unfused_names = be_unfused.built_kernel_names();
    assert!(
        !unfused_names.iter().any(|n| is_res_kernel(n)),
        "fuse_add=false still dispatched a _res kernel: {unfused_names:?}"
    );
    assert_close(
        &got,
        &want,
        "i8cm_kq fused Linear+Add differs from unfused Linear+Add",
    );
    println!("ok: native_gemm_i8cm_kq _res Linear+Add matches unfused Linear+Add");
}

#[test]
#[ignore = "requires a Vulkan GPU with 8x8x16 f16 cooperative matrix"]
fn coopmat_fused_add_cm8_matches_unfused() {
    let tune: [(&str, &str); 0] = [];
    let Some(be_fused) =
        infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(config(true, &tune))))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !takes_cm8_gemm(&be_fused) {
        infr_testkit::note_skip(
            &"NOT RUN coopmat_fused_add_cm8_matches_unfused: needs the 8x8x16 f16 cooperative \
              matrix and gemm.cm8 on",
        );
        return;
    }
    let be_unfused = VulkanBackend::new_with(Arc::new(config(false, &tune))).unwrap();

    let got = run_linear_add(&be_fused, DType::Q4K, 7);
    let want = run_linear_add(&be_unfused, DType::Q4K, 7);

    let names = be_fused.built_kernel_names();
    assert!(
        names
            .iter()
            .any(|n| n.contains("native_gemm_warp") && n.contains("cm8") && is_res_kernel(n)),
        "fused Linear+Add did not dispatch the cm8 _res kernel: {names:?}"
    );
    let unfused_names = be_unfused.built_kernel_names();
    assert!(
        !unfused_names.iter().any(|n| is_res_kernel(n)),
        "fuse_add=false still dispatched a _res kernel: {unfused_names:?}"
    );
    assert_close(
        &got,
        &want,
        "cm8 fused Linear+Add differs from unfused Linear+Add",
    );
    println!("ok: native_gemm_warp_cm8 _res Linear+Add matches unfused Linear+Add");
}

/// In-place residual (`Add { a: res, b: mid, dst: res }`) with `memory.act_arena = false` and an
/// `Internal` `res` tensor whose scratch holds `ceil(m/64)*64` rows directly (`padded_dst_direct`
/// true). `native_gemm_warp.comp` would overwrite `res` during `coopMatStore` before its epilogue
/// reads `res`, so the route must refuse fusion and match unfused `res + gemm_out` (not
/// `2 * gemm_out`).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn coopmat_fused_add_in_place_residual_matches_unfused() {
    let tune = [
        ("gemm_i8cm_kq.enabled", "false"),
        ("memory.act_arena", "false"),
    ];
    let Some(be_fused) =
        infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(config(true, &tune))))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !be_fused.capabilities().f16_coopmat() {
        infr_testkit::note_skip(
            &"NOT RUN coopmat_fused_add_in_place_residual_matches_unfused: no f16 coopmat",
        );
        return;
    }
    let be_unfused = VulkanBackend::new_with(Arc::new(config(false, &tune))).unwrap();

    let run = |be: &VulkanBackend| {
        let m = 64usize;
        let w = q4k_weight(N, K, 11);
        let x: Vec<f32> = (0..m * K)
            .map(|i| ((i as f32 * 0.13 + 1.0).sin()) * 0.5)
            .collect();
        let res_init: Vec<f32> = (0..m * N)
            .map(|i| 1.5 + ((i as f32 * 0.09).cos()) * 0.5)
            .collect();

        let wb = be.alloc(w.len(), BufferUsage::Weights).unwrap();
        be.upload(wb.as_ref(), &w).unwrap();
        let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
        let rb = be
            .alloc(res_init.len() * 4, BufferUsage::Activations)
            .unwrap();
        be.upload(rb.as_ref(), bytemuck::cast_slice(&res_init))
            .unwrap();
        let yb = be.alloc(m * N * 4, BufferUsage::Readback).unwrap();

        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![m, K], DType::F32));
        let wi = g.weight(TensorDesc::new(vec![N * K], DType::Q4K));
        let r_in = g.input(TensorDesc::new(vec![m, N], DType::F32));
        let res = g.internal(TensorDesc::new(vec![m, N], DType::F32));
        let mid = g.internal(TensorDesc::new(vec![m, N], DType::F32));
        let yi = g.output(TensorDesc::new(vec![m, N], DType::F32));
        g.push(Op::Copy {
            src: r_in,
            dst: res,
            src_off: 0,
            dst_off: 0,
            n: (m * N) as u32,
        });
        g.push(Op::Linear {
            x: xi,
            weight: wi,
            dst: mid,
            m: m as u32,
            in_f: K as u32,
            out_f: N as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: res,
            b: mid,
            dst: res,
            n: (m * N) as u32,
        });
        g.push(Op::Copy {
            src: res,
            dst: yi,
            src_off: 0,
            dst_off: 0,
            n: (m * N) as u32,
        });
        let plan = be.compile(&g).expect("compile in-place Linear+Add");
        let mut binds = Bindings::new();
        binds.bind(xi, xb.as_ref());
        binds.bind(wi, wb.as_ref());
        binds.bind(r_in, rb.as_ref());
        binds.bind(yi, yb.as_ref());
        be.execute(plan.as_ref(), &binds)
            .expect("execute in-place Linear+Add");
        let mut out = vec![0u8; m * N * 4];
        be.download(yb.as_ref(), &mut out).unwrap();
        out
    };

    let got = run(&be_fused);
    let want = run(&be_unfused);
    assert_close(
        &got,
        &want,
        "in-place residual Linear+Add must match unfused res + gemm_out",
    );
    println!("ok: in-place residual Linear+Add matches unfused res + gemm_out");
}

/// Multi-tile partial-last-tile (`m = 150`, crossing 64-row tiles with a 22-row tail) parity for
/// both warptile and `i8cm_kq` `_res` epilogues.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn coopmat_fused_add_partial_last_tile_m150_matches_unfused() {
    for (label, i8cm) in [("warptile", "false"), ("i8cm_kq", "true")] {
        let tune = [("gemm_i8cm_kq.enabled", i8cm)];
        let Some(be_fused) =
            infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(config(true, &tune))))
        else {
            infr_testkit::note_skip(&"no Vulkan device");
            return;
        };
        if !be_fused.capabilities().f16_coopmat() {
            infr_testkit::note_skip(
                &"NOT RUN coopmat_fused_add_partial_last_tile_m150_matches_unfused: no f16 coopmat",
            );
            return;
        }
        let be_unfused = VulkanBackend::new_with(Arc::new(config(false, &tune))).unwrap();
        let got = run_linear_add_m(&be_fused, DType::Q4K, 150, 17);
        let want = run_linear_add_m(&be_unfused, DType::Q4K, 150, 17);
        assert_close(
            &got,
            &want,
            &format!("{label} m=150 partial-last-tile fused Linear+Add"),
        );
        println!("ok: {label} m=150 partial-last-tile _res Linear+Add matches unfused");
    }
}

/// Run `layers` of `Linear(m, K -> N) -> Add` whose residual and destination are one `Input`, each
/// layer with its own weight, on a fresh backend. Returns the residual, the backend's peak of live
/// activation bytes, the names of the kernels it built and the segments its dispatch cap cut.
/// `cap` is `submit.initial_dispatches` (when `Some`).
fn run_fused_layers(
    tune: &[(&str, &str)],
    fuse_add: bool,
    layers: usize,
    m: usize,
    cap: Option<usize>,
) -> (Vec<u8>, u64, Vec<&'static str>, u64) {
    const WEIGHTS: usize = 4;
    assert!(layers <= WEIGHTS);
    let mut cfg = config(fuse_add, tune);
    if let Some(n) = cap {
        cfg.kernels
            .vulkan
            .tune
            .pin("submit.initial_dispatches", &n.to_string());
    }
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let x: Vec<f32> = (0..m * K)
        .map(|i| ((i as f32 * 0.13 + 1.0).sin()) * 0.5)
        .collect();
    let h: Vec<f32> = (0..m * N)
        .map(|i| 1.5 + ((i as f32 * 0.09).cos()) * 0.5)
        .collect();
    let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let hb = be.alloc(h.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(hb.as_ref(), bytemuck::cast_slice(&h)).unwrap();
    // Every run uploads all of them, so the layer count changes only what is recorded.
    let weights: Vec<_> = (0..WEIGHTS)
        .map(|l| {
            let w = q4k_weight(N, K, 23 + l);
            let wb = be.alloc(w.len(), BufferUsage::Weights).unwrap();
            be.upload(wb.as_ref(), &w).unwrap();
            wb
        })
        .collect();

    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, K], DType::F32));
    let hi = g.input(TensorDesc::new(vec![m, N], DType::F32));
    let mid = g.internal(TensorDesc::new(vec![m, N], DType::F32));
    let wis: Vec<_> = (0..layers)
        .map(|_| g.weight(TensorDesc::new(vec![N * K], DType::Q4K)))
        .collect();
    for &wi in &wis {
        g.push(Op::Linear {
            x: xi,
            weight: wi,
            dst: mid,
            m: m as u32,
            in_f: K as u32,
            out_f: N as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: hi,
            b: mid,
            dst: hi,
            n: (m * N) as u32,
        });
    }
    let plan = be.compile(&g).expect("compile the layers");
    let mut binds = Bindings::new();
    binds.bind(xi, xb.as_ref());
    binds.bind(hi, hb.as_ref());
    for (&wi, wb) in wis.iter().zip(&weights) {
        binds.bind(wi, wb.as_ref());
    }
    be.execute(plan.as_ref(), &binds)
        .expect("execute the layers");
    let mut out = vec![0u8; m * N * 4];
    be.download(hb.as_ref(), &mut out).unwrap();
    let cuts = be.segment_cuts().watchdog;
    (out, be.activation_peak(), be.built_kernel_names(), cuts)
}

/// [`assert_close`] with one bound for every element, scaled by the largest magnitude in `want`:
/// over several layers the partial sums are far larger than an element where they cancel, so its
/// rounding does not shrink with its final value.
fn assert_close_to_largest(got: &[u8], want: &[u8], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: output byte length differs");
    let floats = |bytes: &[u8]| -> Vec<f32> {
        let words = bytes.as_chunks::<4>().0.iter();
        words.map(|w| f32::from_ne_bytes(*w)).collect()
    };
    let (got, want) = (floats(got), floats(want));
    let largest = want.iter().fold(0.0f32, |max, w| max.max(w.abs()));
    assert!(largest.is_finite(), "{what}: the unfused run is not finite");
    let bound = 1e-5 * largest.max(1.0);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let diff = (g - w).abs();
        // False for a NaN too, so one fails.
        assert!(
            diff <= bound,
            "{what}: element {i} differs: fused {g} vs unfused {w} (abs diff {diff}, bound {bound})"
        );
    }
}

/// The prefill tiers that record a fused residual through the padded destination.
#[derive(Clone, Copy)]
enum FusedTier {
    Warptile,
    I8cmKq,
    NcMmq,
}

impl FusedTier {
    fn tune(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::Warptile => &[("gemm_i8cm_kq.enabled", "false")],
            Self::I8cmKq => &[("gemm_i8cm_kq.enabled", "true")],
            Self::NcMmq => &[
                ("gemm_i8cm_kq.enabled", "false"),
                ("gemm.quant_coopmat", "false"),
                ("gemm.mmq", "true"),
                ("gemm.mmq_wide", "off"),
                ("gemm.mmq_lo@q4_k", "false"),
                ("gemm.dp4a_kq", "false"),
                ("gemm.kq_fma", "false"),
            ],
        }
    }

    /// The prefix of the `_res` kernel that proves the tier ran.
    fn res_kernel(self) -> &'static str {
        match self {
            Self::Warptile => "native_gemm_warp",
            Self::I8cmKq => "native_gemm_i8cm_q4k",
            Self::NcMmq => "native_gemm_mmq_q4k",
        }
    }

    /// Why the device of `probe` cannot run the tier, if it cannot.
    fn refusal(self, probe: &VulkanBackend) -> Option<&'static str> {
        let caps = probe.capabilities();
        match self {
            Self::Warptile if !caps.f16_coopmat() => Some("no 16x16x16 f16 coopmat"),
            Self::I8cmKq if !caps.f16_coopmat() => Some("no 16x16x16 f16 coopmat"),
            Self::NcMmq if !caps.i8_dot => Some("no int8 dot"),
            Self::NcMmq if takes_cm8_gemm(probe) => {
                Some("the 8x8x16 coopmat GEMM takes Q4_K ahead of the non-coopmat tier")
            }
            _ => None,
        }
    }
}

/// Fused layers writing into an `Input` share one padded GEMM destination: the peak of live
/// activation bytes does not grow with the layers and sits one such buffer above the unfused
/// run's, with the same values out up to rounding: nothing here is `precise`, so the two builds of
/// a GEMM may contract differently (see [`assert_close_to_largest`]). A run cut into one submit per
/// layer reuses the buffer across submits and gives the uncut run's bytes. `m = 150` leaves a
/// partial last tile.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn coopmat_fused_add_layers_share_one_padded_destination() {
    let Some(probe) =
        infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(config(true, &[]))))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let tiers = [
        ("warptile", FusedTier::Warptile),
        ("i8cm_kq", FusedTier::I8cmKq),
        ("nc_mmq", FusedTier::NcMmq),
    ]
    .map(|(label, tier)| (label, tier, tier.refusal(&probe)));
    drop(probe);
    for (label, tier, refusal) in tiers {
        let skip = |why: &str| {
            infr_testkit::note_skip(&format!(
                "NOT RUN coopmat_fused_add_layers_share_one_padded_destination ({label}): {why}"
            ));
        };
        if let Some(why) = refusal {
            skip(why);
            continue;
        }
        let (tune, res_kernel) = (tier.tune(), tier.res_kernel());
        for m in [128usize, 150] {
            let (got, four_layers, fused_names, _) = run_fused_layers(tune, true, 4, m, None);
            if matches!(tier, FusedTier::I8cmKq)
                && !fused_names.iter().any(|n| n.contains("native_gemm_i8cm"))
            {
                skip("the int8 coopmat K-quant GEMM is not armed on this device");
                break;
            }
            let (_, one_layer, _, _) = run_fused_layers(tune, true, 1, m, None);
            let (want, unfused, unfused_names, _) = run_fused_layers(tune, false, 4, m, None);
            let (split, _, _, cuts) = run_fused_layers(tune, true, 4, m, Some(1));
            assert!(
                fused_names
                    .iter()
                    .any(|n| n.starts_with(res_kernel) && is_res_kernel(n)),
                "{label} m={m}: no {res_kernel} _res kernel ran: {fused_names:?}"
            );
            assert!(
                !unfused_names.iter().any(|n| is_res_kernel(n)),
                "{label} m={m}: fuse_add=false dispatched a _res kernel: {unfused_names:?}"
            );
            assert_eq!(
                four_layers, one_layer,
                "{label} m={m}: the activation peak grew with the layers"
            );
            let padded = (m.next_multiple_of(64) * N * 4) as u64;
            assert_eq!(
                four_layers - unfused,
                padded,
                "{label} m={m}: expected one padded destination over the unfused run"
            );
            assert_close_to_largest(
                &got,
                &want,
                &format!("{label} m={m}: four fused layers against unfused ones"),
            );
            assert!(cuts >= 3, "{label} m={m}: the cap cut {cuts} segments");
            assert!(
                split == got,
                "{label} m={m}: cutting between the layers changed the output"
            );
            println!("ok: {label} m={m} four fused layers share one padded destination");
        }
    }
}
