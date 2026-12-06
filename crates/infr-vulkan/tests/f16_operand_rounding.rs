//! The f16 operands of the prefill GEMMs round to nearest even. A prefill `Op::Linear` through
//! the adapter, with the int8 tiers off, on an identity weight: every output is then the
//! activation the GEMM read, converted to its operand type and multiplied by one, so the
//! conversion is observable bit for bit. Where the device has f16 cooperative matrices the GEMMs
//! stage each f32 activation as f16, and the output must be that activation rounded to nearest
//! even, not truncated; without them the activation stays f32 and the output must be the input.
//! The activations sit a quarter, a half and three quarters of an f16 ulp above an f16 value, at
//! both signs and over thirteen binades, so truncation and rounding to nearest differ on most of
//! them, ties to even included.
//!
//! Run: `cargo test -p infr-vulkan --release --test f16_operand_rounding -- --ignored --nocapture`
use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::{DType, Graph, Op, TensorDesc};
use infr_vulkan::VulkanBackend;
use std::sync::Arc;

/// A whole 64-row tile of prefill rows.
const M: usize = 64;
/// Square, and a multiple of 128 so the warp tiles take the formats they cover.
const N: usize = 128;

/// A backend with every int8 tier off (`vulkan_float`'s settings), so the Linear takes the f16
/// cooperative-matrix GEMMs where the device has them, or the f32 tiers where it has not.
fn backend(coopmat: bool) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::gpu_env::env_config_with_tune(&[
        ("gemm_i8cm_kq.enabled", "false"),
        ("mmv_mw.decode_int8", "false"),
    ]);
    let v = &mut cfg.kernels.vulkan;
    v.mmq = false;
    v.mrow = false;
    v.i8_dot = false;
    v.coopmat = coopmat;
    infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg)))
}

/// An `N × N` identity weight in `dt`, checked against the host dequant so a packing slip fails
/// here rather than as a rounding difference.
fn identity(dt: DType) -> Vec<u8> {
    let one = half::f16::ONE.to_le_bytes();
    let zero = half::f16::ZERO.to_le_bytes();
    let mut b = Vec::new();
    for o in 0..N {
        match dt {
            DType::F16 => {
                for k in 0..N {
                    b.extend_from_slice(if k == o { &one } else { &zero });
                }
            }
            // [f16 d][i8 qs[32]]: d * q.
            DType::Q8_0 => {
                for blk in 0..N / 32 {
                    b.extend_from_slice(&one);
                    b.extend((0..32).map(|j| u8::from(blk * 32 + j == o)));
                }
            }
            // [f16 d][u8 qs[16]], element j in the low nibble of byte j, j + 16 in its high one:
            // (q - 8) * d.
            DType::Q4_0 => {
                for blk in 0..N / 32 {
                    b.extend_from_slice(&one);
                    let q = |j: usize| if blk * 32 + j == o { 9u8 } else { 8 };
                    b.extend((0..16).map(|j| q(j) | (q(j + 16) << 4)));
                }
            }
            // [f16 d][u8 qs[16]], four 2-bit codes per byte from the low bits: (q - 1) * d.
            DType::Q2_0 => {
                for blk in 0..N / 64 {
                    b.extend_from_slice(&one);
                    let q = |j: usize| if blk * 64 + j == o { 2u8 } else { 1 };
                    b.extend(
                        (0..16).map(|i| (0..4).fold(0u8, |a, e| a | (q(i * 4 + e) << (e * 2)))),
                    );
                }
            }
            _ => unreachable!("no identity built for {dt:?}"),
        }
    }
    let host = infr_gguf::dequant::dequant_block(dt, &b).expect("dequant");
    for (i, &v) in host.iter().enumerate() {
        let want = if i / N == i % N { 1.0 } else { 0.0 };
        assert_eq!(v, want, "{dt:?} identity element {i}");
    }
    b
}

/// The activations: an f16 value plus a quarter, a half or three quarters of its ulp.
fn activations() -> Vec<f32> {
    (0..M * N)
        .map(|i| {
            let frac = (i * 37 % 1024) as f32; // the f16 value's 10 fraction bits
            let offset = [0.25f32, 0.5, 0.75][i % 3];
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            // f16's subnormal binades (below 2^-14) up to the largest whole one below its
            // overflow.
            let binade = 2f32.powi((i / 3 % 39) as i32 - 24);
            sign * binade * (1.0 + (frac + offset) / 1024.0)
        })
        .collect()
}

/// `x` converted to f16 toward zero.
fn f16_truncated(x: f32) -> f32 {
    let r = half::f16::from_f32(x);
    if r.to_f32().abs() > x.abs() {
        // One step toward zero: f16 is sign and magnitude, so the next magnitude down.
        half::f16::from_bits(r.to_bits() - 1).to_f32()
    } else {
        r.to_f32()
    }
}

/// `x` converted to f16 to nearest even, with an f16 subnormal result flushed to zero.
fn f16_flushed(x: f32) -> f32 {
    let r = half::f16::from_f32(x).to_f32();
    if r.abs() < 2f32.powi(-14) {
        0.0f32.copysign(x)
    } else {
        r
    }
}

/// `y[M, N] = x · Wᵀ` through the graph, and the kernels the run built.
fn linear(be: &VulkanBackend, dt: DType, wb: &[u8], x: &[f32]) -> (Vec<f32>, Vec<&'static str>) {
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![M, N], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![N, N], dt));
    let yi = g.output(TensorDesc::new(vec![M, N], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: M as u32,
        in_f: N as u32,
        out_f: N as u32,
        w_off: 0,
    });
    let plan = be.compile(&g).expect("compile");
    let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(xb.as_ref(), bytemuck::cast_slice(x)).unwrap();
    let w = be.alloc(wb.len(), BufferUsage::Weights).unwrap();
    be.upload(w.as_ref(), wb).unwrap();
    let yb = be.alloc(M * N * 4, BufferUsage::Readback).unwrap();
    let mut binds = Bindings::new();
    binds.bind(xi, xb.as_ref());
    binds.bind(wi, w.as_ref());
    binds.bind(yi, yb.as_ref());
    be.execute(plan.as_ref(), &binds).expect("execute");
    let mut y = vec![0f32; M * N];
    be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut y))
        .unwrap();
    (y, be.built_kernel_names())
}

fn check(coopmat: bool) {
    let x = activations();
    let nearest: Vec<f32> = x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
    let truncated: Vec<f32> = x.iter().map(|&v| f16_truncated(v)).collect();
    let flushed: Vec<f32> = x.iter().map(|&v| f16_flushed(v)).collect();
    // The activations are built so the two conversions disagree on a large share of elements.
    let differ = nearest
        .iter()
        .zip(&truncated)
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        differ * 3 > x.len(),
        "only {differ} activations tell the roundings apart"
    );
    let mut failed = Vec::new();
    for dt in [DType::F16, DType::Q8_0, DType::Q4_0, DType::Q2_0] {
        // A backend per format, so the kernels it built are this Linear's.
        let Some(be) = backend(coopmat) else {
            eprintln!("skip: no Vulkan device");
            return;
        };
        let f16_operands = be.capabilities().f16_coopmat();
        let want = if f16_operands { &nearest } else { &x };
        let (y, kernels) = linear(&be, dt, &identity(dt), &x);
        let count = |r: &[f32]| {
            y.iter()
                .zip(r)
                .filter(|(a, b)| a.to_bits() == b.to_bits())
                .count()
        };
        let gemms: Vec<_> = kernels.iter().filter(|k| k.contains("gemm")).collect();
        println!(
            "{dt:?} coopmat={coopmat} f16 operands={f16_operands}: {} of {} as rounded to \
             nearest, {} as truncated, {} as flushed below f16's normal range, {} as the f32 \
             input; GEMMs built {gemms:?}, all {kernels:?}",
            count(&nearest),
            y.len(),
            count(&truncated),
            count(&flushed),
            count(&x),
        );
        // The f16 operands are the cooperative-matrix GEMMs'; without them a format may take a
        // per-row f32 kernel instead.
        assert!(
            !f16_operands || !gemms.is_empty(),
            "{dt:?}: no GEMM ran ({kernels:?})"
        );
        let bad: Vec<usize> = (0..y.len())
            .filter(|&i| y[i].to_bits() != want[i].to_bits())
            .collect();
        for &i in bad.iter().take(6) {
            println!(
                "  {dt:?} element {i}: {:e} from {:e}, want {:e} (nearest {:e}, truncated {:e})",
                y[i], x[i], want[i], nearest[i], truncated[i]
            );
        }
        if !bad.is_empty() {
            failed.push(format!("{dt:?}: {} of {} elements", bad.len(), y.len()));
        }
    }
    assert!(
        failed.is_empty(),
        "outputs off the expected conversion: {failed:?}"
    );
}

#[test]
#[ignore = "diagnostic"]
fn probe_accumulation_rounding() {
    let Some(be) = backend(true) else {
        return;
    };
    let ones: Vec<u8> = (0..N * N)
        .flat_map(|_| half::f16::ONE.to_le_bytes())
        .collect();
    for (name, big, small) in [
        ("pos 1024 + 1.5*2^-14", 1024f32, 1.5 * 2f32.powi(-14)),
        ("neg", -1024f32, -1.5 * 2f32.powi(-14)),
        ("pos 1 + 1.5*2^-24ish", 1.0, 1.5 * 2f32.powi(-14) / 1024.0),
        ("pos 1024 + 0.5*2^-13 (tie)", 1024.0, 2f32.powi(-14)),
    ] {
        let x: Vec<f32> = (0..M * N)
            .map(|i| if i % N == 0 { big } else { small })
            .collect();
        for v in &x {
            assert_eq!(half::f16::from_f32(*v).to_f32(), *v, "not f16-exact");
        }
        let (y, k) = linear(&be, DType::F16, &ones, &x);
        let exact: f64 = f64::from(big) + f64::from(small) * (N - 1) as f64;
        let mut seq = big;
        for _ in 1..N {
            seq += small;
        }
        let ulp = |v: f32| (f32::from_bits(v.abs().to_bits() + 1) - v.abs()) as f64;
        let errs: Vec<f64> = y.iter().map(|&g| (f64::from(g) - exact) / ulp(g)).collect();
        let (mn, mx) = errs
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), &e| (a.min(e), b.max(e)));
        println!(
            "{name}: got {:e} exact {exact:e} seq-RTE {seq:e} | err in ulps min {mn:.2} max {mx:.2} {k:?}",
            y[0]
        );
    }
}

#[test]
#[ignore = "diagnostic"]
fn probe_wmma() {
    let Some(be) = backend(true) else {
        return;
    };
    let w = identity(DType::F16);
    let tiny = 2f32.powi(-24);
    let cases: Vec<(&str, Box<dyn Fn(usize, usize) -> f32>)> = vec![
        (
            "only x[o]=2^-24 at o=r%128",
            Box::new(move |r, k| if k == r % N { tiny } else { 0.0 }),
        ),
        ("all 2^-24", Box::new(move |_, _| tiny)),
        (
            "2^-24 at even k, -2^-14 at odd",
            Box::new(move |_, k| if k % 2 == 0 { tiny } else { -(2f32.powi(-14)) }),
        ),
        (
            "2^-24 at even k, +1 at odd",
            Box::new(move |_, k| if k % 2 == 0 { tiny } else { 1.0 }),
        ),
        (
            "2^-24 at even k, -1 at odd",
            Box::new(move |_, k| if k % 2 == 0 { tiny } else { -1.0 }),
        ),
        (
            "32 at k=0, -1 elsewhere",
            Box::new(|_, k| if k == 0 { 32.0 } else { -1.0 }),
        ),
        (
            "32 at k=0, +1 elsewhere",
            Box::new(|_, k| if k == 0 { 32.0 } else { 1.0 }),
        ),
        (
            "32 at k=0, 0 elsewhere",
            Box::new(|_, k| if k == 0 { 32.0 } else { 0.0 }),
        ),
        (
            "32 at k=0, -2^-14 elsewhere",
            Box::new(|_, k| if k == 0 { 32.0 } else { -(2f32.powi(-14)) }),
        ),
    ];
    for (name, f) in &cases {
        let x: Vec<f32> = (0..M * N).map(|i| f(i / N, i % N)).collect();
        let (y, _) = linear(&be, DType::F16, &w, &x);
        let mut off = 0;
        let mut ex = Vec::new();
        for i in 0..y.len() {
            if y[i].to_bits() != x[i].to_bits() {
                off += 1;
                if ex.len() < 4 {
                    ex.push(format!(
                        "[{},{}] {:e} want {:e} d={:e}",
                        i / N,
                        i % N,
                        y[i],
                        x[i],
                        y[i] - x[i]
                    ));
                }
            }
        }
        println!("{name}: {off} of {} off; {ex:?}", y.len());
    }
}

#[test]
#[ignore = "diagnostic"]
fn probe_subnormals() {
    let x = activations();
    let nearest: Vec<f32> = x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
    let Some(be) = backend(true) else {
        return;
    };
    for dt in [DType::F16, DType::Q8_0, DType::Q2_0] {
        for (what, input) in [("rounded input", &x), ("f16-exact input", &nearest)] {
            let (y, _) = linear(&be, dt, &identity(dt), input);
            let mut normal_bad = 0;
            let mut sub_bad = 0;
            let mut sub_total = 0;
            let mut pow2_bad = 0;
            let mut ratios = std::collections::BTreeMap::new();
            for i in 0..y.len() {
                let sub = nearest[i] != 0.0 && nearest[i].abs() < 2f32.powi(-14);
                sub_total += usize::from(sub);
                if y[i].to_bits() != nearest[i].to_bits() {
                    if sub {
                        sub_bad += 1;
                    } else {
                        normal_bad += 1;
                        if nearest[i].abs().to_bits() & 0x007f_ffff == 0 {
                            pow2_bad += 1;
                        }
                        if normal_bad <= 4 {
                            println!(
                                "  normal {i}: {:e} from {:e} want {:e}",
                                y[i], x[i], nearest[i]
                            );
                        }
                    }
                    let r = format!("{:.9}", f64::from(y[i]) / f64::from(nearest[i]));
                    *ratios.entry(r).or_insert(0) += 1;
                }
            }
            println!(
                "{dt:?} {what}: subnormal results off {sub_bad} of {sub_total}, normal off \
                 {normal_bad} ({pow2_bad} at a power of two); y/nearest {ratios:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn prefill_gemm_f16_operands_round_to_nearest_even() {
    check(true);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn prefill_gemm_without_coopmat_keeps_f32_operands() {
    check(false);
}
