//! The int8 kernels' min term against the emulated reference: one `Op::Linear`
//! over a min-carrying weight runs on the GPU at a decode and a prefill shape, and the CPU
//! reference emulates the run's own precision report, where every int8 kernel declares it reads the
//! stored block sum. That sum is the integer code sum on the block's scale, the sum of the decoded
//! activations, so the same report with the min term taken from the decoded sum must give the same
//! bits, and the distance from the GPU is printed. The emulation takes the f32 dot, any order the
//! run declared stripped, so the comparison with the GPU is a distance, not bit identity;
//! `quant_emulation_parity` holds the quantizer's stored sums themselves.
//!
//! The test pins `mmv_mw.decode_int8` on for each of its formats, so a device row that sends a
//! one-row decode to the float GEMV does not leave a format with no int8 kernel to compare; the
//! pin overrides `INFR_TUNE` and `--set` too. With the int8 dot, each format's decode case must
//! run an int8 kernel. A prefill case takes whichever GEMM the device picks, and is compared where
//! that is an int8 one.
//!
//! Run: `INFR_DEV=Vulkan0 cargo test -p infr-llama --test int8_min_sum_parity -- --ignored --nocapture`

#[cfg(not(target_os = "macos"))]
use infr_core::DType;
#[cfg(not(target_os = "macos"))]
use infr_core::backend::Backend;
#[cfg(not(target_os = "macos"))]
use infr_core::graph::{Graph, Op};
#[cfg(not(target_os = "macos"))]
use infr_core::precision::{Act, MinSum, Phase, Precision, PrecisionReport, Weight};
#[cfg(not(target_os = "macos"))]
use infr_core::tensor::TensorDesc;
#[cfg(not(target_os = "macos"))]
use infr_cpu::CpuBackend;
#[cfg(not(target_os = "macos"))]
use infr_cpu::emulation::Emulation;
#[cfg(not(target_os = "macos"))]
use infr_vulkan::VulkanBackend;
#[cfg(not(target_os = "macos"))]
use std::sync::Arc;

#[cfg(not(target_os = "macos"))]
const IN_F: usize = 2048;
#[cfg(not(target_os = "macos"))]
const OUT_F: usize = 2048;

/// The activation rows each case compares.
#[cfg(not(target_os = "macos"))]
const ROWS: usize = 64;

/// One Linear of `m` rows over an `OUT_F × IN_F` weight of `dt`: the graph, its input, weight and
/// output.
#[cfg(not(target_os = "macos"))]
fn linear(dt: DType, m: usize) -> (Graph, [infr_core::tensor::TensorId; 3]) {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, IN_F], DType::F32));
    let w = g.weight(TensorDesc::new(vec![OUT_F, IN_F], dt));
    let y = g.output(TensorDesc::new(vec![m, OUT_F], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst: y,
        m: m as u32,
        in_f: IN_F as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    (g, [x, w, y])
}

/// Activations whose blocks span a few orders of magnitude, so their scales are not ones f16
/// holds.
#[cfg(not(target_os = "macos"))]
fn activations(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let mag = 10f32.powf(((i / 32) % 5) as f32 * 0.5 - 1.0);
            (i as f32 * 0.6180339).sin() * mag
        })
        .collect()
}

/// The int8 precision the report filed for the graph's one Linear, with the kernel that ran.
#[cfg(not(target_os = "macos"))]
fn declared(report: &PrecisionReport, phase: Phase) -> (Precision, &'static str) {
    let ops = &report.phase(phase).ops;
    assert_eq!(ops.len(), 1, "{phase:?}: one op filed");
    let op = ops.values().next().unwrap();
    assert_eq!(op.math.len(), 1, "{phase:?}: one precision for the Linear");
    let (_, p, kernel) = op.math[0];
    (p, kernel)
}

/// `report` with its one Linear's min term taken from `min`.
#[cfg(not(target_os = "macos"))]
fn with_min(report: &PrecisionReport, phase: Phase, min: MinSum) -> PrecisionReport {
    let mut r = report.clone();
    for op in r.phase_mut(phase).ops.values_mut() {
        for (_, p, _) in &mut op.math {
            if let Precision::Linear { weight, .. } = p {
                *weight = Weight::Int8Codes { min };
            }
        }
    }
    r
}

/// The root mean square and the largest of `a − b`'s elements: the mean averages the GPU's own
/// order of summation out, which the largest alone does not.
fn devs(a: &[f32], b: &[f32]) -> (f64, f32) {
    let sq: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
    let max = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, infr_testkit::nan_max);
    ((sq / a.len() as f64).sqrt(), max)
}

/// A NaN output has no distance from the GPU, so it is not exact.
#[test]
fn a_nan_output_is_not_exact() {
    let want = [1.0f32, -2.0, 3.0];
    for got in infr_testkit::nan_plants(&want) {
        let (rms, max) = devs(&got, &want);
        assert!(max.is_nan(), "{got:?}: max {max}");
        assert!(rms.is_nan(), "{got:?}: rms {rms}");
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_emulated_min_term_is_the_decoded_sum() {
    let cfg = Arc::new(infr_testkit::gpu_env::env_config_with_tune(&[
        ("mmv_mw.decode_int8@q4_k", "true"),
        ("mmv_mw.decode_int8@q5_k", "true"),
        ("mmv_mw.decode_int8@q4_1", "true"),
        ("mmv_mw.decode_int8@q5_1", "true"),
        ("mmv_mw.decode_int8@q2_k", "true"),
    ]));
    let open = || VulkanBackend::new_with(cfg.clone());
    let Some(probe) = infr_testkit::gpu_or_skip(open()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    eprintln!("device: {}", probe.capabilities().name);
    let i8_dot = probe.capabilities().i8_dot;
    drop(probe);
    let mut failed = Vec::new();
    for dt in [DType::Q4K, DType::Q5K, DType::Q4_1, DType::Q5_1, DType::Q2K] {
        let w = infr_testkit::synth_weight(dt, OUT_F * IN_F, 0x5eed);
        let (mut int8_ran, mut decode_int8) = (0, false);
        // A decode case is `ROWS` forwards of one row each, a prefill case one forward of all of
        // them.
        for (m, phase) in [(1usize, Phase::Decode), (ROWS, Phase::Prefill)] {
            let (g, [xi, wi, yi]) = linear(dt, m);
            let x = activations(ROWS * IN_F);
            let run = |be: &dyn Backend| -> Vec<f32> {
                x.chunks(m * IN_F)
                    .flat_map(|xs| {
                        let bound = [(xi, infr_testkit::f32_bytes(xs)), (wi, w.clone())];
                        infr_testkit::run_graph(be, &g, &bound, yi, m * OUT_F)
                    })
                    .collect()
            };
            // A backend of its own per case, so its report holds this one op.
            let gpu = open().expect("the device opened above");
            gpu.record_precision();
            gpu.op_phase(phase);
            let got = run(&gpu);
            let report = gpu.precision();
            let (p, kernel) = declared(&report, phase);
            let Precision::Linear {
                act: Act::Int8 { .. },
                weight: Weight::Int8Codes { min },
                ..
            } = p
            else {
                eprintln!("{dt:?} m={m}: {kernel} ran {p:?}, not an int8 kernel: not compared");
                continue;
            };
            int8_ran += 1;
            decode_int8 |= phase == Phase::Decode;
            assert_eq!(min, MinSum::Stored, "{dt:?} m={m}: {kernel}");
            let emulate = |r: &PrecisionReport| {
                // Both sides on the f32 dot: a summing order the GPU declared is computed with
                // the stored sum alone, and only the minimum is to differ between them.
                let e = Emulation::from_report(r)
                    .unwrap_or_else(|e| panic!("{e}"))
                    .without_declared_orders();
                let cpu = CpuBackend::reference_emulating(
                    Arc::new(infr_core::config::Config::default()),
                    Arc::new(e),
                    false,
                    false,
                );
                cpu.op_phase(phase);
                run(&cpu)
            };
            let emulated = emulate(&report);
            let (rms, max) = devs(&emulated, &got);
            let largest = got
                .iter()
                .fold(0f32, |a, v| infr_testkit::nan_max(a, v.abs()));
            eprintln!(
                "{dt:?} m={m} {kernel} (largest |output| {largest:e}): GPU - emulated, \
                 declared {min:?}: rms {rms:e}, max {max:e}"
            );
            let decoded = emulate(&with_min(&report, phase, MinSum::None));
            if emulated != decoded {
                failed.push(format!("{dt:?} m={m} {kernel}: the declaration moved it"));
            }
        }
        assert!(int8_ran > 0, "{dt:?}: no shape ran an int8 kernel");
        assert!(
            decode_int8 || !i8_dot,
            "{dt:?}: the decode case ran no int8 kernel"
        );
    }
    assert!(
        failed.is_empty(),
        "the declared min term moved the emulation: {failed:?}"
    );
}
