//! The emulated CPU reference of a real GPU run (plan 23 S3b), on Qwen3-0.6B: built from the
//! run's op-math report and graph shape, it runs the run's tokens through the GPU's graphs; a
//! flipped descriptor moves its output; a report missing an op the graphs hold, and a run whose
//! ops declared two precisions (the 32-row prefill's short last chunk), are refused.
//!
//! Run: `INFR_DEV=Vulkan0 cargo test -p infr-llama --test gpu_emulated_reference -- --ignored`

#[allow(dead_code, unused_imports)]
#[path = "support/forced.rs"]
mod forced;

use infr_core::op_math::{Act, OpMathReport, OpRole, Phase, Precision};
use infr_cpu::emulation::{Emulation, Refusal};
use infr_llama::seam::{ForcedLogits, ForcedOn, PrefillHead};
use infr_llama::{EngineConfig, SeamModel};
use std::sync::Arc;

const N_DECODE: usize = 4;

/// A greedy GPU run of `prompt`, `edit` applied to the configuration.
fn gpu_run(model: &SeamModel, edit: fn(&mut EngineConfig), prompt: &[u32]) -> ForcedLogits {
    model
        .forced_logits(
            ForcedOn::Vulkan,
            edit,
            prompt,
            N_DECODE,
            PrefillHead::All,
            None,
            |_, row| forced::argmax(row),
        )
        .expect("gpu run")
}

/// The GPU run `g`'s tokens through the reference emulating `report`.
fn emulated(
    model: &SeamModel,
    report: &OpMathReport,
    g: &ForcedLogits,
) -> anyhow::Result<ForcedLogits> {
    let e = Emulation::from_report(report).map_err(|r| anyhow::anyhow!("{r}"))?;
    let p = g.seq.len() - N_DECODE;
    model.forced_logits_emulated(
        Arc::new(e),
        g.shape,
        |_| {},
        &g.seq[..p],
        N_DECODE,
        PrefillHead::All,
        None,
        |s, _| g.seq[p + s],
    )
}

/// The root mean square of the logit differences between two runs of the same positions.
fn rms_dev(a: &ForcedLogits, b: &ForcedLogits) -> f64 {
    assert_eq!(a.positions, b.positions);
    let sq: f64 = a
        .logits
        .iter()
        .zip(&b.logits)
        .map(|(x, y)| f64::from(x - y).powi(2))
        .sum();
    (sq / a.logits.len() as f64).sqrt()
}

fn max_dev(a: &ForcedLogits, b: &ForcedLogits) -> f32 {
    assert_eq!(a.positions, b.positions);
    a.logits
        .iter()
        .zip(&b.logits)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// The first decode-phase dense Linear in `report`: `(graph, index)`.
fn a_decode_linear(report: &OpMathReport) -> (u64, u32) {
    *report
        .decode
        .ops
        .iter()
        .find(|(_, op)| op.role == OpRole::Linear && op.name == "Linear")
        .expect("a decode Linear")
        .0
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached Qwen3-0.6B"]
fn the_emulated_reference_of_a_gpu_run() {
    let Some(case) = forced::open_or_skip("qwen3-0.6b") else {
        return;
    };
    let model = &case.model;
    let prompt = &case.prompts[1];
    let g = gpu_run(model, |_| {}, prompt);
    let report = g.op_math.clone().expect("a Vulkan run reports its op math");
    eprintln!("graph shape {:?}", g.shape);

    let e = emulated(model, &report, &g).unwrap_or_else(|e| panic!("{e:#}"));
    let plain = model
        .forced_logits(
            ForcedOn::CpuReference,
            |_| {},
            &g.seq[..g.seq.len() - N_DECODE],
            N_DECODE,
            PrefillHead::All,
            None,
            |s, _| g.seq[g.seq.len() - N_DECODE + s],
        )
        .expect("cpu reference");
    eprintln!(
        "logit deviation from the GPU: emulated largest {:e}, rms {:e}; f32 reference largest \
         {:e}, rms {:e}",
        max_dev(&e, &g),
        rms_dev(&e, &g),
        max_dev(&plain, &g),
        rms_dev(&plain, &g)
    );

    // One Linear's activations flipped between f32 and f16 moves the output.
    let (graph, index) = a_decode_linear(&report);
    let mut flipped = report.clone();
    let op = flipped.decode.ops.get_mut(&(graph, index)).unwrap();
    for (_, precision, _) in &mut op.math {
        if let Precision::Linear { act, .. } = precision {
            *act = if *act == Act::F16 { Act::F32 } else { Act::F16 };
        }
    }
    let f = emulated(model, &flipped, &g).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(
        max_dev(&f, &e) > 0.0,
        "decode op {index}'s flip moved nothing"
    );

    // A report missing that op is refused when the graph holding it runs.
    let mut missing = report.clone();
    missing.decode.ops.remove(&(graph, index));
    let err = emulated(model, &missing, &g).expect_err("a report missing an op");
    assert!(format!("{err:#}").contains("filed no"), "{err:#}");

    // The 32-row prefill's short last chunk runs other kernels for the same ops.
    let ub32 = gpu_run(model, forced::gpu_config_edit("gpu-ub32"), prompt);
    let refused = Emulation::from_report(ub32.op_math.as_ref().unwrap()).unwrap_err();
    assert!(
        matches!(&refused, Refusal::Conflicted(ops) if ops.iter().any(|o| o.0 == Phase::Prefill)),
        "{refused}"
    );
}
