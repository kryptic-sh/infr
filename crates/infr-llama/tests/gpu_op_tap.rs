//! The op tap along a real run (plan 41 S1): the Vulkan backend captures what each op's kernels
//! read and wrote (`infr_vulkan::op_tap`), the same op runs on the emulated CPU reference of that
//! run on the GPU's own inputs, and on the plain f32 reference, and the three outputs are
//! compared, so that no error carries from one op into the next. See
//! `docs/testing/gpu-tolerance.md`, "The op tap".
//!
//! Run: `INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --test gpu_op_tap
//! --run-ignored all --test-threads 1 --no-capture`

#[allow(dead_code, unused_imports)]
#[path = "support/forced.rs"]
mod forced;

#[path = "support/op_tap.rs"]
mod op_tap;

use infr_core::precision::Phase;
use infr_llama::seam::{ForcedLogits, ForcedOn, PrefillHead};
use infr_llama::tolerance::gate;
use infr_vulkan::op_tap::Tapped;
use std::collections::BTreeSet;

/// How many ops the ranked table lists.
const RANKED: usize = 20;

/// The claim plan 41 S1 makes, held along a run of the cached model `key`: the prefill of the
/// gate's first prompt and the decode steps after it, in the gate configuration `config`.
fn every_declared_int8_linear_is_bit_equal_along_a_run(key: &str, config: &str) {
    let Some(case) = forced::open_or_skip(key) else {
        return;
    };
    let model = &case.model;
    let prompt = &case.prompts[0];
    // The CPU reference's tokens, forced on the GPU as the gate forces them.
    let reference = gate::forced_reference(model, prompt, forced::N_DECODE).expect("cpu run");
    let run = || -> ForcedLogits {
        gate::forced_along(
            model,
            ForcedOn::Vulkan,
            forced::gpu_config_edit(config),
            PrefillHead::All,
            &reference,
            None,
        )
        .expect("gpu run")
    };

    let untapped = run();
    infr_vulkan::op_tap::start(|_, _| true);
    let tapped_run = run();
    let tapped: Tapped = infr_vulkan::op_tap::take();

    // The tap changed nothing: the logits bit for bit, and every dispatch and declaration.
    let bits = |r: &ForcedLogits| r.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(tapped_run.seq, untapped.seq, "the tapped run's tokens");
    assert!(
        bits(&tapped_run) == bits(&untapped),
        "the tapped run's logits differ from the untapped run's"
    );
    assert!(
        tapped_run.precision == untapped.precision,
        "the tapped run's precision report differs:\n{:?}\n{:?}",
        tapped_run.precision,
        untapped.precision
    );
    assert_eq!(tapped_run.kernels, untapped.kernels, "the kernels built");
    for u in &tapped.untapped {
        println!("untapped: op {} of {:016x}: {}", u.op, u.graph, u.why);
    }
    assert!(tapped.untapped.is_empty(), "ops the tap did not capture");

    let report = tapped_run.precision.as_ref().expect("a Vulkan report");
    // One decode forward per step, and every op of every forward captured once.
    let forwards = |phase| -> u32 {
        report
            .phase(phase)
            .graph_forwards
            .values()
            .map(|f| f.run)
            .sum()
    };
    assert!(forwards(Phase::Prefill) > 0, "no prefill forward");
    assert_eq!(forwards(Phase::Decode) as usize, forced::N_DECODE);
    op_tap::assert_every_op_captured(&tapped, report);

    let run = op_tap::Run::new(report);
    let rows = op_tap::compare(&tapped, &run, tapped_run.shape);
    op_tap::print(&rows, RANKED);

    let (declared, undeclared) = run.int8_sites();
    println!(
        "int8 Linears over every forward: {} with a declared order, {} without",
        declared.len(),
        undeclared.len()
    );
    assert!(
        undeclared.is_empty(),
        "int8 Linears with no declared order: {undeclared:?}"
    );
    for phase in op_tap::PHASES {
        assert!(
            declared.iter().any(|(site, _)| site.0 == phase),
            "{phase:?} declared no int8 order: nothing to check"
        );
    }
    let compared: BTreeSet<_> = rows
        .iter()
        .flat_map(|r| r.int8.iter().map(move |&s| (s, r.forward)))
        .collect();
    assert_eq!(
        compared, declared,
        "the int8 Linears tapped are not those the precision report counts"
    );
    let differ: Vec<&str> = rows
        .iter()
        .filter(|r| !r.int8.is_empty() && !r.emulated.bit_equal())
        .map(|r| r.line.as_str())
        .collect();
    assert!(
        differ.is_empty(),
        "{} of {} int8 Linears with a declared order are not bit-equal to the emulation on the \
         GPU's own inputs:\n{}",
        differ.len(),
        compared.len(),
        differ.join("\n")
    );
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached gemma-3-1b"]
fn every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_a_gemma3_run() {
    every_declared_int8_linear_is_bit_equal_along_a_run("gemma3-1b", "gpu");
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached gemma-3-1b"]
fn every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_a_gemma3_ub32_run() {
    every_declared_int8_linear_is_bit_equal_along_a_run("gemma3-1b", "gpu-ub32");
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached ERNIE 0.3B Q4"]
fn every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_an_ernie_run() {
    every_declared_int8_linear_is_bit_equal_along_a_run("ernie-0.3b-q4", "gpu");
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached ERNIE 0.3B Q4"]
fn every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_an_ernie_ub32_run() {
    every_declared_int8_linear_is_bit_equal_along_a_run("ernie-0.3b-q4", "gpu-ub32");
}
