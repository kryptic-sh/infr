//! The op tap along a real run: the Vulkan backend captures what each op's kernels
//! read and wrote (`infr_vulkan::op_tap`), the same op runs on the emulated CPU reference of that
//! run on the GPU's own inputs, and on the plain f32 reference, and the three outputs are
//! compared, so that no error carries from one op into the next. See
//! `docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The op tap".
//!
//! Run: `INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --test gpu_op_tap
//! --run-ignored all --test-threads 1 --no-capture`

#![cfg(not(target_os = "macos"))]

#[expect(
    dead_code,
    unused_imports,
    reason = "this program uses a part of the shared module"
)]
#[path = "support/forced.rs"]
mod forced;

#[path = "support/op_tap.rs"]
mod op_tap;

use infr_core::graph::{Graph, Op};
use infr_core::precision::Phase;
use infr_core::{Backend as _, DType, TensorDesc};
use infr_llama::seam::{ForcedLogits, ForcedOn, PrefillHead};
use infr_llama::tolerance::gate;
use infr_vulkan::op_tap::{Tapped, TappedUnit};
use std::collections::BTreeSet;
use std::sync::Arc;

/// How many ops the ranked table lists.
const RANKED: usize = 20;

/// The claim of this file, held along a run of the cached model `key`: the prefill of the
/// gate's first prompt and the decode steps after it, in the gate configuration `config`. Each op
/// family in `families` has to be among the ops compared in both phases.
fn every_declared_int8_linear_is_bit_equal_along_a_run(key: &str, config: &str, families: &[&str]) {
    let Some(case) = forced::open_or_skip(key) else {
        return;
    };
    let model = &case.model;
    // Asked of a backend on the run's own configuration, before the long run. A device that
    // declares orders and lost one in a report still fails below.
    let mut run_config = (**model.engine_config()).clone();
    forced::gpu_config_edit(config)(&mut run_config);
    let vk = infr_vulkan::VulkanBackend::new_with(Arc::new(run_config)).expect("vulkan");
    if !vk.declares_int8_order() {
        infr_testkit::note_skip(&format_args!(
            "{key} on {config}: no int8 sum order is declared for {}, so there is nothing to \
             compare",
            vk.capabilities().name
        ));
        return;
    }
    drop(vk);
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
    op_tap::assert_captures_chain(&tapped);

    let run = op_tap::Run::new(report);
    let rows = op_tap::compare(&tapped, &run, tapped_run.shape);
    op_tap::print(&rows, RANKED);
    for phase in op_tap::FORCED_PHASES {
        for &family in families {
            assert!(
                rows.iter().any(|r| r.phase == phase && r.family == family),
                "{phase:?} compared no {family} op"
            );
        }
    }

    let (declared, undeclared) = run.int8_sites();
    println!(
        "int8 Linears over every forward: {} with a declared order, {} without",
        declared.len(),
        undeclared.len()
    );
    let (open, other): (Vec<_>, Vec<_>) = undeclared
        .into_iter()
        .partition(|&(site, forward)| run.is_open_gemm(site, forward));
    println!("int8 GEMMs with no declared order, not compared: {open:?}");
    assert!(
        other.is_empty(),
        "int8 Linears with no declared order: {other:?}"
    );
    for phase in op_tap::FORCED_PHASES {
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
    every_declared_int8_linear_is_bit_equal_along_a_run("gemma3-1b", "gpu", &[]);
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached gemma-3-1b"]
fn every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_a_gemma3_ub32_run() {
    every_declared_int8_linear_is_bit_equal_along_a_run("gemma3-1b", "gpu-ub32", &[]);
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached ERNIE 0.3B Q4"]
fn every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_an_ernie_run() {
    every_declared_int8_linear_is_bit_equal_along_a_run("ernie-0.3b-q4", "gpu", &[]);
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached ERNIE 0.3B Q4"]
fn every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_an_ernie_ub32_run() {
    every_declared_int8_linear_is_bit_equal_along_a_run("ernie-0.3b-q4", "gpu-ub32", &[]);
}

/// The op families of a Ternary-Bonsai-2 graph: a comparison that misses one in a phase has not
/// compared what the cell is for.
const BONSAI2_FAMILIES: &[&str] = &[
    "Hadamard",
    "DeltaNet",
    "convolution",
    "Linear",
    "attention",
    "norm",
    "activation",
    "RoPE",
    "embedding",
];

#[test]
#[ignore = "requires a Vulkan GPU and the cached Ternary-Bonsai-2 2B Q2_0"]
fn every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_a_bonsai2_run() {
    every_declared_int8_linear_is_bit_equal_along_a_run("bonsai2-2b", "gpu", BONSAI2_FAMILIES);
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached Ternary-Bonsai-2 2B PQ2_0"]
fn every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_a_bonsai2_pq2_0_run()
{
    every_declared_int8_linear_is_bit_equal_along_a_run(
        "bonsai2-2b-pq2_0",
        "gpu",
        BONSAI2_FAMILIES,
    );
}

/// Forward `forward` of `phase` over a graph of one convolution per `(before, after)` pair of
/// `states`, each with a state of its own captured as that pair. The graph declares `unused`
/// tensors first, so that graphs can number the same state apart.
fn state_units(phase: Phase, forward: u32, unused: usize, states: &[(u8, u8)]) -> Vec<TappedUnit> {
    let mut g = Graph::new();
    let mut f32s = || g.input(TensorDesc::new(vec![1], DType::F32));
    for _ in 0..unused {
        f32s();
    }
    let ids: Vec<_> = states
        .iter()
        .map(|_| [f32s(), f32s(), f32s(), f32s()])
        .collect();
    for &[x, weight, state, dst] in &ids {
        g.push(Op::Conv1dSilu {
            x,
            weight,
            bias: None,
            state,
            dst,
            rows: 1,
            channels: 1,
            kernel: 2,
        });
    }
    let graph = Arc::new(g);
    ids.iter()
        .zip(states)
        .enumerate()
        .map(|(op, (&[_, _, state, _], &(before, after)))| TappedUnit {
            phase,
            forward,
            live_pos: None,
            graph: graph.clone(),
            ops: vec![op],
            inputs: vec![(state, Arc::new(vec![before]))],
            outputs: vec![(state, Arc::new(vec![after]))],
        })
        .collect()
}

fn run_of(forwards: impl IntoIterator<Item = Vec<TappedUnit>>) -> Tapped {
    Tapped {
        units: forwards.into_iter().flatten().collect(),
        ..Tapped::default()
    }
}

/// The decode forwards of one convolution, numbered from 0, each captured as its pair.
fn state_forwards(states: &[(u8, u8)]) -> Tapped {
    run_of(
        states
            .iter()
            .zip(0..)
            .map(|(&pair, forward)| state_units(Phase::Decode, forward, 0, &[pair])),
    )
}

/// A prefill forward and two decode forwards of two convolutions, the prefill's graph numbering
/// its states apart from the decode's, whose first step reads `first`.
fn prefill_then_decode(first: [u8; 2]) -> Tapped {
    run_of([
        state_units(Phase::Prefill, 0, 1, &[(0, 1), (0, 2)]),
        state_units(Phase::Decode, 0, 0, &[(first[0], 3), (first[1], 4)]),
        state_units(Phase::Decode, 1, 0, &[(3, 5), (4, 6)]),
    ])
}

#[test]
fn two_states_handed_from_the_prefill_to_decode_are_accepted() {
    op_tap::assert_captures_chain(&prefill_then_decode([1, 2]));
}

#[test]
#[should_panic(expected = "other than the forward before left it")]
fn two_states_swapped_between_their_ops_are_refused() {
    op_tap::assert_captures_chain(&prefill_then_decode([2, 1]));
}

#[test]
fn states_handed_from_forward_to_forward_are_accepted() {
    op_tap::assert_captures_chain(&state_forwards(&[(0, 1), (1, 2)]));
}

#[test]
#[should_panic(expected = "other than the forward before left it")]
fn a_stale_state_is_refused() {
    op_tap::assert_captures_chain(&state_forwards(&[(0, 1), (1, 2), (1, 3)]));
}

#[test]
#[should_panic(expected = "first state read is not zeros")]
fn a_first_state_that_is_not_zeros_is_refused() {
    op_tap::assert_captures_chain(&state_forwards(&[(1, 2)]));
}

#[test]
#[should_panic(expected = "left its state unchanged")]
fn a_state_captured_alike_before_and_after_its_op_is_refused() {
    op_tap::assert_captures_chain(&state_forwards(&[(0, 0)]));
}

#[test]
#[should_panic(expected = "read other than the unit before left it")]
fn a_tensor_read_other_than_it_was_left_is_refused() {
    let mut tapped = state_forwards(&[(0, 1)]);
    let mut reader = tapped.units[0].clone();
    reader.ops = Vec::new();
    reader.inputs.clone_from(&reader.outputs);
    reader.inputs[0].1 = Arc::new(vec![2]);
    tapped.units.push(reader);
    op_tap::assert_captures_chain(&tapped);
}

/// A compared unit of kind `kind` with `emulated` as its figures against the emulation.
fn row(kind: &str, emulated: op_tap::Diff, f32_here: bool) -> op_tap::Row {
    op_tap::Row {
        phase: Phase::Prefill,
        forward: 0,
        int8: Vec::new(),
        kind: kind.to_string(),
        family: "norm",
        emulated,
        plain: op_tap::Diff::default(),
        state: None,
        f32_here,
        line: String::new(),
        outputs: Vec::new(),
    }
}

#[test]
fn tables_mark_an_emulation_equal_to_f32_and_rank_by_the_block_asked_for() {
    // The whole tensor's worst block and row 0's rank the two kinds the other way round.
    let diff = |block, row0| op_tap::Diff {
        block,
        first: [Some((0.0, row0)), None],
        ..Default::default()
    };
    let rows = [
        row("all", diff(3.0, 1.0), true),
        row("some", diff(2.0, 2.0), true),
        row("some", diff(1.0, 1.0), false),
        row("none", diff(1.0, 3.0), false),
    ];
    let rows: Vec<&op_tap::Row> = rows.iter().collect();
    let mut tables = op_tap::worst_by(&rows, |r| &r.kind, false);
    let names = |t: &[(String, op_tap::Diff, op_tap::Diff)]| {
        t.iter().map(|(n, ..)| n.clone()).collect::<Vec<_>>()
    };
    let all = "all (emulation = f32 here)";
    let some = "some (in part emulation = f32 here)";
    assert_eq!(names(&tables), [all, some, "none"]);
    op_tap::rank_by_row(&mut tables, 0);
    assert_eq!(names(&tables), ["none", some, all]);
}

#[test]
fn a_nan_block_is_printed_with_its_row() {
    let nan = op_tap::Diff {
        block: f64::NAN,
        block_row: 3,
        ..Default::default()
    };
    assert!(nan.figures().ends_with(" in row 3"), "{}", nan.figures());
}
