//! The emulated CPU reference (`infr_cpu::CpuBackend::reference_emulating`) on synthetic models:
//! a table that rounds nothing is the reference bit for bit, at either graph shape, and each
//! rounding it can apply moves the output, so none of them is a no-op. The tests from
//! `production_int8_is_the_same_bits_at_every_thread_count_and_simd_tier` on cover
//! the CPU's own int8 path against the reference emulating it.

#[expect(
    dead_code,
    unused_imports,
    reason = "this program uses a part of the shared module"
)]
#[path = "support/forced.rs"]
mod forced;

use forced::{argmax, max_dev, synthetic_llama, synthetic_moe};
use infr_core::DType;
use infr_core::precision::{
    Int8Block, Int8Quant, Int8Variant, MinSum, Part, PrecisionReport, QRound, Round, ScaleType,
};
use infr_core::simd::SimdTier;
use infr_cpu::emulation::{ActEmu, AttnEmu, Emulation, LinearEmu, SumOrder};
use infr_cpu::linear_tap::{self, ActSim, TappedLinear, TappedRow};
use infr_llama::seam::{ForcedLogits, ForcedOn, GraphShape, PrefillHead};
use infr_llama::tolerance::score_row;
use infr_llama::{EngineConfig, SeamModel};
use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf};
use infr_testkit::{nan_max, nan_max64, nan_plants};
use std::collections::BTreeMap;
use std::sync::Arc;

const N_DECODE: usize = 6;

const PLAIN: Int8Quant = Int8Quant {
    block: Int8Block::B32,
    variant: Int8Variant::Plain,
    scale: ScaleType::F16,
    rounding: QRound::TiesEven,
};

fn open(tag: &str, m: &SyntheticModel) -> (TempGguf, SeamModel) {
    let file = TempGguf::write(tag, m);
    let model = SeamModel::load_with(file.path(), None, Arc::new(EngineConfig::default()))
        .expect("synthetic model load");
    (file, model)
}

fn prompt() -> Vec<u32> {
    (0..24).map(|i| (i * 7 + 3) % 64).collect()
}

/// The plain CPU reference's greedy run, `edit` applied to its configuration.
fn reference(model: &SeamModel, edit: fn(&mut EngineConfig)) -> ForcedLogits {
    model
        .forced_logits(
            ForcedOn::CpuReference,
            edit,
            &prompt(),
            N_DECODE,
            PrefillHead::All,
            None,
            |_, row| argmax(row),
        )
        .expect("cpu reference run")
}

/// `r`'s tokens through the reference emulating `e`, its graphs built to `shape`.
fn emulated(
    model: &SeamModel,
    e: Emulation,
    shape: GraphShape,
    edit: fn(&mut EngineConfig),
    r: &ForcedLogits,
) -> anyhow::Result<ForcedLogits> {
    let p = prompt().len();
    model.forced_logits_emulated(
        Arc::new(e),
        shape,
        edit,
        &r.seq[..p],
        N_DECODE,
        PrefillHead::All,
        r.routing.as_ref(),
        |s, _| r.seq[p + s],
    )
}

fn same_bits(a: &ForcedLogits, b: &ForcedLogits) -> bool {
    a.positions == b.positions
        && a.logits.len() == b.logits.len()
        && a.logits
            .iter()
            .zip(&b.logits)
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

/// A NaN logit is no distance from anything, so no bound holds it.
#[test]
fn a_nan_logit_makes_every_deviation_nan() {
    let (_f, model) = open("emu-nan", &synthetic_llama(Fill::Quant(DType::Q4K)));
    let clean = runs(&model, 0).reference;
    for logits in nan_plants(&clean.logits) {
        let mut bad = clean.clone();
        bad.logits = logits;
        assert!(max_dev(&clean, &bad).is_nan());
        assert!(max_dev(&bad, &clean).is_nan());
        assert!(largest_logit(&bad).is_nan());
    }
}

fn no_edit(_: &mut EngineConfig) {}

fn q4_0_kv(c: &mut EngineConfig) {
    c.kv.type_k = Some(DType::Q4_0);
    c.kv.type_v = Some(DType::Q4_0);
}

fn uniform_act(act: ActEmu) -> Emulation {
    Emulation::uniform(
        LinearEmu {
            act,
            weight: Round::None,
            min: MinSum::None,
        },
        Round::None,
    )
}

/// How many Linear ops a run executes, read off the activation tap.
fn linears(run: impl FnOnce() -> ForcedLogits) -> (usize, ForcedLogits) {
    linear_tap::start(&[0]);
    let out = run();
    (linear_tap::take().len(), out)
}

#[test]
fn a_table_that_rounds_nothing_is_the_reference_at_either_graph_shape() {
    let (_f, model) = open("emu-q8", &synthetic_llama(Fill::Quant(DType::Q8_0)));
    let (split_ops, r) = linears(|| reference(&model, no_edit));
    assert!(!r.shape.combined_gu, "the CPU reference fuses nothing");
    let f32s = || Emulation::uniform(LinearEmu::F32, Round::None).with_attention(AttnEmu::F32);
    let same = emulated(&model, f32s(), r.shape, no_edit, &r).unwrap();
    assert!(same_bits(&same, &r), "an all-f32 table moved the output");
    // The GPU's shape: Q, K and V, and gate and up, fused into one weight each.
    let fused = GraphShape {
        combined_gu: true,
        ..r.shape
    };
    let (fused_ops, out) = linears(|| emulated(&model, f32s(), fused, no_edit, &r).unwrap());
    assert!(
        fused_ops < split_ops,
        "the fused shape ran {fused_ops} Linears, the split one {split_ops}"
    );
    assert_eq!(out.shape, fused);
    assert!(same_bits(&out, &r), "fusing moved the output");
}

#[test]
fn every_rounding_moves_the_output() {
    let (_f, model) = open("emu-q8", &synthetic_llama(Fill::Quant(DType::Q8_0)));
    let r = reference(&model, no_edit);
    let run = |e: Emulation| emulated(&model, e, r.shape, no_edit, &r).unwrap();
    let plain = run(uniform_act(ActEmu::Int8(PLAIN)));
    assert!(!same_bits(&plain, &r), "int8 activations");
    let two = run(uniform_act(ActEmu::Int8(Int8Quant {
        variant: Int8Variant::TwoCode,
        ..PLAIN
    })));
    // The second code carries the first's rounding error: far closer to f32 than plain int8.
    let (d_two, d_plain) = (max_dev(&two, &r), max_dev(&plain, &r));
    assert!(
        d_two > 0.0 && d_two * 10.0 < d_plain,
        "two-code {d_two:e} against plain int8 {d_plain:e} from f32"
    );
    let f16 = run(uniform_act(ActEmu::Round(Round::F16)));
    assert!(!same_bits(&f16, &r), "f16 activations");
    let row_scaled = run(uniform_act(ActEmu::F16RowScaled));
    assert!(
        same_bits(&row_scaled, &f16),
        "a normal model's row-scaled f16 activations differ from plain f16"
    );
    let weights = run(Emulation::uniform(
        LinearEmu {
            act: ActEmu::None,
            weight: Round::Bf16,
            min: MinSum::None,
        },
        Round::None,
    ));
    assert!(!same_bits(&weights, &r), "bf16 weights");
}

#[test]
fn row_scaled_f16_emulates_a_loud_activation_model_finitely() {
    let mut spec = synthetic_llama(Fill::Quant(DType::Q8_0));
    let norm = spec
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.ffn_norm.weight")
        .expect("layer 0 ffn_norm");
    let n = norm.shape.iter().product();
    norm.fill = infr_testkit::gguf::Fill::Exact(vec![1.0e5; n]);
    let (_f, model) = open("emu-loud-f16", &spec);
    let r = reference(&model, no_edit);
    assert!(r.logits.iter().all(|v| v.is_finite()), "f32 reference");

    let plain = emulated(
        &model,
        uniform_act(ActEmu::Round(Round::F16)),
        r.shape,
        no_edit,
        &r,
    )
    .unwrap();
    assert!(
        plain.logits.iter().any(|v| !v.is_finite()),
        "plain f16 did not overflow on 1e5 activations"
    );

    let scaled = emulated(
        &model,
        uniform_act(ActEmu::F16RowScaled),
        r.shape,
        no_edit,
        &r,
    )
    .unwrap();
    assert!(
        scaled.logits.iter().all(|v| v.is_finite()),
        "row-scaled f16 produced non-finite logits"
    );
    let dev = max_dev(&scaled, &r);
    let scale = largest_logit(&r);
    assert!(
        dev < scale * 5.0e-2,
        "row-scaled f16 deviated {dev:e} on logits of {scale:e}"
    );

    // Round-trip `Act::F16RowScaled` through `PrecisionReport` serialization and `Emulation::from_report`.
    let tag = infr_core::precision::DispatchTag {
        phase: infr_core::precision::Phase::Prefill,
        role: infr_core::precision::OpRole::Linear,
        op: "Linear",
        graph: 1,
        index: 0,
        part: Part::Whole,
        prec: Some(infr_core::precision::Precision::Linear {
            act: infr_core::precision::Act::F16RowScaled,
            weight: infr_core::precision::Weight::f16_from(DType::Q8_0),
            acc: infr_core::precision::Acc::F32,
        }),
        rounds: None,
        kv: None,
        kernel: "native_gemm_warp_q8_0",
        router_row: false,
        order: None,
    };
    let report = PrecisionReport::from_tags([&tag], [], &[]);
    let json = serde_json::to_string(&report).expect("serialize precision report");
    let decoded: PrecisionReport =
        serde_json::from_str(&json).expect("deserialize precision report");
    assert_eq!(decoded, report);
    let from_report = Emulation::from_report(&decoded).expect("emulation from report");
    let from_orig = Emulation::from_report(&report).expect("emulation from original");
    assert_eq!(from_report.fingerprint(), from_orig.fingerprint());
    assert!(from_report.fingerprint().contains("F16RowScaled"));
}

/// A non-default summation order changes only the order of each emulated Linear's f32 sum: the
/// forward order is the default's bits, and every other order is another set of bits, close to
/// it, on quantized weights and on float ones (which the reference arm otherwise leaves to the
/// production dots).
#[test]
fn every_other_sum_order_moves_the_logits_a_few_ulps_and_the_forward_order_none() {
    for (tag, weights) in [
        ("emu-sum-q8", Fill::Quant(DType::Q8_0)),
        ("emu-sum-f32", Fill::Rand(0.05)),
    ] {
        let (_f, model) = open(tag, &synthetic_llama(weights));
        let r = reference(&model, no_edit);
        let table = || Emulation::uniform(LinearEmu::F32, Round::None).with_attention(AttnEmu::F32);
        let run = |e: Emulation| emulated(&model, e, r.shape, no_edit, &r).unwrap();
        let forward = run(table());
        assert!(
            same_bits(&run(table().with_sum_order(SumOrder::Forward)), &forward),
            "{tag}: naming the forward order moved the output"
        );
        let (scale, mut moved) = (largest_logit(&forward), 0);
        for order in SumOrder::ALL {
            if order == SumOrder::Forward {
                continue;
            }
            let other = run(table().with_sum_order(order));
            let dev = max_dev(&other, &forward);
            // An order may land on the forward order's bits on a small model; most do not.
            if !same_bits(&other, &forward) {
                moved += 1;
            }
            assert!(
                dev < scale * 1.0e-3,
                "{tag}: {order:?} is {dev:e} from forward on logits of {scale:e}"
            );
        }
        assert!(
            moved >= SumOrder::ALL.len() - 2,
            "{tag}: only {moved} of the other orders moved any logit's bits"
        );
    }
}

/// Q4_K weights' min term against GPU int8 activations: the stored block sum is the decoded
/// activations' sum, so it gives the same bits; a format with no minimum takes the same
/// declaration unchanged.
#[test]
fn a_min_term_from_the_stored_block_sum_is_the_decoded_one() {
    let (_f, model) = open("emu-q4k", &synthetic_llama(Fill::Quant(DType::Q4K)));
    let r = reference(&model, no_edit);
    let run = |model: &SeamModel, r: &ForcedLogits, min| {
        emulated(
            model,
            Emulation::uniform(
                LinearEmu {
                    act: ActEmu::Int8(PLAIN),
                    weight: Round::None,
                    min,
                },
                Round::None,
            ),
            r.shape,
            no_edit,
            r,
        )
        .unwrap()
    };
    let decoded = run(&model, &r, MinSum::None);
    let stored = run(&model, &r, MinSum::Stored);
    assert!(!same_bits(&decoded, &r), "int8 activations");
    assert!(
        same_bits(&stored, &decoded),
        "the stored block sum is not the decoded one"
    );
    // Q8_0 has no minimum: the same declaration leaves it alone.
    let (_q8f, q8) = open("emu-q8", &synthetic_llama(Fill::Quant(DType::Q8_0)));
    let r8 = reference(&q8, no_edit);
    assert!(same_bits(
        &run(&q8, &r8, MinSum::Stored),
        &run(&q8, &r8, MinSum::None)
    ));
}

#[test]
fn each_part_of_a_routed_expert_ffn_is_rounded() {
    let (_f, model) = open("emu-moe", &synthetic_moe());
    let r = reference(&model, no_edit);
    for part in [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown] {
        let e = Emulation::uniform_by_part(
            |p| LinearEmu {
                act: if p == part {
                    ActEmu::Round(Round::F16)
                } else {
                    ActEmu::None
                },
                weight: Round::None,
                min: MinSum::None,
            },
            Round::None,
        );
        let out = emulated(&model, e, r.shape, no_edit, &r).unwrap();
        assert!(!same_bits(&out, &r), "f16 {part:?} activations");
    }
}

#[test]
fn a_kv_store_rounds_its_source() {
    let (_f, model) = open("emu-q8", &synthetic_llama(Fill::Quant(DType::Q8_0)));
    let r = reference(&model, q4_0_kv);
    assert!(
        !same_bits(&r, &reference(&model, no_edit)),
        "the Q4_0 cache was not taken"
    );
    let run = |kv| {
        emulated(
            &model,
            Emulation::uniform(LinearEmu::F32, kv),
            r.shape,
            q4_0_kv,
            &r,
        )
        .unwrap()
    };
    assert!(same_bits(&run(Round::None), &r));
    assert!(!same_bits(&run(Round::F16), &r), "an f16 KV source");
}

#[test]
fn a_graph_the_table_does_not_file_is_refused() {
    let (_f, model) = open("emu-q8", &synthetic_llama(Fill::Quant(DType::Q8_0)));
    let r = reference(&model, no_edit);
    let empty = Emulation::from_report(&PrecisionReport::default()).unwrap();
    let err = emulated(&model, empty, r.shape, no_edit, &r).unwrap_err();
    assert!(
        format!("{err:#}").contains("filed no"),
        "refused for another reason: {err:#}"
    );
}

fn uniform_attention(a: AttnEmu) -> Emulation {
    Emulation::uniform(LinearEmu::F32, Round::None).with_attention(a)
}

/// Q, K and V rounded to f16: Q always moves the output; K and V only past an f16 cache, whose
/// values are f16 already.
#[test]
fn attention_rounds_q_k_and_v() {
    let (_f, model) = open("emu-q8", &synthetic_llama(Fill::Quant(DType::Q8_0)));
    let f16 = |q, k, v| AttnEmu {
        q,
        k,
        v,
        ..AttnEmu::F32
    };
    let (n, h) = (Round::None, Round::F16);
    for (name, edit, moves) in [
        ("Q", no_edit as fn(&mut EngineConfig), (true, false, false)),
        ("Q4_0 cache", q4_0_kv, (true, true, true)),
    ] {
        let r = reference(&model, edit);
        let run = |a| emulated(&model, uniform_attention(a), r.shape, edit, &r).unwrap();
        assert!(same_bits(&run(AttnEmu::F32), &r));
        for (what, a, moved) in [
            ("Q", f16(h, n, n), moves.0),
            ("K", f16(n, h, n), moves.1),
            ("V", f16(n, n, h), moves.2),
        ] {
            assert_eq!(!same_bits(&run(a), &r), moved, "{what} on the {name}");
        }
    }
}

/// The three-pass attention's f16 probabilities (its scores stay f32, so rounding them is the
/// flip) and the flash kernels' block width move the output; its scaled Q does not, at this
/// model's power-of-two score scale.
#[test]
fn attention_rounds_scores_probabilities_and_blocks() {
    let (_f, model) = open("emu-q8", &synthetic_llama(Fill::Quant(DType::Q8_0)));
    let r = reference(&model, no_edit);
    let run = |a| emulated(&model, uniform_attention(a), r.shape, no_edit, &r).unwrap();
    let q = AttnEmu {
        q: Round::F16,
        ..AttnEmu::F32
    };
    let split = AttnEmu {
        p: Round::F16,
        q_scaled: true,
        ..q
    };
    let flash = |tile| AttnEmu {
        p: Round::F16,
        kv_tile: tile,
        ..q
    };
    let base = run(split);
    assert!(!same_bits(&base, &run(q)), "the three-pass attention");
    for (name, flipped) in [
        (
            "scores",
            AttnEmu {
                s: Round::F16,
                ..split
            },
        ),
        (
            "probabilities",
            AttnEmu {
                p: Round::None,
                ..split
            },
        ),
    ] {
        assert!(!same_bits(&base, &run(flipped)), "{name}");
    }
    // The model's score scale is a power of two, so scaling Q is exact in f16 and moves
    // nothing; the unit tests of `infr_cpu::attn_emu` flip it at a scale that is not a power of 2.
    let unscaled = run(AttnEmu {
        q_scaled: false,
        ..split
    });
    assert!(
        same_bits(&base, &unscaled),
        "scaled Q at a power-of-two scale"
    );
    // The prompt is longer than the shorter block, so each block's own max rounds its P.
    const SHORT_TILE: usize = 8;
    const LONG_TILE: usize = 16;
    assert!(prompt().len() > LONG_TILE);
    let whole = run(flash(None));
    let short = run(flash(Some(SHORT_TILE)));
    let long = run(flash(Some(LONG_TILE)));
    assert!(!same_bits(&whole, &run(q)), "f16 probabilities");
    assert!(
        !same_bits(&short, &whole),
        "short blocks against the whole row"
    );
    assert!(!same_bits(&short, &long), "short blocks against long ones");
}

// ── the CPU's own int8 path against the reference emulating it ──────────────────────────────

/// A measured per-op figure: a production Linear's output is within this relative error of the
/// exact dot of its decoded weight with its decoded activation (3.3e-7 on SmolLM3-3B,
/// `docs/internals/cpu-activations.md`). The test
/// `production_int8_linears_are_within_the_per_op_figure_of_the_exact_dot` re-measures it on the
/// synthetic model.
const EPS_OP: f32 = 3.3e-7;

/// The least factor by which emulating the quantizer must cut the distance from production.
const MIN_RATIO: f32 = 100.0;

/// A stand-in for a `TABLE` row's logit-deviation bound built by the table's rule: the worst
/// legitimate value times 1.5 (`docs/testing/gpu-tolerance.md`, "The table"). The value scored is the
/// gate's own ([`score_row`]'s `logit_dev`, centred and relative to the reference row's range),
/// worst over the run's positions; the legitimate value here is the clean production's distance
/// from the f32 reference over this test's prompts, not a measurement over devices.
const GATE_MARGIN: f64 = 1.5;

/// Formats whose production Linears take the 256-element quantizer and whose whole-model
/// distance from the emulation stays at the per-op figure (the other formats tried did not on
/// every prompt: `docs/internals/cpu-activations.md`, "The emulated reference of production").
const NEAR_EXACT: [DType; 2] = [DType::Q4K, DType::Q6K];

const PROMPTS: u32 = 4;

fn prompt_at(i: u32) -> Vec<u32> {
    (0..24).map(|k| (k * 7 + 3 + i * 5) % 64).collect()
}

/// One prompt's runs on one model: the f32 reference, production and the emulated reference's
/// logits along the reference's own tokens.
struct Runs {
    reference: ForcedLogits,
    production: ForcedLogits,
    /// The Linears one forward pass runs, counted off the activation tap on the production run.
    linears: usize,
}

fn run_on(
    model: &SeamModel,
    on: ForcedOn,
    prompt: &[u32],
    seq: Option<&[u32]>,
    edit: impl FnOnce(&mut EngineConfig),
) -> ForcedLogits {
    model
        .forced_logits(
            on,
            edit,
            prompt,
            N_DECODE,
            PrefillHead::All,
            None,
            |s, row| seq.map_or_else(|| argmax(row), |q| q[prompt.len() + s]),
        )
        .expect("forced run")
}

fn runs(model: &SeamModel, i: u32) -> Runs {
    let prompt = prompt_at(i);
    let reference = run_on(model, ForcedOn::CpuReference, &prompt, None, no_edit);
    linear_tap::start(&[0]);
    let production = run_on(model, ForcedOn::Cpu, &prompt, Some(&reference.seq), no_edit);
    let taps = linear_tap::take().len();
    // One prefill graph and `N_DECODE` decode graphs.
    assert_eq!(taps % (1 + N_DECODE), 0, "{taps} Linears over a run");
    Runs {
        reference,
        production,
        linears: taps / (1 + N_DECODE),
    }
}

/// `r`'s tokens through the reference emulating `quantizer` for every Linear.
fn emulating(model: &SeamModel, i: u32, r: &Runs, quantizer: Emulation) -> ForcedLogits {
    let p = prompt_at(i).len();
    let seq = &r.reference.seq;
    model
        .forced_logits_emulated(
            Arc::new(quantizer),
            r.reference.shape,
            no_edit,
            &seq[..p],
            N_DECODE,
            PrefillHead::All,
            r.reference.routing.as_ref(),
            |s, _| seq[p + s],
        )
        .expect("emulated run")
}

/// The Linear quantizers a stand-in for a production with a bug in its activation quantizer
/// feeds, 256-element blocks first.
fn quantizers(q8: ActSim) -> Emulation {
    Emulation::uniform(
        LinearEmu {
            act: ActEmu::Candidate {
                q8,
                q8_32: ActSim::CPU_Q8_32,
            },
            weight: Round::None,
            min: MinSum::None,
        },
        Round::None,
    )
}

fn largest_logit(r: &ForcedLogits) -> f32 {
    r.logits.iter().fold(0.0, |m, v| nan_max(m, v.abs()))
}

/// The gate's logit deviation of `test` from `reference` (`score_row`), worst over the positions.
fn gate_dev(reference: &ForcedLogits, test: &ForcedLogits) -> f64 {
    assert_eq!(reference.positions, test.positions);
    let width = reference.logits.len() / reference.positions.len();
    reference
        .logits
        .chunks(width)
        .zip(test.logits.chunks(width))
        .map(|(r, t)| score_row(r, t).expect("a scorable row").logit_dev)
        .fold(0.0, nan_max64)
}

/// What the near-exact distance may be, in logits: [`EPS_OP`] (relative) for each of the Linears
/// one forward pass chains, in units of the largest logit. It assumes each Linear's error reaches
/// the logits at gain one; it does not cover a quantizer code that flips, which a different
/// order of a sum upstream can cause (`docs/internals/cpu-activations.md`).
fn emulated_bound(r: &Runs) -> f32 {
    EPS_OP * r.linears as f32 * largest_logit(&r.reference)
}

/// The CPU's int8 path is bit-deterministic over thread counts and SIMD tiers: the int8 dots sum
/// integers (exact in any order) and add one float epilogue per block, so no order of a sum
/// differs, which is what lets the emulated reference be compared with it at all. Every run
/// builds its own backend, and a construction applies the tier ceiling (`CpuBackend::new_with`),
/// which the test reads back. `SimdTierGuard` serializes this test against any concurrent test
/// in the binary that constructs a backend and restores the uncapped ceiling on drop.
#[test]
fn production_int8_is_the_same_bits_at_every_thread_count_and_simd_tier() {
    let _guard = infr_core::simd::SimdTierGuard::new();
    let (_f, model) = open("emu-det", &synthetic_llama(Fill::Quant(DType::Q4K)));
    let prompt = prompt_at(0);
    let reference = run_on(&model, ForcedOn::CpuReference, &prompt, None, no_edit);
    let seq = Some(&reference.seq[..]);
    let base = run_on(&model, ForcedOn::Cpu, &prompt, seq, no_edit);
    // A control that can fail: the reference's f32 activations move production's bits.
    assert!(
        !same_bits(&reference, &base),
        "int8 activations moved nothing"
    );
    for threads in [1, 2, 3, 7] {
        let run = run_on(&model, ForcedOn::Cpu, &prompt, seq, |c| {
            c.device.threads = Some(threads)
        });
        assert!(same_bits(&run, &base), "{threads} threads moved the output");
    }
    let tiers: Vec<SimdTier> = SimdTier::ALL
        .into_iter()
        .filter(|t| t.supported())
        .collect();
    println!("tiers compared: {tiers:?}");
    assert!(tiers.len() >= 2, "only {tiers:?} to compare");
    for &tier in &tiers {
        let run = run_on(&model, ForcedOn::Cpu, &prompt, seq, |c| {
            c.kernels.cpu.max_tier = Some(tier)
        });
        assert_eq!(
            infr_core::simd::active(),
            tier,
            "the ceiling was not applied"
        );
        assert!(same_bits(&run, &base), "tier {tier:?} moved the output");
    }
}

/// The L2 distance of `out` from the `exact` dots, relative to their L2 norm, and that norm:
/// the distance is NaN where an output is.
fn relative_error(out: &[f32], exact: &[f64]) -> (f64, f64) {
    assert_eq!(out.len(), exact.len(), "outputs for exact dots");
    let norm = exact.iter().map(|v| v * v).sum::<f64>().sqrt();
    let err = out
        .iter()
        .zip(exact)
        .map(|(&o, &e)| (f64::from(o) - e).powi(2))
        .sum::<f64>()
        .sqrt();
    // A row of zeros has a zero exact dot, which only a zero output matches, and 0/0 is no
    // figure.
    (if err == 0.0 { 0.0 } else { err / norm }, norm)
}

/// What the per-op check reads off `tapped`: the worst [`relative_error`] of any row against
/// its `exact_q256` dots (NaN where an output is), the rows, and per op the rows with a value in
/// them.
fn per_op_errors(tapped: &[TappedLinear]) -> (f64, usize, BTreeMap<usize, usize>) {
    let (mut worst, mut rows, mut valued) = (0f64, 0, BTreeMap::new());
    for t in tapped {
        let in_op = valued.entry(t.op_idx).or_insert(0usize);
        for row in &t.rows {
            let (relative, norm) = relative_error(&row.out, &row.exact_q256);
            *in_op += usize::from(norm != 0.0);
            worst = nan_max64(worst, relative);
            rows += 1;
        }
    }
    (worst, rows, valued)
}

#[test]
fn a_nan_row_makes_the_worst_per_op_error_nan() {
    let exact = [1.0f64, -2.0, 3.0];
    let clean = [1.0f32, -2.0, 3.0].repeat(4);
    // Two ops of two rows each.
    let tapped = |out: &[f32]| -> Vec<TappedLinear> {
        out.chunks(2 * exact.len())
            .enumerate()
            .map(|(op_idx, op)| TappedLinear {
                op_idx,
                dtype: DType::Q4K,
                m: 2,
                in_f: exact.len(),
                out_f: exact.len(),
                rows: op
                    .chunks(exact.len())
                    .enumerate()
                    .map(|(row, out)| TappedRow {
                        row,
                        x: Vec::new(),
                        out: out.to_vec(),
                        exact: exact.to_vec(),
                        exact_q256: exact.to_vec(),
                        exact_q32: exact.to_vec(),
                    })
                    .collect(),
            })
            .collect()
    };
    let both = BTreeMap::from([(0, 2), (1, 2)]);
    assert_eq!(per_op_errors(&tapped(&clean)), (0.0, 4, both));
    for out in nan_plants(&clean) {
        assert!(per_op_errors(&tapped(&out)).0.is_nan(), "{out:?}");
    }
}

/// What [`emulated_bound`] rests on, op by op and on every format the production CPU feeds the
/// 256-element quantizer: each production Linear's output is within [`EPS_OP`] (relative to its
/// norm) of the exact f64 dot of its decoded weight with the production quantizer's round trip
/// of the same row, the very value the emulated reference computes in f32.
#[test]
fn production_int8_linears_are_within_the_per_op_figure_of_the_exact_dot() {
    for dt in [DType::Q4K, DType::Q6K, DType::Q8_0, DType::Q5K, DType::Q3K] {
        let (_f, model) = open("emu-op", &synthetic_llama(Fill::Quant(dt)));
        let prompt = prompt_at(0);
        let reference = run_on(&model, ForcedOn::CpuReference, &prompt, None, no_edit);
        linear_tap::start(&[0, 5, 23]);
        run_on(
            &model,
            ForcedOn::Cpu,
            &prompt,
            Some(&reference.seq),
            no_edit,
        );
        let tapped = linear_tap::take();
        for t in &tapped {
            assert_eq!(t.dtype, dt, "op {}", t.op_idx);
        }
        // The rows with a value in them, per Linear: each needs one to be checked at all.
        let (worst, rows, valued) = per_op_errors(&tapped);
        println!("{dt:?}: {rows} rows, worst per-op relative error {worst:.3e}");
        assert!(!valued.is_empty(), "{dt:?}: the tap saw no Linear");
        let unchecked: Vec<usize> = valued
            .iter()
            .filter(|&(_, &n)| n == 0)
            .map(|(&op, _)| op)
            .collect();
        assert!(
            unchecked.is_empty(),
            "{dt:?}: no tapped row of ops {unchecked:?} has a value in it"
        );
        assert!(
            worst <= f64::from(EPS_OP),
            "{dt:?}: {worst:e} over {EPS_OP:e}"
        );
    }
}

/// Production's logits are as far from the f32 reference as its quantizer puts them, and the
/// reference emulating that quantizer closes the distance by orders of magnitude, to within the
/// per-op figure times the Linears of a forward pass. The figures print with `--no-capture`.
#[test]
fn emulating_the_cpu_quantizer_cuts_the_distance_from_production_by_orders_of_magnitude() {
    for dt in NEAR_EXACT {
        let (_f, model) = open("emu-int8", &synthetic_llama(Fill::Quant(dt)));
        for i in 0..PROMPTS {
            let r = runs(&model, i);
            let emu = emulating(&model, i, &r, Emulation::cpu_production_int8());
            let (from_f32, from_emu) = (
                max_dev(&r.production, &r.reference),
                max_dev(&r.production, &emu),
            );
            let bound = emulated_bound(&r);
            println!(
                "{dt:?} prompt {i}: production from f32 {from_f32:.3e}, from emulated {from_emu:.3e} \
                 (x{:.0}), bound {bound:.3e}, {} Linears a pass, largest logit {:.3e}",
                from_f32 / from_emu,
                r.linears,
                largest_logit(&r.reference)
            );
            assert!(
                from_emu <= bound,
                "{dt:?} prompt {i}: {from_emu:e} over {bound:e}"
            );
            assert!(
                from_emu > 0.0,
                "{dt:?} prompt {i}: the emulation is production's bits"
            );
            assert!(
                from_f32 >= MIN_RATIO * from_emu,
                "{dt:?} prompt {i}: {from_f32:e} from f32 against {from_emu:e} from the emulation"
            );
        }
    }
}

/// A production whose activation quantizer is not the one declared, which the emulated check
/// refuses by a wide margin. Production's own code cannot be altered from here, so the proxy for
/// a production bug is the reference mode run through a different quantizer: a smaller code range
/// (125 and 100 where production's is [`ActSim::CPU_Q8`]'s) and blocks of 128 and 64 in place of
/// production's. The synthetic model amplifies any change of the quantizer, so where such a run
/// lands against the f32 reference, above or below the clean production's, is by chance; the
/// distance from it is reported beside the stand-in for the table's bound ([`GATE_MARGIN`]);
/// the emulated check is asserted for every plant, and that at least one plant is inside the
/// stand-in, so that "a bug the f32 bound misses" is checked and not claimed. The emulated
/// distance is in absolute logits and the f32 one is the gate's relative metric, so the two
/// figures are not comparable.
#[test]
fn a_planted_quantizer_bug_fails_the_emulated_check() {
    let (_f, model) = open("emu-bug", &synthetic_llama(Fill::Quant(DType::Q4K)));
    let all: Vec<(Runs, ForcedLogits)> = (0..PROMPTS)
        .map(|i| {
            let r = runs(&model, i);
            let emu = emulating(&model, i, &r, Emulation::cpu_production_int8());
            (r, emu)
        })
        .collect();
    let f32_bound = GATE_MARGIN
        * all
            .iter()
            .map(|(r, _)| gate_dev(&r.reference, &r.production))
            .fold(0.0, nan_max64);
    let emulated_bound = all
        .iter()
        .map(|(r, _)| emulated_bound(r))
        .fold(0.0, nan_max);
    let clean = all
        .iter()
        .map(|(r, e)| max_dev(&r.production, e))
        .fold(0.0, nan_max);
    assert!(
        clean <= emulated_bound,
        "clean production: {clean:e} over {emulated_bound:e}"
    );
    let q8 = ActSim::CPU_Q8;
    let mut inside = 0;
    for (what, q8) in [
        ("code range 125", ActSim { qmax: 125, ..q8 }),
        ("code range 100", ActSim { qmax: 100, ..q8 }),
        ("block 128", ActSim { block: 128, ..q8 }),
        ("block 64", ActSim { block: 64, ..q8 }),
    ] {
        let mut from_f32 = 0f64;
        let mut from_emu = 0f32;
        for (i, (r, emu)) in all.iter().enumerate() {
            let bug = emulating(&model, i as u32, r, quantizers(q8));
            from_f32 = nan_max64(from_f32, gate_dev(&r.reference, &bug));
            from_emu = nan_max(from_emu, max_dev(&bug, emu));
        }
        inside += usize::from(from_f32 <= f32_bound);
        println!(
            "{what}: gate logit deviation from f32 {from_f32:.3e} (stand-in bound {f32_bound:.3e}, \
             {}), from emulated {from_emu:.3e} (bound {emulated_bound:.3e}, clean {clean:.3e})",
            if from_f32 <= f32_bound {
                "inside"
            } else {
                "over"
            }
        );
        assert!(
            from_emu > emulated_bound * MIN_RATIO,
            "{what}: the emulated check passes it ({from_emu:e} against {emulated_bound:e})"
        );
    }
    assert!(
        inside > 0,
        "every plant is over the f32 stand-in ({f32_bound:e}): none is a bug it misses"
    );
}

/// Measurement, not a check: per format, how many activation elements entering a Linear differ
/// between production and the emulated reference, and how many of those land on another
/// quantizer code (the round trip through [`ActSim::CPU_Q8`] differs by over half a step), over
/// the same rows both runs tap; the first such element is reported as a tap number (the position
/// in the run's taps) and the op's index in its graph. Run with
/// `cargo nextest run -p infr-llama --test cpu_emulation --run-ignored all --no-capture -E 'test(counts_of_activation_codes)'`.
#[test]
#[ignore = "measurement: prints counts"]
fn counts_of_activation_codes_that_differ_between_production_and_the_emulation() {
    let rows: Vec<usize> = (0..24).collect();
    for dt in [
        DType::Q4K,
        DType::Q6K,
        DType::Q8_0,
        DType::Q5K,
        DType::Q3K,
        DType::Q2K,
    ] {
        let (_f, model) = open("emu-count", &synthetic_llama(Fill::Quant(dt)));
        for i in 0..PROMPTS {
            let r = runs(&model, i);
            linear_tap::start(&rows);
            run_on(
                &model,
                ForcedOn::Cpu,
                &prompt_at(i),
                Some(&r.reference.seq),
                no_edit,
            );
            let prod = linear_tap::take();
            linear_tap::start(&rows);
            let emu = emulating(&model, i, &r, Emulation::cpu_production_int8());
            let emu_taps = linear_tap::take();
            assert_eq!(prod.len(), emu_taps.len());
            let (mut elems, mut differ, mut codes, mut first_op) = (0usize, 0usize, 0usize, None);
            for (tap, (p, e)) in prod.iter().zip(&emu_taps).enumerate() {
                assert_eq!(
                    (p.op_idx, p.dtype, p.rows.len()),
                    (e.op_idx, e.dtype, e.rows.len()),
                    "tap {tap}: the runs' ops are not the same"
                );
                for (pr, er) in p.rows.iter().zip(&e.rows) {
                    assert_eq!(pr.x.len(), er.x.len(), "tap {tap}");
                    let (qp, qe) = (
                        ActSim::CPU_Q8.round_trip(&pr.x),
                        ActSim::CPU_Q8.round_trip(&er.x),
                    );
                    for (b, blk) in pr.x.chunks(256).enumerate() {
                        // A code differs when the decoded values are more than half a step
                        // apart: a scale one ulp off moves every decoded value by an ulp.
                        let step = blk.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                        for (k, &v) in blk.iter().enumerate() {
                            let at = b * 256 + k;
                            elems += 1;
                            differ += usize::from(v != er.x[at]);
                            let flipped = (qp[at] - qe[at]).abs() > step / 2.0;
                            codes += usize::from(flipped);
                            if flipped && first_op.is_none() {
                                first_op = Some((tap, p.op_idx));
                            }
                        }
                    }
                }
            }
            println!(
                "{dt:?} prompt {i}: {elems} activation elements, {differ} differ, {codes} on another \
                 code (first at (tap, op_idx) {first_op:?}); production from emulated {:.3e}",
                max_dev(&r.production, &emu)
            );
        }
    }
}
