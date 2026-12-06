//! The emulated CPU reference (`infr_cpu::CpuBackend::reference_emulating`) on synthetic models:
//! a table that rounds nothing is the reference bit for bit, at either graph shape, and each
//! rounding it can apply moves the output, so none of them is a no-op.

#[allow(dead_code, unused_imports)]
#[path = "support/forced.rs"]
mod forced;

use forced::{argmax, synthetic_llama, synthetic_moe};
use infr_core::precision::{
    Int8Block, Int8Quant, Int8Variant, MinSum, Part, PrecisionReport, QRound, Round, ScaleType,
};
use infr_core::DType;
use infr_cpu::emulation::{ActEmu, AttnEmu, Emulation, LinearEmu};
use infr_cpu::linear_tap;
use infr_llama::seam::{ForcedLogits, ForcedOn, GraphShape, PrefillHead};
use infr_llama::{EngineConfig, SeamModel};
use infr_testkit::gguf::{Fill, SyntheticModel, TempGguf};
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

/// The largest logit difference between two runs of the same positions.
fn max_dev(a: &ForcedLogits, b: &ForcedLogits) -> f32 {
    assert_eq!(a.positions, b.positions);
    a.logits
        .iter()
        .zip(&b.logits)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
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

/// Q4_K weights' min term against GPU int8 activations: read from the stored block sum it
/// differs from the decoded sum; a format with no minimum takes the same declaration unchanged.
#[test]
fn a_min_term_from_the_stored_block_sum_moves_the_output() {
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
        !same_bits(&stored, &decoded),
        "the stored block sum moved nothing"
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

/// Each of the three-pass attention's roundings, and the flash kernels' block width, moves the
/// output.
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
        s: Round::F16,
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
                s: Round::None,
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
