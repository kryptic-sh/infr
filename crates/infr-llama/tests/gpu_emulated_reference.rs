//! The emulated CPU reference of a real GPU run (plan 23 S3b), on Qwen3-0.6B: built from the
//! run's precision report and graph shape, it runs the run's tokens through the GPU's graphs; a
//! flipped descriptor moves its output; a report missing an op the graphs hold is refused; and a
//! run whose short last 32-row prefill chunk ran other kernels than the chunks before it is
//! emulated chunk by chunk.
//!
//! Attention (plan 23 S3c2) is held to the same checks on Qwen3-0.6B's flash prefill and
//! gemma-3-1b's three-pass one: the report declares the kernel's roundings, and a flipped one
//! moves the emulated output. Both kernels are cooperative-matrix ones, and their runs pad the
//! KV caches so the prefill can take them.
//!
//! The decode report of ERNIE-4.5-0.3B Q4_K_M files the int8 GEMVs' orders (plan 41 S0b).
//!
//! Run: `INFR_DEV=Vulkan0 cargo test -p infr-llama --test gpu_emulated_reference -- --ignored`

#[allow(dead_code, unused_imports)]
#[path = "support/forced.rs"]
mod forced;

use infr_core::precision::{
    Act, KvRead, OpEntry, OpRole, Phase, Precision, PrecisionReport, Round,
};
use infr_cpu::emulation::Emulation;
use infr_llama::seam::{ForcedLogits, ForcedOn, PrefillHead};
use infr_llama::{EngineConfig, SeamModel};
use std::sync::Arc;

const N_DECODE: usize = 4;

/// A greedy GPU run of `prompt`, `edit` applied to the configuration.
fn gpu_run(
    model: &SeamModel,
    edit: impl FnOnce(&mut EngineConfig),
    prompt: &[u32],
) -> ForcedLogits {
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
    report: &PrecisionReport,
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

/// `op` without the summing order its kernels declared: an order belongs to their int8
/// arithmetic, and the emulation refuses one beside other activations.
fn drop_order(op: &mut OpEntry) {
    op.orders.clear();
}

/// `op`'s Linear activations flipped between f32 and f16, wherever it declares them. Its order
/// is to be dropped first ([`drop_order`]).
fn flip_act(op: &mut OpEntry) {
    for (_, precision, _) in &mut op.math {
        if let Precision::Linear { act, .. } = precision {
            *act = if *act == Act::F16 { Act::F32 } else { Act::F16 };
        }
    }
}

/// The first decode-phase dense Linear in `report`: `(graph, index)`.
fn a_decode_linear(report: &PrecisionReport) -> (u64, u32) {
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
    let report = g
        .precision
        .clone()
        .expect("a Vulkan run reports its precision");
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
    // An op kept forward by forward is emulated from its per-forward entries, so those flip too.
    // Held against the same report without the op's order, so that the flip alone differs.
    let edit_op = |report: &PrecisionReport, edit: fn(&mut OpEntry)| {
        let mut out = report.clone();
        edit(out.decode.ops.get_mut(&(graph, index)).unwrap());
        out.decode
            .forwards
            .range_mut((graph, index, 0)..=(graph, index, u32::MAX))
            .for_each(|(_, op)| edit(op));
        out
    };
    let unordered = edit_op(&report, drop_order);
    let base = emulated(model, &unordered, &g).unwrap_or_else(|e| panic!("{e:#}"));
    let flipped = edit_op(&unordered, flip_act);
    let f = emulated(model, &flipped, &g).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(
        max_dev(&f, &base) > 0.0,
        "decode op {index}'s flip moved nothing"
    );

    // A report missing that op is refused when the graph holding it runs.
    let mut missing = report.clone();
    missing.decode.ops.remove(&(graph, index));
    missing
        .decode
        .forwards
        .retain(|&(g, i, _), _| (g, i) != (graph, index));
    let err = emulated(model, &missing, &g).expect_err("a report missing an op");
    assert!(format!("{err:#}").contains("filed no"), "{err:#}");

    // The 32-row prefill's short last chunk runs other kernels for the same ops: the report
    // keeps those ops forward by forward, and the emulation runs each chunk with its own.
    let ub32 = gpu_run(model, forced::gpu_config_edit("gpu-ub32"), prompt);
    let ub32_report = ub32.precision.as_ref().unwrap();
    assert!(
        ub32_report.conflicts().next().is_none(),
        "{:?}",
        ub32_report.conflicts().collect::<Vec<_>>()
    );
    assert!(!ub32_report.prefill.forwards.is_empty(), "{ub32_report}");
    let e = emulated(model, ub32_report, &ub32).unwrap_or_else(|e| panic!("{e:#}"));
    eprintln!(
        "ub32 emulated vs GPU: max {:e}, rms {:e}",
        max_dev(&e, &ub32),
        rms_dev(&e, &ub32)
    );
    // The emulation reads each chunk's own entry: flipping a Linear's activations in the last
    // chunk's entry alone moves the output.
    let (&tail, _) = ub32_report
        .prefill
        .forwards
        .iter()
        .filter(|(_, op)| op.role == OpRole::Linear && op.name == "Linear")
        .max_by_key(|(&(_, _, forward), _)| forward)
        .expect("a Linear kept forward by forward");
    let mut unordered = ub32_report.clone();
    drop_order(unordered.prefill.forwards.get_mut(&tail).unwrap());
    let base = emulated(model, &unordered, &ub32).unwrap_or_else(|e| panic!("{e:#}"));
    let mut flipped = unordered.clone();
    flip_act(flipped.prefill.forwards.get_mut(&tail).unwrap());
    let f = emulated(model, &flipped, &ub32).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(
        max_dev(&f, &base) > 0.0,
        "prefill op {} forward {}'s flip moved nothing",
        tail.1,
        tail.2
    );
}

/// Every attention op's precision in `report`, `edit`ed.
fn edit_attention(report: &PrecisionReport, edit: impl Fn(&mut Precision)) -> PrecisionReport {
    let mut out = report.clone();
    for phase in [&mut out.prefill, &mut out.decode] {
        for op in phase
            .ops
            .values_mut()
            .filter(|o| o.role == OpRole::Attention)
        {
            op.math.iter_mut().for_each(|(_, p, _)| edit(p));
        }
    }
    out
}

/// The attention declarations of `phase` in `report`, distinct.
fn attention_of(report: &PrecisionReport, phase: Phase) -> Vec<Precision> {
    let mut v: Vec<Precision> = report
        .phase(phase)
        .ops
        .values()
        .filter(|o| o.role == OpRole::Attention)
        .flat_map(|o| o.math.iter().map(|&(_, p, _)| p))
        .collect();
    v.sort();
    v.dedup();
    v
}

/// The GPU's attention, emulated from its report on the case `key` over its longest prompt, on
/// the shipped configuration and on the float one (whose f16-operand Linears leave the least
/// else between the emulation and the GPU), each with [`pad_kv_rows`]: its kernel's declared
/// roundings (`want` says which), what each costs, and a flip of each moving the output.
fn emulated_attention(key: &str, want: impl Fn(&Precision) -> bool) {
    for config in ["gpu", "gpu-float"] {
        emulated_attention_on(key, config, &want);
    }
}

/// Every KV cache padded to the attention tile, whatever its context: `attn_flash.min_kv_deep`
/// (the context from which Vulkan pads its cache rows) pinned to 0. A forced run's session holds
/// its prompt and decode steps and no more, and the coopmat prefill kernels read whole key tiles
/// past the last row, so an unpadded cache sends the prefill to the f32 kernels instead. The pin
/// is also the depth floor of the flash tier's small-chunk rule, so a prefill chunk under 64
/// rows (a short tail of a prompt split into an integrated GPU's smaller chunks) may take the
/// coopmat flash kernels at any depth: only at head dim 128, which excludes gemma-3, and only
/// where it clears `attn_flash.min_rows` and `attn_flash.min_head_rows`. One-row decode steps
/// stay below `attn_flash.min_rows` and run as unpinned. The non-coopmat flash tier shares the
/// rule but runs only where [`emulated_attention_on`] skips.
fn pad_kv_rows(c: &mut EngineConfig) {
    c.kernels.vulkan.tune.pin("attn_flash.min_kv_deep", "0");
}

fn emulated_attention_on(key: &str, config: &str, want: &impl Fn(&Precision) -> bool) {
    let Some(case) = forced::open_or_skip(key) else {
        return;
    };
    let model = &case.model;
    let prompt = case.prompts.last().unwrap();
    let config_edit = forced::gpu_config_edit(config);
    let g = gpu_run(
        model,
        |c| {
            config_edit(c);
            pad_kv_rows(c);
        },
        prompt,
    );
    // Both kernels under test are cooperative-matrix SPIR-V, which a device without the f16 tile
    // never dispatches.
    if !g.f16_coopmat {
        eprintln!(
            "skip: {key} on {config}: the device has no f16 cooperative matrix (or the \
             configuration turns it off), so no prefill takes the coopmat attention kernels"
        );
        return;
    }
    let report = g
        .precision
        .clone()
        .expect("a Vulkan run reports its precision");
    let prefill = attention_of(&report, Phase::Prefill);
    eprintln!(
        "{key} on {config}: {} prompt tokens, prefill attention {prefill:?}, decode attention {:?}",
        prompt.len(),
        attention_of(&report, Phase::Decode)
    );
    assert!(
        !prefill.is_empty() && prefill.iter().all(&want),
        "{prefill:?}"
    );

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
    let e = emulated(model, &report, &g).unwrap_or_else(|e| panic!("{e:#}"));
    // The same report with every attention declared f32 and its inputs as stored: what the
    // emulation leaves out of attention.
    let f32s = edit_attention(&report, |p| {
        *p = Precision::Attention {
            q: Round::None,
            k: KvRead::Stored,
            v: KvRead::Stored,
            s: Round::None,
            p: Round::None,
            acc: infr_core::precision::Acc::F32,
            q_scaled: false,
            kv_tile: None,
        }
    });
    let without = emulated(model, &f32s, &g).unwrap_or_else(|e| panic!("{e:#}"));
    eprintln!(
        "{key} on {config}: logit deviation from the GPU, largest and rms: emulated {:e} {:e}; attention \
         declared f32 {:e} {:e}; f32 reference {:e} {:e}",
        max_dev(&e, &g),
        rms_dev(&e, &g),
        max_dev(&without, &g),
        rms_dev(&without, &g),
        max_dev(&plain, &g),
        rms_dev(&plain, &g)
    );
    assert!(
        max_dev(&without, &e) > 0.0,
        "the attention roundings moved nothing"
    );

    // Each declared rounding, flipped, moves the output.
    type Flip = (&'static str, fn(&mut Precision));
    let flips: [Flip; 4] = [
        ("Q", |p| {
            if let Precision::Attention { q, .. } = p {
                *q = flip(*q);
            }
        }),
        ("scores", |p| {
            if let Precision::Attention { s, .. } = p {
                *s = flip(*s);
            }
        }),
        ("probabilities", |p| {
            if let Precision::Attention { p: pr, .. } = p {
                *pr = flip(*pr);
            }
        }),
        ("scaled Q", |p| {
            if let Precision::Attention { q_scaled, .. } = p {
                *q_scaled = !*q_scaled;
            }
        }),
    ];
    for (name, f) in flips {
        let flipped = edit_attention(&report, f);
        let out = emulated(model, &flipped, &g).unwrap_or_else(|e| panic!("{e:#}"));
        let moved = max_dev(&out, &e);
        eprintln!(
            "{key} on {config}: {name} flipped moved the logits by {moved:e} (largest); from the GPU \
             largest {:e}, rms {:e}",
            max_dev(&out, &g),
            rms_dev(&out, &g)
        );
        assert!(moved > 0.0, "{name}");
    }
    // The block width of an online softmax: flipped on a flash kernel it moves the output, and
    // declared on a model with sliding-window layers it is refused (the flash kernels are
    // causal only).
    let flash = prefill.iter().any(|p| {
        matches!(
            p,
            Precision::Attention {
                kv_tile: Some(_),
                ..
            }
        )
    });
    let blocks = edit_attention(&report, |p| {
        if let Precision::Attention { kv_tile, .. } = p {
            *kv_tile = if flash { None } else { Some(64) };
        }
    });
    match emulated(model, &blocks, &g) {
        Ok(out) if flash => {
            let moved = max_dev(&out, &e);
            eprintln!(
                "{key} on {config}: blocks undeclared moved the logits by {moved:e} (largest)"
            );
            assert!(moved > 0.0, "blocks");
        }
        Err(err) if !flash => {
            assert!(format!("{err:#}").contains("causal only"), "{err:#}");
        }
        other => panic!("blocks flipped on flash {flash}: {:?}", other.map(|_| ())),
    }
}

fn flip(r: Round) -> Round {
    if r == Round::None {
        Round::F16
    } else {
        Round::None
    }
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached Qwen3-0.6B"]
fn the_emulated_flash_attention_of_a_gpu_run() {
    emulated_attention("qwen3-0.6b", |p| {
        matches!(
            p,
            Precision::Attention {
                kv_tile: Some(64),
                p: Round::F16,
                ..
            }
        )
    });
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached gemma-3-1b"]
fn the_emulated_three_pass_attention_of_a_gpu_run() {
    // A short prompt's score tile binds at 4 bytes a score, so the kernel keeps its scores in f32
    // (the f16-score build serves only a tile too big to bind).
    emulated_attention("gemma3-1b", |p| {
        matches!(
            p,
            Precision::Attention {
                q_scaled: true,
                s: Round::None,
                p: Round::F16,
                ..
            }
        )
    });
}

/// A recorded decode of ERNIE-4.5-0.3B Q4_K_M files the order of every int8 `native_mmv_mrow`
/// kernel it ran on RDNA2, RDNA3 and RDNA4 under RADV, and no order at all on any other device.
#[test]
#[ignore = "requires a Vulkan GPU and the cached ERNIE-4.5-0.3B Q4_K_M"]
fn the_decode_report_of_a_gpu_run_files_the_int8_gemv_orders() {
    let Some(case) = forced::open_or_skip("ernie-0.3b-q4") else {
        return;
    };
    let g = gpu_run(&case.model, |_| {}, &case.prompts[1]);
    let report = g
        .precision
        .as_ref()
        .expect("a Vulkan run reports its precision");
    let measured = g.device_driver.as_deref() == Some("MESA_RADV")
        && matches!(g.device_arch, Some("AmdRdna2" | "AmdRdna3" | "AmdRdna4"));
    if !measured {
        for phase in [&report.prefill, &report.decode] {
            for op in phase.ops.values().chain(phase.forwards.values()) {
                assert!(op.orders.is_empty(), "an unmeasured device filed {op:?}");
            }
        }
        return;
    }
    let decode = &report.decode;
    let mut gemvs = 0;
    for op in decode.ops.values().chain(decode.forwards.values()) {
        for &(part, _, kernel) in &op.math {
            if kernel.starts_with("native_mmv_mrow_") {
                gemvs += 1;
                assert!(
                    op.orders.iter().any(|&(p, _, k)| p == part && k == kernel),
                    "{kernel} filed no order: {op:?}"
                );
            }
        }
    }
    assert!(gemvs > 0, "the decode ran no int8 GEMV: {report}");
}
