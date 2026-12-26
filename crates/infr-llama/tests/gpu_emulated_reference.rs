//! The emulated CPU reference of a real GPU run, on Qwen3-0.6B: built from the
//! run's precision report and graph shape, it runs the run's tokens through the GPU's graphs; a
//! flipped descriptor moves its output; a report missing an op the graphs hold is refused; and a
//! run whose short last 32-row prefill chunk ran other kernels than the chunks before it is
//! emulated chunk by chunk.
//!
//! Attention is held to the same checks on Qwen3-0.6B's flash prefill, on gemma-3-1b's
//! three-pass one (with the head-dim-256 flash build pinned off) and on gemma-3-1b's
//! head-dim-256 flash one: the report declares the kernel's roundings, and a flipped one moves
//! the emulated output. All are cooperative-matrix kernels, and their runs pad the KV caches so
//! the prefill can take them.
//!
//! The decode report of ERNIE-4.5-0.3B Q4_K_M files the int8 GEMVs' orders.
//!
//! Run: `INFR_DEV=Vulkan0 cargo test -p infr-llama --test gpu_emulated_reference -- --ignored`

#![cfg(vulkan_backend)]

#[expect(
    dead_code,
    unused_imports,
    reason = "this program uses a part of the shared module"
)]
#[path = "support/forced.rs"]
mod forced;

use forced::max_dev;
use infr_core::Backend as _;
use infr_core::precision::{
    Acc, Act, KvRead, MathClass, OpEntry, OpRole, Phase, Precision, PrecisionReport, Round,
};
use infr_cpu::emulation::Emulation;
use infr_llama::seam::{ForcedLogits, ForcedOn, PrefillHead};
use infr_llama::{EngineConfig, SeamModel};
use std::collections::BTreeMap;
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
        .max_by_key(|&(&(_, _, forward), _)| forward)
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
    for p in Phase::ALL {
        let phase = out.phase_mut(p);
        // An op whose forwards differ is read forward by forward, so both hold declarations.
        for op in phase
            .ops
            .values_mut()
            .chain(phase.forwards.values_mut())
            .filter(|o| o.role == OpRole::Attention)
        {
            op.math.iter_mut().for_each(|(_, p, _)| edit(p));
        }
    }
    out
}

/// The attention declarations of `phase` in `report`, distinct.
fn attention_of(report: &PrecisionReport, phase: Phase) -> Vec<Precision> {
    let phase = report.phase(phase);
    let mut v: Vec<Precision> = phase
        .ops
        .values()
        .chain(phase.forwards.values())
        .filter(|o| o.role == OpRole::Attention)
        .flat_map(|o| o.math.iter().map(|&(_, p, _)| p))
        .collect();
    v.sort();
    v.dedup();
    v
}

/// The GPU's attention, emulated from its report on the case `key` over its longest prompt, on
/// the shipped configuration and on the float one (whose f16-operand Linears leave the least
/// else between the emulation and the GPU), each with [`pad_kv_rows`] and the `pins` of the
/// route under test: its kernel's declared roundings (`want` says which), what each costs, and a
/// flip of each moving the output.
fn emulated_attention(key: &str, pins: fn(&mut EngineConfig), want: impl Fn(&Precision) -> bool) {
    for config in ["gpu", "gpu-float"] {
        emulated_attention_on(key, config, pins, &|_, _, report| {
            let prefill = attention_of(report, Phase::Prefill);
            assert!(
                !prefill.is_empty() && prefill.iter().all(&want),
                "{prefill:?}"
            );
        });
    }
}

/// Every KV cache padded to the attention tile, whatever its context: `attn_flash.min_kv_deep`
/// (the context from which Vulkan pads its cache rows) pinned to 0. A forced run's session holds
/// its prompt and decode steps and no more, and the coopmat prefill kernels read whole key tiles
/// past the last row, so an unpadded cache sends the prefill to the f32 kernels instead. The pin
/// is also the depth floor of the flash tier's small-chunk rule, which no prefill here needs
/// ([`emulated_attention_on`] runs each prompt as one chunk), and one-row decode steps stay below
/// `attn_flash.min_rows` and run as unpinned.
fn pad_kv_rows(c: &mut EngineConfig) {
    c.kernels.vulkan.tune.pin("attn_flash.min_kv_deep", "0");
}

/// The pins of a route that needs none.
fn as_shipped(_: &mut EngineConfig) {}

/// [`emulated_attention`] on one configuration, `check` holding the report to the route.
fn emulated_attention_on(
    key: &str,
    config: &str,
    pins: fn(&mut EngineConfig),
    check: &dyn Fn(&SeamModel, &ForcedLogits, &PrecisionReport),
) {
    let Some(case) = forced::open_or_skip(key) else {
        return;
    };
    let model = &case.model;
    let prompt = case.prompts.last().unwrap();
    // The prefill is one chunk of the whole prompt, whatever the device's chunk height or
    // `INFR_UBATCH`: under `SPLIT_K_END_ROWS` rows (a short tail of a prompt split into smaller
    // chunks) a windowed layer takes the split-K or the scalar kernel, not the one under test.
    assert!(prompt.len() > infr_vulkan::SPLIT_K_END_ROWS);
    let config_edit = forced::gpu_config_edit(config);
    let g = gpu_run(
        model,
        |c| {
            config_edit(c);
            c.device.ubatch = Some(prompt.len());
            c.device.ubatch_specified = true;
            pad_kv_rows(c);
            pins(c);
        },
        prompt,
    );
    // The kernels under test are cooperative-matrix SPIR-V, which a device without the f16 tile
    // never dispatches.
    if !g.f16_coopmat {
        infr_testkit::note_skip(&format_args!(
            "{key} on {config}: the device has no f16 cooperative matrix (or the \
             configuration turns it off), so no prefill takes the coopmat attention kernels"
        ));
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
    check(model, &g, &report);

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
            kv_tile_aligned: false,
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

    // Each declared rounding, flipped, moves the output. Where the report has the flash form, only
    // that form's declarations are flipped, so that the three-pass ones beside it move nothing.
    let is_flash = |p: &Precision| {
        matches!(
            p,
            Precision::Attention {
                kv_tile: Some(_),
                ..
            }
        )
    };
    let flash = prefill.iter().any(is_flash);
    // Flipping Q has to take its rounding away, so that one output here is over an unrounded Q.
    assert!(
        prefill
            .iter()
            .all(|p| matches!(p, Precision::Attention { q: Round::F16, .. })),
        "{prefill:?}"
    );
    let flipped = |f: &dyn Fn(&mut Precision)| {
        let edited = edit_attention(&report, |p| {
            if !flash || is_flash(p) {
                f(p);
            }
        });
        emulated(model, &edited, &g).unwrap_or_else(|e| panic!("{e:#}"))
    };
    let moved_by = |name: &str, out: &ForcedLogits| {
        let moved = max_dev(out, &e);
        eprintln!(
            "{key} on {config}: {name} flipped moved the logits by {moved:e} (largest); from the GPU \
             largest {:e}, rms {:e}",
            max_dev(out, &g),
            rms_dev(out, &g)
        );
        moved
    };
    let flip_q = |p: &mut Precision| {
        if let Precision::Attention { q, .. } = p {
            *q = flip(*q);
        }
    };
    let flip_scaled = |p: &mut Precision| {
        if let Precision::Attention { q_scaled, .. } = p {
            *q_scaled = !*q_scaled;
        }
    };
    let q_unrounded = flipped(&flip_q);
    assert!(moved_by("Q", &q_unrounded) > 0.0, "Q");
    let scores = flipped(&|p| {
        if let Precision::Attention { s, .. } = p {
            *s = flip(*s);
        }
    });
    assert!(moved_by("scores", &scores) > 0.0, "scores");
    let probabilities = flipped(&|p| {
        if let Precision::Attention { p: pr, .. } = p {
            *pr = flip(*pr);
        }
    });
    assert!(
        moved_by("probabilities", &probabilities) > 0.0,
        "probabilities"
    );
    // An f16 Q times a power of two is exact unless the product is an f16 subnormal, so at such
    // a scale the flip acts on the few smallest values of Q alone and need not move anything.
    let moved = moved_by("scaled Q", &flipped(&flip_scaled));
    // The seam's scale for the models run here, not for every model: gemma-4 takes 1.0, and a
    // YaRN model multiplies it by `Config::yarn_score_gain_for`.
    let scale = (model.config().head_dim as f32).sqrt().recip();
    let power_of_two = scale.to_bits() & (f32::MIN_POSITIVE.to_bits() - 1) == 0;
    if !power_of_two {
        assert!(moved > 0.0, "scaled Q");
    }
    // Over an unrounded Q the rounding of the scaled Q acts on f32 values, whatever the scale.
    let both = flipped(&|p| {
        flip_q(p);
        flip_scaled(p);
    });
    let moved = max_dev(&both, &q_unrounded);
    eprintln!("{key} on {config}: scaled Q flipped over an unrounded Q moved {moved:e} (largest)");
    assert!(moved > 0.0, "scaled Q over an unrounded Q");
    // The block width of an online softmax: flipped on a flash kernel it moves the output, and
    // declared on a model with sliding-window layers it is refused (the flash kernels are
    // causal only).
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
    emulated_attention("qwen3-0.6b", as_shipped, |p| {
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
    // (the f16-score build serves only a tile too big to bind). gemma-3's head dim is 256, whose
    // full-attention layers take the flash build where it is on.
    let hd256_off: fn(&mut EngineConfig) =
        |c| c.kernels.vulkan.tune.pin("attn_flash.hd256", "false");
    emulated_attention("gemma3-1b", hd256_off, |p| {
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

/// The kernel of the head-dim-256 flash prefill.
const HD256_FLASH_KERNEL: &str = "attn_flash_own_bm16_hd256";

/// The head-dim-256 flash route.
fn hd256_flash(c: &mut EngineConfig) {
    c.kernels.vulkan.tune.pin("attn_flash.hd256", "true");
}

/// Every prefill attention of a full-attention layer ran [`HD256_FLASH_KERNEL`] and declares the
/// flash form, and every one of a sliding-window layer declares the three-pass form: the flash
/// kernels mask causally only, so a window keeps a layer off them whatever the prompt's length.
fn hd256_flash_on_the_full_layers(model: &SeamModel, g: &ForcedLogits, report: &PrecisionReport) {
    assert!(
        g.kernels.contains(&HD256_FLASH_KERNEL),
        "no {HD256_FLASH_KERNEL}: {:?}",
        g.kernels
    );
    // The entries of each prefill attention, by graph and op index: one for all its forwards, or
    // one a forward where they differ.
    let prefill = &report.prefill;
    let mut graphs: BTreeMap<u64, BTreeMap<u32, Vec<&OpEntry>>> = BTreeMap::new();
    for ((graph, index), op) in prefill
        .ops
        .iter()
        .map(|(&key, op)| (key, op))
        .chain(prefill.forwards.iter().map(|(&(g, i, _), op)| ((g, i), op)))
    {
        if op.role == OpRole::Attention {
            graphs
                .entry(graph)
                .or_default()
                .entry(index)
                .or_default()
                .push(op);
        }
    }
    assert!(!graphs.is_empty(), "no prefill attention");
    let cfg = model.config();
    let windowed = (0..cfg.n_layer).filter(|&l| cfg.is_swa_layer(l)).count();
    assert!(
        windowed > 0 && windowed < cfg.n_layer,
        "{windowed} of {} layers are windowed",
        cfg.n_layer
    );
    for ops in graphs.values() {
        assert_eq!(ops.len(), cfg.n_layer, "one attention a layer");
        // A graph holds its layers' ops in layer order.
        for (layer, entries) in ops.values().enumerate() {
            let windowed = cfg.is_swa_layer(layer);
            let want = Precision::Attention {
                q: Round::F16,
                k: KvRead::Stored,
                v: KvRead::Stored,
                s: Round::None,
                p: Round::F16,
                acc: Acc::F32,
                q_scaled: windowed,
                kv_tile: (!windowed).then_some(64),
                kv_tile_aligned: false,
            };
            for op in entries {
                assert!(!op.math.is_empty(), "layer {layer} declared nothing");
                for &(_, precision, kernel) in &op.math {
                    assert_eq!(precision, want, "layer {layer}: {kernel}");
                    assert!(
                        windowed || kernel == HD256_FLASH_KERNEL,
                        "layer {layer} ran {kernel}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached gemma-3-1b"]
fn the_emulated_hd256_flash_attention_of_a_gpu_run() {
    let cfg = Arc::new(forced::env_cfg());
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(cfg))
    else {
        return;
    };
    let shared = vk.capabilities().max_shared_memory_bytes;
    let need = infr_vulkan::flash_hd256_tile_shared_bytes();
    if shared < need {
        infr_testkit::note_skip(&format_args!(
            "the hd256 flash tile needs {need} B of shared memory, the device has {shared}"
        ));
        return;
    }
    drop(vk);
    for config in ["gpu", "gpu-float"] {
        emulated_attention_on(
            "gemma3-1b",
            config,
            hd256_flash,
            &hd256_flash_on_the_full_layers,
        );
    }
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
    let int8_ran = [&report.prefill, &report.decode]
        .iter()
        .flat_map(|phase| &phase.linear)
        .any(|m| m.class() == MathClass::Int8);
    let int8 = if int8_ran {
        "an int8 kernel ran"
    } else {
        "no int8 kernel ran"
    };
    if !measured {
        for phase in [&report.prefill, &report.decode] {
            for op in phase.ops.values().chain(phase.forwards.values()) {
                assert!(op.orders.is_empty(), "an unmeasured device filed {op:?}");
            }
        }
        infr_testkit::note_skip(&format_args!(
            "no int8 sum order is declared for driver {:?}, arch {:?} ({int8}): checked that \
             no op filed one; that each int8 GEMV files its order was NOT checked",
            g.device_driver, g.device_arch
        ));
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
    eprintln!(
        "checked that {gemvs} int8 GEMV entries filed their order ({int8}); that an unmeasured \
         device files none is checked on such a device"
    );
}
