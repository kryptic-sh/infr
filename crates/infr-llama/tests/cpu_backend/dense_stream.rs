//! Dense layer streaming against resident and CPU runs.

use super::*;

/// Greedy ids from the CPU reference for `prompt_ids`: the oracle a streamed leg is held to where
/// the device cannot hold its model resident. `generate_cpu_ids` is the production CPU path, and it
/// is a token oracle for the model it was verified on here (Qwen3-1.7B Q4_K_M, whose CPU and GPU
/// ids agree unconditionally in `gpu_seam_dense_stream_matches_resident_and_cpu`); it is not one
/// for an arbitrary quant — `docs/testing/gpu-tolerance.md` records a near-tie flip at
/// ERNIE 4.5 0.3B Q4_K_M, where `generate_cpu_reference` is the oracle.
fn cpu_ids_of(model: &infr_llama::SeamModel, prompt_ids: &[u32], n: usize) -> Vec<u32> {
    let mut ids = Vec::new();
    model
        .generate_cpu_ids(prompt_ids, n, |id| ids.push(id))
        .expect("cpu gen");
    ids
}

/// [`cpu_ids_of`] as decoded text, for a leg whose only oracle is the text a session decoded.
fn cpu_text_of(model: &infr_llama::SeamModel, prompt: &str, n: usize) -> String {
    let mut text = String::new();
    model
        .generate_cpu(prompt, n, None, |p| text.push_str(p))
        .expect("cpu gen");
    text
}

/// [`resident_vram_room`] with its refusal logged as a `note:` line: the all-resident run is a
/// test's SECOND oracle, so a card too small for it runs the streamed leg anyway, held to the CPU
/// reference ([`cpu_ids_of`], [`cpu_text_of`]) — that streamed run is the case such a card exists
/// for.
fn resident_leg_room(path: &std::path::Path, what: &str) -> Result<(), String> {
    let room = resident_vram_room(path);
    if let Err(why) = &room {
        eprintln!("note: {what} stays streamed: its all-resident run does not fit ({why})");
    }
    room
}

/// The device-memory verdict on [`paged_run_need`] for one of a test's explicit-cache streamed
/// legs. An explicit `paging.cache` is allocated at the size asked, so a device short of it refuses
/// the run; the test skips that leg with this reason instead of failing in the allocation guard.
fn streamed_leg_room(path: &std::path::Path, cache: u64) -> Result<(), String> {
    vram_room(paged_run_need(path, cache))
}

/// Dense layer streaming (`infr_vulkan::pager::DensePagerSession`, wired via `INFR_CACHE` on a
/// DENSE model): a tiny forced budget streams (nearly) every per-layer Linear weight group
/// through the cyclic-sweep pager, and the greedy output must be IDENTICAL, token-for-token, to
/// both the all-resident GPU run and the CPU reference — the streamed dispatch is the SAME
/// kernels reading the same bytes at an arena element offset, so any divergence is a real bug
/// (slot misalignment, stale slot, ring lifetime), not precision.
///
/// Qwen3-1.7B-Q4_K_M exercises the SPLIT q/k/v form (this unsloth quant mixes attn_v dtypes
/// across layers, so `fuse_qkv_decision` is false) plus a fused gate_up block and mixed
/// Q4_K/Q6_K pools; the 14B test below covers the fused-qkv form.
///
/// The all-resident run is the second oracle of the two: where the card cannot hold Qwen3-1.7B
/// resident (`placement_room::resident_floor`, as on a 2 GB NVIDIA MX550) the streamed legs run
/// anyway, priced by [`paged_run_need`] and held to the CPU reference alone.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_dense_stream_matches_resident_and_cpu() {
    let path = need_model!(qwen3_17b(), "Qwen3-1.7B");
    let mut _tlk = test_serial_lock();
    // 0.2 GB is far below the model's 0.75 GB of streamable projections — every pool runs at its
    // floor slot count, so (nearly) every layer re-uploads every pass: real eviction pressure.
    const STREAM_CACHE: u64 = 200 * 1024 * 1024;
    // Both cadences below ask for the same arena, so one verdict covers the two legs.
    if let Err(why) = streamed_leg_room(&path, STREAM_CACHE) {
        infr_testkit::note_skip(&format_args!("Qwen3-1.7B, its streamed legs: {why}"));
        return;
    }
    let resident_room = resident_leg_room(&path, "Qwen3-1.7B");
    let n = 8usize;

    let model = model_default(&path);
    let rendered = model
        .render_chat("What is 2+2? Answer briefly.")
        .expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");

    let cpu_ids = cpu_ids_of(&model, &prompt_ids, n);

    // `None` where the device cannot hold the model resident: the CPU reference alone decides then.
    let resident_ids = resident_room.as_ref().ok().map(|()| {
        let mut ids = Vec::new();
        model
            .generate_vulkan_ids(&prompt_ids, n, |id| ids.push(id))
            .expect("resident gpu gen");
        ids
    });

    // `paging.early_submit_dispatches`: the default cadence, then one that cuts the forward after
    // its first dispatch and at every doubling after it — the most early cuts a streamed forward
    // takes. This shows the output survives them; it does not show that `seed_barrier` is what
    // orders the segments (the AMD Windows driver stays bit-identical without it,
    // docs/backlog/paged-early-submit-left.md), and the cut counts themselves are asserted in
    // infr-vulkan's `paged_early_submit`.
    for early_submit_dispatches in [
        infr_llama::EngineConfig::default()
            .paging
            .early_submit_dispatches,
        1,
    ] {
        let streamed = model_cfg(&path, |c| {
            c.kernels
                .vulkan
                .tune
                .pin("memory.placement", "device_local");
            c.paging.cache = Some(infr_core::SizeSpec::Bytes(STREAM_CACHE));
            c.paging.stats = true; // see `gpu_seam_paged_moe_matches_resident_and_cpu`
            c.paging.early_submit_dispatches = early_submit_dispatches;
        });
        let mut streamed_ids = Vec::new();
        streamed
            .generate_vulkan_ids(&prompt_ids, n, |id| streamed_ids.push(id))
            .expect("streamed gpu gen");

        if let Some(resident_ids) = &resident_ids {
            assert_eq!(
                &streamed_ids, resident_ids,
                "dense streaming (early_submit_dispatches={early_submit_dispatches}) diverged from the all-resident GPU run"
            );
        }
        assert_eq!(
            streamed_ids, cpu_ids,
            "dense streaming (early_submit_dispatches={early_submit_dispatches}) diverged from the CPU reference"
        );
    }
}

/// The same dense streaming path with its THIRD tier engaged (`paging.dram`): every streamed weight
/// group's bytes come from the host arena — read off the model file by `FileBlockIo` — instead of
/// the GGUF mmap. Token identity against the all-resident run is what says the tier below hands the
/// staging ring the same bytes the mapping did.
///
/// Both budgets are forced far under what the model needs, so neither tier can hold its working
/// set: VRAM re-uploads nearly every group every pass, and the host arena evicts and re-reads
/// underneath it. That is what makes the run exercise a recycled host slot rather than a warm cache
/// that never moves — the case where a wrong slot index produces plausible garbage instead of an
/// error. `crates/infr-vulkan/tests/dense_tier_parity.rs` pins down which of the three stage cases
/// each of those is; this test is the end-to-end statement that the whole model still decodes.
///
/// The all-resident run it is compared with is the run a 2 GB card cannot afford
/// (`placement_room::resident_floor`); there the tiered leg runs alone, held to the CPU reference.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_dense_stream_host_tier_matches_resident() {
    let path = need_model!(qwen3_17b(), "Qwen3-1.7B");
    let mut _tlk = test_serial_lock();
    const STREAM_CACHE: u64 = 200 * 1024 * 1024;
    if let Err(why) = streamed_leg_room(&path, STREAM_CACHE) {
        infr_testkit::note_skip(&format_args!("Qwen3-1.7B, its host-tier leg: {why}"));
        return;
    }
    let resident_room = resident_leg_room(&path, "Qwen3-1.7B");
    let n = 8usize;

    let model = model_default(&path);
    let rendered = model
        .render_chat("What is 2+2? Answer briefly.")
        .expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");

    // `None` where the device cannot hold the model resident: the CPU reference alone decides then.
    let resident_ids = resident_room.as_ref().ok().map(|()| {
        let mut ids = Vec::new();
        model
            .generate_vulkan_ids(&prompt_ids, n, |id| ids.push(id))
            .expect("resident gpu gen");
        ids
    });

    let tiered = model_cfg(&path, |c| {
        c.kernels
            .vulkan
            .tune
            .pin("memory.placement", "device_local");
        c.paging.cache = Some(infr_core::SizeSpec::Bytes(STREAM_CACHE));
        c.paging.dram = Some(infr_core::SizeSpec::Bytes(256 * 1024 * 1024));
        c.paging.stats = true;
    });
    let mut tiered_ids = Vec::new();
    tiered
        .generate_vulkan_ids(&prompt_ids, n, |id| tiered_ids.push(id))
        .expect("tiered gpu gen");

    match &resident_ids {
        Some(resident_ids) => assert_eq!(
            &tiered_ids, resident_ids,
            "the host tier diverged from the all-resident GPU run"
        ),
        None => assert_eq!(
            tiered_ids,
            cpu_ids_of(&model, &prompt_ids, n),
            "the host tier diverged from the CPU reference"
        ),
    }
}

/// Dense streaming of a real F16 checkpoint: a capped cache streams its per-layer projections
/// through the arena (they used to stay resident, the cap ignored), and greedy output — a long
/// prompt for the tiled prefill GEMMs, then decode — is token-identical to the all-resident run,
/// since a streamed float weight runs the resident float kernels at the slot's address.
///
/// ERNIE-4.5-0.3B is the plain llama-shaped case; LFM3-1.7B adds the short-convolution layers,
/// whose `in_proj`/`out_proj` are not among the streamed groups and stay resident.
#[test]
#[ignore = "requires a Vulkan GPU and the F16 ERNIE-4.5-0.3B / LFM3-1.7B files"]
fn gpu_seam_dense_stream_f16_matches_resident() {
    let mut _tlk = test_serial_lock();
    let models = [
        ("ERNIE-4.5-0.3B F16", ernie4_5_03b_f16()),
        ("LFM3-1.7B F16", lfm3_17b_f16()),
    ];
    let mut ran = 0;
    for (name, path) in models {
        let Some(path) = infr_testkit::required_model(path, name) else {
            continue;
        };
        let n = 8usize;
        let model = model_default(&path);
        let long = "Explain, step by step and in thorough detail, how a transformer language \
            model processes a sequence of tokens through its embedding, attention, and \
            feed-forward layers. "
            .repeat(4);
        let rendered = model.render_chat(&long).expect("render chat");
        let prompt_ids = model.encode(&rendered).expect("encode");
        assert!(prompt_ids.len() > 64, "{name}: prompt too short for a GEMM");

        let mut resident_ids = Vec::new();
        model
            .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
            .expect("resident gpu gen");

        // Far below either model's streamable projections: every pool at its floor.
        let streamed = model_cfg(&path, |c| {
            c.kernels
                .vulkan
                .tune
                .pin("memory.placement", "device_local");
            c.paging.cache = Some(infr_core::SizeSpec::Bytes(200 * 1024 * 1024));
            c.paging.stats = true;
        });
        // A session, for its counters: did the cap make the projections stream?
        let mut session = streamed.vulkan_session(4096).expect("streamed session");
        streamed
            .generate_vulkan_session(&mut session, &rendered, n, None, |_| {})
            .expect("streamed session gen");
        let totals = session
            .dense_pager_totals()
            .unwrap_or_else(|| panic!("{name}: nothing streamed under a 200 MiB cache"));
        println!("{name}: {totals:?}");
        assert!(totals.vram.evictions > 0, "{name}: the cap did not bite");
        // Free its device context and weights before the id-level run opens its own backend.
        drop(session);

        let mut streamed_ids = Vec::new();
        streamed
            .generate_vulkan_ids(&prompt_ids, n, |id| streamed_ids.push(id))
            .expect("streamed gpu gen");
        assert_eq!(
            streamed_ids, resident_ids,
            "{name}: dense streaming diverged from the all-resident GPU run"
        );
        ran += 1;
    }
    assert!(ran > 0, "neither F16 model is in the HF cache");
}

/// One greedy generation on a fresh session of `model`: its text, the decode recordings it made
/// and the dense streaming cache's counters after it (`None` when nothing streams).
fn stream_session_run(
    model: &infr_llama::SeamModel,
    prompt: &str,
    n: usize,
) -> (String, u64, Option<infr_vulkan::pager::DenseTotals>) {
    let mut session = model.vulkan_session(1024).expect("session");
    let r0 = session.decode_recordings();
    let mut text = String::new();
    model
        .generate_vulkan_session(&mut session, prompt, n, None, |p| text.push_str(p))
        .expect("generation");
    (
        text,
        session.decode_recordings() - r0,
        session.dense_pager_totals(),
    )
}

/// A real model streamed through a cache that holds every block decodes from one record-once
/// recording, with the decode chain on and off, and generates the resident run's tokens and the
/// streamed run's with the replay switched off. Qwen3-1.7B Q4_K_M takes the quantised kernels at
/// the slot address, ERNIE-4.5-0.3B F16 the float ones.
///
/// Each model's legs are priced against the device ([`paged_run_need`]) and held to its all-resident
/// run where one can be built. Where it cannot (a 2 GB card, `placement_room::resident_floor`), a
/// model whose CPU reference decodes the device's own tokens — the id-native quant, not the float
/// weights, whose CPU run quantizes activations to int8 — is held to that instead.
#[test]
#[ignore = "requires a Vulkan GPU and the Qwen3-1.7B / F16 ERNIE-4.5-0.3B files"]
fn gpu_seam_dense_stream_holding_every_block_replays() {
    let mut _tlk = test_serial_lock();
    const GIB: u64 = 1024 * 1024 * 1024;
    // `cpu_oracle`: whether the CPU reference is a token oracle for this model (see the doc above).
    let models = [
        ("Qwen3-1.7B Q4_K_M", qwen3_17b(), 2 * GIB, true),
        ("ERNIE-4.5-0.3B F16", ernie4_5_03b_f16(), GIB, false),
    ];
    let n = 16usize;
    let (mut ran, mut short) = (0, 0);
    for (name, path, cache, cpu_oracle) in models {
        let Some(path) = infr_testkit::required_model(path, name) else {
            continue;
        };
        // The cache that holds every block is the leg's own claim, so a device that cannot afford
        // its arena skips the model with the figure rather than being given a smaller one.
        if let Err(why) = streamed_leg_room(&path, cache) {
            infr_testkit::note_skip(&format_args!("{name}, its streamed legs: {why}"));
            short += 1;
            continue;
        }
        let resident_room = resident_leg_room(&path, name);
        let model = model_default(&path);
        let rendered = model
            .render_chat("What is 2+2? Answer briefly.")
            .expect("render chat");
        // `Some` where the all-resident run cannot be built: the CPU reference stands in for it.
        let mut cpu_text = None;
        if let Err(_why) = &resident_room {
            if !cpu_oracle {
                infr_testkit::note_skip(&format_args!(
                    "{name}: no all-resident run fits and the CPU reference is not a token \
                     oracle for its float weights"
                ));
                short += 1;
                continue;
            }
            cpu_text = Some(cpu_text_of(&model, &rendered, n));
        }
        for chain in [8usize, 0] {
            let cfg = |cache: Option<u64>, static_decode: bool| {
                model_cfg(&path, |c| {
                    c.spec.decode_chain = chain;
                    c.kernels.vulkan.replay = !static_decode;
                    if let Some(b) = cache {
                        c.kernels
                            .vulkan
                            .tune
                            .pin("memory.placement", "device_local");
                        c.paging.cache = Some(infr_core::SizeSpec::Bytes(b));
                    }
                })
            };
            let (want, from) = match &cpu_text {
                Some(text) => (text.clone(), "the CPU reference"),
                None => {
                    let (resident, r_rec, none) =
                        stream_session_run(&cfg(None, false), &rendered, n);
                    assert!(none.is_none(), "{name}: the resident run streamed");
                    assert_eq!(
                        r_rec, 1,
                        "{name}, chain {chain}: resident decode recordings"
                    );
                    (resident, "the resident run")
                }
            };
            for (static_decode, want_rec) in [(false, 1), (true, 0)] {
                let (text, rec, totals) =
                    stream_session_run(&cfg(Some(cache), static_decode), &rendered, n);
                let t = totals.unwrap_or_else(|| panic!("{name}: nothing streamed"));
                println!(
                    "{name}, chain {chain}, static_decode {static_decode}: {rec} recordings, {t:?}"
                );
                assert_eq!(
                    t.vram.evictions, 0,
                    "{name}: the cache did not hold every block"
                );
                assert_eq!(
                    rec, want_rec,
                    "{name}, chain {chain}, static_decode {static_decode}: decode recordings"
                );
                assert_eq!(
                    text, want,
                    "{name}, chain {chain}, static_decode {static_decode}: diverged from {from}"
                );
            }
        }
        ran += 1;
    }
    if ran == 0 && short > 0 {
        return;
    }
    assert!(ran > 0, "neither model is in the HF cache");
}

fn qwen3_17b() -> Option<PathBuf> {
    find_gguf("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_K_M.gguf")
}

fn qwen3_14b_q8() -> Option<PathBuf> {
    find_gguf("unsloth/Qwen3-14B-GGUF", "Qwen3-14B-Q8_0.gguf")
}

/// The BIG dense streaming shape: Qwen3-14B Q8_0 (~15.7 GB — genuinely more than an 8 GB budget)
/// with fused qkv AND fused gate_up blocks (uniform Q8_0 passes both fuse gates), streamed vs
/// fully resident. Same token-identity bar as the 1.7B test; CPU included (Q8_0 int dots on both
/// sides — the 14B CPU run is ~15 s of the suite, the price of a real >budget model check).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_dense_stream_matches_resident_qwen3_14b() {
    let path = need_model!(qwen3_14b_q8(), "Qwen3-14B-Q8_0");
    // The streamed leg's `paging.cache` budget is system RAM on a unified device too, so the whole
    // test needs the room a resident load does.
    need_resident_room!(path, "Qwen3-14B-Q8_0");
    let mut _tlk = test_serial_lock();
    const STREAM_CACHE: u64 = 8 * 1024 * 1024 * 1024;
    need_vram_room!(paged_run_need(&path, STREAM_CACHE), "Qwen3-14B-Q8_0");
    let n = 8usize;

    let model = model_default(&path);
    let rendered = model
        .render_chat("What is 2+2? Answer briefly.")
        .expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");
    // The streamed run is compared with a resident one, which the placement must keep resident;
    // `generate_vulkan_ids` runs at the prompt, the new tokens and one more.
    need_vram_room!(
        resident_run_need(&path, prompt_ids.len() + n + 1),
        "Qwen3-14B-Q8_0 (its all-resident run)"
    );

    let mut cpu_ids = Vec::new();
    model
        .generate_cpu_ids(&prompt_ids, n, |id| cpu_ids.push(id))
        .expect("cpu gen");

    let mut resident_ids = Vec::new();
    model
        .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
        .expect("resident gpu gen");

    settle_freed_vram(None);
    let streamed = model_cfg(&path, |c| {
        c.kernels
            .vulkan
            .tune
            .pin("memory.placement", "device_local");
        c.paging.cache = Some(infr_core::SizeSpec::Bytes(STREAM_CACHE));
        c.paging.stats = true; // see `gpu_seam_paged_moe_matches_resident_and_cpu`
    });
    let mut streamed_ids = Vec::new();
    streamed
        .generate_vulkan_ids(&prompt_ids, n, |id| streamed_ids.push(id))
        .expect("streamed gpu gen");

    assert_eq!(
        streamed_ids, resident_ids,
        "dense streaming diverged from the all-resident GPU run (14B)"
    );
    assert_eq!(
        streamed_ids, cpu_ids,
        "dense streaming diverged from the CPU reference (14B)"
    );
}

/// Streamed dense PREFILL parity — the perf-critical path this change adds. A LONG prompt forces a
/// prefill chunk of m ≫ 16 tokens, which the shared quantised routing (`quant_linear` in the Vulkan
/// adapter) sends to the tiled prefill GEMMs, arena-addressed (on the AMD proprietary driver the
/// int8 K-quant coopmat GEMM, on other coopmat devices the warp tiles; without coopmat the dp4a
/// GEMMs when the device has int8 dot). Those are the SAME kernels the resident prefill picks, with
/// the weight bytes merely relocated to an arena slot, so the streamed run must be token-identical
/// to the all-resident run. (The tests above cover decode's small-m GEMV; a short prompt would
/// never leave it — hence the length assertion.) Two streamed reps guard the barrier-drop class:
/// the ring→arena copy vs the 64-bit pointer read is ordered by an explicit barrier the buffer
/// hazard tracker can't see, so a dropped barrier surfaces as run-to-run nondeterminism.
///
/// Where the card cannot hold the model resident (a 2 GB one, `placement_room::resident_floor`) the
/// streamed arm runs alone and is held to the CPU reference; the rep-to-rep comparison is made
/// either way.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_dense_stream_prefill_matches_resident() {
    let path = need_model!(qwen3_17b(), "Qwen3-1.7B");
    let mut _tlk = test_serial_lock();
    // Below the model's ~1.4 GB of streamable projections → real eviction every pass.
    const STREAM_CACHE: u64 = 200 * 1024 * 1024;
    if let Err(why) = streamed_leg_room(&path, STREAM_CACHE) {
        infr_testkit::note_skip(&format_args!("Qwen3-1.7B, its streamed arm: {why}"));
        return;
    }
    let resident_room = resident_leg_room(&path, "Qwen3-1.7B");
    let n = 8usize;

    let model = model_default(&path);
    // A long user turn → a prefill chunk of well over 16 tokens (the streamed-GEMM gate), so the
    // arena-addressed warptiles actually engage (a short prompt would stay on the streamed GEMV).
    let long = "Explain, step by step and in thorough detail, how a transformer language model \
        processes a sequence of tokens through its embedding, attention, and feed-forward layers. "
        .repeat(6);
    let rendered = model.render_chat(&long).expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");
    assert!(
        prompt_ids.len() > 64,
        "prompt must be a real prefill chunk (m ≫ 16); got {}",
        prompt_ids.len()
    );

    // `None` where the device cannot hold the model resident: the CPU reference alone decides then.
    let resident_ids = resident_room.as_ref().ok().map(|()| {
        let mut ids = Vec::new();
        model
            .generate_vulkan_ids(&prompt_ids, n, |id| ids.push(id))
            .expect("resident gpu gen");
        ids
    });

    let streamed = model_cfg(&path, |c| {
        c.kernels
            .vulkan
            .tune
            .pin("memory.placement", "device_local");
        c.paging.cache = Some(infr_core::SizeSpec::Bytes(STREAM_CACHE));
    });
    let mut streamed_a = Vec::new();
    let ra = streamed.generate_vulkan_ids(&prompt_ids, n, |id| streamed_a.push(id));
    let mut streamed_b = Vec::new();
    let rb = streamed.generate_vulkan_ids(&prompt_ids, n, |id| streamed_b.push(id));
    ra.expect("streamed gpu gen (rep a)");
    rb.expect("streamed gpu gen (rep b)");

    match &resident_ids {
        Some(resident_ids) => assert_eq!(
            streamed_a, *resident_ids,
            "streamed dense prefill diverged from the all-resident GPU run"
        ),
        None => assert_eq!(
            streamed_a,
            cpu_ids_of(&model, &prompt_ids, n),
            "streamed dense prefill diverged from the CPU reference"
        ),
    }
    assert_eq!(
        streamed_a, streamed_b,
        "streamed dense prefill nondeterministic across reps (barrier-drop class)"
    );
}

/// LAYER-MAJOR streamed prefill (`paging.layer_major`): the chunk loop runs INSIDE the layer loop,
/// so the model is swept once per prompt instead of once per chunk. Same dispatches, reordered —
/// which is the whole claim, and token identity against the chunk-major arm is what checks it.
///
/// The shape matters: a 64-row chunk over this prompt is SIX-plus chunks, and only a multi-chunk
/// prefill can tell the two orders apart at all (one chunk makes them the same sequence of
/// dispatches). Each chunk then carries its own residual stream across every layer boundary, and
/// chunk C's attention has to find chunks 0..C-1 already in the layer's KV — reorder the chunks
/// within a layer and this goes red, which is what makes it a check rather than a formality.
///
/// Three arms, all at the same chunk height so the only difference is the loop nesting and the
/// residency: streamed layer-major (the default for a streamed model), streamed chunk-major, and
/// fully resident. Where the card cannot hold the model resident (a 2 GB one,
/// `placement_room::resident_floor`) the third arm is the CPU reference instead; the order
/// comparison the test exists for is made either way.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_dense_stream_prefill_layer_major_matches_chunk_major() {
    let path = need_model!(qwen3_17b(), "Qwen3-1.7B");
    let mut _tlk = test_serial_lock();
    // Below the model's ~1.4 GB of streamable projections → real eviction every pass.
    const STREAM_CACHE: u64 = 200 * 1024 * 1024;
    if let Err(why) = streamed_leg_room(&path, STREAM_CACHE) {
        infr_testkit::note_skip(&format_args!("Qwen3-1.7B, its streamed arms: {why}"));
        return;
    }
    let resident_room = resident_leg_room(&path, "Qwen3-1.7B");
    let n = 8usize;
    let chunk = 64usize;

    let model = model_default(&path);
    let long = "Explain, step by step and in thorough detail, how a transformer language model \
        processes a sequence of tokens through its embedding, attention, and feed-forward layers. "
        .repeat(12);
    let rendered = model.render_chat(&long).expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");
    assert!(
        prompt_ids.len() > 4 * chunk,
        "the prompt must span several {chunk}-row chunks; got {}",
        prompt_ids.len()
    );

    // Every arm pins the same chunk height — the GEMM tiling is chunk-dependent, so a height
    // difference would show up as float noise and confuse a token-identity assertion.
    let pin_chunk = |c: &mut infr_llama::EngineConfig| {
        c.device.ubatch = Some(chunk);
        c.device.ubatch_specified = true;
    };
    // `None` where the device cannot hold the model resident: the CPU reference alone decides then.
    let resident_ids = resident_room.as_ref().ok().map(|()| {
        let mut ids = Vec::new();
        model_cfg(&path, pin_chunk)
            .generate_vulkan_ids(&prompt_ids, n, |id| ids.push(id))
            .expect("resident gpu gen");
        ids
    });

    let streamed = |layer_major: Option<bool>| {
        model_cfg(&path, |c| {
            pin_chunk(c);
            c.kernels
                .vulkan
                .tune
                .pin("memory.placement", "device_local");
            c.paging.cache = Some(infr_core::SizeSpec::Bytes(STREAM_CACHE));
            c.paging.layer_major = layer_major;
        })
    };
    let mut chunk_major_ids = Vec::new();
    streamed(Some(false))
        .generate_vulkan_ids(&prompt_ids, n, |id| chunk_major_ids.push(id))
        .expect("chunk-major streamed gpu gen");
    // `None` is the DEFAULT, and a streamed model is exactly the case it resolves to layer-major:
    // running the auto arm is what keeps the gate itself covered.
    let mut layer_major_ids = Vec::new();
    streamed(None)
        .generate_vulkan_ids(&prompt_ids, n, |id| layer_major_ids.push(id))
        .expect("layer-major streamed gpu gen");

    assert_eq!(
        layer_major_ids, chunk_major_ids,
        "layer-major prefill diverged from the chunk-major order it only reorders"
    );
    match &resident_ids {
        Some(resident_ids) => assert_eq!(
            &layer_major_ids, resident_ids,
            "layer-major streamed prefill diverged from the all-resident GPU run"
        ),
        None => assert_eq!(
            layer_major_ids,
            cpu_ids_of(&model, &prompt_ids, n),
            "layer-major streamed prefill diverged from the CPU reference"
        ),
    }
}

/// Under `memory.placement = system` on an integrated GPU with a non-device-local system heap
/// (e.g. Raphael RADV), weights, KV cache, and activations live directly in GPU-accessible system
/// memory, so MoE paging, dense layer streaming, and the host tier turn themselves off even when
/// `paging.cache` and `paging.dram` are forced, and greedy output is bit-identical to
/// `memory.placement = device_local` and CPU.
///
/// Where the device does not resolve `system` (`VulkanBackend::system_placement`), streaming
/// rightly runs under the forced `paging.cache`, so only `device_local` is compared with the CPU
/// and the system arm is skipped.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box; for the system arm, \
            set INFR_DEV to an integrated GPU with a system heap (unset takes a discrete GPU where \
            there is one, so name the integrated one there)"]
fn system_placement_disables_paging_and_streaming_and_matches_cpu() {
    let path = need_model!(qwen3_17b(), "Qwen3-1.7B");
    let mut _tlk = test_serial_lock();
    let n = 8usize;

    let base_model = model_default(&path);
    let rendered = base_model
        .render_chat("What is 2+2? Answer briefly.")
        .expect("render chat");
    let prompt_ids = base_model.encode(&rendered).expect("encode");
    let cpu_ids = cpu_ids_of(&base_model, &prompt_ids, n);
    let cpu_text = cpu_text_of(&base_model, &rendered, n);

    // Explicit `device_local` baseline (resident).
    let dl_model = model_cfg(&path, |c| {
        c.kernels
            .vulkan
            .tune
            .pin("memory.placement", "device_local");
    });
    let mut dl_ids = Vec::new();
    dl_model
        .generate_vulkan_ids(&prompt_ids, n, |id| dl_ids.push(id))
        .expect("device_local gpu gen");
    assert_eq!(
        dl_ids, cpu_ids,
        "device_local placement diverged from CPU reference"
    );

    // Explicit `system` placement with forced `paging.cache` and `paging.dram`: on a two-heap
    // integrated GPU where `system` engages, paging and dense streaming must stay disabled and
    // output must match both `device_local` and CPU.
    let system = |c: &mut infr_llama::EngineConfig| {
        c.kernels.vulkan.tune.pin("memory.placement", "system");
        c.paging.cache = Some(infr_core::SizeSpec::Bytes(200 * 1024 * 1024));
        c.paging.dram = Some(infr_core::SizeSpec::Bytes(256 * 1024 * 1024));
    };
    // Asked of a backend opened on the system arm's own config, so this is the answer its runs get.
    let mut probe_cfg = env_cfg();
    system(&mut probe_cfg);
    let probe =
        infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(probe_cfg)).expect("vulkan init");
    if !probe.system_placement() {
        infr_testkit::note_skip(&format_args!(
            "{} does not resolve memory.placement=system (not an integrated GPU with a \
             non-device-local system heap): device_local matched the CPU; paging and streaming \
             being off under system, and the system outputs, were not checked (to run them, set \
             INFR_DEV to such a GPU: unset takes a discrete GPU where there is one, so name the \
             integrated one there)",
            infr_core::backend::Backend::capabilities(&probe).name
        ));
        return;
    }
    drop(probe);
    let sys_model = model_cfg(&path, system);
    let mut session = sys_model.vulkan_session(1024).expect("system session");
    let mut sys_text = String::new();
    sys_model
        .generate_vulkan_session(&mut session, &rendered, n, None, |p| sys_text.push_str(p))
        .expect("system session gen");
    assert!(
        session.moe_pager_totals().is_none(),
        "MoE paging must be disabled under memory.placement=system"
    );
    assert_eq!(
        session.paged_expert_layers(),
        0,
        "no expert layers may be paged under memory.placement=system"
    );
    assert!(
        session.dense_pager_totals().is_none(),
        "dense layer streaming must be disabled under memory.placement=system"
    );
    assert_eq!(
        sys_text, cpu_text,
        "system placement session text diverged from CPU reference"
    );
    drop(session);

    let mut sys_ids = Vec::new();
    sys_model
        .generate_vulkan_ids(&prompt_ids, n, |id| sys_ids.push(id))
        .expect("system gpu gen");
    assert_eq!(
        sys_ids, dl_ids,
        "system placement diverged from device_local"
    );
    assert_eq!(sys_ids, cpu_ids, "system placement diverged from CPU");
}
