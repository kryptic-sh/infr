//! Data, pipeline, tensor and expert parallelism over two GPUs.

use super::*;

/// The Vulkan devices the environment lists (GPUs only: CPU devices take no `VulkanN` index), for
/// the multi-device tests below. `None`, saying so, when the listing fails.
fn vulkan_gpus() -> Option<Vec<infr_vulkan::DeviceInfo>> {
    infr_testkit::gpu_devices_or_skip_noted(
        infr_vulkan::VulkanBackend::enumerate_devices_from_env(),
        |d| d.is_default_pick,
    )
}

// ─── Multi-GPU Slice 1: data-parallel two-models-two-devices ──────────────────────
//
// The end-to-end proof that the model-level device pool works: two independent Qwen3-0.6B seam
// sessions, one pinned to Vulkan0 and one to Vulkan1, generate greedily AT THE SAME TIME on the two
// physical GPUs. Each session owns its OWN backend/device (`vulkan_session_default_on`), so weights
// + KV never cross devices. We assert:
//   * each session bound the device it was pinned to (device_name matches the enumeration),
//   * both produce coherent greedy output (both answer "Paris"), concurrently,
//   * the Vulkan1 (iGPU on this box) session's VRAM DROPS after it loads — its weights/KV landed on
//     device 1, not device 0 (confirmed programmatically here; a vendor VRAM tool confirms it live).
//
// `#[ignore]` (needs real GPUs) and self-skips when fewer than two Vulkan devices are present, so it
// is a no-op on a single-GPU box. Run on the two-GPU box with:
//   INFR_TEMP=0 cargo test --release -p infr-llama --test cpu_backend two_models_two_devices \
//     -- --include-ignored --nocapture
#[test]
#[ignore = "requires TWO Vulkan GPUs: run with --include-ignored on a multi-GPU box"]
fn two_models_two_devices_concurrent() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let Some(devices) = vulkan_gpus() else {
        return;
    };
    if devices.len() < 2 {
        infr_testkit::note_skip(&format_args!(
            "two_models_two_devices needs >=2 Vulkan devices (found {})",
            devices.len()
        ));
        return;
    }
    let _tlk = test_serial_lock();

    /// One session's outcome, carried back out of its thread.
    struct DevOut {
        dev: usize,
        name: String,
        text: String,
        avail_before: u64,
        avail_after: u64,
        live: bool,
    }

    // Run device 0 and device 1 CONCURRENTLY — the whole point is two models live on two GPUs at
    // once. Each thread loads its own model + opens its session on its pinned device (nothing
    // crosses the thread/device boundary).
    let run_on = |dev: usize| {
        let path = path.clone();
        std::thread::spawn(move || -> DevOut {
            // Deterministic + no <think> span, so the answer settles on "Paris" within a few
            // tokens. `sampling.think` is a VALUE on this model's own config — the
            // renderer takes it from the `Config` its `SeamModel` carries, so this writes
            // nothing into the process the sibling thread is also rendering in.
            let model = model_cfg(&path, |c| c.sampling.think = false);
            let mut sess = model
                .vulkan_session_default_on(Some(dev))
                .expect("open pinned session");
            let name = sess.device_name();
            let before = sess.vram();
            let prompt = model
                .render_chat("What is the capital of France? Reply with just the city name.")
                .expect("render");
            let mut text = String::new();
            model
                .generate_vulkan_session(&mut sess, &prompt, 32, None, |p| text.push_str(p))
                .expect("generate");
            let after = sess.vram();
            DevOut {
                dev,
                name,
                text,
                avail_before: before.available,
                avail_after: after.available,
                live: before.live && after.live,
            }
        })
    };

    let h0 = run_on(devices[0].index);
    let h1 = run_on(devices[1].index);
    let out0 = h0.join().expect("device 0 thread");
    let out1 = h1.join().expect("device 1 thread");

    for o in [&out0, &out1] {
        eprintln!(
            "Vulkan{} [{}]: VRAM avail {:.2} -> {:.2} GiB (live={}); text = {:?}",
            o.dev,
            o.name,
            o.avail_before as f64 / (1u64 << 30) as f64,
            o.avail_after as f64 / (1u64 << 30) as f64,
            o.live,
            o.text
        );
    }

    // Each session bound exactly the device it was pinned to.
    assert_eq!(
        out0.name, devices[0].name,
        "Vulkan{} session bound the wrong device",
        out0.dev
    );
    assert_eq!(
        out1.name, devices[1].name,
        "Vulkan{} session bound the wrong device",
        out1.dev
    );
    assert_ne!(
        out0.name, out1.name,
        "the two sessions must be on distinct physical devices"
    );

    // Both produce coherent greedy output, concurrently.
    assert!(
        out0.text.contains("Paris"),
        "Vulkan{} output not coherent: {:?}",
        out0.dev,
        out0.text
    );
    assert!(
        out1.text.contains("Paris"),
        "Vulkan{} output not coherent: {:?}",
        out1.dev,
        out1.text
    );

    // The Vulkan1 session's weights + KV landed on device 1: its available VRAM dropped after load.
    // Only assert when the driver reports a LIVE budget (VK_EXT_memory_budget); otherwise the
    // snapshot is total-only and can't move (still printed above for the record).
    if out1.live {
        assert!(
            out1.avail_after < out1.avail_before,
            "Vulkan{} available VRAM did not drop ({} -> {}) — weights/KV did not land on it",
            out1.dev,
            out1.avail_before,
            out1.avail_after
        );
    }
}

// ─── Multi-GPU PIPELINE (layer-split): correctness = single-device-identical ──────────────────
//
// Splits ONE model's transformer layers across TWO physical GPUs (layers [0..k) on device A,
// [k..N) on device B), each layer's weights + KV resident on its device, the residual hidden state
// handed across the boundary (P2P dma-buf when available, else host-bounce). The KEY correctness
// claim: the split forward is BIT-IDENTICAL to the SAME model run on ONE device.
//
// The reference is the pipeline path itself on a SINGLE device (`[d0]`): identical runner code path
// (host-embed + static execute — see `PipelineBackend::capabilities`), with NO cut/handoff. Only
// the split + cross-device handoff differs between the two runs, so identical output ids prove the
// mechanism is exactly single-device. (Comparing against the fast production path instead would mix
// in the record-once-replay `_dyn`-kernel ULP noise — see `Graph::no_decode_replay` — a different
// axis than the split we're validating here.)
//
// Also demonstrated: coherent greedy output across both devices, and the per-device placement
// (printed) landing distinct physical GPUs. `#[ignore]` + self-skips below 2 Vulkan devices. Run:
//   INFR_TEMP=0 cargo test --release -p infr-llama --test cpu_backend \
//     pipeline_matches_single_device -- --include-ignored --nocapture
#[test]
#[ignore = "requires TWO Vulkan GPUs: run with --include-ignored on a multi-GPU box"]
fn pipeline_matches_single_device() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let Some(devs) = vulkan_gpus() else {
        return;
    };
    if devs.len() < 2 {
        infr_testkit::note_skip(&format_args!(
            "pipeline_matches_single_device needs >=2 Vulkan devices (found {})",
            devs.len()
        ));
        return;
    }
    let _tlk = test_serial_lock();

    // No <think> span, so the answer settles within `n` tokens. A VALUE on this model's own
    // config (`sampling.think`), not a process-wide variable.
    let model = model_cfg(&path, |c| c.sampling.think = false);
    let prompt = model
        .render_chat("What is the capital of France? Reply with just the city name.")
        .expect("render");
    let enc = model.encode(&prompt).expect("encode");
    let n = 24;
    let d0 = devs[0].index;
    let d1 = devs[1].index;

    // Reference: the SAME pipeline runner path on ONE device (no split, no handoff).
    eprintln!("\n[pipeline] reference: single-device [Vulkan{d0}]");
    let ref_ids = model
        .generate_pipeline_ids(&[d0], &enc, n, |_| {})
        .expect("single-device pipeline gen");

    // Split across BOTH devices — layers [0..k) on Vulkan{d0}, [k..N) on Vulkan{d1}.
    eprintln!("[pipeline] split: [Vulkan{d0}, Vulkan{d1}]");
    let split_ids = model
        .generate_pipeline_ids(&[d0, d1], &enc, n, |_| {})
        .expect("two-device pipeline gen");

    // BIT-IDENTICAL: the split produces the exact same token ids as single-device.
    assert_eq!(
        ref_ids, split_ids,
        "layer-split output diverged from single-device — the cross-device handoff is not \
         value-preserving"
    );

    // Coherent greedy output across the two-device split.
    let text = model.decode(&split_ids).expect("decode split ids");
    eprintln!("[pipeline] split output: {text:?}");
    assert!(
        text.contains("Paris"),
        "two-device split output not coherent: {text:?}"
    );

    // Distinct physical devices actually held the two halves.
    assert_ne!(
        devs[0].name, devs[1].name,
        "the two devices must be distinct physical GPUs"
    );
    eprintln!(
        "[pipeline] PASS — {}-token split across Vulkan{d0} ({}) + Vulkan{d1} ({}) is \
         token-identical to single-device",
        split_ids.len(),
        devs[0].name,
        devs[1].name,
    );
}

// ─── Multi-GPU TENSOR PARALLELISM: correctness = single-device-identical ──────────────────────
//
// Shards EACH transformer layer's weight matrices across TWO physical GPUs (column-parallel
// q/k/v/gate/up, row-parallel o/down; KV sharded by head), each device computing its shard and the
// partials all-reduced (P2P dma-buf) per attention + per FFN. The KEY correctness claim: the sharded
// forward equals the same model run WITHOUT a split.
//
// The reference is the TP path itself on a SINGLE rank (`[d0]`, world=1): the lowering is the
// identity (shard factor 1, no all-reduce), the same runner code path (host-embed + static execute),
// so it exercises exactly the single-device compute. The two-rank run adds the weight shard + the
// per-layer all-reduce. Ideally token-identical; the O/down all-reduce reassociates the reduction vs
// a single wide GEMV, so a mismatch (if any) must stay at reduction-order tolerance — asserted as
// token-identity, which greedy decode over a small model holds in practice. Run:
//   INFR_TEMP=0 cargo test --release -p infr-llama --test cpu_backend \
//     tensor_parallel_matches_single_device -- --include-ignored --nocapture
#[test]
#[ignore = "requires TWO Vulkan GPUs: run with --include-ignored on a multi-GPU box"]
fn tensor_parallel_matches_single_device() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let Some(devs) = vulkan_gpus() else {
        return;
    };
    if devs.len() < 2 {
        infr_testkit::note_skip(&format_args!(
            "tensor_parallel_matches_single_device needs >=2 Vulkan devices (found {})",
            devs.len()
        ));
        return;
    }
    let _tlk = test_serial_lock();

    // No <think> span, so the answer settles within `n` tokens. A VALUE on this model's own
    // config (`sampling.think`), not a process-wide variable.
    let model = model_cfg(&path, |c| c.sampling.think = false);
    let prompt = model
        .render_chat("What is the capital of France? Reply with just the city name.")
        .expect("render");
    let enc = model.encode(&prompt).expect("encode");
    let n = 24;
    let d0 = devs[0].index;
    let d1 = devs[1].index;

    // Reference: the SAME TP runner path on ONE rank (identity lowering, no shard, no all-reduce).
    eprintln!("\n[tp] reference: single-rank [Vulkan{d0}]");
    let ref_ids = model
        .generate_tp_ids(&[d0], &enc, n, |_| {})
        .expect("single-rank tp gen");

    // Shard each layer's weights across BOTH devices, all-reduce per attention + per FFN.
    eprintln!("[tp] 2-way weight split: [Vulkan{d0}, Vulkan{d1}]");
    let split_ids = model
        .generate_tp_ids(&[d0, d1], &enc, n, |_| {})
        .expect("two-rank tp gen");

    assert_eq!(
        ref_ids, split_ids,
        "tensor-parallel output diverged from single-device beyond reduction-order tolerance — the \
         weight shard / all-reduce is not summing the same partial products"
    );

    // Coherent greedy output across the two-device shard.
    let text = model.decode(&split_ids).expect("decode split ids");
    eprintln!("[tp] split output: {text:?}");
    assert!(
        text.contains("Paris"),
        "two-device tensor-parallel output not coherent: {text:?}"
    );
    assert_ne!(
        devs[0].name, devs[1].name,
        "the two devices must be distinct physical GPUs"
    );
    eprintln!(
        "[tp] PASS — {}-token 2-way weight split across Vulkan{d0} ({}) + Vulkan{d1} ({}) matches \
         single-device",
        split_ids.len(),
        devs[0].name,
        devs[1].name,
    );
}

// Expert parallelism (MoE): a 2-device EXPERT split must produce the SAME tokens as the single-device
// MoE. The reference is the EP path itself on a SINGLE rank (`[d0]`, world=1): the band is the whole
// expert set (the id remap is the identity, no all-reduce), the same runner path (host-embed + static
// execute), so it exercises single-device expert compute. The two-rank run splits the stacked expert
// banks across the devices (each holds ~half the experts), routes GLOBALLY on the replicated router,
// computes only its band, and all-reduces the partial MoE outputs per layer. Ideally token-identical;
// the cross-rank sum reassociates the per-expert weighted accumulate vs a single-device accumulate, so
// a mismatch (if any) must stay at reduction-order tolerance — asserted as token-identity, which
// greedy decode holds in practice. `moe.small_m = 64` forces the id-indexed small-m
// expert path for both the short prefill and decode so the run is deterministic and light. Run:
//   INFR_TEMP=0 cargo test --release -p infr-llama --test cpu_backend \
//     expert_parallel_matches_single_device -- --include-ignored --nocapture
#[test]
#[ignore = "requires TWO Vulkan GPUs + the Qwen3-30B-A3B MoE model: run with --include-ignored on a multi-GPU box"]
fn expert_parallel_matches_single_device() {
    let path = need_model!(qwen3moe_30b(), "Qwen3-30B-A3B");
    let Some(devs) = vulkan_gpus() else {
        return;
    };
    if devs.len() < 2 {
        infr_testkit::note_skip(&format_args!(
            "expert_parallel_matches_single_device needs >=2 Vulkan devices (found {})",
            devs.len()
        ));
        return;
    }
    // The single-rank reference holds the whole model on the first device, so each device the run
    // uses is priced at the whole model, not its share of the split.
    for dev in &devs[..2] {
        if let Err(why) = device_room(dev, &path) {
            infr_testkit::note_skip(&format_args!(
                "expert_parallel_matches_single_device: Qwen3-30B-A3B {why}"
            ));
            return;
        }
    }
    let _tlk = test_serial_lock();
    // Force the id-indexed small-m expert path for both prefill and decode (light + deterministic),
    // and drop the <think> span so the answer settles within `n` tokens.
    // A VALUE on this model's own `Config`: the EP backends are opened by `SeamModel` through
    // `VulkanBackend::new_on_with`, so the `moe.small_m` tuning entry reaches the EP backends
    // without an env write (closing the recorded R7 exception); `sampling.think` joined it
    // later, when `infr-chat`'s renderer stopped reading the environment.
    let model = model_cfg(&path, |c| {
        c.kernels.vulkan.tune.pin("moe.small_m", "64");
        c.sampling.think = false;
    });
    let prompt = model
        .render_chat("What is the capital of France? Reply with just the city name.")
        .expect("render");
    let enc = model.encode(&prompt).expect("encode");
    let n = 16;
    let d0 = devs[0].index;
    let d1 = devs[1].index;

    // Reference: the SAME EP runner path on ONE rank (whole-band identity, no shard, no all-reduce).
    eprintln!("\n[ep] reference: single-rank [Vulkan{d0}]");
    let ref_ids = model
        .generate_ep_ids(&[d0], &enc, n, |_| {})
        .expect("single-rank ep gen");
    // The reference held the whole model on `d0`, where the split puts half of it again.
    settle_freed_vram(Some(d0));

    // Split the experts across BOTH devices, all-reduce the partial MoE output per layer.
    eprintln!("[ep] 2-way expert split: [Vulkan{d0}, Vulkan{d1}]");
    let split_ids = model
        .generate_ep_ids(&[d0, d1], &enc, n, |_| {})
        .expect("two-rank ep gen");

    assert_eq!(
        ref_ids, split_ids,
        "expert-parallel output diverged from single-device beyond reduction-order tolerance — the \
         expert shard / band remap / all-reduce is not summing the same weighted expert products"
    );

    // Coherent greedy output across the two-device expert shard.
    let text = model.decode(&split_ids).expect("decode split ids");
    eprintln!("[ep] split output: {text:?}");
    assert!(
        text.contains("Paris"),
        "two-device expert-parallel output not coherent: {text:?}"
    );
    assert_ne!(
        devs[0].name, devs[1].name,
        "the two devices must be distinct physical GPUs"
    );
    eprintln!(
        "[ep] PASS — {}-token 2-way EXPERT split across Vulkan{d0} ({}) + Vulkan{d1} ({}) matches \
         single-device",
        split_ids.len(),
        devs[0].name,
        devs[1].name,
    );
}
