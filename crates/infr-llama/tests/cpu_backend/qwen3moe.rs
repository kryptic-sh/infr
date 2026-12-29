//! Qwen3-MoE goldens and the paged expert cache.

use super::*;

/// qwen3moe (routed-expert Op::MoeFfn) through the Vulkan seam, batched GPU-routed prefill. The
/// batched FFN runs int8 dp4a expert GEMMs (each parity-tested at the inherent ~2e-2 activation-
/// quant tolerance) — a numeric path the f32 CPU oracle can diverge from on a near-tie greedy
/// pick, so per the repo convention this locks its OWN golden (deterministic + read for
/// coherence; refresh with INFR_BLESS=1) instead of comparing token-for-token.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_golden_qwen3moe() {
    let path = need_model!(qwen3moe_30b(), "Qwen3-30B-A3B");
    need_resident_room!(path, "Qwen3-30B-A3B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let rendered = model
        .render_chat("What is 2+2? Answer briefly.")
        .expect("render chat");
    let out = model
        .generate_dense_vulkan(&rendered, 8)
        .expect("vulkan seam gen");
    let h = fnv1a(&out);
    if infr_testkit::switch("INFR_BLESS", std::env::var_os("INFR_BLESS")) == Some(true) {
        println!("qwen3moe seam golden: 0x{h:016x}  // {out:?}");
    } else {
        // Refreshed post-e38becc: the Q6_K mmq nibble-map fix corrected this model's batched
        // expert-GEMM output (its Q4_K_M ships Q6_K ffn_down banks) — the old hash locked the
        // buggy kernel's text. New output verified coherent + q6k parity-proven vs the host
        // reference (nc_gemm_parity random banks).
        assert_eq!(
            h, 0xe2ed327ed3301524,
            "qwen3moe seam golden changed\n  out: {out:?}"
        );
    }
}

// ─── Qwen3-MoE (routed experts) ─────────────────────────────────────────────────

// Captured + verified coherent (qwen3moe: routed-expert FFN, ~3B active of 30B).
// Re-blessed 2026-07-05 for the whole-call int8 MoE gate (multi-row PREFILL calls now run the
// int8-activation fast path in every bucket — a deliberate numeric-regime change; see
// the staged-MoE `int8_ok` doc). Verified coherent ("<think>\nOkay, the user is asking, \"The
// capital of France is\". I need to provide the correct answer.") — re-blessed for the
// attention-SIMD reassociation (numerics policy: match-or-beat llama.cpp CPU precision).
// Since `infr_core::math` (2026-11-17) Windows and Linux give the same text, the one Windows
// gave before. Re-blessed 2026-11-18 for the int8 activation split (`docs/internals/cpu-activations.md`):
// the quoted question now ends in "is..." where it ended in "is"; identical natively on Windows
// and under WSL. Re-blessed the same day when one-row `Op::MoeFfn` (every decode step) moved
// onto the int8 expert kernels: the text forks after "is...\"", which is now followed by "and then
// it cuts off. I need", and stays coherent. The same hash under WSL (checked 2026-11-19), but CI
// does not run the MoE goldens.
const QWEN3MOE_GOLDEN: &[(&str, usize, u64)] =
    &[("The capital of France is", 24, 0xa68ab7f4d15ad931)];

/// CPU-only: qwen3moe golden-hash lock (the Op::MoeFfn routed-expert path). 30B but only `n_used`
/// experts run per token; still slow on CPU, so a single short case.
#[test]
#[ignore = "needs Qwen3-30B-A3B in the HF cache"]
fn cpu_golden_qwen3moe() {
    let path = need_model!(qwen3moe_30b(), "Qwen3-30B-A3B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, QWEN3MOE_GOLDEN);
}

/// Paged MoE expert cache (`infr_vulkan::pager`, wired into the seam via `INFR_CACHE`):
/// forces the paged path on this model and asserts the greedy output is IDENTICAL,
/// token-for-token, to both the all-resident GPU run and the CPU reference.
///
/// Qwen3-30B-A3B-Q4_K_M's `ffn_down_exps` bank is NOT uniformly quantized (this unsloth-dynamic
/// quant bumps a subset of layers' down-projection to Q6_K for quality — verified via the GGUF
/// tensor directory) — a fixed-byte-per-slot arena can't hold experts of different byte sizes, a
/// real corruption this task's paged-execution work tripped over and root-caused (a fixed-size
/// arena slot combined with a per-dtype element→byte conversion silently misaligns any non-first
/// slot holding a different-dtype expert). The pager now splits such a role into one arena POOL
/// per (role, per-expert byte size) — see `infr_vulkan::pager`'s MoE-session doc — so this test
/// exercises REAL mixed-dtype paged execution (the down role resolves through two pools), on top
/// of what `gpu_seam_paged_moe_matches_scout_oracle` proves for the uniform split-bank shape.
///
/// `INFR_UBATCH=1`: pins every prefill chunk to rows=1, so EVERY MoeFfn call on the GPU — resident
/// and paged alike — takes the small-m id-indexed dequant GEMV path (exact f32-equivalent math;
/// the production CPU quantizes expert activations to int8 at every row count). Without it
/// the resident run would default to the BATCHED int8-dp4a prefill path (Q4_K_M is mmq-eligible) —
/// a coarser-precision route that `gpu_seam_golden_qwen3moe`'s own doc notes CAN diverge from the
/// f32 CPU oracle on a near-tie greedy pick, which would make any divergence here ambiguous
/// (quantization noise vs a real bug).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_paged_moe_matches_resident_and_cpu() {
    let path = need_model!(qwen3moe_30b(), "Qwen3-30B-A3B");
    let mut _tlk = test_serial_lock();
    let n = 8usize;

    // `device.ubatch = 1` pins every prefill chunk to rows=1 (see the doc above). `paging.cache`
    // is resolved once per model at placement, so the resident and paged runs are two models
    // differing in exactly that one field — which is the point of the config being a value.
    let pin_ubatch = |c: &mut infr_llama::EngineConfig| {
        c.device.ubatch = Some(1);
        c.device.ubatch_specified = true;
    };
    let model = model_cfg(&path, pin_ubatch);
    let rendered = model
        .render_chat("What is 2+2? Answer briefly.")
        .expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");

    let mut cpu_ids = Vec::new();
    model
        .generate_cpu_ids(&prompt_ids, n, |id| cpu_ids.push(id))
        .expect("cpu gen");

    // Where a resident copy would starve a unified-memory host (`resident_room`), the paged run
    // is held to the CPU reference alone: it needs no device copy, and it is independent of the
    // pager, so the paged leg keeps a real bar.
    let resident_ids = match resident_room(&path) {
        Ok(()) => {
            let mut ids = Vec::new();
            model
                .generate_vulkan_ids(&prompt_ids, n, |id| ids.push(id))
                .expect("resident gpu gen");
            settle_freed_vram(None);
            Some(ids)
        }
        Err(why) => {
            infr_testkit::note_skip(&format_args!(
                "the all-resident leg (the paged run is compared with the CPU reference \
                 only, which can split from the GPU on a near tie), Qwen3-30B-A3B {why}"
            ));
            None
        }
    };

    // 0.05 GB is far below what even ONE Q4_K_M expert layer's gate+up+down banks need — guarantees
    // real eviction pressure across the model's 48 MoE layers.
    let paged = model_cfg(&path, |c| {
        pin_ubatch(c);
        c.paging.cache = Some(infr_core::SizeSpec::Bytes(50 * 1024 * 1024));
        // `paging.stats`: the pager's hit/miss/eviction report, on the PAGED model only. A value
        // on this model's config (`VulkanBackend::new_with` hands it to the pager
        // sessions), so it no longer has to be an env write the resident run above would also see.
        c.paging.stats = true;
    });
    let mut paged_ids = Vec::new();
    paged
        .generate_vulkan_ids(&prompt_ids, n, |id| paged_ids.push(id))
        .expect("paged gpu gen");

    let resident_ok = resident_ids.is_some();
    if let Some(resident_ids) = resident_ids {
        assert_eq!(
            paged_ids, resident_ids,
            "paged MoE diverged from the all-resident GPU run"
        );
    }
    assert_eq!(
        paged_ids,
        cpu_ids,
        "paged MoE diverged from the CPU reference{}",
        if resident_ok {
            ""
        } else {
            " (no resident run to compare: it was skipped)"
        }
    );
}

/// Promotion end to end: a session whose experts the automatic placement had to page — forced by a
/// test-owned ballast allocation, not by `paging.cache`, which disarms promotion — promotes a layer
/// at the safe point once the ballast is dropped and the driver reports the memory released, and
/// the promoted run decodes the same ids as the all-resident run.
///
/// The ballast is a live `Activations` buffer on a second backend, so it counts in the driver's
/// usage exactly as another process's memory would (and never in this session's activation peak).
/// `INFR_UBATCH=1` pins both legs to the same expert kernels, as in
/// `gpu_seam_paged_moe_matches_resident_and_cpu`: without it the resident run takes the batched
/// int8 prefill path the paged run cannot, and a near-tie divergence would be ambiguous.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU and Qwen3-30B-A3B: run with --include-ignored on a GPU box"]
fn gpu_moe_promotes_a_layer_after_the_ballast_frees() {
    use infr_core::backend::{Backend as _, BufferUsage};

    let path = need_model!(qwen3moe_30b(), "Qwen3-30B-A3B");
    need_resident_room!(path, "Qwen3-30B-A3B");
    let mut _tlk = test_serial_lock();
    let n = 8usize;

    let pin_ubatch = |c: &mut infr_llama::EngineConfig| {
        c.device.ubatch = Some(1);
        c.device.ubatch_specified = true;
    };
    let model = model_cfg(&path, pin_ubatch);
    let rendered = model
        .render_chat("What is 2+2? Answer briefly.")
        .expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");

    // The reference: no ballast, so the automatic placement keeps every expert bank resident.
    let mut resident_ids = Vec::new();
    model
        .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
        .expect("resident gpu gen");
    settle_freed_vram(None);

    // Ballast most of the card so the placement has to page every expert layer, leaving only what
    // the resident dense part, the KV cache and the pager's arena floor need.
    const LEAVE: u64 = 8 << 30;
    let mut ballast_cfg = env_cfg();
    ballast_cfg.kernels.vulkan.pipeline_cache_disk = false;
    let ballast_be = infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(ballast_cfg))
        .expect("ballast backend");
    let caps = ballast_be.capabilities();
    if caps.unified_memory {
        infr_testkit::note_skip(&"promotion has no separate VRAM on a unified-memory device");
        return;
    }
    let reading = ballast_be.vram();
    if !reading.live {
        infr_testkit::note_skip(
            &"no live VRAM budget (VK_EXT_memory_budget absent), so no room to measure",
        );
        return;
    }
    let ballast_bytes = reading.alloc_room().saturating_sub(LEAVE);
    assert!(
        ballast_bytes > 1 << 30,
        "only {} GiB allocatable: a ballast this test can tell apart needs more than 1 GiB",
        reading.alloc_room() >> 30
    );
    // One buffer may not span `maxStorageBufferRange` (4 GiB on the cards this runs on), so the
    // ballast is a set of chunks. The last one takes the remainder, so the free figure lands where
    // `LEAVE` says it does.
    const BALLAST_CHUNK: u64 = 1 << 30;
    let mut ballast = Vec::new();
    let mut left = ballast_bytes;
    while left > 0 {
        let want = left.min(BALLAST_CHUNK);
        ballast.push(
            ballast_be
                .alloc_uninit(want as usize, BufferUsage::Activations)
                .unwrap_or_else(|e| panic!("ballast allocation of {want} bytes: {e}")),
        );
        left -= want;
    }

    let mut session = model.vulkan_session(4096).expect("session");
    let first = model
        .generate_vulkan_session_ids(&mut session, &prompt_ids, n, |_| {})
        .expect("paged gpu gen");
    let paged_before = session.paged_expert_layers();
    assert!(
        paged_before > 0,
        "the ballast did not force the experts through the pager"
    );

    // Free the ballast, wait for the driver's figure to land, and generate once more: the safe
    // point at the end of that call promotes the first layer the room freed since load holds.
    drop(ballast);
    drop(ballast_be);
    settle_freed_vram(None);
    let second = model
        .generate_vulkan_session_ids(&mut session, &prompt_ids, n, |_| {})
        .expect("promoting gpu gen");
    let paged_after = session.paged_expert_layers();
    assert!(
        paged_after < paged_before,
        "no layer was promoted: {paged_before} expert layers paged before, {paged_after} after"
    );

    assert_eq!(
        first, resident_ids,
        "the paged run diverged from the all-resident run"
    );
    assert_eq!(
        second, resident_ids,
        "the promoted run diverged from the all-resident run"
    );
}

/// The paged MoE cache with its THIRD tier engaged (`paging.dram`): a routed expert that misses the
/// VRAM arena is read from the host arena, and from the model file when that misses too — one block
/// per expert, at its own file offset inside the bank, instead of the whole bank being faulted in
/// through the mapping.
///
/// Token identity against the all-resident run is the bar, as in
/// `gpu_seam_paged_moe_matches_resident_and_cpu`. Both budgets are forced far below one layer's
/// banks, so neither tier holds its working set and experts are genuinely re-read into recycled
/// slots — the case where a wrong slot or a wrong file offset yields plausible garbage rather than
/// an error.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_paged_moe_host_tier_matches_resident() {
    let path = need_model!(qwen3moe_30b(), "Qwen3-30B-A3B");
    need_resident_room!(path, "Qwen3-30B-A3B");
    let mut _tlk = test_serial_lock();
    let n = 8usize;

    let pin_ubatch = |c: &mut infr_llama::EngineConfig| {
        c.device.ubatch = Some(1);
        c.device.ubatch_specified = true;
    };
    let model = model_cfg(&path, pin_ubatch);
    let rendered = model
        .render_chat("What is 2+2? Answer briefly.")
        .expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");

    let mut resident_ids = Vec::new();
    model
        .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
        .expect("resident gpu gen");

    settle_freed_vram(None);
    let tiered = model_cfg(&path, |c| {
        pin_ubatch(c);
        c.paging.cache = Some(infr_core::SizeSpec::Bytes(50 * 1024 * 1024));
        c.paging.dram = Some(infr_core::SizeSpec::Bytes(256 * 1024 * 1024));
        c.paging.stats = true;
    });
    let mut tiered_ids = Vec::new();
    tiered
        .generate_vulkan_ids(&prompt_ids, n, |id| tiered_ids.push(id))
        .expect("tiered gpu gen");

    assert_eq!(
        tiered_ids, resident_ids,
        "the MoE host tier diverged from the all-resident GPU run"
    );

    // The UNIFIED-memory shape: no host cache at all, every expert read from disk straight into
    // the staging ring (`HostPager::fill` from `MoePagerSession::stage_role`'s arena-less arm, on a
    // VRAM miss only). A unified device takes this automatically because its streaming arena is
    // already GPU-accessible RAM; `paging.dram_bypass` is what lets it be exercised HERE, on a
    // discrete GPU, which is the only hardware available to test it on. Without this leg that path
    // would ship with no coverage whatsoever.
    let bypass = model_cfg(&path, |c| {
        pin_ubatch(c);
        c.paging.cache = Some(infr_core::SizeSpec::Bytes(50 * 1024 * 1024));
        c.paging.dram_bypass = true;
        c.paging.stats = true;
    });
    let mut bypass_ids = Vec::new();
    bypass
        .generate_vulkan_ids(&prompt_ids, n, |id| bypass_ids.push(id))
        .expect("dram-bypass gpu gen");
    assert_eq!(
        bypass_ids, resident_ids,
        "the arena-less (unified-memory) MoE path diverged from the all-resident GPU run"
    );
}
