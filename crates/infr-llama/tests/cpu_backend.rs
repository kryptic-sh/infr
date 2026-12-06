//! Generation goldens for both backends: a plain-text prompt is rendered through the model's jinja
//! chat template, generated greedily, and a stable FNV-1a of the output is locked. The CPU goldens
//! run the backend-agnostic compute Graph on the CPU reference backend (no GPU); the GPU goldens run
//! the production Vulkan path. Both are captured with `INFR_BLESS=1` and read for coherence.
//!
//! A test whose model the `cpu-goldens` CI job downloads runs by default and self-skips (printing a
//! `skip:` line, via `need_model!`) where that GGUF is absent. Every other model-gated test is
//! `#[ignore = "needs <model> …"]`: no CI job has its model, so running it by default would only
//! ever count an early `return` as a pass. Run those with `--include-ignored` where the models are
//! cached — each still self-skips if its own GGUF is missing:
//!   INFR_TEMP=0 cargo test --release -p infr-llama --test cpu_backend -- \
//!     --include-ignored --nocapture

#[path = "support/hostroom.rs"]
mod hostroom;
#[path = "support/placement_room.rs"]
mod placement_room;
#[path = "support/row_identity.rs"]
mod row_identity;
#[path = "support/vram_settle.rs"]
mod vram_settle;

use infr_core::WeightSource;
use std::path::PathBuf;

/// Locate a cached GGUF `<file>` in the HF Hub cache — found the way `infr` finds it, so
/// `HF_HOME` and friends apply and Windows (no `$HOME`) works — or `None` if it isn't downloaded
/// (the test self-skips). `repo` is the HF id with `/` → `--`.
fn find_gguf(repo: &str, file: &str) -> Option<PathBuf> {
    infr_hub::Store::discover().ok()?.snapshot_file(repo, file)
}

/// Resolve a model path or self-skip the test (it runs only when the GGUF is present). With
/// `INFR_TEST_REQUIRE_MODELS` set (the CI golden jobs set it), a missing model FAILS the test
/// instead, naming it: a skip passes, so a wrong cache path or a failed download would otherwise
/// report green without running anything.
macro_rules! need_model {
    ($opt:expr, $what:expr) => {
        match $opt {
            Some(p) => p,
            None => {
                assert!(
                    std::env::var_os("INFR_TEST_REQUIRE_MODELS").is_none(),
                    "{} is not in the HF cache, and INFR_TEST_REQUIRE_MODELS requires it",
                    $what
                );
                eprintln!("skip: {} not in the HF cache", $what);
                return;
            }
        }
    };
}

/// The model at `path`'s size on disk, summed over every shard of a split GGUF (opening any one
/// shard opens the whole set).
fn model_file_bytes(path: &std::path::Path) -> u64 {
    infr_gguf::Gguf::open(path)
        .expect("open gguf")
        .shard_handles()
        .iter()
        .map(|h| h.stamp.len)
        .sum()
}

/// [`hostroom::host_room`] for a `model_bytes` model on `dev`, with the reason naming the device.
/// The unified flag is the device listing's `integrated`, the same device-type test the Vulkan
/// backend sets `Capabilities::unified_memory` from, so nothing is allocated before the decision.
fn device_room(dev: &infr_vulkan::DeviceInfo, model_bytes: u64) -> Result<(), String> {
    hostroom::host_room(dev.integrated, model_bytes)
        .map_err(|why| format!("{why}, on Vulkan{} ({})", dev.index, dev.name))
}

/// [`device_room`] for the model at `path` on the device these tests load on (`INFR_DEV`, else the
/// default pick). A device listing that fails decides nothing: the load reports that failure
/// itself, as it did before this check.
fn resident_room(path: &std::path::Path) -> Result<(), String> {
    let cfg = env_cfg();
    let Some(dev) = infr_vulkan::VulkanBackend::enumerate_devices(&cfg)
        .ok()
        .and_then(|devs| devs.into_iter().find(|d| d.is_default_pick))
    else {
        return Ok(());
    };
    device_room(&dev, model_file_bytes(path))
}

/// Self-skip a test that needs the model at `$path` loaded when [`resident_room`] says the device
/// cannot hold it without starving the host, printing the reason as a `skip:` line.
macro_rules! need_resident_room {
    ($path:expr, $what:expr) => {
        if let Err(why) = resident_room(&$path) {
            eprintln!("skip: {} {why}", $what);
            return;
        }
    };
}

/// Wait until the memory the GPU runs before this point freed has landed in the driver's figure
/// for device `dev` (`None`: the device these tests load on, `INFR_DEV` else the default pick).
///
/// Every Vulkan run a `SeamModel` makes (`generate_vulkan_ids`, a `vulkan_session`) opens a
/// backend of its own and frees all of it when that backend drops, but the driver goes on counting
/// the freed memory for a while ([`vram_settle::settled_use`]). A run opened at once is placed
/// and admitted beside it: an explicit `paging.cache` arena is refused by the allocation guard,
/// and an automatic placement pages what it would have held resident. So a test that runs a large
/// model on the GPU twice in a row calls this between the two. A device that does not open
/// decides nothing: the next run reports that failure itself.
fn settle_freed_vram(dev: Option<usize>) {
    if let Some(reader) = vram_reader(dev) {
        vram_settle::settled_use(reader);
    }
}

/// The backend this test process reads device `dev`'s memory in use with (`None`: the device
/// these tests load on), or `None` when no backend opens there. Opened once per device and never
/// dropped, so no reader's own release lands in a later reading (as in `vram_limit_tests`).
fn vram_reader(dev: Option<usize>) -> Option<&'static infr_vulkan::VulkanBackend> {
    type Readers = Vec<(Option<usize>, Option<&'static infr_vulkan::VulkanBackend>)>;
    static READERS: std::sync::Mutex<Readers> = std::sync::Mutex::new(Vec::new());
    let mut readers = READERS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, reader)) = readers.iter().find(|(d, _)| *d == dev) {
        return reader;
    }
    let mut cfg = env_cfg();
    // Never dropped, so its disk pipeline cache would exit with the crash tripwire armed and the
    // next process would discard the shared blob.
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let cfg = std::sync::Arc::new(cfg);
    let reader = match dev {
        Some(index) => infr_vulkan::VulkanBackend::new_on_with(index, cfg),
        None => infr_vulkan::VulkanBackend::new_with(cfg),
    };
    let reader = reader.ok().map(|b| &*Box::leak(Box::new(b)));
    readers.push((dev, reader));
    reader
}

/// Device memory a run of the model at `path` may take beyond its weights' own bytes and its
/// cache: the KV cache and activations at the short contexts these tests run, the weight-upload
/// staging ring, the resident weight arena's last partly used block, and the pager's lookup
/// tables. None of these is priced before the load, so this is a stated allowance, not a sum.
const PAGED_RUN_SLACK: u64 = 512 << 20;

/// An upper bound on the device memory a run of the model at `path` takes on the GPU with an
/// explicit `paging.cache` of `cache` bytes, from what the seam's placement allocates
/// (`vulkan_moe_binder`):
///
/// - The pager's upload ring, `infr_core::pager::ring_bytes` of the cache, taken out of it. The
///   session floors each of the ring's two halves at its largest slot, so the term is the larger
///   of the two; a slot is one expert of a bank, or for a dense model bounded by a whole layer's
///   projections (a block is one projection group of one layer).
/// - The arena: the cache left after the ring, but never more than the pageable bytes; each pool
///   is floored at a minimum slot count, which can lift it above its share, so the floors are
///   added on top. An MoE pool (one per expert role and bank size) is floored at a whole bank;
///   a dense pool at two blocks, bounded here by two of the largest layer's projections (one
///   pool per projection group, as on a model of one weight type).
/// - Everything that is not paged, resident. On a dense model the attention q and k projections
///   count as resident: a model whose loader rewrites them keeps them so, and counting them
///   resident on one that does not only raises the bound.
/// - [`PAGED_RUN_SLACK`].
fn paged_run_need(path: &std::path::Path, cache: u64) -> u64 {
    const EXPERT_BANKS: [&str; 4] = [
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_gate_up_exps.weight",
    ];
    const STREAMED: [&str; 5] = [
        "attn_v.weight",
        "attn_output.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
    ];
    let g = infr_gguf::Gguf::open(path).expect("open gguf");
    let total: u64 = g.tensors().iter().map(|t| t.nbytes as u64).sum();
    let layer_of = |name: &str| {
        name.strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .map(|(l, rest)| (l.to_string(), rest.to_string()))
    };
    let mut pageable = 0u64;
    let mut moe_pools: Vec<(String, usize)> = Vec::new();
    let mut dense_layers: std::collections::HashMap<String, u64> = Default::default();
    let mut whole_layers: std::collections::HashMap<String, u64> = Default::default();
    let mut max_expert = 0u64;
    for t in g.tensors() {
        let Some((layer, rest)) = layer_of(&t.name) else {
            continue;
        };
        if EXPERT_BANKS.contains(&rest.as_str()) {
            pageable += t.nbytes as u64;
            // The bank's outermost dimension is its expert count.
            let n_expert = t.shape.last().copied().unwrap_or(1).max(1);
            max_expert = max_expert.max((t.nbytes / n_expert) as u64);
            if !moe_pools.contains(&(rest.clone(), t.nbytes)) {
                moe_pools.push((rest, t.nbytes));
            }
        } else if STREAMED.contains(&rest.as_str()) {
            *dense_layers.entry(layer.clone()).or_default() += t.nbytes as u64;
            *whole_layers.entry(layer).or_default() += t.nbytes as u64;
        } else if rest == "attn_q.weight" || rest == "attn_k.weight" {
            *whole_layers.entry(layer).or_default() += t.nbytes as u64;
        }
    }
    let (floors, max_slot) = if moe_pools.is_empty() {
        pageable = dense_layers.values().sum();
        (
            2 * dense_layers.values().copied().max().unwrap_or(0),
            whole_layers.values().copied().max().unwrap_or(0),
        )
    } else {
        (
            moe_pools.iter().map(|&(_, bank)| bank as u64).sum(),
            max_expert,
        )
    };
    let ring = infr_core::pager::ring_bytes(cache, env_cfg().paging.ring) as u64;
    let arena = (cache.saturating_sub(ring).min(pageable) + floors).min(pageable);
    ring.max(2 * max_slot) + arena + (total - pageable) + PAGED_RUN_SLACK
}

/// The context the ERNIE tests' resident runs are priced at: they use at most this (a 512-token
/// session, or a prompt and a few dozen tokens).
const RESIDENT_CTX: usize = 512;

/// What the allocator may commit per KV buffer beyond its bytes (`KvAllocCost`'s commit rounding),
/// as a stated step per K and per V buffer in every layer; the real step is the device's and is
/// probed at backend construction, which these checks run before.
const KV_BUFFER_STEP: u64 = 2 << 20;

/// What the dense placement's own figures may exceed this test's bound by: its weight term
/// (`weight_footprint`) is the tensors' upload sizes, which the file bytes already hold, and its KV
/// and activation terms are bounded here, so this is a stated allowance for what neither prices.
const DENSE_RESIDENT_ALLOWANCE: u64 = 128 << 20;

/// An upper bound on the KV cache the placement prices for the model `cfg` at `ctx` tokens: K and V
/// at f32 in every layer at the widest head, plus [`KV_BUFFER_STEP`] per buffer.
fn kv_bound(cfg: &infr_llama::Config, ctx: usize) -> u64 {
    let head_dim = cfg.max_head_dim() as u64;
    let n_kv = cfg.max_n_kv() as u64;
    let buffers = 2 * cfg.n_layer as u64;
    buffers * (ctx as u64 * n_kv * head_dim * 4 + KV_BUFFER_STEP)
}

/// The upload staging a Vulkan load keeps live on this box (`VulkanBackend::weight_load_cost`):
/// its fixed 4 x 32 MiB host-visible ring, which `moe_expert_budget` charges beside the resident
/// weights. A device whose host-visible coherent memory is not device-local allocates no ring the
/// budget counts, so this only overstates the bound there.
const MOE_UPLOAD_STAGING: u64 = 128 << 20;

/// The room the seam's placement needs to keep the model at `path` wholly resident for a `ctx`-token
/// run, priced by the rule the placement decides with. Short of it the placement pages or streams,
/// and a test comparing with an "all-resident" run would compare with a paged one.
///
/// The weights are the model's file bytes, which hold every tensor's upload size (raw bytes padded
/// to u32, inside the file's own alignment) for the models checked here, none of them a BitNet
/// `I2S` one the loader widens. The KV cache is [`kv_bound`], whose rows are `n_kv x head_dim`
/// wide: this covers GQA/MHA attention models only, and refuses (failing the test, not pricing it
/// wrong) MLA's compressed row (deepseek2/deepseek32, `kv_lora_rank`), deepseek4's compressed
/// caches, and the recurrent state of qwen35's DeltaNet and lfm3's short convolution.
///
/// - MoE (`vulkan_moe_binder`'s automatic tier): the experts stay resident only when the room
///   covers the dense weights, the KV cache, the activation reserve,
///   [`placement_room::with_preload_weight_overhead`] on the weights, [`MOE_UPLOAD_STAGING`] and
///   [`placement_room::POST_KV_DEVICE_RESERVE`] on top of every expert (`moe_expert_budget`).
/// - Dense (`dense_placement_fits`): the weights, the KV cache and the activation reserve, plus
///   [`DENSE_RESIDENT_ALLOWANCE`].
///
/// Both price the reserve at the run's prefill chunk (`dense_act_reserve_at`), bounded here at a
/// chunk of the whole run.
fn resident_run_need(path: &std::path::Path, ctx: usize) -> u64 {
    let g = infr_gguf::Gguf::open(path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("model config");
    assert!(
        !cfg.deepseek2
            && !cfg.deepseek32
            && !cfg.deepseek4
            && cfg.kv_lora_rank == 0
            && !cfg.qwen35
            && !cfg.lfm3,
        "the KV bound and the restated activation reserve cover GQA/MHA attention models only"
    );
    let weights = model_file_bytes(path);
    let kv = kv_bound(&cfg, ctx);
    let shape = placement_room::PlainShape {
        n_ff: cfg.n_ff,
        n_embd: cfg.n_embd,
        n_head: cfg.n_head,
        head_dim: cfg.head_dim,
        head_dim_swa: cfg.head_dim_swa,
        swa_window: cfg.swa_window,
        experts: cfg.moe.map(|m| (m.n_used, m.n_ff_exp)),
    };
    let act = placement_room::dense_act_reserve_at(&shape, ctx, ctx);
    if cfg.moe.is_some() {
        // Mirrors `moe_expert_budget` + `moe_resident_load_held` (seam/mod.rs): they charge the
        // 2% pre-load weight/driver overhead, upload staging and `POST_KV_DEVICE_RESERVE` beside
        // the weights and the cache, so a change to what they charge means revisiting this.
        return placement_room::with_preload_weight_overhead(weights)
            + kv
            + act
            + MOE_UPLOAD_STAGING
            + placement_room::POST_KV_DEVICE_RESERVE;
    }
    weights + kv + act + DENSE_RESIDENT_ALLOWANCE
}

/// What the allocation guard on the device these tests load on would still admit to a run's own
/// backend ([`hostroom::opened_room`]), read once memory freed before this point has landed, and
/// the device's name.
struct VramRoom {
    room: u64,
    device: String,
}

/// `f` on a backend opened as a run's would be, beside the reader that stays open through the run
/// ([`vram_settle::on_fresh_backend`]), or `None` when either does not open: a device that does
/// not open decides nothing, and the load reports that failure itself.
fn on_run_backend<T>(f: impl FnOnce(&infr_vulkan::VulkanBackend) -> T) -> Option<T> {
    vram_settle::on_fresh_backend(
        vram_reader(None)?,
        || infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(env_cfg())).ok(),
        f,
    )
}

impl VramRoom {
    /// The reading now ([`on_run_backend`]), or `None` when no backend opens on the device.
    fn now() -> Option<Self> {
        let r = on_run_backend(hostroom::opened_room)?;
        Some(Self {
            room: r.room,
            device: r.device,
        })
    }

    /// [`hostroom::device_verdict`] for a run taking up to `need` bytes, with the reason naming
    /// the device.
    fn admits(&self, need: u64) -> Result<(), String> {
        hostroom::device_verdict(need, self.room)
            .map_err(|why| format!("{why}, on {}", self.device))
    }
}

/// [`VramRoom::admits`] on a reading taken now; `Ok` when no reading can be taken.
fn vram_room(need: u64) -> Result<(), String> {
    VramRoom::now().map_or(Ok(()), |r| r.admits(need))
}

/// The device-memory verdict ([`VramRoom::admits`] on [`paged_run_need`]) of each of a test's
/// explicit cache legs, given as `(leg, cache)`, so a test runs the legs that fit and skips the
/// rest. `None`, with a `skip:` line naming every leg's reason, when none fits: the test then
/// skips whole. Every leg is admitted when no reading can be taken.
fn cache_legs_room(
    path: &std::path::Path,
    what: &str,
    legs: &[(&str, u64)],
) -> Option<Vec<Result<(), String>>> {
    let Some(room) = VramRoom::now() else {
        return Some(vec![Ok(()); legs.len()]);
    };
    let verdicts: Vec<_> = legs
        .iter()
        .map(|&(_, cache)| room.admits(paged_run_need(path, cache)))
        .collect();
    if verdicts.iter().all(Result::is_err) {
        let why: Vec<String> = legs
            .iter()
            .zip(&verdicts)
            .filter_map(|((leg, _), v)| v.as_ref().err().map(|e| format!("{leg}: {e}")))
            .collect();
        eprintln!(
            "skip: {what}: no explicit cache leg fits ({})",
            why.join("; ")
        );
        return None;
    }
    Some(verdicts)
}

/// Self-skip a test whose run needs up to `$need` bytes of device memory when [`vram_room`] says
/// the device cannot allocate them, printing the reason as a `skip:` line.
macro_rules! need_vram_room {
    ($need:expr, $what:expr) => {
        if let Err(why) = vram_room($need) {
            eprintln!("skip: {} {why}", $what);
            return;
        }
    };
}

/// [`hostroom::resident_device_verdict`] for the model at `path` on a reading taken now
/// ([`on_run_backend`]), with the reason naming the device; `Ok` when no reading can be taken.
fn resident_vram_room(path: &std::path::Path) -> Result<(), String> {
    let bytes = model_file_bytes(path);
    on_run_backend(|vk| {
        hostroom::resident_device_verdict(vk, bytes).map_err(|why| {
            format!(
                "{why}, on {}",
                infr_core::backend::Backend::capabilities(vk).name
            )
        })
    })
    .unwrap_or(Ok(()))
}

/// Self-skip a test with a resident run of the model at `$path` when [`resident_vram_room`] says
/// the device cannot hold even its floor, printing the reason as a `skip:` line.
macro_rules! need_resident_vram {
    ($path:expr, $what:expr) => {
        if let Err(why) = resident_vram_room(&$path) {
            eprintln!("skip: {} {why}", $what);
            return;
        }
    };
}

/// Serialize the model-gated GPU tests against each other.
///
/// No test in this file drives a knob through the environment any more — the last one,
/// `INFR_NO_THINK`, became a `sampling.no_think` VALUE on the model's own config (see
/// [`model_cfg`]). What is left is the GPU: these tests upload whole models and open device
/// sessions, and cargo runs a binary's tests in parallel, so several of them racing for the same
/// device is a VRAM problem, not a configuration one.
///
/// So this is a plain, LOCAL mutex, not `infr_core::test_env::EnvGuard` — that module existed
/// to serialize *and restore* environment mutations, and with nothing left to restore anywhere in
/// the tree it was deleted. Poison-tolerant, so a failing test does not cascade-poison the rest;
/// not re-entrant, so take it exactly once per test.
fn test_serial_lock() -> std::sync::MutexGuard<'static, ()> {
    static GPU_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU_SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Load a model on an EXPLICIT engine configuration: `kv.*`, `spec.*`,
/// `sampling.*`, `device.ubatch*` and `paging.cache` are a VALUE this test hands to
/// `SeamModel::load_with`, not a process-global the next test can observe — and, just as
/// importantly, not one this test can INHERIT (an ambient `INFR_TEMP=0.6` in the developer's shell
/// used to change a golden's output; starting from `EngineConfig::default()` makes that impossible).
///
/// This is what replaced the `env.set("INFR_TEMP", "0")` / `env.set("INFR_KV_TYPE_K", …)` pattern
/// throughout this file. `test_serial_lock` is now taken ONLY to serialise the GPU tests against
/// each other; no test in this file sets a knob through the environment any more.
/// `INFR_MOE_SMALL_M` and `INFR_PAGER_STATS` came off it in a later pass; `INFR_SEAM_NO_REPLAY`'s
/// Vulkan half and `INFR_I8_COOPMAT` in another; `INFR_NO_THINK` — the last one — in the final
/// pass of the campaign.
fn model_cfg(
    path: &std::path::Path,
    f: impl FnOnce(&mut infr_llama::EngineConfig),
) -> infr_llama::SeamModel {
    let mut cfg = env_cfg();
    f(&mut cfg);
    infr_llama::SeamModel::load_with(path, None, std::sync::Arc::new(cfg)).expect("model load")
}

/// The shipped defaults plus the environment knobs these tests honour: WHICH GPU they run on
/// (`INFR_DEV`), so a box with more than one (a dGPU beside an iGPU) can test either (unset keeps
/// the first-discrete default); `INFR_FORCE_WAVE64`, so the wave64 path AMD GCN takes can be
/// scored on an RDNA card; `INFR_CPU_OP_HASH`, so a CPU golden that differs between two
/// systems can be diffed op by op (`debug.cpu_op_hash`); `INFR_CPU_MAX_TIER`, so the goldens
/// can be run with the kernels and math slices capped at each SIMD tier (`kernels.cpu.max_tier`);
/// and `INFR_CPU_PREFILL_ROWS` / `_TOKENS` / `_SPAN`, so they can be run under a forced prefill
/// cache blocking (`kernels.cpu.prefill_*`), which must not move them.
fn env_cfg() -> infr_llama::EngineConfig {
    let env = infr_testkit::env_config();
    let mut cfg = infr_testkit::env_device_config();
    cfg.debug.cpu_op_hash = env.debug.cpu_op_hash;
    cfg.kernels.cpu.max_tier = env.kernels.cpu.max_tier;
    cfg.kernels.cpu.prefill_rows = env.kernels.cpu.prefill_rows;
    cfg.kernels.cpu.prefill_tokens = env.kernels.cpu.prefill_tokens;
    cfg.kernels.cpu.prefill_span = env.kernels.cpu.prefill_span;
    cfg
}

/// [`model_cfg`] on the shipped defaults — greedy sampling (`SamplingCfg::default()`), f16 KV, no
/// pinned prefill chunk. The `INFR_TEMP=0` guard every generation test used to take IS this.
fn model_default(path: &std::path::Path) -> infr_llama::SeamModel {
    model_cfg(path, |_| {})
}

/// A KV-format pair as a config edit — the `INFR_KV_TYPE_K`/`_V` pair, typed.
fn kv_types(cfg: &mut infr_llama::EngineConfig, k: &str, v: &str) {
    cfg.kv.type_k = infr_core::budget::parse_kv_dtype(k);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v = infr_core::budget::parse_kv_dtype(v);
    cfg.kv.type_v_specified = true;
}

/// The device-memory rule decides without a GPU: a run fits exactly at the room the guard admits,
/// skips a byte past it, and the reason names both figures.
#[test]
fn device_verdict_skips_only_past_the_room() {
    let room: u64 = 15 << 30;
    assert!(hostroom::device_verdict(room, room).is_ok());
    assert!(hostroom::device_verdict(0, 0).is_ok());
    assert!(
        hostroom::device_verdict(room + 1, room).is_err(),
        "a byte past must skip"
    );
    // A need far enough past the room that the two print differently.
    let why = hostroom::device_verdict(20 << 30, room).expect_err("a need past the room");
    assert!(
        why.contains("needs up to 21.47 GB"),
        "reason names the need: {why}"
    );
    assert!(
        why.contains("can still allocate 16.11 GB"),
        "reason names the room: {why}"
    );
}

/// The residency rule decides without a GPU: discrete always runs, unified runs only with room for
/// the load and the margin, the margin is the smaller of its cap and the host's share, and an
/// unknown amount of free memory never counts as room.
#[test]
fn resident_verdict_skips_only_what_starves_a_unified_host() {
    use hostroom::{
        resident_verdict, unified_host_margin, UNIFIED_HOST_FRACTION, UNIFIED_HOST_MARGIN,
        UNIFIED_RESIDENT_FACTOR,
    };
    const GIB: u64 = 1 << 30;

    // The margin: capped on a big host, the host's share on a small one, the cap when unknown.
    let big = Some(256 * GIB);
    let small = Some(15 * GIB);
    assert_eq!(unified_host_margin(big), UNIFIED_HOST_MARGIN);
    assert_eq!(unified_host_margin(small), 15 * GIB / UNIFIED_HOST_FRACTION);
    assert!(unified_host_margin(small) < UNIFIED_HOST_MARGIN);
    assert_eq!(unified_host_margin(None), UNIFIED_HOST_MARGIN);

    let model: u64 = 16 << 30;
    let need = model * UNIFIED_RESIDENT_FACTOR + UNIFIED_HOST_MARGIN;

    // A discrete device runs whatever the host has, even nothing or an unknown amount.
    assert!(resident_verdict(false, Some(0), big, model).is_ok());
    assert!(resident_verdict(false, None, None, model).is_ok());
    // A unified device on a big host runs exactly at the boundary and skips a byte short of it.
    assert!(resident_verdict(true, Some(need), big, model).is_ok());
    let why =
        resident_verdict(true, Some(need - 1), big, model).expect_err("a byte short must skip");
    assert!(why.contains("available"), "reason names the memory: {why}");
    assert!(why.contains("margin"), "reason names the margin: {why}");
    // An unknown total holds the load to the full margin, at the same boundary.
    assert!(resident_verdict(true, Some(need), None, model).is_ok());
    assert!(resident_verdict(true, Some(need - 1), None, model).is_err());
    // Room for the model alone, without the margin, is not room.
    assert!(resident_verdict(true, Some(model * UNIFIED_RESIDENT_FACTOR), big, model).is_err());
    // A model a quarter the size runs on what was a byte short for the larger one.
    assert!(resident_verdict(true, Some(need - 1), big, model / 4).is_ok());
    // On a small host the margin is its share: a small model runs with less free than the cap,
    // exactly at its boundary, and skips a byte short of it.
    let tiny: u64 = 1 << 30;
    let small_need = tiny * UNIFIED_RESIDENT_FACTOR + unified_host_margin(small);
    assert!(small_need < UNIFIED_HOST_MARGIN);
    assert!(resident_verdict(true, Some(small_need), small, tiny).is_ok());
    assert!(resident_verdict(true, Some(small_need - 1), small, tiny).is_err());
    // No probe on a unified device is a skip, not a pass.
    assert!(resident_verdict(true, None, big, model / 4).is_err());
}

// ─── CPU-only correctness (no GPU) ───────────────────────────────────────────────
//
// The CPU backend gives the same bits on every system, so each CPU case locks an FNV-1a golden of
// its greedy text, captured with `INFR_BLESS=1` and read to confirm it is coherent and correct: any
// op regression flips the hash. A GPU does not reproduce those bits, and its kernels are tunable
// per device, so `gpu_tolerance.rs` holds a model with a row in the tolerance table to the CPU
// reference instead (`docs/gpu-tolerance.md`): its logits within the row, its chained and replayed
// decode to its per-token one bit for bit, its greedy tokens to the reference's outside near
// ties. The GPU-against-CPU tests in this file are the ones that page records as kept, each
// with its reason (a model, a quantization or a KV format with no row, or a row Windows has not
// run), beside the GPU-against-GPU comparisons.

/// Stable FNV-1a-64 over a string. (`std::hash::DefaultHasher` is NOT stable across toolchains, so we
/// roll our own for golden values.)
fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Greedy CPU generation with NO GPU: load via [`infr_llama::SeamModel`] (Vulkan-free), render the
/// prompt with the model's own chat template (so an instruct model answers coherently), collect the
/// streamed text. This is exactly the production `INFR_CPU=1` path.
fn cpu_gen(model: &infr_llama::SeamModel, prompt: &str, n: usize) -> String {
    // Inputs are plain text; `render_chat` (the GGUF's jinja template) turns them into the exact
    // token stream the instruct model expects.
    let mut out = String::new();
    model
        .generate_cpu(
            &model.render_chat(prompt).expect("render chat"),
            n,
            None,
            |p| out.push_str(p),
        )
        .expect("cpu generate");
    out
}

/// Assert (or, with `INFR_BLESS=1`, print) the golden hash for each case.
fn check_golden(model: &infr_llama::SeamModel, cases: &[(&str, usize, u64)]) {
    check_golden_with(model, |p| model.render_chat(p).expect("render chat"), cases);
}

/// [`check_golden`] with the prompt turned into the model's input by `render` instead of
/// [`infr_llama::SeamModel::render_chat`] — for a template whose default render is not stable
/// from one day to the next.
fn check_golden_with(
    model: &infr_llama::SeamModel,
    render: impl Fn(&str) -> String,
    cases: &[(&str, usize, u64)],
) {
    let bless = std::env::var("INFR_BLESS").is_ok();
    for (prompt, n, want) in cases {
        let mut out = String::new();
        model
            .generate_cpu(&render(prompt), *n, None, |p| out.push_str(p))
            .expect("cpu generate");
        let h = fnv1a(&out);
        if bless {
            // Print the text too so a human can verify it's coherent before locking the hash.
            println!("    ({prompt:?}, {n}, 0x{h:016x}),  // {out:?}");
        } else {
            assert_eq!(
                h, *want,
                "golden hash changed for {prompt:?} (n={n})\n  out: {out:?}\n  got 0x{h:016x} want 0x{want:016x}"
            );
        }
    }
}

// ─── Qwen3-0.6B (dense) ───────────────────────────────────────────────────────────

fn qwen3_06b() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_MODEL") {
        return Some(PathBuf::from(p));
    }
    find_gguf("unsloth--Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf")
}

/// Path to Ternary-Bonsai-2-2B Q2_0 in the HF cache.
fn bonsai2_2b() -> Option<PathBuf> {
    find_gguf(
        "prism-ml--Ternary-Bonsai-2-2B-gguf",
        "Ternary-Bonsai-2-2B-Q2_0.gguf",
    )
}

/// Path to a specific Qwen3-0.6B quantization in the HF cache (for the quant-coverage sweep).
fn qwen3_quant(quant: &str) -> Option<PathBuf> {
    find_gguf(
        "unsloth--Qwen3-0.6B-GGUF",
        &format!("Qwen3-0.6B-{quant}.gguf"),
    )
}

// ─── Qwen2.5-0.5B (dense, BIASED q/k/v) ───────────────────────────────────────────
// Qwen2/2.5 add a learned bias to the q/k/v projections (Qwen3 dropped them) — the new `AddBias`
// seam op. The 0.5B-Instruct also ties its output embedding, so this exercises the tied lm-head
// path too. Gated: needs a Qwen2.5 GGUF in the HF cache, or `INFR_TEST_QWEN2=/path/to.gguf`.
fn qwen2_05b() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_QWEN2") {
        return Some(PathBuf::from(p));
    }
    // `unsloth/Qwen2.5-0.5B-Instruct-GGUF` does not exist (the HF API 401s on it). The cache
    // held the model all along under Qwen's own org with a lower-case filename, and this
    // helper still could not see it — so every Qwen2.5 test self-skipped forever.
    find_gguf(
        "Qwen--Qwen2.5-0.5B-Instruct-GGUF",
        "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    )
}

/// Qwen2.5 through the Vulkan seam must match the CPU oracle token-for-token — validates the QKV
/// bias (`AddBias`) end to end on prefill + decode + record-once replay, plus tied embeddings.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_qwen2() {
    let path = need_model!(qwen2_05b(), "Qwen2.5-0.5B-Instruct");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is the capital of France? Answer briefly.", 16);
}

// Captured + verified coherent (chat-templated, Qwen3 thinks then answers): "…France's capital is
// Paris", a simple-terms computer explanation, an ocean paragraph. One hash per case on every
// platform: the CPU's transcendental functions are `infr_core::math`'s, not the C runtime's, so
// Windows and Linux compute the same bits (re-blessed 2026-11-17, identical natively on Windows
// and under WSL; before that the last two cases had a Windows and a Linux hash).
// Re-blessed 2026-11-18 for the int8 activation split (`docs/cpu-activations.md`): the France and ocean
// cases changed wording ("I need to make sure I recall" became "Let me think. I know that"); identical
// natively on Windows and under WSL.
const QWEN3_GOLDEN: &[(&str, usize, u64)] = &[
    ("The capital of France is", 32, 0x9e2c6fdd3c0e685c),
    (
        "Explain how a computer works in simple terms.",
        48,
        0xcf56ba8c4bb5c455,
    ),
    (
        "Write a short paragraph about the ocean.",
        48,
        0x4633cde866aac685,
    ),
];

/// CPU-only: the deterministic Qwen3 output (short + long) must match its golden hash.
#[test]
fn cpu_golden_qwen3() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, QWEN3_GOLDEN);
}

/// Host weight paging (`paging.dram`, `infr_cpu::paged`) must not change a single token: the
/// weights are the same bytes, read from the file instead of through the mapping.
///
/// The budget is deliberately far below the model — 24 MiB against ~380 MiB of Q4_K_M — so every
/// pool churns: each generation evicts and re-reads most blocks many times, which is precisely
/// where a wrong slot, a torn multi-extent read, or an eviction under a live pin would show up. A
/// budget large enough to hold everything would pass no matter what the pager did.
#[test]
fn cpu_paged_weights_match_the_mapped_path() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let prompt = "Name three primary colors.";

    let mapped = cpu_gen(&model_default(&path), prompt, 24);
    let paged = cpu_gen(
        &model_cfg(&path, |c| {
            c.paging.dram = Some(infr_core::SizeSpec::Bytes(24 << 20));
        }),
        prompt,
        24,
    );
    assert_eq!(
        paged, mapped,
        "paged weights changed the generated text — the pager served bytes the mapping does not"
    );
    assert!(!mapped.trim().is_empty(), "the oracle generated nothing");
}

/// The same, with the budget below every weight class: nothing is pageable, so the binder must
/// fall back to mapping rather than fail the load. A `paging.dram` too small to be useful has to
/// degrade, not break.
#[test]
fn cpu_paging_falls_back_when_the_budget_seats_nothing() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let prompt = "Name three primary colors.";
    let tiny = cpu_gen(
        &model_cfg(&path, |c| {
            c.paging.dram = Some(infr_core::SizeSpec::Bytes(64 << 10));
        }),
        prompt,
        16,
    );
    assert_eq!(tiny, cpu_gen(&model_default(&path), prompt, 16));
}

/// A BIG prompt (~1000+ tokens): large enough that the dense prefill's padded-KV attention reads the
/// padding rows beyond the real tokens. Short prompts don't reproduce the KV-cache bug.
fn repeat_prompt() -> String {
    "Explain how a CPU instruction pipeline works and list its common hazards. ".repeat(90)
}

/// A greedy generation is degenerate if it collapsed to one repeated token (the KV-padding bug's
/// "!!!!"/"5555" signature): a non-trivial length with ≤2 distinct chars.
fn is_degenerate(s: &str) -> bool {
    let t = s.trim();
    t.chars().count() >= 8 && t.chars().collect::<std::collections::HashSet<char>>().len() <= 2
}

/// The prompt the KV-format numeric check scores: short, because every format costs a full
/// prefill of it, and repeated, so most rows after the first repetition are copies — an induction
/// task, which is the one a broken quantizer, dequant or K/V mix-up fails first.
fn kv_check_prompt() -> String {
    "Explain how a CPU instruction pipeline works and list its common hazards. ".repeat(6)
}

/// Fewest rows of [`kv_check_prompt`] on which the f32 cache's greedy token must be among a
/// quantized cache's [`KV_TOP_K`] best. Scored per row, so the vocabulary bias every row shares
/// cannot carry it the way it carries a whole-vocab logit cosine: pairing each row with the next
/// one agrees almost never. Counting a pick anywhere in the top few, rather than only as the top
/// one, absorbs the near-tie flips that move with a build's float rounding (an exact-pick count
/// put the lossiest format a handful of rows above this floor), and leaves the floor above the
/// share of rows that are not copies — a cache wrong on the whole first repetition fails it.
const KV_ROW_AGREEMENT_MIN: f64 = 0.8;

/// How many of a quantized cache's best tokens a row's f32 pick may be among (see
/// [`KV_ROW_AGREEMENT_MIN`]).
const KV_TOP_K: usize = 3;

/// What every KV-format check compares against, computed once per model per test binary: the
/// prompt's tokens, the f32 cache's greedy pick per row, and a digest of the f32 and f16 caches'
/// logits.
/// Digests rather than the logits themselves: a row is a whole vocabulary of floats, and the
/// checks only ask whether two runs produced the same ones.
struct KvReference {
    ids: Vec<u32>,
    picks: Vec<Option<usize>>,
    f32: u64,
    f16: u64,
}

/// A digest of `logits` over each value's bit pattern, so "equal" means bit-for-bit equal.
fn logits_digest(logits: &[f32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for v in logits {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

/// [`kv_check_prompt`] rendered through the model's chat template and tokenized.
fn kv_check_ids(model: &infr_llama::SeamModel) -> Vec<u32> {
    model
        .encode(&model.render_chat(&kv_check_prompt()).expect("render chat"))
        .expect("encode")
}

fn kv_rows(path: &std::path::Path, k: &str, v: &str, ids: &[u32]) -> Vec<f32> {
    model_cfg(path, |c| kv_types(c, k, v))
        .verify_logits_and_h_cpu(ids)
        .expect("all-rows logits")
        .0
}

fn kv_picks(logits: &[f32], rows: usize) -> Vec<Option<usize>> {
    logits
        .chunks(logits.len() / rows)
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
        })
        .collect()
}

/// Each row's [`KV_TOP_K`] highest-scoring token ids.
fn kv_tops(logits: &[f32], rows: usize) -> Vec<Vec<usize>> {
    logits
        .chunks(logits.len() / rows)
        .map(|row| {
            let mut ids: Vec<usize> = (0..row.len()).collect();
            ids.select_nth_unstable_by(KV_TOP_K - 1, |&a, &b| row[b].total_cmp(&row[a]));
            ids.truncate(KV_TOP_K);
            ids
        })
        .collect()
}

fn kv_reference(path: &std::path::Path) -> &'static KvReference {
    type Refs = std::collections::HashMap<PathBuf, &'static KvReference>;
    static REFERENCES: std::sync::Mutex<Option<Refs>> = std::sync::Mutex::new(None);
    let mut refs = REFERENCES.lock().unwrap_or_else(|e| e.into_inner());
    refs.get_or_insert_with(Refs::new)
        .entry(path.to_path_buf())
        .or_insert_with(|| {
            let ids = kv_check_ids(&model_cfg(path, |c| kv_types(c, "f32", "f32")));
            let f32 = kv_rows(path, "f32", "f32", &ids);
            let picks = kv_picks(&f32, ids.len());
            let f32 = logits_digest(&f32);
            let f16 = logits_digest(&kv_rows(path, "f16", "f16", &ids));
            Box::leak(Box::new(KvReference {
                ids,
                picks,
                f32,
                f16,
            }))
        })
}

/// The `(K, V)` cache format `k`, `v` must (a) actually reach the cache — its logits differ from
/// both the f16 cache's and the f32 cache's, so neither default nor a silent fall-back to f32
/// passes — and (b) rank the f32 cache's greedy token in its top [`KV_TOP_K`] on at least
/// [`KV_ROW_AGREEMENT_MIN`] of [`kv_check_prompt`]'s rows, every one of which writes the cache and
/// then attends over it.
fn assert_kv_format_tracks_the_f32_cache(path: &std::path::Path, k: &str, v: &str) {
    let reference = kv_reference(path);
    let rows = reference.ids.len();
    let got = kv_rows(path, k, v, &reference.ids);
    let digest = logits_digest(&got);
    assert!(
        digest != reference.f16,
        "K={k} V={v} produced the f16 cache's logits bit for bit — the dtype never reached the cache"
    );
    assert!(
        digest != reference.f32,
        "K={k} V={v} produced the f32 cache's logits bit for bit — the dtype fell back to f32"
    );
    let tops = kv_tops(&got, rows);
    let agree = tops
        .iter()
        .zip(&reference.picks)
        .filter(|(top, pick)| pick.is_some_and(|p| top.contains(&p)))
        .count();
    eprintln!("KV K={k} V={v}: {agree} of {rows} rows agree with the f32 cache");
    assert!(
        agree as f64 >= KV_ROW_AGREEMENT_MIN * rows as f64,
        "K={k} V={v} agrees with the f32 cache on {agree} of {rows} rows (floor {KV_ROW_AGREEMENT_MIN})"
    );
}

/// How many prefixes of [`kv_check_prompt`] the Vulkan KV-format check scores. The Vulkan seam
/// hands back only the last row's logits, so each prefix is a whole forward: a batched prefill that
/// writes the cache and attends over it, then the prefix's final token through the decode
/// attention, which reads the cache back again. Spread from a quarter of the prompt to its end, so
/// most of them sit inside a repetition the cache has to supply.
const KV_VULKAN_PREFIXES: usize = 8;

/// Lowest logit cosine, on any scored prefix, between the Vulkan seam and the CPU reference running
/// the SAME cache format, for formats of eight bits or more per element. Measured worst on
/// Qwen3-0.6B (2026-11-13, both the 7900 XTX and the integrated RDNA2 GPU): 0.9963, for K=f16
/// V=q8_0 on the integrated GPU. A GPU row scored against the CPU's PREVIOUS row — a cache that
/// served the wrong position — measured about 0.5 for every format, so the floor sits far from
/// both. A uniform error of a few percent in a stored block scale stays above every floor; the
/// measurements are in `docs/backlog.md` § B141.
const KV_VULKAN_COSINE_MIN: f64 = 0.98;

/// [`KV_VULKAN_COSINE_MIN`] for the 3- to 5-bit formats (the 4- and 5-bit block quants, iq4_nl,
/// turbo3, turbo4). Their GPU and CPU runs round differently into a coarse grid, and on a 0.6B model
/// that moves the logits further: measured worst 0.9722 (K=f16 V=turbo3, 7900 XTX), with iq4_nl at
/// 0.9749 next (integrated GPU).
const KV_VULKAN_COSINE_MIN_LOW_BIT: f64 = 0.95;

/// [`KV_VULKAN_COSINE_MIN`] for turbo2, the one 2-bit format: measured worst 0.9581 (K=f16
/// V=turbo2, integrated GPU).
const KV_VULKAN_COSINE_MIN_2BIT: f64 = 0.93;

/// The cosine floor for one `(K, V)` format: the floor of its less precise side. A format with no
/// tier here panics rather than borrowing another format's floor.
fn kv_vulkan_cosine_floor(k: &str, v: &str) -> f64 {
    let floor = |dt: &str| match dt {
        "f32" | "f16" | "bf16" | "q8_0" => KV_VULKAN_COSINE_MIN,
        "q4_0" | "q4_1" | "q5_0" | "q5_1" | "iq4_nl" | "turbo3" | "turbo4" => {
            KV_VULKAN_COSINE_MIN_LOW_BIT
        }
        "turbo2" | "pq2_0m" => KV_VULKAN_COSINE_MIN_2BIT,
        other => panic!("no Vulkan KV cosine floor for format {other:?}"),
    };
    floor(k).min(floor(v))
}

/// How many of the [`KV_VULKAN_PREFIXES`] scored prefixes may have the CPU's greedy token outside
/// the Vulkan seam's top [`KV_TOP_K`]. One, so a single near-tie flip between backends passes and a
/// second does not; every format measured none (2026-11-13, both GPUs).
const KV_VULKAN_PICK_MISSES_MAX: usize = 1;

/// What every Vulkan KV-format check compares against, computed once per model per test binary:
/// the prompt's tokens, the prefixes scored, and the Vulkan seam's own f16-cache logits on them.
struct VulkanKvReference {
    ids: Vec<u32>,
    prefixes: Vec<usize>,
    f16: Vec<Vec<f32>>,
}

/// The Vulkan seam's last-row logits for each prefix, on a `(K, V)` cache.
///
/// The prefill GEMMs are pinned to f16 activations (`gemm_i8cm_kq.enabled = false`): these
/// checks score the cache format, and the int8 coopmat GEMM's activation rounding would be a
/// second error source under the same floors. `gpu_seam_int8_prefill_tracks_cpu` scores the
/// shipped default instead.
fn kv_vulkan_rows(
    path: &std::path::Path,
    k: &str,
    v: &str,
    r: &VulkanKvReference,
) -> Vec<Vec<f32>> {
    let model = model_cfg(path, |c| {
        kv_types(c, k, v);
        c.kernels.vulkan.tune.pin("gemm_i8cm_kq.enabled", "false");
    });
    r.prefixes
        .iter()
        .map(|&p| {
            model
                .prefill_logits_vulkan(&r.ids[..p])
                .expect("vulkan logits")
        })
        .collect()
}

fn kv_vulkan_reference(path: &std::path::Path) -> &'static VulkanKvReference {
    type Refs = std::collections::HashMap<PathBuf, &'static VulkanKvReference>;
    static REFERENCES: std::sync::Mutex<Option<Refs>> = std::sync::Mutex::new(None);
    let mut refs = REFERENCES.lock().unwrap_or_else(|e| e.into_inner());
    refs.get_or_insert_with(Refs::new)
        .entry(path.to_path_buf())
        .or_insert_with(|| {
            let ids = kv_check_ids(&model_default(path));
            let first = ids.len() / 4;
            let prefixes = (0..KV_VULKAN_PREFIXES)
                .map(|i| first + i * (ids.len() - first) / (KV_VULKAN_PREFIXES - 1))
                .collect();
            let mut r = VulkanKvReference {
                ids,
                prefixes,
                f16: Vec::new(),
            };
            r.f16 = kv_vulkan_rows(path, "f16", "f16", &r);
            let floor = kv_vulkan_cosine_floor("f16", "f16");
            assert_vulkan_kv_rows_track_the_cpu(path, "f16", "f16", &r, &r.f16, floor);
            Box::leak(Box::new(r))
        })
}

/// Score Vulkan last-row logits on a `(K, V)` cache against the CPU REFERENCE backend (f32
/// weights, f32 dot — the oracle `seam_vulkan_matches_cpu` uses) running the same format: on every
/// prefix the two must reach the cosine `floor`, and the CPU's greedy token may fall outside the
/// GPU's top [`KV_TOP_K`] on at most [`KV_VULKAN_PICK_MISSES_MAX`] of the prefixes.
fn assert_vulkan_kv_rows_track_the_cpu(
    path: &std::path::Path,
    k: &str,
    v: &str,
    r: &VulkanKvReference,
    gpu: &[Vec<f32>],
    floor: f64,
) {
    let cpu = model_cfg(path, |c| {
        kv_types(c, k, v);
        c.kernels.cpu.reference = true;
    })
    .verify_logits_and_h_cpu(&r.ids)
    .expect("all-rows logits")
    .0;
    let vocab = cpu.len() / r.ids.len();
    let mut agree = 0;
    let mut worst = f64::INFINITY;
    assert_eq!(gpu.len(), r.prefixes.len(), "one GPU row per prefix");
    for (&p, got) in r.prefixes.iter().zip(gpu) {
        let want = &cpu[(p - 1) * vocab..p * vocab];
        let cos = cosine(got, want);
        worst = worst.min(cos);
        assert!(
            cos >= floor,
            "Vulkan K={k} V={v}: logit cosine {cos:.4} against the CPU on the {p}-token prefix (floor {floor})"
        );
        let pick = kv_picks(want, 1)[0];
        if pick.is_some_and(|p| kv_tops(got, 1)[0].contains(&p)) {
            agree += 1;
        }
    }
    let rows = r.prefixes.len();
    eprintln!(
        "Vulkan KV K={k} V={v}: worst cosine {worst:.4} against the CPU, {agree} of {rows} picks agree"
    );
    assert!(
        rows - agree <= KV_VULKAN_PICK_MISSES_MAX,
        "Vulkan K={k} V={v} misses the CPU's pick on {} of {rows} prefixes (at most {KV_VULKAN_PICK_MISSES_MAX})",
        rows - agree
    );
}

/// The Vulkan twin of [`assert_kv_format_tracks_the_f32_cache`]: every `(K, V)` cache format must
/// (a) actually reach the cache — its logits differ from the Vulkan f16 cache's — and (b) track the
/// CPU reference running the same format (see [`assert_vulkan_kv_rows_track_the_cpu`]).
///
/// The f32 cache is exempt from (a), by design: Vulkan's attention is f16, so it writes K from the
/// f16 rope output and casts the f32 cache back to an f16 scratch before reading it (see
/// `store_kv_dense.comp`). The only rounding an f32 cache would remove — V's cast to f16 — happens
/// at the read instead of the write, so its logits equal the f16 cache's bit for bit. It is still
/// scored on (b).
fn assert_vulkan_kv_formats_track_the_cpu(path: &std::path::Path, formats: &[(&str, &str)]) {
    let r = kv_vulkan_reference(path);
    let f16 = r
        .f16
        .iter()
        .map(|row| logits_digest(row))
        .collect::<Vec<_>>();
    for &(k, v) in formats {
        let got = kv_vulkan_rows(path, k, v, r);
        if (k, v) != ("f32", "f32") {
            let digests = got.iter().map(|row| logits_digest(row)).collect::<Vec<_>>();
            assert!(
                digests != f16,
                "Vulkan K={k} V={v} produced the f16 cache's logits bit for bit — the dtype never reached the cache"
            );
        }
        assert_vulkan_kv_rows_track_the_cpu(path, k, v, r, &got, kv_vulkan_cosine_floor(k, v));
    }
}

/// REGRESSION (CPU reference backend): the same repeated-forward invariant on the no-GPU
/// compute-graph path. The CPU backend uses host buffers (no recycled-VRAM hazard), so this guards
/// CPU coherence + determinism across repeated big-prompt forwards.
#[test]
fn cpu_no_garbage_on_repeated_forward() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let p = repeat_prompt();
    let g1 = cpu_gen(&model, &p, 20);
    let g2 = cpu_gen(&model, &p, 20);
    let head = |s: &str| s.chars().take(48).collect::<String>();
    assert!(
        !is_degenerate(&g1),
        "1st CPU forward degenerate: {:?}",
        head(&g1)
    );
    assert!(
        !is_degenerate(&g2),
        "2nd CPU forward degenerate: {:?}",
        head(&g2)
    );
    assert_eq!(g1, g2, "repeated CPU forward diverged");
}

/// One `(K, V)` cache format on the CPU reference (one test each, from `kv_format_tests!`):
/// greedy output on a long prompt whose decode reads a deep cache stays coherent
/// (non-degenerate), and the format tracks the f32 cache
/// ([`assert_kv_format_tracks_the_f32_cache`]) unless it is the f32 cache itself.
fn cpu_kv_coherent(k: &str, v: &str) {
    cpu_kv_coherent_on(&need_model!(qwen3_06b(), "Qwen3-0.6B"), k, v);
}

/// [`cpu_kv_coherent`] on the model at `path`.
fn cpu_kv_coherent_on(path: &std::path::Path, k: &str, v: &str) {
    let path = path.to_path_buf();
    let mut _tlk = test_serial_lock();
    // The format on its own model: the KV dtype is read at graph build, off the config the model
    // was loaded with.
    let model = model_cfg(&path, |c| kv_types(c, k, v));
    let out = cpu_gen(&model, &repeat_prompt(), 24);
    assert!(
        !is_degenerate(&out),
        "KV K={k} V={v} degenerate: {:?}",
        out.chars().take(48).collect::<String>()
    );
    // The f32 cache is the reference itself.
    if (k, v) != ("f32", "f32") {
        assert_kv_format_tracks_the_f32_cache(&path, k, v);
    }
}

/// One test per KV cache format, so the formats run in parallel. The invocation below is the
/// only list of the formats checked.
macro_rules! kv_format_tests {
    ($($test:ident => ($k:literal, $v:literal),)*) => {
        $(
            #[doc = concat!("[`cpu_kv_coherent`] with K=`", $k, "` and V=`", $v, "`.")]
            #[test]
            fn $test() {
                cpu_kv_coherent($k, $v);
            }
        )*
    };
}

kv_format_tests! {
    // KV-cache Q8_0 quantization: the KV cache stores Q8_0 blocks (34 B / 32 elems)
    // INDEPENDENTLY for K and V (`INFR_KV_TYPE_K` / `INFR_KV_TYPE_V` ∈ {f16, q8_0}). Q8 KV shifts
    // the numerics, so it won't match the f16 golden hash — but a correct per-block
    // quantize/dequant must still yield coherent (non-degenerate) greedy output on a long prompt
    // whose decode reads a deep cache. All three quantized combos (q8/q8, q8/f16, f16/q8) prove K
    // and V decouple.
    cpu_kv_q8_q8_coherent => ("q8_0", "q8_0"),
    cpu_kv_q8_f16_coherent => ("q8_0", "f16"),
    cpu_kv_f16_q8_coherent => ("f16", "q8_0"),
    // TurboQuant KV cache: WHT-rotated 2/3/4-bit PolarQuant, 128-elem blocks. The per-vector
    // error (turbo2 ~30%, turbo3 ~20%, turbo4 ~12%) is what V tolerates but K does not
    // (llama.cpp: "keep K at higher precision than V"), so the coherent config is K=f16 with
    // V=turbo*. Exercises the full quantize (WriteKv) + dequant-with-inverse-WHT (Attention) path
    // for every width; a broken WHT / centroid table / packing / norm-correction would garble
    // even the V-only cache.
    cpu_kv_turbo2_coherent => ("f16", "turbo2"),
    cpu_kv_turbo3_coherent => ("f16", "turbo3"),
    cpu_kv_turbo4_coherent => ("f16", "turbo4"),
    // Mainline llama.cpp KV cache types: f32/bf16 (dense) + the low-bit round quants
    // q4_0/q4_1/q5_0/q5_1 and the non-linear iq4_nl, quantized on the fly per 32-elem block on
    // write and dequantized via the shared GGUF path on read. f32/bf16 run coupled; the low-bit
    // quants run on V (K=f16) since K needs higher precision. Every config must stay coherent.
    cpu_kv_f32_coherent => ("f32", "f32"),
    cpu_kv_bf16_coherent => ("bf16", "bf16"),
    cpu_kv_q4_0_coherent => ("f16", "q4_0"),
    cpu_kv_q4_1_coherent => ("f16", "q4_1"),
    cpu_kv_q5_0_coherent => ("f16", "q5_0"),
    cpu_kv_q5_1_coherent => ("f16", "q5_1"),
    cpu_kv_iq4_nl_coherent => ("f16", "iq4_nl"),
    // Prism's pq2_0m (the Bonsai fork's KV-only min/max 2-bit format, 128-elem blocks), on V
    // and on both sides as the fork's `-ctk pq2_0m -ctv pq2_0m` runs it.
    cpu_kv_pq2_0m_v_coherent => ("f16", "pq2_0m"),
}

/// pq2_0m on both sides, as the fork's `-ctk pq2_0m -ctv pq2_0m` runs it, held on
/// Ternary-Bonsai-2-2B rather than Qwen3-0.6B: on Qwen3-0.6B a pq2_0m K cache garbles the output in
/// the fork as well, with its attention rotation or without (plan 28, S6), so that model cannot
/// say whether infr's K side is right.
#[test]
fn cpu_kv_pq2_0m_coherent() {
    cpu_kv_coherent_on(
        &need_model!(bonsai2_2b(), "Ternary-Bonsai-2-2B Q2_0"),
        "pq2_0m",
        "pq2_0m",
    );
}

/// The Bonsai fork's pq2_0m blocks of [`pq2_0m_embd_rows`], from its
/// `ggml_quantize_chunk(GGML_TYPE_PQ2_0M, ..)`, and its `to_float` levels for each block (the
/// block's codes replaced by 0, 1, 2, 3 in turn). Generated with the fork's `ggml-base` through
/// ctypes, as `docs/plan/28-bonsai-support.md` S6 describes.
const FORK_EMBD: &str = concat!(
    "e42a50ada6e6aa9e659a06aa6666a5866629e965aa65a0a5aa6a6a99aa59d5a9665a6569652c70ad56965569",
    "6556555652996a55559685555919596d595956699a555652519a5995862a00ada5aa5ae5e57586b861a9aa99",
    "99d4a5aaab996d55a79ea566baab74655a1e5aa5aa2c34ae655925a559599d555a766695945915599a295a45",
    "6a5956656a996999956a5556002b10ad9a564aded9599a69556a699459a959629965568a6aaa265596aaa555",
    "a46a28556a2bb0adb77a56a8586a5a666b56a56b965aaaea56565a684aea91a59aab699d995666a5782b94ad",
    "29497b90296a895a69a969aa655758569a5daa4a66a656a696a7eb56515557a13a2b30ad599695a5955586a5",
    "555977a5aa45967d5a6da695a55a18645a9a5959696aea69202a10ac65a290965a957d5995a7956649569066",
    "95555269a675a9a55654995659445699c029b0abd954929d556568915a542a29a5555a6a6850654565a59ad4",
    "5866055186555828db2961ab599955a59a5495555565587669656669955659565a1659555258a2556699a6a5",
    "102980aa59651849996a95a726855d51a51552529a1159aaa7e6458821aaae4156656559de29baab59699698",
    "9a6252666065492966daaa56a9569c1a6925a66668a6a649926556553a2a30ac515666a95655445555555556",
    "6995a9574a56626695697299565659e59566655a0a2a18ac5a6466499155165565655564a0aea988499ae549",
    "a5566569a665a66a56566176952960ac89aa1666976566ba5a93526509ea96a99696a6966a5456565a9955da",
    "aaa86aa6",
);
const FORK_EMBD_LEVELS: [[u32; 4]; 16] = [
    [0xbdaa0000, 0xbcef0000, 0x3cca0000, 0x3da0c000],
    [0xbdae0000, 0xbc858000, 0x3d568000, 0x3df7e000],
    [0xbda00000, 0xbcde8000, 0x3cc30000, 0x3d992000],
    [0xbdc68000, 0xbcc50000, 0x3d480000, 0x3df94000],
    [0xbda20000, 0xbcc80000, 0x3cf80000, 0x3dae0000],
    [0xbdb60000, 0xbcfd8000, 0x3cdd0000, 0x3dade000],
    [0xbdb28000, 0xbcec0000, 0x3cf20000, 0x3db40000],
    [0xbda60000, 0xbcc98000, 0x3d028000, 0x3db4e000],
    [0xbd820000, 0xbc800000, 0x3d040000, 0x3da40000],
    [0xbd760000, 0xbc780000, 0x3cf40000, 0x3d990000],
    [0xbd6c2000, 0xbc430000, 0x3d0aa000, 0x3da30000],
    [0xbd500000, 0xbc380000, 0x3ce80000, 0x3d8b0000],
    [0xbd774000, 0xbc6e0000, 0x3d004000, 0x3d9e0000],
    [0xbd860000, 0xbc898000, 0x3d028000, 0x3da4e000],
    [0xbd830000, 0xbc898000, 0x3cf90000, 0x3d9ee000],
    [0xbd8c0000, 0xbccac000, 0x3c9a8000, 0x3d7fe000],
];

/// Rows 1000 and 2000 of Qwen3-0.6B-Q8_0's `token_embd`, each block `d · q` in f32: real values for
/// the pq2_0m check, with the spread of a model's activations rather than a formula's.
fn pq2_0m_embd_rows(path: &std::path::Path) -> Vec<f32> {
    let g = infr_gguf::Gguf::open(path).expect("open gguf");
    let width = infr_llama::Config::from_gguf(&g).expect("config").n_embd;
    let bytes = g.tensor_bytes_arc("token_embd.weight").expect("token_embd");
    let row = infr_gguf::nbytes(infr_core::DType::Q8_0, width);
    [1000usize, 2000]
        .iter()
        .flat_map(|&r| bytes[r * row..(r + 1) * row].as_chunks::<34>().0)
        .flat_map(|blk| {
            let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            blk[2..].iter().map(move |&q| d * q as i8 as f32)
        })
        .collect()
}

/// pq2_0m on real values: `infr_cpu::kvquant` quantizes [`pq2_0m_embd_rows`] to the Bonsai fork's
/// bytes, and reads every code of every block back as the fork's `to_float` does, bit for bit. The
/// synthetic edge cases are `kvquant`'s own unit test; this is the same contract on the spread of a
/// real model's values.
#[test]
#[ignore = "needs Qwen3-0.6B-Q8_0 in the HF cache"]
fn pq2_0m_matches_the_bonsai_fork_on_real_values() {
    use infr_core::DType::Pq2_0m;
    let path = need_model!(qwen3_quant("Q8_0"), "Qwen3-0.6B-Q8_0");
    let src = pq2_0m_embd_rows(&path);
    let (qk, bb) = infr_core::decode_spec::block_layout(Pq2_0m);
    let mut got = vec![0u8; src.len() / qk * bb];
    infr_cpu::kvquant::quantize_row(Pq2_0m, &src, &mut got);
    let want: Vec<u8> = (0..FORK_EMBD.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&FORK_EMBD[i..i + 2], 16).expect("hex"))
        .collect();
    assert_eq!(got.len(), want.len(), "block count");
    for (b, (g, w)) in got.chunks_exact(bb).zip(want.chunks_exact(bb)).enumerate() {
        assert_eq!(g, w, "block {b}: infr's bytes against the fork's");
    }
    for (b, blk) in want.chunks_exact(bb).enumerate() {
        let mut blk = blk.to_vec();
        blk[4..].fill(0b1110_0100);
        let y = infr_cpu::kvquant::dequant(Pq2_0m, &blk, qk);
        let levels = [0, 1, 2, 3].map(|q| y[q].to_bits());
        assert_eq!(levels, FORK_EMBD_LEVELS[b], "block {b}: levels read back");
    }
}

/// IQ4_XS (non-linear 4-bit codebook quant: 4-bit codes index KV_IQ4NL → signed int8, per-32 scale)
/// through the Vulkan seam vs the CPU oracle. The GPU IQ4_XS decode/prefill runs the word-parallel
/// `dqblk` (whole-u32 code loads + hoisted codebook gather) and — on ≥48M/≥8M weights (none on this
/// 0.6B model; its lm_head is tied Q6_K) — the codebook-gather-then-dp4a int8 mmv. This 0.6B's IQ4_XS
/// projections are all small, so it exercises the `dqblk` path; the assertion guards that the decode
/// stays bit-faithful (token-for-token with the f32 CPU reference).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_qwen3_iq4xs() {
    let path = need_model!(qwen3_quant("IQ4_XS"), "Qwen3-0.6B-IQ4_XS");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is the capital of France? Answer briefly.", 16);
}

/// Q2_K (2-bit quants + 4-bit sub-block scale/min + super-block d/dmin) through the Vulkan seam vs
/// the CPU oracle. unsloth's Q2_K is a MIXED quant — the down/o/kv projections are Q3_K and the
/// gate_up/q projections are Q2_K — so this exercises BOTH the Q2_K and Q3_K native-block prefill
/// GEMMs, including Q3_K's A_GLOBAL / split-K warptile variants (added so Q3_K stops running the
/// plain n128 tile at ~9.6 TF; see native_gemm_warp_q3k_{ag,n128_ag,sk_ag}). Both decode paths use
/// the word-parallel `dqblk`; the A_GLOBAL/split-K variants are bit-identical to the f32 staging
/// path (same dqblk, same MMA order), so this guards that the added pipelines stay token-faithful
/// to the f32 CPU reference.
///
/// HISTORY: this test failed for a long stretch, and the GPU was NOT at fault. The oracle was the
/// production CPU path, which quantizes activations to int8 (~4e-3 relative error, measured
/// 4.5e-3 for Q2_K against the host decode) while the Vulkan f32 dequant GEMV sits at ~1e-7. At
/// 2 bits that gap flips a greedy token. The oracle is now `CpuBackend::reference` (weights
/// decoded to f32, f32 dot), against which the Vulkan seam matches token-for-token.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_qwen3_q2k() {
    let path = need_model!(qwen3_quant("Q2_K"), "Qwen3-0.6B-Q2_K");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is the capital of France? Answer briefly.", 16);
}

/// int8 cooperative-matrix (WMMA) prefill GEMM measurement kernel (`gemm.i8_coopmat_q8`, Q8_0 only
/// — see `crates/infr-vulkan/shaders/native_gemm_i8cm_q8_0.comp`): the Vulkan seam must still match
/// the f32 CPU oracle token-for-token with the toggle on, proving the new per-Q8_0-block WMMA-dot +
/// shared-store scale epilogue is numerically equivalent to the production f16-coopmat dequant path
/// (and to the dp4a mmq reference it mirrors). Self-skips without a Q8_0 GGUF or a GPU with
/// `caps.i8_coopmat` (the toggle is a no-op on hardware/driver that doesn't detect the config — see
/// `Capabilities::i8_coopmat`'s doc — so this test would otherwise silently run the default f16
/// path and prove nothing).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_qwen3_q8_0_i8coopmat() {
    let path = need_model!(qwen3_quant("Q8_0"), "Qwen3-0.6B-Q8_0");
    // The GPU tests stay serialized against each other; the KNOB is a config value.
    let _tlk = test_serial_lock();
    seam_vulkan_matches_cpu_cfg(
        &path,
        "What is the capital of France? Answer briefly.",
        16,
        |c| c.kernels.vulkan.tune.pin("gemm.i8_coopmat_q8", "true"),
    );
}

/// Vulkan-seam vs CPU-oracle parity for one model: greedy `n`-token continuation of `prompt`
/// (rendered through the model's chat template) must match token-for-token. Proves the arch's ops
/// lower correctly through the Vulkan adapter — the CPU seam runs the IDENTICAL Graph. A near-tie
/// argmax split (f16 GPU kernels vs f32 CPU) would show here as an early divergence; none of the
/// covered models exhibit one on these prompts today, so keep the strict compare until it flakes.
/// `gpu_tolerance.rs` holds the greedy tokens of every model with a row in the tolerance table to
/// the same oracle outside near ties (`docs/gpu-tolerance.md`, "The greedy check"); the callers
/// here are the cases that page lists as kept.
///
/// The oracle is the REFERENCE CPU backend (`CpuBackend::reference`: weights decoded to f32, f32
/// dot), NOT the production int8-activation kernels. Those carry ~4e-3 relative error on every
/// quant dtype — measured against the host decode: CPU 3.4e-3..4.7e-3 vs Vulkan ~1e-7 — which
/// flips a greedy token at Q2_K. Scoring the GPU against the int8 CPU leg therefore failed the
/// more accurate implementation; the reference mode is the honest oracle. At Q4_K the error can
/// still flip a near tie (ERNIE 4.5 0.3B Q4_K_M on the ocean prompt, B167), so a prompt run here
/// must have clear top-1 margins along its output.
fn seam_vulkan_matches_cpu(path: &std::path::Path, prompt: &str, n: usize) {
    seam_vulkan_matches_cpu_cfg(path, prompt, n, |_| {});
}

/// [`seam_vulkan_matches_cpu`] on an explicit engine configuration — for the tier knobs whose
/// numerics have to be scored against the CPU oracle (the `gemm.i8_coopmat_q8` measurement kernel).
fn seam_vulkan_matches_cpu_cfg(
    path: &std::path::Path,
    prompt: &str,
    n: usize,
    f: impl FnOnce(&mut infr_llama::EngineConfig),
) {
    let model = model_cfg(path, f);
    let rendered = model.render_chat(prompt).expect("render chat");
    let mut cpu_txt = String::new();
    model
        .generate_cpu_reference(&rendered, n, None, |p| cpu_txt.push_str(p))
        .expect("cpu gen");
    let gpu_txt = model
        .generate_dense_vulkan(&rendered, n)
        .expect("vulkan seam gen");
    assert_eq!(
        cpu_txt.trim(),
        gpu_txt.trim(),
        "Vulkan seam diverged from the CPU oracle for {path:?}"
    );
}

/// Persistent-session KV reuse on the Vulkan seam: turn 2 extends turn 1's prompt, so the session
/// must (a) generate EXACTLY what a fresh full-prefill of the same prompt generates, and (b)
/// prefill only the un-cached suffix (stats.n_prompt ≪ the full prompt length). The seam twin of
/// the bespoke ChatSession's incremental prefill.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_kv_reuse_matches_fresh() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "Qwen3-0.6B");
    let model = model_default(&path);
    let mut sess = model.vulkan_session(512).expect("session");

    let p1 = "The capital of France is";
    let mut t1 = String::new();
    let s1 = model
        .generate_vulkan_session(&mut sess, p1, 8, None, |p| t1.push_str(p))
        .expect("turn 1");
    assert!(s1.n_prompt > 0);

    let p2 = format!("{p1}{t1} And the capital of Germany is");
    let mut t2 = String::new();
    let s2 = model
        .generate_vulkan_session(&mut sess, &p2, 8, None, |p| t2.push_str(p))
        .expect("turn 2");
    // The fresh run is compared on its text alone, so the session's backend is freed before the
    // fresh one opens: on a small card the two do not fit side by side.
    drop(sess);
    settle_freed_vram(None);

    // (a) same output as a fresh full prefill of the identical prompt
    let fresh = model.generate_dense_vulkan(&p2, 8).expect("fresh gen");
    assert_eq!(
        t2.trim(),
        fresh.trim(),
        "session (suffix prefill) diverged from a fresh full prefill"
    );
    // (b) the session only prefilled the suffix — far fewer tokens than the whole prompt
    let full_len = s1.n_prompt + t1.split_whitespace().count(); // lower bound on p2's tokens
    assert!(
        s2.n_prompt < full_len,
        "turn 2 prefilled {} tokens — KV reuse didn't kick in",
        s2.n_prompt
    );
}

/// Q8_0 KV cache on the Vulkan seam, scored numerically by
/// [`assert_vulkan_kv_formats_track_the_cpu`]. COUPLED K==V==q8 decode rides the record-once replay
/// (store_q8_dyn planar write + attn_partial_dynac_q8 / attn_kv_dyn_q8 planar read), the
/// prefill the static store_q8 + flash dequant; each DECOUPLED side forces per-execute static
/// decode (per-side attn_partial_{k,v}q8 kernels reading one Q8 side and one f16 side). Every
/// scored prefix ends in a decode step, so each of those kernels reads the cache the prefill wrote.
/// A broken quantize/dequant, a mis-gated kernel or a wrong planar scales base (`cap`) moves the
/// logits off the CPU's.
///
/// The session path (a q8_0 pair through `generate_vulkan_session`) keeps a text check: q8 tracks
/// the CPU closely enough that a collapsed generation there is a bug, not a near-tie.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_kv_q8_tracks_cpu() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    assert_vulkan_kv_formats_track_the_cpu(
        &path,
        &[("q8_0", "q8_0"), ("q8_0", "f16"), ("f16", "q8_0")],
    );

    let model = model_cfg(&path, |c| kv_types(c, "q8_0", "q8_0"));
    let mut sess = model.vulkan_session(512).expect("q8 session");
    let mut out = String::new();
    model
        .generate_vulkan_session(&mut sess, &kv_check_prompt(), 24, None, |p| out.push_str(p))
        .expect("q8 session gen");
    assert!(
        !is_degenerate(&out),
        "Q8 session Vulkan output degenerate: {:?}",
        out.chars().take(64).collect::<String>()
    );
}

/// The other KV cache formats on the Vulkan seam, scored numerically by
/// [`assert_vulkan_kv_formats_track_the_cpu`]: the low-bit block quants q4_0/q4_1/q5_0/q5_1/iq4_nl
/// (a quantizing WriteKv, quant_kv, plus a dequant→f16 prepass, dequant_kv_f16, feeding the f16
/// attention), the dense f32/bf16 caches (coupled), and the TurboQuant widths (quant_turbo plus
/// dequant_turbo_f16). The quantized ones run on V with K=f16, since K needs higher precision;
/// pq2_0m is [`gpu_seam_kv_pq2_0m_v_tracks_cpu`]'s.
///
/// No text assertion: greedy text on a 0.6B model with a 2-bit V cache sits close enough to a tie
/// that it degenerated on the 7900 XTX and not on an integrated GPU (2026-11-13) while the logits
/// tracked the CPU equally well on both.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_kv_formats_track_cpu() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    assert_vulkan_kv_formats_track_the_cpu(
        &path,
        &[
            ("f16", "q4_0"),
            ("f16", "q4_1"),
            ("f16", "q5_0"),
            ("f16", "q5_1"),
            ("f16", "iq4_nl"),
            ("f32", "f32"),
            ("bf16", "bf16"),
            ("f16", "turbo2"),
            ("f16", "turbo3"),
            ("f16", "turbo4"),
        ],
    );
}

/// pq2_0m on V, the way [`gpu_seam_kv_formats_track_cpu`] scores the other formats, on
/// Ternary-Bonsai-2-2B: on Qwen3-0.6B a last-bit change before the write moves the CPU's own
/// rows as far as the floor (`B-PQ2_0M-BOUNDS`), so that model cannot judge it. Both sides at
/// pq2_0m are the KvPq2_0m path class's, which has no tolerance rows yet (`B-PQ2_0M-BOUNDS`).
#[test]
#[ignore = "requires a Vulkan GPU and Ternary-Bonsai-2-2B Q2_0"]
fn gpu_seam_kv_pq2_0m_v_tracks_cpu() {
    let path = need_model!(bonsai2_2b(), "Ternary-Bonsai-2-2B Q2_0");
    let mut _tlk = test_serial_lock();
    assert_vulkan_kv_formats_track_the_cpu(&path, &[("f16", "pq2_0m")]);
}

/// [`gpu_seam_int8_prefill_tracks_cpu`]'s floor: the shipped prefill (the int8 coopmat GEMM, f16
/// KV) against the CPU reference on the KV-format test's prompt and prefixes. Measured worst
/// 0.9984 on the 7900 XTX (2026-11-15; 0.9996 with the GEMM pinned to f16 activations); a
/// prefill whose GEMM misreads its weights measures far below.
const VULKAN_INT8_PREFILL_COSINE_MIN: f64 = 0.995;

/// The shipped Vulkan prefill — the int8 coopmat K-quant GEMM where the device runs it, f16 KV —
/// scored against the CPU reference on the KV-format test's prompt and prefixes, which pin the
/// GEMM to f16 activations to isolate the cache. Its logits must differ from that pinned path's
/// (or the int8 GEMM never ran) and stay above [`VULKAN_INT8_PREFILL_COSINE_MIN`].
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_int8_prefill_tracks_cpu() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    // The same config the model below loads with, so a forced wave64 run (no coopmat) skips here.
    let armed = infr_testkit::gpu_or_skip(infr_vulkan::VulkanBackend::new_with(
        std::sync::Arc::new(env_cfg()),
    ))
    .is_some_and(|vk| vk.int8_coopmat_prefill());
    if !armed {
        eprintln!(
            "gpu_seam_int8_prefill_tracks_cpu: no int8 coopmat prefill GEMM on this device — skipped"
        );
        return;
    }
    let r = kv_vulkan_reference(&path);
    let model = model_cfg(&path, |c| kv_types(c, "f16", "f16"));
    let rows: Vec<Vec<f32>> = r
        .prefixes
        .iter()
        .map(|&p| {
            model
                .prefill_logits_vulkan(&r.ids[..p])
                .expect("vulkan logits")
        })
        .collect();
    let digests = |rs: &[Vec<f32>]| rs.iter().map(|row| logits_digest(row)).collect::<Vec<_>>();
    assert!(
        digests(&rows) != digests(&r.f16),
        "the default prefill produced the f16-activation GEMM's logits bit for bit — the int8 coopmat GEMM never ran"
    );
    assert_vulkan_kv_rows_track_the_cpu(
        &path,
        "f16",
        "f16",
        r,
        &rows,
        VULKAN_INT8_PREFILL_COSINE_MIN,
    );
}

/// Multi-slot KV prefix sharing: two INTERLEAVED conversations with a common long prefix (a
/// "system prompt"). Conversation B must (a) generate exactly what a fresh full prefill does,
/// (b) prefill only past the shared prefix (its slot was SEEDED by a device-side KV copy from
/// A's slot), and (c) not evict A — A's next turn still extends its own slot cheaply.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_multi_slot_prefix_sharing() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "Qwen3-0.6B");
    let model = model_default(&path);
    let mut sess = model.vulkan_session(512).expect("session");

    // A long shared prefix (stands in for a system prompt) + two different questions.
    let sys = "You are a terse geography assistant. Answer in one word only, no punctuation, \
               no explanations, never refuse, always answer with just the single word asked for. ";
    let pa = format!("{sys}The capital of France is");
    let pb = format!("{sys}The capital of Germany is");

    let mut ta = String::new();
    let sa = model
        .generate_vulkan_session(&mut sess, &pa, 8, None, |p| ta.push_str(p))
        .expect("conv A");
    assert!(sa.n_prompt > 0);

    // Conversation B: different question, same system prefix → new slot seeded from A's.
    let mut tb = String::new();
    let sb = model
        .generate_vulkan_session(&mut sess, &pb, 8, None, |p| tb.push_str(p))
        .expect("conv B");
    // The shared prefix must NOT have been re-prefilled (only B's short suffix).
    assert!(
        sb.n_prompt < sa.n_prompt / 2,
        "conv B prefilled {} tokens (conv A: {}) — prefix seeding didn't kick in",
        sb.n_prompt,
        sa.n_prompt
    );

    // Conversation A continues — its slot must still be intact (suffix-only prefill again).
    let pa2 = format!("{pa}{ta} And the capital of Spain is");
    let mut ta2 = String::new();
    let sa2 = model
        .generate_vulkan_session(&mut sess, &pa2, 8, None, |p| ta2.push_str(p))
        .expect("conv A turn 2");
    // The fresh runs are compared on their text alone and touch no slot of the session, so the
    // session's backend is freed before they open theirs: on a small card the two do not fit side
    // by side.
    drop(sess);
    settle_freed_vram(None);

    let fresh_b = model.generate_dense_vulkan(&pb, 8).expect("fresh B");
    assert_eq!(
        tb.trim(),
        fresh_b.trim(),
        "seeded-slot generation diverged from a fresh full prefill"
    );
    settle_freed_vram(None);
    let fresh_a2 = model.generate_dense_vulkan(&pa2, 8).expect("fresh A2");
    assert_eq!(
        ta2.trim(),
        fresh_a2.trim(),
        "conv A slot was clobbered by B"
    );
    assert!(
        sa2.n_prompt < sa.n_prompt / 2,
        "conv A turn 2 prefilled {} tokens — its slot was evicted",
        sa2.n_prompt
    );
}

/// Speculative decoding must emit EXACTLY the target-only greedy stream, end to end. The
/// contract is structural — every committed token is either checked against or produced by a
/// verify-forward argmax — but the verify forward runs the batched f16 GEMM/cmm path while
/// target-only decode uses the exact-f32 GEMV, so a near-tie logit could in principle split
/// them; this test pins the equivalence on a real generation. Self-spec (draft == target)
/// keeps it to one model download; the accept/commit machinery is identical to a small-draft
/// pair (the driver never knows the models are the same file).
#[cfg(target_os = "macos")]
#[test]
fn metal_spec_decode_matches_target_only_greedy() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let target = model_default(&path);
    let draft = model_default(&path);
    let prompt = target
        .render_chat("Write a short paragraph about the ocean.")
        .expect("render chat");

    let mut plain = String::new();
    {
        let mut sess = target.metal_session(1024).expect("target-only session");
        target
            .generate_metal_session(&mut sess, &prompt, 64, None, |p| plain.push_str(p))
            .expect("target-only greedy");
    }

    let mut spec = String::new();
    {
        let mut ts = target.metal_session(1024).expect("spec target session");
        let mut ds = draft.metal_session(1024).expect("spec draft session");
        target
            .generate_metal_spec(&mut ts, &draft, &mut ds, &prompt, 64, 6, |p| {
                spec.push_str(p)
            })
            .expect("spec decode");
    }

    assert_eq!(
        spec, plain,
        "speculative stream diverged from target-only greedy"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn metal_decode_chain_matches_per_token_greedy() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let per = model_cfg(&path, |c| c.spec.decode_chain = 1);
    let prompt = per
        .render_chat("Explain why the sky is blue in two sentences.")
        .expect("render chat");

    let mut per_token = String::new();
    per.generate_metal(&prompt, 32, None, |p| per_token.push_str(p))
        .expect("per-token greedy");

    let chain = model_cfg(&path, |c| c.spec.decode_chain = 8);
    let mut chained = String::new();
    chain
        .generate_metal(&prompt, 32, None, |p| chained.push_str(p))
        .expect("chained greedy");

    assert_eq!(chained, per_token, "chained Metal decode diverged");
}

#[cfg(target_os = "macos")]
#[test]
fn metal_decode_chain_matches_per_token_sampling() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    // The SAME seeded sampler on both runs — the whole point is that the chained replay draws
    // the identical xorshift stream the per-token path does.
    let sampling = |c: &mut infr_llama::EngineConfig, chain: usize| {
        c.sampling.temp = 0.7;
        c.sampling.top_k = 20;
        c.sampling.top_p = 0.95;
        c.sampling.seed = Some(47);
        c.spec.decode_chain = chain;
    };
    let per = model_cfg(&path, |c| sampling(c, 1));
    let prompt = per
        .render_chat("Explain why the sky is blue in two sentences.")
        .expect("render chat");

    let mut per_token = String::new();
    per.generate_metal(&prompt, 32, None, |p| per_token.push_str(p))
        .expect("per-token sampling");

    let chain = model_cfg(&path, |c| sampling(c, 8));
    let mut chained = String::new();
    chain
        .generate_metal(&prompt, 32, None, |p| chained.push_str(p))
        .expect("chained sampling");

    assert_eq!(chained, per_token, "chained Metal sampling diverged");
}

/// Metal twin of [`gpu_seam_multi_slot_prefix_sharing`]: the same interleaved-conversation
/// contract through `DenseMetalSession`'s slot pool — fork shares the one weight upload
/// (Arc), seeding is the backend-generic `copy_buffer`, and every slot switch re-records the
/// decode replay tape (its fingerprint covers the bound KV/IO buffer addresses).
#[cfg(target_os = "macos")]
#[test]
fn metal_seam_multi_slot_prefix_sharing() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let mut sess = model.metal_session(512).expect("session");

    let sys = "You are a terse geography assistant. Answer in one word only, no punctuation, \
               no explanations, never refuse, always answer with just the single word asked for. ";
    let pa = format!("{sys}The capital of France is");
    let pb = format!("{sys}The capital of Germany is");

    let mut ta = String::new();
    let sa = model
        .generate_metal_session(&mut sess, &pa, 8, None, |p| ta.push_str(p))
        .expect("conv A");
    assert!(sa.n_prompt > 0);

    // Conversation B: different question, same system prefix → new slot seeded from A's.
    let mut tb = String::new();
    let sb = model
        .generate_metal_session(&mut sess, &pb, 8, None, |p| tb.push_str(p))
        .expect("conv B");
    let mut fresh_b = String::new();
    model
        .generate_metal(&pb, 8, None, |p| fresh_b.push_str(p))
        .expect("fresh B");
    assert_eq!(
        tb.trim(),
        fresh_b.trim(),
        "seeded-slot generation diverged from a fresh full prefill"
    );
    // The shared prefix must NOT have been re-prefilled (only B's short suffix).
    assert!(
        sb.n_prompt < sa.n_prompt / 2,
        "conv B prefilled {} tokens (conv A: {}) — prefix seeding didn't kick in",
        sb.n_prompt,
        sa.n_prompt
    );

    // Conversation A continues — its slot must still be intact (suffix-only prefill again).
    let pa2 = format!("{pa}{ta} And the capital of Spain is");
    let mut ta2 = String::new();
    let sa2 = model
        .generate_metal_session(&mut sess, &pa2, 8, None, |p| ta2.push_str(p))
        .expect("conv A turn 2");
    let mut fresh_a2 = String::new();
    model
        .generate_metal(&pa2, 8, None, |p| fresh_a2.push_str(p))
        .expect("fresh A2");
    assert_eq!(
        ta2.trim(),
        fresh_a2.trim(),
        "conv A slot was clobbered by B"
    );
    assert!(
        sa2.n_prompt < sa.n_prompt / 2,
        "conv A turn 2 prefilled {} tokens — its slot was evicted",
        sa2.n_prompt
    );
}

/// gemma3 (SWA + dual-rope + GeGLU + sandwich norms, hd=256) through the Vulkan seam.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_gemma3() {
    let path = need_model!(gemma3_1b(), "gemma-3-1b");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is the capital of France? Answer briefly.", 16);
}

/// gemma3 Q2_K — unsloth's Q2_K here is a MIXED quant whose ffn up/gate and attn_q are IQ4_NL
/// (down/o/kv are Q3_K, embeddings Q2_K/Q5_0): the only in-tree model file exercising the IQ4_NL
/// warp-GEMM family (native_gemm_warp_iq4nl_{,n128,sk,ag,n128_ag,sk_ag}) and the word-parallel
/// IQ4_NL `dqblk` in the decode GEMV end-to-end.
///
/// NOT the strict token-for-token compare: at 2-bit this 1B model near-ties its greedy argmax
/// within a handful of tokens on every prompt tried ("Paris"+"."-vs-"\n", "One"+","-vs-" ") and
/// the f16-GPU/f32-CPU split forks it into an equally-coherent alternative — verified forking
/// IDENTICALLY on the pre-IQ4_NL-warp tree, so it's the model, not the kernels. A real dequant
/// or GEMM bug corrupts the context and diverges immediately; assert a substantial common prefix
/// instead.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_gemma3_q2k_iq4nl() {
    let path = need_model!(gemma3_1b_q2k(), "gemma-3-1b Q2_K");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let rendered = model
        .render_chat("Count from one to five, digits only.")
        .expect("render chat");
    let mut cpu_txt = String::new();
    model
        // REFERENCE oracle — see `seam_vulkan_matches_cpu`'s doc: at Q2_K the production CPU
        // kernels' int8-activation error is what moves tokens, not the GPU.
        .generate_cpu_reference(&rendered, 16, None, |p| cpu_txt.push_str(p))
        .expect("cpu gen");
    let gpu_txt = model
        .generate_dense_vulkan(&rendered, 16)
        .expect("vulkan seam gen");
    let (ct, gt) = (cpu_txt.trim(), gpu_txt.trim());
    let common = ct
        .char_indices()
        .zip(gt.chars())
        .take_while(|((_, a), b)| a == b)
        .count();
    assert!(
        common >= 16,
        "gemma3 Q2_K (IQ4_NL) seam diverged from the CPU oracle too early \
         (common prefix {common} chars):\ncpu: {ct:?}\ngpu: {gt:?}"
    );
}

/// llama (no qk-norm: standalone INTERLEAVED RoPE — llama.cpp's ROPE_TYPE_NORM — through the
/// f16-out Rope shape, fused KV write, and the rope_f16_dyn record-once replay).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_llama() {
    let path = need_model!(llama32_1b(), "Llama-3.2-1B");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "Count from one to five, digits only.", 16);
}

/// Plain Llama RoPE must produce the same multi-token continuation through Metal's default decode
/// replay and its forced-static path. This specifically guards against replaying token 0's baked
/// RoPE position on later decode steps; static Metal is the same-precision oracle.
#[cfg(target_os = "macos")]
#[test]
fn metal_llama_replay_matches_static() {
    let path = need_model!(llama32_1b(), "Llama-3.2-1B");
    let prompt = model_default(&path)
        .render_chat("Count from one to five, digits only.")
        .expect("render chat");

    // `kernels.vulkan.no_replay` is the SEAM's half of `INFR_SEAM_NO_REPLAY` (the Vulkan
    // adapter reads the same knob the other way round, and its half moved separately) — the
    // runner's replay gate takes it off the model's config, so the mode is a per-model value.
    let run_metal = |no_replay: bool| {
        let model = model_cfg(&path, |c| c.kernels.vulkan.no_replay = no_replay);
        let mut out = String::new();
        model
            .generate_metal(&prompt, 16, None, |p| out.push_str(p))
            .expect("metal generation");
        out
    };

    let replay = run_metal(false);
    let statc = run_metal(true);
    assert_eq!(
        replay, statc,
        "Metal replay diverged from static Llama decode"
    );
}

/// The audit's pooled Metal scratch buffers must remain coherent when attention repeatedly reuses
/// them across layers and tokens. Exercise the coupled-Q8 q-cast and the decoupled-KV dequant
/// prepasses on a prompt wide enough to enter prefill attention before continuing through decode.
#[cfg(target_os = "macos")]
#[test]
fn metal_kv_scratch_paths_are_coherent() {
    const EXPECTED: u64 = 0xef91_912b_db14_c7fd;
    let path = need_model!(llama32_1b(), "Llama-3.2-1B");
    let mut _tlk = test_serial_lock();
    let prompt =
        "Explain how a CPU instruction pipeline works and list its common hazards. ".repeat(6);
    for (k, v) in [
        ("q8_0", "q8_0"),
        ("f16", "q4_1"),
        ("f16", "q5_0"),
        ("f16", "q5_1"),
        ("bf16", "bf16"),
        ("f16", "turbo2"),
        ("f16", "turbo3"),
        ("f16", "turbo4"),
    ] {
        let model = model_cfg(&path, |c| kv_types(c, k, v));
        let rendered = model.render_chat(&prompt).expect("render chat");
        let mut out = String::new();
        model
            .generate_metal(&rendered, 16, None, |p| out.push_str(p))
            .expect("metal generation");
        assert!(
            !out.trim().is_empty(),
            "Metal K={k} V={v} produced no output"
        );
        assert!(
            !is_degenerate(&out),
            "Metal K={k} V={v} output degenerate: {:?}",
            out.chars().take(64).collect::<String>()
        );
        assert_eq!(
            fnv1a(&out),
            EXPECTED,
            "Metal K={k} V={v} generation changed: {out:?}"
        );
    }
}

/// gemma4 (heterogeneous head dims 256/512, V-norm, freq_factors, softcap) through the Vulkan seam.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_gemma4() {
    let path = need_model!(gemma4_12b(), "gemma-4-12b");
    need_resident_room!(path, "gemma-4-12b");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is 2+2? Answer briefly.", 12);
}

/// gemma4 E2B (per-layer embeddings, KV/FFN sharing) through the Vulkan seam (per-token prefill —
fn gemma4_e2b() -> Option<PathBuf> {
    find_gguf("unsloth--gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-Q4_K_M.gguf")
}

// Captured + verified coherent (gemma4 E2B: per-layer input embeds + KV sharing): "The capital of
// France is **Paris**.", a brave-knight story ("Sir Kaelan … kingdom of Eldoria …").
const GEMMA4_E2B_GOLDEN: &[(&str, usize, u64)] = &[
    (
        "The capital of France is",
        32,
        0x689e792098786962, // channel-thought reasoning ("…Analyze the Request… factual question")
    ),
    (
        "Tell me a short story about a brave knight.",
        48,
        0x8909237b9419d782, // channel-thought reasoning (story planning process)
    ),
];

/// gemma4-E2B (per-layer token embeddings) through the Vulkan seam.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_gemma4_e2b() {
    let path = need_model!(gemma4_e2b(), "gemma-4-E2B");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "What is 2+2? Answer briefly.", 12);
}

/// A STREAMED gemma4-E2B keeps the chunk-major order, and a GATE is what makes it — not a panic.
///
/// E2B's layer stack reads `per_layer_inp`, which the graph PROLOGUE builds, so a layer span
/// starting past layer 0 would read an unbound tensor; `build` asserts exactly that. E2B does take
/// the batched-prefill path, so once a streamed model defaulted to layer-major that assert became
/// reachable: `infr bench <e2b> --set paging.cache=200m` panicked with "gemma4-E2B cannot start a
/// layer span past layer 0". `seam::layer_major_prefill` now refuses the architecture and warns.
///
/// The assertion is token identity against the resident run, so this fails both if the gate is
/// removed (panic) and if some later span-capable E2B path returns different tokens.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_streamed_e2b_stays_chunk_major() {
    let path = need_model!(gemma4_e2b(), "gemma-4-E2B");
    let mut _tlk = test_serial_lock();
    let n = 8usize;

    let model = model_default(&path);
    // Several chunks: only a multi-chunk prefill builds more than one span at all.
    let long = "Explain in detail how a transformer processes a sequence of tokens. ".repeat(8);
    let rendered = model.render_chat(&long).expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");
    let pin_chunk = |c: &mut infr_llama::EngineConfig| {
        c.device.ubatch = Some(64);
        c.device.ubatch_specified = true;
    };

    let mut resident_ids = Vec::new();
    model_cfg(&path, pin_chunk)
        .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
        .expect("resident gpu gen");

    // Small enough to force the streaming path, where `layer_major` defaults ON for every other
    // architecture — which is the case that used to panic here.
    let mut streamed_ids = Vec::new();
    model_cfg(&path, |c| {
        pin_chunk(c);
        c.paging.cache = Some(infr_core::SizeSpec::Bytes(200 * 1024 * 1024));
    })
    .generate_vulkan_ids(&prompt_ids, n, |id| streamed_ids.push(id))
    .expect("streamed e2b gpu gen must not panic on a layer span");

    assert_eq!(
        streamed_ids, resident_ids,
        "streamed E2B diverged from the all-resident GPU run"
    );
}

/// qwen3moe (routed-expert Op::MoeFfn) through the Vulkan seam, batched GPU-routed prefill. The
/// batched FFN runs int8 dp4a expert GEMMs (each parity-tested at the inherent ~2e-2 activation-
/// quant tolerance) — a numeric path the f32 CPU oracle can diverge from on a near-tie greedy
/// pick, so per the repo convention this locks its OWN golden (deterministic + read for
/// coherence; refresh with INFR_BLESS=1) instead of comparing token-for-token.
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
    if std::env::var("INFR_BLESS").is_ok() {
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

/// BF16 (float-weight) seam parity: a bf16 model runs on the seam with its projection weights
/// converted to f16 (the matmul_proj / f16-GEMM prefill path) while the norm weights stay f32 (the
/// rmsnorm/qk_norm kernels read f32). Must match the CPU reference oracle token-for-token — proving
/// the float-weight GPU path is correct, not just fast.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_bf16_matches_cpu() {
    let snap = match qwen3_06b() {
        Some(p) => p.parent().unwrap().to_path_buf(),
        None => return,
    };
    let path = snap.join("Qwen3-0.6B-BF16.gguf");
    if !path.exists() {
        eprintln!("skip: no BF16 model");
        return;
    }
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let prompt = model
        .render_chat("What is the capital of France? Answer in one word.")
        .expect("render chat");
    let mut cpu_txt = String::new();
    model
        .generate_cpu(&prompt, 16, None, |p| cpu_txt.push_str(p))
        .expect("cpu gen");
    let gpu_txt = model.generate_dense_vulkan(&prompt, 16).expect("seam gen");
    assert_eq!(
        cpu_txt.trim(),
        gpu_txt.trim(),
        "bf16 seam (f16 projections) diverged from the CPU oracle"
    );
}

// CPU quant coverage: the SAME prompt through every available quantization of Qwen3-0.6B — legacy
// round (Q4_0), k-quants (Q2_K/Q4_K/Q5_K/Q6_K), high-bit (Q8_0), i-quant codebook (IQ4_XS), and float
// (BF16). Each exercises a different dequant/dot path; the per-quant golden hash is locked.
// Missing quants are skipped, except a row marked required (below). Refresh with `INFR_BLESS=1`.
// Re-blessed 2026-11-18 for the int8 activation split (`docs/cpu-activations.md`): Q4_K_M changed
// with `QWEN3_GOLDEN`'s France case, identical natively on Windows and under WSL.
// Every row re-checked 2026-11-19 with all eight files cached, identical natively on Windows and
// under WSL: Q5_K_M, Q6_K and Q8_0 were stale (their files had not been cached at the earlier
// re-blesses) and changed; the other five kept their values. Six of the eight name Paris within
// their 32 tokens; Q6_K stops at "...Let me think. France's capital", and Q2_K opens with a
// doubled `<think>`, repeats the question and never answers. Q5_K_M and BF16 give the same text.
//
// The last field marks a row CI must run: CI's golden job (`INFR_TEST_REQUIRE_MODELS`) downloads
// only `Qwen3-0.6B-Q4_K_M.gguf`, so with that variable set a skipped Q4_K_M row fails, and the
// others may skip.
const QWEN3_QUANT_GOLDEN: &[(&str, usize, u64, bool)] = &[
    ("IQ4_XS", 32, 0xd028ff03b524cb28, false),
    ("Q2_K", 32, 0x6442c2818c12ca56, false),
    ("Q4_0", 32, 0x88221dcfca820246, false),
    ("Q4_K_M", 32, 0x9e2c6fdd3c0e685c, true),
    ("Q5_K_M", 32, 0xb68f96c3aa8d22fe, false),
    ("Q6_K", 32, 0x48871156fbdd0a4c, false),
    ("Q8_0", 32, 0x925b523a6f67356b, false),
    ("BF16", 32, 0xb68f96c3aa8d22fe, false),
];

/// The [`QWEN3_QUANT_GOLDEN`] row for `quant`: the prompt through that quantization of
/// Qwen3-0.6B on the CPU gives the row's golden hash.
fn cpu_golden_qwen3_quant(quant: &str) {
    let mut _tlk = test_serial_lock();
    let &(_, n, want, required) = QWEN3_QUANT_GOLDEN
        .iter()
        .find(|r| r.0 == quant)
        .unwrap_or_else(|| panic!("no golden row {quant}"));
    let bless = std::env::var("INFR_BLESS").is_ok();
    let require = std::env::var_os("INFR_TEST_REQUIRE_MODELS").is_some();
    let prompt = "The capital of France is";
    // A row whose file is not cached is skipped, not failed, unless it is required and
    // `INFR_TEST_REQUIRE_MODELS` is set. The skip line below shows only with `--nocapture` (a
    // passing test's output is hidden), so it is for a person running the test by hand; the
    // required row is what CI enforces.
    let Some(path) = qwen3_quant(quant) else {
        assert!(
            !(require && required),
            "Qwen3-0.6B {quant} is not in the HF cache, and INFR_TEST_REQUIRE_MODELS requires it"
        );
        eprintln!("qwen3 quant golden {quant}: skipped (not in the HF cache)");
        return;
    };
    let model = model_default(&path);
    let out = cpu_gen(&model, prompt, n);
    let h = fnv1a(&out);
    if bless {
        println!("    ({quant:?}, {n}, 0x{h:016x}, {required}),  // {out:?}");
    } else {
        assert_eq!(h, want, "quant {quant} golden changed\n  out: {out:?}");
    }
}

/// One test per [`QWEN3_QUANT_GOLDEN`] row, so the quants run in parallel;
/// `QWEN3_QUANT_TESTS` lists the rows they cover.
macro_rules! qwen3_quant_tests {
    ($($test:ident => $quant:literal,)*) => {
        $(
            #[doc = concat!("[`cpu_golden_qwen3_quant`] on the ", $quant, " row.")]
            #[test]
            fn $test() {
                cpu_golden_qwen3_quant($quant);
            }
        )*
        const QWEN3_QUANT_TESTS: &[&str] = &[$($quant),*];
    };
}

qwen3_quant_tests! {
    cpu_golden_qwen3_quant_iq4_xs => "IQ4_XS",
    cpu_golden_qwen3_quant_q2_k => "Q2_K",
    cpu_golden_qwen3_quant_q4_0 => "Q4_0",
    cpu_golden_qwen3_quant_q4_k_m => "Q4_K_M",
    cpu_golden_qwen3_quant_q5_k_m => "Q5_K_M",
    cpu_golden_qwen3_quant_q6_k => "Q6_K",
    cpu_golden_qwen3_quant_q8_0 => "Q8_0",
    cpu_golden_qwen3_quant_bf16 => "BF16",
}

/// Every [`QWEN3_QUANT_GOLDEN`] row has exactly one test above, so a row added to the table
/// cannot go unchecked.
#[test]
fn every_qwen3_quant_golden_has_one_test() {
    let rows: Vec<&str> = QWEN3_QUANT_GOLDEN.iter().map(|r| r.0).collect();
    assert_eq!(QWEN3_QUANT_TESTS, rows);
}

// ─── Gemma 3 (dense) ────────────────────────────────────────────────────────────

fn gemma3_1b() -> Option<PathBuf> {
    find_gguf("unsloth--gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q4_K_M.gguf")
}

fn gemma3_1b_q2k() -> Option<PathBuf> {
    find_gguf("unsloth--gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q2_K.gguf")
}

// ─── Llama (plain interleaved RoPE, no qk-norm) ────────────────────────────────

fn llama32_1b() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_LLAMA") {
        return Some(PathBuf::from(p));
    }
    find_gguf(
        "unsloth--Llama-3.2-1B-Instruct-GGUF",
        "Llama-3.2-1B-Instruct-Q8_0.gguf",
    )
}

// Captured + verified coherent: "The capital of France is Paris. 😊", a brave-knight short story
// ("The rain in Silverwood always tasted of regret"). Re-blessed: dense Q5_0 Linear
// onto the int8 kernel, then the attention-SIMD reassociation, then the Q8_0 sub-256-in_f fix
// (gemma3-1b's 1152-dim projections are Q8_0, whose CPU dot previously TRUNCATED to 1024 elems —
// see vec_dot_q8_0 routing). The corrected output is token-identical to the Vulkan backend
// (independent int8 impl), so this bless fixes a wrong golden, not a precision drift.
//
// Re-blessed 2026-11-17 when one-row Q5_0 Linear (gemma3-1b's attn_q/attn_k/ffn_gate/ffn_up)
// moved from an f32 dot onto the int8 kernel prefill already ran (docs/backlog.md B201): every
// decode step and the prompt's last token changed rounding, and the knight story's text with
// them; the France case kept its hash. Both halves were computed on the same Ryzen 9 9950X3D,
// natively on Windows and under WSL (Ubuntu 26.04) for the other half, and came out equal. The
// Ubuntu CI runner is the final word on that half: an exact-token golden may not reproduce
// across CPU microarchitectures.
//
// Re-blessed the same day for `infr_core::math` (correctly rounded transcendentals in place of
// the C runtime's): the knight story's text changed, the France case kept its hash; identical
// natively on Windows and under WSL.
// Re-blessed 2026-11-18 for the int8 activation split (`docs/cpu-activations.md`): the knight story's
// stated tone changed ("melancholic and thoughtful" became "melancholic but ultimately hopeful"); identical
// natively on Windows and under WSL.
const GEMMA3_GOLDEN: &[(&str, usize, u64)] = &[
    ("The capital of France is", 32, 0xe5a37ab078db3a2c),
    (
        "Tell me a short story about a brave knight.",
        48,
        0x46bc4897f81235db,
    ),
];

/// CPU-only: Gemma 3 (sandwich norms, GeGLU, dual-RoPE, SWA) golden-hash lock.
#[test]
fn cpu_golden_gemma3() {
    let path = need_model!(gemma3_1b(), "gemma-3-1b");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, GEMMA3_GOLDEN);
}

// ─── SmolLM3 (the llama block, rope skipped on every 4th layer) ──────────────────

fn smollm3_3b() -> Option<PathBuf> {
    find_gguf("unsloth--SmolLM3-3B-GGUF", "SmolLM3-3B-Q4_K_M.gguf")
}

/// `prompt` as a SmolLM3 chat turn that renders the same on every day. The template's default
/// system block stamps `strftime_now`'s date into the prompt, so a golden over `render_chat`
/// would change at midnight; its `/system_override` system message replaces that block with the
/// message's own text, and `/no_think` picks the non-reasoning generation prompt.
fn smollm3_render(model: &infr_llama::SeamModel, prompt: &str) -> String {
    model
        .render_chat_messages(&[
            (
                "system",
                "You are a helpful AI assistant named SmolLM, trained by Hugging Face.                  /system_override /no_think",
            ),
            ("user", prompt),
        ])
        .expect("render chat")
}

// Captured + verified coherent: "The capital of France is Paris. Paris is a city known for its rich
// history, art, fashion, and cuisine. …", and an ocean paragraph ("The ocean is a vast and
// mysterious world, teeming with life …"). Re-blessed 2026-11-18 for the int8 activation split
// (`docs/cpu-activations.md`): the France case used to end the turn after "Paris."; the ocean case
// kept its hash. Identical natively on Windows and under WSL.
//
// Against llama.cpp on the same prompt ids: the ocean case matches for all 32 tokens. The France
// case matches for 7 and then sits on a near tie between end-of-turn and " Paris": both engines'
// prefill of that prefix rank end-of-turn first, while llama.cpp's token-by-token decode ranks
// " Paris" first, which is what `llama-completion` prints ("Paris. Paris is a city …"). The
// measured margins are in docs/backlog.md (B161). Since the activation split infr's text starts
// the same way.
const SMOLLM3_GOLDEN: &[(&str, usize, u64)] = &[
    ("The capital of France is", 32, 0x96c3bb546e0336bf),
    (
        "Write a short paragraph about the ocean.",
        32,
        0x44563169e114b778,
    ),
];

/// CPU-only: SmolLM3 golden-hash lock — the llama graph with rope skipped on the NoPE layers
/// (`Config::is_nope_layer`). How its greedy output compares with llama.cpp's is on
/// [`SMOLLM3_GOLDEN`].
#[test]
#[ignore = "needs SmolLM3-3B in the HF cache"]
fn cpu_golden_smollm3() {
    let path = need_model!(smollm3_3b(), "SmolLM3-3B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let rendered = smollm3_render(&model, "");
    assert!(
        !rendered.contains("Today Date"),
        "the override must drop the dated system block:
{rendered}"
    );
    check_golden_with(&model, |p| smollm3_render(&model, p), SMOLLM3_GOLDEN);
}

/// SmolLM3's NoPE layers write their K unroped, through the same `Op::Copy` path as llama4's;
/// the Vulkan seam must still match the CPU oracle token-for-token.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_smollm3() {
    let path = need_model!(smollm3_3b(), "SmolLM3-3B");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "Write a short paragraph about the ocean.", 32);
}

/// How many record-once decode recordings a short Vulkan session generation on `path` made, and
/// how many tokens it decoded. One recording for the whole decode is the replay path; one per
/// decoded token is a plan compiled per token on a graph the backend could have replayed; none is
/// a decode the backend never replays.
fn vulkan_decode_recordings(path: &std::path::Path) -> (u64, usize) {
    let model = model_default(path);
    let mut sess = model.vulkan_session(256).expect("session");
    eprintln!("vulkan device: {}", sess.device_name());
    let mut out = String::new();
    let stats = model
        .generate_vulkan_session(&mut sess, "The capital of France is", 8, None, |p| {
            out.push_str(p)
        })
        .expect("generation");
    let recordings = sess.decode_recordings();
    eprintln!(
        "{}: {recordings} decode recording(s) for {} decoded token(s): {out:?}",
        path.display(),
        stats.n_gen
    );
    (recordings, stats.n_gen)
}

/// The record-once decode replay is the fast decode path, and nothing about the output shows
/// whether it was taken: since the runner asks the backend after compiling (B157) rather than
/// trusting its own gate, a backend answer that turned "no" for a model that replays would cost a
/// several-fold decode slowdown with every parity test still green. Qwen3 replays: one recording
/// serves its whole decode, where a plan compiled per token would record once per token.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_qwen3_decode_replays_from_one_recording() {
    let path = need_model!(qwen3_06b(), "Qwen3-0.6B");
    let mut _tlk = test_serial_lock();
    let (recordings, n_gen) = vulkan_decode_recordings(&path);
    assert!(n_gen > 1, "too few tokens decoded to tell the paths apart");
    assert_eq!(
        recordings, 1,
        "Qwen3-0.6B decoded {n_gen} tokens without the one record-once replay"
    );
}

/// SmolLM3's NoPE layers write their K through a cast the Vulkan replay has no kernel for, so its
/// decode records nothing (see B157 for what replaying it would take).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_smollm3_decode_records_no_replay() {
    let path = need_model!(smollm3_3b(), "SmolLM3-3B");
    let mut _tlk = test_serial_lock();
    let (recordings, _) = vulkan_decode_recordings(&path);
    assert_eq!(
        recordings, 0,
        "SmolLM3-3B recorded a replay its NoPE layers cannot be decoded by"
    );
}

// ─── ERNIE 4.5 dense (the llama block, SentencePiece vocabulary) ─────────────────

fn ernie4_5_03b() -> Option<PathBuf> {
    find_gguf(
        "unsloth--ERNIE-4.5-0.3B-PT-GGUF",
        "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
    )
}

fn ernie4_5_03b_f16() -> Option<PathBuf> {
    find_gguf(
        "unsloth--ERNIE-4.5-0.3B-PT-GGUF",
        "ERNIE-4.5-0.3B-PT-F16.gguf",
    )
}

/// infr's SentencePiece tokenizer on the ERNIE 4.5 vocabulary gives the ids llama.cpp gives:
/// `llama-tokenize -f <file> --ids --no-bos --no-escape` (special tokens parsed, its default) on
/// each string, with llama.cpp `5676dfbe0`. Covers the space prefix and whitespace runs, CJK,
/// accented Latin, Japanese, Korean, an emoji the vocabulary holds whole (`▁🙂`), byte fallback
/// (the skin-tone modifier after `👍` and the ZWJ family `👨‍👩‍👧` have no piece, so they encode
/// as `<0x..>` byte tokens around the ZWJ piece), and the CONTROL tokens the chat template and the
/// multimodal vocabulary use, which must encode atomically.
#[test]
#[ignore = "needs ERNIE-4.5-0.3B-PT in the HF cache"]
fn ernie4_5_tokenizes_as_llama_cpp() {
    let path = need_model!(ernie4_5_03b(), "ERNIE-4.5-0.3B-PT");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let cases: &[(&str, &[u32])] = &[
        ("Hello world", &[30802, 3135]),
        (
            "  leading spaces,   inner   runs\tand\ttabs\n\nnewlines\n",
            &[
                269, 8143, 15075, 93938, 269, 10411, 269, 11105, 22, 417, 22, 10066, 23, 23, 1158,
                6219, 23,
            ],
        ),
        (
            "北京是中国的首都，它的历史悠久。",
            &[42854, 93986, 14740, 37102, 93956, 6806, 3731, 57960, 93977],
        ),
        (
            "Ünïcödé café naïve — 日本語のテキスト 한국어 🙂",
            &[
                72245, 95964, 93930, 13299, 94039, 89043, 1013, 95964, 698, 2020, 63795, 97290,
                94867, 68598, 67026, 96553, 80529,
            ],
        ),
        (
            "ok 👍🏽 family 👨\u{200d}👩\u{200d}👧!",
            &[
                3098, 93919, 99877, 253, 172, 156, 202, 3982, 93919, 253, 172, 158, 181, 96395,
                253, 172, 158, 182, 96395, 253, 172, 158, 180, 94018,
            ],
        ),
        (
            "<|begin_of_sentence|>User: hi there\nAssistant: ok<|end_of_sentence|></s>",
            &[
                100273, 8933, 93963, 6956, 883, 23, 92267, 93963, 3098, 100272, 2,
            ],
        ),
        (
            "x<mask:1>y <|LOC_5|> 2024-11-13 3.14159",
            &[
                843, 100274, 398, 93919, 100302, 269, 5, 3, 5, 7, 93942, 4, 4, 93942, 4, 6, 93919,
                6, 93937, 4, 7, 4, 8, 12,
            ],
        ),
    ];
    for (text, want) in cases {
        assert_eq!(
            model.encode(text).expect("encode"),
            *want,
            "infr and llama.cpp tokenize {text:?} differently"
        );
    }
}

// Captured + verified coherent on Windows: "The capital of France is **Paris**." (the model ends
// the turn there) and an ocean paragraph ("The ocean is a vast, dynamic body of water …"). How
// infr's greedy output compares with llama.cpp's is in docs/plan/02-ernie4-5.md. The rendered
// prompt opens with the template's `<|begin_of_sentence|>` and no `<s>`, as the reference's
// input does; llama.cpp adds an `<s>` for this file and answers differently (B166).
// Re-blessed 2026-11-18 for the int8 activation split (`docs/cpu-activations.md`): the ocean case's
// second line changed ("a vast, dynamic body of water" became "a vast, vast body of saltwater"); identical
// natively on Windows and under WSL.
const ERNIE4_5_GOLDEN: &[(&str, usize, u64)] = &[
    ("The capital of France is", 32, 0xfd644a0cebde4e73),
    (
        "Write a short paragraph about the ocean.",
        32,
        0xc89d65e468805b5b,
    ),
];

/// CPU-only: ERNIE 4.5 0.3B golden-hash lock — the llama graph with `attention.key_length` heads
/// wider than `n_embd / n_head`.
#[test]
#[ignore = "needs ERNIE-4.5-0.3B-PT in the HF cache"]
fn cpu_golden_ernie4_5() {
    let path = need_model!(ernie4_5_03b(), "ERNIE-4.5-0.3B-PT");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, ERNIE4_5_GOLDEN);
}

fn ernie4_5_21b_a3b() -> Option<PathBuf> {
    find_gguf(
        "unsloth--ERNIE-4.5-21B-A3B-PT-GGUF",
        "ERNIE-4.5-21B-A3B-PT-Q4_K_M.gguf",
    )
}

// Captured + verified coherent: a one-paragraph answer that Paris is the capital, and the numbers
// one to twenty spelled out. The same hashes came out on Windows and on Linux (WSL). On both
// prompts infr's CPU greedy ids equal llama.cpp's (CPU, same chat-rendered ids) for 48 tokens;
// see docs/plan/02-ernie4-5.md.
const ERNIE4_5_MOE_GOLDEN: &[(&str, usize, u64)] = &[
    (
        "What is the capital of France? Answer in one paragraph.",
        32,
        0x2bdcaa6640a6c155,
    ),
    ("Count from one to twenty in words.", 32, 0x181422562a27a9dd),
];

/// CPU-only: ERNIE 4.5 21B-A3B golden-hash lock — the routed FFN behind one leading dense layer,
/// the softmax router with its `exp_probs_b` selection bias, and the ungated shared expert.
#[test]
#[ignore = "needs ERNIE-4.5-21B-A3B-PT in the HF cache"]
fn cpu_golden_ernie4_5_moe() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, ERNIE4_5_MOE_GOLDEN);
}

/// ERNIE 4.5 21B-A3B's prompt prefill through the Vulkan seam against the CPU, in the loose MoE
/// form (`gpu_seam_matches_cpu_qwen35moe`'s doc): six of 64 experts per token is a discrete
/// selection a near tie can flip between the two backends, so the bar is mutual top-5 containment
/// and a cosine floor on the last-row logits rather than equality. The cosine floor sits well
/// under what this pair measures and far above what unrelated rows give
/// (`cpu_prefill_matches_llama_debug_dump`'s table).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_ernie4_5_moe() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    need_resident_room!(path, "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let rendered = model
        .render_chat("Write a short paragraph about the ocean.")
        .expect("render chat");
    let tokens = model.encode(&rendered).expect("encode");
    let cpu_last = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    let gpu_last = model
        .prefill_logits_vulkan(&tokens)
        .expect("vulkan prefill");
    assert_eq!(cpu_last.len(), gpu_last.len(), "logits shape");
    assert!(
        gpu_last.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan prefill output"
    );
    let (cpu_top, gpu_top) = (top_k(&cpu_last, 5), top_k(&gpu_last, 5));
    let max_abs = cpu_last
        .iter()
        .zip(&gpu_last)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let cos = cosine(&cpu_last, &gpu_last);
    println!("cpu    top-5: {cpu_top:?}");
    println!("vulkan top-5: {gpu_top:?}");
    println!("cpu/vulkan max |logit diff| {max_abs}, whole-vocab cosine {cos}");
    assert!(
        cpu_top.iter().any(|&(id, _)| id == gpu_top[0].0)
            && gpu_top.iter().any(|&(id, _)| id == cpu_top[0].0),
        "CPU/Vulkan top tokens are not in each other's top-5: cpu={:?} vulkan={:?}",
        cpu_top[0],
        gpu_top[0]
    );
    assert!(
        cos > 0.99,
        "CPU/Vulkan last-row logits diverged: cosine={cos}"
    );
}

/// Token identity between the Vulkan seam and the CPU oracle on ERNIE 4.5 21B-A3B, on a prompt
/// picked for its margins. Along the 32-token answer ("1. One\n2. Two\n…"), measured on the two
/// paths this test compares (2026-11-14): on the f32 reference CPU backend the oracle uses, the
/// top-1 logit leads the runner-up by 0.5467 at the first token, 0.9894 at the third and at
/// least 4.88 everywhere else; on Vulkan0's prefill by 0.5191 at the first token. At that first
/// token the two paths' logits for the leading pair differ by 0.032 and 0.059, so the smallest
/// lead is about nine times the larger gap. Thinner leads exist elsewhere — infr's production
/// int8-activation CPU path leads by only 0.2335 there — which is why this compares against the
/// reference backend.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_ernie4_5_moe_tokens() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    need_resident_room!(path, "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    seam_vulkan_matches_cpu(&path, "Count from one to twenty in words.", 32);
}

/// The paged MoE expert cache on ERNIE 4.5 21B-A3B: VRAM and DRAM budgets forced below the
/// model, so routed experts stream from the host tier and from the file, must decode the same
/// ids as the all-resident run (`gpu_seam_paged_moe_matches_resident_and_cpu` is the Qwen3-30B
/// twin). The routed experts total 12309626880 bytes over the 27 MoE layers; one layer's banks are
/// 489553920 bytes where its down projection is Q6_K and 424673280 where it is Q4_K. Two budgets,
/// as the pager resolves them (`paging.stats`, Vulkan0): 4 GiB of VRAM holds 1581 of the 5184
/// expert blocks while the 12 GiB DRAM tier holds them all; at 256 MiB / 512 MiB the VRAM arena
/// is floored to 64 slots per pool (one layer's experts per role, above the budget) and the DRAM
/// tier splits into 36 / 75 / 75 / 39 slots across the down-Q6_K / gate / up / down-Q4_K pools,
/// so both down pools hold less than one layer and experts are re-read from the file every layer.
/// Prefill is pinned to one row per chunk on every run so all of them take the same small-m
/// expert kernels and a divergence can only be the pager's.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_paged_ernie4_5_moe_matches_resident() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    need_resident_room!(path, "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    let budgets = [
        ("4 GiB VRAM / 12 GiB DRAM", 4 * GIB, 12 * GIB),
        ("256 MiB VRAM / 512 MiB DRAM", 256 * MIB, 512 * MIB),
    ];
    let legs: Vec<_> = budgets
        .iter()
        .map(|&(what, cache, _)| (what, cache))
        .collect();
    // Every leg is compared with the all-resident run, which the placement must keep resident.
    need_vram_room!(
        resident_run_need(&path, RESIDENT_CTX),
        "ERNIE-4.5-21B-A3B-PT (its all-resident run)"
    );
    let Some(room) = cache_legs_room(&path, "ERNIE-4.5-21B-A3B-PT", &legs) else {
        return;
    };
    let n = 16usize;
    let pin_ubatch = |c: &mut infr_llama::EngineConfig| {
        c.device.ubatch = Some(1);
        c.device.ubatch_specified = true;
    };
    let model = model_cfg(&path, pin_ubatch);
    let rendered = model
        .render_chat("Count from one to twenty in words.")
        .expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");

    let mut resident_ids = Vec::new();
    model
        .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
        .expect("resident gpu gen");
    eprintln!(
        "resident: {:?}",
        model.decode(&resident_ids).expect("decode")
    );

    for ((what, cache, dram), room) in budgets.into_iter().zip(room) {
        if let Err(why) = room {
            eprintln!("skip: the {what} leg, ERNIE-4.5-21B-A3B-PT {why}");
            continue;
        }
        // The run before this one (the resident copy, then the first budget) has dropped its
        // backend; on a 16 GB card its memory still counting would refuse this run's arena.
        settle_freed_vram(None);
        let paged = model_cfg(&path, |c| {
            pin_ubatch(c);
            c.paging.cache = Some(infr_core::SizeSpec::Bytes(cache));
            c.paging.dram = Some(infr_core::SizeSpec::Bytes(dram));
            c.paging.stats = true;
        });
        let mut paged_ids = Vec::new();
        paged
            .generate_vulkan_ids(&prompt_ids, n, |id| paged_ids.push(id))
            .expect("paged gpu gen");
        assert_eq!(
            paged_ids, resident_ids,
            "paged MoE ({what}) diverged from the all-resident GPU run"
        );
    }
}

/// One generation on `sess`, and how many router-id readbacks (`SegmentCuts::drain`) its forwards
/// made.
fn paged_generation(
    model: &infr_llama::SeamModel,
    sess: &mut infr_llama::seam::model::DenseVulkanSession,
    prompt: &str,
    n: usize,
) -> (String, u64) {
    let before = sess.segment_cuts().drain;
    let mut out = String::new();
    model
        .generate_vulkan_session(sess, prompt, n, None, |p| out.push_str(p))
        .expect("paged generation");
    (out, sess.segment_cuts().drain - before)
}

/// The paged MoE cache fills experts no token routed to (`MoePagerSession::request_fills`) when
/// every pool can hold every expert of the model: decode from a short prompt then reaches wholly
/// resident layers, which take the inline path and read no router ids back. With 20 GiB the
/// cache holds every ERNIE-4.5-21B-A3B expert; generations of the same prompt repeat on one
/// session until one makes no readback at all, every expert being resident. The reads behind the
/// fills run on a background thread at the drive's rate, so the bound is on progress, not on the
/// drive: the test fails when several generations in a row fill nothing while readbacks remain
/// (or, as a backstop, after a very generous number of generations). Every generation must decode
/// what the all-resident run decodes, and nothing may be evicted. A filled expert is one this
/// prompt never routes to, so a second prompt follows once the cache is full: whatever it routes
/// to beyond the first prompt's experts it reads from slots only a fill wrote, and it too must
/// decode what the all-resident run decodes.
///
/// At 4 GiB and at 10 GiB of VRAM the pools cannot hold the model, so nothing is filled, and the
/// output is still the resident one.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_paged_moe_fills_until_wholly_resident() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    need_resident_room!(path, "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    const N: usize = 32;
    // Generations in a row with no new fill before the fills count as stuck, and the backstop.
    const STALL_ROUNDS: usize = 8;
    const MAX_ROUNDS: usize = 1024;
    const GIB: u64 = 1 << 30;
    // The cache that holds every expert, then two that cannot hold the model (see below).
    const AMPLE: u64 = 20 * GIB;
    let tight_budgets = [
        ("4 GiB VRAM / 12 GiB DRAM", 4 * GIB, Some(12 * GIB), 2),
        ("10 GiB VRAM", 10 * GIB, None, 4),
    ];
    // Each leg compares with the resident run alone, so any of them can be skipped on its own.
    const AMPLE_LEG: &str = "20 GiB VRAM (every expert)";
    let legs: Vec<_> = [(AMPLE_LEG, AMPLE)]
        .into_iter()
        .chain(
            tight_budgets
                .iter()
                .map(|&(what, cache, _, _)| (what, cache)),
        )
        .collect();
    // Every leg is compared with the all-resident run, which the placement must keep resident.
    need_vram_room!(
        resident_run_need(&path, RESIDENT_CTX),
        "ERNIE-4.5-21B-A3B-PT (its all-resident run)"
    );
    let Some(room) = cache_legs_room(&path, "ERNIE-4.5-21B-A3B-PT", &legs) else {
        return;
    };
    let prompt = "Count from one to twenty in words.";
    let other = "Name three rivers in Europe and the seas they flow into.";
    // One row per prefill chunk, so every run takes the same small-m expert kernels and a
    // divergence can only be the pager's (as in `gpu_seam_paged_ernie4_5_moe_matches_resident`).
    let pin_ubatch = |c: &mut infr_llama::EngineConfig| {
        c.device.ubatch = Some(1);
        c.device.ubatch_specified = true;
    };

    let (want, want_other) = {
        let model = model_cfg(&path, pin_ubatch);
        let mut sess = model.vulkan_session(512).expect("resident session");
        assert!(sess.moe_pager_totals().is_none(), "the resident run paged");
        (
            paged_generation(&model, &mut sess, prompt, N).0,
            paged_generation(&model, &mut sess, other, N).0,
        )
    };
    eprintln!("resident: {want:?} / {want_other:?}");

    if let Err(why) = &room[0] {
        eprintln!("skip: the {AMPLE_LEG} leg, ERNIE-4.5-21B-A3B-PT {why}");
    } else {
        // The ample cache holds every expert, so beside a resident copy still counting it does not
        // fit a 16 GB card.
        settle_freed_vram(None);
        let ample = model_cfg(&path, |c| {
            pin_ubatch(c);
            c.paging.cache = Some(infr_core::SizeSpec::Bytes(AMPLE));
        });
        let mut sess = ample.vulkan_session(512).expect("paged session");
        let (mut rounds, mut stalled, mut filled) = (0, 0, 0);
        loop {
            let (out, drains) = paged_generation(&ample, &mut sess, prompt, N);
            rounds += 1;
            let (stats, fills) = sess.moe_pager_totals().expect("the ample run paged");
            if fills > filled {
                (filled, stalled) = (fills, 0);
            } else {
                stalled += 1;
            }
            eprintln!("round {rounds}: {drains} readbacks, {fills} fills, {stats:?}");
            assert_eq!(
                out, want,
                "round {rounds} diverged from the all-resident run"
            );
            assert_eq!(stats.evictions, 0, "a cache that holds the model evicted");
            if drains == 0 {
                assert!(fills > 0, "no readbacks without a single fill");
                break;
            }
            assert!(
                stalled < STALL_ROUNDS && rounds < MAX_ROUNDS,
                "still {drains} readbacks after {rounds} generations of {N} tokens ({fills} fills, \
                 none in the last {stalled})"
            );
        }
        let (out, drains) = paged_generation(&ample, &mut sess, other, N);
        assert_eq!(
            out, want_other,
            "the second prompt diverged once the cache was full"
        );
        assert_eq!(
            drains, 0,
            "the second prompt read router ids back from a full cache"
        );

        drop(sess);
        drop(ample);
    }

    // Two budgets that cannot hold the model: one that evicts every generation (with a DRAM
    // tier), and one that holds this prompt's routed experts, so that its later generations
    // miss nothing and the demand-first gate in `request_fills` would let fills through. Neither
    // may fill: its pools cannot hold every expert, so a fill could take a slot a routed expert
    // later has to evict for.
    for ((what, cache, dram, rounds), room) in tight_budgets.into_iter().zip(&room[1..]) {
        if let Err(why) = room {
            eprintln!("skip: the {what} leg, ERNIE-4.5-21B-A3B-PT {why}");
            continue;
        }
        settle_freed_vram(None);
        let tight = model_cfg(&path, |c| {
            pin_ubatch(c);
            c.paging.cache = Some(infr_core::SizeSpec::Bytes(cache));
            c.paging.dram = dram.map(infr_core::SizeSpec::Bytes);
        });
        let mut sess = tight.vulkan_session(512).expect("paged session");
        let mut drains = 0;
        for round in 1..=rounds {
            let (out, d) = paged_generation(&tight, &mut sess, prompt, N);
            drains = d;
            assert_eq!(out, want, "{what}, round {round}: diverged");
        }
        let (stats, fills) = sess.moe_pager_totals().expect("the tight run paged");
        eprintln!("{what}: {fills} fills, {drains} readbacks in the last round, {stats:?}");
        assert_eq!(
            fills, 0,
            "{what}: a cache that cannot hold the model filled"
        );
        assert!(drains > 0, "{what}: wholly resident layers without fills");
    }
}

/// ERNIE 4.5 MoE decodes from one record-once recording on Vulkan: the routed FFN is replay-safe
/// (GPU-side top-k feeding id-indexed expert kernels), so the router bias and shared expert must
/// not knock it off that path (see [`gpu_seam_qwen3_decode_replays_from_one_recording`]).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_ernie4_5_moe_decode_replays_from_one_recording() {
    let path = need_model!(ernie4_5_21b_a3b(), "ERNIE-4.5-21B-A3B-PT");
    need_resident_room!(path, "ERNIE-4.5-21B-A3B-PT");
    let mut _tlk = test_serial_lock();
    let (recordings, n_gen) = vulkan_decode_recordings(&path);
    assert!(n_gen > 1, "too few tokens decoded to tell the paths apart");
    assert_eq!(
        recordings, 1,
        "ERNIE-4.5-21B-A3B decoded {n_gen} tokens without the one record-once replay"
    );
}

/// ERNIE 4.5 writes every K through the rope→WriteKv pair the replay fuses, so its decode is one
/// record-once replay, as Qwen3's is (see [`gpu_seam_qwen3_decode_replays_from_one_recording`]).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_ernie4_5_decode_replays_from_one_recording() {
    let path = need_model!(ernie4_5_03b(), "ERNIE-4.5-0.3B-PT");
    let mut _tlk = test_serial_lock();
    let (recordings, n_gen) = vulkan_decode_recordings(&path);
    assert!(n_gen > 1, "too few tokens decoded to tell the paths apart");
    assert_eq!(
        recordings, 1,
        "ERNIE-4.5-0.3B decoded {n_gen} tokens without the one record-once replay"
    );
}

/// Row-count identity on the cached models (`support/row_identity.rs`): a chat prompt prefilled
/// in one chunk, in chunks of 7 and 3, and one row at a time gives the same 8 ids and the same
/// bits in every tensor the prompt's last position and the decode steps write. The families:
/// Qwen3 (Q4_K/Q6_K, QK-norm RoPE), gemma-3 (sliding window, Q5_0 on int8), Qwen3.5 (gated
/// DeltaNet and its convolution, gated attention), LFM3 (short convolution, head gates),
/// ERNIE-4.5 and SmolLM3, and the MoE models ERNIE-4.5-21B-A3B and Qwen3-30B-A3B, whose
/// `Op::MoeFfn` quantizes expert activations to int8 at every row count, each row on its own.
#[test]
#[ignore = "needs the CPU golden models in the HF cache"]
fn cpu_rows_give_the_same_bits_in_any_chunks() {
    let mut _tlk = test_serial_lock();
    let mut ran = 0;
    for (what, path) in [
        ("Qwen3-0.6B", qwen3_06b()),
        ("gemma-3-1b", gemma3_1b()),
        ("Qwen3.5-0.8B", qwen35_08b()),
        ("LFM3-1.7B", lfm3_17b()),
        ("ERNIE-4.5-0.3B", ernie4_5_03b()),
        ("SmolLM3-3B", smollm3_3b()),
        ("ERNIE-4.5-21B-A3B", ernie4_5_21b_a3b()),
        ("Qwen3-30B-A3B", qwen3moe_30b()),
    ] {
        let Some(path) = path else {
            println!("skip: {what} is not cached");
            continue;
        };
        let load = |cfg| infr_llama::SeamModel::load_with(&path, None, cfg).expect("model load");
        let base = env_cfg();
        let model = load(std::sync::Arc::new(base.clone()));
        let prompt = model
            .encode(
                &model
                    .render_chat("Name three rivers in Europe and one fact about each.")
                    .expect("render chat"),
            )
            .expect("encode");
        drop(model);
        row_identity::assert_row_count_identity(what, &load, &base, &prompt, 8, &[512, 7, 3, 1]);
        ran += 1;
    }
    assert!(ran > 0, "no model is cached; nothing was checked");
}

// ─── Qwen3.5 / Qwen3-Next (gated DeltaNet) ──────────────────────────────────────

fn qwen35_08b() -> Option<PathBuf> {
    find_gguf("unsloth--Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf")
}

// Captured + verified coherent (qwen35 / Qwen3-Next: gated-DeltaNet + gated full-attention): "The
// capital of France is **Paris**. It is the largest city …", a knight story ("Elara … Aethelgard").
// Renders with thinking ON (the infr-wide default; INFR_NO_THINK turns it off).
// Re-blessed 2026-11-18 for the int8 activation split (`docs/cpu-activations.md`): the knight
// case's first line changed ("that could lead to" became "that leads to"); identical natively on
// Windows and under WSL.
const QWEN35_GOLDEN: &[(&str, usize, u64)] = &[
    (
        "The capital of France is",
        32,
        0x01829861302f0b8a, // prefilled-think reasoning ("Thinking Process… capital of France")
    ),
    (
        "Tell me a short story about a brave knight.",
        48,
        0x18a492d3e79d00a9, // prefilled-think reasoning (story planning process)
    ),
];

/// CPU-only: qwen35 / Qwen3-Next golden-hash lock (gated-DeltaNet recurrence + conv + gated full
/// attention), through the UNIFIED shared-transformer path (`SeamModel::generate_cpu`, i.e.
/// `seam::generate_dense_cpu` with the `MixerW::DeltaNet` branch) — the same runner every other
/// arch's `cpu_golden_*` test above locks. (Historically this ran through a bespoke qwen35-only
/// seam that lived in `qwen35.rs`; that seam was proven token-identical to this unified path
/// during the cutover and has since been deleted — issue #30.) The `cpu-goldens` CI jobs download
/// the model, so it runs by default and self-skips where the GGUF is absent.
#[test]
fn cpu_golden_qwen35() {
    let path = need_model!(qwen35_08b(), "Qwen3.5-0.8B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, QWEN35_GOLDEN);
}

// ─── qwen35 on the UNIFIED shared-transformer path ─────────────────────────────────
//
// `Config::from_gguf` accepts `arch == "qwen35"` and `seam`'s layer loop has a `MixerW::DeltaNet`
// branch (see `docs/qwen35.md`) — so `SeamModel::load` on a qwen35 GGUF drives the SAME shared
// runner every other arch uses, and production routing (`infr run`/`serve`/`bench` in infr-cli)
// sends qwen35 through this path unconditionally.

/// qwen35's gated-DeltaNet recurrent state is an APPEND-ONLY summary — it can't rewind to an
/// arbitrary shared prefix the way a real KV cache can (see docs/qwen35.md and the no-rewind rule
/// in `seam::generate_dense_backend`). On the unified Vulkan session (`vulkan_session` /
/// `generate_vulkan_session`, the seam twin of `gpu_seam_kv_reuse_matches_fresh`):
///   (a) a prompt that EXACTLY EXTENDS the previous turn's fed sequence continues the recurrent
///       state — suffix-only prefill (`n_prompt` shrinks), output identical to a fresh full prefill.
///   (b) a prompt that does NOT extend it (a divergent turn) must fall back to a FULL re-prefill —
///       `n_prompt` equal to what a brand-new session prefills for the same prompt (proving the
///       state was zero-reset, not silently reused from a wrong point).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn unified_qwen35_session_no_rewind() {
    let path = need_model!(qwen35_08b(), "Qwen3.5-0.8B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "Qwen3.5-0.8B");
    // fixed-length turns, no early EOS stop
    let model = model_cfg(&path, |c| c.sampling.ignore_eos = true);
    let mut sess = model.vulkan_session(512).expect("session");

    let p1 = "The quick brown fox jumps over the lazy dog. The capital of France is";
    let mut t1 = String::new();
    let s1 = model
        .generate_vulkan_session(&mut sess, p1, 8, None, |p| t1.push_str(p))
        .expect("turn 1");
    assert!(s1.n_prompt > 0);

    // (a) EXTENDS turn 1 — suffix-only prefill, must match a fresh full prefill exactly.
    let p2 = format!("{p1}{t1} And the capital of Germany is");
    let mut t2 = String::new();
    let s2 = model
        .generate_vulkan_session(&mut sess, &p2, 8, None, |p| t2.push_str(p))
        .expect("turn 2 (extend)");
    assert!(
        s2.n_prompt < s1.n_prompt,
        "turn 2 prefilled {} tokens — session reuse (extend) didn't kick in",
        s2.n_prompt
    );

    // (b) does NOT extend turn 2 (divergent subject) — the recurrent state can't rewind, so this
    // must be a FULL re-prefill: n_prompt must equal what a BRAND-NEW session prefills (its first
    // call always fully prefills, on every arch), not some smaller partial-prefix reuse.
    let p3 = "Completely different subject entirely: photosynthesis converts";
    let mut t3 = String::new();
    let s3 = model
        .generate_vulkan_session(&mut sess, p3, 8, None, |p| t3.push_str(p))
        .expect("turn 3 (divergent)");
    // The fresh runs are compared on their text and prompt counts alone, so the session's backend
    // is freed before they open theirs: on a small card the two do not fit side by side.
    drop(sess);
    settle_freed_vram(None);

    let fresh2 = model.generate_dense_vulkan(&p2, 8).expect("fresh turn 2");
    assert_eq!(
        t2.trim(),
        fresh2.trim(),
        "extend-session output diverged from a fresh full prefill"
    );
    settle_freed_vram(None);
    let mut fresh_sess = model.vulkan_session(512).expect("fresh session");
    let mut tf3 = String::new();
    let sf3 = model
        .generate_vulkan_session(&mut fresh_sess, p3, 8, None, |p| tf3.push_str(p))
        .expect("fresh turn 3");
    assert_eq!(
        t3.trim(),
        tf3.trim(),
        "post-reset generation diverged from a fresh prefill"
    );
    assert_eq!(
        s3.n_prompt, sf3.n_prompt,
        "divergent turn didn't fully re-prefill (no-rewind rule violated): got {} vs fresh {}",
        s3.n_prompt, sf3.n_prompt
    );
}

// ─── MTP (multi-token prediction) speculative decoding — Phase 1 (issue #33) ────────────────
//
// See docs/mtp.md. Phase 1 only parses `{arch}.nextn_predict_layers` into `Config` (splitting the
// GGUF's `block_count` into trunk + head) and loads/shape-checks the head's own tensors — no MTP
// forward yet, so these tests validate LOADING + the `h`-tap primitive Phase 2 needs, not drafting.

fn qwen35_4b_mtp() -> Option<PathBuf> {
    find_gguf("unsloth--Qwen3.5-4B-MTP-GGUF", "Qwen3.5-4B-UD-Q4_K_XL.gguf")
}

/// The 4B MTP GGUF's `qwen35.block_count=33` INCLUDES the head layer
/// (`qwen35.nextn_predict_layers=1`) — `Config::from_gguf` must split it into a 32-layer TRUNK +
/// `n_layer_nextn=1` (today, before this phase, the trunk layer loop would misclassify `blk.32` as
/// a gated-DeltaNet layer and fail on missing `ssm_*` tensors — see `Config::n_layer_nextn`'s doc).
/// `mtp::load_mtp_head` must then find every required head tensor and correctly report the three
/// optional `nextn.*` fallback tensors ABSENT — this shipped GGUF's live path is 100% fallback to
/// the main model's `token_embd`/`output`/`output_norm` (see `docs/mtp.md`'s confirmed dump).
#[test]
#[ignore = "needs Qwen3.5-4B-MTP in the HF cache"]
fn mtp_gguf_loads() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf on the MTP GGUF");
    assert_eq!(cfg.n_layer, 32, "trunk n_layer must exclude the MTP head");
    assert_eq!(cfg.n_layer_nextn, 1, "qwen35.nextn_predict_layers=1");

    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");
    assert_eq!(
        head.il, 32,
        "the head sits immediately after the 32-layer trunk"
    );
    println!("MTP head tensors (blk.{}):", head.il);
    println!("  attn_norm              {:?}", head.attn_norm.shape);
    println!("  attn_q (interleaved q+gate) {:?}", head.attn_q.shape);
    println!("  attn_k                 {:?}", head.attn_k.shape);
    println!("  attn_v                 {:?}", head.attn_v.shape);
    println!("  attn_q_norm            {:?}", head.attn_q_norm.shape);
    println!("  attn_k_norm            {:?}", head.attn_k_norm.shape);
    println!("  attn_output            {:?}", head.attn_output.shape);
    println!(
        "  post_attention_norm    {:?}",
        head.post_attention_norm.shape
    );
    println!("  ffn_gate               {:?}", head.ffn_gate.shape);
    println!("  ffn_up                 {:?}", head.ffn_up.shape);
    println!("  ffn_down               {:?}", head.ffn_down.shape);
    println!("  nextn.eh_proj          {:?}", head.eh_proj.shape);
    println!("  nextn.enorm            {:?}", head.enorm.shape);
    println!("  nextn.hnorm            {:?}", head.hnorm.shape);
    println!(
        "  nextn.embed_tokens     {:?} (fallback: main tok_embd)",
        head.embed_tokens.as_ref().map(|t| &t.shape)
    );
    println!(
        "  nextn.shared_head_head {:?} (fallback: main lm_head)",
        head.shared_head_head.as_ref().map(|t| &t.shape)
    );
    println!(
        "  nextn.shared_head_norm {:?} (fallback: main output_norm)",
        head.shared_head_norm.as_ref().map(|t| &t.shape)
    );

    // Confirmed dump (docs/mtp.md): the shipped GGUF omits `embed_tokens`/`shared_head_head` (so
    // those fall back to the main model's `token_embd`/tied lm_head) but DOES ship its own
    // `shared_head_norm` (unlike the other two, this one is NOT a fallback in this GGUF).
    assert!(head.embed_tokens.is_none(), "confirmed absent in this GGUF");
    assert!(
        head.shared_head_head.is_none(),
        "confirmed absent in this GGUF"
    );
    assert!(
        head.shared_head_norm.is_some(),
        "confirmed PRESENT in this GGUF (docs/mtp.md)"
    );
}

/// The 0.8B (nextn-free) GGUF has no `nextn_predict_layers` key — `Config::from_gguf` must parse
/// it exactly as before this phase (`n_layer_nextn=0`, `n_layer` unchanged). Run alongside this:
/// `timeout 600 cargo test --release -p infr-llama --test cpu_backend unified_qwen35 -- --nocapture`
/// proves the TRUNK FORWARD itself (not just `Config` parsing) is byte-for-byte untouched.
#[test]
#[ignore = "needs Qwen3.5-0.8B in the HF cache"]
fn qwen35_trunk_unaffected() {
    let path = need_model!(qwen35_08b(), "Qwen3.5-0.8B");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    assert_eq!(cfg.n_layer_nextn, 0, "0.8B has no MTP head");
    assert_eq!(
        cfg.n_layer, 24,
        "trunk layer count must be unaffected by the nextn parsing"
    );
}

/// The h-tap (`SeamModel::prefill_logits_and_h_cpu`, issue #33's Phase 2 primitive): the captured
/// `h` row must be EXACTLY the lm_head's input for the SAME forward's logits row — i.e.
/// `lm_head(h) == logits` for qwen35 (a plain tied/untied GEMV, no softcap — `Config::final_softcap`
/// is 0 for every qwen35 model, unlike gemma). Host-recomputes the GEMV from the same dequantized
/// weight the graph used, in the same f32 precision, so this should match near bit-exactly.
#[test]
#[ignore = "needs Qwen3.5-0.8B in the HF cache"]
fn h_tap_matches_lm_head() {
    let path = need_model!(qwen35_08b(), "Qwen3.5-0.8B");
    let model = model_default(&path);
    let tokens = model.encode("The capital of France is").expect("encode");

    let (logits, h) = model
        .prefill_logits_and_h_cpu(&tokens)
        .expect("prefill_logits_and_h_cpu");
    let cfg = model.config();
    assert_eq!(h.len(), cfg.n_embd, "h is one row: [n_embd]");
    assert_eq!(logits.len(), cfg.vocab, "logits is one row: [vocab]");

    // Host lm_head: the SAME tensor `build`'s `wload` picks (`output.weight`, or — tied — the
    // quantized `token_embd.weight`), fully dequantized here (vs the graph's lazy per-row dequant)
    // — same math, different (irrelevant) dequant call site.
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let lm_name = if g.tensors().iter().any(|t| t.name == "output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let info = g
        .tensors()
        .iter()
        .find(|t| t.name == lm_name)
        .expect("lm_head tensor")
        .clone();
    let bytes = g.tensor_bytes(lm_name).expect("lm_head bytes");
    let w = infr_gguf::dequant::dequant_block(info.dtype, bytes).expect("dequant lm_head");
    let ne = cfg.n_embd;
    let vocab = cfg.vocab;
    assert_eq!(w.len(), ne * vocab, "lm_head dequant length");

    let mut host_logits = vec![0f32; vocab];
    for (v, out) in host_logits.iter_mut().enumerate() {
        let row = &w[v * ne..v * ne + ne];
        *out = row.iter().zip(&h).map(|(&wv, &hv)| wv * hv).sum();
    }
    let max_abs = logits
        .iter()
        .zip(&host_logits)
        // NaN-propagating: `f32::max` would drop a NaN logit and report agreement.
        .fold(0f32, |m, (&a, &b)| {
            let d = (a - b).abs();
            if m.is_nan() || d.is_nan() {
                f32::NAN
            } else {
                m.max(d)
            }
        });
    let max_val = logits.iter().fold(1e-6f32, |m, &v| m.max(v.abs()));
    let rel = max_abs / max_val;
    // token_embd here is Q6_K: the graph's `Op::Linear` runs a quantized-activation integer dot
    // (q8 x q6_k) while this test's host GEMV runs a plain f32 dot over the fully dequantized
    // weight — the two paths agree to quantization tolerance, not bit-exactly.
    println!(
        "h_tap_matches_lm_head: max|graph-host|={max_abs:.6} (logit magnitude ~{max_val:.3}, rel={rel:.6})"
    );
    // 2% relative tolerance: the graph quantizes its OWN activation (q8) before the integer
    // Q6_K dot, while this host GEMV stays f32 throughout — a different (not buggy) arithmetic
    // path; measured ~1.1% on this model (see the printed `rel` above). A truly bit-exact check
    // would need to replicate the q8-activation Q6_K dot kernel host-side, which is out of scope
    // for a Phase 1 wiring check — the point here is "no missing/extra op between `h` and
    // `logits`", not quant-kernel bit-parity (that's covered elsewhere by the CPU/GPU goldens).
    assert!(
        rel < 0.02,
        "lm_head(h) diverged from the graph's logits: max abs diff {max_abs} (rel {rel})"
    );
}

// ─── MTP Phase 2: the head forward + the draft loop (issue #33) ─────────────────────────────
//
// See docs/mtp.md. Phase 2 builds the head's own 1-layer forward + the catch_up/draft driver
// primitives (`crate::mtp`) — these tests drive the ACTUAL 4B MTP GGUF's head, not just load it.

/// Prime a fresh [`infr_llama::mtp::MtpHeadSession`] over `prompt_tokens`: prefill the TRUNK on the
/// CPU backend (capturing `h` for every prompt row via the Phase-1 VERIFY tap), then `catch_up` the
/// head over the whole prompt in one call. Returns the session plus `(last_token, pending_h)` —
/// `draft`'s starting point (`docs/mtp.md`'s `process()`/`pending_h` handoff).
fn prime_head<'a>(
    model: &'a infr_llama::SeamModel,
    head: &infr_llama::mtp::MtpHeadWeights,
    cpu_be: &'a infr_cpu::CpuBackend,
    g: &infr_gguf::Gguf,
    max_ctx: usize,
    prompt_tokens: &[u32],
) -> (infr_llama::mtp::MtpHeadSession<'a>, u32, Vec<f32>) {
    let (_logits, h_rows) = model
        .verify_logits_and_h_cpu(prompt_tokens)
        .expect("verify_logits_and_h_cpu");
    let ne = model.config().n_embd;
    assert_eq!(h_rows.len(), prompt_tokens.len() * ne, "h per prompt row");

    let mut sess = infr_llama::mtp::MtpHeadSession::new_cpu(
        cpu_be,
        g,
        model.config(),
        model.engine_cfg(),
        head,
        model.token_embd().unwrap(),
        max_ctx,
    )
    .expect("MtpHeadSession::new_cpu");

    // docs/mtp.md's process(): the head decodes the SAME tokens with `h` shifted right by one
    // (`embd[i] = h_tgt[i-1]`); row 0 has no predecessor in a fresh session, so it's paired with a
    // zero `pending_h` (`speculative.cpp`'s `pending_h` starts zero-initialized — see
    // `common_speculative_impl_draft_mtp`'s ctor, `pending_h.assign(n_seq, vector<float>(n_embd,
    // 0.0f))` — there IS no earlier target row to have produced a real one).
    let mut shifted_h = vec![0f32; prompt_tokens.len() * ne];
    if prompt_tokens.len() > 1 {
        shifted_h[ne..].copy_from_slice(&h_rows[..(prompt_tokens.len() - 1) * ne]);
    }
    infr_llama::mtp::catch_up(&mut sess, prompt_tokens, &shifted_h, 0).expect("catch_up");

    let id_last = *prompt_tokens.last().expect("nonempty prompt");
    let pending_h = h_rows[(prompt_tokens.len() - 1) * ne..].to_vec();
    (sess, id_last, pending_h)
}

/// The head forward, end to end, on the real 4B MTP GGUF: prefill a short prompt on the TRUNK
/// (capturing `h` via the Phase-1 tap), `catch_up` the head over it, then `draft` 6 tokens
/// (`--spec-draft-n-max 6`, matching `docs/mtp.md`'s oracle run). Asserts every logits row is
/// finite (no NaN/Inf — the eh_proj concat layout is exactly the kind of bug that would show up as
/// garbage here) and prints the drafted ids + top-1 probabilities.
#[test]
#[ignore = "needs Qwen3.5-4B-MTP in the HF cache"]
fn mtp_head_forward_finite() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");
    let model = model_default(&path);

    let prompt_tokens = model.encode("The capital of France is").expect("encode");
    let cpu_be = infr_cpu::CpuBackend::new();
    let n_max = 6usize;
    let max_ctx = prompt_tokens.len() + n_max + 4;
    let (mut sess, id_last, pending_h) =
        prime_head(&model, &head, &cpu_be, &g, max_ctx, &prompt_tokens);

    let drafted = infr_llama::mtp::draft(
        &mut sess,
        id_last,
        &pending_h,
        prompt_tokens.len(),
        infr_llama::mtp::DEFAULT_P_MIN,
        n_max,
    )
    .expect("draft");

    println!(
        "mtp_head_forward_finite: drafted {} token(s):",
        drafted.len()
    );
    for (i, &(id, p)) in drafted.iter().enumerate() {
        println!("  [{i}] id={id} p={p:.4}");
    }
    assert!(
        !drafted.is_empty(),
        "p_min=0.0 should always draft n_max tokens"
    );
    assert_eq!(drafted.len(), n_max, "p_min=0.0 never stops the loop early");
    for &(id, p) in &drafted {
        assert!(
            p.is_finite() && (0.0..=1.0).contains(&p),
            "top1 prob out of range: {p}"
        );
        assert!((id as usize) < cfg.vocab, "drafted id out of vocab range");
    }
}

/// CPU/Vulkan parity: the SAME trunk-captured `h` (CPU, per `mtp_head_forward_finite`'s doc — only
/// the HEAD differs between the two calls below) drafted through the head on both backends must
/// produce the IDENTICAL token sequence (dense head, no MoE/routing noise to legitimately diverge
/// on — unlike the CPU/GPU generation goldens elsewhere in this file, which tolerate divergence).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn mtp_head_cpu_vulkan_parity() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");
    let model = model_default(&path);

    let prompt_tokens = model.encode("The capital of France is").expect("encode");
    let n_max = 6usize;
    let max_ctx = prompt_tokens.len() + n_max + 4;

    let cpu_be = infr_cpu::CpuBackend::new();
    let (mut cpu_sess, id_last, pending_h) =
        prime_head(&model, &head, &cpu_be, &g, max_ctx, &prompt_tokens);
    let cpu_drafted = infr_llama::mtp::draft(
        &mut cpu_sess,
        id_last,
        &pending_h,
        prompt_tokens.len(),
        infr_llama::mtp::DEFAULT_P_MIN,
        n_max,
    )
    .expect("cpu draft");

    let vk = infr_vulkan::VulkanBackend::new().expect("vulkan init");
    let mut vk_sess = infr_llama::mtp::MtpHeadSession::new_vulkan(
        &vk,
        &g,
        model.config(),
        model.engine_cfg(),
        &head,
        model.token_embd().unwrap(),
        max_ctx,
    )
    .expect("MtpHeadSession::new_vulkan");
    let ne = model.config().n_embd;
    let mut shifted_h = vec![0f32; prompt_tokens.len() * ne];
    if prompt_tokens.len() > 1 {
        let (_logits, h_rows) = model
            .verify_logits_and_h_cpu(&prompt_tokens)
            .expect("verify_logits_and_h_cpu");
        shifted_h[ne..].copy_from_slice(&h_rows[..(prompt_tokens.len() - 1) * ne]);
    }
    infr_llama::mtp::catch_up(&mut vk_sess, &prompt_tokens, &shifted_h, 0).expect("vk catch_up");
    let vk_drafted = infr_llama::mtp::draft(
        &mut vk_sess,
        id_last,
        &pending_h,
        prompt_tokens.len(),
        infr_llama::mtp::DEFAULT_P_MIN,
        n_max,
    )
    .expect("vk draft");

    let cpu_ids: Vec<u32> = cpu_drafted.iter().map(|&(id, _)| id).collect();
    let vk_ids: Vec<u32> = vk_drafted.iter().map(|&(id, _)| id).collect();
    println!("mtp_head_cpu_vulkan_parity: cpu={cpu_ids:?} vulkan={vk_ids:?}");
    assert_eq!(cpu_ids, vk_ids, "CPU/Vulkan MTP head drafts diverged");
}

/// Regression: the fused on-device `draft_chain` (one submit for all `n_max` steps) MUST draft the
/// EXACT same token ids as the per-step `draft()` from an identical primed state. Both run on
/// Vulkan and use the same GPU `Op::ArgmaxProb`; the only difference is graph structure, so any
/// divergence is a chain-graph bug. Guards the `decode_eligible` fix: the unrolled chain's
/// all-`rows==1` attentions used to (wrongly) qualify for record-once decode replay, which drives
/// every pos-dependent op from ONE shared params position — collapsing all `n_max` steps onto the
/// same KV row / RoPE angle / kv_len and corrupting every step past the first. Fuzzes several
/// realistic primed states (each prompt row's trunk-`h` as `pending_h`, varied `id_last`).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn mtp_draft_chain_matches_per_step() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");
    let model = model_default(&path);
    let ne = cfg.n_embd;
    let n_max = 6usize;

    let prompt_tokens = model.encode("The capital of France is").expect("encode");
    let p = prompt_tokens.len();
    let max_ctx = p + n_max + 4;

    let vk = infr_vulkan::VulkanBackend::new().expect("vulkan init");
    let mut sess = infr_llama::mtp::MtpHeadSession::new_vulkan(
        &vk,
        &g,
        model.config(),
        model.engine_cfg(),
        &head,
        model.token_embd().unwrap(),
        max_ctx,
    )
    .expect("MtpHeadSession::new_vulkan");
    assert!(sess.can_draft_chain(), "vulkan should support draft_chain");

    let (_logits0, h_rows0) = model
        .verify_logits_and_h_cpu(&prompt_tokens)
        .expect("verify_logits_and_h_cpu");
    let mut shifted_h = vec![0f32; p * ne];
    if p > 1 {
        shifted_h[ne..].copy_from_slice(&h_rows0[..(p - 1) * ne]);
    }
    infr_llama::mtp::catch_up(&mut sess, &prompt_tokens, &shifted_h, 0).expect("catch_up");

    for r in 0..p {
        let h_r = h_rows0[r * ne..(r + 1) * ne].to_vec();
        for &tok in &[prompt_tokens[r], (r as u32 * 997 + 13) % cfg.vocab as u32] {
            let per_step: Vec<u32> = infr_llama::mtp::draft(
                &mut sess,
                tok,
                &h_r,
                p,
                infr_llama::mtp::DEFAULT_P_MIN,
                n_max,
            )
            .expect("draft")
            .iter()
            .map(|&(id, _)| id)
            .collect();
            let chained = sess.draft_chain(tok, &h_r, p, n_max).expect("draft_chain");
            assert_eq!(
                per_step, chained,
                "draft_chain diverged from per-step draft (tok={tok}, row={r})"
            );
        }
    }
}

/// Oracle-invariant fallback (`docs/mtp.md`'s validation ladder — capturing the oracle's OWN
/// verbose drafted-token trace proved impractical: llama.cpp's `SPC_DBG`/`SPC_TRC` macros gate on
/// `common_log`'s verbosity, not a dedicated spec-debug env var, and piping a live CPU generation's
/// stderr for a handful of draft steps is a lot of process-control machinery for what this simpler
/// check already covers): feed the head's drafted tokens through the TRUNK's OWN greedy decode and
/// measure how often the trunk's argmax agrees with what the head drafted — the PER-STEP acceptance
/// probability `alpha` a real spec-verify pass would see (stops at the first mismatch, like a real
/// verify). For `n_max=6` and i.i.d. per-step acceptance `alpha`, expected tokens/cycle is `(1 -
/// alpha^7) / (1 - alpha)`; solving that for the oracle's captured 2.0x (`docs/mtp.md`) gives
/// `alpha ≈ 0.5`, not a flat 60-80% — this test reports the measured per-prompt rate (averaged over
/// a couple of short prompts to dilute single-prompt noise) against that ~0.5 reference rather than
/// hard-gating on a specific number (still a coarse sanity check, not a benchmark).
#[test]
#[ignore = "needs Qwen3.5-4B-MTP in the HF cache"]
fn mtp_head_trunk_acceptance_rate() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");
    let model = model_default(&path);
    let cpu_be = infr_cpu::CpuBackend::new();
    let n_max = 6usize;
    let vocab = cfg.vocab;

    let mut total_accepted = 0usize;
    let mut total_drafted = 0usize;
    for prompt in [
        "The capital of France is",
        "Tell me a short story about a brave knight.",
    ] {
        let prompt_tokens = model.encode(prompt).expect("encode");
        let max_ctx = prompt_tokens.len() + n_max + 4;
        let (mut sess, id_last, pending_h) =
            prime_head(&model, &head, &cpu_be, &g, max_ctx, &prompt_tokens);

        let drafted = infr_llama::mtp::draft(
            &mut sess,
            id_last,
            &pending_h,
            prompt_tokens.len(),
            infr_llama::mtp::DEFAULT_P_MIN,
            n_max,
        )
        .expect("draft");
        let draft_ids: Vec<u32> = drafted.iter().map(|&(id, _)| id).collect();

        // Trunk greedy-verify over [prompt | draft_ids]: row i's logits are the trunk's
        // distribution AFTER consuming prompt_tokens ++ draft_ids[..i] — i.e. exactly what the
        // trunk would have sampled in place of draft_ids[i] had it decoded token-by-token (the
        // spec-verify invariant).
        let mut full = prompt_tokens.clone();
        full.extend_from_slice(&draft_ids);
        let (verify_logits, _h) = model
            .verify_logits_and_h_cpu(&full)
            .expect("verify_logits_and_h_cpu over prompt+draft");
        let p = prompt_tokens.len();

        let mut accepted = 0usize;
        for (i, &draft_id) in draft_ids.iter().enumerate() {
            // Row `p - 1 + i` is the trunk's distribution for predicting position `p + i` — i.e.
            // the token that FOLLOWS `full[..p+i]`, which is exactly `draft_ids[i]` when accepted.
            let row = &verify_logits[(p - 1 + i) * vocab..(p + i) * vocab];
            let (argmax, _) =
                row.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                        if v > bv {
                            (i, v)
                        } else {
                            (bi, bv)
                        }
                    });
            let ok = argmax as u32 == draft_id;
            println!(
                "  {prompt:?} step {i}: drafted={draft_id} trunk_argmax={argmax} {}",
                if ok { "ACCEPT" } else { "reject" }
            );
            if ok {
                accepted += 1;
            } else {
                break; // spec-verify stops at the first mismatch — can't evaluate the rest as-is
            }
        }
        println!(
            "  {prompt:?}: {accepted}/{} accepted this cycle",
            draft_ids.len()
        );
        total_accepted += accepted;
        total_drafted += draft_ids.len();
    }
    let rate = total_accepted as f64 / total_drafted.max(1) as f64;
    println!(
        "mtp_head_trunk_acceptance_rate: {total_accepted}/{total_drafted} accepted overall \
         ({rate:.2}) — oracle's 2.0x implies a per-step rate around ~0.5 (see this test's doc)"
    );
}

// ─── MTP Phase 3: the self-speculative generation loop (issue #33) ──────────────────────────────
//
// See docs/mtp.md. Phase 3 wires the head into a full generation loop (`crate::mtp::
// generate_mtp_spec_vulkan`) on the production Vulkan seam — these tests drive THAT loop, not the
// head primitives directly (Phase 2's tests above already cover those in isolation).

/// **The Phase 3 hard bar**: self-speculative MTP decoding must be output-IDENTICAL to plain
/// target-only greedy decoding on the SAME (real, production) Vulkan seam — the spec ≡
/// target-greedy invariant `docs/mtp.md`'s own oracle run holds ("byte-identical output"). No
/// tolerance, no golden hash — a real string equality on a real generation. If this fails, the
/// accept/commit/KV logic is wrong (see `crate::mtp::generate_mtp_spec_vulkan`'s doc on the
/// KV-overwrite/no-rewind semantics it relies on) — debug that, don't relax this assertion.
///
/// **IGNORED while MTP is PARKED** (`infr_llama::mtp::mtp_enabled` — the master kill-switch, and
/// the full rationale). Short version: the int8-activation decode kernels every fast dtype now uses
/// carry per-token rounding noise, and MTP's verify batch vs the plain-decode chain it must match
/// are computed at different sequence positions with different KV state — enough to flip a
/// close-margin greedy argmax, so this assertion fails. NOT a bit-identity bug
/// (`mmv_row1_bit_identical` passes) and NOT an accuracy cliff (all 13 `gpu_seam_matches_cpu_*`
/// pass). The assertion itself is CORRECT and is deliberately left intact, not relaxed: re-enabling
/// MTP means making this pass again (accuracy mitigation — e.g. re-verify in f32 when the top-2
/// logit margin is tight), not weakening it. Run with `--ignored` to see the current failure.
#[test]
#[ignore = "MTP parked: int8 decode noise flips a close-margin greedy token (see mtp::mtp_enabled)"]
fn mtp_spec_matches_target_only_greedy() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let prompt = model
        .render_chat("Tell me a short story about a brave knight.")
        .expect("render chat");
    let max_new = 64usize;

    let mut plain = String::new();
    {
        let mut sess = model
            .vulkan_session(prompt.len() + max_new + 64)
            .expect("target-only session");
        model
            .generate_vulkan_session(&mut sess, &prompt, max_new, None, |p| plain.push_str(p))
            .expect("target-only greedy");
    }

    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");

    let mut spec = String::new();
    infr_llama::mtp::generate_mtp_spec_vulkan(&model, &head, &prompt, max_new, |p| {
        spec.push_str(p)
    })
    .expect("mtp spec decode");

    assert_eq!(
        spec, plain,
        "MTP self-speculative stream diverged from target-only greedy"
    );
}

/// Acceptance-rate report over a longer generation, 2-3 prompts (`INFR_PROF_STAGES=1` also prints a
/// per-cycle breakdown to stderr — run this test with `-- --nocapture` and that env var set to see
/// it). Not gated on a specific number (`mtp_head_trunk_acceptance_rate` already sanity-checks the
/// head's own per-step rate against the oracle's implied ~0.5) — this just surfaces the aggregate
/// alpha the full loop achieves so it's visible in normal test output.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn mtp_spec_acceptance_stats() {
    let path = need_model!(qwen35_4b_mtp(), "Qwen3.5-4B-MTP");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let g = infr_gguf::Gguf::open(&path).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf");
    let head = infr_llama::mtp::load_mtp_head(&g, &cfg).expect("load_mtp_head");

    for user in [
        "Tell me a short story about a brave knight.",
        "What is the capital of France?",
        "Explain how photosynthesis works in two sentences.",
    ] {
        let prompt = model.render_chat(user).expect("render chat");
        let mut out = String::new();
        let stats = infr_llama::mtp::generate_mtp_spec_vulkan(&model, &head, &prompt, 128, |p| {
            out.push_str(p)
        })
        .expect("mtp spec decode");
        println!(
            "mtp_spec_acceptance_stats: {user:?} -> {} tokens in {:.2}s prompt + {:.2}s decode",
            stats.n_gen, stats.prompt_secs, stats.decode_secs
        );
    }
}

// ─── LFM3 (short-convolution layers between gated, windowed attention layers) ────────

fn lfm3_17b() -> Option<PathBuf> {
    find_gguf("LiquidAI--LFM3-1.7B-GGUF", "LFM3-1.7B-Q4_K_M.gguf")
}

fn lfm3_17b_f16() -> Option<PathBuf> {
    find_gguf("LiquidAI--LFM3-1.7B-GGUF", "LFM3-1.7B-F16.gguf")
}

// Captured + verified coherent; both render with thinking on (the template's default), so the
// text is the model's reasoning. How infr's output compares with llama.cpp's is in
// docs/plan/03-lfm3.md.
// Re-blessed 2026-11-18 for the int8 activation split (`docs/cpu-activations.md`): both cases' reasoning
// changed wording from the first clause, same answers; identical
// natively on Windows and under WSL.
const LFM3_GOLDEN: &[(&str, usize, u64)] = &[
    ("The capital of France is", 32, 0x8d3a3dd9844d239f),
    (
        "Tell me a short story about a lighthouse keeper.",
        32,
        0x5fd5b5d01bc889bf,
    ),
];

/// CPU-only: LFM3 1.7B golden-hash lock — the gated short convolution with its carried history,
/// the head-gated attention on window and full layers, and the sandwich norms.
#[test]
#[ignore = "needs LFM3-1.7B in the HF cache"]
fn cpu_golden_lfm3() {
    let path = need_model!(lfm3_17b(), "LFM3-1.7B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, LFM3_GOLDEN);
}

/// LFM3's decode is one record-once replay: the short convolution and the head gate carry no
/// position, so nothing in its graph forces a per-token plan.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_lfm3_decode_replays_from_one_recording() {
    let path = need_model!(lfm3_17b(), "LFM3-1.7B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "LFM3-1.7B");
    let (recordings, n_gen) = vulkan_decode_recordings(&path);
    assert!(n_gen > 1, "too few tokens decoded to tell the paths apart");
    assert_eq!(
        recordings, 1,
        "LFM3 decoded {n_gen} tokens without the one record-once replay"
    );
}

/// An LFM3 session whose first turn is longer than the sliding-window ring (`window + ubatch`
/// rows), so the window layers' ring has wrapped when the second turn extends it: the extension
/// reuses the short-convolution history and the ring together, prefills only the suffix, and
/// generates what a fresh full prefill generates. On the F16 file: at Q4_K_M the integrated GPU's
/// fresh prefill picks " does" over " marbles" at the third token where its own session, the
/// 7900 XTX and both CPU paths pick " marbles" — a near tie, not a reuse fault (the same device's
/// F16 prefill is within 0.0054 of llama.cpp's on a 1092-token prompt; docs/plan/03-lfm3.md).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_lfm3_session_extends_past_the_window() {
    let path = need_model!(lfm3_17b_f16(), "LFM3-1.7B F16");
    let mut _tlk = test_serial_lock();
    // The chunk is pinned so the ring the session allocates (`window + chunk` rows) is known here,
    // at the integrated-GPU floor: a pinned chunk overrides that device's smaller default, and a
    // 1024-row chunk there hung this test past an hour.
    const UBATCH: usize = 128;
    const CTX: usize = 4096;
    let model = model_cfg(&path, |c| {
        c.sampling.ignore_eos = true;
        c.device.ubatch = Some(UBATCH);
    });
    let colours = ["red", "green", "blue", "yellow", "white", "black", "orange"];
    let facts: String = (0..180)
        .map(|i| {
            format!(
                "Box {i} is {} and holds {} marbles. ",
                colours[i % 7],
                i * 7 % 50
            )
        })
        .collect();
    let p1 = format!("{facts}How many marbles does box 3 hold?");
    let mut sess = model.vulkan_session(CTX).expect("session");
    let mut t1 = String::new();
    let s1 = model
        .generate_vulkan_session(&mut sess, &p1, 8, None, |p| t1.push_str(p))
        .expect("turn 1");
    let vk = infr_vulkan::VulkanBackend::new().expect("vulkan init");
    let ring_rows = infr_llama::seam::window_ring_rows(
        model.config(),
        CTX,
        UBATCH,
        infr_core::backend::Backend::kv_row_align(&vk),
    )
    .expect("LFM3 has window layers");
    assert!(
        ring_rows < CTX,
        "the window layers must ring at this context"
    );
    assert!(
        s1.n_prompt > ring_rows,
        "turn 1 prefilled {} tokens, too few to wrap the {ring_rows}-row window ring",
        s1.n_prompt
    );
    let p2 = format!("{p1}{t1} And how many does box 10 hold?");
    let mut t2 = String::new();
    let s2 = model
        .generate_vulkan_session(&mut sess, &p2, 8, None, |p| t2.push_str(p))
        .expect("turn 2");
    assert!(
        s2.n_prompt < 64,
        "turn 2 prefilled {} tokens: the session did not extend turn 1",
        s2.n_prompt
    );
    // A snapshot resume also prefills only a short suffix, but it restarts at turn 1's prefill
    // boundary or before it; only the extend path keeps the tokens turn 1 generated.
    let boundary = s1.n_cached + s1.n_prompt;
    assert!(
        s2.n_cached > boundary,
        "turn 2 reused {} tokens, not past turn 1's {boundary}-token prefill boundary: it resumed \
         from the snapshot instead of extending",
        s2.n_cached
    );
    let fresh = model.generate_dense_vulkan(&p2, 8).expect("fresh turn 2");
    assert_eq!(
        t2.trim(),
        fresh.trim(),
        "extending past the window ring diverged from a fresh full prefill"
    );
}

// ─── Qwen3-MoE (routed experts) ─────────────────────────────────────────────────

fn qwen3moe_30b() -> Option<PathBuf> {
    find_gguf("unsloth--Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q4_K_M.gguf")
}

// Captured + verified coherent (qwen3moe: routed-expert FFN, ~3B active of 30B).
// Re-blessed 2026-07-05 for the whole-call int8 MoE gate (multi-row PREFILL calls now run the
// int8-activation fast path in every bucket — a deliberate numeric-regime change; see
// the staged-MoE `int8_ok` doc). Verified coherent ("<think>\nOkay, the user is asking, \"The
// capital of France is\". I need to provide the correct answer.") — re-blessed for the
// attention-SIMD reassociation (numerics policy: match-or-beat llama.cpp CPU precision).
// Since `infr_core::math` (2026-11-17) Windows and Linux give the same text, the one Windows
// gave before. Re-blessed 2026-11-18 for the int8 activation split (`docs/cpu-activations.md`):
// the quoted question now ends in "is..." where it ended in "is"; identical natively on Windows
// and under WSL. Re-blessed the same day when one-row `Op::MoeFfn` (every decode step) moved
// onto the int8 expert kernels: the text forks after "is...\"", which is now followed by "and then
// it cuts off. I need", and stays coherent. The same hash under WSL (checked 2026-11-19), but CI
// does not run the MoE goldens.
const QWEN3MOE_GOLDEN: &[(&str, usize, u64)] =
    &[("The capital of France is", 24, 0xa68ab7f4d15ad931)];

/// Whole-vector cosine similarity (f64 accumulation) — used by the CPU/Vulkan cross-backend
/// logits check below.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    // `zip` would stop at the shorter slice and score a partial row as a whole one.
    assert_eq!(a.len(), b.len(), "cosine over slices of different lengths");
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt())
}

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
            eprintln!(
                "skip: the all-resident leg (the paged run is compared with the CPU reference \
                 only, which can split from the GPU on a near tie), Qwen3-30B-A3B {why}"
            );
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

/// Plan 14 Q end to end: a session whose experts the automatic placement had to page — forced by a
/// test-owned ballast allocation, not by `paging.cache`, which disarms promotion — promotes a layer
/// at the safe point once the ballast is dropped and the driver reports the memory released, and
/// the promoted run decodes the same ids as the all-resident run.
///
/// The ballast is a live `Activations` buffer on a second backend, so it counts in the driver's
/// usage exactly as another process's memory would (and never in this session's activation peak).
/// `INFR_UBATCH=1` pins both legs to the same expert kernels, as in
/// `gpu_seam_paged_moe_matches_resident_and_cpu`: without it the resident run takes the batched
/// int8 prefill path the paged run cannot, and a near-tie divergence would be ambiguous.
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
        eprintln!("skip: promotion has no separate VRAM on a unified-memory device");
        return;
    }
    let reading = ballast_be.vram();
    if !reading.live {
        eprintln!("skip: no live VRAM budget (VK_EXT_memory_budget absent), so no room to measure");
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
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_dense_stream_matches_resident_and_cpu() {
    let path = need_model!(qwen3_17b(), "Qwen3-1.7B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "Qwen3-1.7B");
    let n = 8usize;

    let model = model_default(&path);
    let rendered = model
        .render_chat("What is 2+2? Answer briefly.")
        .expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");

    let mut cpu_ids = Vec::new();
    model
        .generate_cpu_ids(&prompt_ids, n, |id| cpu_ids.push(id))
        .expect("cpu gen");

    let mut resident_ids = Vec::new();
    model
        .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
        .expect("resident gpu gen");

    // 0.2 GB is far below the model's ~1.4 GB of streamable projections — every pool runs at its
    // floor slot count, so (nearly) every layer re-uploads every pass: real eviction pressure.
    // `paging.early_submit`: the default cadence, then one that cuts the forward after its first
    // dispatch and at every doubling after it — the most early cuts a streamed forward takes. This
    // shows the output survives them; it does not show that `seed_barrier` is what orders the
    // segments (the AMD Windows driver stays bit-identical without it, B185), and the cut counts
    // themselves are asserted in infr-vulkan's `paged_early_submit`.
    for early_submit in [infr_llama::EngineConfig::default().paging.early_submit, 1] {
        let streamed = model_cfg(&path, |c| {
            c.paging.cache = Some(infr_core::SizeSpec::Bytes(200 * 1024 * 1024));
            c.paging.stats = true; // see `gpu_seam_paged_moe_matches_resident_and_cpu`
            c.paging.early_submit = early_submit;
        });
        let mut streamed_ids = Vec::new();
        streamed
            .generate_vulkan_ids(&prompt_ids, n, |id| streamed_ids.push(id))
            .expect("streamed gpu gen");

        assert_eq!(
            streamed_ids, resident_ids,
            "dense streaming (early_submit={early_submit}) diverged from the all-resident GPU run"
        );
        assert_eq!(
            streamed_ids, cpu_ids,
            "dense streaming (early_submit={early_submit}) diverged from the CPU reference"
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
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_dense_stream_host_tier_matches_resident() {
    let path = need_model!(qwen3_17b(), "Qwen3-1.7B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "Qwen3-1.7B");
    let n = 8usize;

    let model = model_default(&path);
    let rendered = model
        .render_chat("What is 2+2? Answer briefly.")
        .expect("render chat");
    let prompt_ids = model.encode(&rendered).expect("encode");

    let mut resident_ids = Vec::new();
    model
        .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
        .expect("resident gpu gen");

    let tiered = model_cfg(&path, |c| {
        c.paging.cache = Some(infr_core::SizeSpec::Bytes(200 * 1024 * 1024));
        c.paging.dram = Some(infr_core::SizeSpec::Bytes(256 * 1024 * 1024));
        c.paging.stats = true;
    });
    let mut tiered_ids = Vec::new();
    tiered
        .generate_vulkan_ids(&prompt_ids, n, |id| tiered_ids.push(id))
        .expect("tiered gpu gen");

    assert_eq!(
        tiered_ids, resident_ids,
        "the host tier diverged from the all-resident GPU run"
    );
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
        let Some(path) = path else {
            eprintln!("skip {name}: not in the HF cache");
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
#[test]
#[ignore = "requires a Vulkan GPU and the Qwen3-1.7B / F16 ERNIE-4.5-0.3B files"]
fn gpu_seam_dense_stream_holding_every_block_replays() {
    let mut _tlk = test_serial_lock();
    const GIB: u64 = 1024 * 1024 * 1024;
    let models = [
        ("Qwen3-1.7B Q4_K_M", qwen3_17b(), 2 * GIB),
        ("ERNIE-4.5-0.3B F16", ernie4_5_03b_f16(), GIB),
    ];
    let n = 16usize;
    let (mut ran, mut short) = (0, 0);
    for (name, path, cache) in models {
        let Some(path) = path else {
            eprintln!("skip {name}: not in the HF cache");
            continue;
        };
        if let Err(why) = resident_vram_room(&path) {
            eprintln!("skip: {name} {why}");
            short += 1;
            continue;
        }
        let rendered = model_default(&path)
            .render_chat("What is 2+2? Answer briefly.")
            .expect("render chat");
        for chain in [8usize, 0] {
            let cfg = |cache: Option<u64>, no_replay: bool| {
                model_cfg(&path, |c| {
                    c.spec.decode_chain = chain;
                    c.kernels.vulkan.no_replay = no_replay;
                    if let Some(b) = cache {
                        c.paging.cache = Some(infr_core::SizeSpec::Bytes(b));
                    }
                })
            };
            let (resident, r_rec, none) = stream_session_run(&cfg(None, false), &rendered, n);
            assert!(none.is_none(), "{name}: the resident run streamed");
            assert_eq!(
                r_rec, 1,
                "{name}, chain {chain}: resident decode recordings"
            );
            for (no_replay, want) in [(false, 1), (true, 0)] {
                let (text, rec, totals) =
                    stream_session_run(&cfg(Some(cache), no_replay), &rendered, n);
                let t = totals.unwrap_or_else(|| panic!("{name}: nothing streamed"));
                println!("{name}, chain {chain}, no_replay {no_replay}: {rec} recordings, {t:?}");
                assert_eq!(
                    t.vram.evictions, 0,
                    "{name}: the cache did not hold every block"
                );
                assert_eq!(
                    rec, want,
                    "{name}, chain {chain}, no_replay {no_replay}: decode recordings"
                );
                assert_eq!(
                    text, resident,
                    "{name}, chain {chain}, no_replay {no_replay}: diverged from the resident run"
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
    find_gguf("unsloth--Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_K_M.gguf")
}

fn qwen3_14b_q8() -> Option<PathBuf> {
    find_gguf("unsloth--Qwen3-14B-GGUF", "Qwen3-14B-Q8_0.gguf")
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
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_dense_stream_prefill_matches_resident() {
    let path = need_model!(qwen3_17b(), "Qwen3-1.7B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "Qwen3-1.7B");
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

    let mut resident_ids = Vec::new();
    model
        .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
        .expect("resident gpu gen");

    // Below the model's ~1.4 GB of streamable projections → real eviction every pass.
    let streamed = model_cfg(&path, |c| {
        c.paging.cache = Some(infr_core::SizeSpec::Bytes(200 * 1024 * 1024));
    });
    let mut streamed_a = Vec::new();
    let ra = streamed.generate_vulkan_ids(&prompt_ids, n, |id| streamed_a.push(id));
    let mut streamed_b = Vec::new();
    let rb = streamed.generate_vulkan_ids(&prompt_ids, n, |id| streamed_b.push(id));
    ra.expect("streamed gpu gen (rep a)");
    rb.expect("streamed gpu gen (rep b)");

    assert_eq!(
        streamed_a, resident_ids,
        "streamed dense prefill diverged from the all-resident GPU run"
    );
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
/// fully resident.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_dense_stream_prefill_layer_major_matches_chunk_major() {
    let path = need_model!(qwen3_17b(), "Qwen3-1.7B");
    let mut _tlk = test_serial_lock();
    need_resident_vram!(path, "Qwen3-1.7B");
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
    let mut resident_ids = Vec::new();
    model_cfg(&path, pin_chunk)
        .generate_vulkan_ids(&prompt_ids, n, |id| resident_ids.push(id))
        .expect("resident gpu gen");

    // Below the model's ~1.4 GB of streamable projections → real eviction every pass.
    let streamed = |layer_major: Option<bool>| {
        model_cfg(&path, |c| {
            pin_chunk(c);
            c.paging.cache = Some(infr_core::SizeSpec::Bytes(200 * 1024 * 1024));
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
    assert_eq!(
        layer_major_ids, resident_ids,
        "layer-major streamed prefill diverged from the all-resident GPU run"
    );
}

/// CPU-only: Gemma 4 E2B golden-hash lock.
#[test]
#[ignore = "needs gemma-4-E2B in the HF cache"]
fn cpu_golden_gemma4_e2b() {
    let path = need_model!(gemma4_e2b(), "gemma-4-E2B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(&model, GEMMA4_E2B_GOLDEN);
}

// ─── Qwen3.6 MoE (qwen35moe: gated-DeltaNet hybrid + routed MoE FFN + Qwen2-MoE-style shared
// expert on EVERY layer) ──────────────────────────────────────────────────────────────────────
//
// `general.architecture == "qwen35moe"` — the routed-expert sibling of dense `qwen35` (see
// `docs/qwen35.md` + `arch::QWEN35_MOE`'s doc). 256 experts / 8 used / 512-wide, plus a
// Qwen2-MoE-style shared expert (`ffn_*_shexp`, sigmoid-gated via `ffn_gate_inp_shexp`) — both on
// EVERY layer (DeltaNet and full-attention alike, confirmed against the actual GGUF tensor list
// and llama.cpp's `qwen35moe.cpp::build_layer_ffn`). UD-Q4_K_M chosen over the smaller UD-IQ*
// quants because the routed/shared expert banks there are Q4_K/Q5_K/Q8_0 — id-native quant
// formats the Vulkan `Op::MoeFfn` id-indexed kernel supports (`native_id_kernel_name`); the
// smaller IQ2_S/IQ3_S UD quants aren't (`vulkan adapter: MoeFfn expert banks need an id-native
// quant format`), a pre-existing Vulkan MoE-kernel gap unrelated to this arch's wiring.

fn qwen35moe_35b_a3b() -> Option<PathBuf> {
    find_gguf(
        "unsloth--Qwen3.6-35B-A3B-GGUF",
        "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
    )
}

/// CPU-only: qwen35moe's causal prompt prefill (routed MoE + shared expert FFN on every layer)
/// produces finite logits over a short prompt, and the config parses as expected (MoE present,
/// shared-expert width present, still gated through the `qwen35` DeltaNet/rope/attn-out-gate
/// fields dense qwen35 uses).
#[test]
#[ignore = "needs Qwen3.6-35B-A3B in the HF cache"]
fn cpu_qwen35moe_prefill_finite() {
    let path = need_model!(qwen35moe_35b_a3b(), "Qwen3.6-35B-A3B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let cfg = model.config();
    assert!(
        cfg.qwen35,
        "qwen35moe must set Config::qwen35 (shared skeleton)"
    );
    let mc = cfg.moe.expect("qwen35moe must populate Config::moe");
    assert_eq!(mc.n_expert, 256);
    assert_eq!(mc.n_used, 8);
    assert_eq!(mc.n_ff_exp, 512);
    assert_eq!(cfg.shexp_ff, 512, "shared-expert width not parsed");
    let tokens = model
        .encode("What is the capital of France? Answer briefly.")
        .expect("encode");
    assert!(!tokens.is_empty(), "empty prompt");
    let vocab = cfg.vocab;
    let t0 = std::time::Instant::now();
    let last_row = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    eprintln!(
        "cpu_qwen35moe_prefill_finite: {} tokens, prefill {:.1}s",
        tokens.len(),
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(last_row.len(), vocab, "logits shape");
    assert!(
        last_row.iter().all(|v| v.is_finite()),
        "non-finite logit in the prefill output"
    );
    println!("top-5 last-row tokens: {:?}", top_k(&last_row, 5));
}

/// qwen35moe's causal prompt prefill through the Vulkan seam vs the CPU oracle — a top-8-of-256
/// MoE router (plus the shared expert) is a discrete-selection step, so this follows the
/// diffusion-gemma precedent (`gpu_seam_matches_cpu_diffusion_gemma`'s doc) rather than a strict
/// token/logit compare: top-5 overlap (either side's #1 token appears in the other's top-5) AND a
/// cosine floor on the whole-vocab last-row logits, NOT bit-identical (CPU f32 vs Vulkan f16-native
/// routing legitimately flips near-tie expert selection).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_qwen35moe() {
    let path = need_model!(qwen35moe_35b_a3b(), "Qwen3.6-35B-A3B");
    need_resident_room!(path, "Qwen3.6-35B-A3B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let tokens = model
        .encode("What is the capital of France? Answer briefly.")
        .expect("encode");
    let vocab = model.config().vocab;
    let cpu_last = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    let gpu_last = model
        .prefill_logits_vulkan(&tokens)
        .expect("vulkan prefill");
    assert_eq!(cpu_last.len(), vocab, "cpu logits shape");
    assert_eq!(gpu_last.len(), vocab, "gpu logits shape");
    assert!(
        gpu_last.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan prefill output"
    );
    let (cpu_top, gpu_top) = (top_k(&cpu_last, 20), top_k(&gpu_last, 20));
    println!("cpu    top-5: {:?}", &cpu_top[..5]);
    println!("vulkan top-5: {:?}", &gpu_top[..5]);
    assert!(
        cpu_top[..5].iter().any(|&(id, _)| id == gpu_top[0].0)
            || gpu_top[..5].iter().any(|&(id, _)| id == cpu_top[0].0),
        "CPU/Vulkan top tokens don't even overlap in each other's top-5: cpu={:?} vulkan={:?}",
        cpu_top[0],
        gpu_top[0]
    );
    let cos = cosine(&cpu_last, &gpu_last);
    println!("cpu/vulkan whole-vocab cosine similarity: {cos}");
    assert!(
        cos > 0.5,
        "CPU/Vulkan last-row logits diverged too far: cosine={cos}"
    );
}

/// Dense qwen35 (no expert tensors) must still take the plain dense-FFN path — the `Config::moe`/
/// `shexp_ff` additions for qwen35moe must NOT leak onto its dense sibling.
#[test]
#[ignore = "needs Qwen3.5-0.8B in the HF cache"]
fn cpu_qwen35_dense_unaffected_by_moe_fields() {
    let path = need_model!(qwen35_08b(), "Qwen3.5-0.8B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let cfg = model.config();
    assert!(cfg.qwen35);
    assert!(cfg.moe.is_none(), "dense qwen35 must not get an MoE config");
    assert_eq!(
        cfg.shexp_ff, 0,
        "dense qwen35 must not get a shared-expert width"
    );
}

// ─── Llama 4 Scout (llama4: sigmoid top-1 MoE + plain shared expert + iRoPE) ───────
//
// `general.architecture == "llama4"` (see `arch::LLAMA4`). 48 layers, 16 experts / top-1, sigmoid
// gating (no top-k renorm), weight-before-FFN, a PLAIN (ungated) shared expert summed in, and
// iRoPE: every 4th layer is NoPE (rope skipped, global attention) while rope layers apply a
// weightless per-head L2-norm to Q/K after rope. Chunked masking + attn-temperature scaling are
// no-ops below the 8192 chunk size (untestable on CPU for a 109B model — see `arch::LLAMA4`).

fn llama4_scout() -> Option<PathBuf> {
    find_gguf(
        "unsloth--Llama-4-Scout-17B-16E-Instruct-GGUF",
        "Llama-4-Scout-17B-16E-Instruct-Q2_K.gguf",
    )
}

/// llama4 config parses as expected (MoE present, top-1, plain shared expert, iRoPE + L2-norm on).
#[test]
#[ignore = "needs Llama-4-Scout in the HF cache"]
fn cpu_llama4_config() {
    let path = need_model!(llama4_scout(), "Llama-4-Scout");
    let model = model_default(&path);
    let cfg = model.config();
    assert!(cfg.llama4);
    let moe = cfg.moe.expect("llama4 has an MoE config");
    assert_eq!(moe.n_expert, 16);
    assert_eq!(moe.n_used, 1);
    assert!(matches!(moe.gating, infr_core::graph::MoeGating::Sigmoid));
    assert!(!moe.norm_w, "llama4 does not renormalize top-k weights");
    assert!(
        moe.weight_before,
        "llama4 applies the weight before the FFN"
    );
    assert!(cfg.shexp_ff > 0, "llama4 has a shared expert");
    assert!(
        !cfg.shexp_gated,
        "llama4's shared expert is summed in plain"
    );
    assert_eq!(cfg.moe_interleave_step, 1, "Scout is MoE on every layer");
    assert_eq!(cfg.no_rope_step, 4, "iRoPE NoPE every 4th layer");
    assert!(
        cfg.kq_l2norm,
        "Scout (16E) applies the post-rope Q/K L2-norm"
    );
    assert!(
        cfg.is_nope_layer(3) && !cfg.is_nope_layer(0),
        "layer 3 is NoPE"
    );
}

/// llama4 CPU greedy generation, token-identical to the `llama-completion` oracle.
///
/// Oracle (same Q2_K GGUF, CPU, greedy):
///   `llama-completion -m <gguf> -p "The capital of France is" -n 24 -c 512 --no-conversation \
///        -ngl 0 --temp 0`
/// Both tokenize the prompt to `[200000, 954, 7963, 323, 11698, 373]` (BOS + 5), and the first 19
/// GENERATED tokens are byte-identical:
///   `13796 26 589 7963 323 19584 373 20589 26 589 7963 323 26049 373 30827 26 589 7963 323`
///   (" Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of").
/// They then split at index 19 on the 4th country of an OPEN-ENDED list — infr `31154` (" Spain")
/// vs llama.cpp `15462` (" Australia") — a Q2_K (2-bit) near-tie broken by CPU f32 reassociation
/// (the "precision, not a bug" class every CPU golden here notes). The 19-token match exercises all
/// 48 layers, every NoPE/rope-pattern boundary, the weightless post-rope L2-norm, and the
/// sigmoid-top-1-weight-before-FFN MoE + plain shared expert on every step. `INFR_L4_PROMPT`/
/// `INFR_L4_N`/`INFR_L4_NOBOS` override the defaults. Slow (109B on CPU) — few tokens.
#[test]
#[ignore = "needs Llama-4-Scout in the HF cache"]
fn cpu_llama4_scout_greedy() {
    let path = need_model!(llama4_scout(), "Llama-4-Scout");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let prompt =
        std::env::var("INFR_L4_PROMPT").unwrap_or_else(|_| "The capital of France is".to_string());
    let n: usize = std::env::var("INFR_L4_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let mut ids = model.encode(&prompt).expect("encode");
    if std::env::var("INFR_L4_NOBOS").is_err() {
        // llama.cpp adds BOS by default; Scout's BOS is `<|begin_of_text|>` (200000).
        ids.insert(0, 200000);
    }
    println!("prompt ({} tok): {ids:?}", ids.len());
    let mut gen = Vec::new();
    let out = model
        .generate_cpu_ids(&ids, n, |id| gen.push(id))
        .expect("cpu generate");
    println!("generated ids: {out:?}");
    println!("captured  ids: {gen:?}");
    println!("text: {:?}", model.decode(&out).expect("decode"));
    // Token-identity lock against the llama-completion oracle: the deterministic 19-token prefix
    // (before the open-ended country-list near-tie) must match exactly, on the default prompt.
    if prompt == "The capital of France is" && std::env::var("INFR_L4_NOBOS").is_err() {
        const ORACLE_PREFIX: &[u32] = &[
            13796, 26, 589, 7963, 323, 19584, 373, 20589, 26, 589, 7963, 323, 26049, 373, 30827,
            26, 589, 7963, 323,
        ];
        assert!(
            out.len() >= ORACLE_PREFIX.len() && out[..ORACLE_PREFIX.len()] == *ORACLE_PREFIX,
            "llama4 greedy diverged from the llama-completion oracle within the deterministic \
             prefix\n  got: {:?}\n  want prefix: {ORACLE_PREFIX:?}",
            &out[..ORACLE_PREFIX.len().min(out.len())],
        );
    }
    assert!(!out.is_empty());
    assert!(out.iter().all(|&t| (t as usize) < model.config().vocab));
}

/// Vulkan seam, GPU-resident: Scout's 37 GB Q2_K expert banks don't fit a 24 GB card, so this
/// exercises the paged executor split end to end (real weights, real eviction, real host
/// readback/upload cadence — not a synthetic bank) and locks it against the SAME oracle prefix
/// `cpu_llama4_scout_greedy` checks. llama4's gate/up/down banks are each uniformly Q2_K/Q2_K/Q3_K
/// across every layer (verified — unlike the UD quants
/// `gpu_seam_paged_moe_matches_resident_and_cpu` documents, whose mixed down role spans two arena
/// pools), so this is the classic one-pool-per-role split-bank shape.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_paged_moe_matches_scout_oracle() {
    let path = need_model!(llama4_scout(), "Llama-4-Scout");
    // Paged, not resident, but on a unified device the automatic placement fills the device heap
    // from the same RAM, and the decode reads through the mapping of the whole file. Nothing has
    // measured that cost, so it is held to the resident price rather than assumed cheaper.
    need_resident_room!(path, "Llama-4-Scout (paged by automatic placement)");
    let mut _tlk = test_serial_lock();
    let model = model_cfg(&path, |c| c.paging.stats = true);
    let mut ids = model.encode("The capital of France is").expect("encode");
    ids.insert(0, 200000); // Scout's BOS (<|begin_of_text|>), matching cpu_llama4_scout_greedy
    let n = 24usize;
    let mut gen = Vec::new();
    let out = model
        .generate_vulkan_ids(&ids, n, |id| gen.push(id))
        .expect("vulkan seam generate (paged MoE)");
    println!("scout paged-GPU generated ids: {out:?}");
    println!(
        "scout paged-GPU text: {:?}",
        model.decode(&out).expect("decode")
    );
    const ORACLE_PREFIX: &[u32] = &[
        13796, 26, 589, 7963, 323, 19584, 373, 20589, 26, 589, 7963, 323, 26049, 373, 30827, 26,
        589, 7963, 323,
    ];
    assert!(
        out.len() >= ORACLE_PREFIX.len() && out[..ORACLE_PREFIX.len()] == *ORACLE_PREFIX,
        "llama4 paged-GPU greedy diverged from the CPU oracle within the deterministic prefix\n  \
         got: {:?}\n  want prefix: {ORACLE_PREFIX:?}",
        &out[..ORACLE_PREFIX.len().min(out.len())],
    );
}

// ─── Gemma 4 12b (dense) ────────────────────────────────────────────────────────

fn gemma4_12b() -> Option<PathBuf> {
    find_gguf("unsloth--gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf")
}

// ─── DiffusionGemma (block text-diffusion MoE on a Gemma-4 backbone) ───────────────
//
// Phase 1 scope only: Config + weight loading + a CAUSAL PROMPT PREFILL through the unified
// runner (dual FFN — dense GeGLU ∥ 128-expert MoE with a fused gate_up_exps + per-expert down
// scale, encoder-scalar per-layer output, heterogeneous per-layer attn dims). No canvas/denoise —
// see docs/diffusion-gemma.md. 26B-A4B Q4_K_M is large (16 GB); a CPU prefill of ~16 tokens takes
// on the order of a minute.

fn diffusion_gemma_model() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_DIFFUSION_GEMMA") {
        return Some(PathBuf::from(p));
    }
    find_gguf(
        "unsloth--diffusiongemma-26B-A4B-it-GGUF",
        "diffusiongemma-26B-A4B-it-Q4_K_M.gguf",
    )
}

/// The top-`k` (token id, logit) pairs of a vocab-sized logits row, for a human-readable print.
fn top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    idx.truncate(k);
    idx.into_iter().map(|i| (i, logits[i])).collect()
}

/// CPU-only: DiffusionGemma's causal prompt prefill produces finite logits over a short fixed
/// prompt. Prints the top-5 last-row (next-token) logits — no golden hash (Phase 1 doesn't claim
/// coherent generation; that's the oracle-parity check in Phase 3).
#[test]
#[ignore = "needs diffusiongemma-26B-A4B in the HF cache"]
fn cpu_diffusion_gemma_prefill_finite() {
    let path = need_model!(diffusion_gemma_model(), "diffusiongemma-26B-A4B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    assert!(
        model.config().diffusion_gemma,
        "arch not parsed as diffusion-gemma"
    );
    assert!(model.config().canvas_length > 0, "canvas_length not parsed");
    let tokens = model
        .encode("What is the capital of France? Answer briefly.")
        .expect("encode");
    assert!(!tokens.is_empty(), "empty prompt");
    let vocab = model.config().vocab;
    let t0 = std::time::Instant::now();
    // `prefill_logits_cpu` returns only the LAST prompt token's row (the causal prefill's
    // next-token distribution) — the per-token decode loop's frontier logits, not a [m, vocab]
    // batch (see its doc comment).
    let last_row = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    eprintln!(
        "cpu_diffusion_gemma_prefill_finite: {} tokens, prefill {:.1}s",
        tokens.len(),
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(last_row.len(), vocab, "logits shape");
    assert!(
        last_row.iter().all(|v| v.is_finite()),
        "non-finite logit in the prefill output"
    );
    println!("top-5 last-row tokens: {:?}", top_k(&last_row, 5));
}

/// DiffusionGemma's causal prompt prefill through the Vulkan seam must match the CPU oracle's
/// last-row logits within tolerance (quantized-weight + f16-vs-f32 numeric drift — the same class
/// of divergence the golden-hash tests sidestep by locking per-backend hashes instead of a direct
/// float compare; here we compare directly since Phase 1 has no generation golden yet).
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_diffusion_gemma() {
    let path = need_model!(diffusion_gemma_model(), "diffusiongemma-26B-A4B");
    need_resident_room!(path, "diffusiongemma-26B-A4B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let tokens = model
        .encode("What is the capital of France? Answer briefly.")
        .expect("encode");
    let vocab = model.config().vocab;
    // Both return only the LAST prompt token's row (see `prefill_logits_cpu`'s doc comment).
    let cpu_last = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    let gpu_last = model
        .prefill_logits_vulkan(&tokens)
        .expect("vulkan prefill");
    assert_eq!(cpu_last.len(), vocab, "cpu logits shape");
    assert_eq!(gpu_last.len(), vocab, "gpu logits shape");
    assert!(
        gpu_last.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan prefill output"
    );
    let (cpu_top, gpu_top) = (top_k(&cpu_last, 20), top_k(&gpu_last, 20));
    let cos = cosine(&cpu_last, &gpu_last);
    println!("cpu    top-5: {:?}", &cpu_top[..5]);
    println!("vulkan top-5: {:?}", &gpu_top[..5]);
    println!("cpu/vulkan whole-vocab cosine similarity: {cos}");
    // NOT an exact/near-tolerance match: this is a 128-expert top-8 MoE model, and top-k expert
    // SELECTION is a discrete step — a near-tie router logit (f32 CPU vs f16-native-quant Vulkan)
    // can flip which experts run for a token, which then diverges the WHOLE downstream FFN output
    // for that layer. This is a known, already-shipped property of this codebase's OTHER MoE arch
    // (qwen3moe): its cross-backend test explicitly does NOT compare logits/tokens directly,
    // locking separate per-backend golden hashes instead (see `gpu_seam_golden_qwen3moe`'s doc
    // comment). Calibrated directly against that model (same class of divergence, no known bug):
    // qwen3moe's CPU-vs-Vulkan last-row argmax lands on COMPLETELY DIFFERENT tokens with a
    // whole-vocab cosine similarity of ~0.74 (that test floors at just cos > 0.5).
    //
    // The last-row argmax is the WORST place to demand top-k overlap on this model: at temp 0 the
    // GPU consistently ranks one high-frequency token (id 107) first on EVERY precision tier —
    // f16 coopmat (cos 0.811), int8-dp4a non-coopmat (cos 0.801), AND f32 scalar (cos 0.847) —
    // while the CPU's f32 argmax lands on a near-tie neighbor that sits at ~top-5 rank. Whether
    // that neighbor lands at top-5 position 4 (coopmat) or ~6 (non-coopmat) is a sub-0.01-cosine
    // coin-flip, NOT a correctness signal: the non-coopmat int8-activation dense GEMMs are ~0.01
    // cosine less precise than the coopmat f16 tile (expected int8 < f16 < f32 laddering), which
    // is enough to nudge that neighbor out of top-5 on a max-entropy last-row distribution. The
    // model itself is correct on the non-coopmat tier — `diffusion_gemma_decode_matches_oracle`
    // decodes the right "…Paris." answer there, and the DENSE gemma-4 seam tests exact-match the
    // CPU oracle under `INFR_NO_COOPMAT=1`. So gate on the DISTRIBUTION (cosine), with top-5
    // overlap kept only as a fast-accept: this mirrors the sibling `_denoise` check's
    // `overlap || cos > …` shape and stays well above qwen3moe's shipped 0.5 floor.
    let overlap = cpu_top[..5].iter().any(|&(id, _)| id == gpu_top[0].0)
        || gpu_top[..5].iter().any(|&(id, _)| id == cpu_top[0].0);
    assert!(
        overlap || cos > 0.78,
        "CPU/Vulkan last-row logits diverged: no top-5 overlap AND cosine {cos:.3} < 0.78 (real \
         divergence, not a near-tie rank flip): cpu={:?} vulkan={:?}",
        cpu_top[0],
        gpu_top[0]
    );
    assert!(
        cos > 0.7,
        "CPU/Vulkan last-row logits diverged too far: cosine={cos}"
    );
}

// ─── DiffusionGemma Phase 2: canvas denoise ─────────────────────────────────────────
//
// One bidirectional forward over the C canvas rows, reusing the prompt KV Phase 1's causal
// prefill already wrote (encoder scalars, rows 0..P) — decoder scalars, the `AttnMask::Canvas`
// bidirectional mask, and (optionally) self-conditioning. See docs/diffusion-gemma.md.

/// CPU-only: prefill a short prompt, then ONE denoise forward over an all-mask canvas
/// (`sc_logits=None`, matching the reference's step-0 zero-SC gate). Also proves the WriteKv
/// overwrite (a second denoise call with a DIFFERENT canvas must produce different, still-finite
/// logits — the next denoise step re-overwrites the same KV rows) and a self-conditioning smoke
/// test (feeding the first call's raw logits back in must differ from the no-SC call).
#[test]
#[ignore = "needs diffusiongemma-26B-A4B in the HF cache"]
fn cpu_diffusion_gemma_denoise_step() {
    let path = need_model!(diffusion_gemma_model(), "diffusiongemma-26B-A4B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let vocab = model.config().vocab;
    let canvas_len = model.config().canvas_length;
    let mask_id = model.config().mask_token_id;
    let tokens = model
        .encode("What is the capital of France?")
        .expect("encode");
    assert!(!tokens.is_empty(), "empty prompt");

    let mut session = model.diffusion_gemma_cpu_session(tokens.len() + canvas_len + 8);
    let t0 = std::time::Instant::now();
    session.prefill(&model, &tokens).expect("cpu prefill");
    eprintln!(
        "cpu_diffusion_gemma_denoise_step: prefill {} tokens in {:.1}s",
        tokens.len(),
        t0.elapsed().as_secs_f64()
    );

    let canvas: Vec<u32> = vec![mask_id; canvas_len];
    let t1 = std::time::Instant::now();
    let logits1 = session
        .denoise(&model, &canvas, None, 1.0)
        .expect("cpu denoise step 1 (no SC)");
    eprintln!(
        "cpu_diffusion_gemma_denoise_step: denoise (no SC) {:.1}s",
        t1.elapsed().as_secs_f64()
    );
    assert_eq!(logits1.len(), canvas_len * vocab, "denoise logits shape");
    assert!(
        logits1.iter().all(|v| v.is_finite()),
        "non-finite logit in the no-SC denoise output"
    );
    for row in 0..canvas_len.min(8) {
        let row_logits = &logits1[row * vocab..(row + 1) * vocab];
        let top = top_k(row_logits, 1)[0];
        println!("row {row} argmax: token {} logit {:.3}", top.0, top.1);
    }

    // WriteKv overwrite: a second denoise call with a DIFFERENT canvas (row 0 unmasked to the
    // previous argmax) must produce different, still-finite logits — proving the cache actually
    // gets re-written each step (not stale-row reuse). Row 0's own argmax over an all-mask canvas
    // is often the mask token itself (the model's "not enough context yet" answer) — that would
    // leave canvas2 identical to canvas, so pick the first top-5 candidate that ACTUALLY differs
    // from mask_id (falling back to a fixed different token if somehow all 5 are the mask token).
    let mut canvas2 = canvas.clone();
    canvas2[0] = top_k(&logits1[..vocab], 5)
        .into_iter()
        .map(|(id, _)| id as u32)
        .find(|&id| id != mask_id)
        .unwrap_or((mask_id + 1) % vocab as u32);
    assert_ne!(
        canvas2[0], canvas[0],
        "test bug: canvas2 didn't actually change row 0"
    );
    let t2 = std::time::Instant::now();
    let logits2 = session
        .denoise(&model, &canvas2, None, 1.0)
        .expect("cpu denoise step 2 (different canvas)");
    eprintln!(
        "cpu_diffusion_gemma_denoise_step: denoise (overwrite check) {:.1}s",
        t2.elapsed().as_secs_f64()
    );
    assert_eq!(logits2.len(), canvas_len * vocab, "denoise2 logits shape");
    assert!(
        logits2.iter().all(|v| v.is_finite()),
        "non-finite logit after the second (overwrite) denoise call"
    );
    assert!(
        logits1 != logits2,
        "second denoise call (different canvas) produced IDENTICAL logits — WriteKv didn't \
         overwrite the canvas KV rows"
    );

    // Self-conditioning smoke test: feed the first call's raw logits back as sc_logits.
    let t3 = std::time::Instant::now();
    let logits_sc = session
        .denoise(&model, &canvas, Some(&logits1), 1.0)
        .expect("cpu denoise with self-conditioning");
    eprintln!(
        "cpu_diffusion_gemma_denoise_step: denoise (self-cond) {:.1}s",
        t3.elapsed().as_secs_f64()
    );
    assert_eq!(
        logits_sc.len(),
        canvas_len * vocab,
        "SC denoise logits shape"
    );
    assert!(
        logits_sc.iter().all(|v| v.is_finite()),
        "non-finite logit in the self-conditioned denoise output"
    );
    assert!(
        logits_sc != logits1,
        "self-conditioned denoise produced IDENTICAL logits to the no-SC call"
    );
    println!("cpu_diffusion_gemma_denoise_step: all sub-checks passed");
}

/// DiffusionGemma canvas denoise: CPU vs Vulkan on separate sessions given the SAME prompt +
/// all-mask canvas, no self-conditioning. Calibrated like `gpu_seam_matches_cpu_diffusion_gemma`
/// (Phase 1): a 128-expert top-8 MoE model's near-tie router logits can flip expert selection
/// between f32 CPU and f16-native-quant Vulkan, diverging the downstream FFN output for that
/// token — assert per-row cosine + top-5 overlap on a handful of rows rather than a tight
/// tolerance across all 256.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_diffusion_gemma_denoise() {
    let path = need_model!(diffusion_gemma_model(), "diffusiongemma-26B-A4B");
    need_resident_room!(path, "diffusiongemma-26B-A4B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let vocab = model.config().vocab;
    let canvas_len = model.config().canvas_length;
    let mask_id = model.config().mask_token_id;
    let tokens = model
        .encode("What is the capital of France?")
        .expect("encode");

    let mut cpu_session = model.diffusion_gemma_cpu_session(tokens.len() + canvas_len + 8);
    cpu_session.prefill(&model, &tokens).expect("cpu prefill");
    let canvas: Vec<u32> = vec![mask_id; canvas_len];
    let t0 = std::time::Instant::now();
    let cpu_logits = cpu_session
        .denoise(&model, &canvas, None, 1.0)
        .expect("cpu denoise");
    let cpu_secs = t0.elapsed().as_secs_f64();

    let mut vk_session = model
        .diffusion_gemma_vulkan_session(tokens.len() + canvas_len + 8)
        .expect("vulkan session");
    vk_session.prefill(&model, &tokens).expect("vulkan prefill");
    let t1 = std::time::Instant::now();
    // `u: None` opts out of the perf-slice-3 GPU reducer (docs/diffusion-gemma.md) — this test
    // wants the FULL `[canvas_len, vocab]` array back for its row-by-row cosine comparison below,
    // not just the reduced {argmax, entropy, sampled}.
    let gpu_outcome = vk_session
        .denoise(&model, &canvas, None, 1.0, 1.0, None)
        .expect("vulkan denoise");
    let gpu_logits = match gpu_outcome {
        infr_llama::seam::DenoiseOutcome::Logits(v) => v,
        infr_llama::seam::DenoiseOutcome::Reduced(_) => {
            panic!("u: None must always take the full-logits path")
        }
    };
    let gpu_secs = t1.elapsed().as_secs_f64();
    eprintln!(
        "gpu_seam_matches_cpu_diffusion_gemma_denoise: cpu {cpu_secs:.1}s vulkan {gpu_secs:.1}s"
    );

    assert_eq!(cpu_logits.len(), canvas_len * vocab, "cpu logits shape");
    assert_eq!(gpu_logits.len(), canvas_len * vocab, "gpu logits shape");
    assert!(
        gpu_logits.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan denoise output"
    );

    let mut min_cos = f64::INFINITY;
    for row in 0..canvas_len.min(8) {
        let c = &cpu_logits[row * vocab..(row + 1) * vocab];
        let v = &gpu_logits[row * vocab..(row + 1) * vocab];
        let cos = cosine(c, v);
        min_cos = min_cos.min(cos);
        let (ctop, vtop) = (top_k(c, 5), top_k(v, 5));
        println!(
            "row {row}: cosine={cos:.3} cpu_top1={:?} vulkan_top1={:?}",
            ctop[0], vtop[0]
        );
        // Top-1 overlap, EXCEPT when a side's top-1 is the mask token. This is the first denoise
        // step of an all-mask canvas — the maximum-entropy state, where the mask token itself sits
        // near the top of every row and f16-GPU vs f32-CPU legitimately flips the argmax onto or
        // off it (the decode loop's argmax over the full vocab, diffusion.rs, doesn't suppress the
        // mask token — these uncommitted positions are re-masked by the entropy-bound loop, which
        // is why production still decodes correctly). cosine below is the real distribution check.
        //
        // A THIRD legitimate flip source is float reassociation on the GPU decode GEMV itself: the
        // reassociation-tolerant subgroup GEMV (native_gemv_sg, wave32+subgroupAdd) reorders the
        // Q6_K projection accumulation (attn_v here, in-band out_f=2048) at the ULP level — smaller
        // than the f16/f32 gap already tolerated above, but enough to nudge the argmax onto a
        // different near-tie non-mask token at a max-entropy row (measured maxrel ~4e-5, cosine
        // unchanged ~0.87). So when the top-1s disagree and neither is the mask token, defer to
        // cosine (the stated real check): a healthy distribution (cos > 0.8, vs the >0.7 floor and
        // the ~0.85-0.89 observed) is a near-tie argmax flip, not a divergence; a real bug tanks it.
        let overlap = ctop.iter().any(|&(id, _)| id == vtop[0].0)
            || vtop.iter().any(|&(id, _)| id == ctop[0].0);
        let mask_tie = ctop[0].0 as u32 == mask_id || vtop[0].0 as u32 == mask_id;
        assert!(
            overlap || mask_tie || cos > 0.8,
            "row {row}: CPU/Vulkan top tokens don't overlap in each other's top-5 (neither is the \
             mask token) AND cosine {cos:.3} < 0.8 — real divergence, not a near-tie flip: \
             cpu={:?} vulkan={:?}",
            ctop[0],
            vtop[0]
        );
        // Per-row distribution floor. Measured healthy min-row cosine is ~0.79 on BOTH precision
        // tiers (f16 coopmat 0.792, int8-dp4a non-coopmat 0.789 — they track within 0.003, so a
        // floor can't discriminate one tier from the other), with the higher rows at ~0.86-0.87.
        // The old 0.7 left a full 0.09 of slack under the real floor; 0.75 keeps a safe ~0.04
        // margin below the observed 0.789 min while still tripping on any gross distribution
        // regression (a broken kernel tanks these cosines far below 0.75).
        assert!(cos > 0.75, "row {row}: cosine too low: {cos}");
    }
    println!(
        "gpu_seam_matches_cpu_diffusion_gemma_denoise: min row cosine over checked rows = {min_cos:.3}"
    );
}

/// Regression (`Graph::no_decode_replay`): a DG session's prefill+denoise must produce
/// BIT-IDENTICAL denoise logits whether the seam runs in its default mode or under
/// `INFR_SEAM_NO_REPLAY=1` (the forced-static path the CPU reference/goldens track).
///
/// Before the fix, the default mode sent the prefill FRONTIER token — the one token every DG
/// prefill call feeds through the per-token decode loop — through the record-once replay tape's
/// `_dyn` kernels, whose float-accumulation order differs from the static recording by ~1 f16
/// ULP on that token's KV row (verified: rows 0..P-2 bit-identical between modes, only the
/// frontier row differed, maxabs 5e-4..8e-3 growing through layers). DiffusionGemma's
/// entropy-bound 128-expert MoE denoise chaotically amplifies that single-row delta — measured
/// on this prompt: ALL 67.1M logit elements differing, maxabs 18.4, 111/256 canvas argmax flips,
/// min row cosine 0.68 → visibly different generated text between the two modes. The fix tags
/// every DG graph `no_decode_replay` so both modes run the SAME static kernels; two separate
/// same-kernel sessions are bit-deterministic (also verified), hence the exact assert.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_diffusion_gemma_denoise_replay_matches_static() {
    let path = need_model!(diffusion_gemma_model(), "diffusiongemma-26B-A4B");
    need_resident_room!(path, "diffusiongemma-26B-A4B");
    // The guard now only serializes this GPU test against the others: BOTH halves of
    // `INFR_SEAM_NO_REPLAY` (the seam's replay gate and the Vulkan adapter's
    // `decode_eligible`) read the per-model `kernels.vulkan.no_replay`, so the mode is
    // entirely a value on the config below.
    let _tlk = test_serial_lock();
    let base = model_default(&path);
    let vocab = base.config().vocab;
    let canvas_len = base.config().canvas_length;
    let mask_id = base.config().mask_token_id;
    let tokens = base
        .encode("What is the capital of France?")
        .expect("encode");
    let canvas: Vec<u32> = vec![mask_id; canvas_len];

    let run = |no_replay: bool| -> Vec<f32> {
        let model = model_cfg(&path, |c| c.kernels.vulkan.no_replay = no_replay);
        let mut sess = model
            .diffusion_gemma_vulkan_session(tokens.len() + canvas_len + 8)
            .expect("vulkan session");
        sess.prefill(&model, &tokens).expect("vulkan prefill");
        let outcome = sess
            .denoise(&model, &canvas, None, 1.0, 1.0, None)
            .expect("vulkan denoise");
        match outcome {
            infr_llama::seam::DenoiseOutcome::Logits(v) => v,
            infr_llama::seam::DenoiseOutcome::Reduced(_) => {
                panic!("u: None must always take the full-logits path")
            }
        }
    };

    let replay = run(false);
    let statc = run(true);
    assert_eq!(replay.len(), canvas_len * vocab);
    assert_eq!(statc.len(), canvas_len * vocab);

    let mut ndiff = 0usize;
    let mut maxabs = 0f32;
    for (x, y) in replay.iter().zip(&statc) {
        if x != y {
            ndiff += 1;
            maxabs = maxabs.max((x - y).abs());
        }
    }
    let mut argmax_flips = 0usize;
    for row in 0..canvas_len {
        let r = top_k(&replay[row * vocab..(row + 1) * vocab], 1)[0].0;
        let s = top_k(&statc[row * vocab..(row + 1) * vocab], 1)[0].0;
        if r != s {
            argmax_flips += 1;
        }
    }
    println!(
        "default vs no_replay: {ndiff}/{} elements differ, maxabs={maxabs}, \
         argmax flips {argmax_flips}/{canvas_len}",
        replay.len()
    );
    assert_eq!(
        ndiff, 0,
        "DG denoise logits diverge between the default and forced-static execution modes \
         (maxabs={maxabs}, argmax flips {argmax_flips}/{canvas_len})"
    );
}

// ─── DiffusionGemma Phase 3: entropy-bound decode loop vs the oracle ────────────────────────────
//
// The full block-diffusion decode (`infr_llama::diffusion::diffusion_generate`) driven on the
// Vulkan session, for the same chat-templated prompt the oracle (`llama-diffusion-cli`) was run
// on (see docs/diffusion-gemma.md's "Oracle reference outputs"). NOT a token-identical check (a
// 128-expert top-8 MoE model's CPU-vs-Vulkan routing legitimately diverges — the same class of
// divergence `gpu_seam_matches_cpu_diffusion_gemma[_denoise]` above already calibrate against);
// this asserts the DECODED TEXT is coherent (contains "Paris") and prints both texts + step/block
// counts side by side so a human can eyeball the match.

/// Vulkan-gated (like Phase 2's GPU tests): the entropy-bound decode loop end-to-end for "What is
/// the capital of France?", `n_predict=64`, greedy (`INFR_SEED` default 42). Prints the decoded
/// text, step count and block count; asserts the post-thought answer contains "Paris".
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn diffusion_gemma_decode_matches_oracle() {
    let path = need_model!(diffusion_gemma_model(), "diffusiongemma-26B-A4B");
    need_resident_room!(path, "diffusiongemma-26B-A4B");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    assert!(
        model.config().diffusion_gemma,
        "arch not parsed as diffusion-gemma"
    );

    let prompt = model
        .render_chat_messages(&[("user", "What is the capital of France?")])
        .expect("render chat template");
    let tokens = model.encode(&prompt).expect("encode");
    assert!(!tokens.is_empty(), "empty prompt");

    let cfg = model.config();
    let canvas_len = cfg.canvas_length;
    let vocab = cfg.vocab;
    let eos_ids = cfg.eos_ids.clone();
    let eb = infr_llama::diffusion::EbConfig::from_config(cfg);

    let n_predict = 64usize;
    let blocks = n_predict.div_ceil(canvas_len).max(1);
    let max_ctx = tokens.len() + blocks * canvas_len + 64;
    let mut session = model
        .diffusion_gemma_vulkan_session(max_ctx)
        .expect("vulkan session");

    let t0 = std::time::Instant::now();
    let result = infr_llama::diffusion::diffusion_generate(
        &mut session,
        &model,
        &tokens,
        canvas_len,
        vocab,
        &eos_ids,
        &eb,
        n_predict,
        /* seed */ 42,
        max_ctx,
        None,
        None,
        None,
    )
    .expect("diffusion_generate");
    let secs = t0.elapsed().as_secs_f64();

    let text = model.decode(&result.tokens).expect("decode");
    eprintln!(
        "diffusion_gemma_decode_matches_oracle: {} steps over {} block(s) in {secs:.1}s \
         ({} tok generated)",
        result.steps,
        result.blocks,
        result.tokens.len()
    );
    println!("infr   text: {text:?}");
    // Oracle reference (CPU, `-p \"What is the capital of France?\" -n 64 -s 42 --temp 0`, captured
    // 2026-07-05 — see docs/diffusion-gemma.md): 10 EB steps, 1 block, thinking span then "The
    // capital of France is Paris."
    println!(
        "oracle text: \"<|channel>thought\\nThe user is asking for the capital of France.\\n    \
         *   Country: France.\\n    *   Capital: Paris.\\nProvide the direct answer \
         clearly.<channel|>The capital of France is Paris.\" (10 EB steps, 1 block)"
    );

    let (_thought, answer) = infr_chat::split_channels(&text);
    assert!(
        answer.contains("Paris") || text.contains("Paris"),
        "decoded answer doesn't mention Paris: {text:?}"
    );
}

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
        eprintln!(
            "skip: two_models_two_devices needs >=2 Vulkan devices (found {})",
            devices.len()
        );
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
            // tokens. `sampling.no_think` is a VALUE on this model's own config — the
            // renderer takes it from the `Config` its `SeamModel` carries, so this no longer
            // writes `INFR_NO_THINK` into the process the sibling thread is also rendering in.
            let model = model_cfg(&path, |c| c.sampling.no_think = true);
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
        eprintln!(
            "skip: pipeline_matches_single_device needs >=2 Vulkan devices (found {})",
            devs.len()
        );
        return;
    }
    let _tlk = test_serial_lock();

    // No <think> span, so the answer settles within `n` tokens. A VALUE on this model's own
    // config (`sampling.no_think`), not a process-global `INFR_NO_THINK` write.
    let model = model_cfg(&path, |c| c.sampling.no_think = true);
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
        eprintln!(
            "skip: tensor_parallel_matches_single_device needs >=2 Vulkan devices (found {})",
            devs.len()
        );
        return;
    }
    let _tlk = test_serial_lock();

    // No <think> span, so the answer settles within `n` tokens. A VALUE on this model's own
    // config (`sampling.no_think`), not a process-global `INFR_NO_THINK` write.
    let model = model_cfg(&path, |c| c.sampling.no_think = true);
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
        eprintln!(
            "skip: expert_parallel_matches_single_device needs >=2 Vulkan devices (found {})",
            devs.len()
        );
        return;
    }
    // The single-rank reference holds the whole model on the first device, so each device the run
    // uses is priced at the whole model, not its share of the split.
    let model_bytes = model_file_bytes(&path);
    for dev in &devs[..2] {
        if let Err(why) = device_room(dev, model_bytes) {
            eprintln!("skip: expert_parallel_matches_single_device: Qwen3-30B-A3B {why}");
            return;
        }
    }
    let _tlk = test_serial_lock();
    // Force the id-indexed small-m expert path for both prefill and decode (light + deterministic),
    // and drop the <think> span so the answer settles within `n` tokens.
    // A VALUE on this model's own `Config`: the EP backends are opened by `SeamModel` through
    // `VulkanBackend::new_on_with`, so the `moe.small_m` tuning entry reaches the EP backends
    // without an env write (closing the recorded R7 exception); `sampling.no_think` joined it
    // later, when `infr-chat`'s renderer stopped reading `INFR_NO_THINK` from the environment.
    let model = model_cfg(&path, |c| {
        c.kernels.vulkan.tune.pin("moe.small_m", "64");
        c.sampling.no_think = true;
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

// ─── BitNet b1.58 (bitnet: llama skeleton + SubLN, ternary TQ2_0 weights) ──────────
//
// `general.architecture == "bitnet"` (see `arch::BITNET`). BitNet b1.58 is the llama decoder
// (RMSNorm, NEOX rope like qwen2 → `Config::permute_qk_neox`, no qk-norm, no attention bias, tied
// lm_head, gated SwiGLU/SiLU FFN) plus SubLN's two extra RMSNorms (`Config::sub_norm`):
// `attn_sub_norm` on the concatenated-heads attention output BEFORE the o-projection, and
// `ffn_sub_norm` on the FFN intermediate BEFORE `ffn_down`. Verified against llama.cpp's
// `build_bitnet` (`src/models/bitnet.cpp`) — the FFN activation is SiLU, NOT squared-ReLU.

fn bitnet_b1_58_large() -> Option<PathBuf> {
    find_gguf(
        "gianni-cor--bitnet_b1_58-large-TQ2_0",
        "bitnet_b1_58-large-TQ2_0.gguf",
    )
}

/// bitnet arch recognition + config parse: `Config::from_gguf` must accept `arch == "bitnet"`,
/// set the SubLN flag (`sub_norm`) and the NEOX row-permute (`permute_qk_neox`), and NOT enable any
/// of the qk-norm / qkv-bias / gemma / moe / qwen35 gates. The FFN stays dense-gated (`moe` None).
#[test]
#[ignore = "needs bitnet_b1_58-large in the HF cache"]
fn cpu_bitnet_config() {
    let path = need_model!(bitnet_b1_58_large(), "bitnet_b1_58-large");
    let g = infr_gguf::Gguf::open(&path).expect("open bitnet gguf");
    assert_eq!(
        g.metadata().str("general.architecture"),
        Some("bitnet"),
        "fixture is not the bitnet GGUF"
    );
    let cfg = infr_llama::Config::from_gguf(&g).expect("Config::from_gguf must accept arch=bitnet");
    assert!(cfg.sub_norm, "bitnet must set Config::sub_norm (SubLN)");
    assert!(
        cfg.permute_qk_neox,
        "bitnet uses NEOX rope (like qwen2) — must permute q/k rows at load"
    );
    assert!(!cfg.qk_norm, "bitnet has no learned q/k-norm");
    assert!(!cfg.qkv_bias, "bitnet has no attention bias");
    assert!(!cfg.gemma && !cfg.gemma4, "bitnet is not a gemma variant");
    assert!(!cfg.qwen35, "bitnet is not qwen35");
    assert!(cfg.moe.is_none(), "bitnet is a dense (non-MoE) model");
    // Confirmed from the GGUF metadata dump.
    assert_eq!(cfg.n_layer, 24);
    assert_eq!(cfg.n_head, 16);
    assert_eq!(cfg.n_kv, 16, "bitnet-large is MHA (no GQA)");
    assert_eq!(cfg.head_dim, 96, "key_length=96");
    assert_eq!(cfg.n_ff, 4096);
    assert_eq!(cfg.n_embd, 1536);
}

/// CPU-only: bitnet's causal prompt prefill (SubLN + ternary TQ2_0 weights) produces finite logits
/// AND coherent geography — "The capital of France is" must rank " Paris" as the #1 next token. BOS
/// is prepended (the GGUF sets `add_bos_token=true`; base-model completion needs it or the tiny 0.7B
/// model degenerates). A real correctness gate on the two sub-norm placements + the NEOX permute.
#[test]
#[ignore = "needs bitnet_b1_58-large in the HF cache"]
fn cpu_bitnet_prefill_paris() {
    let path = need_model!(bitnet_b1_58_large(), "bitnet_b1_58-large");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let cfg = model.config();
    assert!(cfg.sub_norm);
    let mut tokens = model.encode("The capital of France is").expect("encode");
    tokens.insert(0, 1); // BOS
    let last = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    assert_eq!(last.len(), cfg.vocab, "logits shape");
    assert!(
        last.iter().all(|v| v.is_finite()),
        "non-finite logit in the bitnet prefill output"
    );
    let top = top_k(&last, 5);
    let decoded: Vec<String> = top
        .iter()
        .map(|&(id, _)| model.decode(&[id as u32]).unwrap_or_default())
        .collect();
    eprintln!("bitnet top-5: {decoded:?}");
    assert_eq!(
        top[0].0, 3681,
        "bitnet must predict ' Paris' (id 3681) as the top next token, got {:?} — a wrong SubLN \
         placement or rope permute breaks this",
        decoded[0]
    );
}

/// bitnet's causal prompt prefill through the Vulkan seam vs the CPU oracle (both run TQ2_0
/// natively). Bit-identical isn't expected (CPU f32 vs Vulkan f16), so this locks the #1 next token
/// AND a tight whole-vocab cosine — the same shape as the other GPU-seam parity tests.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_bitnet() {
    let path = need_model!(bitnet_b1_58_large(), "bitnet_b1_58-large");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let mut tokens = model.encode("The capital of France is").expect("encode");
    tokens.insert(0, 1); // BOS
    let cpu_last = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    let gpu_last = model
        .prefill_logits_vulkan(&tokens)
        .expect("vulkan prefill");
    assert!(
        gpu_last.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan bitnet prefill output"
    );
    let (cpu_top, gpu_top) = (top_k(&cpu_last, 5), top_k(&gpu_last, 5));
    eprintln!("cpu top-5: {cpu_top:?}\nvulkan top-5: {gpu_top:?}");
    assert_eq!(
        cpu_top[0].0, gpu_top[0].0,
        "CPU/Vulkan top token diverged: cpu={:?} vulkan={:?}",
        cpu_top[0], gpu_top[0]
    );
    let cos = cosine(&cpu_last, &gpu_last);
    eprintln!("cpu/vulkan whole-vocab cosine: {cos}");
    assert!(
        cos > 0.99,
        "CPU/Vulkan last-row logits diverged: cosine={cos}"
    );
}

// ─── DeepSeek V1 ────────────────────────────────────────────────────────────────

/// Locate a DeepSeek-LLM-7B-Chat GGUF in the HF cache. The smallest V1 model (7B,
/// ~4 GB Q4_K_M). `None` ⇒ tests self-skip.
fn deepseek_v1_7b() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_DEEPSEEK") {
        return Some(PathBuf::from(p));
    }
    // `unsloth/DeepSeek-LLM-7B-Chat-GGUF` does not exist (the HF API 401s on it), so this
    // helper could only ever return `None` and every V1 test self-skipped forever.
    //
    // The replacement is the MoE-16B, not a dense 7B: `LLM_ARCH_DEEPSEEK` is really the MoE
    // variant. Dense DeepSeek-LLM-7B IS architecturally Llama, and every GGUF of it declares
    // `general.architecture = "llama"` — TheBloke's does, so it loads and generates fine while
    // testing none of the `deepseek` path. This file carries the arch string, 64 experts, 2
    // shared and 1 dense-lead layer, so it also exercises the `n_expert_shared > 1` shared-expert
    // width that docs/deepseek.md open question 4 flags as unverified.
    find_gguf(
        "mradermacher--deepseek-moe-16b-chat-GGUF",
        "deepseek-moe-16b-chat.Q4_K_M.gguf",
    )
}

/// Config-only: open the GGUF and assert every deepseek gate boolean, plus that
/// other arches' gates are false. No model load needed.
#[test]
#[ignore = "needs DeepSeek-LLM-7B-Chat in the HF cache"]
fn cpu_deepseek_config() {
    let path = need_model!(deepseek_v1_7b(), "DeepSeek-LLM-7B-Chat");
    let g = infr_gguf::Gguf::open(&path).expect("open GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("parse config");
    assert_eq!(
        g.metadata().str("general.architecture"),
        Some(infr_llama::arch::DEEPSEEK),
        "arch string"
    );
    assert!(cfg.deepseek, "deepseek gate");
    assert!(!cfg.deepseek2, "deepseek2 must be false");
    assert!(!cfg.deepseek32, "deepseek32 must be false");
    assert!(!cfg.deepseek4, "deepseek4 must be false");
    assert!(!cfg.qk_norm, "qk_norm must be false");
    assert!(!cfg.qkv_bias, "qkv_bias must be false");
    assert!(!cfg.permute_qk_neox, "permute_qk_neox must be false");
    assert!(!cfg.sub_norm, "sub_norm must be false");
    assert!(!cfg.llama4, "llama4 must be false");
    assert!(!cfg.qwen35, "qwen35 must be false");
    assert!(!cfg.gemma, "gemma must be false");
    assert!(!cfg.gemma4, "gemma4 must be false");
    assert!(!cfg.shexp_gated, "shared expert must be ungated");
    assert!(cfg.moe.is_some(), "must have MoE config");
    let moe = cfg.moe.unwrap();
    assert_eq!(moe.gating, infr_core::graph::MoeGating::Softmax);
    assert!(!moe.norm_w, "no top-k renormalization for V1");
    assert!(!moe.weight_before, "weight-before-FFN must be false");
    // n_layer_dense_lead is non-zero for MoE-16B, 0 for dense 7B.
    // Shared expert: deepseek-llm-7b-chat has no shared expert (shexp_ff=0);
    // deepseek-moe-16b-chat has n_expert_shared=2 → shexp_ff > 0.
    eprintln!(
        "deepseek V1: n_layer={} n_head={} n_embd={} moe.n_expert={} moe.n_used={} n_layer_dense_lead={} shexp_ff={}",
        cfg.n_layer, cfg.n_head, cfg.n_embd,
        moe.n_expert, moe.n_used,
        cfg.n_layer_dense_lead, cfg.shexp_ff,
    );
}

/// Greedy top-1 token after "The capital of France is" — validates the full
/// forward pass (attention + MoE + output) produces a non-empty response.
#[test]
#[ignore = "needs DeepSeek-LLM-7B-Chat in the HF cache"]
fn cpu_deepseek_prefill_paris() {
    let path = need_model!(deepseek_v1_7b(), "DeepSeek-LLM-7B-Chat");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let output = cpu_gen(&model, "The capital of France is", 8);
    assert!(!output.trim().is_empty(), "model produced no output");
    eprintln!("deepseek V1 'Paris': {output:?}");
}

// ── DeepSeek V2-Lite ───────────────────────────────────────────────────────────

/// Look up `INFR_TEST_DEEPSEEK2` env var, else the modern absorbed-layout HF repo. The
/// mradermacher V2-Lite file is the LEGACY pre-absorbed layout (`attn_kv_b`, no `attn_k_b`),
/// which infr's MLA path does not target — so prefer a file converted after the absorbed
/// `wk_b`/`wv_b` tensors became the default.
fn deepseek_v2_lite() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_DEEPSEEK2") {
        return Some(PathBuf::from(p));
    }
    find_gguf(
        "JenniSD--DeepSeek-V2-Lite-Chat-Q4_K_M-GGUF",
        "deepseek-v2-lite-chat-q4_k_m.gguf",
    )
    .or_else(|| {
        find_gguf(
            "mradermacher--DeepSeek-V2-Lite-Chat-GGUF",
            "DeepSeek-V2-Lite-Chat.Q4_K_M.gguf",
        )
    })
}

/// Config-only: open the GGUF and assert every deepseek2 gate boolean, plus
/// that other arches' gates are false. No model load needed.
#[test]
#[ignore = "needs DeepSeek-V2-Lite-Chat in the HF cache"]
fn cpu_deepseek2_config() {
    let path = need_model!(deepseek_v2_lite(), "DeepSeek-V2-Lite-Chat");
    let g = infr_gguf::Gguf::open(&path).expect("open GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("parse config");
    assert_eq!(
        g.metadata().str("general.architecture"),
        Some(infr_llama::arch::DEEPSEEK2),
        "arch string"
    );
    assert!(cfg.deepseek2, "deepseek2 gate");
    assert!(!cfg.deepseek, "deepseek must be false");
    // `deepseek2` is the SHARED MLA/KV/MoE gate and `deepseek32` (V3.2) sets it too — so this is
    // the direction that matters on a real V2 file: the V3.2-only flag and its indexer
    // hyperparameters must stay off, or the loader would demand five tensors this GGUF has not got.
    assert!(!cfg.deepseek32, "deepseek32 must be false on a V2 GGUF");
    // V4, by contrast, does NOT widen `deepseek2` — it is not MLA. The direction that matters here
    // is the other one: none of V4's per-layer machinery may switch on for a real V2 file, or the
    // loader would ask this GGUF for compressor, hyper-connection and hash-routing tensors.
    assert!(!cfg.deepseek4, "deepseek4 must be false on a V2 GGUF");
    assert!(
        cfg.compress_ratios.is_empty() && cfg.swiglu_clamp_exp.is_empty(),
        "V2 has no per-layer compression tiers and no SwiGLU clamps"
    );
    assert_eq!(
        (cfg.hash_layer_count, cfg.hc_mult, cfg.o_group_count),
        (0, 0, 0),
        "V2 has no hash routing, no hyper-connections and no grouped output projection"
    );
    assert_eq!(
        (cfg.indexer_n_head, cfg.indexer_head_size, cfg.indexer_top_k),
        (0, 0, 0),
        "V2 has no lightning indexer"
    );
    assert_eq!(cfg.norm_eps, 0.0, "V2 emits no (non-RMS) LayerNorm");
    assert!(!cfg.qk_norm, "qk_norm must be false");
    assert!(!cfg.qkv_bias, "qkv_bias must be false");
    assert!(!cfg.permute_qk_neox, "permute_qk_neox must be false");
    assert!(!cfg.llama4, "llama4 must be false");
    assert!(!cfg.qwen35, "qwen35 must be false");
    assert!(cfg.moe.is_some(), "must have MoE config");
    let moe = cfg.moe.unwrap();
    assert!(moe.n_expert > 1, "must have multiple experts");
    assert!(cfg.kv_lora_rank > 0, "kv_lora_rank must be set for MLA");
    assert_eq!(
        cfg.n_kv, 1,
        "n_head_kv must be 1 for MLA (one KV row per token)"
    );
    eprintln!(
        "deepseek2 V2-Lite: n_layer={} n_head={} n_embd={} kv_lora_rank={} qk_rope_dim={} head_k_mla={} v_head_dim={} moe.n_expert={} moe.n_used={}",
        cfg.n_layer, cfg.n_head, cfg.n_embd,
        cfg.kv_lora_rank, cfg.qk_rope_dim, cfg.head_k_mla, cfg.v_head_dim,
        moe.n_expert, moe.n_used,
    );
}

/// Greedy generation on "The capital of France is" — the full forward pass (MLA attention +
/// MoE + output) must produce COHERENT text. This was the test that caught the whole DeepSeek
/// V2 bug family: it printed `"Reply CollaborReply Collabor CollaborReplyReplyReply"` before the
/// YaRN ramp + wk_b/wv_b orientation fixes. Since the doubled MLA residual was
/// removed it prints `" Paris."` — llama.cpp's own greedy continuation of the
/// same prompt at pin 030ebb5, token for token, EOS included.
#[test]
#[ignore = "needs DeepSeek-V2-Lite-Chat in the HF cache"]
fn cpu_deepseek2_prefill_paris() {
    let path = need_model!(deepseek_v2_lite(), "DeepSeek-V2-Lite-Chat");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let output = cpu_gen(&model, "The capital of France is", 8);
    assert!(
        output.contains("Paris"),
        "incoherent deepseek2 V2-Lite generation: {output:?}"
    );
    eprintln!("deepseek2 V2-Lite 'Paris': {output:?}");
}

/// CPU golden-hash lock for DeepSeek V2-Lite (the MoE routed-expert + MLA path, per the
/// qwen3moe precedent). Blessed from the coherent post-fix output — `INFR_BLESS=1` prints the
/// text for a human coherence check before locking; the hash pins the exact generated stream.
#[test]
#[ignore = "needs DeepSeek-V2-Lite-Chat in the HF cache"]
fn cpu_deepseek2_golden() {
    let path = need_model!(deepseek_v2_lite(), "DeepSeek-V2-Lite-Chat");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(
        &model,
        &[
            // (prompt, n_tokens, fnv1a hash of the generated text)
            // Re-blessed 2026-08-12 when the doubled MLA residual was removed: the text is now
            // `" Paris."`, which is llama.cpp's own greedy continuation of this prompt at pin
            // 030ebb5 rather than merely a coherent one.
            ("The capital of France is", 8, 0xe1c67fd1b7e0de68),
        ],
    );
}

/// Full CPU prefill on V2-Lite: all logits must be finite. Faster than a
/// generation test and catches NaN/Inf in MLA attention or MoE routing.
#[test]
#[ignore = "needs DeepSeek-V2-Lite-Chat in the HF cache"]
fn cpu_deepseek2_prefill_finite() {
    let path = need_model!(deepseek_v2_lite(), "DeepSeek-V2-Lite-Chat");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let cfg = model.config();
    assert!(cfg.deepseek2, "deepseek2 gate");
    let tokens = model
        .encode("What is the capital of France? Answer briefly.")
        .expect("encode");
    assert!(!tokens.is_empty(), "empty prompt");
    let t0 = std::time::Instant::now();
    let last_row = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    eprintln!(
        "cpu_deepseek2_prefill_finite: {} tokens, prefill {:.1}s",
        tokens.len(),
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(last_row.len(), cfg.vocab, "logits shape");
    assert!(
        last_row.iter().all(|v| v.is_finite()),
        "non-finite logit in the prefill output"
    );
    println!("top-5 last-row tokens: {:?}", top_k(&last_row, 5));
}

/// V2-Lite prefill through the Vulkan seam vs the CPU oracle. MLA attention
/// and MoE both have discrete-selection steps (MLA's absorbed form with its
/// own kernel, MoE top-k routing), so this follows the qwen35moe precedent:
/// top-5 overlap + cosine floor, NOT bit-identical.
///
/// The prompt is 55 tokens, not the ten-token one this carried while the
/// doubled MLA residual was in the tree: that divergence was LENGTH-driven
/// (0.9996 at two tokens, 0.9385 at fifty-six), so a short prompt was the one
/// length at which it could not show. It measures 0.99861 here today, against
/// 0.9385 before the fix.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_deepseek2() {
    let path = need_model!(deepseek_v2_lite(), "DeepSeek-V2-Lite-Chat");
    need_resident_room!(path, "DeepSeek-V2-Lite-Chat");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let tokens = model
        .encode("The sky appears blue because of a phenomenon called Rayleigh scattering, which is the scattering of sunlight by the molecules of the atmosphere. Shorter wavelengths of light are scattered much more strongly than longer ones, so the light that reaches our eyes from every direction of the sky is blue.")
        .expect("encode");
    let vocab = model.config().vocab;
    let cpu_last = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    let gpu_last = model
        .prefill_logits_vulkan(&tokens)
        .expect("vulkan prefill");
    assert_eq!(cpu_last.len(), vocab, "cpu logits shape");
    assert_eq!(gpu_last.len(), vocab, "gpu logits shape");
    assert!(
        gpu_last.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan prefill output"
    );
    let (cpu_top, gpu_top) = (top_k(&cpu_last, 20), top_k(&gpu_last, 20));
    println!("cpu    top-5: {:?}", &cpu_top[..5]);
    println!("vulkan top-5: {:?}", &gpu_top[..5]);
    assert!(
        cpu_top[..5].iter().any(|&(id, _)| id == gpu_top[0].0)
            || gpu_top[..5].iter().any(|&(id, _)| id == cpu_top[0].0),
        "CPU/Vulkan top tokens don't even overlap in each other's top-5: cpu={:?} vulkan={:?}",
        cpu_top[0],
        gpu_top[0]
    );
    let cos = cosine(&cpu_last, &gpu_last);
    println!("cpu/vulkan whole-vocab cosine similarity: {cos}");
    // 0.99, not the 0.5 this floor carried until 2026-08-12: a forward whose MLA residual was
    // doubled still cleared 0.5 comfortably, so the old floor guarded nothing.
    assert!(
        cos > 0.99,
        "CPU/Vulkan last-row logits diverged too far: cosine={cos}"
    );
}

// ── DeepSeek V3.2, at real V3 scale ────────────────────────────────────────────
//
// `unsloth/DeepSeek-V3.2-GGUF` declares `general.architecture = "deepseek2"`, not `deepseek32`:
// its converter emitted the model as dense MLA and dropped the lightning indexer. (Public files
// that declare `deepseek32` exist, but none small enough for this box — `docs/backlog.md` B102.)
// So these tests exercise the `deepseek2` path at 671B/61-layer/256-expert
// scale, and they are the FIRST time group-limited routing (`n_expert_groups`) and the
// `exp_probs_b` router bias run on a real file rather than the synthetic GGUFs of
// `tests/synthetic_deepseek2.rs`.
//
// The file is 245 GB of Q2_K across five shards and the box has 60 GB of RAM, so every weight
// streams from disk through the host pager on EVERY forward: one prefill costs minutes and one
// decoded token ~1.5 minutes. Only the metadata test runs unattended; the two that load weights
// are `#[ignore]`d and self-skip on top of that.

/// Locate the real DeepSeek-V3.2 Q2_K shard set in the HF cache (shard 1 of 5; the loader follows
/// the split naming for the rest). `INFR_TEST_DEEPSEEK_V32` overrides — point it at the
/// single-file `DeepSeek-V3.2-UD-TQ1_0.gguf` to run these against TQ1_0 instead. `None` ⇒ skip.
fn deepseek_v32() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_DEEPSEEK_V32") {
        return Some(PathBuf::from(p));
    }
    find_gguf(
        "unsloth--DeepSeek-V3.2-GGUF",
        "Q2_K/DeepSeek-V3.2-Q2_K-00001-of-00005.gguf",
    )
}

/// Metadata only (no weight load, so this one is cheap enough to run unattended): the V3-scale
/// hyperparameters that the V2-Lite config test cannot reach. Group-limited routing, the sigmoid
/// gate, the router-bias normalisation and the 2.5 routed-weight scale are all V3-only, and until
/// this file existed they were asserted only on a synthetic GGUF this repo wrote itself.
#[test]
#[ignore = "needs DeepSeek-V3.2 in the HF cache"]
fn cpu_deepseek_v32_config() {
    let path = need_model!(deepseek_v32(), "DeepSeek-V3.2");
    let g = infr_gguf::Gguf::open(&path).expect("open GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("parse config");
    assert_eq!(
        g.metadata().str("general.architecture"),
        Some(infr_llama::arch::DEEPSEEK2),
        "this V3.2 GGUF declares deepseek2, not deepseek32"
    );
    assert!(cfg.deepseek2, "deepseek2 gate");
    assert!(
        !cfg.deepseek32,
        "the indexer path must stay off: this file has no indexer tensors"
    );
    assert!(!cfg.deepseek4, "deepseek4 must be false");
    // MLA geometry — V3's, not V2-Lite's.
    assert_eq!(cfg.n_layer, 61, "V3 layer count");
    assert_eq!(cfg.q_lora_rank, 1536, "V3 q_lora_rank (V2-Lite has none)");
    assert_eq!(cfg.kv_lora_rank, 512, "V3 kv_lora_rank");
    assert_eq!(cfg.key_length, 192, "attention.key_length_mla");
    assert_eq!(cfg.qk_rope_dim, 64, "rope.dimension_count");
    assert_eq!(cfg.head_k_mla, 128, "key_length_mla - rope.dimension_count");
    assert_eq!(cfg.v_head_dim, 128, "attention.value_length_mla");
    assert_eq!(cfg.n_kv, 1, "MLA caches one compressed row per token");
    // Routing — the half that has never run on a real file.
    let moe = cfg.moe.expect("V3 is MoE");
    assert_eq!(moe.n_expert, 256, "V3 routed-expert count");
    assert_eq!(moe.n_used, 8, "V3 experts per token");
    assert_eq!(moe.n_expert_groups, 8, "group-limited routing: groups");
    assert_eq!(moe.n_expert_groups_used, 4, "group-limited routing: used");
    assert_eq!(cfg.expert_gating_func, 2, "sigmoid gate");
    assert_eq!(moe.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(moe.norm_w, "expert_weights_norm");
    assert!(!moe.weight_before, "weight applies to the expert OUTPUT");
    assert_eq!(moe.scale, 2.5, "expert_weights_scale");
    assert!(
        cfg.n_layer_dense_lead > 0,
        "V3 leads with dense layers before the MoE stack"
    );
    // YaRN — factor 40 over a 4096-token original context.
    assert!(cfg.rope_scaling_yarn, "rope.scaling.type == yarn");
    assert_eq!(cfg.rope_scaling_factor, 40.0, "rope.scaling.factor");
    assert_eq!(
        cfg.rope_scaling_orig_ctx, 4096,
        "the ramp's n_ctx_orig, NOT context_length"
    );
    eprintln!(
        "deepseek2 V3.2: n_layer={} n_head={} n_embd={} vocab={} n_ff={} \
         moe.n_ff_exp={} n_layer_dense_lead={} shexp_ff={} yarn_log_mul={} attn_factor={}",
        cfg.n_layer,
        cfg.n_head,
        cfg.n_embd,
        cfg.vocab,
        cfg.n_ff,
        moe.n_ff_exp,
        cfg.n_layer_dense_lead,
        cfg.shexp_ff,
        cfg.rope_yarn_log_mul,
        cfg.rope_attn_factor,
    );
}

/// CPU golden-hash lock at V3 scale, same shape as [`cpu_deepseek2_golden`]. `#[ignore]`d: this
/// is ~26 minutes of disk streaming (the run it was blessed from spent 814 s in prefill and ~95 s
/// per decoded token), so it is a deliberate `--include-ignored` run, not part of the suite.
///
/// Six prompt tokens and eight generated ones is the shortest case that still locks REAL
/// behaviour: the answer token itself plus enough continuation that a routing or MLA regression
/// cannot land on the same stream by chance. Going shorter would not buy much anyway — prefill,
/// not the token count, is what dominates the wall time here.
#[test]
#[ignore = "streams 245 GB per forward: ~26 min. Run with --include-ignored"]
fn cpu_deepseek_v32_golden() {
    let path = need_model!(deepseek_v32(), "DeepSeek-V3.2");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(
        &model,
        &[
            // (prompt, n_tokens, fnv1a hash of the generated text)
            // Re-blessed 2026-08-12 when the doubled MLA residual was removed — V3.2 is
            // `deepseek2`-family, so it rode the same defective graph and its old hash encoded it.
            // Now generates `"Hmm, the user is asking for"`: `model_default` applies the chat
            // template, so the prompt arrives as a user turn and V3.2 — a reasoning model — opens
            // with chain-of-thought. Read and confirmed coherent before the hash was locked.
            //
            // Unlike `cpu_deepseek2_golden`, this one cannot be checked against llama.cpp: the
            // 671B model does not load there on this box, so it locks what infr does, not what is
            // correct. What carries the correctness claim is the V2-Lite oracle over the SAME
            // shared MLA graph (`gpu_prefill_matches_llama_debug_dump` and its CPU twin).
            ("The capital of France is", 8, 0x407f00c3711378bf),
        ],
    );
}

/// Read a `llama-debug --save-logits` dump: `(tokens, last-row logits)`. `bin` is the
/// `llamacpp-<model>.bin` written by that tool (f32, one per vocab entry, for the LAST prompt
/// position); the token ids it prefilled sit beside it in `llamacpp-<model>-tokens.bin` as i32.
/// Taking the ids from llama.cpp — rather than re-tokenizing here — is what makes the comparison
/// below an oracle rather than two engines agreeing about a prompt they read differently.
fn read_llama_debug_dump(bin: &std::path::Path) -> (Vec<u32>, Vec<f32>) {
    let tok_path = PathBuf::from(format!(
        "{}-tokens.bin",
        bin.to_str()
            .expect("dump path is UTF-8")
            .trim_end_matches(".bin")
    ));
    let raw = std::fs::read(bin).expect("read llama.cpp logits dump");
    let raw_tok = std::fs::read(&tok_path).expect("read llama.cpp token dump");
    assert_eq!(raw.len() % 4, 0, "logits dump is not a whole f32 array");
    assert_eq!(raw_tok.len() % 4, 0, "token dump is not a whole i32 array");
    let logits = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let tokens = raw_tok
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    (tokens, logits)
}

/// **The external oracle.** infr's CPU prefill against llama.cpp's, on the same GGUF, over the
/// token ids llama.cpp itself produced — the only check in this file that scores infr against
/// another implementation instead of against its own past output.
///
/// Ignored by default, and self-skips even under `--include-ignored` unless BOTH
/// `INFR_LLAMA_DUMP` (the `llamacpp-<model>.bin` from `llama-debug -m <gguf> -p <prompt>
/// --save-logits`) and `INFR_LLAMA_DUMP_MODEL` (that same `<gguf>`) are set, so it is
/// model-agnostic: it was exercised on Qwen3-0.6B, where the two engines agree to within f32
/// noise, before being pointed at DeepSeek-V3.2.
///
/// Scored on mutual top-5 containment plus a cosine over the SOFTMAX PROBABILITIES — not on token
/// equality (a quantized near-tie flips the argmax), and above all not on the raw logits. The raw
/// cosine is still reported, for continuity with docs/deepseek.md, but it is nearly worthless as a
/// check: it is dominated by the per-token bias every row of a given model shares, so it stays
/// high for rows that have nothing to do with each other. Every row below was measured on this
/// box:
///
/// | pair                                            | logits cosine | probability cosine |
/// | ----------------------------------------------- | ------------: | -----------------: |
/// | Qwen3-0.6B, same prompt                         |        0.9985 |             0.9994 |
/// | Qwen3-0.6B, dump vs a DIFFERENT prompt          |        0.8514 |             0.0164 |
/// | V3.2 Q2_K after "…France is"                    |        0.9907 |             0.9890 |
/// | V3.2 Q2_K after "…France is Paris." (dead heat) |        0.9950 |             0.8586 |
///
/// Two things are baked into the floor. 0.851 for two UNRELATED rows is inside the ~0.79–0.91
/// range docs/deepseek.md records as deepseek2 agreement, so the raw cosine cannot be the check.
/// And the last row is a real three-way tie the two engines AGREE on — same top-3 set, spread
/// ~0.3 logits — where the argmax still flips, and it drags the probability cosine to 0.859. So
/// the floor sits below that legitimate value while staying far above the 0.016 of an unrelated
/// row; a top-20 overlap was tried as a third metric and dropped, because an unrelated row still
/// shares 10 of 20 (against 17 for a matching one) and it separates nothing.
///
/// `INFR_LLAMA_DUMP_GEN=N` additionally generates N tokens greedily from llama.cpp's own prompt
/// ids and prints them. That is the GREEDY half of the same oracle — the text to hold beside
/// `llama-cli -m <gguf> -p <prompt> -n N --temp 0 -st -no-cnv`, which starts from exactly those
/// ids. It prints rather than asserts because llama.cpp's continuation is not a value this test
/// can hold: it is the other engine's output, and it belongs in docs/deepseek.md next to the run
/// that produced it.
#[test]
#[ignore = "needs INFR_LLAMA_DUMP and INFR_LLAMA_DUMP_MODEL (a llama.cpp logits dump and its GGUF)"]
fn cpu_prefill_matches_llama_debug_dump() {
    prefill_matches_llama_debug_dump(false);
}

/// The same external oracle against the VULKAN seam. Same dump, same ids, same floors — the two
/// backends are scored separately because a shared-graph defect shows up on both (which is exactly
/// how the doubled MLA residual of `MixerW::Mla` was found) while a kernel defect shows up on one.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_prefill_matches_llama_debug_dump() {
    prefill_matches_llama_debug_dump(true);
}

/// The oracle on an LFM3 F16 file, held to the logits themselves: max |Δlogit| below
/// [`LFM3_F16_MAX_ABS`]. The probability-cosine and top-5 floors above are loose enough to pass
/// with the head gate dropped (5.780733, 3/5) or the window pattern ignored (5.19669 on a
/// 1092-token prompt, 4/5), which this bound is not. The dump must reach past the 256-token
/// window, or ignoring the window would not show.
///
/// ```text
/// llama-debug -m LFM3-1.7B-F16.gguf -p "<a prompt of more than 256 tokens>" --save-logits
/// INFR_LLAMA_DUMP=data/llamacpp-LFM3-1.7B-F16.bin INFR_LLAMA_DUMP_MODEL=LFM3-1.7B-F16.gguf \n///   cargo test -p infr-llama --release --test cpu_backend -- --ignored cpu_prefill_matches_llama_debug_dump_lfm3
/// ```
#[test]
#[ignore = "needs INFR_LLAMA_DUMP and INFR_LLAMA_DUMP_MODEL for an LFM3 F16 file"]
fn cpu_prefill_matches_llama_debug_dump_lfm3() {
    let Some(score) = prefill_matches_llama_debug_dump(false) else {
        return;
    };
    assert!(
        score.config.lfm3,
        "INFR_LLAMA_DUMP_MODEL is not an LFM3 file"
    );
    assert!(
        score.n_tokens > score.config.swa_window,
        "the dump's {} tokens do not reach past the {}-token window",
        score.n_tokens,
        score.config.swa_window
    );
    assert!(
        score.max_abs < LFM3_F16_MAX_ABS,
        "infr's CPU misses llama.cpp by {} on the LFM3 F16 file",
        score.max_abs
    );
}

/// The bound [`cpu_prefill_matches_llama_debug_dump_lfm3`] holds infr's CPU to on the F16 file:
/// a few times the largest correct gap measured (docs/plan/03-lfm3.md), three orders of magnitude
/// under the gaps of a dropped head gate or an ignored window pattern.
const LFM3_F16_MAX_ABS: f32 = 0.02;

/// How many times infr's own distance from the fork at f16 KV the pq2_0m run may add, in
/// [`pq2_0m_kv_prefill_tracks_the_fork`].
const PQ2_0M_FORK_KL_SLACK: f64 = 4.0;

/// How many times the fork's f16-to-pq2_0m KL two pq2_0m rows may sit apart, in
/// [`pq2_0m_kv_prefill_tracks_the_fork`]: one format distance on each side of the f16 row.
const PQ2_0M_FORK_FORMAT_SPREAD: f64 = 2.0;

/// What [`prefill_matches_llama_debug_dump`] measured, for a caller that holds a model to more.
struct LlamaDumpScore {
    max_abs: f32,
    n_tokens: usize,
    config: infr_llama::Config,
}

fn prefill_matches_llama_debug_dump(vulkan: bool) -> Option<LlamaDumpScore> {
    let (Ok(dump), Ok(model_path)) = (
        std::env::var("INFR_LLAMA_DUMP"),
        std::env::var("INFR_LLAMA_DUMP_MODEL"),
    ) else {
        eprintln!("skip: INFR_LLAMA_DUMP / INFR_LLAMA_DUMP_MODEL not set");
        return None;
    };
    let mut _tlk = test_serial_lock();
    let (tokens, llama_logits) = read_llama_debug_dump(std::path::Path::new(&dump));
    assert!(!tokens.is_empty(), "llama.cpp dumped no prompt tokens");
    let model = model_default(std::path::Path::new(&model_path));
    assert_eq!(
        llama_logits.len(),
        model.config().vocab,
        "the dump is for a different model: vocab mismatch"
    );
    let t0 = std::time::Instant::now();
    let ours = if vulkan {
        model
            .prefill_logits_vulkan(&tokens)
            .expect("vulkan prefill")
    } else {
        model.prefill_logits_cpu(&tokens).expect("cpu prefill")
    };
    eprintln!(
        "llama.cpp oracle: {} tokens, infr {} prefill {:.1}s",
        tokens.len(),
        if vulkan { "vulkan" } else { "cpu" },
        t0.elapsed().as_secs_f64()
    );
    assert!(
        ours.iter().all(|v| v.is_finite()),
        "non-finite logit in infr's prefill output"
    );
    let (ours_top, theirs_top) = (top_k(&ours, 20), top_k(&llama_logits, 20));
    eprintln!("infr      top-5: {:?}", &ours_top[..5]);
    eprintln!("llama.cpp top-5: {:?}", &theirs_top[..5]);
    let softmax = |v: &[f32]| {
        let max = v.iter().copied().fold(f32::MIN, f32::max);
        let e: Vec<f32> = v.iter().map(|&x| (x - max).exp()).collect();
        let sum: f32 = e.iter().sum();
        e.into_iter().map(|x| x / sum).collect::<Vec<f32>>()
    };
    let cos = cosine(&ours, &llama_logits);
    let cos_p = cosine(&softmax(&ours), &softmax(&llama_logits));
    eprintln!("infr/llama.cpp whole-vocab cosine: logits {cos}, probabilities {cos_p}");
    let max_abs = ours
        .iter()
        .zip(&llama_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let shared_top5 = ours_top[..5]
        .iter()
        .filter(|(id, _)| theirs_top[..5].iter().any(|(t, _)| t == id))
        .count();
    eprintln!("infr/llama.cpp max |logit diff| {max_abs}, shared top-5 ids {shared_top5}/5");
    assert!(
        ours_top[..5].iter().any(|&(id, _)| id == theirs_top[0].0)
            && theirs_top[..5].iter().any(|&(id, _)| id == ours_top[0].0),
        "infr and llama.cpp do not even agree in each other's top-5: infr={:?} llama.cpp={:?}",
        ours_top[0],
        theirs_top[0]
    );
    assert!(
        cos_p > 0.7,
        "infr and llama.cpp next-token distributions diverged: cosine={cos_p} (logits {cos})"
    );
    if let Some(n) = std::env::var("INFR_LLAMA_DUMP_GEN")
        .ok()
        .filter(|_| !vulkan)
        .map(|v| v.parse::<usize>().expect("INFR_LLAMA_DUMP_GEN is a count"))
    {
        let t0 = std::time::Instant::now();
        let ids = model
            .generate_cpu_ids(&tokens, n, |_| {})
            .expect("cpu generate");
        eprintln!(
            "infr greedy continuation of llama.cpp's ids ({:.1}s): {:?}\n  ids {ids:?}",
            t0.elapsed().as_secs_f64(),
            model.decode(&ids).expect("decode"),
        );
    }
    Some(LlamaDumpScore {
        max_abs,
        n_tokens: tokens.len(),
        config: model.config().clone(),
    })
}

/// KL(p || q) of the next-token distributions two logit rows give, in f64.
fn next_token_kl(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let log_softmax = |v: &[f32]| {
        let max = v.iter().copied().fold(f32::MIN, f32::max) as f64;
        let lse = v.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln() + max;
        v.iter().map(|&x| x as f64 - lse).collect::<Vec<f64>>()
    };
    let (lp, lq) = (log_softmax(p_logits), log_softmax(q_logits));
    lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum()
}

/// The last prefill row of one prompt, from the Bonsai fork and from infr, at f16 and at pq2_0m.
/// `INFR_PQ2_0M_FORK_DUMPS` names a directory of `llama-debug --save-logits` dumps of the prompt
/// on `model_path`, one subdirectory per fork run: `f16` (`-ctk f16 -ctv f16`), `pq2_0m`
/// (`-ctk pq2_0m -ctv pq2_0m`, attention rotation and all) and `pq2_0m-norot` (the same with
/// `LLAMA_ATTN_ROT_DISABLE=1`). `None` when the variable is unset.
struct Pq2_0mForkRows {
    tokens: usize,
    fork_f16: Vec<f32>,
    fork_rot: Vec<f32>,
    fork_norot: Vec<f32>,
    ours_f16: Vec<f32>,
    ours: Vec<f32>,
}

fn pq2_0m_fork_rows(model_path: &std::path::Path, vulkan: bool) -> Option<Pq2_0mForkRows> {
    let Ok(dir) = std::env::var("INFR_PQ2_0M_FORK_DUMPS") else {
        eprintln!("skip: INFR_PQ2_0M_FORK_DUMPS not set");
        return None;
    };
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("model file name");
    let dump = |run: &str| {
        read_llama_debug_dump(
            &PathBuf::from(&dir)
                .join(run)
                .join(format!("llamacpp-{stem}.bin")),
        )
    };
    let (tokens, fork_f16) = dump("f16");
    let (rot_tokens, fork_rot) = dump("pq2_0m");
    let (_, fork_norot) = dump("pq2_0m-norot");
    assert_eq!(tokens, rot_tokens, "the dumps are of different prompts");
    let prefill = |kv: &str| {
        let model = model_cfg(model_path, |c| kv_types(c, kv, kv));
        let out = if vulkan {
            model
                .prefill_logits_vulkan(&tokens)
                .expect("vulkan prefill")
        } else {
            model.prefill_logits_cpu(&tokens).expect("cpu prefill")
        };
        assert!(
            out.iter().all(|v| v.is_finite()),
            "non-finite logit at kv {kv}"
        );
        out
    };
    Some(Pq2_0mForkRows {
        tokens: tokens.len(),
        fork_f16,
        fork_rot,
        fork_norot,
        ours_f16: prefill("f16"),
        ours: prefill("pq2_0m"),
    })
}

/// The pq2_0m KV cache on `model_path` against the Bonsai fork's pq2_0m row
/// ([`pq2_0m_fork_rows`]). The bound comes from the fork's own distances. The two pq2_0m rows are
/// two roundings of nearly the same K and V, each the format's distance from its f16 row, so they
/// may sit up to [`PQ2_0M_FORK_FORMAT_SPREAD`] times the fork's f16-to-pq2_0m KL apart, plus
/// [`PQ2_0M_FORK_KL_SLACK`] times the KL infr's f16 row has from the fork's. infr without the
/// rotation lands past it (see plan 28, S6). The row must also sit closer to the fork's than the
/// fork's own unrotated pq2_0m row does. Not on Qwen3.5-0.8B: there a last-bit change before the
/// cache write moves the row further than the bound (`B-PQ2_0M-BOUNDS`).
fn pq2_0m_kv_prefill_tracks_the_fork(model_path: PathBuf, vulkan: bool) {
    let mut _tlk = test_serial_lock();
    let Some(r) = pq2_0m_fork_rows(&model_path, vulkan) else {
        return;
    };
    let base = next_token_kl(&r.fork_f16, &r.ours_f16);
    let format = next_token_kl(&r.fork_f16, &r.fork_rot);
    let norot = next_token_kl(&r.fork_rot, &r.fork_norot);
    let got = next_token_kl(&r.fork_rot, &r.ours);
    let ceiling = PQ2_0M_FORK_KL_SLACK * base + PQ2_0M_FORK_FORMAT_SPREAD * format;
    eprintln!(
        "{} ({} tokens, {}): KL(fork pq2_0m || infr pq2_0m) {got:.3e}; fork without rotation \
         {norot:.3e}; ceiling {ceiling:.3e} = {PQ2_0M_FORK_KL_SLACK} x infr-vs-fork f16 \
         {base:.3e} + {PQ2_0M_FORK_FORMAT_SPREAD} x fork f16-to-pq2_0m {format:.3e}",
        model_path.display(),
        r.tokens,
        if vulkan { "vulkan" } else { "cpu" },
    );
    assert!(
        got < norot,
        "infr's pq2_0m is no closer to the fork than the fork without its rotation"
    );
    assert!(got <= ceiling, "infr's pq2_0m is past the ceiling");
}

/// The pq2_0m KV cache on `model_path` against the fork's f16 row ([`pq2_0m_fork_rows`]): infr's
/// pq2_0m row may sit no further from it than either of the fork's pq2_0m rows (rotated and not),
/// plus [`PQ2_0M_FORK_KL_SLACK`] times infr's f16 distance from the fork. For a model whose rows
/// cannot be held to the fork's pq2_0m row: on gemma-4-E2B infr's rotated row sits far nearer the
/// f16 row than the fork's does, and far from the fork's pq2_0m row (plan 28, S6).
///
/// What this catches is a rotation that breaks attention, such as Q and K rotated at different
/// widths or one of them not at all, which scrambles the scores and lands far past the bound. It
/// cannot tell infr's rotation on from off, or from rotating only one kind of layer: on
/// gemma-4-E2B all four sit inside the bound (plan 28, S6). Which layers rotate at which width is
/// held by the seam's `pq2_0m_rotates_each_layer_at_its_own_head_width`.
fn pq2_0m_kv_prefill_stays_as_near_f16_as_the_fork(model_path: PathBuf, vulkan: bool) {
    let mut _tlk = test_serial_lock();
    let Some(r) = pq2_0m_fork_rows(&model_path, vulkan) else {
        return;
    };
    let base = next_token_kl(&r.fork_f16, &r.ours_f16);
    let fork = next_token_kl(&r.fork_f16, &r.fork_rot);
    let fork_norot = next_token_kl(&r.fork_f16, &r.fork_norot);
    let got = next_token_kl(&r.fork_f16, &r.ours);
    let ceiling = fork.min(fork_norot) + PQ2_0M_FORK_KL_SLACK * base;
    eprintln!(
        "{} ({} tokens, {}): KL(fork f16 || infr pq2_0m) {got:.3e}; the fork's pq2_0m {fork:.3e}, \
         without rotation {fork_norot:.3e}; ceiling {ceiling:.3e} = the nearer of the two + \
         {PQ2_0M_FORK_KL_SLACK} x infr-vs-fork f16 {base:.3e}",
        model_path.display(),
        r.tokens,
        if vulkan { "vulkan" } else { "cpu" },
    );
    assert!(got <= ceiling, "infr's pq2_0m is past the ceiling");
}

/// [`pq2_0m_kv_prefill_tracks_the_fork`] on the CPU, on Ternary-Bonsai-2-2B.
#[test]
#[ignore = "needs INFR_PQ2_0M_FORK_DUMPS (the fork's dumps) and Ternary-Bonsai-2-2B Q2_0"]
fn pq2_0m_kv_prefill_tracks_the_fork_on_cpu() {
    let path = need_model!(bonsai2_2b(), "Ternary-Bonsai-2-2B Q2_0");
    pq2_0m_kv_prefill_tracks_the_fork(path, false);
}

/// [`pq2_0m_kv_prefill_tracks_the_fork`] on Vulkan, on Ternary-Bonsai-2-2B.
#[test]
#[ignore = "requires a Vulkan GPU, INFR_PQ2_0M_FORK_DUMPS and Ternary-Bonsai-2-2B Q2_0"]
fn pq2_0m_kv_prefill_tracks_the_fork_on_vulkan() {
    let path = need_model!(bonsai2_2b(), "Ternary-Bonsai-2-2B Q2_0");
    pq2_0m_kv_prefill_tracks_the_fork(path, true);
}

/// [`pq2_0m_kv_prefill_stays_as_near_f16_as_the_fork`] on the CPU, on gemma-4-E2B: the reference
/// keeps its window layers (heads 256 wide) and its full layers (512) in two caches and rotates
/// each at its own width, and its later layers read an earlier layer's cache.
#[test]
#[ignore = "needs INFR_PQ2_0M_FORK_DUMPS (the fork's dumps) and gemma-4-E2B-it Q4_K_M"]
fn pq2_0m_kv_prefill_with_two_head_widths_stays_near_f16_on_cpu() {
    let path = need_model!(gemma4_e2b(), "gemma-4-E2B");
    pq2_0m_kv_prefill_stays_as_near_f16_as_the_fork(path, false);
}

/// [`pq2_0m_kv_prefill_with_two_head_widths_stays_near_f16_on_cpu`] on Vulkan.
#[test]
#[ignore = "requires a Vulkan GPU, INFR_PQ2_0M_FORK_DUMPS and gemma-4-E2B-it Q4_K_M"]
fn pq2_0m_kv_prefill_with_two_head_widths_stays_near_f16_on_vulkan() {
    let path = need_model!(gemma4_e2b(), "gemma-4-E2B");
    pq2_0m_kv_prefill_stays_as_near_f16_as_the_fork(path, true);
}

#[test]
#[ignore = "TEMP bisect"]
fn temp_gemma4_cpu_vs_vulkan_cut() {
    let mut _tlk = test_serial_lock();
    let path = need_model!(gemma4_e2b(), "gemma-4-E2B");
    let dir = std::env::var("INFR_PQ2_0M_FORK_DUMPS").expect("dumps");
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap().to_string();
    let (tokens, _) =
        read_llama_debug_dump(&PathBuf::from(&dir).join("f16").join(format!("llamacpp-{stem}.bin")));
    let w: usize = std::env::var("INFR_DIAG_W").map_or(1536, |s| s.parse().unwrap());
    let kvs = std::env::var("INFR_DIAG_KV").unwrap_or("f16 pq2_0m".into());
    for kv in kvs.split(' ') {
        let model = model_cfg(&path, |c| kv_types(c, kv, kv));
        let c = model.prefill_logits_cpu(&tokens).expect("cpu");
        let v = match std::env::var("INFR_DIAG_PERTURB") {
            Ok(f) => {
                let key = match f.as_str() {
                    "f16lin" => "INFR_DIAG_F16LIN",
                    "q8lin" => "INFR_DIAG_Q8LIN",
                    _ => "INFR_DIAG_KVSCALE",
                };
                std::env::set_var(key, f);
                let v = model.prefill_logits_cpu(&tokens).expect("cpu perturbed");
                std::env::remove_var(key);
                v
            }
            Err(_) => model.prefill_logits_vulkan(&tokens).expect("vulkan"),
        };
        println!(
            "KLX {} kv {kv}: KL {:.3e}",
            std::env::var("INFR_DIAG_ROT").unwrap_or_default(),
            next_token_kl(&c, &v)
        );
        let (c, v) = (&c[..w], &v[..w]);
        let num: f64 = c.iter().zip(v).map(|(a, b)| f64::from(a - b).powi(2)).sum();
        let den: f64 = c.iter().map(|a| f64::from(*a).powi(2)).sum();
        let (mut mi, mut md) = (0, 0f32);
        for (i, (a, b)) in c.iter().zip(v).enumerate() {
            if (a - b).abs() > md {
                (mi, md) = (i, (a - b).abs());
            }
        }
        println!(
            "CUT {} L{} {} kv {kv}: rel {:.3e}, max |d| {md:.3e} at {mi} (cpu {}, vk {}), norm {:.3e}",
            std::env::var("INFR_DIAG_CUT").unwrap_or_default(),
            std::env::var("INFR_DIAG_TAPL").unwrap_or_default(),
            std::env::var("INFR_DIAG_TAPP").unwrap_or_default(),
            (num / den).sqrt(),
            c[mi],
            v[mi],
            den.sqrt()
        );
    }
}
