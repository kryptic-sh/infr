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

#[path = "../support/hostroom.rs"]
mod hostroom;
#[cfg(not(target_os = "macos"))]
#[path = "../support/placement_room.rs"]
mod placement_room;
#[path = "../support/row_identity.rs"]
mod row_identity;
#[cfg(not(target_os = "macos"))]
#[path = "../support/vram_settle.rs"]
mod vram_settle;

#[cfg(not(target_os = "macos"))]
use infr_core::WeightSource;
use std::path::PathBuf;

/// Locate a cached GGUF `<file>` in the HF Hub cache — found the way `infr` finds it, so
/// `HF_HOME` and friends apply and Windows (no `$HOME`) works — or `None` if it isn't downloaded
/// (the test self-skips). `repo` is the HF id, `owner/name`.
fn find_gguf(repo: &str, file: &str) -> Option<PathBuf> {
    infr_hub::test_support::cached_file(repo, file)
}

/// Resolve a model path or self-skip the test (it runs only when the GGUF is present). Where
/// `INFR_TEST_REQUIRE_MODELS` requires models (the CI golden jobs set it), a missing model FAILS
/// the test instead, naming it: a skip passes, so a wrong cache path or a failed download would
/// otherwise report green without running anything.
macro_rules! need_model {
    ($opt:expr, $what:expr) => {
        match infr_testkit::required_model($opt, $what) {
            Some(p) => p,
            None => return,
        }
    };
}

/// The model at `path`'s size on disk, summed over every shard of a split GGUF (opening any one
/// shard opens the whole set).
#[cfg(not(target_os = "macos"))]
fn model_file_bytes(path: &std::path::Path) -> u64 {
    infr_gguf::Gguf::open(path)
        .expect("open gguf")
        .shard_handles()
        .iter()
        .map(|h| h.stamp.len)
        .sum()
}

/// [`hostroom::host_load_room`] for the model at `path` on `dev`, with the reason naming the
/// device. The load is priced as what its weights take on the device
/// ([`infr_llama::weight_footprint_for`] with EXL3 as dense `f16`, the larger form) plus the mapped
/// file: the loader widens BitNet `I2S`, so twice the file is far short of such a load.
/// The unified flag is the device listing's `integrated`, the same device-type test the Vulkan
/// backend sets `Capabilities::unified_memory` from, so nothing is allocated before the decision.
#[cfg(not(target_os = "macos"))]
fn device_room(dev: &infr_vulkan::DeviceInfo, path: &std::path::Path) -> Result<(), String> {
    let g = infr_gguf::Gguf::open(path).expect("open gguf");
    let device = infr_llama::weight_footprint_for(&g, infr_core::Exl3Weights::DenseF16).total();
    hostroom::host_load_room(dev.integrated, device + model_file_bytes(path))
        .map_err(|why| format!("{why}, on Vulkan{} ({})", dev.index, dev.name))
}

/// [`device_room`] for the model at `path` on the device these tests load on (`INFR_DEV`, else the
/// default pick). A device listing that fails decides nothing: the load reports that failure
/// itself, as it did before this check.
#[cfg(not(target_os = "macos"))]
fn resident_room(path: &std::path::Path) -> Result<(), String> {
    let cfg = env_cfg();
    let Some(dev) = infr_vulkan::VulkanBackend::enumerate_devices(&cfg)
        .ok()
        .and_then(|devs| devs.into_iter().find(|d| d.is_default_pick))
    else {
        return Ok(());
    };
    device_room(&dev, path)
}

/// Self-skip a test that needs the model at `$path` loaded when [`resident_room`] says the device
/// cannot hold it without starving the host, printing the reason as a `skip:` line.
#[cfg(not(target_os = "macos"))]
macro_rules! need_resident_room {
    ($path:expr, $what:expr) => {
        if let Err(why) = resident_room(&$path) {
            infr_testkit::note_skip(&format_args!("{} {why}", $what));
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
#[cfg(not(target_os = "macos"))]
fn settle_freed_vram(dev: Option<usize>) {
    if let Some(reader) = vram_reader(dev) {
        vram_settle::settled_use(reader);
    }
}

/// The backend this test process reads device `dev`'s memory in use with (`None`: the device
/// these tests load on), or `None` when no backend opens there. Opened once per device and never
/// dropped, so no reader's own release lands in a later reading (as in `max_vram_tests`).
#[cfg(not(target_os = "macos"))]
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
#[cfg(not(target_os = "macos"))]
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
#[cfg(not(target_os = "macos"))]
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
#[cfg(not(target_os = "macos"))]
const RESIDENT_CTX: usize = 512;

/// What the allocator may commit per KV buffer beyond its bytes (`KvAllocCost`'s commit rounding),
/// as a stated step per K and per V buffer in every layer; the real step is the device's and is
/// probed at backend construction, which these checks run before.
#[cfg(not(target_os = "macos"))]
const KV_BUFFER_STEP: u64 = 2 << 20;

/// What the dense placement's own figures may exceed this test's bound by: its weight term
/// (`weight_footprint`) is the tensors' upload sizes, which the file bytes already hold, and its KV
/// and activation terms are bounded here, so this is a stated allowance for what neither prices.
#[cfg(not(target_os = "macos"))]
const DENSE_RESIDENT_ALLOWANCE: u64 = 128 << 20;

/// An upper bound on the KV cache the placement prices for the model `cfg` at `ctx` tokens: K and V
/// at f32 in every layer at the widest head, plus [`KV_BUFFER_STEP`] per buffer.
#[cfg(not(target_os = "macos"))]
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
#[cfg(not(target_os = "macos"))]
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
#[cfg(not(target_os = "macos"))]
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
        vocab: cfg.vocab,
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
        // Mirrors `moe_expert_budget` + `moe_resident_load_held` (seam/moe_fit.rs): they charge the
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
#[cfg(not(target_os = "macos"))]
struct VramRoom {
    room: u64,
    device: String,
}

/// `f` on a backend opened as a run's would be, beside the reader that stays open through the run
/// ([`vram_settle::on_fresh_backend`]), or `None` when either does not open: a device that does
/// not open decides nothing, and the load reports that failure itself.
#[cfg(not(target_os = "macos"))]
fn on_run_backend<T>(f: impl FnOnce(&infr_vulkan::VulkanBackend) -> T) -> Option<T> {
    vram_settle::on_fresh_backend(
        vram_reader(None)?,
        || infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(env_cfg())).ok(),
        f,
    )
}

#[cfg(not(target_os = "macos"))]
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
#[cfg(not(target_os = "macos"))]
fn vram_room(need: u64) -> Result<(), String> {
    VramRoom::now().map_or(Ok(()), |r| r.admits(need))
}

/// The device-memory verdict ([`VramRoom::admits`] on [`paged_run_need`]) of each of a test's
/// explicit cache legs, given as `(leg, cache)`, so a test runs the legs that fit and skips the
/// rest. `None`, with a `skip:` line naming every leg's reason, when none fits: the test then
/// skips whole. Every leg is admitted when no reading can be taken.
#[cfg(not(target_os = "macos"))]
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
        infr_testkit::note_skip(&format_args!(
            "{what}: no explicit cache leg fits ({})",
            why.join("; ")
        ));
        return None;
    }
    Some(verdicts)
}

/// Self-skip a test whose run needs up to `$need` bytes of device memory when [`vram_room`] says
/// the device cannot allocate them, printing the reason as a `skip:` line.
#[cfg(not(target_os = "macos"))]
macro_rules! need_vram_room {
    ($need:expr, $what:expr) => {
        if let Err(why) = vram_room($need) {
            infr_testkit::note_skip(&format_args!("{} {why}", $what));
            return;
        }
    };
}

/// [`hostroom::resident_device_verdict`] for the model at `path` on a reading taken now
/// ([`on_run_backend`]), with the reason naming the device; `Ok` when no reading can be taken.
/// The model is priced at what its weights take on the device ([`infr_llama::weight_footprint_for`],
/// as the placement prices them), not at its file's size: the loader widens BitNet `I2S`.
#[cfg(not(target_os = "macos"))]
fn resident_vram_room(path: &std::path::Path) -> Result<(), String> {
    let g = infr_gguf::Gguf::open(path).expect("open gguf");
    on_run_backend(|vk| {
        let mode = infr_core::backend::Backend::capabilities(vk).exl3;
        let bytes = infr_llama::weight_footprint_for(&g, mode).total();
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
#[cfg(not(target_os = "macos"))]
macro_rules! need_resident_vram {
    ($path:expr, $what:expr) => {
        if let Err(why) = resident_vram_room(&$path) {
            infr_testkit::note_skip(&format_args!("{} {why}", $what));
            return;
        }
    };
}

/// Serialize the model-gated GPU tests against each other.
///
/// No test in this test crate drives a knob through the environment any more — the last one,
/// the thinking switch, became a `sampling.think` VALUE on the model's own config (see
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
/// throughout this test crate. `test_serial_lock` is now taken ONLY to serialise the GPU tests
/// against each other; no test in this test crate sets a knob through the environment any more.
/// `INFR_MOE_SMALL_M` and `INFR_PAGER_STATS` came off it in a later pass; the replay switch's
/// Vulkan half and `INFR_I8_COOPMAT` in another; the thinking switch — the last one — in the final
/// pass of the campaign.
fn model_cfg(
    path: &std::path::Path,
    f: impl FnOnce(&mut infr_llama::EngineConfig),
) -> infr_llama::SeamModel {
    let mut cfg = env_cfg();
    f(&mut cfg);
    infr_llama::SeamModel::load_with(path, None, std::sync::Arc::new(cfg)).expect("model load")
}

/// The config paths [`env_cfg`] reads from the environment beyond
/// [`infr_testkit::env_device_config`].
const ENV_CFG_PATHS: &[&str] = &[
    "debug.cpu_op_hash",
    "kernels.cpu.max_tier",
    "kernels.cpu.prefill_rows",
    "kernels.cpu.prefill_tokens",
    "kernels.cpu.prefill_span_tokens",
];

/// Name, once a process, the settings in the environment that [`env_cfg`] does not take: an A/B
/// by one of them would otherwise read as if it made no difference. Names only, since a value can
/// be a secret.
fn note_settings_left_out() {
    static NOTED: std::sync::Once = std::sync::Once::new();
    infr_testkit::note_env_settings_left_out(&NOTED, "cpu_backend", |path| {
        ENV_CFG_PATHS.contains(&path)
    });
}

/// [`env_cfg`] over an environment layer the caller parsed.
fn env_cfg_in(layer: &infr_core::config::PartialConfig) -> infr_llama::EngineConfig {
    let env = infr_llama::EngineConfig::load_from_layers(std::slice::from_ref(layer));
    let mut cfg = infr_testkit::gpu_env::env_device_config_in(layer);
    cfg.debug.cpu_op_hash = env.debug.cpu_op_hash;
    cfg.kernels.cpu.max_tier = env.kernels.cpu.max_tier;
    cfg.kernels.cpu.prefill_rows = env.kernels.cpu.prefill_rows;
    cfg.kernels.cpu.prefill_tokens = env.kernels.cpu.prefill_tokens;
    cfg.kernels.cpu.prefill_span_tokens = env.kernels.cpu.prefill_span_tokens;
    cfg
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
    note_settings_left_out();
    env_cfg_in(&infr_core::config::ConfigLayer::env().expect("test environment config"))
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

/// [`env_cfg`] honors only `env_device_config` and [`ENV_CFG_PATHS`], and every other `INFR_*`
/// setting in the manifest is listed as left out.
#[test]
fn cpu_backend_env_cfg_path_set_matches_left_out_filter() {
    use infr_core::config::manifest::{Grammar, KEYS};
    let env_layer = |vars: &[(&str, &str)]| {
        infr_core::config::env::parse(&|k| {
            vars.iter()
                .find(|(name, _)| *name == k)
                .map(|(_, v)| (*v).to_string())
        })
        .expect("environment layer")
    };
    let moved = |path: &str| match path {
        "device.dev" => "Vulkan7",
        "kernels.vulkan.force_wave64" => "1",
        "kernels.vulkan.subgroup_width" => "32",
        "kernels.vulkan.coopmat" | "kernels.vulkan.f16" | "kernels.vulkan.i8_dot" => "0",
        "kernels.vulkan.tune" => "gemv_sg.rows=4",
        "kernels.vulkan.tuning.rows" => "0",
        "kernels.vulkan.tuning.file" => "env-tune.toml",
        "kernels.vulkan.tuning.disable" => "row-a",
        "debug.cpu_op_hash" => "op-hash.txt",
        "kernels.cpu.max_tier" => "scalar",
        "kernels.cpu.prefill_rows" => "64",
        "kernels.cpu.prefill_tokens" => "32",
        "kernels.cpu.prefill_span_tokens" => "512",
        other => panic!("{other} is taken: give it a value here"),
    };

    let base = env_cfg_in(&env_layer(&[]));
    for key in KEYS {
        let listed = !infr_testkit::env_settings_left_out(
            [std::ffi::OsString::from(key.env)].into_iter(),
            |path| ENV_CFG_PATHS.contains(&path),
        )
        .is_empty();
        let switch = key.grammar == Grammar::Switch;
        let values = match (listed, switch) {
            (false, _) => vec![moved(key.path)],
            (true, true) => vec!["0", "1"],
            (true, false) => vec![key.sample],
        };
        for value in values {
            let layer = env_layer(&[(key.env, value)]);
            let changed = env_cfg_in(&layer) != base;
            assert_eq!(changed, !listed, "{}={value}", key.env);
        }
    }

    let left_out = infr_testkit::env_settings_left_out(
        [
            "INFR_CPU_OP_HASH",
            "INFR_CPU_MAX_TIER",
            "INFR_CPU_PREFILL_ROWS",
            "INFR_CPU_PREFILL_TOKENS",
            "INFR_CPU_PREFILL_SPAN_TOKENS",
            "INFR_DEV",
            "INFR_ROPE_SCALE",
            "INFR_FUSE_ADD",
            "INFR_API_KEYS",
        ]
        .into_iter()
        .map(std::ffi::OsString::from),
        |path| ENV_CFG_PATHS.contains(&path),
    );
    assert_eq!(
        left_out,
        ["INFR_FUSE_ADD", "INFR_API_KEYS", "INFR_ROPE_SCALE"]
    );
}

/// `cpu_backend`'s config names, once, each setting in the environment it does not take, without
/// its value, and none that it does.
#[test]
fn cpu_backend_names_the_settings_it_leaves_out() {
    const SELF: &str = "cpu_backend_names_the_settings_it_leaves_out";
    const CHILD: &str = "cpu-backend-left-out-settings-child";
    if std::env::var("INFR_TEST_OWN_PROCESS_CHILD").as_deref() == Ok(CHILD) {
        let _ = env_cfg();
        let _ = env_cfg();
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let mut cmd = std::process::Command::new(exe);
    cmd.args([SELF, "--exact", "--nocapture"])
        .env("INFR_TEST_OWN_PROCESS_CHILD", CHILD)
        .env("INFR_CPU_OP_HASH", "op-hash.txt")
        .env("INFR_CPU_MAX_TIER", "scalar")
        .env("INFR_CPU_PREFILL_ROWS", "64")
        .env("INFR_CPU_PREFILL_TOKENS", "32")
        .env("INFR_CPU_PREFILL_SPAN_TOKENS", "512")
        .env("INFR_DEV", "Vulkan0")
        .env("INFR_ROPE_SCALE", "4")
        .env("INFR_FUSE_ADD", "0")
        .env("INFR_API_KEYS", "a-secret-value")
        .stdin(std::process::Stdio::null());
    let out = infr_testkit::console::no_console_window(&mut cmd)
        .output()
        .expect("spawn child test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{stderr}"
    );
    let lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("cpu_backend: set but not in"))
        .collect();
    let [line] = lines[..] else {
        panic!("expected the line once:\n{stderr}");
    };
    for named in ["INFR_ROPE_SCALE", "INFR_FUSE_ADD", "INFR_API_KEYS"] {
        assert!(line.contains(named), "{line}");
    }
    for unnamed in [
        "INFR_DEV",
        "INFR_CPU_OP_HASH",
        "INFR_CPU_MAX_TIER",
        "INFR_CPU_PREFILL_ROWS",
        "INFR_CPU_PREFILL_TOKENS",
        "INFR_CPU_PREFILL_SPAN_TOKENS",
        "INFR_TEST_OWN_PROCESS_CHILD",
        "a-secret-value",
    ] {
        assert!(!line.contains(unnamed), "{line}");
    }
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
        UNIFIED_HOST_FRACTION, UNIFIED_HOST_MARGIN, UNIFIED_RESIDENT_FACTOR, resident_verdict,
        unified_host_margin,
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
// reference instead (`docs/testing/gpu-tolerance.md`): its logits within the row, its chained and replayed
// decode to its per-token one bit for bit, its greedy tokens to the reference's outside near
// ties. The GPU-against-CPU tests in this test crate are the ones that page records as kept, each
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

/// Render `prompt` through `model`'s chat template at [`fixed_chat_time`], so templates that
/// stamp `strftime_now` into their prompt produce the same golden input on every day.
fn render_golden_chat(model: &infr_llama::SeamModel, prompt: &str) -> String {
    model
        .render_chat_at(prompt, Some(fixed_chat_time()))
        .expect("render chat")
}

/// Assert (or, with `INFR_BLESS=1`, print) the golden hash for each case.
fn check_golden(model: &infr_llama::SeamModel, cases: &[(&str, usize, u64)]) {
    check_golden_with(model, |p| render_golden_chat(model, p), cases);
}

/// [`check_golden`] with the prompt turned into the model's input by `render` instead of
/// [`infr_llama::SeamModel::render_chat`] — for a template whose default render is not stable
/// from one day to the next.
fn check_golden_with(
    model: &infr_llama::SeamModel,
    render: impl Fn(&str) -> String,
    cases: &[(&str, usize, u64)],
) {
    let bless = infr_testkit::switch("INFR_BLESS", std::env::var_os("INFR_BLESS")) == Some(true);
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
    find_gguf("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf")
}

/// Path to a specific Qwen3-0.6B quantization in the HF cache (for the quant-coverage sweep).
fn qwen3_quant(quant: &str) -> Option<PathBuf> {
    find_gguf(
        "unsloth/Qwen3-0.6B-GGUF",
        &format!("Qwen3-0.6B-{quant}.gguf"),
    )
}

/// A greedy generation is degenerate if it collapsed to one repeated token (the KV-padding bug's
/// "!!!!"/"5555" signature): a non-trivial length with ≤2 distinct chars.
fn is_degenerate(s: &str) -> bool {
    let t = s.trim();
    t.chars().count() >= 8 && t.chars().collect::<std::collections::HashSet<char>>().len() <= 2
}

/// Vulkan-seam vs CPU-oracle parity for one model: greedy `n`-token continuation of `prompt`
/// (rendered through the model's chat template) must match token-for-token. Proves the arch's ops
/// lower correctly through the Vulkan adapter — the CPU seam runs the IDENTICAL Graph. A near-tie
/// argmax split (f16 GPU kernels vs f32 CPU) would show here as an early divergence; none of the
/// covered models exhibit one on these prompts today, so keep the strict compare until it flakes.
/// `gpu_tolerance.rs` holds the greedy tokens of every model with a row in the tolerance table to
/// the same oracle outside near ties (`docs/testing/gpu-tolerance.md`, "The greedy check"); the callers
/// here are the cases that page lists as kept.
///
/// The oracle is the REFERENCE CPU backend (`CpuBackend::reference`: weights decoded to f32, f32
/// dot), NOT the production int8-activation kernels. Those carry ~4e-3 relative error on every
/// quant dtype — measured against the host decode: CPU 3.4e-3..4.7e-3 vs Vulkan ~1e-7 — which
/// flips a greedy token at Q2_K. Scoring the GPU against the int8 CPU leg therefore failed the
/// more accurate implementation; the reference mode is the honest oracle. At Q4_K the error can
/// still flip a near tie (ERNIE 4.5 0.3B Q4_K_M on the ocean prompt, recorded in
/// `docs/testing/gpu-tolerance.md`), so a prompt run here must have clear top-1 margins along its
/// output.
#[cfg(not(target_os = "macos"))]
fn seam_vulkan_matches_cpu(path: &std::path::Path, prompt: &str, n: usize) {
    seam_vulkan_matches_cpu_cfg(path, prompt, n, |_| {});
}

/// [`seam_vulkan_matches_cpu`] on an explicit engine configuration — for the tier knobs whose
/// numerics have to be scored against the CPU oracle (the `gemm.i8_coopmat_q8` measurement kernel).
#[cfg(not(target_os = "macos"))]
fn seam_vulkan_matches_cpu_cfg(
    path: &std::path::Path,
    prompt: &str,
    n: usize,
    f: impl FnOnce(&mut infr_llama::EngineConfig),
) {
    let model = model_cfg(path, f);
    let rendered = model
        .render_chat_at(prompt, Some(fixed_chat_time()))
        .expect("render chat");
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

fn gemma3_1b() -> Option<PathBuf> {
    find_gguf("unsloth/gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q4_K_M.gguf")
}

fn llama32_1b() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_LLAMA") {
        return Some(PathBuf::from(p));
    }
    find_gguf(
        "unsloth/Llama-3.2-1B-Instruct-GGUF",
        "Llama-3.2-1B-Instruct-Q8_0.gguf",
    )
}

/// A fixed instant (2026-11-19 12:00:00 UTC; the same instant as `PROMPT_TIME` in
/// `cpu_act_quant.rs`, another test crate) for `render_chat_at`, so chat templates that stamp
/// `strftime_now`'s date into their system block (Llama-3.x's `Today Date:` line) render the same
/// prompt every day.
fn fixed_chat_time() -> std::time::SystemTime {
    std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_795_089_600)
}

#[test]
fn golden_chat_prompt_uses_the_pinned_clock() {
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
    const NE: usize = 64;
    const NFF: usize = 128;
    const N_HEAD: usize = 2;
    const N_KV: usize = 2;
    const HD: usize = NE / N_HEAD;
    const VOCAB: usize = 32;
    let k = |key: &str| format!("llama.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let model_def = SyntheticModel {
        meta: vec![
            ("general.architecture".into(), Meta::Str("llama".into())),
            u("block_count", 1),
            u("context_length", 128),
            u("embedding_length", NE),
            u("feed_forward_length", NFF),
            u("attention.head_count", N_HEAD),
            u("attention.head_count_kv", N_KV),
            u("rope.dimension_count", HD),
            (k("rope.freq_base"), Meta::F32(1.0e4)),
            (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
            ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
            (
                "tokenizer.ggml.tokens".into(),
                Meta::StrArr(
                    (0..VOCAB)
                        .map(|i| char::from(b'!' + i as u8).to_string())
                        .collect(),
                ),
            ),
            ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
            ("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)),
            ("tokenizer.ggml.eos_token_id".into(), Meta::U32(0)),
            ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
            (
                "tokenizer.chat_template".into(),
                Meta::Str("{{ strftime_now('%Y-%m-%d') }}:{{ messages[0].content }}".into()),
            ),
        ],
        tensors: vec![
            TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(1.0)),
            TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
            TensorSpec::new("blk.0.attn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new("blk.0.ffn_norm.weight", vec![NE], Fill::Gain),
            TensorSpec::new(
                "blk.0.attn_q.weight",
                vec![NE, N_HEAD * HD],
                Fill::Rand(0.3),
            ),
            TensorSpec::new("blk.0.attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new("blk.0.attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new(
                "blk.0.attn_output.weight",
                vec![N_HEAD * HD, NE],
                Fill::Rand(0.2),
            ),
            TensorSpec::new("blk.0.ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.2)),
            TensorSpec::new("blk.0.ffn_up.weight", vec![NE, NFF], Fill::Rand(0.2)),
            TensorSpec::new("blk.0.ffn_down.weight", vec![NFF, NE], Fill::Rand(0.1)),
        ],
    };
    let gguf = TempGguf::write("cpu-backend-golden-clock", &model_def);
    let model = model_default(gguf.path());

    let expected_date =
        infr_plat::localtime::strftime_local("%Y-%m-%d", fixed_chat_time()).expect("strftime");
    let epoch_date =
        infr_plat::localtime::strftime_local("%Y-%m-%d", std::time::UNIX_EPOCH).expect("strftime");
    assert_ne!(expected_date, epoch_date);

    let got = render_golden_chat(&model, "hi");
    assert_eq!(got, format!("{expected_date}:hi"));
    assert_ne!(
        got,
        model
            .render_chat_at("hi", Some(std::time::UNIX_EPOCH))
            .expect("render epoch")
    );
}

fn smollm3_3b() -> Option<PathBuf> {
    find_gguf("unsloth/SmolLM3-3B-GGUF", "SmolLM3-3B-Q4_K_M.gguf")
}

/// How many record-once decode recordings a short Vulkan session generation on `path` made, and
/// how many tokens it decoded. One recording for the whole decode is the replay path; one per
/// decoded token is a plan compiled per token on a graph the backend could have replayed; none is
/// a decode the backend never replays.
#[cfg(not(target_os = "macos"))]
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

fn ernie4_5_03b() -> Option<PathBuf> {
    find_gguf(
        "unsloth/ERNIE-4.5-0.3B-PT-GGUF",
        "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
    )
}

#[cfg(not(target_os = "macos"))]
fn ernie4_5_03b_f16() -> Option<PathBuf> {
    find_gguf(
        "unsloth/ERNIE-4.5-0.3B-PT-GGUF",
        "ERNIE-4.5-0.3B-PT-F16.gguf",
    )
}

fn ernie4_5_21b_a3b() -> Option<PathBuf> {
    find_gguf(
        "unsloth/ERNIE-4.5-21B-A3B-PT-GGUF",
        "ERNIE-4.5-21B-A3B-PT-Q4_K_M.gguf",
    )
}

fn qwen35_08b() -> Option<PathBuf> {
    find_gguf("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf")
}

fn lfm3_17b() -> Option<PathBuf> {
    find_gguf("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-Q4_K_M.gguf")
}

#[cfg(not(target_os = "macos"))]
fn lfm3_17b_f16() -> Option<PathBuf> {
    find_gguf("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-F16.gguf")
}

fn qwen3moe_30b() -> Option<PathBuf> {
    find_gguf("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q4_K_M.gguf")
}

/// Whole-vector cosine similarity (f64 accumulation) — used by the CPU/Vulkan cross-backend
/// logits checks in the model modules.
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

/// The top-`k` (token id, logit) pairs of a vocab-sized logits row, for a human-readable print.
fn top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    idx.truncate(k);
    idx.into_iter().map(|i| (i, logits[i])).collect()
}

mod bitnet;
mod deepseek;
#[cfg(not(target_os = "macos"))]
mod dense_stream;
mod diffusion_gemma;
mod ernie;
mod gemma;
mod kv;
mod lfm3;
mod llama;
mod llama4;
mod llama_dump;
#[cfg(target_os = "macos")]
mod metal;
mod mistral3;
mod mtp;
#[cfg(not(target_os = "macos"))]
mod multi_gpu;
mod paging_cpu;
mod qwen3;
mod qwen35;
mod qwen3moe;
mod rows;
mod tokenizer;
