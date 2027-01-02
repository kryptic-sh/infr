//! [`SeamModel`]: the loaded model, without weights on any device, and what its backends share.
//! Each backend's sessions and generations are in the module named for it (`cpu`, `vulkan`,
//! `metal`, `multi_gpu`); `ctx_fit` sizes the Vulkan context, `forced` holds the raw-logit entry
//! points, `spec` speculative decoding.
use crate::*;
use anyhow::{Context, Result, anyhow};
use infr_chat::{render_chat_jinja_with, render_chat_user_with_at};
use infr_core::DType;
#[cfg(any(vulkan_backend, metal_backend))]
use infr_core::backend::Backend;
use infr_cpu::CpuBackend;
use infr_gguf::Gguf;
use std::path::Path;
use tknz::{TokenId, Tokenizer};

mod bench;
mod cpu;
mod cpu_session;
#[cfg(vulkan_backend)]
mod ctx_fit;
mod diffusion_gemma;
mod drafter;
mod forced;
#[cfg(metal_backend)]
mod metal;
#[cfg(vulkan_backend)]
mod multi_gpu;
mod reply;
mod spec;
#[cfg(vulkan_backend)]
mod vulkan;
pub use bench::{BENCH_TEXT_BUILTIN, BenchWorkload};
pub use cpu_session::CpuSession;
#[cfg(all(test, vulkan_backend))]
use ctx_fit::{PreloadHeld, PreloadRetake, explicit_ctx_rung};
pub use diffusion_gemma::DiffusionGemmaSession;
pub use drafter::{
    DflashCpuSession, DflashDraftOutput, DflashSession, Eagle3CpuSession, Eagle3Session,
    Eagle3StepOutput, Gemma4AssistantCpuSession, Gemma4AssistantSession, Gemma4AssistantStepOutput,
};
#[cfg(metal_backend)]
pub use metal::DenseMetalSession;
#[cfg(vulkan_backend)]
pub use multi_gpu::MultiGpuVulkanSession;
#[cfg(metal_backend)]
pub use spec::MetalSpecTarget;
#[cfg(vulkan_backend)]
pub use spec::VulkanSpecTarget;
#[cfg(test)]
use spec::residual_dist;
pub use spec::{
    CpuSpecTarget, DflashDrafter, DraftProposal, Eagle3Drafter, Gemma4AssistantDrafter,
    ModelDrafter, PromptLookupDrafter, SpecDrafter, SpecStats, SpecTarget, SpecializedDrafter,
    generate_spec_core, spec_accept, spec_accept_stochastic, validate_specialized_draft,
};
#[cfg(all(test, vulkan_backend))]
use vulkan::open_backend;
#[cfg(vulkan_backend)]
pub use vulkan::{DenseVulkanSession, VulkanSessionPins};

/// The placement/dispatch choices a Vulkan bench run actually settled on — reported next to the
/// throughput figure by `SeamModel::bench_vulkan`'s caller.
///
/// **Why a throughput number is not interpretable without this.** Three of the inputs are decided
/// at RUN time rather than by the shape being measured: the prefill chunk comes off the placement
/// ladder (`crate::seam::ubatch_rows`, which placement or the post-load re-clamp may pin below
/// the default), the submit cap is latched from a wall-clock sample of the first slow forward
/// (`VulkanBackend::observe_forward`), and the expert placement is decided once from the first
/// load's VRAM reading (a run that pages its experts is several times slower —
/// `docs/internals/disk-streaming.md` §3.8).
/// The first two change how the same graph is executed while leaving the dispatched KERNELS
/// byte-identical, so neither is visible in `INFR_PROF_OPS`; the expert placement changes the
/// kernels too. A run that differs in any of them looks like unexplained variance. Printing them
/// makes an old number attributable and an A/B checkable — if the two legs disagree here, they did
/// not measure the same thing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BenchPlacement {
    /// Prefill chunk height in rows, as the prefill loop and the activation reserve saw it.
    pub ubatch: usize,
    /// The height came from the user (`-u` / `INFR_UBATCH`), not from the placement ladder.
    pub ubatch_pinned: bool,
    /// Element dtype the session actually built for its K cache (`f16`, `q8_0`, `turbo3`, ...),
    /// whether chosen explicitly (`kv.type_k`) or defaulted to f16.
    pub kv_k: DType,
    /// Element dtype the session actually built for its V cache (`f16`, `q8_0`, `turbo3`, ...),
    /// independent of [`kv_k`](Self::kv_k).
    pub kv_v: DType,
    /// The submit splitter's cap on dispatches per submit in the timed phase (decode's cap when
    /// only decode was timed, else prefill's); `0` = unlimited (every healthy discrete GPU), which
    /// does not stop an early submit of a forward. Anything else means the submit splitter armed
    /// during this run, or started armed.
    pub submit_cap: usize,
    /// Expert layers this run pages through the VRAM pager; `0` = every expert layer resident.
    /// Read off the backend's live pager session, not from a fresh placement decision: a warm load
    /// makes no new decision, and a fresh `0` there would label a paged run "all resident".
    pub experts_paged: usize,
    /// Expert layers the model has (`0` for a dense model) — the denominator of
    /// `experts paged N/M`, from `crate::seam::moe_expert_layers`.
    pub expert_layers: usize,
    /// The time each rep waited with no GPU work before it, zero unless one was asked for.
    pub rep_pause: std::time::Duration,
}

/// Which multi-GPU split a Vulkan benchmark ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchMultiMode {
    /// Layer split (`multi.pipeline` / `INFR_PIPELINE`).
    Pipeline,
    /// Intra-op weight sharding (`multi.tensor_parallel` / `INFR_TENSOR_PARALLEL`).
    TensorParallel,
    /// MoE expert sharding (`multi.expert_parallel` / `INFR_EXPERT_PARALLEL`).
    ExpertParallel,
}

impl BenchMultiMode {
    /// Short human-readable / JSON name of the split mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pipeline => "pipeline",
            Self::TensorParallel => "tensor_parallel",
            Self::ExpertParallel => "expert_parallel",
        }
    }

    /// Environment variable name for diagnostics (matching `infr run`).
    pub const fn env_var(self) -> &'static str {
        match self {
            Self::Pipeline => "INFR_PIPELINE",
            Self::TensorParallel => "INFR_TENSOR_PARALLEL",
            Self::ExpertParallel => "INFR_EXPERT_PARALLEL",
        }
    }

    /// Model kind this split serves, for diagnostics (matching `infr run`).
    pub const fn model_kind(self) -> &'static str {
        match self {
            Self::Pipeline | Self::TensorParallel => "dense",
            Self::ExpertParallel => "MoE",
        }
    }
}

/// Multi-GPU split metadata for a benchmark run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchMulti {
    /// Which split mode ran (`pipeline`, `tensor_parallel`, or `expert_parallel`).
    pub mode: BenchMultiMode,
    /// Physical Vulkan device indices in rank/stage order (e.g. `[0, 1]`).
    pub devices: Vec<usize>,
    /// Whether P2P dma-buf transfer was enabled in config (`multi.*_p2p`).
    pub p2p: bool,
}

impl BenchMulti {
    /// Resolve the active `[multi]` split from `ec`, using the same precedence as `infr run`:
    /// `pipeline` > `tensor_parallel` > `expert_parallel`.
    pub fn from_cfg(ec: &crate::EngineConfig) -> Option<Self> {
        if let Some(devices) = ec.multi.pipeline.as_deref() {
            return Some(Self {
                mode: BenchMultiMode::Pipeline,
                devices: devices.to_vec(),
                p2p: ec.multi.pipeline_p2p,
            });
        }
        if let Some(devices) = ec.multi.tensor_parallel.as_deref() {
            return Some(Self {
                mode: BenchMultiMode::TensorParallel,
                devices: devices.to_vec(),
                p2p: ec.multi.tp_p2p,
            });
        }
        ec.multi.expert_parallel.as_deref().map(|devices| Self {
            mode: BenchMultiMode::ExpertParallel,
            devices: devices.to_vec(),
            p2p: ec.multi.ep_p2p,
        })
    }

    /// Validate this split's device list: `pipeline` and `tensor_parallel` require at least 2
    /// devices; `expert_parallel` requires at least 1 device.
    pub fn validate(&self) -> Result<()> {
        let min = match self.mode {
            BenchMultiMode::Pipeline | BenchMultiMode::TensorParallel => 2,
            BenchMultiMode::ExpertParallel => 1,
        };
        if self.devices.len() < min {
            anyhow::bail!(
                "multi.{} ({}) requires at least {min} {}, got {}",
                self.mode.as_str(),
                self.mode.env_var(),
                if min == 1 { "device" } else { "devices" },
                self.devices.len(),
            );
        }
        Ok(())
    }

    /// Resolve and validate the active `[multi]` split from `ec`.
    ///
    /// Unlike [`from_cfg`](Self::from_cfg), this refuses conflicting `[multi]` modes (more than
    /// one of `pipeline`, `tensor_parallel`, `expert_parallel` set at once) and invalid device
    /// counts (`< 2` for `pipeline` / `tensor_parallel`, `< 1` for `expert_parallel`).
    pub fn resolve(ec: &crate::EngineConfig) -> Result<Option<Self>> {
        let mut active = Vec::new();
        if ec.multi.pipeline.is_some() {
            active.push("multi.pipeline (INFR_PIPELINE)");
        }
        if ec.multi.tensor_parallel.is_some() {
            active.push("multi.tensor_parallel (INFR_TENSOR_PARALLEL)");
        }
        if ec.multi.expert_parallel.is_some() {
            active.push("multi.expert_parallel (INFR_EXPERT_PARALLEL)");
        }
        if active.len() > 1 {
            anyhow::bail!(
                "cannot combine multiple [multi] modes ({}); choose one of multi.pipeline \
                 (INFR_PIPELINE), multi.tensor_parallel (INFR_TENSOR_PARALLEL), or \
                 multi.expert_parallel (INFR_EXPERT_PARALLEL)",
                active.join(", ")
            );
        }
        match Self::from_cfg(ec) {
            Some(m) => {
                m.validate()?;
                Ok(Some(m))
            }
            None => Ok(None),
        }
    }

    /// Short human-readable summary, e.g. `"pipeline Vulkan0,Vulkan1"` (with `", p2p=off"` when
    /// P2P is disabled).
    pub fn summary(&self) -> String {
        let devs = self
            .devices
            .iter()
            .map(|d| format!("Vulkan{d}"))
            .collect::<Vec<_>>()
            .join(",");
        let p2p = if self.p2p { "" } else { ", p2p=off" };
        format!("{} {devs}{p2p}", self.mode.as_str())
    }

    /// Human-readable tag for `infr bench` text output, e.g. `" [pipeline Vulkan0,Vulkan1]"`
    /// (with `", p2p=off"` when P2P is disabled).
    pub fn bench_tag(&self) -> String {
        format!(" [{}]", self.summary())
    }
}

/// The resolved device a benchmark ran on, reported in `infr bench --json`.
///
/// Fields that do not apply to a backend (such as `driver_name` on Metal, or everything other
/// than `backend` on CPU) are `None`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchDevice {
    /// Physical device index (`VulkanN` index on single-device Vulkan; `None` on multi-GPU,
    /// Metal, and CPU).
    pub index: Option<usize>,
    /// Reported device name (`VkPhysicalDeviceProperties::deviceName` on Vulkan, joined with
    /// `" + "` on multi-GPU, `MTLDevice.name` on Metal; `None` on CPU).
    pub name: Option<String>,
    /// Short vendor name (`"amd"`, `"intel"`, `"nvidia"`, `"other"` on Vulkan, matching
    /// `DeviceFacts::vendor()`; `None` on Metal and CPU).
    pub vendor: Option<String>,
    /// Backend name: `"Vulkan"`, `"Metal"`, or `"CPU"`.
    pub backend: &'static str,
    /// Driver identifier (e.g. `"MESA_RADV"`, `"AMD_PROPRIETARY"` on Vulkan; `None` when
    /// unreported or not applicable).
    pub driver_name: Option<String>,
    /// Driver version hex string matching `infr tune show --json` (e.g. `"0x6803001"` on
    /// Vulkan; `None` on Metal and CPU).
    pub driver_version: Option<String>,
    /// Multi-GPU split metadata when `[multi]` was active; `None` on single-device runs.
    pub multi: Option<BenchMulti>,
}

impl BenchDevice {
    /// Device description for a CPU bench run.
    pub fn cpu() -> Self {
        Self {
            index: None,
            name: None,
            vendor: None,
            backend: "CPU",
            driver_name: None,
            driver_version: None,
            multi: None,
        }
    }

    /// Device description for a Vulkan bench run, read from `vk`'s resolved `DeviceFacts` and
    /// bound snapshot index.
    #[cfg(vulkan_backend)]
    pub fn vulkan(vk: &infr_vulkan::VulkanBackend) -> Self {
        let facts = &vk.tuning_report().device;
        Self {
            index: Some(vk.device_index()),
            name: Some(facts.name.clone()),
            vendor: Some(facts.vendor().to_string()),
            backend: "Vulkan",
            driver_name: facts.driver.clone(),
            driver_version: Some(format!("{:#x}", facts.driver_version)),
            multi: None,
        }
    }

    /// Device description for a multi-GPU Vulkan bench run, aggregating the resolved
    /// `DeviceFacts` of each physical device in `backends`.
    #[cfg(vulkan_backend)]
    pub fn vulkan_multi(multi: BenchMulti, backends: &[&infr_vulkan::VulkanBackend]) -> Self {
        let facts: Vec<_> = backends
            .iter()
            .map(|vk| &vk.tuning_report().device)
            .collect();
        let index = if backends.len() == 1 {
            Some(backends[0].device_index())
        } else {
            None
        };
        let name = if facts.is_empty() {
            None
        } else {
            Some(
                facts
                    .iter()
                    .map(|f| f.name.as_str())
                    .collect::<Vec<_>>()
                    .join(" + "),
            )
        };
        let vendor = facts.first().map(|first| {
            let v0 = first.vendor();
            if facts.iter().all(|f| f.vendor() == v0) {
                v0.to_string()
            } else {
                facts
                    .iter()
                    .map(|f| f.vendor())
                    .collect::<Vec<_>>()
                    .join("+")
            }
        });
        let driver_name = facts.first().and_then(|first| {
            let d0 = first.driver.as_deref()?;
            facts
                .iter()
                .all(|f| f.driver.as_deref() == Some(d0))
                .then(|| d0.to_string())
        });
        let driver_version = facts.first().and_then(|first| {
            let v0 = first.driver_version;
            facts
                .iter()
                .all(|f| f.driver_version == v0)
                .then(|| format!("{v0:#x}"))
        });
        Self {
            index,
            name,
            vendor,
            backend: "Vulkan",
            driver_name,
            driver_version,
            multi: Some(multi),
        }
    }

    /// Device description for a Metal bench run, carrying the Metal device's reported name.
    pub fn metal(name: impl Into<String>) -> Self {
        Self {
            index: None,
            name: Some(name.into()),
            vendor: None,
            backend: "Metal",
            driver_name: None,
            driver_version: None,
            multi: None,
        }
    }
}

/// Monotonic per-process identifier for each loaded or mutated [`SeamModel`] instance, so a
/// [`crate::residency::Residency`] resident never confuses two distinct model instances or a
/// clean model with one that had a defect planted into it via [`SeamModel::plant`].
static NEXT_MODEL_INSTANCE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_model_instance_id() -> u64 {
    NEXT_MODEL_INSTANCE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// A **GPU-free** model for the CPU reference backend. Holds only what the agnostic CPU compute
/// graph needs — the parsed [`Config`], the host f32 token embeddings (for the gather + tied lm
/// head), the tokenizer, and the gemma4 E2B per-layer-embd tensors. No `VulkanBackend`, no VRAM,
/// no weight upload: the projection weights are streamed straight from the kept-open GGUF mmap at
/// forward time. Dense Qwen3/Llama, Gemma 3, Gemma 4 (dense + E2B), qwen3moe, and qwen35
/// (`MixerW::DeltaNet`) all drive this same struct.
pub struct SeamModel {
    instance_id: u64,
    gguf: Gguf,
    cfg: Config,
    /// The ENGINE configuration every seam path this model drives reads its knobs from —
    /// `kv.*`, `spec.*`, `sampling.*`, `multi.*`, `device.ubatch*`, `paging.cache`, the seam's
    /// `prof.*` diagnostics — held for the model's whole life and BORROWED at each read site.
    /// Shared by `Arc` into every backend and session this model opens — one configuration per
    /// process, exactly the scope the config migration settled on.
    ///
    /// Always HANDED in: [`SeamModel::load_with`] is the only constructor. The transitional
    /// `load()` — which built one from the environment for callers that had none — is gone;
    /// every caller in the tree (CLI commands, benches, tests) has a `Config` to give, and a
    /// library caller that wants today's defaults writes `Arc::new(EngineConfig::default())`
    /// rather than silently inheriting the developer's shell.
    ecfg: std::sync::Arc<crate::EngineConfig>,
    /// Host f32 token-embedding table — materialized LAZILY (see [`SeamModel::token_embd`]).
    /// Dequantizing it eagerly at load cost ~4s and ~3.1 GiB of RSS on Qwen3-14B (a 151936×5120
    /// Q4_K table blown up to f32) for every load, while the GPU/Metal dense path never reads it:
    /// those upload `token_embd.weight` to the device in its NATIVE dtype and gather on-device.
    /// Only the host-gather consumers (MTP heads, the DiffusionGemma SC soft-embed, the CPU
    /// runner) touch it, so they pay for it, and only on first use.
    token_embd: std::sync::OnceLock<Vec<f32>>,
    per_layer_embd: Option<PerLayerEmbd>,
    tokenizer: Tokenizer,
    /// Override chat template loaded once at load from `ecfg.chat.template_file`, if set.
    chat_template: Option<String>,
    /// The CPU backend and the weights bound for it, kept between CPU generations (see
    /// [`crate::seam::CpuResident`] and [`SeamModel::with_cpu`]).
    cpu: std::sync::Mutex<CpuSlot>,
}

/// Where a [`SeamModel`] keeps its CPU resident between generations.
#[derive(Default)]
struct CpuSlot {
    /// The model's resident, when no generation has it out. `None` before the first generation,
    /// while one runs, and after one whose cold init did not get as far as binding.
    resident: Option<crate::seam::CpuResident>,
    /// A generation has the model's own resident out (taken from `resident`, or opened because
    /// there was none and nobody else had one out). A generation that starts meanwhile opens a
    /// resident of its own, which is never put back: it was sized while the model's own was
    /// still allocated, so its paged arena may be smaller or absent.
    out: bool,
    /// Residents opened for this model, the model's own and every overflow one.
    #[cfg(test)]
    opened: usize,
}

/// The conversation SLOTS a persistent GPU seam session, or the CPU chat ([`CpuSession`], whose
/// slots differ in size), owns: up to `INFR_KV_SLOTS` (default 4)
/// [`crate::seam::SeamKv`]s — each a KV cache + the token ids materialized in it, all
/// sharing one weight upload (`Arc<SeamWeights>`). Per request the best-prefix slot is picked: a
/// prompt that EXTENDS a slot's cache continues it (the classic next-turn suffix prefill); a
/// prompt that diverges early (a different conversation) forks a fresh slot and SEEDS it with the
/// longest shared prefix (e.g. a common system prompt) via a device-side KV copy instead of
/// re-prefilling it; when all slots are taken the LRU one is recycled. Single-conversation
/// callers (run/bench/spec drivers) stay on one slot. Backend-agnostic: fork and seed go through
/// `&dyn Backend` (`copy_buffer` is the seeding primitive), so the Vulkan and Metal sessions
/// share this policy verbatim.
pub(crate) struct SlotPool {
    pub(crate) slots: Vec<Option<crate::seam::SeamKv>>,
    last_used: Vec<u64>,
    /// Per slot, the tenant whose request last wrote its cached tokens
    /// ([`visible_score`]); `None` is the shared, untenanted cache.
    tenants: Vec<Option<u32>>,
    tick: u64,
}

/// A slot's prefix score as the request of `tenant` may use it: the slot's cached tokens are
/// visible only to the tenant they were written under (`None` is the one shared, untenanted cache),
/// so another tenant's slot offers nothing to continue or to seed from.
pub(crate) fn visible_score(slot_tenant: Option<u32>, tenant: Option<u32>, score: usize) -> usize {
    if slot_tenant == tenant { score } else { 0 }
}

/// Pure continuation-slot selection (the "this conversation continuing" arm of [`SlotPool::pick`],
/// and the twin of [`crate::parallel`]'s `pick_continuation`). Given `(slot_idx, prefix_score,
/// cached_len)` per candidate slot and `prompt_len`, pick the qualifying slot with the LONGEST
/// reusable prefix — a slot qualifies when the prompt EXTENDS its cache (`score == cached_len`) or
/// EQUALS it (`score == prompt_len`), and its score is positive. Returns the winning `slot_idx`, or
/// `None` if no slot qualifies. Handing out the shorter of two prefix-matching slots (the old
/// `find`-first behavior) is merely correct — the runner just re-prefills more suffix than needed.
///
/// Split out as a pure fn so this decision is unit-testable without a live backend / KV slots.
fn pick_continuation(
    candidates: impl IntoIterator<Item = (usize, usize, usize)>,
    prompt_len: usize,
) -> Option<usize> {
    candidates
        .into_iter()
        .filter(|&(_, score, cached)| score > 0 && (score == cached || score == prompt_len))
        .max_by_key(|&(_, score, _)| score)
        .map(|(idx, _, _)| idx)
}

/// How a backend opens and sizes the slots [`SlotPool::pick_with`] hands out.
trait SlotRoom {
    /// A further slot beside `slots`, on the weights of `src`, one of them. An error recycles the
    /// least recently used one.
    fn open(
        &mut self,
        src: &crate::seam::SeamKv,
        slots: &[Option<crate::seam::SeamKv>],
        be: &dyn infr_core::backend::Backend,
        cfg: &crate::Config,
    ) -> Result<crate::seam::SeamKv>;

    /// Make slot `i` of `slots` able to hold the request: called on the slot picked, once it is
    /// the request's tenant's and before anything is seeded into it. It may empty other slots
    /// (never move them).
    fn fit(
        &mut self,
        _be: &dyn infr_core::backend::Backend,
        _cfg: &crate::Config,
        _slots: &mut [Option<crate::seam::SeamKv>],
        _last_used: &[u64],
        _i: usize,
        _prompt: &[u32],
    ) {
    }
}

/// Slots of one size, the context the session was opened with: a GPU session's.
#[cfg(any(vulkan_backend, metal_backend, test))]
struct SameSize;

#[cfg(any(vulkan_backend, metal_backend, test))]
impl SlotRoom for SameSize {
    fn open(
        &mut self,
        src: &crate::seam::SeamKv,
        _slots: &[Option<crate::seam::SeamKv>],
        be: &dyn infr_core::backend::Backend,
        cfg: &crate::Config,
    ) -> Result<crate::seam::SeamKv> {
        src.fork(be, cfg)
    }
}

/// A persistent seam session: the backend it owns, the conversation `SlotPool`, and the context
/// window its generations are sized to.
///
/// `B` is the backend (it is only ever passed to the seam as `&dyn Backend`, so no bound is needed
/// here); `X` is per-backend extension state — `()` where a backend needs none (Metal),
/// Vulkan's per-session placement pins (`crate::seam::PlacementPins`) otherwise. Each backend names
/// its own concrete pairing through a type alias (`DenseVulkanSession`, `DenseMetalSession`)
/// so every call site is unchanged.
pub struct DenseSession<B, X = ()> {
    #[cfg_attr(
        not(any(vulkan_backend, metal_backend)),
        allow(dead_code, reason = "only read by GPU sessions and tests")
    )]
    pub(crate) be: B,
    pub(crate) pool: SlotPool,
    #[cfg_attr(
        not(any(vulkan_backend, metal_backend)),
        allow(dead_code, reason = "only read by GPU sessions and tests")
    )]
    pub(crate) max_ctx: usize,
    /// The ENGINE configuration this session was OPENED with — cloned from the [`SeamModel`] that
    /// opened it, so every later call on the session (which must agree with the buffers placement
    /// sized) reads exactly the values the placement decided on. Read as [`Self::cfg`]; never
    /// cloned per token (R6).
    pub(crate) cfg: std::sync::Arc<crate::EngineConfig>,
    /// Backend-specific extension state (see the struct doc); `()` for the backends with none.
    #[cfg_attr(
        not(vulkan_backend),
        allow(dead_code, reason = "only read by Vulkan session pins")
    )]
    pub(crate) ext: X,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<B, X> DenseSession<B, X> {
    /// Forget every slot's materialized tokens (buffers and the weight upload stay) — discards a
    /// warmup generation so the first real prompt starts from clean slots. The ONE implementation
    /// every backend's session shares (it is pure `SlotPool` policy — no device involvement).
    pub fn reset_cache(&mut self) {
        self.pool.reset_cache();
    }

    /// The engine configuration this session runs on (see the `cfg` field) — what the seam runner
    /// and every session-driven path read their knobs from instead of the process environment.
    pub fn cfg(&self) -> &std::sync::Arc<crate::EngineConfig> {
        &self.cfg
    }

    /// Refresh `self.max_ctx` from the slot's allocated KV cache — the authority after cold init
    /// may have re-clamped the window against live free memory
    /// (`crate::seam::reclamp_ctx_to_live_room`). Call unconditionally after a runner invocation
    /// (even on `Err`) because cold init stores `SeamKv` before the prompt-fit check and decode.
    #[cfg(any(vulkan_backend, metal_backend, test))]
    pub(crate) fn refresh_max_ctx(&mut self, slot: usize) {
        if let Some(kv) = self.pool.slots[slot].as_ref() {
            self.max_ctx = kv.max_ctx();
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SlotPool {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            last_used: Vec::new(),
            tenants: Vec::new(),
            tick: 0,
        }
    }

    /// Drop every slot that does not run on `bound`'s weights: all of them where none are bound.
    fn retain_on(&mut self, bound: Option<&crate::seam::weights::BoundWeights>) {
        for s in &mut self.slots {
            if !s
                .as_ref()
                .is_some_and(|kv| bound.is_some_and(|b| kv.shares(b)))
            {
                *s = None;
            }
        }
    }

    /// Forget every slot's materialized tokens (buffers and the weight upload stay) — discards a
    /// warmup generation so the first real prompt starts from clean slots.
    fn reset_cache(&mut self) {
        for s in self.slots.iter_mut().flatten() {
            s.reset();
        }
    }

    /// The single-conversation slot (the bench/spec drivers, which manage one token stream and
    /// never contend): slot 0, created empty on first use.
    #[cfg(metal_backend)]
    fn single(&mut self) -> &mut Option<crate::seam::SeamKv> {
        if self.slots.is_empty() {
            self.slots.push(None);
            self.last_used.push(self.tick);
            self.tenants.push(None);
        }
        &mut self.slots[0]
    }

    /// Pick (and prepare) the slot for `prompt`; returns its index. See the struct doc for the
    /// policy. A freshly created slot is `None` — the runner's first call uploads the weights.
    ///
    /// This best-prefix choice is prefix-OPTIMAL for a real per-position KV cache (dense/
    /// attention arches): the picked slot always has the longest reusable prefix. For qwen35
    /// (gated-DeltaNet: an append-only recurrent summary, not a per-position cache — see the
    /// no-rewind rule in `seam::generate_dense_backend`) a `prefix_score` match is only
    /// scored on shared TOKENS, not on whether the state can actually rewind to it — so the pick
    /// here is merely CORRECT, not necessarily optimal: the runner independently re-checks EXACT
    /// extension (`prompt` extends `cached` verbatim) before reusing the slot's state, and
    /// zero-resets it otherwise. A suboptimal pick for qwen35 just costs an extra full
    /// re-prefill; it can never reuse a wrong recurrent state.
    #[cfg(any(vulkan_backend, metal_backend, test))]
    pub(crate) fn pick(
        &mut self,
        be: &dyn infr_core::backend::Backend,
        cfg: &crate::Config,
        ec: &crate::EngineConfig,
        prompt: &[u32],
        tenant: Option<u32>,
    ) -> Result<usize> {
        self.pick_with(be, cfg, ec, prompt, tenant, &mut SameSize)
    }

    /// [`Self::pick`] for a backend whose slots `room` opens and sizes.
    fn pick_with(
        &mut self,
        be: &dyn infr_core::backend::Backend,
        cfg: &crate::Config,
        ec: &crate::EngineConfig,
        prompt: &[u32],
        tenant: Option<u32>,
        room: &mut dyn SlotRoom,
    ) -> Result<usize> {
        // Seeding shorter prefixes than this isn't worth the copy submit.
        const MIN_SEED: usize = 16;
        let max_slots: usize = ec.kv.slots;
        self.tick += 1;
        if self.slots.is_empty() {
            self.slots.push(None);
            self.last_used.push(self.tick);
            self.tenants.push(tenant);
            return Ok(0);
        }
        // What `tenant` may reuse of slot `i`, read from the pool as it is NOW: a fork below grows
        // it, so nothing here may hold a copy of the tenants taken before.
        fn score(
            tenants: &[Option<u32>],
            slots: &[Option<crate::seam::SeamKv>],
            i: usize,
            prompt: &[u32],
            tenant: Option<u32>,
        ) -> usize {
            visible_score(
                tenants[i],
                tenant,
                slots[i].as_ref().map_or(0, |s| s.prefix_score(prompt)),
            )
        }
        // A slot whose cache the prompt EXTENDS (or equals) is this conversation continuing — pick
        // the one with the LONGEST reusable prefix, not merely the first (see `pick_continuation`).
        let cont = pick_continuation(
            (0..self.slots.len()).filter_map(|i| {
                self.slots[i].as_ref().map(|s| {
                    (
                        i,
                        score(&self.tenants, &self.slots, i, prompt, tenant),
                        s.cached_len(),
                    )
                })
            }),
            prompt.len(),
        );
        if let Some(i) = cont {
            self.last_used[i] = self.tick;
            room.fit(be, cfg, &mut self.slots, &self.last_used, i, prompt);
            return Ok(i);
        }
        // Different conversation: the best shared prefix (if any) seeds the slot we hand out.
        let (best_i, best_s) = (0..self.slots.len())
            .map(|i| (i, score(&self.tenants, &self.slots, i, prompt, tenant)))
            .max_by_key(|&(_, s)| s)
            .unwrap();
        // An EMPTY slot (freshly created, or reset — e.g. by the warmup discard) holds no cached
        // prefix worth keeping, so reusing it can never lose another conversation's KV. Prefer it
        // (LRU first) over forking: forking here would permanently strand a whole full-ctx KV
        // allocation per process (every `infr run` / first serve request pays one otherwise).
        let empty = (0..self.slots.len())
            .filter(|&i| self.slots[i].as_ref().is_none_or(|s| s.cached_len() == 0))
            .min_by_key(|&i| self.last_used[i]);
        let target = if let Some(i) = empty {
            i
        } else if self.slots.len() < max_slots {
            // Fork a fresh slot off any initialized one (shared weights, own KV). A fork that
            // fails the VRAM budget (each slot is a whole max_ctx KV cache — on a big model one
            // slot can own most of free VRAM) degrades to recycling the LRU slot instead of
            // failing the request: correctness is identical (the slot re-prefills from scratch),
            // only cross-conversation KV reuse is lost.
            let src = self
                .slots
                .iter()
                .flatten()
                .next()
                .expect("pick_slot: no initialized slot to fork from");
            match room.open(src, &self.slots, be, cfg) {
                Ok(fresh) => {
                    self.slots.push(Some(fresh));
                    self.last_used.push(self.tick);
                    self.tenants.push(tenant);
                    self.slots.len() - 1
                }
                Err(e) => {
                    tracing::warn!(
                        "kv slots: fork of a {}th slot failed ({e}); recycling the LRU slot \
                         instead (fewer concurrent conversations keep their KV)",
                        self.slots.len() + 1,
                    );
                    (0..self.slots.len())
                        .min_by_key(|&i| self.last_used[i])
                        .unwrap()
                }
            }
        } else {
            // Recycle the least-recently-used slot.
            (0..self.slots.len())
                .min_by_key(|&i| self.last_used[i])
                .unwrap()
        };
        // Before anything is seeded into it or prefilled over it: a slot another tenant filled
        // gives up its tokens now, so no later step (a failed seed, the runner's own prefix match)
        // can reuse them for this request. Without tenants every slot has the same one.
        if self.tenants[target] != tenant {
            if let Some(kv) = self.slots[target].as_mut() {
                kv.reset();
            }
            self.tenants[target] = tenant;
        }
        self.last_used[target] = self.tick;
        room.fit(be, cfg, &mut self.slots, &self.last_used, target, prompt);
        // Give the slot the shared prefix (system prompt etc.) via device-side KV copy —
        // only when it beats whatever prefix the slot already shares with the prompt.
        if best_s >= MIN_SEED
            && best_i != target
            && best_s > score(&self.tenants, &self.slots, target, prompt, tenant)
        {
            let (src, dst) = if best_i < target {
                let (left, right) = self.slots.split_at_mut(target);
                (&left[best_i], &mut right[0])
            } else {
                let (left, right) = self.slots.split_at_mut(best_i);
                (&right[0], &mut left[target])
            };
            // Either may be gone: `fit` empties slots when memory is short.
            if let (Some(src), Some(dst)) = (src.as_ref(), dst.as_mut()) {
                dst.seed_from(be, cfg, src, best_s)?;
            }
        }
        Ok(target)
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamModel {
    /// The engine configuration this model was loaded with (see the `ecfg` field). Handed to every
    /// backend this model — or a caller holding it (`ParallelSeam`, `DenseSeamChat`, the MTP entry
    /// points) — opens, so nothing downstream has to re-read the environment.
    pub fn cfg(&self) -> &std::sync::Arc<crate::EngineConfig> {
        &self.ecfg
    }

    /// Load a model on a caller-supplied engine configuration. `tokenizer_path` overrides the
    /// GGUF's embedded vocab when given.
    ///
    /// THE constructor: no environment, and two models with different configurations can
    /// coexist in one process, with one exception: `kernels.cpu.max_tier` is a process-wide
    /// debug switch that every CPU backend applies when built (see `CpuBackend::new_with`),
    /// which changes only speed. `infr-cli` resolves ONE
    /// `Arc<Config>` in `main()` and hands the same handle to every model it loads. The old
    /// `load(gguf, tok)` — which built a config from the environment for callers that had none —
    /// was deleted once every caller had one to give.
    pub fn load_with(
        gguf_path: &Path,
        tokenizer_path: Option<&Path>,
        ecfg: std::sync::Arc<crate::EngineConfig>,
    ) -> Result<Self> {
        let chat_template = ecfg
            .chat
            .template_file
            .as_deref()
            .map(infr_chat::load_template_file)
            .transpose()?;
        let g = Gguf::open(gguf_path).context("open gguf")?;
        let mut cfg = Config::from_gguf_with_rope(&g, &ecfg.rope)?;
        let tokenizer = crate::tokenizer::load_tokenizer(&g, tokenizer_path)?;
        add_chat_eos(&mut cfg, &tokenizer, infr_core::WeightSource::metadata(&g))?;
        // `token_embd.weight` is NOT dequantized here — see the field's doc. `Config::from_gguf`
        // above already read its shape, so a model missing the tensor still fails at load, not on
        // the lazy path below.
        let per_layer_embd = build_per_layer_embd(&g, &cfg)?;
        warn_ctx_cap(&cfg, &ecfg);
        Ok(Self {
            instance_id: next_model_instance_id(),
            gguf: g,
            cfg,
            ecfg,
            token_embd: std::sync::OnceLock::new(),
            per_layer_embd,
            tokenizer,
            chat_template,
            cpu: std::sync::Mutex::new(CpuSlot::default()),
        })
    }

    /// The ENGINE configuration this model was loaded with (see the `ecfg` field). Every seam path
    /// below borrows it; the sessions this model opens clone the `Arc` so a warm call always reads
    /// the same values its buffers were placed with.
    pub fn engine_cfg(&self) -> &std::sync::Arc<crate::EngineConfig> {
        &self.ecfg
    }

    /// The context a session asked for `want` opens at: `want` capped at
    /// [`Config::faithful_ctx_limit`]. Every session entry point resolves its context through
    /// this BEFORE anything sizes, prices or admits against it, so the KV fit, the spill and
    /// refusal rungs and every reply budget see the capped window. Silent: the load already said
    /// so once (`warn_ctx_cap`).
    #[cfg(any(vulkan_backend, metal_backend, test))]
    pub(crate) fn session_ctx(&self, want: usize) -> usize {
        session_ctx(&self.cfg, want)
    }

    /// The engine configuration this model was loaded with, which every backend and session it
    /// opens shares.
    pub fn engine_config(&self) -> &std::sync::Arc<crate::EngineConfig> {
        &self.ecfg
    }

    /// Unique per-process identifier for this loaded model instance. Assigned at construction and
    /// reassigned whenever `Self::plant` mutates the model, so a resident cache never serves a
    /// clean model's weights to a planted one (or vice versa).
    pub fn instance_id(&self) -> u64 {
        self.instance_id
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// The open GGUF handle — MTP (issue #33) needs it to resolve/upload the head's own
    /// tensors (`crate::mtp::load_mtp_head` / `MtpHeadSession::new_cpu`/`new_vulkan`).
    pub fn gguf(&self) -> &Gguf {
        &self.gguf
    }

    /// Watch this model's weight files through the open descriptors `Gguf::open` kept when
    /// loading it ([`crate::WeightWatch::for_model`]), with no second open of the path.
    pub fn weight_watch(&self) -> Result<crate::WeightWatch> {
        Ok(crate::WeightWatch::for_model(&self.gguf)?)
    }

    /// The host f32 token-embedding table (`token_embd.weight`), dequantized ONCE on first call
    /// and cached — MTP (issue #33) gathers embedding rows from this on the host,
    /// mirroring every other embed-gather call site on this seam (see
    /// `crate::mtp::MtpHeadSession`).
    ///
    /// Lazy on purpose: the Vulkan/Metal dense path uploads `token_embd.weight` to the device in
    /// its native dtype and never calls this, so it must not pay the dequant (~4s / ~3.1 GiB on
    /// Qwen3-14B). `Config::from_gguf` validated the tensor exists at load; a truncated/corrupt
    /// file can still fail the dequant here, so this is FALLIBLE (see
    /// `crate::seam::TokenEmbd::get`).
    pub fn token_embd(&self) -> Result<&[f32]> {
        self.embd().get()
    }

    /// The LAZY handle to the host token-embedding table, as threaded into the seam runners.
    /// Prefer this over [`token_embd`](Self::token_embd) at any call site that only PASSES the
    /// table on: the GPU/Metal dense runners never read it, so handing them the handle (rather
    /// than a materialized slice) keeps the ~4s / ~3.1 GiB dequant off the GPU load path.
    pub(crate) fn embd(&self) -> crate::seam::TokenEmbd<'_> {
        crate::seam::TokenEmbd::new(&self.token_embd, &self.gguf, &self.cfg)
    }

    /// Tokenize raw text with the model's own tokenizer (no chat template) — for callers that
    /// need token ids directly (e.g. a raw-forward validation harness), as opposed to
    /// [`render_chat`](Self::render_chat) + the generation loop.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("encode: {e}"))?
            .into_iter()
            .map(TokenId::as_u32)
            .collect())
    }

    /// Tokenize `text` for embeddings using the GGUF's `add_bos_token` / `add_eos_token` rules.
    pub fn encode_for_embedding(&self, text: &str) -> Result<Vec<u32>> {
        crate::tokenizer::encode_with_gguf_specials(&self.gguf, &self.tokenizer, self.cfg.eos, text)
    }

    /// Raw tokenizer accessor for callers outside this module that need incremental detok (the
    /// diffusion decode loop) via the shared [`crate::stream_reply`] helper.
    pub(crate) fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// gemma4-E2B per-layer embedding tensors — threaded into the seam runners by callers that
    /// drive `generate_dense_vulkan_session` directly (`crate::parallel::ParallelSeam`).
    #[cfg(any(test, vulkan_backend))]
    pub(crate) fn per_layer_embd(&self) -> Option<&PerLayerEmbd> {
        self.per_layer_embd.as_ref()
    }

    /// Detokenize ids back to text (`encode`'s twin, `skip_special_tokens=true` — matches
    /// `crate::stream_reply`'s convention so a thinking model's `<|channel>thought`/`<channel|>`
    /// markers, which aren't in the tokenizer's added-specials set, still come through as text) —
    /// for callers that drive a decode loop directly on token ids (the diffusion decode loop's own
    /// tests) instead of through one of the `generate_*` string-in/string-out helpers.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let tids: Vec<TokenId> = ids.iter().copied().map(TokenId::new).collect();
        self.tokenizer
            .decode(&tids, true)
            .map_err(|e| anyhow!("decode: {e}"))
    }

    /// Plant `bug` in this model (`mutations` feature only): every graph it builds from now on, on
    /// every backend, carries it; no other loaded model does. One bug per model.
    #[cfg(feature = "mutations")]
    pub fn plant(&mut self, bug: crate::mutation::Planted) {
        crate::mutation::plant(&mut self.cfg, bug);
        self.instance_id = next_model_instance_id();
    }

    /// The `n` token ids [`BenchWorkload::LlamaBench`] feeds as a prompt: drawn uniformly from
    /// this model's whole vocabulary by a fixed-seed generator, so a run is reproducible and a
    /// shorter prompt is always a prefix of a longer one.
    pub fn bench_prompt(&self, n: usize) -> Vec<u32> {
        bench_prompt_ids(n, self.cfg.vocab)
    }

    /// Tokenize `text` as a [`BenchWorkload::Text`] reported as `label`.
    pub fn bench_text(&self, label: impl Into<String>, text: &str) -> Result<BenchWorkload> {
        let label = label.into();
        let ids = self.encode(text)?;
        if ids.is_empty() {
            return Err(anyhow!("the bench text ({label}) holds no tokens"));
        }
        Ok(BenchWorkload::Text { label, ids })
    }

    /// Render a user turn with the model's embedded chat template, or the override from
    /// `chat.template_file` when configured (so an instruct model — Gemma, Qwen, … — answers
    /// coherently). Errors if no template is available or it fails to render — infr never
    /// fabricates a default ChatML prompt.
    pub fn render_chat(&self, user: &str) -> Result<String> {
        self.render_chat_at(user, None)
    }

    /// [`render_chat`](Self::render_chat) with a caller-supplied instant for `strftime_now`
    /// (`None` reads [`std::time::SystemTime::now`]), so templates that stamp a date into their
    /// system block tokenize identically on every day.
    ///
    /// # Errors
    ///
    /// Returns an error if the GGUF has no `tokenizer.chat_template`, its `bos_token_id` metadata
    /// is invalid, or the template fails to render.
    pub fn render_chat_at(&self, user: &str, now: Option<std::time::SystemTime>) -> Result<String> {
        let _ = crate::meta_u32(&self.gguf, "tokenizer.ggml.bos_token_id")?;
        render_chat_user_with_at(
            &self.gguf,
            &self.tokenizer,
            self.cfg.eos,
            self.chat_template.as_deref(),
            user,
            &self.ecfg,
            now,
        )
        .map_err(|e| template_err(e, self.ecfg.chat.template_file.as_deref()))
    }

    /// Render a multi-turn conversation `(role, content)` through the model's embedded chat
    /// template (or `chat.template_file` when configured) — the [`crate::chat::ChatModel::render`]
    /// primitive for the CPU dense/MoE path, so the shared [`crate::chat::Chat`] can drive a
    /// history-based REPL. Same template + error contract as [`render_chat`](Self::render_chat),
    /// generalized past a single user turn.
    pub fn render_chat_messages(&self, messages: &[(&str, &str)]) -> Result<String> {
        let _ = crate::meta_u32(&self.gguf, "tokenizer.ggml.bos_token_id")?;
        render_chat_jinja_with(
            &self.gguf,
            &self.tokenizer,
            self.cfg.eos,
            self.chat_template.as_deref(),
            messages,
            true,
            &self.ecfg,
        )
        .map_err(|e| template_err(e, self.ecfg.chat.template_file.as_deref()))
    }
}

/// Say once, at load, that [`Config::faithful_ctx_limit`] lowers the context this model would
/// otherwise get: an explicit `--ctx`/`INFR_CTX` token count above the cap, or — with none — the
/// file's trained context, which is what the default asks for before the VRAM fit. A percentage
/// is sized against free VRAM at session open, so it is only named, not compared.
fn warn_ctx_cap(cfg: &Config, ecfg: &crate::EngineConfig) {
    let Some(limit) = cfg.faithful_ctx_limit() else {
        return;
    };
    let asked = match crate::chat::cfg_ctx_spec(ecfg) {
        Some(infr_core::SizeSpec::Bytes(c)) => Some((c as usize, "the requested context")),
        Some(infr_core::SizeSpec::Percent(_)) => None,
        None => Some((cfg.n_ctx_train, "the trained context")),
    };
    let lowered = asked.filter(|&(ctx, _)| ctx > limit);
    if asked.is_none() || lowered.is_some() {
        let what = lowered.map_or_else(
            || "a VRAM-fraction context".to_string(),
            |(ctx, w)| format!("{w} {ctx}"),
        );
        let reason = "past that llama4's reference chunks its attention and scales its NoPE layers' \
             queries by a position-dependent temperature, neither of which infr applies to \
             llama4 yet";
        tracing::warn!("ctx cap: {what} -> at most {limit} tokens: {reason}");
    }
}

/// [`SeamModel::session_ctx`] for the one-shot runners, which hold the configuration alone.
pub(crate) fn session_ctx(cfg: &Config, want: usize) -> usize {
    cfg.faithful_ctx_limit()
        .map_or(want, |limit| want.min(limit))
}

/// The KV rows a generation of `budget` reply tokens ([`reply_budget`]) after a
/// `prompt_len`-token prompt asks for: those and the one after, no more than the `ctx` window.
pub(crate) fn reply_rows(prompt_len: usize, budget: usize, ctx: usize) -> usize {
    prompt_len.saturating_add(budget).saturating_add(1).min(ctx)
}

/// Cap a reply of up to `max_new` tokens to the context a `prompt_len`-token prompt leaves in a
/// `max_ctx` window ("a turn also caps to remaining context" — a generation ceiling is a default,
/// not a demand): a VRAM-clamped default session (e.g. a 21.9 GB model on a 24 GB card clamps
/// 262k -> ~1.7k) would otherwise hard-error on `infr run`'s default `max_new` before generating
/// a single token. EOS ends almost every reply long before this cap; an over-long PROMPT still
/// errors cleanly in the runner (its `prompt + gen + 1 > max_ctx` guard stays).
pub(crate) fn reply_budget(max_new: usize, max_ctx: usize, prompt_len: usize) -> usize {
    max_new.min(max_ctx.saturating_sub(prompt_len + 1))
}

/// Seed of [`bench_prompt_ids`]'s stream. Any fixed value does; changing it changes every MoE
/// bench figure, so it stays put.
const BENCH_PROMPT_SEED: u64 = 0x1B3D_5EED;

/// `n` token ids drawn uniformly from `[0, vocab)`: random ids, as `llama-bench` feeds to its
/// prefill, its depth fill and its decode ([`BenchWorkload::LlamaBench`] feeds this one stream to
/// all three).
///
/// Why random ids and not a short repeating run such as `0..100`: an MoE router sends every copy
/// of one token to the same experts, so a handful of distinct ids is a load shaped by those few
/// ids alone, and not the load `llama-bench` measures. Random ids reach more experts, though a
/// random sequence is not text either and its routing is not real text's (`docs/perf/cpu.md`,
/// "The bench prompt's routing"); [`BenchWorkload::Text`] measures that.
///
/// The same distribution as `llama-bench`'s, not the same ids, which nothing here could
/// reproduce:
/// - `llama-bench` draws `rand() % n_vocab` from the C library's generator, which it never
///   seeds, so its ids are that library's default sequence and differ between C libraries; this
///   is a fixed-seed xorshift, the same on every platform, restarted for every rep, so each rep
///   feeds the same ids (`llama-bench`'s stream runs on across its warmup and its reps).
/// - `vocab` is the model's embedding rows; `llama-bench`'s `n_vocab` is the tokenizer's token
///   count, which a padded embedding exceeds by the padding.
/// - `rand()` is bounded by `RAND_MAX`, which is 32767 under MSVC, so a Windows `llama-bench`
///   feeds only ids below 32768 to a model with a larger vocabulary; this stream is not bounded.
/// - On a model that asks for BOS, `llama-bench` puts one at the start of every prefill it runs
///   (the depth fill, and the timed prompt after it, so a prefill at depth has a BOS in the
///   middle of the sequence) and feeds one as its decode's first token; this stream adds none,
///   as one token does not move a timing.
///
/// Special and control ids are not excluded: `llama-bench` draws from the whole vocabulary too,
/// and those ids are a negligible share of a large vocabulary.
pub(crate) fn bench_prompt_ids(n: usize, vocab: usize) -> Vec<u32> {
    let mut rng = crate::diffusion::Rng::new(BENCH_PROMPT_SEED);
    (0..n).map(|_| rng.next_token(vocab)).collect()
}

#[cfg(test)]
#[path = "model/bench_prompt_tests.rs"]
mod bench_prompt_tests;

#[cfg(test)]
#[path = "model/reply_budget_tests.rs"]
mod reply_budget_tests;

#[cfg(test)]
#[path = "model/spec_accept_tests.rs"]
mod spec_accept_tests;

#[cfg(test)]
#[path = "model/spec_accept_stochastic_tests.rs"]
mod spec_accept_stochastic_tests;

#[cfg(test)]
#[path = "model/pick_continuation_tests.rs"]
mod pick_continuation_tests;

#[cfg(all(test, vulkan_backend))]
mod max_vram_tests;

#[cfg(all(test, vulkan_backend))]
mod vram_fill_tests;

#[cfg(all(test, vulkan_backend))]
#[path = "model/explicit_ctx_tests.rs"]
mod explicit_ctx_tests;

#[cfg(test)]
#[path = "model/bench_placement_tests.rs"]
pub(crate) mod bench_placement_tests;

#[cfg(test)]
#[path = "model/weight_watch_tests.rs"]
mod weight_watch_tests;
