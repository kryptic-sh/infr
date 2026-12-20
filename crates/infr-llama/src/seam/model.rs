//! The GPU-free `SeamModel` for the CPU reference backend (no Vulkan/VRAM; weights streamed
//! from the GGUF mmap at forward time). Split out of `lib.rs` (no logic change).
use crate::*;
use anyhow::{anyhow, Result};
use infr_chat::{render_chat_jinja, render_chat_user};
use infr_core::backend::Backend;
use infr_core::DType;
use infr_cpu::CpuBackend;
use infr_gguf::Gguf;
use std::path::Path;
use tokenizers::Tokenizer;

mod bench;
pub use bench::{BenchWorkload, BENCH_TEXT_BUILTIN};

/// The placement/dispatch choices a Vulkan bench run actually settled on — reported next to the
/// throughput figure by [`SeamModel::bench_vulkan`]'s caller.
///
/// **Why a throughput number is not interpretable without this.** Three of the inputs are decided
/// at RUN time rather than by the shape being measured: the prefill chunk comes off the placement
/// ladder (`crate::seam::ubatch_rows`, which the VRAM residency sweep may pin below the default),
/// the submit cap is latched from a wall-clock sample of the first slow forward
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
    /// Dispatches per submit; `0` = unlimited, one command buffer per forward (every healthy
    /// discrete GPU). Anything else means the submit splitter armed during this run.
    pub submit_cap: usize,
    /// Expert layers this run pages through the VRAM pager; `0` = every expert layer resident.
    /// Read off the backend's live pager session, not from a fresh placement decision: a warm load
    /// makes no new decision, and a fresh `0` there would label a paged run "all resident".
    pub experts_paged: usize,
    /// Expert layers the model has (`0` for a dense model) — the denominator of
    /// `experts paged N/M`, from `crate::seam::moe_expert_layers`.
    pub expert_layers: usize,
}

/// A **GPU-free** model for the CPU reference backend. Holds only what the agnostic CPU compute
/// graph needs — the parsed [`Config`], the host f32 token embeddings (for the gather + tied lm
/// head), the tokenizer, and the gemma4 E2B per-layer-embd tensors. No `VulkanBackend`, no VRAM,
/// no weight upload: the projection weights are streamed straight from the kept-open GGUF mmap at
/// forward time. Dense Qwen3/Llama, Gemma 3, Gemma 4 (dense + E2B), qwen3moe, and qwen35
/// (`MixerW::DeltaNet`) all drive this same struct.
pub struct SeamModel {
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
    /// runner) touch it, so they now pay for it — and only on first use.
    token_embd: std::sync::OnceLock<Vec<f32>>,
    per_layer_embd: Option<PerLayerEmbd>,
    tokenizer: Tokenizer,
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

/// The conversation SLOTS a persistent GPU seam session owns: up to `INFR_KV_SLOTS` (default 4)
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
    slots: Vec<Option<crate::seam::SeamKv>>,
    last_used: Vec<u64>,
    /// Per slot, the tenant whose request last wrote its cached tokens
    /// ([`crate::parallel::visible_score`]); `None` is the shared, untenanted cache.
    tenants: Vec<Option<u32>>,
    tick: u64,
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

/// The fit before the load ([`crate::seam::post_load_ctx`]) for an explicit `want`-token context
/// across `n_slots` caches, each of which owns a full cache: `fit` is the tokens the session's own
/// formats hold in total.
///
/// Split out as a pure fn so the rung is unit-testable without a live backend.
fn explicit_ctx_rung(
    want: usize,
    n_slots: usize,
    overflow: bool,
    fit: usize,
) -> crate::seam::CtxRung {
    crate::seam::post_load_ctx(want, true, overflow, fit / n_slots.max(1))
}

/// What a Vulkan device will hold beside a session's KV cache and activation reserve once its
/// weights are loaded, priced before the load (`SeamModel::preload_held`).
#[derive(Clone, Copy, Debug)]
struct PreloadHeld {
    /// The weights as the resident arena commits them, plus the pre-load arena-tail and driver
    /// memory allowance (`with_preload_weight_overhead`).
    weights: u64,
    /// The part of the upload staging ring the reserve does not cover
    /// (`crate::seam::staging_past_reserve`): the ring is freed before the post-load re-clamp
    /// reads the room, so it is held only while the weights upload, never beside the reserve.
    staging: u64,
    /// What the re-clamp holds back for the driver's own later allocations.
    reserve: u64,
}

impl PreloadHeld {
    fn total(&self) -> u64 {
        self.weights + self.staging + self.reserve
    }
}

/// What [`SeamModel::clamp_default_ctx`]'s refusal retake priced, for the messages and the refusal
/// detail: a model that can keep its experts in a host tier and one that streams its dense layers
/// hold back different bytes, and a refusal has to say which was priced.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PreloadRetake {
    /// Every weight, as the resident arena commits them.
    Resident,
    /// The always-resident weights, plus the pager's expert arenas and upload ring.
    PagedExperts,
    /// The always-resident weights, plus the dense streaming arenas and upload ring.
    StreamedLayers,
}

impl PreloadRetake {
    /// Whether the layers STREAM: placement then runs the dense pager
    /// (`Backend::dense_paged`), whose prefill is layer-major unless the user turned it off, so the
    /// spill reserve a load of this branch leaves prices the residual stream — the same figure the
    /// post-load re-clamp prices. A paged MoE keeps its dense half chunk-major and prices the
    /// reserve as a resident load does.
    fn streams(self) -> bool {
        matches!(self, Self::StreamedLayers)
    }
}

/// Open a Vulkan backend on physical device `dev`: `Some(idx)` pins `VulkanN`
/// ([`infr_vulkan::VulkanBackend::new_on_with`], bypassing `device.dev`/the discrete-default rule
/// for the multi-device path), `None` is the historical default
/// ([`infr_vulkan::VulkanBackend::new_with`]). The single funnel every seam-session constructor
/// uses so the pinned and default paths stay in lockstep.
///
/// `cfg` is the MODEL's `Arc<Config>`: the backend reads its construction-time knobs —
/// device pick, capability masking, VRAM guard, pager diagnostics — off it instead of the
/// environment.
fn open_backend(
    dev: Option<usize>,
    cfg: std::sync::Arc<crate::EngineConfig>,
) -> Result<infr_vulkan::VulkanBackend> {
    match dev {
        Some(idx) => infr_vulkan::VulkanBackend::new_on_with(idx, cfg)
            .map_err(|e| anyhow!("vulkan init (Vulkan{idx}): {e}")),
        None => infr_vulkan::VulkanBackend::new_with(cfg).map_err(|e| anyhow!("vulkan init: {e}")),
    }
}

/// A persistent seam session: the backend it owns, the conversation `SlotPool`, and the context
/// window its generations are sized to.
///
/// `B` is the backend (it is only ever passed to the seam as `&dyn Backend`, so no bound is needed
/// here); `X` is per-backend extension state — `()` where a backend needs none (Metal),
/// Vulkan's per-session placement pins (`crate::seam::PlacementPins`) otherwise. Each backend names
/// its own concrete pairing through a type alias ([`DenseVulkanSession`], `DenseMetalSession`)
/// so every call site is unchanged.
pub struct DenseSession<B, X = ()> {
    pub(crate) be: B,
    pub(crate) pool: SlotPool,
    pub(crate) max_ctx: usize,
    /// The ENGINE configuration this session was OPENED with — cloned from the [`SeamModel`] that
    /// opened it, so every later call on the session (which must agree with the buffers placement
    /// sized) reads exactly the values the placement decided on. Read as [`Self::cfg`]; never
    /// cloned per token (R6).
    pub(crate) cfg: std::sync::Arc<crate::EngineConfig>,
    /// Backend-specific extension state (see the struct doc); `()` for the backends with none.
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
    pub(crate) fn refresh_max_ctx(&mut self, slot: usize) {
        if let Some(kv) = self.pool.slots[slot].as_ref() {
            self.max_ctx = kv.max_ctx();
        }
    }
}

/// The Vulkan session's `DenseSession::ext` state: that session's OWN placement pins (see
/// `crate::seam::PlacementPins`) — per-session so a multi-model process never leaks one model's
/// pinned chunk into another. Opaque: the pins stay crate-private, this wrapper
/// only exists so the public [`DenseVulkanSession`] alias can name a public type.
pub struct VulkanSessionPins(std::sync::Arc<crate::seam::PlacementPins>);

/// A persistent Vulkan seam session (see [`SeamModel::vulkan_session`]): owns the backend and the
/// conversation `SlotPool`, plus this session's [`VulkanSessionPins`] — entered as the current
/// `crate::seam::PlacementScope` around the default-ctx clamp (at construction) and every
/// generation.
pub type DenseVulkanSession = DenseSession<infr_vulkan::VulkanBackend, VulkanSessionPins>;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DenseVulkanSession {
    /// This session's placement pins — the `ext` state the Vulkan pairing carries (see
    /// [`VulkanSessionPins`]); entered as a placement scope around every generation.
    pub(crate) fn pins(&self) -> &std::sync::Arc<crate::seam::PlacementPins> {
        &self.ext.0
    }

    /// The name of the physical device this session's backend bound (e.g. the discrete GPU or the
    /// iGPU). Multi-device introspection: two sessions pinned to different indices report different
    /// names — the proof that a model-level device pool actually placed each session on its own GPU.
    pub fn device_name(&self) -> String {
        self.be.capabilities().name
    }

    /// Live VRAM snapshot for THIS session's device (see [`infr_vulkan::VramInfo`]). Used to confirm
    /// where a session's weights + KV actually landed: snapshot `available` before/after the first
    /// generation and the drop is this device's allocation (on the iGPU that is system RAM — its
    /// heaps are unified). The discrete/iGPU split is visible because each session owns its OWN
    /// backend/device, so the snapshot is per-device, never a global sum.
    pub fn vram(&self) -> infr_vulkan::VramInfo {
        self.be.vram()
    }

    /// How many record-once decode recordings this session's backend has made
    /// ([`infr_vulkan::VulkanBackend::decode_recordings`]): the way to see from outside whether a
    /// generation's decode was recorded once and replayed, or recorded per token.
    pub fn decode_recordings(&self) -> u64 {
        self.be.decode_recordings()
    }

    /// Test hook: move the dense streaming cache's placement epoch before the `n`th decode replay
    /// from now ([`infr_vulkan::VulkanBackend::force_dense_epoch_move_after`]), so that replay
    /// records again with nothing re-placed.
    pub fn force_dense_epoch_move_after(&self, n: u64) {
        self.be.force_dense_epoch_move_after(n);
    }

    /// The segments this session's forwards submitted before their recording ended, by cause
    /// ([`infr_vulkan::VulkanBackend::segment_cuts`]) — among them the router-id readbacks of
    /// paged MoE layers that were not wholly resident.
    pub fn segment_cuts(&self) -> infr_vulkan::SegmentCuts {
        self.be.segment_cuts()
    }

    /// The paged-MoE expert cache's counters and fills
    /// ([`infr_vulkan::VulkanBackend::moe_pager_totals`]); `None` when no layer is paged.
    pub fn moe_pager_totals(&self) -> Option<(infr_core::pager::PagerStats, u64)> {
        self.be.moe_pager_totals()
    }

    /// How many expert layers this session still serves through the pager — the live `N` of the
    /// bench's `experts paged N/M`. A safe point promotes a layer out of it (plan 14 Q), so it
    /// shrinks across generate calls when the device frees room.
    pub fn paged_expert_layers(&self) -> usize {
        self.be.paged_moe_layers().len()
    }

    /// The dense layer-streaming cache's counters
    /// ([`infr_vulkan::VulkanBackend::dense_pager_totals`]); `None` when nothing streams.
    pub fn dense_pager_totals(&self) -> Option<infr_vulkan::pager::DenseTotals> {
        self.be.dense_pager_totals()
    }

    /// Static (not replayed) executes this session's backend made
    /// ([`infr_vulkan::VulkanBackend::static_executes`]) — how a test counts a prefill's spans.
    pub fn static_executes(&self) -> u64 {
        self.be.static_executes()
    }

    /// Arena barriers this session's backend recorded around staging copies
    /// ([`infr_vulkan::VulkanBackend::arena_barriers`]).
    pub fn arena_barriers(&self) -> u64 {
        self.be.arena_barriers()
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

    /// Forget every slot's materialized tokens (buffers and the weight upload stay) — discards a
    /// warmup generation so the first real prompt starts from clean slots.
    fn reset_cache(&mut self) {
        for s in self.slots.iter_mut().flatten() {
            s.reset();
        }
    }

    /// The single-conversation slot (the bench/spec drivers, which manage one token stream and
    /// never contend): slot 0, created empty on first use.
    #[cfg(target_os = "macos")]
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
    fn pick(
        &mut self,
        be: &dyn infr_core::backend::Backend,
        cfg: &crate::Config,
        ec: &crate::EngineConfig,
        prompt: &[u32],
        tenant: Option<u32>,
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
            crate::parallel::visible_score(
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
            match src.fork(be, cfg) {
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
        if best_s >= MIN_SEED && best_i != target {
            // Give the slot the shared prefix (system prompt etc.) via device-side KV copy —
            // only when it beats whatever prefix the slot already shares with the prompt.
            if best_s > score(&self.tenants, &self.slots, target, prompt, tenant) {
                let (src, dst) = if best_i < target {
                    let (left, right) = self.slots.split_at_mut(target);
                    (&left[best_i], &mut right[0])
                } else {
                    let (left, right) = self.slots.split_at_mut(best_i);
                    (&right[0], &mut left[target])
                };
                let src = src.as_ref().expect("scored slot is Some");
                if let Some(dst) = dst.as_mut() {
                    dst.seed_from(be, cfg, src, best_s)?;
                }
            }
        }
        self.last_used[target] = self.tick;
        Ok(target)
    }
}

/// A persistent Metal seam session — the Apple-GPU twin of [`DenseVulkanSession`]: owns the
/// backend and the conversation [`SlotPool`], so every later
/// [`SeamModel::generate_metal_session`] call prefills only the suffix that differs from its
/// slot's previous turn, and concurrent conversations (serve) each keep their own KV slot off
/// the one shared weight upload. Slot switches re-record the decode replay tape (its fingerprint
/// covers the bound KV/IO buffer addresses) — one graph-walk token per switch, never a stale
/// replay.
#[cfg(target_os = "macos")]
pub type DenseMetalSession = DenseSession<infr_metal::MetalBackend>;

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
        let g = Gguf::open(gguf_path).map_err(|e| anyhow!("open gguf: {e}"))?;
        let mut cfg = Config::from_gguf_with_rope(&g, &ecfg.rope)?;
        let tokenizer = crate::tokenizer::load_tokenizer(&g, tokenizer_path)?;
        add_chat_eos(&mut cfg, &tokenizer, infr_core::WeightSource::metadata(&g))?;
        // `token_embd.weight` is NOT dequantized here — see the field's doc. `Config::from_gguf`
        // above already read its shape, so a model missing the tensor still fails at load, not on
        // the lazy path below.
        let per_layer_embd = build_per_layer_embd(&g, &cfg)?;
        warn_ctx_cap(&cfg, &ecfg);
        Ok(Self {
            gguf: g,
            cfg,
            ecfg,
            token_embd: std::sync::OnceLock::new(),
            per_layer_embd,
            tokenizer,
            cpu: std::sync::Mutex::new(CpuSlot::default()),
        })
    }

    /// Run `f` on this model's CPU resident, on a backend built from the model's configuration
    /// (reference mode when `kernels.cpu.reference` is set). The resident is taken out of the
    /// model for the call, and only the model's own goes back (see [`CpuSlot`]): a generation
    /// that starts while another has it out opens a resident of its own (the behaviour every CPU
    /// generation had before residents existed), shares no backend or paged store with it, and
    /// drops it at the end. The model's own goes back if it got as far as binding the weights;
    /// otherwise it is dropped, and the next generation opens a new one.
    fn with_cpu<T>(&self, f: impl FnOnce(&mut crate::seam::CpuResident) -> Result<T>) -> Result<T> {
        // The lock is never held across `f`, so a panic in a generation cannot poison it.
        let (taken, own) = {
            let mut slot = self
                .cpu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let own = !slot.out;
            slot.out = true;
            #[cfg(test)]
            if slot.resident.is_none() {
                slot.opened += 1;
            }
            (slot.resident.take(), own)
        };
        // The model's own resident goes back, and `out` clears, under one lock when this call ends
        // however it ends (a failed open and a panic in `f` included): a generation starting in
        // between must never see the model's resident in the slot while `out` still says it is
        // away, or it would take it as an overflow one and drop it. A resident a panic unwound
        // through is not kept: a lock inside its backend may be poisoned.
        struct Lease<'a> {
            slot: Option<&'a std::sync::Mutex<CpuSlot>>,
            res: Option<crate::seam::CpuResident>,
        }
        impl Drop for Lease<'_> {
            fn drop(&mut self) {
                if let Some(m) = self.slot {
                    let mut slot = m.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    slot.resident = self
                        .res
                        .take()
                        .filter(|r| r.is_bound() && !std::thread::panicking());
                    slot.out = false;
                }
            }
        }
        let mut lease = Lease {
            slot: own.then_some(&self.cpu),
            res: None,
        };
        let res = lease.res.insert(match taken {
            Some(res) => res,
            None => crate::seam::CpuResident::open(
                CpuBackend::new_with(self.ecfg.clone()),
                &self.ecfg,
                &self.gguf,
                &self.cfg,
            )?,
        });
        f(res)
    }

    /// Look at the CPU resident this model holds between generations (`None` before the first, and
    /// while one is running), and how many residents it has opened.
    #[cfg(test)]
    pub(crate) fn with_cpu_resident<T>(
        &self,
        f: impl FnOnce(Option<&crate::seam::CpuResident>, usize) -> T,
    ) -> T {
        let slot = self.cpu.lock().unwrap();
        f(slot.resident.as_ref(), slot.opened)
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
    pub(crate) fn session_ctx(&self, want: usize) -> usize {
        self.cfg
            .faithful_ctx_limit()
            .map_or(want, |limit| want.min(limit))
    }

    /// Open a persistent Vulkan seam session: weights uploaded ONCE, the KV cache sized to
    /// `max_ctx`, and the materialized-token cache that makes every later
    /// [`generate_vulkan_session`](Self::generate_vulkan_session) call prefill only the suffix
    /// that differs from the previous turn (ChatSession-style KV reuse on the agnostic seam).
    pub fn vulkan_session(&self, max_ctx: usize) -> Result<DenseVulkanSession> {
        self.vulkan_session_on(None, max_ctx)
    }

    /// [`vulkan_session`](Self::vulkan_session) pinned to physical device `dev`
    /// (`Some(idx)` = `VulkanN`, bypassing `INFR_DEV`/the discrete-default rule; `None` = the
    /// default device, byte-identical to `vulkan_session`). The multi-device foundation: two
    /// sessions built on different indices hold two live backends, each owning its own weights + KV
    /// on its own GPU — data-parallel hosting at the session level (Slice 1).
    pub fn vulkan_session_on(
        &self,
        dev: Option<usize>,
        max_ctx: usize,
    ) -> Result<DenseVulkanSession> {
        let max_ctx = self.session_ctx(max_ctx);
        let vk = open_backend(dev, self.ecfg.clone())?;
        // The fit may pin this session's prefill chunk, so it runs under THIS session's
        // placement scope, as in `vulkan_session_default_on`.
        let pins = std::sync::Arc::new(
            crate::seam::PlacementPins::for_model(
                &vk.capabilities(),
                &self.cfg,
                crate::seam::moe_experts_run_int8(&vk),
            )
            .with_decode_logits_of(&vk),
        );
        let scope = crate::seam::PlacementScope::enter(pins.clone());
        let rung = self.fit_explicit_ctx(&vk, max_ctx, 1);
        let refused = self.refuse_explicit_ctx(&vk, max_ctx, 1, rung);
        drop(scope);
        refused?;
        Ok(DenseVulkanSession {
            be: vk,
            pool: SlotPool::new(),
            max_ctx,
            cfg: self.ecfg.clone(),
            ext: VulkanSessionPins(pins),
        })
    }

    /// [`vulkan_session`](Self::vulkan_session) with the DEFAULT context window: the model's
    /// trained context (`n_ctx_train`) clamped so weights + KV cache + activation headroom fit
    /// the VRAM budget — a long-context model's trained window (128k+) would otherwise allocate
    /// a KV cache that blows VRAM at startup or on the first request. Explicit contexts
    /// (INFR_CTX → `vulkan_session(ctx)`) are NEVER clamped: under `kv.overflow` one the
    /// session's cache format does not hold (`fit_explicit_ctx`) keeps its window with the part of
    /// the cache that does not fit spilled to system RAM, and otherwise one whose KV cache cannot
    /// fit at all is refused before it is allocated (`refuse_unallocatable_kv`). The KV format is
    /// never lowered to make a window fit: a q8_0 cache is the user's own choice.
    pub fn vulkan_session_default(&self) -> Result<DenseVulkanSession> {
        self.vulkan_session_default_on(None)
    }

    /// [`vulkan_session_default`](Self::vulkan_session_default) pinned to physical device `dev`
    /// (`Some(idx)` = `VulkanN`; `None` = the default device, byte-identical). Each device's own
    /// VRAM budget clamps its own default context — a session on the weak iGPU gets a window sized
    /// to the iGPU's memory, independent of the discrete card's.
    pub fn vulkan_session_default_on(&self, dev: Option<usize>) -> Result<DenseVulkanSession> {
        let vk = open_backend(dev, self.ecfg.clone())?;
        // The clamp may pin this session's prefill chunk — do it under THIS session's placement
        // scope so the decision lands on its own pins, not a process-global cell.
        let pins = std::sync::Arc::new(
            crate::seam::PlacementPins::for_model(
                &vk.capabilities(),
                &self.cfg,
                crate::seam::moe_experts_run_int8(&vk),
            )
            .with_decode_logits_of(&vk),
        );
        let scope = crate::seam::PlacementScope::enter(pins.clone());
        let max_ctx = self.clamp_default_ctx(&vk, self.session_ctx(self.cfg.n_ctx_train));
        drop(scope);
        let max_ctx = max_ctx?;
        Ok(DenseVulkanSession {
            be: vk,
            pool: SlotPool::new(),
            max_ctx,
            cfg: self.ecfg.clone(),
            ext: VulkanSessionPins(pins),
        })
    }

    /// [`vulkan_session`](Self::vulkan_session) sized as a FRACTION of the device's free-VRAM KV
    /// capacity (`INFR_CTX=50%` → half the tokens that would fit after weights + headroom —
    /// device-appropriate %-base: this KV cache lives in VRAM). Uses the same fit math as
    /// [`vulkan_session_default`](Self::vulkan_session_default)'s clamp, scaled by `frac`; unlike an explicit token count the
    /// result is inherently within budget, and the alloc-time guard stays the backstop.
    pub fn vulkan_session_frac(&self, frac: f64) -> Result<DenseVulkanSession> {
        self.vulkan_session_frac_on(None, frac)
    }

    /// [`vulkan_session_frac`](Self::vulkan_session_frac) pinned to physical device `dev`
    /// (`Some(idx)` = `VulkanN`; `None` = the default device, byte-identical). The fraction is of
    /// the pinned device's own free-VRAM KV capacity.
    pub fn vulkan_session_frac_on(
        &self,
        dev: Option<usize>,
        frac: f64,
    ) -> Result<DenseVulkanSession> {
        let vk = open_backend(dev, self.ecfg.clone())?;
        let pins = std::sync::Arc::new(
            crate::seam::PlacementPins::for_model(
                &vk.capabilities(),
                &self.cfg,
                crate::seam::moe_experts_run_int8(&vk),
            )
            .with_decode_logits_of(&vk),
        );
        let scope = crate::seam::PlacementScope::enter(pins.clone());
        // A pure recurrent-state arch has no per-token KV to size a fraction of — fall back to
        // the trained context (same shape as the default path's `kv_per_tok == 0` escape).
        let fit = self.kv_fit_ctx(&vk).unwrap_or(self.cfg.n_ctx_train);
        drop(scope);
        let max_ctx = self.session_ctx(((fit as f64 * frac) as usize).max(1024));
        Ok(DenseVulkanSession {
            be: vk,
            pool: SlotPool::new(),
            max_ctx,
            cfg: self.ecfg.clone(),
            ext: VulkanSessionPins(pins),
        })
    }

    /// Resolve a DEFAULT context length against the VRAM budget: what the loaded weights will hold
    /// ([`preload_held`](Self::preload_held)) + one KV cache (priced as the exact allocation,
    /// [`kv_fit_ctx`](Self::kv_fit_ctx)) + the dense activation reserve must fit the allocatable
    /// bytes. The rung ladder is [`crate::seam::post_load_ctx`]'s, in order:
    ///
    ///  1. **f16 fits `want`** → use it, say nothing. (The overwhelmingly common case, and — since
    ///     the fit now walks the same prefill-chunk ladder placement walks — the case gemma-3-12b
    ///     at ctx 131072 belongs in and used to miss.)
    ///  2. **f16 serves at least [`MIN_SESSION_CTX`](crate::seam::MIN_SESSION_CTX)** → clamp and
    ///     log, whether or not `kv.overflow` is on: the clamp comes before the spill (B62). The KV
    ///     format is never lowered on the way.
    ///  3. **`kv.overflow`** (not on a unified-memory device, where a spill frees nothing) → keep
    ///     the minimum with the part of the cache that does not fit VRAM in system RAM, refused
    ///     here when that part does not fit the host
    ///     ([`refuse_unhostable_ctx`](Self::refuse_unhostable_ctx)).
    ///  4. **Nothing else** → `Err`. The weights leave no room for a usable cache on this device,
    ///     so refusing with the numbers beats a session that errors at its first activation alloc.
    ///     Before refusing, the fit is retaken twice: for a model whose expert banks can page
    ///     ([`paged_preload_fit`](Self::paged_preload_fit)), with only the always-resident
    ///     weights, the pager's arena floor and upload ring, the staging and the reserve held
    ///     back; then, for a dense model, with only its always-resident weights, the dense
    ///     streaming arenas and their upload ring, the staging and the reserve held back
    ///     ([`streamed_preload_fit`](Self::streamed_preload_fit)). Either way a context placement
    ///     can serve — experts in their host tier, or the per-layer weights streamed — replaces
    ///     the refusal. A model placement can neither page nor stream keeps it.
    ///
    /// Rung 4 is deliberately narrow. It fires on "no usable context at all", NOT on "the trained
    /// window is bigger than this card" — a 262144-token trained window on a 24 GiB card is
    /// completely ordinary (Qwen3-30B-A3B) and must keep clamping to a working ~50k, not refuse.
    /// A context the USER asked for explicitly (`--ctx N` / `INFR_CTX=N`) never reaches this
    /// function at all: those are taken verbatim by [`fit_explicit_ctx`](Self::fit_explicit_ctx),
    /// which spills the part that does not fit under `kv.overflow`, and refused by
    /// `refuse_unallocatable_kv` when their KV cache cannot fit at all.
    ///
    /// Extra KV slots (INFR_KV_SLOTS forks) aren't modeled — the alloc-time budget guard remains
    /// the backstop for those.
    fn clamp_default_ctx(&self, vk: &infr_vulkan::VulkanBackend, want: usize) -> Result<usize> {
        use crate::seam::CtxRung;
        crate::seam::debug_assert_scope_for(vk);
        let Some(mut fit) = self.kv_fit_ctx(vk) else {
            return Ok(want); // pure recurrent-state arch: no per-token KV to size.
        };
        // Whether the cache can spill: the flag the backend's own KV placement reads
        // (`kv.overflow`, off the `Config` the backend was built with); never on a unified-memory
        // device, where it frees nothing.
        let spill = infr_core::backend::Backend::kv_spill_armed(vk);
        let mut rung = crate::seam::post_load_ctx(want, false, spill, fit);
        let mut held = self.preload_held(vk);
        let mut retake = PreloadRetake::Resident;
        // The ladder's order is decided: a window is clamped, then spilled at the minimum with the
        // weights resident, and only a rung that cannot stand falls back to a footprint that
        // streams. Decode re-reads every streamed weight on each token, where a spill costs PCIe
        // in proportion to depth, so a resident spill that passes its checks is kept.
        let mut resident_err = match rung {
            CtxRung::Spill(ctx) => self.refuse_default_spill(vk, ctx, held, false).err(),
            _ => None,
        };
        // A rung that cannot stand is a refusal or a spill the room or the host cannot hold. It is
        // retaken with only what stays resident plus the arenas' floor and upload ring held back:
        // an expert-paged footprint, or a dense model's streamed layers. A model that can do
        // neither keeps the rung it had.
        if crate::seam::retake_needed(rung, resident_err.is_some()) {
            let retaken = if let Some((p_fit, p_held)) = self.paged_preload_fit(vk) {
                Some((p_fit, p_held, PreloadRetake::PagedExperts))
            } else {
                self.streamed_preload_fit(vk)
                    .map(|(s_fit, s_held)| (s_fit, s_held, PreloadRetake::StreamedLayers))
            };
            if let Some((r_fit, r_held, kind)) = retaken {
                let r_rung = crate::seam::post_load_ctx(want, false, spill, r_fit);
                let r_err = match r_rung {
                    CtxRung::Spill(ctx) => self
                        .refuse_default_spill(vk, ctx, r_held, kind.streams())
                        .err(),
                    _ => None,
                };
                if crate::seam::adopt_retake(r_rung, r_err.is_some()) {
                    if matches!(kind, PreloadRetake::StreamedLayers) {
                        crate::seam::pin_dense_stream_fit();
                        self.pin_streamed_retake(vk, r_held, r_fit, want);
                    }
                    tracing::warn!(
                        requested_ctx = want,
                        fit_ctx = r_fit,
                        resident_weights_bytes = r_held.weights,
                        "ctx fit: the weights resident leave no usable KV cache at this model's \
                         default context {want} that placement can hold, but its {} can {} — \
                         fitting the context as streamed (a {r_fit}-token fit) so placement keeps \
                         what stays resident in VRAM instead of refusing the model",
                        match kind {
                            PreloadRetake::StreamedLayers => "layer weights",
                            _ => "expert banks",
                        },
                        match kind {
                            PreloadRetake::StreamedLayers => "stream",
                            _ => "page",
                        },
                    );
                    fit = r_fit;
                    rung = r_rung;
                    held = r_held;
                    retake = kind;
                    resident_err = None;
                } else if let Some(e) = r_err {
                    // Both spills fail (a retaken spill exists only where the spill is armed, so
                    // the resident rung was a spill too): the retake's error prices the footprint
                    // placement would use.
                    return Err(e);
                } else if matches!(rung, CtxRung::Refuse) {
                    // Also when the retake does not stand: the refusal should say what a run with
                    // the weights streamed or paged would have had, not price them resident.
                    fit = r_fit;
                    rung = r_rung;
                    held = r_held;
                    retake = kind;
                }
            }
        }
        if let Some(e) = resident_err {
            return Err(e);
        }
        let min = crate::seam::MIN_SESSION_CTX;
        let vram = vk.vram();
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        match rung {
            CtxRung::Serve(ctx) if ctx == want => Ok(want),
            CtxRung::Spill(ctx) => {
                // Reached only with the room and host checks passed at the footprint above: the
                // resident one, or the retake's when the resident spill could not stand.
                let (k_fmt, v_fmt) = self.kv_fit_fmts();
                tracing::warn!(
                    requested_ctx = want,
                    fit_ctx = fit,
                    "ctx overflow: no usable context fits VRAM (a {k_fmt:?}/{v_fmt:?} cache holds \
                     {fit} tokens, below the {min} minimum); keeping a {ctx}-token default context \
                     with the part of its KV cache that does not fit placed in system RAM. Decode \
                     reads the host part of the cache over PCIe, which is slower; \
                     INFR_KV_OVERFLOW=0 turns the spill off"
                );
                Ok(ctx)
            }
            CtxRung::Serve(ctx) => {
                tracing::warn!(
                    "ctx clamp: default context {want} -> {ctx} to fit VRAM (weights {:.2} GiB {} \
                     vs {:.2} GiB available{}{}); set INFR_CTX to override",
                    gib(held.weights),
                    match retake {
                        PreloadRetake::Resident => "as loaded",
                        PreloadRetake::PagedExperts => "resident, with the expert banks paged",
                        PreloadRetake::StreamedLayers => {
                            "resident, with the layer weights streamed"
                        }
                    },
                    gib(vram.available),
                    if vram.live { ", live" } else { ", total heap" },
                    vram.limit_note(),
                );
                Ok(ctx)
            }
            // The session's own cache format (f16 unless the user set one) cannot serve even a
            // minimally-useful window and nothing can spill it. The fit prices what the post-load
            // re-clamp will measure, so this is where a session the re-clamp would refuse is
            // refused, before a single weight is loaded. The retake above has already ruled out
            // the case this model's expert banks could page and the case its dense layers could
            // stream, so reaching here means even they cannot leave a usable window.
            CtxRung::Refuse => {
                let free = vram.alloc_room().saturating_sub(held.total());
                let (k_fmt, v_fmt) = self.kv_fit_fmts();
                let need = crate::seam::kv_bytes_estimate_fmt(
                    &self.cfg,
                    want,
                    crate::seam::kv_ring_wanted(&self.cfg, &self.ecfg),
                    crate::seam::ubatch_rows(&self.ecfg),
                    crate::seam::KvAlign::of(vk),
                    k_fmt,
                    v_fmt,
                );
                let (retake_note, weights_label) = match retake {
                    PreloadRetake::Resident => ("", "weights as loaded"),
                    PreloadRetake::PagedExperts => (
                        "\n  expert banks       : paged (only the resident weights above, the \
                         pager's arena floor and its upload ring were held back)",
                        "resident weights",
                    ),
                    PreloadRetake::StreamedLayers => (
                        "\n  layer weights      : streamed (only the resident weights above, the \
                         streaming arenas' floor and their upload ring were held back)",
                        "resident weights",
                    ),
                };
                Err(anyhow!(
                    "this model cannot be served on this device: no usable KV cache fits.\n  \
                     requested context   : {want} tokens\n  \
                     fits at {k_fmt:?}/{v_fmt:?} KV : {fit} tokens\n  \
                     KV cache needed     : {:.2} GiB at {want} tokens in {k_fmt:?}/{v_fmt:?}\n  \
                     free after weights  : {:.2} GiB ({:.2} GiB allocatable{}{} - {:.2} GiB \
                     {weights_label} - {:.2} GiB upload staging beyond the reserve - {:.2} GiB \
                     held for the driver's own later allocations){retake_note}\n\
                     Try a smaller window (--ctx N / INFR_CTX=N), an explicit q8_0 cache \
                     (INFR_KV_TYPE_K=q8_0 INFR_KV_TYPE_V=q8_0), the CPU backend (INFR_DEV=cpu), or \
                     a smaller quant of the model. The cache could not be spilled to system RAM \
                     here: kv.overflow (INFR_KV_OVERFLOW) is on by default, so it was turned off, \
                     or this device cannot spill (unified memory, or no VK_EXT_memory_budget).",
                    gib(need),
                    gib(free),
                    gib(vram.alloc_room()),
                    if vram.live { ", live" } else { ", heap" },
                    vram.limit_note(),
                    gib(held.weights),
                    gib(held.staging),
                    gib(held.reserve),
                ))
            }
        }
    }

    /// The default context's spill at `ctx` tokens, checked at the footprint `held`/`streamed`:
    /// the room it leaves must keep the run's reserve ([`refuse_spill_short_of_room`]) and the
    /// host must hold the part that spills ([`refuse_unhostable_ctx`]).
    ///
    /// [`refuse_spill_short_of_room`]: Self::refuse_spill_short_of_room
    /// [`refuse_unhostable_ctx`]: Self::refuse_unhostable_ctx
    fn refuse_default_spill(
        &self,
        vk: &infr_vulkan::VulkanBackend,
        ctx: usize,
        held: PreloadHeld,
        streamed: bool,
    ) -> Result<()> {
        self.refuse_spill_short_of_room(vk, ctx, held, streamed)?;
        self.refuse_unhostable_ctx(vk, ctx, 1, held, streamed)
    }

    /// The fit before the load for a context the USER chose (`--ctx N` / `INFR_CTX=N`), which is
    /// never clamped ([`explicit_ctx_rung`]), and whose KV format is never lowered to make it fit:
    /// under `kv.overflow` a window that `n_slots` caches do not hold in the session's formats is
    /// kept as asked with its cache to be spilled; without it, one whose cache cannot land at all
    /// is refused by `crate::seam::refuse_unallocatable_kv` (here, by
    /// [`refuse_explicit_ctx`](Self::refuse_explicit_ctx), and again once the weights are
    /// resident). The window itself is never changed, so the caller opens `want`.
    fn fit_explicit_ctx(
        &self,
        vk: &infr_vulkan::VulkanBackend,
        want: usize,
        n_slots: usize,
    ) -> Option<crate::seam::CtxRung> {
        let fit = self.kv_fit_ctx_slots(vk, n_slots)?; // `None`: pure recurrent-state arch.
        Some(explicit_ctx_rung(
            want,
            n_slots,
            infr_core::backend::Backend::kv_spill_armed(vk),
            fit,
        ))
    }

    /// The refuse rung for a context the USER chose, taken before any weight is loaded: `Err` when
    /// even the smallest KV cache `n_slots` windows of `want` tokens could still allocate
    /// (`crate::seam::kv_floor_alloc_bytes`) cannot fit the device at all, or, when
    /// [`fit_explicit_ctx`](Self::fit_explicit_ctx)'s `rung` spills the cache, when the part that
    /// spills does not fit the host ([`refuse_unhostable_ctx`](Self::refuse_unhostable_ctx)). Runs
    /// after it, under the same placement scope.
    fn refuse_explicit_ctx(
        &self,
        vk: &infr_vulkan::VulkanBackend,
        want: usize,
        n_slots: usize,
        rung: Option<crate::seam::CtxRung>,
    ) -> Result<()> {
        crate::seam::debug_assert_scope_for(vk);
        if let Some(crate::seam::CtxRung::Spill(ctx)) = rung {
            // The part of the cache that spills depends on the footprint placement settles on,
            // which the explicit path cannot know before the load: the weights resident, or, for a
            // model that can page or stream, less of them. Refuse only when the host cannot hold
            // the spill at any of those footprints; placement re-checks it beside the host tier it
            // sizes.
            // The lighter footprints are priced only when the resident one is refused, and by fits
            // that pin nothing: placement decides what the session runs.
            let resident =
                self.refuse_unhostable_ctx(vk, ctx, n_slots, self.preload_held(vk), false);
            if resident.is_err() {
                let lighter = if let Some((_, p_held)) = self.paged_preload_fit(vk) {
                    Some((p_held, false))
                } else {
                    self.streamed_preload_fit(vk)
                        .map(|(_, s_held)| (s_held, true))
                };
                match lighter {
                    Some((held, streamed))
                        if self
                            .refuse_unhostable_ctx(vk, ctx, n_slots, held, streamed)
                            .is_ok() => {}
                    _ => resident?,
                }
            }
        }
        let (k_fmt, v_fmt) = self.kv_fit_fmts();
        let sizes = crate::seam::kv_floor_alloc_bytes(
            &self.cfg,
            &self.ecfg,
            want,
            n_slots,
            infr_core::backend::Backend::kv_row_align(vk),
            k_fmt,
            v_fmt,
        );
        crate::seam::refuse_unallocatable_kv(
            &self.ecfg,
            infr_core::backend::Backend::kv_spill_armed(vk),
            &sizes,
            // A pre-load refusal: the bare room (`refuse_unallocatable_kv`'s doc has the rule).
            Some(vk.alloc_room()),
            want,
            k_fmt,
            v_fmt,
            "on this device before the weights load",
            || {
                self.kv_fit_ctx_slots(vk, n_slots)
                    .map(|f| f / n_slots.max(1))
            },
        )
    }

    /// The VRAM-fit KV capacity in tokens: the LARGEST context whose KV cache — priced as the
    /// exact allocation the runner will make — plus the dense activation reserve still fits the
    /// device's AVAILABLE memory after what the loaded weights will hold
    /// ([`preload_held`](Self::preload_held)) (live free bytes when
    /// VK_EXT_memory_budget is present, so call this BEFORE the weights upload while `available`
    /// still includes their space). Honors the per-layer KV geometry, the SWA ring, and the
    /// runner's KV-dtype env overrides (INFR_KV_TYPE_K/V).
    ///
    /// RAW: may return a value below [`crate::seam::MIN_SESSION_CTX`] (down to `0`) when the
    /// weights leave no usable room — [`clamp_default_ctx`](Self::clamp_default_ctx)'s refuse
    /// rung is the reader of that. `None` for a pure recurrent-state arch (no per-token KV).
    /// Extra KV slots (INFR_KV_SLOTS forks) aren't modeled — the alloc-time budget guard remains
    /// the backstop.
    ///
    /// All the arithmetic lives in [`crate::seam::kv_fit_ctx_for`] (GPU-free, unit-tested); this
    /// only collects the device's VRAM figures, what the loaded weights will hold and the dtypes.
    fn kv_fit_ctx(&self, vk: &infr_vulkan::VulkanBackend) -> Option<usize> {
        self.kv_fit_ctx_held(vk, self.preload_held(vk).total())
    }

    /// [`kv_fit_ctx`](Self::kv_fit_ctx) for `n_slots` sessions sharing the backend: the
    /// tokens their caches hold in total, after the decode logits row each slot beyond the first
    /// holds ([`crate::seam::extra_slot_logits_rows`]; the first's is in the activation reserve).
    fn kv_fit_ctx_slots(&self, vk: &infr_vulkan::VulkanBackend, n_slots: usize) -> Option<usize> {
        let rows = crate::seam::extra_slot_logits_rows(&self.cfg, n_slots);
        self.kv_fit_ctx_held(vk, self.preload_held(vk).total() + rows)
    }

    /// [`kv_fit_ctx`](Self::kv_fit_ctx) with the device memory held beside the cache given
    /// as `held` rather than always priced resident ([`preload_held`](Self::preload_held)): the fit
    /// at a footprint the caller has already priced. Its callers pass the resident footprint;
    /// the paged and streamed retakes price their own footprints with [`crate::seam::paged_fit_ctx`]
    /// and [`crate::seam::dense_stream_fit_ctx`] instead.
    fn kv_fit_ctx_held(&self, vk: &infr_vulkan::VulkanBackend, held: u64) -> Option<usize> {
        // The fit walks the prefill chunk heights placement could settle on, read from the pins.
        crate::seam::debug_assert_scope_for(vk);
        let vram = vk.vram();
        let (k_fmt, v_fmt) = self.kv_fit_fmts();
        // The snapshot goes in whole: `kv_fit_ctx_for` derives its budget from the allocator's OWN
        // ceiling (`VramInfo::alloc_room`), not from the raw free figure — the VRAM guard reserves
        // the snapshot's `guard_headroom` below it and refuses anything reaching into it. Budgeting
        // against `vram.available` planned a context past what could ever be allocated, and — now
        // that the rest of this math is exact rather than 5%-shy — that overhang landed as a
        // mid-prefill alloc failure. The placement sweeps derive from the same function, so the
        // context this validates is one placement will actually take (`seam`'s drift tests).
        crate::seam::kv_fit_ctx_for(
            &self.cfg,
            &self.ecfg,
            held,
            &vram,
            crate::seam::KvAlign::of(vk),
            k_fmt,
            v_fmt,
        )
    }

    /// What the device will hold beside the KV cache and the activation reserve once the weights
    /// are loaded, priced before the load as the post-load re-clamp
    /// (`crate::seam::reclamp_ctx_to_live_room`) will measure it: the weights as the resident
    /// arena commits them at the least ([`crate::seam::weight_arena_floor`]) plus the pre-load
    /// allowance for first-fit arena tails and driver memory
    /// ([`crate::seam::with_preload_weight_overhead`]), the part of the upload staging the reserve
    /// does not cover (the ring is freed before the re-clamp reads the room,
    /// [`crate::seam::staging_past_reserve`]), and the reserve the re-clamp holds back for the
    /// driver's later allocations. So the context sized here is one the re-clamp keeps without
    /// systematically over-committing near-ceiling loads.
    ///
    /// An MoE model is priced the same way, experts included: the fit assumes its experts
    /// resident, and the binder uploads resident expert banks into the same arena through the same
    /// staging ring.
    fn preload_held(&self, vk: &infr_vulkan::VulkanBackend) -> PreloadHeld {
        let (weights, staging) =
            crate::seam::resident_load_held(vk, &self.gguf, &self.cfg, &self.ecfg);
        PreloadHeld {
            weights,
            staging,
            reserve: vk.vram().post_kv_reserve,
        }
    }

    /// The fit a default context gets when the whole footprint leaves no usable cache on this
    /// device but the model's expert banks can page: the device holds only what stays resident
    /// (every non-expert weight, plus the pager's arena floor and upload ring), the upload staging
    /// past the reserve and the re-clamp's reserve, and the experts stream through their host tier
    /// — which is what
    /// placement does at any context when the banks do not fit. `None` when no expert bank can
    /// page, so a dense model, a dense half that does not fit, or a model with no probe still
    /// refuses.
    ///
    /// Returns the fit and the held bytes it was priced with.
    fn paged_preload_fit(&self, vk: &infr_vulkan::VulkanBackend) -> Option<(usize, PreloadHeld)> {
        let (weights, staging) =
            crate::seam::paged_load_held(vk, &self.gguf, &self.cfg, &self.ecfg)?;
        let held = PreloadHeld {
            weights,
            staging,
            reserve: vk.vram().post_kv_reserve,
        };
        // At the session's chunk only: the paged placement prices `moe_kv_and_act_at` there and
        // never walks the ladder, so a fit admitted at a shorter rung would be one the grant
        // cannot host (`paged_fit_ctx`).
        let (k_fmt, v_fmt) = self.kv_fit_fmts();
        let fit = crate::seam::paged_fit_ctx(
            &self.cfg,
            &self.ecfg,
            held.total(),
            &vk.vram(),
            crate::seam::KvAlign::of(vk),
            k_fmt,
            v_fmt,
        )?;
        Some((fit, held))
    }

    /// The fit a default context gets when the whole footprint leaves no usable cache on this
    /// device but the model's dense layers can stream: the device holds only what stays resident
    /// (every tensor no streamable group covers, at its arena floor, plus the streaming arenas'
    /// slot floor and upload ring), the upload staging past the reserve and the re-clamp's reserve,
    /// and the per-layer weights stream through those arenas — which is what placement does at any
    /// context when the resident footprint does not fit. Priced by
    /// [`crate::seam::dense_stream_fit_ctx`], which adds the layer-major prefill's residual stream
    /// the streamed session holds beside the arenas. Pure: the rung the served window is admitted
    /// at is pinned only when the clamp adopts the retake
    /// ([`pin_streamed_retake`](Self::pin_streamed_retake)). `None` when no dense group can stream,
    /// and for an MoE model: placement's dense streaming tier runs only when the model has no MoE,
    /// so a streamed fit would price a session placement never opens.
    ///
    /// Returns the fit and the held bytes it was priced with.
    fn streamed_preload_fit(
        &self,
        vk: &infr_vulkan::VulkanBackend,
    ) -> Option<(usize, PreloadHeld)> {
        if self.cfg.moe.is_some() {
            return None;
        }
        let (weights, staging) =
            crate::seam::dense_stream_load_held(vk, &self.gguf, &self.cfg, &self.ecfg)?;
        let held = PreloadHeld {
            weights,
            staging,
            reserve: vk.vram().post_kv_reserve,
        };
        let (k_fmt, v_fmt) = self.kv_fit_fmts();
        let align = crate::seam::KvAlign::of(vk);
        let vram = vk.vram();
        let fit = crate::seam::dense_stream_fit_ctx(
            &self.cfg,
            &self.ecfg,
            held.total(),
            &vram,
            align,
            k_fmt,
            v_fmt,
        )?;
        Some((fit, held))
    }

    /// Pin the rung the SERVED window of an adopted streamed retake was admitted at:
    /// `post_load_ctx` serves `want` when the fit holds it whole, so a fit above `want` must pin
    /// the rung `want` admits, not the shorter one the raw fit would. Placement's streaming sweep
    /// prices whatever `ubatch_rows` answers and may only lower it (`repin_ubatch_lower`), so this
    /// is what makes the fit and its grant one decision. A fit below the minimum pins nothing: the
    /// spill rung repins to its own chunk at placement. Called only for a retake the clamp
    /// adopts, so a footprint that is priced and passed over leaves no pin behind.
    fn pin_streamed_retake(
        &self,
        vk: &infr_vulkan::VulkanBackend,
        held: PreloadHeld,
        fit: usize,
        want: usize,
    ) {
        let (k_fmt, v_fmt) = self.kv_fit_fmts();
        let _ = crate::seam::pin_streamed_fit_rung(
            &self.cfg,
            &self.ecfg,
            held.total(),
            fit,
            want,
            &vk.vram(),
            crate::seam::KvAlign::of(vk),
            k_fmt,
            v_fmt,
        );
    }

    /// The per-side KV dtypes a fit/footprint estimate must price ([`crate::seam::kv_fit_fmts`]).
    fn kv_fit_fmts(&self) -> (DType, DType) {
        crate::seam::kv_fit_fmts(&self.cfg, &self.ecfg)
    }

    /// How `n_slots` caches of `ctx` tokens would divide between device memory and system RAM
    /// under `kv.overflow`, priced before the load: the room `held` leaves — the footprint the
    /// refusal retake took, never a heavier one — less the spill reserve
    /// ([`crate::seam::spill_split_held`]), in the formats the runner will allocate. The room
    /// counts what the backend gives back before it places a buffer in system RAM
    /// ([`infr_vulkan::VramInfo::held`]), as the placement and the re-clamp's split do.
    fn preload_spill_split(
        &self,
        vk: &infr_vulkan::VulkanBackend,
        ctx: usize,
        n_slots: usize,
        held: PreloadHeld,
        streamed: bool,
    ) -> (crate::seam::KvSplit, DType, DType) {
        crate::seam::debug_assert_scope_for(vk);
        let (k_fmt, v_fmt) = self.kv_fit_fmts();
        let vram = vk.vram();
        let split = crate::seam::spill_split_held(
            &self.cfg,
            &self.ecfg,
            ctx,
            n_slots,
            crate::seam::KvAlign::of(vk),
            k_fmt,
            v_fmt,
            vram.alloc_room().saturating_add(vram.held),
            held.weights,
            held.staging,
            streamed,
            vram.post_kv_reserve,
        );
        (split, k_fmt, v_fmt)
    }

    /// The default context's spill rung, refused before the load when the room the load's weights
    /// leave cannot keep the run's reserve beside a cache wholly in system RAM
    /// ([`crate::seam::refuse_spill_short_of_reserve`], which the re-clamp after the load applies
    /// to the measured room), so the refusal is not left until the weights are uploaded. `held`
    /// and `streamed` are the footprint the fit retook. `held.weights` carries the pre-load
    /// allowance for the arena's tails and the driver's memory
    /// ([`crate::seam::with_preload_weight_overhead`]), which the measured room does not need, so
    /// this can refuse a room by up to that allowance that the re-clamp would keep: the same
    /// conservative price the fit's clamp already pays. Not applied to an explicit window: its
    /// weights may stream where this would price them resident, and placement re-checks the spill
    /// against what it decides.
    fn refuse_spill_short_of_room(
        &self,
        vk: &infr_vulkan::VulkanBackend,
        ctx: usize,
        held: PreloadHeld,
        streamed: bool,
    ) -> Result<()> {
        let ubatch = crate::seam::spill_ubatch(&self.ecfg);
        let terms = crate::seam::kv_spill_reserve_terms(
            &self.cfg,
            &self.ecfg,
            ctx,
            ubatch,
            streamed,
            vk.vram().post_kv_reserve,
        );
        let room =
            crate::seam::spill_room_held(&self.cfg, vk.alloc_room(), held.weights, held.staging, 1);
        crate::seam::refuse_spill_short_of_reserve(
            ctx,
            ubatch,
            room,
            &terms,
            "once its weights are resident (priced before the load)",
        )
    }

    /// The spill rung's refusal before the load: `Err` when the part of `n_slots` caches of `ctx`
    /// tokens that would spill ([`preload_spill_split`](Self::preload_spill_split)) does not fit
    /// what a run may take of the memory the host reports free
    /// ([`crate::seam::refuse_unhostable_kv`]). Priced from the footprint the load will hold —
    /// `held`, `streamed` — so a model whose experts page or whose layers stream is refused only
    /// when its own footprint's spill does not fit the host. Placement checks it again beside a
    /// host tier it sizes, and the re-clamp after the load against the measured room.
    fn refuse_unhostable_ctx(
        &self,
        vk: &infr_vulkan::VulkanBackend,
        ctx: usize,
        n_slots: usize,
        held: PreloadHeld,
        streamed: bool,
    ) -> Result<()> {
        let (split, k_fmt, v_fmt) = self.preload_spill_split(vk, ctx, n_slots, held, streamed);
        tracing::debug!(
            ctx,
            n_slots,
            kv_vram_bytes = split.vram,
            kv_host_bytes = split.host,
            streamed,
            "kv overflow: the spilled cache priced before the load"
        );
        // No host tier is sized yet (placement sizes one only for weights that stream, and
        // re-checks the spill against it then), so nothing is committed beside the spill here.
        crate::seam::refuse_unhostable_kv(
            ctx,
            split,
            infr_core::hostmem::available_bytes(),
            0,
            k_fmt,
            v_fmt,
        )
    }

    /// Greedy generation on the Vulkan seam through a persistent session (see
    /// [`vulkan_session`](Self::vulkan_session)). `stats.n_prompt` reports the tokens actually
    /// PREFILLED (the un-cached suffix) — the TTFT-honest count.
    pub fn generate_vulkan_session(
        &self,
        session: &mut DenseVulkanSession,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        self.generate_vulkan_session_constrained(session, prompt, max_new, None, req, on_piece)
    }

    /// Token-id twin of [`generate_vulkan_session`](Self::generate_vulkan_session): the same
    /// persistent-session call (warm prefix reuse, per-session placement scope, the post-cold-init
    /// context refresh), returning the raw ids a caller must compare token for token — plan 14 Q's
    /// promotion check compares a session before and after a layer is promoted, and both with the
    /// all-resident run.
    pub fn generate_vulkan_session_ids(
        &self,
        session: &mut DenseVulkanSession,
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        let slot = session
            .pool
            .pick(&session.be, &self.cfg, &session.cfg, prompt_tokens, None)?;
        let max_ctx = session.max_ctx;
        let budget = reply_budget(max_new, max_ctx, prompt_tokens.len());
        let _scope = crate::seam::PlacementScope::enter(session.pins().clone());
        let res = crate::seam::generate_dense_vulkan_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            budget,
            on_id,
            &mut session.pool.slots[slot],
            max_ctx,
            None,
            None,
        );
        session.refresh_max_ctx(slot);
        let (generated, _stats) = res?;
        Ok(generated)
    }

    /// [`generate_vulkan_session`](Self::generate_vulkan_session) with an optional llguidance
    /// grammar constraint (serve's forced tool_choice) applied to the decode.
    pub fn generate_vulkan_session_constrained(
        &self,
        session: &mut DenseVulkanSession,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        mut on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let mut acc: Vec<u32> = Vec::new();
        let mut printed = crate::StreamOffsets::default();
        let slot = session.pool.pick(
            &session.be,
            &self.cfg,
            &session.cfg,
            &prompt_tokens,
            req.and_then(|r| r.tenant()),
        )?;
        let max_ctx = session.max_ctx;
        let budget = reply_budget(max_new, max_ctx, prompt_tokens.len());
        // Resolve `ubatch_rows` against THIS session's pins (warm calls must agree
        // with the buffers placement sized) — never a process-global cell shared across models.
        let _scope = crate::seam::PlacementScope::enter(session.pins().clone());
        let res = crate::seam::generate_dense_vulkan_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            budget,
            |id| stream_token(&self.tokenizer, &mut acc, &mut printed, id, &mut on_piece),
            &mut session.pool.slots[slot],
            max_ctx,
            constraint,
            req,
        );
        // The cold init may have re-clamped the window against the memory the device reported free
        // once the weights were resident (`crate::seam::reclamp_ctx_to_live_room`), so the slot's
        // KV cache — not this field's opening value — is the authority. Refresh it unconditionally
        // (even on error, since cold init populates the slot before the prompt-fit check), or every
        // later turn would cap `max_new` against a window that was never allocated.
        session.refresh_max_ctx(slot);
        let (_generated, mut stats) = res?;
        finish_stream(
            &self.tokenizer,
            &acc,
            &mut printed,
            tail_flush(req),
            &mut on_piece,
        );
        let effective_budget = reply_budget(max_new, session.max_ctx, prompt_tokens.len());
        stats.ctx_full = crate::ran_out_of_context(max_new, effective_budget, &stats);
        Ok(stats)
    }

    /// The engine configuration this model was loaded with, which every backend and session it
    /// opens shares.
    pub fn engine_config(&self) -> &std::sync::Arc<crate::EngineConfig> {
        &self.ecfg
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// The open GGUF handle — MTP (issue #33) needs it to resolve/upload the head's own
    /// tensors (`crate::mtp::load_mtp_head` / `MtpHeadSession::new_cpu`/`new_vulkan`).
    pub fn gguf(&self) -> &Gguf {
        &self.gguf
    }

    /// The host f32 token-embedding table (`token_embd.weight`), dequantized ONCE on first call
    /// and cached — MTP (issue #33) gathers embedding rows from this on the host,
    /// mirroring every other embed-gather call site on this seam (see `crate::mtp::MtpHeadSession`).
    ///
    /// Lazy on purpose: the Vulkan/Metal dense path uploads `token_embd.weight` to the device in
    /// its native dtype and never calls this, so it must not pay the dequant (~4s / ~3.1 GiB on
    /// Qwen3-14B). `Config::from_gguf` validated the tensor exists at load; a truncated/corrupt file
    /// can still fail the dequant here, so this is FALLIBLE (see `crate::seam::TokenEmbd::get`).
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
            .get_ids()
            .to_vec())
    }

    /// Raw tokenizer accessor for callers outside this module that need incremental detok (the
    /// diffusion decode loop, Phase 3) via the shared [`crate::stream_token`] helper.
    pub(crate) fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// gemma4-E2B per-layer embedding tensors — threaded into the seam runners by callers that
    /// drive `generate_dense_vulkan_session` directly (`crate::parallel::ParallelSeam`).
    pub(crate) fn per_layer_embd(&self) -> Option<&PerLayerEmbd> {
        self.per_layer_embd.as_ref()
    }

    /// The PER-SLOT context for an N-slot `infr serve --parallel N` session.
    ///
    /// N slots means N KV caches, so the derived per-slot window is the VRAM-fit window DIVIDED by
    /// N: `min(n_ctx_train, kv_fit / N)`.
    ///
    /// **The invariant this buys is "cannot OOM", NOT "same VRAM".** Total KV across the N slots is
    /// `N * (kv_fit / N) = kv_fit` at most — i.e. it is bounded by exactly the same VRAM fit a
    /// 1-slot server is bounded by, so raising `-np` can never overflow a device that `-np 1` fit.
    /// It does NOT mean the footprint is unchanged: when the model's trained window sits BELOW the
    /// fit (Qwen3-14B: trained 40960, fit ~84000 on a 24 GiB card), `-np 1` only allocates the
    /// trained 40960 while `-np 4` allocates 4 x 21097 — more total KV, but still inside budget.
    /// The visible cost of parallelism is the per-request window shrinking (40960 -> 21097 here).
    ///
    /// `want` (from `--ctx` / `INFR_CTX`, sharing `infr_core::parse_size`'s grammar):
    /// - `None` — derive as above.
    /// - `Bytes(c)` — an explicit token count, used VERBATIM per slot and never clamped. Under
    ///   `kv.overflow` (the default) what `N * c` does not fit in device memory spills to system
    ///   RAM, the forks' share announced at startup; only with the spill off or disarmed does the
    ///   Vulkan alloc-time budget guard error cleanly (the user asked).
    /// - `Percent(f)` — `f` of the free-VRAM KV capacity IN TOTAL, split across the N slots
    ///   (`kv_fit * f / N`), so `--ctx 50%` means the same total VRAM at any `-np`.
    ///
    /// `n_slots <= 1` with `want: None` is EXACTLY [`clamp_default_ctx`](Self::clamp_default_ctx) —
    /// byte-for-byte today's default sizing.
    pub(crate) fn vulkan_slot_ctx(
        &self,
        vk: &infr_vulkan::VulkanBackend,
        n_slots: usize,
        want: Option<infr_core::SizeSpec>,
    ) -> Result<usize> {
        // The fit below prices the prefill chunk this model's sessions will run: capped when its
        // expert widths need it (`seam::moe_small_m_chunk_cap`), in the caller's scope.
        crate::seam::pin_model_chunk_cap(&self.cfg, vk);
        let n_slots = n_slots.max(1);
        // An explicit token count is the user's demand — honour it verbatim, at any N; the cache
        // keeps the session's formats and spills what does not fit (`kv.overflow`).
        if let Some(infr_core::SizeSpec::Bytes(c)) = want {
            let ctx = self.session_ctx((c as usize).max(1));
            let rung = self.fit_explicit_ctx(vk, ctx, n_slots);
            self.refuse_explicit_ctx(vk, ctx, n_slots, rung)?;
            return Ok(ctx);
        }
        let trained = self.session_ctx(self.cfg.n_ctx_train);
        if n_slots == 1 && want.is_none() {
            return self.clamp_default_ctx(vk, trained);
        }
        let Some(fit) = self.kv_fit_ctx_slots(vk, n_slots) else {
            return Ok(trained); // pure recurrent-state arch: no per-token KV to divide.
        };
        let budget = match want {
            Some(infr_core::SizeSpec::Percent(f)) => (fit as f64 * f) as usize,
            _ => fit,
        };
        // `MIN_SESSION_CTX` is the runner's own floor — below it a slot is useless and the alloc
        // guard's clear error is the better outcome than a silently-crippled window.
        let per_slot = (budget / n_slots).max(crate::seam::MIN_SESSION_CTX);
        let ctx = trained.min(per_slot);
        if ctx < trained {
            tracing::warn!(
                "ctx clamp: --parallel {n_slots} -> per-slot context {trained} -> {ctx} \
                 (each of the {n_slots} slots owns a full KV cache; their total stays within the \
                 same VRAM budget a single slot is held to). Set --ctx to override."
            );
        }
        Ok(ctx)
    }

    /// Detokenize ids back to text (`encode`'s twin, `skip_special_tokens=true` — matches
    /// `crate::stream_token`'s convention so a thinking model's `<|channel>thought`/`<channel|>`
    /// markers, which aren't in the tokenizer's added-specials set, still come through as text) —
    /// for callers that drive a decode loop directly on token ids (the diffusion decode loop's own
    /// tests) instead of through one of the `generate_*` string-in/string-out helpers.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| anyhow!("decode: {e}"))
    }

    /// DiffusionGemma Phase-1 validation: a causal prefill of `tokens` on the CPU reference
    /// backend, returning the LAST token's raw logits (`[vocab]`, pre-softmax, post-softcap). Not
    /// specific to diffusion-gemma — works for any arch on this seam — but this is its only
    /// caller today (see `docs/models/diffusion-gemma.md`).
    pub fn prefill_logits_cpu(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        crate::seam::verify_dense_cpu(
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
        )
    }

    /// [`prefill_logits_cpu`](Self::prefill_logits_cpu)'s MTP twin (issue #33,
    /// docs/models/mtp.md): ALSO returns the LM-head INPUT row (post-`output_norm`, pre-lm_head) for the
    /// same last-prompt-token row the logits came from — the `h_p` primitive the MTP driver
    /// needs, validated here via `lm_head(h) == logits`. Returns `(logits, h)`.
    pub fn prefill_logits_and_h_cpu(&self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        crate::seam::verify_dense_cpu_with_h(
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
        )
    }

    /// [`prefill_logits_and_h_cpu`](Self::prefill_logits_and_h_cpu)'s ALL-ROWS twin (MTP,
    /// issue #33): returns the LM-head input row for EVERY one of `tokens`, not just the last — the
    /// shape `crate::mtp::catch_up` needs to prime the head's KV over a whole prompt in one call
    /// (`docs/models/mtp.md`'s `process()` hook runs after every target ubatch, not just the sampled row).
    /// Dense non-MoE models only. Returns `(logits [tokens.len()*vocab], h [tokens.len()*n_embd])`.
    pub fn verify_logits_and_h_cpu(&self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        crate::seam::verify_rows_cpu_with_h(
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
        )
    }

    /// [`prefill_logits_cpu`](Self::prefill_logits_cpu)'s Vulkan twin, for the CPU/Vulkan
    /// cross-backend parity check.
    pub fn prefill_logits_vulkan(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        crate::seam::verify_dense_vulkan(
            &vk,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
        )
    }

    /// [`verify_logits_and_h_cpu`](Self::verify_logits_and_h_cpu)'s Vulkan twin, logits only:
    /// every position's next-token logits (`[tokens.len() * vocab]`) from one batched prefill
    /// forward. Dense non-MoE models only.
    pub fn verify_logits_vulkan(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        crate::seam::verify_rows_vulkan(
            &vk,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
        )
    }

    /// The KV context a [`forced_logits`](Self::forced_logits) run on Vulkan asking for
    /// `want_ctx` ([`crate::seam::forced_want_ctx`]) gets on this machine's device, with `edit`
    /// applied as that run would apply it. It costs a model load, not the run: the session is
    /// sized on a one-token prompt (`first`, any token of the vocabulary) and nothing runs. Less
    /// than `want_ctx`: the device's room or the model's own context limit shrank the session.
    pub fn forced_ctx_vulkan(
        &self,
        edit: impl FnOnce(&mut crate::EngineConfig),
        first: u32,
        want_ctx: usize,
    ) -> Result<usize> {
        let mut ec = (*self.ecfg).clone();
        edit(&mut ec);
        crate::seam::forced_ctx_vulkan(
            &self.gguf,
            &self.cfg,
            &std::sync::Arc::new(ec),
            self.embd(),
            self.per_layer_embd.as_ref(),
            first,
            want_ctx,
        )
    }

    /// Teacher-forced logits (see `crate::tolerance`): `prompt` through a fresh backend `on`,
    /// then `n_steps` decode steps, each feeding the token `next(step, row)` picks from the row
    /// just produced, with the logits captured at every position — the batched prefill's rows
    /// and each decode step's. `edit` adjusts a copy of this model's engine configuration for the
    /// run (a prefill chunk height, a tuning switch, a KV format), so one loaded model serves
    /// every configuration a comparison needs.
    ///
    /// `route` forces a routed-expert (MoE) model's routing as well: every router-selected layer
    /// then runs, at every position, on the experts `route` holds for it (another run's
    /// [`crate::seam::ForcedLogits::routing`], the reference's) instead of its own router's, so
    /// two backends cannot part ways at a router near tie. The run's own selections come back in
    /// its `routing` either way. `None` for a dense model, and for the run that sets the routing.
    #[allow(clippy::too_many_arguments)]
    pub fn forced_logits(
        &self,
        on: crate::seam::ForcedOn,
        edit: impl FnOnce(&mut crate::EngineConfig),
        prompt: &[u32],
        n_steps: usize,
        head: crate::seam::PrefillHead,
        route: Option<&crate::seam::Routing>,
        next: impl FnMut(usize, &[f32]) -> u32,
    ) -> Result<crate::seam::ForcedLogits> {
        let mut ec = (*self.ecfg).clone();
        edit(&mut ec);
        let ec = std::sync::Arc::new(ec);
        let (g, c, embd, ple) = (
            &self.gguf,
            &self.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
        );
        match on {
            crate::seam::ForcedOn::CpuReference | crate::seam::ForcedOn::Cpu => {
                crate::seam::forced_run_cpu(
                    on == crate::seam::ForcedOn::CpuReference,
                    None,
                    g,
                    c,
                    &ec,
                    embd,
                    ple,
                    prompt,
                    n_steps,
                    head,
                    route,
                    next,
                )
            }
            crate::seam::ForcedOn::Vulkan => crate::seam::forced_run_vulkan(
                g, c, &ec, embd, ple, prompt, n_steps, head, route, next,
            ),
        }
    }

    /// [`forced_logits`](Self::forced_logits) on an emulated CPU reference
    /// ([`infr_cpu::CpuBackend::reference_emulating`]): each op rounds what `emulation` says, and
    /// the graphs are built to `shape`, the GPU run's ([`crate::seam::ForcedLogits::shape`]),
    /// so that the ops `emulation` was made from are the ops this run computes. A graph, op or
    /// part of an op `emulation` does not file is an error when it executes.
    #[allow(clippy::too_many_arguments)]
    pub fn forced_logits_emulated(
        &self,
        emulation: std::sync::Arc<infr_cpu::emulation::Emulation>,
        shape: crate::seam::GraphShape,
        edit: impl FnOnce(&mut crate::EngineConfig),
        prompt: &[u32],
        n_steps: usize,
        head: crate::seam::PrefillHead,
        route: Option<&crate::seam::Routing>,
        next: impl FnMut(usize, &[f32]) -> u32,
    ) -> Result<crate::seam::ForcedLogits> {
        let mut ec = (*self.ecfg).clone();
        edit(&mut ec);
        crate::seam::forced_run_cpu(
            true,
            Some((emulation, shape)),
            &self.gguf,
            &self.cfg,
            &std::sync::Arc::new(ec),
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt,
            n_steps,
            head,
            route,
            next,
        )
    }

    /// A production greedy generation of `n` tokens after `prompt` on a fresh Vulkan backend, and
    /// the logits of one more per-token step on its session
    /// ([`crate::seam::GreedyTail`]). `edit` adjusts a copy of this model's engine
    /// configuration for the run, as in [`forced_logits`](Self::forced_logits):
    /// `spec.decode_chain` picks between the chained decode and one replay per token. Together
    /// with a [`forced_logits`](Self::forced_logits) run along the same tokens this is how the
    /// chained and the replayed decode, which no teacher-forced run exercises, are held to the
    /// per-token path one does.
    pub fn greedy_tail_vulkan(
        &self,
        edit: impl FnOnce(&mut crate::EngineConfig),
        prompt: &[u32],
        n: usize,
    ) -> Result<crate::seam::GreedyTail> {
        let mut ec = (*self.ecfg).clone();
        edit(&mut ec);
        crate::seam::greedy_tail_vulkan(
            &self.gguf,
            &self.cfg,
            &std::sync::Arc::new(ec),
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt,
            n,
        )
    }

    /// Plant `bug` in this model (`mutations` feature only): every graph it builds from now on, on
    /// every backend, carries it; no other loaded model does. One bug per model.
    #[cfg(feature = "mutations")]
    pub fn plant(&mut self, bug: crate::mutation::Planted) {
        crate::mutation::plant(&mut self.cfg, bug);
    }

    /// Open a Phase-2 DiffusionGemma denoise session on the CPU reference backend (see
    /// `docs/models/diffusion-gemma.md`): [`prefill`](DiffusionGemmaCpuSession::prefill) causally
    /// prefills the prompt ONCE (encoder scalars, KV rows `0..P`), then repeated
    /// [`denoise`](DiffusionGemmaCpuSession::denoise) calls forward the C-row canvas (decoder
    /// scalars, the bidirectional `Canvas` mask) against the SAME session — each call OVERWRITES
    /// KV rows `P..P+C`, so a caller can denoise the same block with a different partially-
    /// unmasked canvas over and over (the loop Phase 3 drives). `max_ctx` sizes the session's KV
    /// cache (must fit the whole prompt + canvas_length + any headroom for later blocks).
    pub fn diffusion_gemma_cpu_session(&self, max_ctx: usize) -> DiffusionGemmaCpuSession {
        DiffusionGemmaCpuSession {
            be: CpuBackend::new_with(self.ecfg.clone()),
            state: None,
            max_ctx,
        }
    }

    /// [`diffusion_gemma_cpu_session`](Self::diffusion_gemma_cpu_session)'s Vulkan twin, for the
    /// CPU/Vulkan cross-backend parity check.
    pub fn diffusion_gemma_vulkan_session(
        &self,
        max_ctx: usize,
    ) -> Result<DiffusionGemmaVulkanSession> {
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        Ok(DiffusionGemmaVulkanSession {
            state: None,
            max_ctx,
            pins: std::sync::Arc::new(
                crate::seam::PlacementPins::for_model(
                    &vk.capabilities(),
                    &self.cfg,
                    crate::seam::moe_experts_run_int8(&vk),
                )
                .with_decode_logits_of(&vk),
            ),
            be: vk,
        })
    }

    /// [`diffusion_gemma_vulkan_session`](Self::diffusion_gemma_vulkan_session)'s Metal twin
    /// (Phase D — see docs/models/diffusion-gemma.md's Metal note). The denoise path
    /// (`generate_dense_backend`'s `denoise_req` branch) is backend-generic, so this is exactly
    /// the Vulkan constructor with Metal's own weight-upload closure.
    #[cfg(target_os = "macos")]
    pub fn diffusion_gemma_metal_session(
        &self,
        max_ctx: usize,
    ) -> Result<DiffusionGemmaMetalSession> {
        let mtl = infr_metal::MetalBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("metal init: {e}"))?;
        Ok(DiffusionGemmaMetalSession {
            be: mtl,
            state: None,
            max_ctx,
        })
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

    /// Token-level bench on the CPU backend (no GPU), `llama-bench -ngl 0`-comparable: one
    /// discarded warm rep, then `reps` measured ones, each returning tokens/sec for ONE metric:
    /// `pg` = a whole (P prefill + G decode) turn, `n_gen > 0` = decode at `depth`, else prefill
    /// of `n_prompt` at `depth`. When `depth > 0` and [`Config::can_truncate_to_depth`] holds,
    /// the depth is filled once before the warm rep and the KV cache is truncated back to `depth`
    /// between reps; otherwise the cache is reset and refilled to `depth` untimed per rep. Only
    /// what follows `depth` is timed. Every step, warm or timed, feeds what `workload` says.
    pub fn bench_cpu(
        &self,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
    ) -> Result<Vec<f64>> {
        Ok(self
            .bench_cpu_reps(workload, n_prompt, n_gen, depth, pg, reps)?
            .into_iter()
            .map(|(ts, _)| ts)
            .collect())
    }

    /// [`bench_cpu`](Self::bench_cpu), each sample with the [`crate::GenStats`] of the call that
    /// was timed, so a test can read which rows that call prefilled and which it reused.
    pub(crate) fn bench_cpu_reps(
        &self,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
    ) -> Result<Vec<(f64, crate::GenStats)>> {
        let (samples, _) =
            self.bench_cpu_reps_inner(workload, n_prompt, n_gen, depth, pg, reps, false)?;
        Ok(samples
            .into_iter()
            .map(|(ts, stats, _, _)| (ts, stats))
            .collect())
    }

    /// Test-only entrypoint returning per-rep `(t/s, GenStats, generated_ids, final_logits)` plus
    /// the number of untimed depth fills executed, with `force_refill` to compare truncate-to-depth
    /// against resetting and refilling `depth` on every rep.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn bench_cpu_reps_traced(
        &self,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
        force_refill: bool,
    ) -> Result<(Vec<(f64, crate::GenStats, Vec<u32>, Vec<f32>)>, usize)> {
        self.bench_cpu_reps_inner(workload, n_prompt, n_gen, depth, pg, reps, force_refill)
    }

    #[allow(clippy::type_complexity)]
    fn bench_cpu_reps_inner(
        &self,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
        force_refill: bool,
    ) -> Result<(Vec<(f64, crate::GenStats, Vec<u32>, Vec<f32>)>, usize)> {
        let (p_eff, g_eff) = pg.unwrap_or((n_prompt, n_gen));
        // The most any call below feeds: the timed prompt (the depth, the rows it measures and
        // the frontier token) plus the decode. The slack keeps a tiny shape from sizing the KV
        // below what the warm feeds.
        let want = depth + p_eff.max(1) + g_eff + 16;
        let vocab = self.cfg.vocab;
        let reuse_depth = !force_refill
            && depth > 0
            && self.cfg.can_truncate_to_depth()
            && pg.is_none_or(|(p, _)| p > 0);
        self.with_cpu(|res| {
            // The depth warm's ids must be a prefix of the timed run's, so the KV the warm left is
            // reused and the timed call prefills only the suffix; every workload's prompts are
            // prefixes of its longer ones.
            let mut run = |prompt_len: usize,
                           gen: usize,
                           state: &mut Option<crate::seam::SeamKv>|
             -> Result<(Vec<u32>, crate::GenStats, Vec<f32>)> {
                let prompt = workload.prompt(prompt_len.max(1), vocab)?;
                let req = workload.decode_req(prompt.len(), gen, vocab);
                let (generated, stats) = crate::seam::generate_dense_cpu_session(
                    res,
                    &self.gguf,
                    &self.cfg,
                    &self.ecfg,
                    self.embd(),
                    self.per_layer_embd.as_ref(),
                    &prompt,
                    gen,
                    None, // constraint
                    // A sole sequence: env sampling, no abort latch, no gate; only the decode feed.
                    req.as_ref(),
                    |_| {},
                    state,
                    want,
                )?;
                let logits = if gen > 0 {
                    let mut buf = vec![0.0f32; vocab];
                    if let Some(st) = state.as_ref() {
                        st.logits.read(&res.be, &mut buf)?;
                    }
                    buf
                } else {
                    Vec::new()
                };
                Ok((generated, stats, logits))
            };
            let mut depth_fills = 0usize;
            let mut state: Option<crate::seam::SeamKv> = None;
            if reuse_depth {
                crate::with_profiling_suppressed(|| run(depth + 1, 0, &mut state))?;
                depth_fills += 1;
            }
            // ONE rep, exactly as measured, so the discarded warm rep and the measured ones run
            // byte-identical code: a warm rep that differs from a timed one is a second
            // measurement of something else. Its decode feeds the ids the timed reps feed, so a
            // MoE model routes through the experts the timed reps will touch, and every weight
            // they read is faulted in from the mapping.
            let mut one_rep =
                |state: &mut Option<crate::seam::SeamKv>|
                 -> Result<(f64, crate::GenStats, Vec<u32>, Vec<f32>)> {
                    if reuse_depth {
                        if let Some(st) = state.as_mut().filter(|st| st.cached_len() >= depth) {
                            st.truncate_to(depth);
                        } else {
                            if let Some(st) = state.as_mut() {
                                st.reset();
                            }
                            crate::with_profiling_suppressed(|| run(depth + 1, 0, state))?;
                            depth_fills += 1;
                        }
                    } else {
                        if let Some(st) = state.as_mut() {
                            st.reset();
                        }
                        if depth > 0 {
                            // `depth + 1`, for the reason the timed prefill below adds one: at
                            // `gen == 0` the decode loop breaks before feeding the frontier token,
                            // so a warm of `n` tokens leaves only `n - 1` KV rows resident, and a
                            // bare `depth` would leave the cache a row short for the timed call to
                            // absorb.
                            crate::with_profiling_suppressed(|| run(depth + 1, 0, state))?;
                            depth_fills += 1;
                        }
                    }
                    if let Some((p, g)) = pg {
                        // A coding-agent turn: prompt ingest and reply generation timed together.
                        let (gen_ids, s, logits) = run(depth + p, g, state)?;
                        Ok((
                            (p + g) as f64 / (s.prompt_secs + s.decode_secs).max(1e-9),
                            s,
                            gen_ids,
                            logits,
                        ))
                    } else if n_gen > 0 {
                        // Decode at depth: the 1-token suffix feeds the loop, and the decode is
                        // the timed part.
                        let (gen_ids, s, logits) = run(depth + 1, n_gen, state)?;
                        Ok((n_gen as f64 / s.decode_secs.max(1e-9), s, gen_ids, logits))
                    } else {
                        // +1: the suffix's last token is the decode feed and is never processed
                        // at `gen == 0`, so `depth + n` would time n - 1 rows.
                        let (gen_ids, s, logits) = run(depth + n_prompt + 1, 0, state)?;
                        Ok((
                            n_prompt as f64 / s.prompt_secs.max(1e-9),
                            s,
                            gen_ids,
                            logits,
                        ))
                    }
                };
            crate::with_profiling_suppressed(|| one_rep(&mut state))?;
            let samples = (0..reps)
                .map(|_| one_rep(&mut state))
                .collect::<Result<Vec<_>>>()?;
            Ok((samples, depth_fills))
        })
    }

    /// Run the dense decode through the agnostic compute seam on the **Vulkan** backend — the GPU
    /// twin of [`generate_cpu`](Self::generate_cpu). Each native-dtype GGUF weight is padded + uploaded
    /// to VRAM (the CPU path maps it zero-copy instead); the per-token [`infr_core::graph::Graph`] is
    /// compiled + executed by `VulkanBackend`; greedy tokens are detokenized. Same graph, two
    /// backends — this is the end-to-end dense CPU↔GPU parity path.
    pub fn generate_dense_vulkan(&self, prompt: &str, max_new: usize) -> Result<String> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        let (generated, _stats) = crate::seam::generate_dense_vulkan(
            &vk,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            |_| {},
        )?;
        self.tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("decode: {e}"))
    }

    /// Token-level Vulkan greedy generation: prefill the given prompt token ids and stream each
    /// GENERATED token id through `on_id` (BOS/template handling is entirely the caller's — nothing
    /// is prepended). Returns the generated ids. The id-exact, Vulkan-backed counterpart to
    /// [`Self::generate_cpu_ids`] — used for token-identity checks (CPU oracle, paged-vs-resident
    /// MoE) that need raw ids rather than detokenized text. A fresh [`infr_vulkan::VulkanBackend`]
    /// per call (like [`Self::generate_dense_vulkan`]) — every weight re-uploads, so the MoE
    /// placement decision (resident/host-visible/paged — see `generate_dense_vulkan_session`) is
    /// re-made fresh each call, which is exactly what a paged-vs-resident A/B needs.
    pub fn generate_vulkan_ids(
        &self,
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        let (generated, _stats) = crate::seam::generate_dense_vulkan(
            &vk,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            max_new,
            on_id,
        )?;
        Ok(generated)
    }

    /// Multi-GPU PIPELINE (layer-split) twin of [`generate_dense_vulkan`](Self::generate_dense_vulkan):
    /// split this model's transformer layers across the physical `devices` (e.g. `[0, 1]`), each
    /// layer's weights + KV resident on its device, the residual handed across at the boundary.
    /// BIT-IDENTICAL to the single-device path (same ops + per-device kernels). Dense models only.
    pub fn generate_dense_vulkan_pipeline(
        &self,
        devices: &[usize],
        prompt: &str,
        max_new: usize,
    ) -> Result<String> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let (generated, _stats) = crate::seam::generate_dense_vulkan_pipeline(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            |_| {},
        )?;
        self.tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("decode: {e}"))
    }

    /// Token-id twin of [`generate_dense_vulkan_pipeline`](Self::generate_dense_vulkan_pipeline)
    /// (raw ids for a bit-identity check vs [`generate_vulkan_ids`](Self::generate_vulkan_ids)).
    pub fn generate_pipeline_ids(
        &self,
        devices: &[usize],
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        let (generated, _stats) = crate::seam::generate_dense_vulkan_pipeline(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            max_new,
            on_id,
        )?;
        Ok(generated)
    }

    /// Multi-GPU TENSOR-PARALLEL (dense) twin of [`generate_dense_vulkan`](Self::generate_dense_vulkan):
    /// each layer's weight matrices are SHARDED across the physical `devices` (column-parallel
    /// q/k/v/gate/up, row-parallel o/down), every device computes its shard and the partials are
    /// all-reduced per attention + per FFN. Output equals single-device to reduction-order tolerance.
    /// Dense models only. `devices` of length 1 is the identity (single-rank) reference.
    pub fn generate_dense_vulkan_tp(
        &self,
        devices: &[usize],
        prompt: &str,
        max_new: usize,
    ) -> Result<String> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let (generated, _stats) = crate::seam::generate_dense_vulkan_tp(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            |_| {},
        )?;
        self.tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("decode: {e}"))
    }

    /// Token-id twin of [`generate_dense_vulkan_tp`](Self::generate_dense_vulkan_tp) — raw ids for
    /// the `tensor_parallel_matches_single_device` correctness check (single-rank vs multi-rank).
    pub fn generate_tp_ids(
        &self,
        devices: &[usize],
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        let (generated, _stats) = crate::seam::generate_dense_vulkan_tp(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            max_new,
            on_id,
        )?;
        Ok(generated)
    }

    /// Multi-GPU EXPERT-PARALLEL (MoE) twin of [`generate_dense_vulkan`](Self::generate_dense_vulkan):
    /// the model's experts are split across the physical `devices` (rank `r` owns experts
    /// `[r·E/W, (r+1)·E/W)`), the router + attention run replicated on every rank, and one P2P
    /// all-reduce per MoE layer combines the partial expert outputs. Output equals single-device to
    /// reduction-order tolerance. MoE models only. `devices` of length 1 is the identity reference.
    pub fn generate_moe_vulkan_ep(
        &self,
        devices: &[usize],
        prompt: &str,
        max_new: usize,
    ) -> Result<String> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let (generated, _stats) = crate::seam::generate_moe_vulkan_ep(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            |_| {},
        )?;
        self.tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("decode: {e}"))
    }

    /// Token-id twin of [`generate_moe_vulkan_ep`](Self::generate_moe_vulkan_ep) — raw ids for the
    /// `expert_parallel_matches_single_device` correctness check (single-rank vs multi-rank).
    pub fn generate_ep_ids(
        &self,
        devices: &[usize],
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        let (generated, _stats) = crate::seam::generate_moe_vulkan_ep(
            devices,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            max_new,
            on_id,
        )?;
        Ok(generated)
    }

    /// Token-level bench on the Vulkan seam, llama-bench-comparable: ONE weight upload (a
    /// persistent session) + an untimed pipeline warmup, then per rep — rewind the KV to `depth`
    /// (when `depth > 0` and [`Config::can_truncate_to_depth`] holds, filling `depth` once before
    /// the warm rep and truncating back to `depth` between reps; otherwise resetting and refilling
    /// to `depth` untimed per rep), and time ONE metric: `pg` = a whole (P prefill + G decode)
    /// turn, `n_gen > 0` = decode at depth, else prefill of `n_prompt` at depth. Every step, warm
    /// or timed, feeds what `workload` says. Returns the per-rep tokens/sec samples AND the
    /// [`BenchPlacement`] the run actually used, so the number can be attributed after the fact
    /// instead of being an unlabelled throughput figure.
    pub fn bench_vulkan(
        &self,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
        pg: Option<(usize, usize)>,
        reps: usize,
    ) -> Result<(Vec<f64>, BenchPlacement)> {
        let vk = infr_vulkan::VulkanBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("vulkan init: {e}"))?;
        // One scope over every rep: they share one session, sized against these pins.
        let _scope = crate::seam::enter_model_scope(&vk, &self.cfg);
        let (p_eff, g_eff) = pg.unwrap_or((n_prompt, n_gen));
        // +16: the untimed warmup runs an 8-prompt + 2-gen turn through the SAME session, so the
        // KV must fit it even when the measured shape is tiny (pp2 with +8 sized the cache to 10
        // and the warmup itself overflowed it).
        let want = depth + p_eff.max(1) + g_eff + 16;
        // The depth warm's ids must be a prefix of the timed run's, so the session reuses the warm
        // KV and times only the suffix; every workload's prompts are prefixes of its longer ones.
        let vocab = self.cfg.vocab;
        let reuse_depth =
            depth > 0 && self.cfg.can_truncate_to_depth() && pg.is_none_or(|(p, _)| p > 0);
        let mut state: Option<crate::seam::SeamKv> = None;
        let run = |prompt_len: usize,
                   gen: usize,
                   state: &mut Option<crate::seam::SeamKv>|
         -> Result<crate::GenStats> {
            let prompt = workload.prompt(prompt_len.max(1), vocab)?;
            let req = workload.decode_req(prompt.len(), gen, vocab);
            let (_, stats) = crate::seam::generate_dense_vulkan_session(
                &vk,
                &self.gguf,
                &self.cfg,
                &self.ecfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                &prompt,
                gen,
                |_| {},
                state,
                want,
                None, // constraint
                // A sole sequence: env sampling, no gate; only the decode feed.
                req.as_ref(),
            )?;
            Ok(stats)
        };
        // Untimed work must stay out of the INFR_PROF_OPS profile: the warmup turn's m7 batched
        // rows and the depth warm's huge prefill would otherwise dominate/pollute the per-shape
        // aggregate for the tiny timed shape (recorders read the suppression flag at construction,
        // so suppressing around a run() disables their timestamps entirely). Same pattern as
        // DenseSeamChat::warmup. Routes through `with_profiling_suppressed` — an AtomicBool flag, NOT
        // an `INFR_PROF_OPS` env mutation, so it never races the rayon-parallel forward inside `run`
        // (env is a process-wide table; `set_var` is `unsafe` under edition 2024). `gpu_reset`
        // additionally drops anything profiled before the timed reps (e.g. session-init submits)
        // from the exit aggregate.
        let unprofiled = |prompt_len: usize,
                          gen: usize,
                          state: &mut Option<crate::seam::SeamKv>|
         -> Result<crate::GenStats> {
            crate::with_profiling_suppressed(|| run(prompt_len, gen, state))
        };
        // ONE rep, exactly as measured: rewind the KV to `depth` (truncating when safe, or
        // resetting and refilling untimed otherwise), time the metric, return it as tokens/sec. A
        // closure so the discarded warm rep below and the measured reps run BYTE-IDENTICAL code —
        // a warm rep that differs from a timed one in any way is not a warmup, it is a second
        // measurement of something else.
        let one_rep = |state: &mut Option<crate::seam::SeamKv>| -> Result<f64> {
            if reuse_depth {
                if let Some(st) = state.as_mut().filter(|st| st.cached_len() >= depth) {
                    st.truncate_to(depth);
                } else {
                    if let Some(st) = state.as_mut() {
                        st.reset();
                    }
                    unprofiled(depth + 1, 0, state)?;
                }
            } else {
                if let Some(st) = state.as_mut() {
                    st.reset();
                }
                if depth > 0 {
                    // `depth + 1`, for the SAME reason the timed prefill below adds one: at
                    // `gen == 0` the decode loop breaks before feeding the frontier token, so a
                    // warm of `n` tokens materializes only `n - 1` KV rows and records exactly
                    // those as resident (see `resident_after_gen` — it deliberately stopped
                    // recording un-written rows, because the next turn would otherwise attend a
                    // stale/zero row).
                    //
                    // Warming with a bare `depth` therefore left the cache one row SHORT, and the
                    // timed run silently absorbed that row: `pp4 @ d4096` batch-prefilled positions
                    // `depth-1 ..= depth+4` — five rows — while still dividing by `n_prompt = 4`.
                    // Shape profiling shows it plainly (`mrow_streamed:m5:...` where it must be
                    // `m4`), and it under-reported this shape by ~20% against the pre-`a8b1809`
                    // numbers even though per-row throughput had IMPROVED. Feeding one extra token
                    // here leaves exactly `depth` rows resident, so the timed window holds
                    // precisely the work it reports — llama-bench's `-d` semantics.
                    unprofiled(depth + 1, 0, state)?; // warm the cache to `depth` (untimed)
                }
            }
            if let Some((p, g)) = pg {
                // coding-agent turn: prompt ingest + reply generation timed together.
                let s = run(depth + p, g, state)?;
                Ok((p + g) as f64 / (s.prompt_secs + s.decode_secs).max(1e-9))
            } else if n_gen > 0 {
                // decode at depth: 1-token suffix feeds the loop, the timed part is the decode.
                let s = run(depth + 1, n_gen, state)?;
                Ok(n_gen as f64 / s.decode_secs.max(1e-9))
            } else {
                // +1: the suffix's LAST token is the decode feed and is never processed at
                // gen=0, and a suffix of <= 2 skips batched prefill entirely — so `depth + N`
                // measured N-1 batched rows (and pp2 measured nothing, reporting the 1e-9
                // floor). With +1, exactly N rows batch-prefill (positions depth..depth+N) and
                // prompt_secs covers precisely them — llama-bench's -p N semantics.
                let s = run(depth + n_prompt + 1, 0, state)?;
                Ok(n_prompt as f64 / s.prompt_secs.max(1e-9))
            }
        };
        // Untimed warmup: uploads the weights and compiles the pipelines a generic turn hits.
        unprofiled(8, 2, &mut state)?;
        // When truncating back to `depth` is safe, fill the `depth` KV rows ONCE here (untimed,
        // unprofiled) so the discarded shape-warmup rep and every timed rep reuse rows `0..depth`
        // instead of refilling `depth` R + 1 times.
        if reuse_depth {
            if let Some(st) = state.as_mut() {
                st.reset();
            }
            unprofiled(depth + 1, 0, &mut state)?;
        }
        // Untimed warm rep AT THE MEASURED SHAPE, discarded (docs/perf/benchmarking.md, "Run-to-run
        // spread and the bench warmup"). The (8, 2) turn above does NOT cover the shape being
        // timed — it prefills 7 rows and decodes 2 — so the first TIMED rep was paying that shape's
        // one-time costs (its pipeline variants, its first-touch scratch pools) inside the
        // measured window, and `avg_ts` averaged them in.
        //
        // Measured, Qwen3.6-35B-A3B UD-IQ3_S `pp4 @ d4096`, per-rep wall for the timed m=4 chunk
        // (`INFR_PROF_STAGES=1`) across six processes: rep 1 came in at 24.6 / 40.1 / 45.6 / 42.3
        // / 24.1 / 46.9 ms while reps 2-3 sat at 13.3-14.1 ms every single time. So rep 1 cost
        // 1.8-3.5x steady state, and the SPREAD of that one rep was the whole cell's variance:
        // avg_ts moved 220.1-251.2 t/s (14%) while the steady reps moved under 6%. The same
        // effect is 3% on `pp512` (155.5 vs 150.4 ms) because there the fixed cost is small next
        // to the work — which is exactly why the two prefill columns disagree about
        // reproducibility, and why the shortest metric is the worst offender.
        //
        // This is what `bench_vulkan`'s doc always claimed to do, and llama-bench does the same
        // (a discarded warmup iteration per shape). It removes a cold-start cost from the
        // average; it does not make any kernel faster.
        crate::with_profiling_suppressed(|| one_rep(&mut state))?;
        // Plan 14 Q's second safe point: the paged placement is settled here, between the warm-up
        // and the timed reps. If the device freed room since the load, promote a layer now (one per
        // safe point, two readings confirmed) so a timed rep is not the first to pay for it.
        if let Some(kv) = state.as_mut() {
            crate::seam::promote_moe_expert_layer(&vk, &mut kv.moe_promotion, None);
        }
        infr_prof_rt::gpu_reset();
        let mut samples = Vec::with_capacity(reps);
        for _ in 0..reps.max(1) {
            samples.push(one_rep(&mut state)?);
        }
        // Read the placement AFTER the reps: the session's `SeamKv` holds the exact (K, V) dtypes
        // allocated (covering explicit `kv.type_*`), and the submit cap can only have moved during
        // the runs.
        // The live paged set is the ground truth for the expert placement: a layer leaves it when
        // a safe point promotes it (plan 14 Q), so a resumed paged run reports what it actually
        // still pages rather than "every expert layer pages".
        let experts_paged = vk.paged_moe_layers().len();
        Ok((
            samples,
            self.build_bench_placement(state.as_ref(), vk.submit_cap_now(), experts_paged),
        ))
    }

    /// Build a [`BenchPlacement`] from the live session's KV state (falling back to the resolved
    /// Vulkan KV ladder pair if no session was opened), the backend's submit cap, and its live
    /// paged MoE layer count. Factored out of [`bench_vulkan`](Self::bench_vulkan) so unit tests
    /// can exercise KV format attribution without a Vulkan device.
    fn build_bench_placement(
        &self,
        state: Option<&crate::seam::SeamKv>,
        submit_cap: usize,
        experts_paged: usize,
    ) -> BenchPlacement {
        let (kv_k, kv_v) = state.map_or_else(|| self.kv_fit_fmts(), |s| (s.k_fmt, s.v_fmt));
        BenchPlacement {
            ubatch: crate::seam::ubatch_rows(&self.ecfg),
            ubatch_pinned: self.ecfg.device.ubatch_specified,
            kv_k,
            kv_v,
            submit_cap,
            experts_paged,
            expert_layers: crate::seam::moe_expert_layers(&self.gguf, &self.cfg),
        }
    }

    /// Open a persistent Metal seam session (the Apple-GPU twin of
    /// [`vulkan_session`](Self::vulkan_session)): weights uploaded ONCE, KV sized to `max_ctx`,
    /// later calls prefill only the un-cached suffix.
    #[cfg(target_os = "macos")]
    pub fn metal_session(&self, max_ctx: usize) -> Result<DenseMetalSession> {
        let mtl = infr_metal::MetalBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("metal init: {e}"))?;
        Ok(DenseMetalSession {
            be: mtl,
            pool: SlotPool::new(),
            max_ctx: self.session_ctx(max_ctx),
            cfg: self.ecfg.clone(),
            ext: (),
        })
    }

    /// Greedy generation on the Metal seam through a persistent session (see
    /// [`metal_session`](Self::metal_session)). `stats.n_prompt` reports the tokens actually
    /// PREFILLED (the un-cached suffix) — the TTFT-honest count.
    #[cfg(target_os = "macos")]
    pub fn generate_metal_session(
        &self,
        session: &mut DenseMetalSession,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        self.generate_metal_session_constrained(session, prompt, max_new, None, req, on_piece)
    }

    /// [`generate_metal_session`](Self::generate_metal_session) with an optional llguidance
    /// grammar constraint (serve's forced tool_choice) applied to the decode.
    #[cfg(target_os = "macos")]
    pub fn generate_metal_session_constrained(
        &self,
        session: &mut DenseMetalSession,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        mut on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let mut acc: Vec<u32> = Vec::new();
        let mut printed = crate::StreamOffsets::default();
        let slot = session.pool.pick(
            &session.be,
            &self.cfg,
            &session.cfg,
            &prompt_tokens,
            req.and_then(|r| r.tenant()),
        )?;
        let budget = reply_budget(max_new, session.max_ctx, prompt_tokens.len());
        let res = crate::seam::generate_dense_metal_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            budget,
            |id| stream_token(&self.tokenizer, &mut acc, &mut printed, id, &mut on_piece),
            &mut session.pool.slots[slot],
            session.max_ctx,
            constraint,
            req,
        );
        session.refresh_max_ctx(slot);
        let (_generated, mut stats) = res?;
        finish_stream(
            &self.tokenizer,
            &acc,
            &mut printed,
            tail_flush(req),
            &mut on_piece,
        );
        let effective_budget = reply_budget(max_new, session.max_ctx, prompt_tokens.len());
        stats.ctx_full = crate::ran_out_of_context(max_new, effective_budget, &stats);
        Ok(stats)
    }

    /// Greedy generation on the reference **Metal** backend through the agnostic seam (the
    /// Apple-GPU twin of [`generate_cpu`](Self::generate_cpu)): weights are uploaded to Metal
    /// buffers, the per-token [`infr_core::graph::Graph`] is compiled + executed by `MetalBackend`,
    /// and generated tokens stream through `on_piece`.
    #[cfg(target_os = "macos")]
    pub fn generate_metal(
        &self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        mut on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let mtl = infr_metal::MetalBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("metal init: {e}"))?;
        let mut acc: Vec<u32> = Vec::new();
        let mut printed = crate::StreamOffsets::default();
        let (_generated, stats) = crate::seam::generate_dense_metal(
            &mtl,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            req,
            |id| stream_token(&self.tokenizer, &mut acc, &mut printed, id, &mut on_piece),
        )?;
        finish_stream(
            &self.tokenizer,
            &acc,
            &mut printed,
            tail_flush(req),
            &mut on_piece,
        );
        Ok(stats)
    }

    /// Speculative decoding on the Metal seam (`self` = TARGET, `draft` = the small
    /// same-tokenizer model): the draft session proposes `k` greedy tokens, ONE batched verify
    /// forward of the target checks all of them (LM head on every candidate row), the matching
    /// prefix commits plus the target's own next token as a bonus. Greedy-only (INFR_TEMP=0) —
    /// every committed token is checked against (or produced by) a verify-forward argmax, so
    /// the committed stream is the target's greedy stream over the VERIFY forward. That equals
    /// target-only greedy decode exactly unless a near-tie logit splits between the batched
    /// f16 verify kernels and decode's exact-f32 GEMV; end-to-end equality is pinned by
    /// `metal_spec_decode_matches_target_only_greedy`. Rollback is the session prefix-diff:
    /// rejected rows just get overwritten by the next round's suffix prefill.
    /// `req` carries the request's abort/cancel latch (polled before prefill, across initial
    /// chunked prefill, between draft/verify rounds, and after each emitted token) and its
    /// tail-flush preference ([`RequestCtx::with_tail_flush`](crate::sampling::RequestCtx::with_tail_flush)).
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub fn generate_metal_spec(
        &self,
        session: &mut DenseMetalSession,
        draft: &SeamModel,
        draft_session: &mut DenseMetalSession,
        prompt: &str,
        max_new: usize,
        k: usize,
        req: Option<&crate::sampling::RequestCtx>,
        mut on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let sampler = crate::sampling::Sampler::from_cfg(&self.ecfg.sampling);
        if sampler.temp > 0.0 {
            return Err(anyhow!(
                "speculative decoding is greedy-only — set INFR_TEMP=0"
            ));
        }
        if crate::sampling::abort_requested(req) {
            return Ok(crate::GenStats::default());
        }
        let vocab = self.cfg.vocab;
        let argmax = |row: &[f32]| -> u32 {
            let mut bi = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > bv {
                    bv = v;
                    bi = i;
                }
            }
            bi as u32
        };
        let mut committed: Vec<u32> = self.encode(prompt)?;
        let n_prompt = committed.len();

        // Conversation slots, like the plain session chat: pick the best-prefix slot in BOTH
        // sessions from the prompt, once per call (the indices stay stable — LRU recycling only
        // happens inside pick). A returning conversation suffix-prefills its own slots; a
        // different conversation forks/seeds instead of clobbering — multi-user spec serve
        // stops paying a full re-prefill of BOTH models on every conversation switch.
        let t_slot = session
            .pool
            .pick(&session.be, &self.cfg, &session.cfg, &committed, None)?;
        let d_slot = draft_session.pool.pick(
            &draft_session.be,
            &draft.cfg,
            &draft_session.cfg,
            &committed,
            None,
        )?;

        // Stripped copy of `req` carrying only the cancel latch, so the dense runner honors
        // client disconnects during prompt prefill and draft decode without leaking per-request
        // sampling overrides into this greedy-only speculative loop.
        let cancel_req = req.map(crate::sampling::RequestCtx::cancel_only);

        // Initial fill: the target's normal (chunked-prefill) path produces the first token —
        // verify forwards are only for the small k+1 suffixes.
        let t0 = std::time::Instant::now();
        let (first, _stats) = crate::seam::generate_dense_metal_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &committed,
            1,
            |_| {},
            &mut session.pool.slots[t_slot],
            session.max_ctx,
            None,
            cancel_req.as_ref(),
        )?;
        let prompt_secs = t0.elapsed().as_secs_f64();
        if crate::sampling::abort_requested(req) {
            return Ok(crate::GenStats {
                n_prompt,
                prompt_secs,
                ..Default::default()
            });
        }
        let mut acc_buf: Vec<u32> = Vec::new();
        let mut printed = crate::StreamOffsets::default();
        let mut t_next = *first.first().ok_or_else(|| anyhow!("empty first token"))?;
        let mut out: Vec<u32> = Vec::new();
        // Persistent verify feed (= committed ++ this round's candidates). Reused across rounds:
        // each round syncs only the tokens committed SINCE the last round (`feed_committed_len`
        // tracks the committed prefix already in `feed`) then appends the fresh candidates, so the
        // total copy work is O(generation) rather than the O(n²) of cloning all of `committed`
        // every verify round.
        let mut feed: Vec<u32> = Vec::new();
        let mut feed_committed_len = 0usize;
        let ignore_eos = self.ecfg.sampling.ignore_eos;
        let t1 = std::time::Instant::now();
        // Adaptive draft length: k tracks recent acceptance (EMA) — code-shaped output
        // accepts ~3/round and deserves the full k; high-entropy text accepts ~1-2 and a
        // long draft just adds verify rows that get thrown away (measured net-NEGATIVE at
        // fixed k=4 on prose). Bounds [1, k].
        let mut ema = 2.0f64;
        'outer: while out.len() < max_new {
            if crate::sampling::abort_requested(req) {
                break;
            }
            // Commit the token the target already chose (initial sample or verify bonus).
            let is_eos =
                !ignore_eos && (self.cfg.eos_ids.contains(&t_next) || t_next == self.cfg.eos);
            out.push(t_next);
            if !is_eos {
                stream_token(
                    &self.tokenizer,
                    &mut acc_buf,
                    &mut printed,
                    t_next,
                    &mut on_piece,
                );
            }
            committed.push(t_next);
            if is_eos || out.len() >= max_new || crate::sampling::abort_requested(req) {
                break;
            }
            // Draft proposes up to k greedy continuations of the committed stream (its session
            // suffix-prefills the divergence from last round automatically).
            let k_now = (ema.round() as usize).clamp(1, k);
            let budget = k_now.min(max_new - out.len());
            let td = std::time::Instant::now();
            let cand = match crate::seam::generate_dense_metal_session(
                &draft_session.be,
                &draft.gguf,
                &draft.cfg,
                &draft_session.cfg,
                draft.embd(),
                draft.per_layer_embd.as_ref(),
                &committed,
                budget,
                |_| {},
                &mut draft_session.pool.slots[d_slot],
                draft_session.max_ctx,
                None,
                cancel_req.as_ref(),
            ) {
                Ok((cand, _)) => cand,
                Err(_) if crate::sampling::abort_requested(req) => break,
                Err(e) => return Err(e),
            };
            if crate::sampling::abort_requested(req) {
                break;
            }
            // Verify: one batched target forward over [t_next, cand..]; row i's argmax is the
            // target's choice after consuming everything up to and including suffix row i. Rebuild
            // `feed` = committed ++ cand WITHOUT re-cloning committed: drop last round's candidate
            // tail, append only the newly-committed tokens, then this round's candidates.
            feed.truncate(feed_committed_len);
            feed.extend_from_slice(&committed[feed_committed_len..]);
            feed_committed_len = committed.len();
            feed.extend_from_slice(&cand);
            if feed.len() + 1 > session.max_ctx {
                break; // context full: the committed stream is still exact
            }
            let td = td.elapsed();
            let tv = std::time::Instant::now();
            let (logits, vstats) = crate::seam::verify_dense_metal2(
                &session.be,
                &self.gguf,
                &self.cfg,
                &session.cfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                &feed,
                &mut session.pool.slots[t_slot],
                session.max_ctx,
            )?;
            if crate::sampling::abort_requested(req) {
                break;
            }
            if self.ecfg.spec.debug {
                tracing::info!(
                    "[spec] draft {:.1}ms verify {:.1}ms (exec {:.1}ms) cand={}",
                    td.as_secs_f64() * 1e3,
                    tv.elapsed().as_secs_f64() * 1e3,
                    vstats * 1e3,
                    cand.len()
                );
            }
            let m = logits.len() / vocab;
            // Rows cover feed's un-cached suffix; the candidate checks use the LAST cand.len()+1
            // rows (the row before cand[0] is t_next's — its argmax checks cand[0]).
            let base = m - (cand.len() + 1);
            // Target's greedy choice at each candidate row plus the bonus row, then the pure
            // accept decision (unit-tested in `spec_accept_tests`, incl. the rejection branch the
            // self-spec e2e test can't reach): the longest prefix the target ratifies and the
            // next committed token — the target's correction at the first mismatch, or the bonus
            // token when all candidates accept.
            let varg: Vec<u32> = (0..=cand.len())
                .map(|j| argmax(&logits[(base + j) * vocab..(base + j + 1) * vocab]))
                .collect();
            let (accepted, next_tok) = spec_accept(&cand, &varg);
            for &c in &cand[..accepted] {
                let is_eos = !ignore_eos && (self.cfg.eos_ids.contains(&c) || c == self.cfg.eos);
                out.push(c);
                if !is_eos {
                    stream_token(
                        &self.tokenizer,
                        &mut acc_buf,
                        &mut printed,
                        c,
                        &mut on_piece,
                    );
                }
                committed.push(c);
                if is_eos || out.len() >= max_new || crate::sampling::abort_requested(req) {
                    break 'outer;
                }
            }
            ema = 0.7 * ema + 0.3 * (accepted as f64 + 1.0);
            // Roll the committed view back past the rejected tail: the session's `cached` holds
            // all of `feed`, and the next prefix diff overwrites the stale rows.
            t_next = next_tok;
        }
        finish_stream(
            &self.tokenizer,
            &acc_buf,
            &mut printed,
            tail_flush(req),
            &mut on_piece,
        );
        Ok(crate::GenStats {
            n_prompt,
            prompt_secs,
            n_gen: out.len(),
            decode_secs: t1.elapsed().as_secs_f64(),
            n_cached: 0,
            ctx_full: false,
            natural_stop: false,
            grammar_stuck: false,
            n_chained: 0,
            decode_chain_allowed: None,
        })
    }

    /// Token-level bench on the **Metal** backend through the agnostic seam (the Apple-GPU twin of
    /// [`bench`](Self::bench)): prefill `n_prompt` tokens of `workload`, decode `n_gen` as it
    /// says, return the timing.
    /// Lets `infr bench` (with `INFR_METAL=1`) measure pp/tg directly comparable to `llama-bench`
    /// on the Metal build.
    /// Runs through a persistent [`DenseMetalSession`] so backend, uploaded weights, compiled
    /// pipelines, and the dequant/repack weight caches all survive across reps — a fresh backend
    /// per rep re-paid every one-time cost inside the measurement (a factored-format checkpoint
    /// re-repacked hundreds of MB per rep). `reset_tokens` starts a fresh repetition; leaving it
    /// false preserves a preceding untimed depth warm so the next call measures only its suffix.
    /// `profile` controls whether this call contributes to the backend's profiler summary.
    #[cfg(target_os = "macos")]
    pub fn bench_metal(
        &self,
        session: &mut DenseMetalSession,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        reset_tokens: bool,
        profile: bool,
    ) -> Result<crate::GenStats> {
        let prompt = workload.prompt(n_prompt.max(1), self.cfg.vocab)?;
        let req = workload.decode_req(prompt.len(), n_gen, self.cfg.vocab);
        if reset_tokens {
            if let Some(s) = session.pool.single().as_mut() {
                s.reset_tokens();
            }
        }
        let _profile_guard = (!profile).then(|| session.be.suppress_profiling());
        let (_, stats) = crate::seam::generate_dense_metal_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt,
            n_gen,
            |_| {},
            session.pool.single(),
            session.max_ctx,
            None,
            req.as_ref(),
        )?;
        Ok(stats)
    }

    /// Rewind the Metal bench session's KV cache back to `depth` materialized rows when
    /// [`Config::can_truncate_to_depth`] holds and at least `depth` rows are cached. Returns
    /// `true` when the cache is ready at `depth`, or `false` when the caller must reset and
    /// refill the depth.
    #[cfg(target_os = "macos")]
    pub fn bench_metal_truncate_depth(
        &self,
        session: &mut DenseMetalSession,
        depth: usize,
    ) -> bool {
        if !self.cfg.can_truncate_to_depth() {
            return false;
        }
        if let Some(s) = session
            .pool
            .single()
            .as_mut()
            .filter(|s| s.cached_len() >= depth)
        {
            s.truncate_to(depth);
            true
        } else {
            false
        }
    }

    /// Render a user turn with the model's OWN embedded chat template (so an instruct model — Gemma,
    /// Qwen, … — answers coherently). Errors if the GGUF has no `tokenizer.chat_template` or it fails
    /// to render — infr only supports models that ship one (no fabricated-ChatML fallback).
    pub fn render_chat(&self, user: &str) -> Result<String> {
        let _ = crate::meta_u32(&self.gguf, "tokenizer.ggml.bos_token_id")?;
        render_chat_user(&self.gguf, &self.tokenizer, self.cfg.eos, user, &self.ecfg)
            .ok_or_else(no_template_err)
    }

    /// Render a multi-turn conversation `(role, content)` through the model's OWN embedded chat
    /// template — the [`crate::chat::ChatModel::render`] primitive for the CPU dense/MoE path, so the
    /// shared [`crate::chat::Chat`] can drive a history-based REPL. Same template + error contract as
    /// [`render_chat`](Self::render_chat), generalized past a single user turn.
    pub fn render_chat_messages(&self, messages: &[(&str, &str)]) -> Result<String> {
        let _ = crate::meta_u32(&self.gguf, "tokenizer.ggml.bos_token_id")?;
        render_chat_jinja(
            &self.gguf,
            &self.tokenizer,
            self.cfg.eos,
            messages,
            true,
            &self.ecfg,
        )
        .ok_or_else(no_template_err)
    }

    /// Greedy generation on the CPU reference backend (no GPU). Returns the decoded text plus
    /// timing/counts ([`crate::GenStats`]) for the caller's stats line.
    /// The generated text is delivered through `on_piece` as it streams; only timing/counts are
    /// returned.
    pub fn generate_cpu(
        &self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        self.generate_cpu_constrained(prompt, max_new, None, req, on_piece)
    }

    /// [`Self::generate_cpu`] with an optional llguidance grammar constraint applied to the decode
    /// (serve's forced `tool_choice`), through the same runner path the Vulkan session uses.
    pub fn generate_cpu_constrained(
        &self,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        mut on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        // Stream each generated token: incrementally detokenize and emit the new suffix.
        let mut acc: Vec<u32> = Vec::new();
        let mut printed = crate::StreamOffsets::default();
        let (_generated, stats) = self.with_cpu(|res| {
            crate::seam::generate_dense_cpu_mode(
                res,
                &self.gguf,
                &self.cfg,
                &self.ecfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                &prompt_tokens,
                max_new,
                constraint,
                req,
                |id| stream_token(&self.tokenizer, &mut acc, &mut printed, id, &mut on_piece),
            )
        })?;
        finish_stream(
            &self.tokenizer,
            &acc,
            &mut printed,
            tail_flush(req),
            &mut on_piece,
        );
        Ok(stats)
    }

    /// [`Self::generate_cpu`] on the REFERENCE CPU backend ([`infr_cpu::CpuBackend::reference`]):
    /// quantized weights are decoded to f32 and dotted in f32, so the run carries the weight's own
    /// quantization error and nothing else. The production path quantizes ACTIVATIONS to int8
    /// (llama.cpp's `vec_dot_*_q8_K` regime) at ~4e-3 relative error. That flips greedy tokens at
    /// Q2_K, and at Q4_K it can still flip a near tie (ERNIE 4.5 0.3B Q4_K_M, recorded in
    /// `docs/testing/gpu-tolerance.md`) — so this, not `generate_cpu`, is the oracle a GPU-vs-CPU
    /// token comparison must be scored against, on a prompt whose margins clear that error.
    /// Slower; not what the CPU goldens pin.
    pub fn generate_cpu_reference(
        &self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        mut on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let mut acc: Vec<u32> = Vec::new();
        let mut printed = crate::StreamOffsets::default();
        // Its own resident, dropped with the call: the oracle is not a serving path, and its
        // backend runs a different mode from the model's kept one.
        let mut res = crate::seam::CpuResident::open(
            infr_cpu::CpuBackend::reference_with(self.ecfg.clone()),
            &self.ecfg,
            &self.gguf,
            &self.cfg,
        )?;
        let (_generated, stats) = crate::seam::generate_dense_cpu_mode(
            &mut res,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            None, // constraint
            req,
            |id| stream_token(&self.tokenizer, &mut acc, &mut printed, id, &mut on_piece),
        )?;
        finish_stream(
            &self.tokenizer,
            &acc,
            &mut printed,
            tail_flush(req),
            &mut on_piece,
        );
        Ok(stats)
    }

    /// Token-level CPU greedy generation: prefill the given prompt token ids and stream each
    /// GENERATED token id through `on_id` (BOS/template handling is entirely the caller's — nothing
    /// is prepended). Returns the generated ids. The id-exact counterpart to [`Self::generate_cpu`],
    /// used for token-identity checks against a reference implementation.
    pub fn generate_cpu_ids(
        &self,
        prompt_tokens: &[u32],
        max_new: usize,
        on_id: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        let (generated, _stats) = self.with_cpu(|res| {
            crate::seam::generate_dense_cpu(
                res,
                &self.gguf,
                &self.cfg,
                &self.ecfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                prompt_tokens,
                max_new,
                None, // req: token-identity checks are a sole sequence — env sampling, no gate
                on_id,
            )
        })?;
        Ok(generated)
    }
}

/// A persistent CPU-reference session for DiffusionGemma's two-pass forward (Phase 2 — see
/// docs/models/diffusion-gemma.md and [`SeamModel::diffusion_gemma_cpu_session`]). Model-independent (like
/// [`DenseVulkanSession`]/`DenseMetalSession`) — `prefill`/`denoise` take the `&SeamModel` per
/// call instead of borrowing it at construction, so a [`crate::chat::ChatModel`] can hold both an
/// owned `SeamModel` and a persistent session side by side (Phase 3 — no self-referential borrow).
pub struct DiffusionGemmaCpuSession {
    be: CpuBackend,
    state: Option<crate::seam::SeamKv>,
    max_ctx: usize,
}

/// [`DiffusionGemmaCpuSession`]'s Vulkan twin (see [`SeamModel::diffusion_gemma_vulkan_session`]).
pub struct DiffusionGemmaVulkanSession {
    be: infr_vulkan::VulkanBackend,
    state: Option<crate::seam::SeamKv>,
    max_ctx: usize,
    /// This session's OWN placement pins (see [`crate::seam::PlacementPins`]) — DG binds through
    /// the shared `vulkan_moe_binder`, so its placement decisions must stay per-session too.
    pins: std::sync::Arc<crate::seam::PlacementPins>,
}

/// [`DiffusionGemmaVulkanSession`]'s Metal twin (Phase D — see
/// [`SeamModel::diffusion_gemma_metal_session`]).
#[cfg(target_os = "macos")]
pub struct DiffusionGemmaMetalSession {
    be: infr_metal::MetalBackend,
    state: Option<crate::seam::SeamKv>,
    max_ctx: usize,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DiffusionGemmaCpuSession {
    /// Causal prefill of `tokens` (encoder scalars, chunked/per-token like every other dense
    /// prefill on this seam) — writes KV rows `0..tokens.len()`. Call once per block before
    /// [`denoise`](Self::denoise); a second call with a prompt that EXTENDS the previous one
    /// continues the session (ChatSession-style prefix reuse), matching every other session on
    /// this seam.
    pub fn prefill(&mut self, model: &SeamModel, tokens: &[u32]) -> Result<()> {
        let bind = crate::seam::cpu_upload_bind(&self.be);
        crate::seam::generate_dense_backend(
            &self.be,
            &*bind,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            model.embd(),
            model.per_layer_embd.as_ref(),
            tokens,
            1, // rides the ordinary per-token causal-prefill loop (see `verify_dense_cpu`'s doc)
            |_| {},
            &mut self.state,
            self.max_ctx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )?;
        Ok(())
    }

    /// ONE canvas denoise forward over the session's already-prefilled prompt (see
    /// `DenoiseReq`'s doc): `canvas_tokens.len()` MUST match every call on this session (the
    /// model's `canvas_length`). Returns `[canvas_tokens.len() * vocab]` raw logits. `sc_logits`
    /// is the PREVIOUS step's raw canvas logits for self-conditioning (`None` = off, matching the
    /// reference's step-0 gate); `temp_inv` is the self-conditioning softmax temperature divisor
    /// (unused when `sc_logits` is `None`). Panics-free even before [`prefill`](Self::prefill) is
    /// ever called — errors instead (an empty prompt, P=0).
    pub fn denoise(
        &mut self,
        model: &SeamModel,
        canvas_tokens: &[u32],
        sc_logits: Option<&[f32]>,
        temp_inv: f32,
    ) -> Result<Vec<f32>> {
        let mut out_logits = Vec::new();
        let mut reduced = None; // CPU never requests the GPU reducer (`u: None` below) — stays `None`
        let bind = crate::seam::cpu_upload_bind(&self.be);
        crate::seam::generate_dense_backend(
            &self.be,
            &*bind,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            model.embd(),
            model.per_layer_embd.as_ref(),
            &[], // denoise never touches the prompt/generation token stream — see `DenoiseReq`
            0,
            |_| {},
            &mut self.state,
            self.max_ctx,
            None,
            None,
            None,
            None,
            None,
            Some(crate::seam::DenoiseReq {
                canvas_tokens,
                sc_logits,
                temp_inv,
                out_logits: &mut out_logits,
                u: None,
                sample_temp_inv: 0.0,
                reduced: &mut reduced,
            }),
            None,
        )?;
        Ok(out_logits)
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DiffusionGemmaVulkanSession {
    /// [`DiffusionGemmaCpuSession::prefill`]'s Vulkan twin. Weights bind through the SHARED
    /// `crate::seam::vulkan_moe_binder` so DG gets the same MoE expert placement tiers
    /// (resident / `INFR_CACHE` / auto-paged) as every other MoE model — DG's fused
    /// `ffn_gate_up_exps` bank pages under `Role::Gate` and its mixed Q5_0/Q8_0 down banks split
    /// into per-byte-size pools (see `infr_vulkan::pager`'s MoE-session doc).
    pub fn prefill(&mut self, model: &SeamModel, tokens: &[u32]) -> Result<()> {
        let _scope = crate::seam::PlacementScope::enter(self.pins.clone());
        let bind = crate::seam::vulkan_moe_binder(
            &self.be,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            self.state.is_none(),
            self.max_ctx,
        )?;
        crate::seam::generate_dense_backend(
            &self.be,
            &*bind,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            model.embd(),
            model.per_layer_embd.as_ref(),
            tokens,
            1,
            |_| {},
            &mut self.state,
            self.max_ctx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )?;
        // Once per prefill (a denoise step would print per step — far too noisy).
        self.be.print_moe_pager_stats();
        Ok(())
    }

    /// [`DiffusionGemmaCpuSession::denoise`]'s Vulkan twin. Perf slice 3
    /// (docs/models/diffusion-gemma.md): when `u` is `Some`, this asks `generate_dense_backend` to try the
    /// GPU entropy-bound sampler reducer on this step's logits (see
    /// [`crate::seam::DenoiseOutcome`]) — `sample_temp_inv` is THIS step's sampler temperature
    /// divisor (`denoise_block`'s local `temp_inv`, distinct from `temp_inv` above, which is the
    /// PREVIOUS step's self-conditioning divisor) and `u` is `canvas_tokens.len()` host-drawn
    /// uniform `[0,1)` floats (the seeded CDF-inversion draw). `u: None` always takes the ordinary
    /// full-logits path (`gpu_seam_matches_cpu_diffusion_gemma_denoise`'s direct row-by-row
    /// comparison needs the full array); the backend may ALSO decline on its own (falls back to
    /// `DenoiseOutcome::Logits`) even when `u` is `Some` — the caller (`diffusion.rs::denoise_block`,
    /// or a direct test) handles both outcomes.
    pub fn denoise(
        &mut self,
        model: &SeamModel,
        canvas_tokens: &[u32],
        sc_logits: Option<&[f32]>,
        temp_inv: f32,
        sample_temp_inv: f32,
        u: Option<&[f32]>,
    ) -> Result<crate::seam::DenoiseOutcome> {
        let mut out_logits = Vec::new();
        let mut reduced = None;
        let _scope = crate::seam::PlacementScope::enter(self.pins.clone());
        // The shared placement-aware binder (see `prefill`): only ever CALLED when this denoise
        // is the session's first load (no prior `prefill` — a direct-denoise test), where it must
        // make the same placement decision prefill would have.
        let bind = crate::seam::vulkan_moe_binder(
            &self.be,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            self.state.is_none(),
            self.max_ctx,
        )?;
        crate::seam::generate_dense_backend(
            &self.be,
            &*bind,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            model.embd(),
            model.per_layer_embd.as_ref(),
            &[],
            0,
            |_| {},
            &mut self.state,
            self.max_ctx,
            None,
            None,
            None,
            None,
            None,
            Some(crate::seam::DenoiseReq {
                canvas_tokens,
                sc_logits,
                temp_inv,
                out_logits: &mut out_logits,
                u,
                sample_temp_inv,
                reduced: &mut reduced,
            }),
            None,
        )?;
        Ok(match reduced {
            Some(r) => crate::seam::DenoiseOutcome::Reduced(r),
            None => crate::seam::DenoiseOutcome::Logits(out_logits),
        })
    }
}

/// Phase D: Metal twin of [`DiffusionGemmaVulkanSession`] (see
/// [`SeamModel::diffusion_gemma_metal_session`]). `generate_dense_backend`'s `denoise_req` branch
/// is backend-generic (verified — nothing in it besides the Phase-B `gpu_sc` gate distinguishes
/// Vulkan, and that gate now includes Metal too, see `seam.rs`), so this only differs from
/// the Vulkan twin in its weight-upload closure: Metal uploads weights in their NATIVE GGUF dtype
/// with no padding (matching `generate_dense_metal_session`'s closure), unlike Vulkan's
/// `pad_to_u32_align`.
#[cfg(target_os = "macos")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DiffusionGemmaMetalSession {
    /// [`DiffusionGemmaCpuSession::prefill`]'s Metal twin.
    pub fn prefill(&mut self, model: &SeamModel, tokens: &[u32]) -> Result<()> {
        let bind = crate::seam::metal_upload_bind(&self.be);
        crate::seam::generate_dense_backend(
            &self.be,
            &*bind,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            model.embd(),
            model.per_layer_embd.as_ref(),
            tokens,
            1,
            |_| {},
            &mut self.state,
            self.max_ctx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )?;
        Ok(())
    }

    /// [`DiffusionGemmaCpuSession::denoise`]'s Metal twin.
    pub fn denoise(
        &mut self,
        model: &SeamModel,
        canvas_tokens: &[u32],
        sc_logits: Option<&[f32]>,
        temp_inv: f32,
    ) -> Result<Vec<f32>> {
        let mut out_logits = Vec::new();
        let mut reduced = None; // Metal never requests the GPU reducer (`u: None` below, Phase D — Vulkan only for this slice)
        let bind = crate::seam::metal_upload_bind(&self.be);
        crate::seam::generate_dense_backend(
            &self.be,
            &*bind,
            &model.gguf,
            &model.cfg,
            &model.ecfg,
            model.embd(),
            model.per_layer_embd.as_ref(),
            &[],
            0,
            |_| {},
            &mut self.state,
            self.max_ctx,
            None,
            None,
            None,
            None,
            None,
            Some(crate::seam::DenoiseReq {
                canvas_tokens,
                sc_logits,
                temp_inv,
                out_logits: &mut out_logits,
                u: None,
                sample_temp_inv: 0.0,
                reduced: &mut reduced,
            }),
            None,
        )?;
        Ok(out_logits)
    }
}

/// The speculative-decoding accept decision for one verify round (pure — no backend). Given the
/// draft `cand` and `verify_argmax` — the target verify-forward's greedy choice at each candidate
/// row plus the bonus row (`cand.len() + 1` entries; index `j` is the target's token after
/// consuming `cand[..j]`) — return the number of leading candidates the target ratifies (the
/// longest prefix where its argmax equals the draft) and the next committed token: the target's
/// correction at the first mismatch, or the bonus token when every candidate is accepted.
///
/// Correctness property (see `spec_accept_tests`): the committed stream `cand[..accepted] ++
/// [next]` is always exactly `verify_argmax[..=accepted]` — the target's own greedy stream — no
/// matter what the draft proposed. That is what makes speculative decoding output-identical to
/// target-only greedy; a wrong draft only shortens the accepted prefix, never commits a wrong
/// token. Backend-agnostic (no `cfg` gate): the macOS spec driver above and `crate::mtp`'s Vulkan
/// MTP spec driver (issue #33) both call this — one pure acceptance rule for every spec flavor.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn spec_accept(cand: &[u32], verify_argmax: &[u32]) -> (usize, u32) {
    debug_assert_eq!(verify_argmax.len(), cand.len() + 1);
    let accepted = cand
        .iter()
        .zip(verify_argmax)
        .take_while(|(c, v)| c == v)
        .count();
    (accepted, verify_argmax[accepted])
}

/// Temperature-aware speculative accept rule — the stochastic sibling of [`spec_accept`], used
/// when `INFR_TEMP > 0` (the greedy rule above requires the trunk's argmax as its one-and-only
/// target, which is why pure greedy makes thinking models degenerate — see `crate::sampling`'s
/// `Sampler` doc — and why MTP needs this at all). Implements the standard speculative-sampling
/// acceptance rule (Leviathan & Kalman 2023 / Chen et al. 2023):
///
/// Draft head proposes `cand[i]` from its own truncated proposal distribution `q_dists[i]`
/// (top-k/top-p-truncated at the SAME `Sampler` config the target uses — `sampling::truncated_dist`
/// applied to the head's own logits). The target trunk's verify forward gives the truncated
/// distributions `p_dists[0..=cand.len()]` at those same positions (row `j` = the target's
/// distribution conditioned on `cand[..j]`; `p_dists[cand.len()]` is the bonus row, conditioned on
/// every candidate being accepted). For `i` in `0..cand.len()`: draw `u ~ Uniform(0,1)`; accept
/// `cand[i]` iff `u < min(1, p_i(cand[i]) / q_i(cand[i]))`. On the first rejection, sample the next
/// token from the normalized residual `max(p_i - q_i, 0)` and STOP this cycle (no bonus). If every
/// candidate is accepted, sample the bonus token from `p_dists[cand.len()]`.
///
/// This provably preserves the TARGET's sampling distribution — unlike `spec_accept`, the
/// committed stream is not required to equal any single model's argmax/sample stream token-for-
/// token across a re-run; it's a sample from the target's distribution either way (see
/// `spec_accept_stochastic_tests` for the acceptance-rule properties this is pinned to: identical
/// p/q always accepts, an off-support draft always rejects, the residual always renormalizes, and
/// a fixed seed is deterministic).
fn dist_prob(dist: &[(u32, f32)], x: u32) -> f32 {
    dist.iter()
        .find(|&&(id, _)| id == x)
        .map(|&(_, p)| p)
        .unwrap_or(0.0)
}

/// The rejection-sampling residual `max(p - q, 0)`, renormalized to sum to 1 — the distribution
/// [`spec_accept_stochastic`] resamples from on a coin-flip rejection. Only entries in `p`'s own
/// support can contribute a positive residual (an entry outside `p` has `p == 0`, which clamps to
/// 0 regardless of `q`), so the returned ids are always a subset of `p`'s ids. Empty when `p` and
/// `q` agree pointwise everywhere on `p`'s support — the degenerate case `spec_accept_stochastic`
/// falls back to `p`'s own top choice for (see `spec_accept_stochastic_tests` for both properties).
fn residual_dist(p: &[(u32, f32)], q: &[(u32, f32)]) -> Vec<(u32, f32)> {
    let mut residual: Vec<(u32, f32)> = Vec::with_capacity(p.len());
    let mut sum = 0.0f32;
    for &(id, pv) in p {
        let r = (pv - dist_prob(q, id)).max(0.0);
        if r > 0.0 {
            residual.push((id, r));
            sum += r;
        }
    }
    if sum > 0.0 {
        for e in residual.iter_mut() {
            e.1 /= sum;
        }
    }
    residual
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn spec_accept_stochastic(
    cand: &[u32],
    q_dists: &[Vec<(u32, f32)>],
    p_dists: &[Vec<(u32, f32)>],
    rng: &mut u64,
) -> (usize, u32) {
    debug_assert_eq!(q_dists.len(), cand.len());
    debug_assert_eq!(p_dists.len(), cand.len() + 1);
    for i in 0..cand.len() {
        let x = cand[i];
        let q_x = dist_prob(&q_dists[i], x);
        let p_x = dist_prob(&p_dists[i], x);
        // q_x > 0 always holds in practice (x was drawn from q_dists[i]'s own support), but guard
        // the division for a caller that hands in an inconsistent (cand, q_dists) pair.
        let ratio = if q_x > 0.0 { (p_x / q_x).min(1.0) } else { 0.0 };
        let u = crate::sampling::next_uniform(rng);
        if u < ratio {
            continue; // accept — draw the next position's coin
        }
        // Reject: sample the next committed token from the normalized residual max(p_i - q_i, 0).
        let residual = residual_dist(&p_dists[i], &q_dists[i]);
        let next = if !residual.is_empty() {
            crate::sampling::sample_from_dist(&residual, rng)
        } else {
            // Degenerate: q_i == p_i pointwise on p_i's support, so the residual is empty, yet the
            // coin still rejected (only possible if x itself sat outside p_i's support, p_x == 0).
            // Fall back to p_i's own top choice so the cycle always makes forward progress. p_i
            // itself being EMPTY is a caller contract violation (a truncated target distribution
            // always has ≥1 entry) — panic with a clear message rather than silently emit token 0.
            p_dists[i]
                .iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|&(id, _)| id)
                .expect(
                    "spec_accept_stochastic: p_dists[i] is empty — a truncated target \
                     distribution must carry at least one entry",
                )
        };
        return (i, next);
    }
    // Every candidate accepted: sample the bonus token from the target's own distribution.
    let bonus = crate::sampling::sample_from_dist(&p_dists[cand.len()], rng);
    (cand.len(), bonus)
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
        let what = lowered.map_or("a VRAM-fraction context".to_string(), |(ctx, w)| {
            format!("{w} {ctx}")
        });
        tracing::warn!(
            "ctx cap: {what} -> at most {limit} tokens: past that llama4's reference chunks its \
             attention and scales its NoPE layers' queries by a position-dependent temperature, \
             neither of which infr applies to llama4 yet"
        );
    }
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
mod bench_prompt_tests {
    use super::bench_prompt_ids;

    /// The prompt is reproducible, prefix-stable (the depth warm relies on it), in range, and
    /// spread over the vocabulary rather than confined to a short run of ids.
    #[test]
    fn bench_prompt_spans_the_vocabulary() {
        let vocab = 151_936;
        let ids = bench_prompt_ids(2048, vocab);
        assert_eq!(ids.len(), 2048);
        assert_eq!(ids, bench_prompt_ids(2048, vocab));
        assert_eq!(ids[..512], bench_prompt_ids(512, vocab)[..]);
        assert!(ids.iter().all(|&t| (t as usize) < vocab));
        let distinct: std::collections::BTreeSet<u32> = ids.iter().copied().collect();
        assert!(
            distinct.len() > 1900,
            "{} distinct ids of 2048",
            distinct.len()
        );
        // Every eighth of the vocabulary gets a share.
        for b in 0..8 {
            let lo = vocab * b / 8;
            let hi = vocab * (b + 1) / 8;
            let k = ids
                .iter()
                .filter(|&&t| (lo..hi).contains(&(t as usize)))
                .count();
            assert!(k > 128, "ids in [{lo}, {hi}): {k} of 2048");
        }
        // A vocabulary smaller than the prompt still stays in range.
        assert!(bench_prompt_ids(64, 3).iter().all(|&t| t < 3));
    }

    /// The first ids are the figures every recorded bench was run on: the stream is a bench's
    /// input, so a generator change that moved it would move every MoE figure with it. Two
    /// vocabularies, neither a power of two, so the `% vocab` reduction is exercised.
    #[test]
    fn bench_prompt_first_ids_are_pinned() {
        assert_eq!(
            bench_prompt_ids(8, 151_936),
            [16144, 127726, 150428, 13975, 60644, 55111, 35355, 137425]
        );
        assert_eq!(
            bench_prompt_ids(8, 32_003),
            [15267, 4255, 24343, 19500, 4546, 18891, 13888, 27382]
        );
    }
}

#[cfg(test)]
mod reply_budget_tests {
    use super::reply_budget;

    /// B87: the cap the session paths share — a reply that fits is untouched, one that does not
    /// is cut to what the runner's `prompt + gen + 1 <= max_ctx` guard accepts, and a prompt that
    /// fills the window leaves nothing (one past it is the runner's overflow error to report).
    #[test]
    fn a_reply_is_capped_to_the_context_left() {
        assert_eq!(reply_budget(16, 4096, 100), 16);
        let capped = reply_budget(2048, 512, 100);
        assert_eq!(capped, 411);
        assert!(100 + capped < 512);
        assert_eq!(reply_budget(2048, 512, 511), 0);
        assert_eq!(reply_budget(2048, 512, 600), 0);
    }
}

#[cfg(test)]
mod spec_accept_tests {
    use super::spec_accept;

    #[test]
    fn all_accepted_returns_bonus() {
        // Draft fully matches the target → accept all three, next = the bonus-row token.
        assert_eq!(spec_accept(&[10, 11, 12], &[10, 11, 12, 99]), (3, 99));
    }

    #[test]
    fn reject_at_zero_returns_correction() {
        // Draft wrong at position 0 → accept none, next = the target's correction.
        assert_eq!(spec_accept(&[10, 11, 12], &[7, 11, 12, 99]), (0, 7));
    }

    #[test]
    fn reject_in_middle_commits_prefix() {
        // Accept [10], reject at 1 → next = the correction 8; the rest is discarded.
        assert_eq!(spec_accept(&[10, 11, 12], &[10, 8, 12, 99]), (1, 8));
    }

    #[test]
    fn empty_draft_returns_sole_token() {
        // No candidates (adaptive k floored mid-round) → next = the sole bonus token.
        assert_eq!(spec_accept(&[], &[42]), (0, 42));
    }

    #[test]
    fn committed_stream_is_target_greedy_for_any_draft() {
        // The rejection-sampling invariant the self-spec e2e test cannot reach (its draft always
        // agrees, so acceptance is always full): whatever the draft proposes, the committed
        // tokens equal a prefix of the target's own argmax stream — never a token the target
        // wouldn't have produced. This is the branch the original review flagged as untested.
        let varg = [5u32, 6, 7, 8]; // the target's greedy choice at each of the four rows
        for draft in [
            vec![5, 6, 7], // perfect draft → accept 3
            vec![9, 6, 7], // wrong at 0    → accept 0
            vec![5, 9, 7], // wrong at 1    → accept 1
            vec![5, 6, 9], // wrong at 2    → accept 2
            vec![0, 0, 0], // all wrong     → accept 0
        ] {
            let (accepted, next) = spec_accept(&draft, &varg);
            let mut committed: Vec<u32> = draft[..accepted].to_vec();
            committed.push(next);
            assert_eq!(
                committed,
                varg[..=accepted].to_vec(),
                "draft {draft:?} committed a non-greedy stream"
            );
        }
    }
}

#[cfg(test)]
mod spec_accept_stochastic_tests {
    use super::{residual_dist, spec_accept_stochastic};

    #[test]
    #[should_panic(expected = "p_dists[i] is empty")]
    fn empty_target_distribution_panics_not_token_zero() {
        // Degenerate caller contract violation: p_dists[0] is EMPTY. Then p_x == 0 ⇒ ratio 0 ⇒ the
        // coin always rejects; the residual is empty (no p mass); and p_dists[0] has no top choice.
        // The old fallback silently returned token id 0 — now it must panic with a clear message
        // instead of emitting a possibly-invalid token.
        let cand = [5u32];
        let q_dists = vec![vec![(5u32, 1.0f32)]];
        let p_dists = vec![vec![], vec![(10u32, 1.0f32)]]; // len == cand.len() + 1
        let mut rng = 1u64;
        let _ = spec_accept_stochastic(&cand, &q_dists, &p_dists, &mut rng);
    }

    #[test]
    fn identical_p_q_always_accepts() {
        // q == p everywhere ⇒ the ratio is exactly 1 at every position, so `u < 1` always holds
        // (next_uniform draws are in [0,1)) ⇒ every candidate is accepted, every seed.
        let dist = vec![(10u32, 0.5f32), (11, 0.3), (12, 0.2)];
        let cand = [10u32, 11, 12];
        let q_dists = vec![dist.clone(), dist.clone(), dist.clone()];
        let p_dists = vec![dist.clone(), dist.clone(), dist.clone(), dist.clone()];
        for seed in 1..50u64 {
            let mut rng = seed | 1;
            let (accepted, next) = spec_accept_stochastic(&cand, &q_dists, &p_dists, &mut rng);
            assert_eq!(accepted, cand.len(), "seed {seed}: expected full accept");
            // The bonus token must come from the (only nonzero-mass) support of p_dists[3].
            assert!(dist.iter().any(|&(id, _)| id == next));
        }
    }

    #[test]
    fn zero_target_prob_always_rejects() {
        // The drafted token (99) has zero probability under the target's truncated distribution
        // (it isn't in p_dist's support at all) ⇒ ratio == 0 ⇒ always rejected regardless of the
        // coin draw, and the residual must be resampled (never token 99 itself).
        let q_dist = vec![(99u32, 1.0f32)]; // draft head is CERTAIN of a token the target rejects
        let p_dist = vec![(10u32, 0.6f32), (11, 0.4)]; // target never puts mass on 99
        let cand = [99u32];
        let q_dists = vec![q_dist];
        let p_dists = vec![p_dist.clone(), p_dist.clone()];
        for seed in 1..50u64 {
            let mut rng = seed | 1;
            let (accepted, next) = spec_accept_stochastic(&cand, &q_dists, &p_dists, &mut rng);
            assert_eq!(accepted, 0, "seed {seed}: p(x)=0 must always reject");
            assert_ne!(
                next, 99,
                "seed {seed}: rejected token must not be re-emitted"
            );
            assert!(p_dist.iter().any(|&(id, _)| id == next));
        }
    }

    #[test]
    fn residual_normalizes_and_is_nonnegative() {
        // p has mass q doesn't (10, 12); q has mass p doesn't (99, ignored); both have 11 with
        // q's share larger than p's (clamps to 0 there).
        let p = vec![(10u32, 0.5f32), (11, 0.2), (12, 0.3)];
        let q = vec![(11u32, 0.9f32), (99, 0.1)];
        let r = residual_dist(&p, &q);
        // Only p's support can appear; 11's residual (0.2 - 0.9 clamped to 0) must be dropped.
        assert!(r.iter().all(|&(id, _)| id == 10 || id == 12));
        assert!(!r.iter().any(|&(id, _)| id == 11));
        assert!(r.iter().all(|&(_, p)| p >= 0.0));
        let sum: f32 = r.iter().map(|&(_, p)| p).sum();
        assert!(
            (sum - 1.0).abs() < 1e-6,
            "residual must renormalize to 1, got {sum}"
        );
    }

    #[test]
    fn residual_empty_when_q_dominates_p_everywhere() {
        // q >= p pointwise on p's whole support ⇒ every residual clamps to 0 ⇒ empty.
        let p = vec![(10u32, 0.3f32), (11, 0.3)];
        let q = vec![(10u32, 0.5f32), (11, 0.5)];
        assert!(residual_dist(&p, &q).is_empty());
    }

    #[test]
    fn deterministic_given_fixed_seed() {
        let q_dist = vec![(5u32, 1.0f32)];
        let p_dist = vec![(5u32, 0.4f32), (6, 0.6)];
        let cand = [5u32];
        let q_dists = vec![q_dist];
        let p_dists = vec![p_dist.clone(), p_dist];
        // A fixed, non-env-dependent seed (not `sampling::seed_rng()`, which falls back to a
        // wall-clock seed and would make this test flaky under parallel `cargo test`). Any NONZERO
        // value will do — zero is xorshift64's forbidden fixed point (see `rngr::XorShift64::new`).
        let mut rng_a = 1u64;
        let mut rng_b = 1u64;
        let a = spec_accept_stochastic(&cand, &q_dists, &p_dists, &mut rng_a);
        let b = spec_accept_stochastic(&cand, &q_dists, &p_dists, &mut rng_b);
        assert_eq!(a, b, "same seed must reproduce the same accept decision");
        assert_eq!(rng_a, rng_b, "same seed must reproduce the same rng stream");
    }
}

#[cfg(test)]
mod pick_continuation_tests {
    use super::pick_continuation;

    #[test]
    fn picks_longest_prefix_not_first() {
        // Two slots both continue (prompt extends their cache: score == cached_len); slot 2 has the
        // LONGER reusable prefix, so it must win even though slot 0 appears first. Slot 1 is a
        // different conversation (score below both its cache and prompt_len).
        let candidates = [
            (0usize, 20usize, 20usize), // extends: score 20 == cached 20
            (1, 5, 40),                 // no: 5 != 40 and 5 != 100
            (2, 60, 60),                // extends: score 60 == cached 60 (longest)
        ];
        assert_eq!(pick_continuation(candidates, 100), Some(2));
    }

    #[test]
    fn accepts_exact_equal_prompt() {
        // score == prompt_len (the prompt EQUALS the cache) qualifies even when cached_len differs.
        let candidates = [(7usize, 30usize, 50usize)];
        assert_eq!(pick_continuation(candidates, 30), Some(7));
    }

    #[test]
    fn none_when_no_slot_qualifies() {
        // A partial-but-diverged prefix (score < cached_len and < prompt_len) does not continue.
        let candidates = [(0usize, 10usize, 40usize), (1, 0, 0)];
        assert_eq!(pick_continuation(candidates, 100), None);
        // Empty candidate set.
        assert_eq!(pick_continuation(std::iter::empty(), 100), None);
    }
}

#[cfg(test)]
mod vram_limit_tests;

#[cfg(test)]
mod vram_fill_tests;

#[cfg(test)]
mod explicit_ctx_tests {
    use super::explicit_ctx_rung;
    use crate::seam::CtxRung::{Serve, Spill};

    /// With the spill off, a window the session's formats cannot hold is served as asked, in those
    /// formats, where the allocation guard meets it: the rung neither cuts it nor lowers the
    /// precision.
    #[test]
    fn an_unspilled_explicit_window_is_served_as_asked() {
        assert_eq!(explicit_ctx_rung(8000, 1, false, 5000), Serve(8000));
        assert_eq!(explicit_ctx_rung(8000, 1, false, 0), Serve(8000));
    }

    /// Never spill what already fits.
    #[test]
    fn a_fitting_window_is_served_whole() {
        assert_eq!(explicit_ctx_rung(5000, 1, false, 5000), Serve(5000));
        assert_eq!(explicit_ctx_rung(5000, 1, true, 5000), Serve(5000));
    }

    /// Each `--parallel` slot owns a full cache, so the demand is the window times the slots.
    #[test]
    fn every_slot_owns_a_cache() {
        assert_eq!(explicit_ctx_rung(4000, 2, true, 6000), Spill(4000));
        assert_eq!(explicit_ctx_rung(4000, 3, true, 6000), Spill(4000));
        assert_eq!(
            explicit_ctx_rung(4000, 1, true, 6000),
            Serve(4000),
            "one cache fits"
        );
    }

    /// Under `kv.overflow` a window the session's formats cannot hold is kept, spilled, never cut.
    #[test]
    fn overflow_spills_what_the_formats_cannot_hold() {
        assert_eq!(explicit_ctx_rung(8000, 1, true, 5000), Spill(8000));
        assert_eq!(explicit_ctx_rung(4000, 2, true, 6000), Spill(4000));
    }
}

#[cfg(test)]
mod bench_placement_tests {
    use super::*;

    fn tiny_llama_model() -> infr_testkit::gguf::SyntheticModel {
        use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};
        const NE: usize = 64;
        const NFF: usize = 128;
        const N_HEAD: usize = 2;
        const N_KV: usize = 2;
        const HD: usize = NE / N_HEAD;
        const VOCAB: usize = 32;
        let k = |key: &str| format!("llama.{key}");
        let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
        let meta = vec![
            (
                "general.architecture".to_string(),
                Meta::Str("llama".to_string()),
            ),
            u("block_count", 1),
            u("context_length", 128),
            u("embedding_length", NE),
            u("feed_forward_length", NFF),
            u("attention.head_count", N_HEAD),
            u("attention.head_count_kv", N_KV),
            u("rope.dimension_count", HD),
            (k("rope.freq_base"), Meta::F32(1.0e4)),
            (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
            (
                "tokenizer.ggml.model".to_string(),
                Meta::Str("gpt2".to_string()),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                Meta::StrArr(
                    (0..VOCAB)
                        .map(|i| char::from(b'!' + i as u8).to_string())
                        .collect(),
                ),
            ),
            (
                "tokenizer.ggml.merges".to_string(),
                Meta::StrArr(Vec::new()),
            ),
            ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(0)),
            (
                "tokenizer.ggml.add_bos_token".to_string(),
                Meta::Bool(false),
            ),
        ];
        let tensors = vec![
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
        ];
        SyntheticModel { meta, tensors }
    }

    fn tiny_llama_gguf(tag: &str) -> infr_testkit::gguf::TempGguf {
        infr_testkit::gguf::TempGguf::write(tag, &tiny_llama_model())
    }

    /// B-BENCH-BANNER-KV-TYPE: `BenchPlacement` must report the K and V cache formats the session
    /// actually built — including explicit `kv.type_k`/`kv.type_v`, an unset config (f16: the
    /// precision is never lowered on its own) and a live session whose formats differ from it.
    #[test]
    fn bench_placement_reports_explicit_and_live_kv_formats() {
        let gguf = tiny_llama_gguf("bench-placement-kv");

        // 1. Explicit mixed K/V (q8_0 / f16) must report q8_0 and f16, not f16/f16.
        let mut mixed_cfg = crate::EngineConfig::default();
        mixed_cfg.kv.type_k = Some(DType::Q8_0);
        mixed_cfg.kv.type_k_specified = true;
        mixed_cfg.kv.type_v = Some(DType::F16);
        mixed_cfg.kv.type_v_specified = true;
        let mixed = SeamModel::load_with(gguf.path(), None, std::sync::Arc::new(mixed_cfg))
            .expect("load mixed");
        let mut live_state: Option<crate::seam::SeamKv> = None;
        mixed
            .with_cpu(|res| {
                crate::seam::generate_dense_cpu_session(
                    res,
                    &mixed.gguf,
                    &mixed.cfg,
                    &mixed.ecfg,
                    mixed.embd(),
                    mixed.per_layer_embd.as_ref(),
                    &[1, 2, 3],
                    1,
                    None,
                    None,
                    |_| {},
                    &mut live_state,
                    32,
                )
            })
            .expect("cpu session");
        let live_kv = live_state.as_ref().expect("session populated");
        assert_eq!((live_kv.k_fmt, live_kv.v_fmt), (DType::Q8_0, DType::F16));
        let place_live = mixed.build_bench_placement(Some(live_kv), 0, 0);
        assert_eq!(
            (place_live.kv_k, place_live.kv_v),
            (DType::Q8_0, DType::F16)
        );
        let place_fallback = mixed.build_bench_placement(None, 0, 0);
        assert_eq!(
            (place_fallback.kv_k, place_fallback.kv_v),
            (DType::Q8_0, DType::F16)
        );

        // 2. Unset config: f16/f16, and a live session's actual dtypes take precedence.
        let default_model = SeamModel::load_with(
            gguf.path(),
            None,
            std::sync::Arc::new(crate::EngineConfig::default()),
        )
        .expect("load default");
        let place_f16 = default_model.build_bench_placement(None, 0, 0);
        assert_eq!((place_f16.kv_k, place_f16.kv_v), (DType::F16, DType::F16));
        let mut reclamped = live_state.expect("live kv");
        reclamped.k_fmt = DType::Q8_0;
        reclamped.v_fmt = DType::Q8_0;
        let place_reclamped = default_model.build_bench_placement(Some(&reclamped), 0, 0);
        assert_eq!(
            (place_reclamped.kv_k, place_reclamped.kv_v),
            (DType::Q8_0, DType::Q8_0)
        );
    }

    /// `SeamModel::render_chat` and `render_chat_messages` refuse a mistyped or overflowing
    /// `tokenizer.ggml.bos_token_id` naming the key instead of silently dropping or wrapping it.
    #[test]
    fn seam_render_chat_refuses_bad_bos_token_id() {
        use infr_testkit::gguf::{Meta, TempGguf};
        let ecfg = std::sync::Arc::new(crate::EngineConfig::default());
        let write_with_bos = |tag: &str, bos: Meta| {
            let mut m = tiny_llama_model();
            m.meta.push((
                "tokenizer.chat_template".into(),
                Meta::Str("{{ bos_token }}{{ messages[0].content }}".into()),
            ));
            m.meta.push(("tokenizer.ggml.bos_token_id".into(), bos));
            TempGguf::write(tag, &m)
        };

        let ok_gguf = write_with_bos("seam-bos-ok", Meta::U32(1));
        let ok = SeamModel::load_with(ok_gguf.path(), None, ecfg.clone()).expect("load seam model");
        assert_eq!(ok.render_chat("hi").unwrap(), "\"hi");
        assert_eq!(ok.render_chat_messages(&[("user", "hi")]).unwrap(), "\"hi");

        let over = u64::from(u32::MAX) + 1;
        let over_gguf = write_with_bos("seam-bos-over", Meta::U64(over));
        let over_m =
            SeamModel::load_with(over_gguf.path(), None, ecfg.clone()).expect("load seam model");
        for err in [
            over_m.render_chat("hi").unwrap_err(),
            over_m.render_chat_messages(&[("user", "hi")]).unwrap_err(),
        ] {
            let msg = format!("{err:#}");
            assert!(
                msg.contains("tokenizer.ggml.bos_token_id")
                    && msg.contains(&over.to_string())
                    && msg.contains("u32::MAX"),
                "{msg}"
            );
        }

        let bad_gguf = write_with_bos("seam-bos-str", Meta::Str("0".into()));
        let bad_m = SeamModel::load_with(bad_gguf.path(), None, ecfg).expect("load seam model");
        for err in [
            bad_m.render_chat("hi").unwrap_err(),
            bad_m.render_chat_messages(&[("user", "hi")]).unwrap_err(),
        ] {
            let msg = format!("{err:#}");
            assert!(
                msg.contains("tokenizer.ggml.bos_token_id") && msg.contains("not a non-negative"),
                "{msg}"
            );
        }
    }

    /// `SlotPool::pick` must preserve `self.slots[best_i]` (and not drop it as `None`) when
    /// `dst.seed_from` returns an error.
    #[test]
    fn slot_pool_pick_preserves_source_slot_on_seed_from_error() {
        use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
        use infr_core::graph::Graph;

        struct FailingSeedBackend {
            inner: CpuBackend,
        }
        impl Backend for FailingSeedBackend {
            fn name(&self) -> &str {
                self.inner.name()
            }
            fn capabilities(&self) -> Capabilities {
                self.inner.capabilities()
            }
            fn alloc(
                &self,
                bytes: usize,
                usage: BufferUsage,
            ) -> infr_core::Result<Box<dyn Buffer>> {
                self.inner.alloc(bytes, usage)
            }
            fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
                self.inner.upload(dst, src)
            }
            fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
                self.inner.download(src, dst)
            }
            fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
                self.inner.compile(graph)
            }
            fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
                self.inner.execute(plan, bindings)
            }
            fn sync(&self) -> infr_core::Result<()> {
                self.inner.sync()
            }
            fn copy_kv_prefix(
                &self,
                _src: &dyn Buffer,
                _dst: &dyn Buffer,
                _dtype: DType,
                _elems: usize,
                _cap: usize,
            ) -> infr_core::Result<()> {
                Err(infr_core::Error::backend("injected seed_from failure"))
            }
        }

        let gguf = tiny_llama_gguf("slot-pool-pick-seed-err");
        let ec = std::sync::Arc::new(crate::EngineConfig::default());
        let model = SeamModel::load_with(gguf.path(), None, ec.clone()).expect("load model");
        let be = FailingSeedBackend {
            inner: CpuBackend::new(),
        };

        // Populate slot 0 with a 20-token prompt (>= MIN_SEED = 16).
        let shared_prefix: Vec<u32> = (1..=20).collect();
        let mut slot0 = None;
        crate::seam::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be.inner),
            &model.gguf,
            &model.cfg,
            &ec,
            model.embd(),
            None,
            &shared_prefix,
            1,
            |_| {},
            &mut slot0,
            64,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect("populate slot 0");
        let slot0 = slot0.expect("slot 0 initialized");
        let slot0_cached = slot0.cached.clone();
        assert!(slot0_cached.len() >= 18);

        // Fork an empty slot 1 as target, then pick a prompt that shares 18 tokens with slot 0
        // (diverging at token 18, so it is NOT a continuation of slot 0 and triggers `seed_from`).
        let mut slot1 = slot0.fork(&be, &model.cfg).expect("fork slot 1");
        slot1.cached = vec![30, 31];
        slot1.written_end = 2;

        let mut pool = SlotPool::new();
        pool.slots = vec![Some(slot0), Some(slot1)];
        pool.last_used = vec![2, 1]; // slot 1 is LRU -> chosen as target
        pool.tenants = vec![None, None];
        pool.tick = 2;

        let mut new_prompt: Vec<u32> = shared_prefix[..18].to_vec();
        new_prompt.extend([25, 26]);
        let mut two_slot_ec = crate::EngineConfig::default();
        two_slot_ec.kv.slots = 2;

        let err = pool
            .pick(&be, &model.cfg, &two_slot_ec, &new_prompt, None)
            .expect_err("seed_from error must propagate");
        assert!(
            format!("{err:#}").contains("injected seed_from failure"),
            "{err:#}"
        );
        // Source slot (best_i = 0) must still be `Some` with its original cached tokens intact!
        let preserved = pool.slots[0]
            .as_ref()
            .expect("source slot must NOT be lost when seed_from fails");
        assert_eq!(preserved.cached, slot0_cached);
        // Target slot (target = 1) must be cleanly cleared by `seed_from`.
        let target = pool.slots[1].as_ref().expect("target slot remains Some");
        assert!(target.cached.is_empty());
        assert_eq!(target.written_end, 0);
    }

    /// `DenseSession::refresh_max_ctx` updates `session.max_ctx` from the slot's allocated `SeamKv`
    /// even when the first generation fails after cold-init reclamp (e.g. prompt exceeds the
    /// reclamped window).
    #[test]
    fn dense_session_refresh_max_ctx_updates_after_cold_init_reclamp_even_on_error() {
        let gguf = tiny_llama_gguf("refresh-max-ctx");
        let ec = std::sync::Arc::new(crate::EngineConfig::default());
        let model = SeamModel::load_with(gguf.path(), None, ec.clone()).expect("load model");
        let mut sess: DenseSession<CpuBackend> = DenseSession {
            be: CpuBackend::new(),
            pool: SlotPool::new(),
            max_ctx: 128,
            cfg: ec.clone(),
            ext: (),
        };
        let slot = sess
            .pool
            .pick(&sess.be, &model.cfg, &ec, &[1, 2, 3], None)
            .expect("pick slot");

        // Simulate a cold init that reclamped `want_ctx` (128 -> 32) and then failed on a prompt
        // longer than 32 tokens: `pool.slots[slot]` holds the reclamped `SeamKv`, and
        // `refresh_max_ctx` must update `sess.max_ctx` unconditionally before propagating the error.
        let mut cfg_capped = model.cfg.clone();
        cfg_capped.ctx_limit = Some(32);
        let too_long: Vec<u32> = (0..40).map(|i| (i % 16) as u32).collect();
        let res = crate::seam::generate_dense_backend(
            &sess.be,
            &crate::seam::cpu_upload_bind(&sess.be),
            &model.gguf,
            &cfg_capped,
            &ec,
            model.embd(),
            None,
            &too_long,
            4,
            |_| {},
            &mut sess.pool.slots[slot],
            sess.max_ctx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        sess.refresh_max_ctx(slot);
        let err = res.expect_err("prompt longer than reclamped window must return ContextOverflow");
        assert!(
            err.downcast_ref::<crate::ContextOverflow>().is_some(),
            "{err:#}"
        );
        assert_eq!(
            sess.max_ctx, 32,
            "session.max_ctx must refresh to the allocated slot's max_ctx even on error"
        );
    }
}
