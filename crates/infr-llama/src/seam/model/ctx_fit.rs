//! What context a Vulkan session opens at: the fit of the KV cache to the device, what spills
//! to host memory, and what is refused.

use super::*;
pub(super) use crate::seam::PreloadHeld;
use infr_core::WeightSource;

/// The fit before the load ([`crate::seam::post_load_ctx`]) for an explicit `want`-token context
/// across `n_slots` caches, each of which owns a full cache: `fit` is the tokens the session's own
/// formats hold in total.
///
/// Split out as a pure fn so the rung is unit-testable without a live backend.
pub(super) fn explicit_ctx_rung(
    want: usize,
    n_slots: usize,
    overflow: bool,
    fit: usize,
) -> crate::seam::CtxRung {
    crate::seam::post_load_ctx(want, true, overflow, fit / n_slots.max(1))
}

/// What [`SeamModel::clamp_default_ctx`]'s refusal retake priced, for the messages and the refusal
/// detail: a model that can keep its experts in a host tier and one that streams its dense layers
/// hold back different bytes, and a refusal has to say which was priced.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PreloadRetake {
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
    pub(super) fn streams(self) -> bool {
        matches!(self, Self::StreamedLayers)
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamModel {
    /// Resolve a DEFAULT context length against the VRAM budget: what the loaded weights will hold
    /// ([`preload_held`](Self::preload_held)) + one KV cache (priced as the exact allocation,
    /// [`kv_fit_ctx`](Self::kv_fit_ctx)) + the dense activation reserve must fit the allocatable
    /// bytes. The rung ladder is [`crate::seam::post_load_ctx`]'s, in order:
    ///
    ///  1. **f16 fits `want`** → use it, say nothing. (The overwhelmingly common case: the fit
    ///     walks the same prefill-chunk ladder placement walks.)
    ///  2. **f16 serves at least [`MIN_SESSION_CTX`](crate::seam::MIN_SESSION_CTX)** → clamp and
    ///     log, whether or not `kv.overflow` is on: the clamp comes before the spill. The KV format
    ///     is never lowered on the way.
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
    pub(super) fn clamp_default_ctx(
        &self,
        vk: &infr_vulkan::VulkanBackend,
        want: usize,
    ) -> Result<usize> {
        use crate::seam::{CtxRung, DenseDefaultFail};
        crate::seam::debug_assert_scope_for(vk);
        let (fit, rung, held, retake) = if self.cfg.moe.is_none() {
            let dev = crate::seam::DenseFitDevice::from_vk(vk);
            match crate::seam::fit_dense_default_with_ple(
                self.gguf.tensors(),
                !self.gguf.exl3_weights().is_empty(),
                &self.cfg,
                &self.ecfg,
                &dev,
                want,
            ) {
                Ok(out) => {
                    if !out.gpu_ple
                        && crate::seam::runner::gpu_ple_active(
                            &self.cfg,
                            &self.ecfg,
                            &self.gguf,
                            vk.capabilities().embed_gather,
                        )
                        && !crate::seam::host_ple_pinned()
                    {
                        crate::seam::pin_host_ple();
                        crate::seam::log_host_ple_fallback(self.gguf.tensors(), &vk.vram());
                    }
                    let retake = if out.streamed {
                        crate::seam::pin_dense_stream_fit();
                        self.pin_streamed_retake(vk, out.held, out.raw_fit, want);
                        tracing::warn!(
                            requested_ctx = want,
                            fit_ctx = out.raw_fit,
                            resident_weights_bytes = out.held.weights,
                            "ctx fit: the weights resident leave no usable KV cache at this \
                             model's default context {want} that placement can hold, but its \
                             layer weights can stream — fitting the context as streamed (a \
                             {}-token fit) so placement keeps what stays resident in VRAM instead \
                             of refusing the model",
                            out.raw_fit,
                        );
                        PreloadRetake::StreamedLayers
                    } else {
                        PreloadRetake::Resident
                    };
                    (out.raw_fit, out.rung, out.held, retake)
                }
                Err(DenseDefaultFail::NoKv) => return Ok(want),
                Err(DenseDefaultFail::SpillRefused(e)) => return Err(e),
                Err(DenseDefaultFail::NoUsableCache {
                    fit,
                    held,
                    streamed,
                }) => {
                    let retake = if streamed {
                        PreloadRetake::StreamedLayers
                    } else {
                        PreloadRetake::Resident
                    };
                    (fit, CtxRung::Refuse, held, retake)
                }
            }
        } else {
            let Some(mut fit) = self.kv_fit_ctx(vk) else {
                return Ok(want); // pure recurrent-state arch: no per-token KV to size.
            };
            // Whether the cache can spill: the flag the backend's own KV placement reads
            // (`kv.overflow`, off the `Config` the backend was built with); never on a
            // unified-memory device, where it frees nothing.
            let spill = infr_core::backend::DeviceMemory::kv_spill_armed(vk);
            let mut rung = crate::seam::post_load_ctx(want, false, spill, fit);
            let mut held = self.preload_held(vk);
            let mut retake = PreloadRetake::Resident;
            // The ladder's order is decided: a window is clamped, then spilled at the minimum with
            // the weights resident, and only a rung that cannot stand falls back to a footprint
            // that streams. Decode re-reads every streamed weight on each token, where a spill
            // costs PCIe in proportion to depth, so a resident spill that passes its checks is
            // kept.
            let mut resident_err = match rung {
                CtxRung::Spill(ctx) => self.refuse_default_spill(vk, ctx, held, false).err(),
                _ => None,
            };
            // A rung that cannot stand is a refusal or a spill the room or the host cannot hold.
            // It is retaken with only what stays resident plus the arenas' floor and upload ring
            // held back: an expert-paged footprint. A model that can do neither keeps the rung it
            // had.
            if crate::seam::retake_needed(rung, resident_err.is_some())
                && let Some((r_fit, r_held)) = self.paged_preload_fit(vk)
            {
                let kind = PreloadRetake::PagedExperts;
                let r_rung = crate::seam::post_load_ctx(want, false, spill, r_fit);
                let r_err = match r_rung {
                    CtxRung::Spill(ctx) => self
                        .refuse_default_spill(vk, ctx, r_held, kind.streams())
                        .err(),
                    _ => None,
                };
                if crate::seam::adopt_retake(r_rung, r_err.is_some()) {
                    tracing::warn!(
                        requested_ctx = want,
                        fit_ctx = r_fit,
                        resident_weights_bytes = r_held.weights,
                        "ctx fit: the weights resident leave no usable KV cache at this model's \
                         default context {want} that placement can hold, but its expert banks can \
                         page — fitting the context as streamed (a {r_fit}-token fit) so \
                         placement keeps what stays resident in VRAM instead of refusing the model",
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
                    // the weights paged would have had, not price them resident.
                    fit = r_fit;
                    rung = r_rung;
                    held = r_held;
                    retake = kind;
                }
            }
            if let Some(e) = resident_err {
                return Err(e);
            }
            (fit, rung, held, retake)
        };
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
    pub(super) fn fit_explicit_ctx(
        &self,
        vk: &infr_vulkan::VulkanBackend,
        want: usize,
        n_slots: usize,
    ) -> Option<crate::seam::CtxRung> {
        let fit = self.kv_fit_ctx_slots(vk, n_slots)?; // `None`: pure recurrent-state arch.
        Some(explicit_ctx_rung(
            want,
            n_slots,
            infr_core::backend::DeviceMemory::kv_spill_armed(vk),
            fit,
        ))
    }

    /// The refuse rung for a context the USER chose, taken before any weight is loaded: `Err` when
    /// even the smallest KV cache `n_slots` windows of `want` tokens could still allocate
    /// (`crate::seam::kv_floor_alloc_bytes`) cannot fit the device at all, or, when
    /// [`fit_explicit_ctx`](Self::fit_explicit_ctx)'s `rung` spills the cache, when the part that
    /// spills does not fit the host ([`refuse_unhostable_ctx`](Self::refuse_unhostable_ctx)). Runs
    /// after it, under the same placement scope.
    pub(super) fn refuse_explicit_ctx(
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
            infr_core::backend::DeviceMemory::kv_spill_armed(vk),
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
    pub(super) fn kv_fit_ctx(&self, vk: &infr_vulkan::VulkanBackend) -> Option<usize> {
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
    /// the paged and streamed retakes price their own footprints with
    /// [`crate::seam::paged_fit_ctx`] and [`crate::seam::dense_stream_fit_ctx`] instead.
    fn kv_fit_ctx_held(&self, vk: &infr_vulkan::VulkanBackend, held: u64) -> Option<usize> {
        // The fit walks the prefill chunk heights placement could settle on, read from the pins.
        crate::seam::debug_assert_scope_for(vk);
        let vram = vk.vram();
        let (k_fmt, v_fmt) = self.kv_fit_fmts();
        // The snapshot goes in whole: `kv_fit_ctx_for` derives its budget from the allocator's OWN
        // ceiling (`VramInfo::alloc_room`), not from the raw free figure — the VRAM guard reserves
        // the snapshot's `guard_headroom` below it and refuses anything reaching into it. Budgeting
        // against `vram.available` would plan a context past what can ever be allocated, and the
        // overhang would land as a mid-prefill alloc failure. The placement sweeps derive from the
        // same function, so the context this validates is one placement will actually take
        // (`seam`'s drift tests).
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
    pub(super) fn preload_held(&self, vk: &infr_vulkan::VulkanBackend) -> PreloadHeld {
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
        if vk.system_placement() {
            return None;
        }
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
        if self.cfg.moe.is_some() || vk.system_placement() {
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
    pub(super) fn kv_fit_fmts(&self) -> (DType, DType) {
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
}
