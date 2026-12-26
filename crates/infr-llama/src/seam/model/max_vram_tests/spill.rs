//! Contexts that do not fit the device: the spill to system RAM, and the refusals.

use super::super::{DenseVulkanSession, SeamModel, open_backend};
use super::harness::{
    MIB, RESIDUAL_SLACK, SPILL_ROOM, device_holds, ensure, limited_cfg, limited_cfg_with, load,
    long_prompt, qwen3_06b, reader, reader_with_room, retry_if_moved, retry_if_moved_with, slot,
    wrong,
};
use super::vram_settle::settled_use;
use crate::EngineConfig;
use crate::seam::{
    KvAlign, MIN_SESSION_CTX, extra_slot_logits_rows, kv_bytes_estimate_fmt, kv_spill_reserve,
    kv_spill_split,
};
use infr_core::backend::Backend;
use infr_core::{DType, SizeSpec};
use infr_testkit::settle::SETTLE_SLACK;
use std::sync::Arc;

/// The KV precision is never lowered to fit an explicit context (decided 2026-12-13): on a limited
/// device, the trained window Qwen3-0.6B's f16 cache cannot hold beside its weights
/// ([`SPILL_ROOM`]), under the default configuration, is kept as asked in f16 with the part of the
/// cache that does not fit placed in system RAM. The placement is read off the backend: host bytes
/// beyond zero, device bytes within the room the weights left. On a unified-memory device, where
/// the spill never arms, the window is refused before any weight loads, with the ways out named,
/// and is not served in q8_0 either.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn an_explicit_ctx_f16_cannot_hold_is_spilled_in_f16_never_served_in_q8() {
    let Some(path) = qwen3_06b() else {
        eprintln!("skip: Qwen3-0.6B is not in the HF cache");
        return;
    };
    let Some(reader) = reader_with_room(SPILL_ROOM) else {
        return;
    };
    let unified = reader.capabilities().unified_memory;
    let run = || -> Result<(), String> {
        let limit = settled_use(reader) + SPILL_ROOM;
        let probe =
            SeamModel::load_with(&path, None, default_spill_cfg(limit, None)).expect("model load");
        let want = probe.cfg.n_ctx_train;
        let vk = open_backend(None, probe.ecfg.clone()).expect("backend");
        let _scope = crate::seam::enter_backend_scope(&vk);
        let f16 = probe.kv_fit_ctx(&vk).expect("an attention model");
        drop(vk);
        // What the probe backend freed lands before the session's own backend measures the
        // room.
        settled_use(reader);
        ensure(f16 < want, || {
            format!("{want} tokens fit in f16 ({f16}): nothing would spill")
        })?;

        let model = SeamModel::load_with(&path, None, default_spill_cfg(limit, Some(want)))
            .expect("model load");
        if unified {
            let err = match model.vulkan_session(want) {
                Ok(_) => return Err(format!("{want} opened on unified memory")),
                Err(e) => e.to_string(),
            };
            eprintln!("unified memory: {err}");
            return ensure(
                err.contains(&format!("context {want} cannot be served on this device"))
                    && err.contains("INFR_KV_TYPE_K=q8_0")
                    && err.contains("INFR_DEV=cpu")
                    && err.contains("INFR_KV_OVERFLOW"),
                || format!("not the refusal naming the ways out: {err}"),
            );
        }
        let ran = spilled_run(&model, |m| m.vulkan_session(want))
            .map_err(|e| format!("ctx {want}: {e}"))?;
        eprintln!(
            "f16 fits {f16}; asked {want}, served {} at {:?}/{:?}",
            ran.ctx, ran.k_fmt, ran.v_fmt
        );
        ensure(ran.ctx == want, || {
            format!(
                "an explicit context is served as asked: asked {want}, served {}",
                ran.ctx
            )
        })?;
        ensure((ran.k_fmt, ran.v_fmt) == (DType::F16, DType::F16), || {
            format!("served in {:?}/{:?}, not f16", ran.k_fmt, ran.v_fmt)
        })?;
        ensure(
            ran.counts.host_bytes > 0 && ran.counts.vram_bytes > 0,
            || format!("not a partial spill: {:?}", ran.counts),
        )?;
        ensure(!ran.streamed, || "the weights streamed".to_string())
    };
    retry_if_moved("the explicit window under the default spill", run)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// The runner's refusal after the weights load, beside the largest window the pre-load fit accepts.
/// Part 1: the largest explicit f16 window the fit accepts before the load (`fits`) runs as asked
/// in f16 — the fit prices what the weights commit, the upload staging past the reserve and the
/// driver's reserve. Part 2: an explicit f16 window (`over`) whose KV cache alone fits the whole
/// device's `alloc_room` with 128 MiB + [`SETTLE_SLACK`] to spare (so `refuse_explicit_ctx` accepts
/// it before the load) but exceeds the room left once the weights load — with `paging.cache` pinned
/// to 64 MiB so placement completes the load instead of refusing on the streaming floor before the
/// weights upload — is refused cleanly between the weight upload and the KV allocation by
/// `refuse_unallocatable_kv(..., "after the weights", ...)` with the sizes, not by the allocation
/// guard on one layer's buffer (docs/backlog/preload-fit-unpriced.md). Both windows are sized
/// against a probe with [`SETTLE_SLACK`] less room than the sessions get, so the desktop sharing
/// the device moving a few MiB between the readings cannot push either one past its edge.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn explicit_ctx_short_of_the_room_after_the_weights_is_refused() {
    let Some(path) = qwen3_06b() else {
        eprintln!("skip: Qwen3-0.6B is not in the HF cache");
        return;
    };
    let Some(reader) = reader_with_room(SPILL_ROOM) else {
        return;
    };
    let run = || -> Result<(), String> {
        let used = settled_use(reader);
        let limit = used + SPILL_ROOM;
        let probe = load(&path, limit, None);
        // Both windows are taken at the edge of a room `SETTLE_SLACK` smaller than the
        // sessions get, so the desktop moving between this reading and theirs cannot push
        // either one past its edge.
        let vk = open_backend(None, limited_cfg(limit - SETTLE_SLACK, None)).expect("backend");
        let _scope = crate::seam::enter_backend_scope(&vk);
        let fits = probe.kv_fit_ctx(&vk).expect("an attention model");
        // Largest f16 window whose KV cache alone fits `vk.alloc_room() - 128 MiB`:
        // `refuse_explicit_ctx` checks the cache alone against the device's room, so it
        // accepts `over` with 128 MiB + `SETTLE_SLACK` to spare; once the weights and the
        // 64 MiB streaming cache load (~324 MiB total, well above 144 MiB),
        // `refuse_unallocatable_kv` refuses it right after the weights.
        let target_kv = vk.alloc_room().saturating_sub(128 * MIB);
        let ring = crate::seam::kv_ring_wanted(&probe.cfg, &probe.ecfg);
        let min_ub = crate::seam::ubatch_candidates(&probe.ecfg)
            .into_iter()
            .min()
            .unwrap_or(128);
        let align = KvAlign::of(&vk);
        let kv_of = |ctx: usize| -> u64 {
            kv_bytes_estimate_fmt(&probe.cfg, ctx, ring, min_ub, align, DType::F16, DType::F16)
        };
        let (mut lo, mut hi) = (fits, fits.max(1));
        while kv_of(hi) <= target_kv {
            lo = hi;
            hi *= 2;
        }
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if kv_of(mid) <= target_kv {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let over = lo;
        // The sessions measure their room with one model loaded, their own, as the windows
        // were measured with the probe's: on a unified-memory device a second model's host
        // memory would come out of the room.
        drop((vk, probe));
        // What the probe backend freed lands before the session's own backend measures the
        // room.
        settled_use(reader);
        ensure(fits < over, || {
            format!("the fit ({fits}) must be below the cache-only window ({over})")
        })?;

        let model = load(&path, limit, Some(fits));
        let mut sess = model.vulkan_session(fits).map_err(|e| {
            format!("the pre-load fit did not accept its own largest window {fits}: {e}")
        })?;
        model
            .generate_vulkan_session(&mut sess, "The capital of France is", 4, None, |_| {})
            .map_err(|e| format!("the largest window the fit accepts, {fits}, failed: {e}"))?;
        let (_, kv) = slot(&sess);
        ensure(kv.max_ctx == fits, || {
            format!(
                "an explicit context is served as asked: asked {fits}, served {}",
                kv.max_ctx
            )
        })?;
        ensure((kv.k_fmt, kv.v_fmt) == (DType::F16, DType::F16), || {
            format!("served in {:?}/{:?}, not f16", kv.k_fmt, kv.v_fmt)
        })?;
        // Its model too, so the second session measures with one model loaded, as `over`
        // was measured.
        drop((sess, model));
        // What the first session freed lands before the second one's placement measures the
        // room.
        settled_use(reader);

        // The refusal after the weights is the one the spill would have prevented, so the
        // spill is off: this is what a user who set `INFR_KV_OVERFLOW=0` meets.
        let f16 = limited_cfg_with(limit, Some(over), |c| {
            c.kv.overflow = false;
            c.kv.type_k = Some(DType::F16);
            c.kv.type_k_specified = true;
            c.kv.type_v = Some(DType::F16);
            c.kv.type_v_specified = true;
            c.kernels
                .vulkan
                .tune
                .pin("memory.placement", "device_local");
            c.paging.cache = Some(SizeSpec::Bytes(64 * MIB));
        });
        let model = SeamModel::load_with(&path, None, f16).expect("model load");
        let mut sess = model.vulkan_session(over).map_err(|e| {
            format!("the refusal before the load counts the cache alone, yet {over}: {e}")
        })?;
        let Err(err) =
            model.generate_vulkan_session(&mut sess, "The capital of France is", 4, None, |_| {})
        else {
            return Err(format!(
                "the window {over} ran: it must not once the weights' own memory is counted"
            ));
        };
        eprintln!("fit {fits}; asked {over} in f16: {err}");
        let msg = err.to_string();
        ensure(
            msg.contains(&format!("context {over} cannot be served"))
                && msg.contains("after the weights"),
            || format!("the refusal after the load, not another failure: {msg}"),
        )
    };
    retry_if_moved("the windows beside the weights", run).unwrap_or_else(|e| panic!("{e}"));
}

/// The ladder's order under the default `kv.overflow` on a device whose room holds Qwen3-0.6B's
/// trained window in neither cache format ([`SPILL_ROOM`]): the auto-sized window is clamped to
/// what fits in VRAM before the load and runs at that, with its cache allocated whole in device
/// memory. A fit before the load that kept the trained window under `kv.overflow` would leave the
/// re-clamp after the load to cut it.
///
/// The backend placed none of the cache in system RAM, on either kind of device: on a discrete one
/// a window the ladder serves whole is allocated as without the flag (the few KB a buffer takes
/// past its price must not send its last buffers to system RAM), and on a unified-memory one
/// nothing spills at all. Where the budget is live and not unified, the allocation's commitment
/// says the same. The explicit window that does not fit, which spills, is
/// [`overflow_spills_an_explicit_ctx_that_does_not_fit`]'s.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn overflow_clamps_an_auto_sized_ctx() {
    let Some(path) = qwen3_06b() else {
        eprintln!("skip: Qwen3-0.6B is not in the HF cache");
        return;
    };
    let Some(reader) = reader_with_room(SPILL_ROOM) else {
        return;
    };
    let run = || -> Result<(), String> {
        let limit = settled_use(reader) + SPILL_ROOM;
        let cfg = limited_cfg(limit, None);
        let model = SeamModel::load_with(&path, None, cfg).expect("model load");
        let trained = model.cfg.n_ctx_train;
        let mut sess = model
            .vulkan_session_default()
            .map_err(|e| format!("the auto-sized session did not open: {e}"))?;
        let opened = sess.max_ctx;
        model
            .generate_vulkan_session(&mut sess, "The capital of France is", 4, None, |_| {})
            .map_err(|e| format!("the clamped window {opened} did not run: {e}"))?;
        let vram = sess.vram();
        let (_, kv) = slot(&sess);
        let allocated: u64 = kv
            .kbufs
            .iter()
            .chain(&kv.vbufs)
            .map(|b| b.len_bytes() as u64)
            .sum();
        let committed = kv.kv_committed.filter(|_| vram.live && !vram.uma);
        eprintln!(
            "trained {trained}, opened {opened}, served {} ({:?}/{:?}); KV buffers holding \
             {allocated}, committed {:?}, unified memory {}",
            kv.max_ctx, kv.k_fmt, kv.v_fmt, kv.kv_committed, vram.uma
        );
        ensure(opened < trained, || {
            format!(
                "the auto-sized window opened at {opened} of the trained {trained}: kept \
                 whole, not clamped, under kv.overflow"
            )
        })?;
        ensure((MIN_SESSION_CTX..=opened).contains(&kv.max_ctx), || {
            format!("opened with {opened} tokens, served {}", kv.max_ctx)
        })?;
        ensure((kv.k_fmt, kv.v_fmt) == (DType::F16, DType::F16), || {
            format!(
                "the clamp lowered the precision: served {:?}/{:?}, not f16",
                kv.k_fmt, kv.v_fmt
            )
        })?;
        let placed = sess.be.kv_spill_counts();
        ensure(placed.host_bufs == 0, || {
            format!("a served cache placed buffers in system RAM: {placed:?}")
        })?;
        match committed {
            Some(c) => ensure(c >= allocated, || {
                format!(
                    "the clamped cache's allocation took {c} bytes of device memory for \
                     {allocated} bytes of buffers: part of it spilled"
                )
            }),
            None => {
                eprintln!("skip: where the clamped cache landed is not read off this budget");
                Ok(())
            }
        }
    };
    retry_if_moved("the auto-sized window", run).unwrap_or_else(|e| panic!("{e}"));
}

/// The prefill chunk the spill tests pin, so their prompts run several chunks on either device
/// and the chunk cannot move between the runs one test compares.
const SPILL_UBATCH: usize = 256;

/// Words in the spill tests' prompt: more than two [`SPILL_UBATCH`] chunks of Qwen3-0.6B
/// tokens and under [`MIN_SESSION_CTX`] with the decode, which the tests check.
const SPILL_PROMPT_WORDS: usize = 640;

/// Tokens the spill tests decode after the prompt.
const SPILL_DECODE: usize = 8;

/// [`limited_cfg_with`] at the default `kv.overflow` with the chunk pinned at
/// [`SPILL_UBATCH`]: what a user who passes nothing about the spill meets.
fn default_spill_cfg(limit: u64, ctx: Option<usize>) -> Arc<EngineConfig> {
    limited_cfg_with(limit, ctx, |c| {
        c.device.ubatch = Some(SPILL_UBATCH);
        c.device.ubatch_specified = true;
    })
}

/// [`limited_cfg_with`] with `kv.overflow` set on explicitly (the default is on, so this only
/// keeps the test independent of an ambient `INFR_KV_OVERFLOW=0`), the chunk pinned at
/// [`SPILL_UBATCH`], and, when `kv` is given, both cache sides set to it.
fn overflow_cfg(limit: u64, ctx: Option<usize>, kv: Option<DType>) -> Arc<EngineConfig> {
    limited_cfg_with(limit, ctx, |c| {
        c.kv.overflow = true;
        c.device.ubatch = Some(SPILL_UBATCH);
        c.device.ubatch_specified = true;
        if let Some(dt) = kv {
            c.kv.type_k = Some(dt);
            c.kv.type_k_specified = true;
            c.kv.type_v = Some(dt);
            c.kv.type_v_specified = true;
        }
    })
}

/// What one spilled run allocated, as the backend placed it.
struct SpilledRun {
    ctx: usize,
    k_fmt: DType,
    v_fmt: DType,
    counts: infr_core::budget::SpillCounts,
    prompt_tokens: usize,
    n_gen: usize,
    /// Whether placement streamed the weights.
    streamed: bool,
}

/// Open `open`'s session on `model`, run the spill prompt of several chunks and a short decode on
/// it, and report where the backend placed the cache. On a device with a live budget that is not
/// unified memory, also check what the spill left: when any of the cache went to device memory, the
/// device memory free after it is at least the spill reserve the run was priced with
/// (`kv_spill_reserve`), short by no more than [`RESIDUAL_SLACK`] a buffer placed there (what the
/// driver takes per buffer past its price); and the bytes the backend placed in device memory are
/// the split `kv_spill_split` priced from the room the placement allocated from
/// (`SeamKv::room_after_weights`, read after the backend gave back what it holds, plus what it
/// still reports reclaimable), to within one buffer.
fn spilled_run(
    model: &SeamModel,
    open: impl FnOnce(&SeamModel) -> anyhow::Result<DenseVulkanSession>,
) -> Result<SpilledRun, String> {
    let prompt = long_prompt(SPILL_PROMPT_WORDS);
    let prompt_tokens = model.encode(&prompt).expect("encode").len();
    ensure(
        prompt_tokens > 2 * SPILL_UBATCH && prompt_tokens + SPILL_DECODE < MIN_SESSION_CTX,
        || format!("the spill prompt is {prompt_tokens} tokens"),
    )?;
    let mut sess = open(model).map_err(|e| format!("the session did not open: {e}"))?;
    let stats = model
        .generate_vulkan_session(&mut sess, &prompt, SPILL_DECODE, None, |_| {})
        .map_err(|e| format!("the run failed: {e}"))?;
    let (_, kv) = slot(&sess);
    let run = SpilledRun {
        ctx: kv.max_ctx,
        k_fmt: kv.k_fmt,
        v_fmt: kv.v_fmt,
        counts: sess.be.kv_spill_counts(),
        prompt_tokens,
        n_gen: stats.n_gen,
        streamed: sess.be.dense_pager_totals().is_some(),
    };
    let vram = sess.vram();
    let after_room = vram.alloc_room();
    let _scope = crate::seam::PlacementScope::enter(sess.pins().clone());
    let reserve = kv_spill_reserve(
        &model.cfg,
        &model.ecfg,
        kv.max_ctx,
        kv.ubatch,
        sess.be.dense_paged(),
        vram.post_kv_reserve,
    );
    let measured = kv
        .room_after_weights
        .zip(kv.kv_committed)
        .filter(|_| vram.live && !vram.uma);
    if let Some((before, committed)) = measured {
        // The room the placement allocated from, as the runner read it after the release:
        // the guard's, plus what the backend still reports reclaimable. The cache's
        // commitment is a difference of two readings of the same figure.
        let room = before + kv.reclaimable_after_weights.unwrap_or(0);
        let align = KvAlign::of(&sess.be);
        let split = kv_spill_split(
            &model.cfg,
            kv.max_ctx,
            kv.kv_ring,
            kv.ubatch,
            align,
            kv.k_fmt,
            kv.v_fmt,
            1,
            room,
            reserve,
            crate::seam::kv_spill_cap(&model.ecfg),
        );
        let largest = kv
            .kbufs
            .iter()
            .chain(&kv.vbufs)
            .map(|b| align.commit.committed(b.len_bytes() as u64))
            .max()
            .unwrap_or(0);
        let left = room.saturating_sub(committed);
        eprintln!(
            "room after the weights {room} (alloc_room {before}), cache committed {committed}, \
             left {left}, after_room {after_room} (held {}), reserve {reserve}; priced split \
             {split:?}",
            vram.held
        );
        // What the cache itself may not take: a buffer placed in device memory leaves the
        // reserve free. Where the weights already left less than the reserve, the whole cache
        // goes to system RAM.
        ensure(run.counts.vram_bytes <= room, || {
            format!(
                "the backend placed {} bytes in device memory, more than the {room} the \
                 weights left",
                run.counts.vram_bytes
            )
        })?;
        ensure(
            run.counts.vram_bufs == 0 || left + RESIDUAL_SLACK * run.counts.vram_bufs >= reserve,
            || format!("the spill left {left} bytes free, short of its reserve {reserve}"),
        )?;
        ensure(
            run.counts.vram_bytes.abs_diff(split.vram) <= largest,
            || {
                format!(
                    "the backend placed {} bytes in device memory, the split priced {} \
                     (room before: {room} [alloc_room {before}], after: {after_room} \
                     [left {left}, held {}], committed {committed}, reserve {reserve})",
                    run.counts.vram_bytes, split.vram, vram.held
                )
            },
        )?;
    }
    eprintln!(
        "ctx {} ({:?}/{:?}), ubatch {}, prompt {} tokens, decoded {}, weights streamed {}; \
         {:?}",
        run.ctx,
        run.k_fmt,
        run.v_fmt,
        kv.ubatch,
        run.prompt_tokens,
        run.n_gen,
        run.streamed,
        run.counts
    );
    ensure(kv.ubatch == SPILL_UBATCH, || {
        format!("the pinned {SPILL_UBATCH}-row chunk ran at {}", kv.ubatch)
    })?;
    ensure(stats.n_gen > 0, || "nothing was decoded".to_string())?;
    Ok(run)
}

/// The first overflow case: under `kv.overflow`, an explicit context neither cache format holds in
/// device memory beside the weights (Qwen3-0.6B's trained window at [`SPILL_ROOM`]) opens as asked
/// and runs a prefill of several chunks and a decode, with part of its cache in system RAM and
/// nothing later refused ([`spilled_run`]'s checks). In the session's own f16 and with q8_0 set. On
/// a unified-memory device, where a spill frees nothing, the window is refused when the session
/// opens, before any weight loads, as it is without `kv.overflow`.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn overflow_spills_an_explicit_ctx_that_does_not_fit() {
    let Some(path) = qwen3_06b() else {
        eprintln!("skip: Qwen3-0.6B is not in the HF cache");
        return;
    };
    let Some(reader) = reader_with_room(SPILL_ROOM) else {
        return;
    };
    let unified = reader.capabilities().unified_memory;
    for kv in [None, Some(DType::Q8_0)] {
        let run = || -> Result<(), String> {
            let limit = settled_use(reader) + SPILL_ROOM;
            let probe = SeamModel::load_with(&path, None, overflow_cfg(limit, None, kv))
                .expect("model load");
            let want = probe.cfg.n_ctx_train;
            let vk = open_backend(None, probe.ecfg.clone()).expect("backend");
            let _scope = crate::seam::enter_backend_scope(&vk);
            // The fit in the session's own format: f16, or the q8_0 the user set.
            let fit = probe.kv_fit_ctx(&vk).expect("an attention model");
            drop(vk);
            settled_use(reader);
            ensure(fit < want, || {
                format!("{want} tokens fit (kv {kv:?}: {fit}): nothing would spill")
            })?;
            let model = SeamModel::load_with(&path, None, overflow_cfg(limit, Some(want), kv))
                .expect("model load");
            if unified {
                let err = match model.vulkan_session(want) {
                    Ok(_) => return Err(format!("kv {kv:?}: {want} opened on unified memory")),
                    Err(e) => e.to_string(),
                };
                eprintln!("unified memory, kv {kv:?}: {err}");
                return ensure(
                    err.contains(&format!("context {want} cannot be served on this device")),
                    || format!("kv {kv:?}: not the refusal before the load: {err}"),
                );
            }
            let ran = spilled_run(&model, |m| m.vulkan_session(want))
                .map_err(|e| format!("kv {kv:?}, ctx {want}: {e}"))?;
            ensure(ran.ctx == want, || {
                format!("asked {want}, served {}", ran.ctx)
            })?;
            let fmt = kv.unwrap_or(DType::F16);
            ensure((ran.k_fmt, ran.v_fmt) == (fmt, fmt), || {
                format!("served {:?}/{:?}, not {fmt:?}", ran.k_fmt, ran.v_fmt)
            })?;
            ensure(
                ran.counts.host_bytes > 0 && ran.counts.vram_bytes > 0,
                || format!("not a partial spill: {:?}", ran.counts),
            )?;
            ensure(!ran.streamed, || "the weights streamed".to_string())
        };
        retry_if_moved(format!("the explicit window, kv {kv:?}"), run)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// The room above what is in use, in MiB, at which Qwen3-0.6B's f16 cache holds about half the
/// minimum session context beside its weights under `cfg_at`'s configuration: where the
/// auto-sized window has nothing usable to clamp to, and a spill at the minimum keeps part of
/// it in device memory.
fn half_minimum_room(
    path: &std::path::Path,
    reader: &infr_vulkan::VulkanBackend,
    cfg_at: impl Fn(u64) -> Arc<EngineConfig>,
) -> u64 {
    let mut room = 700;
    loop {
        let limit = settled_use(reader) + room * MIB;
        let probe = SeamModel::load_with(path, None, cfg_at(limit)).expect("model load");
        let vk = open_backend(None, probe.ecfg.clone()).expect("backend");
        let _scope = crate::seam::enter_backend_scope(&vk);
        let f16 = probe.kv_fit_ctx(&vk).expect("an attention model");
        if f16 >= MIN_SESSION_CTX / 2 {
            eprintln!("{room} MiB of room: f16 holds {f16} tokens");
            return room;
        }
        room += 8;
        assert!(room < 2000, "no room up to 2000 MiB holds half the minimum");
    }
}

/// The second overflow case: under `kv.overflow`, an auto-sized context for which not even the
/// minimum fits in f16 opens at the minimum and runs a prefill of several chunks and a decode, with
/// part of its cache in system RAM and nothing later refused ([`spilled_run`]'s checks). The
/// weights stay resident: the spill passes its room and host checks, so the fit keeps it instead of
/// retaking with the layers streamed (decode re-reads every streamed weight each token, where a
/// spill costs PCIe in proportion to depth). Goes red when the clamp prefers the streamed footprint
/// to a spill that passes. On a unified-memory device it is refused when the session opens, as it
/// is without `kv.overflow`.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn overflow_spills_the_minimum_when_nothing_fits() {
    let Some(path) = qwen3_06b() else {
        eprintln!("skip: Qwen3-0.6B is not in the HF cache");
        return;
    };
    let Some(reader) = reader() else {
        return;
    };
    let unified = reader.capabilities().unified_memory;
    let room = half_minimum_room(&path, reader, |limit| default_spill_cfg(limit, None));
    let run = || -> Result<(), String> {
        let limit = settled_use(reader) + room * MIB;
        let model =
            SeamModel::load_with(&path, None, default_spill_cfg(limit, None)).expect("model load");
        if unified {
            let err = match model.vulkan_session_default() {
                Ok(s) => return Err(format!("opened {} on unified memory", s.max_ctx)),
                Err(e) => e.to_string(),
            };
            eprintln!(
                "unified memory, {room} MiB of room: {}",
                err.lines().next().unwrap_or("")
            );
            return ensure(
                err.contains("no usable KV cache fits")
                    && err.contains("--ctx N / INFR_CTX=N")
                    && err.contains("INFR_KV_TYPE_K=q8_0")
                    && err.contains("INFR_DEV=cpu")
                    && err.contains("INFR_KV_OVERFLOW"),
                || format!("not the refusal naming the ways out: {err}"),
            );
        }
        let ran = spilled_run(&model, |m| m.vulkan_session_default())
            .map_err(|e| format!("{room} MiB of room: {e}"))?;
        ensure(ran.ctx == MIN_SESSION_CTX, || {
            format!("{room} MiB of room: served {}, not the minimum", ran.ctx)
        })?;
        ensure(
            ran.counts.host_bytes > 0 && ran.counts.vram_bytes > 0,
            || format!("{room} MiB of room: not a partial spill: {:?}", ran.counts),
        )?;
        ensure(!ran.streamed, || {
            format!("{room} MiB of room: the weights streamed")
        })
    };
    retry_if_moved(format!("the minimum at {room} MiB"), run).unwrap_or_else(|e| panic!("{e}"));
}

/// `Ok` when a run's last prompt logits and decoded tokens (`got`) are the reference's
/// (`want`) bit for bit, else a [`wrong`] result naming how many differ.
fn same_result(name: &str, got: (&[f32], &[u32]), want: (&[f32], &[u32])) -> Result<(), String> {
    if got.1 != want.1 {
        return Err(wrong(format!(
            "{name}: decoded {:?}, resident {:?}",
            got.1, want.1
        )));
    }
    let differ = got
        .0
        .iter()
        .zip(want.0)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    if got.0.len() != want.0.len() || differ > 0 {
        return Err(wrong(format!(
            "{name}: {differ} of {} logits differ from the resident run's",
            want.0.len()
        )));
    }
    Ok(())
}

/// A wrong result fails on its first run even when the device's memory moved across it, where
/// a failure to open is run once more: a planted logits mismatch, through the comparison the
/// logits test makes, against readings that move by far more than [`IN_USE_MOVED`].
#[test]
fn a_wrong_result_is_never_run_again() {
    let moving = || {
        let mut r = 0u64;
        move || {
            r += 64 * MIB;
            r
        }
    };
    let want = (vec![1.0f32, 2.0, 3.0], vec![7u32, 8]);
    let planted = (vec![1.0f32, 2.0, 3.5], vec![7u32, 8]);
    let mut runs = 0;
    let got = retry_if_moved_with(moving(), "planted", || {
        runs += 1;
        same_result("planted", (&planted.0, &planted.1), (&want.0, &want.1))
    });
    assert_eq!(runs, 1, "a logits mismatch was run again: {got:?}");
    assert!(got.is_err_and(|e| e.contains("1 of 3 logits differ")));
    let mut runs = 0;
    let got = retry_if_moved_with(moving(), "planted", || {
        runs += 1;
        same_result("planted", (&want.0, &[7, 9]), (&want.0, &want.1))
    });
    assert_eq!(runs, 1, "a token mismatch was run again: {got:?}");
    let mut runs = 0;
    let _ = retry_if_moved_with(moving(), "open", || -> Result<(), String> {
        runs += 1;
        Err("the session did not open".to_string())
    });
    assert_eq!(
        runs, 2,
        "a failure to open while memory moved runs once more"
    );
    let mut runs = 0;
    let _ = retry_if_moved_with(
        || 0,
        "open",
        || -> Result<(), String> {
            runs += 1;
            Err("the session did not open".to_string())
        },
    );
    assert_eq!(
        runs, 1,
        "a failure on a device that did not move is not run again"
    );
}

/// A change to a test's configuration.
type ConfigEdit = Box<dyn Fn(&mut EngineConfig)>;

/// Qwen3-0.6B's trained window under `cfg`'s device, generated straight through the runner for
/// the spill prompt with EOS ignored: the last prompt token's logits, the greedy tokens decoded
/// after it, and where the backend placed the cache.
fn spill_logits(
    path: &std::path::Path,
    cfg: Arc<EngineConfig>,
) -> Result<(Vec<f32>, Vec<u32>, infr_core::budget::SpillCounts), String> {
    let model = SeamModel::load_with(path, None, cfg).expect("model load");
    let ctx = model.cfg.n_ctx_train;
    let prompt = model
        .encode(&long_prompt(SPILL_PROMPT_WORDS))
        .expect("encode");
    let vk = open_backend(None, model.ecfg.clone()).expect("backend");
    let _scope = crate::seam::enter_backend_scope(&vk);
    let bind = crate::seam::vulkan_moe_binder(&vk, &model.gguf, &model.cfg, &model.ecfg, true, ctx)
        .map_err(|e| format!("placement: {e}"))?;
    let (mut logits, mut ids, mut state) = (Vec::new(), Vec::new(), None);
    crate::seam::generate_dense_backend(
        &vk,
        &*bind,
        &model.gguf,
        &model.cfg,
        &model.ecfg,
        model.embd(),
        model.per_layer_embd(),
        &prompt,
        SPILL_DECODE,
        |id| ids.push(id),
        &mut state,
        ctx,
        crate::seam::ForwardJob {
            logits_out: Some(&mut logits),
            ..Default::default()
        },
    )
    .map_err(|e| format!("the run failed: {e}"))?;
    let counts = vk.kv_spill_counts();
    eprintln!("decoded {ids:?}; {counts:?}");
    Ok((logits, ids, counts))
}

/// A spilled cache gives the logits a cache wholly in device memory gives: Qwen3-0.6B's trained
/// window, the spill prompt prefilled in several chunks and a few tokens decoded, the last prompt
/// token's logits and the decoded tokens compared bit for bit against the same run with the cache
/// resident. The spilled layers read every row of the prompt from system RAM. Spilled once by
/// `kv.overflow_vram_mib` capping the cache's device memory at half of it, on a device with room
/// for all of it, and once by the room itself ([`SPILL_ROOM`]), through the placement and reserve
/// the spill tests check. Not on a unified-memory device, where nothing spills.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn spilled_kv_gives_the_logits_of_a_resident_one() {
    let Some(path) = qwen3_06b() else {
        eprintln!("skip: Qwen3-0.6B is not in the HF cache");
        return;
    };
    let Some(reader) = reader() else {
        return;
    };
    if reader.capabilities().unified_memory {
        eprintln!("skip: nothing spills on a unified-memory device");
        return;
    }
    let trained = SeamModel::load_with(&path, None, limited_cfg(u64::MAX, None))
        .expect("model load")
        .cfg
        .n_ctx_train;
    // Every leg: the trained window set explicitly (so no leg clamps it), the chunk pinned,
    // EOS ignored, and f16 set on both sides (so no leg's placement may pick q8_0).
    let leg_cfg = |limit: u64, edit: &dyn Fn(&mut EngineConfig)| {
        limited_cfg_with(limit, Some(trained), |c| {
            c.device.ubatch = Some(SPILL_UBATCH);
            c.device.ubatch_specified = true;
            c.sampling.ignore_eos = true;
            c.kv.type_k = Some(DType::F16);
            c.kv.type_k_specified = true;
            c.kv.type_v = Some(DType::F16);
            c.kv.type_v_specified = true;
            edit(c);
        })
    };
    let leg = |limit: u64, edit: &dyn Fn(&mut EngineConfig)| {
        let cfg = leg_cfg(limit, edit);
        settled_use(reader);
        spill_logits(&path, cfg)
    };
    // Both spilled legs compare with the resident run, which must hold the whole trained
    // window beside the weights: priced by the fit the session opens with, on the device
    // unlimited. The second runs at a limit of the memory in use plus the room itself, which
    // the device must have free for the limit to cap it (`device_holds`).
    let fits = {
        let probe =
            SeamModel::load_with(&path, None, leg_cfg(u64::MAX, &|_| {})).expect("model load");
        let vk = open_backend(None, probe.ecfg.clone()).expect("backend");
        let _scope = crate::seam::enter_backend_scope(&vk);
        probe.kv_fit_ctx(&vk).expect("an attention model")
    };
    if fits < trained {
        eprintln!(
            "skip: {} holds {fits} tokens of f16 cache beside the weights, short of the \
             trained {trained} the resident run keeps",
            reader.capabilities().name
        );
        return;
    }
    if let Err(why) = device_holds(reader, SPILL_ROOM) {
        eprintln!("skip: {why}");
        return;
    }
    let (want_logits, want_ids, resident) =
        leg(u64::MAX, &|_| {}).unwrap_or_else(|e| panic!("the resident run: {e}"));
    assert_eq!(
        resident.host_bufs, 0,
        "the resident run spilled to host: {resident:?}"
    );
    assert_eq!(
        resident.host_bytes, 0,
        "the resident run spilled to host: {resident:?}"
    );
    assert_eq!(
        want_ids.len(),
        SPILL_DECODE,
        "the resident run decoded {want_ids:?}"
    );
    let model = SeamModel::load_with(&path, None, limited_cfg(u64::MAX, None)).expect("load");
    let cache = kv_bytes_estimate_fmt(
        &model.cfg,
        trained,
        false,
        SPILL_UBATCH,
        KvAlign::NONE,
        DType::F16,
        DType::F16,
    );
    let half_mib = cache / 2 / MIB;
    let legs: [(&str, u64, ConfigEdit); 2] = [
        (
            "capped at half the cache",
            u64::MAX,
            Box::new(move |c: &mut EngineConfig| {
                c.kv.overflow = true;
                c.kv.overflow_vram_mib = Some(half_mib);
            }),
        ),
        (
            "spilled by the room",
            0,
            Box::new(|c: &mut EngineConfig| c.kv.overflow = true),
        ),
    ];
    for (name, limit, edit) in legs {
        let run = || -> Result<(), String> {
            let limit = if limit == 0 {
                settled_use(reader) + SPILL_ROOM
            } else {
                limit
            };
            let (logits, ids, counts) = leg(limit, &*edit)?;
            ensure(counts.host_bytes > 0 && counts.vram_bytes > 0, || {
                format!("{name}: not a partial spill: {counts:?}")
            })?;
            same_result(name, (&logits, &ids), (&want_logits, &want_ids))
        };
        retry_if_moved(name, run).unwrap_or_else(|e| panic!("{e}"));
    }
}

/// What `kv.overflow` cannot serve is refused before a weight is uploaded, with the sizes: an
/// explicit window on a device whose room, with the whole cache spilled, still leaves the
/// streamed weights less than the streaming floor (Qwen3-0.6B at 500 MiB of room). On a
/// unified-memory device, where nothing spills, the refusal is the one without the flag.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn overflow_refuses_what_cannot_stream_before_the_load() {
    let Some(path) = qwen3_06b() else {
        eprintln!("skip: Qwen3-0.6B is not in the HF cache");
        return;
    };
    let Some(reader) = reader() else {
        return;
    };
    let unified = reader.capabilities().unified_memory;
    let want = 4096;
    let run = || -> Result<(), String> {
        let limit = settled_use(reader) + 500 * MIB;
        let model = SeamModel::load_with(&path, None, overflow_cfg(limit, Some(want), None))
            .expect("model load");
        let err = match model.vulkan_session(want) {
            Err(e) => e.to_string(),
            Ok(mut sess) => {
                // The room plus what the backend holds that nothing uses, on both sides: the
                // refusal releases that before it refuses, which a bare room reads as taken.
                let room = |be: &infr_vulkan::VulkanBackend| be.alloc_room() + be.vram().held;
                let before = room(&sess.be);
                let err = match model.generate_vulkan_session(&mut sess, "Hi", 1, None, |_| {}) {
                    Ok(_) => return Err(format!("{want} ran at 500 MiB of room")),
                    Err(e) => e.to_string(),
                };
                let after = room(&sess.be);
                ensure(after + SETTLE_SLACK >= before, || {
                    format!("the refusal came after {} bytes were taken", before - after)
                })?;
                err
            }
        };
        eprintln!("{err}");
        let wording = if unified {
            format!("context {want} cannot be served on this device")
        } else {
            "even with its whole KV cache".to_string()
        };
        ensure(
            err.contains(&wording) && (err.contains(" GB") || err.contains(" GiB")),
            || format!("not the refusal with the sizes: {err}"),
        )
    };
    retry_if_moved("the window that cannot stream", run).unwrap_or_else(|e| panic!("{e}"));
}

/// The room above what is in use, in bytes, at which a backend holds what `need` prices, read
/// off one limited backend: the probe's room plus `need` less the room the backend reports.
/// The probe loads `path` under `kv.overflow` with the chunk pinned and `want` tokens (and
/// `kv` as the cache format, when given); `need` is handed the model, the backend, the weights
/// at the least the arena commits for them and the upload staging past the reserve
/// (`resident_load_held`). The
/// probe's room is held to what the device has free, since a limit past it caps nothing and the
/// backend would hold less than the room the sum assumes.
fn room_for_need(
    path: &std::path::Path,
    reader: &infr_vulkan::VulkanBackend,
    want: usize,
    kv: Option<DType>,
    need: impl FnOnce(&SeamModel, &infr_vulkan::VulkanBackend, u64, u64) -> u64,
) -> u64 {
    const PROBE_ROOM: u64 = 2048 * MIB;
    let used = settled_use(reader);
    let probe_room = PROBE_ROOM.min(reader.driver_vram().available);
    let limit = used + probe_room;
    let model =
        SeamModel::load_with(path, None, overflow_cfg(limit, Some(want), kv)).expect("model load");
    let vk = open_backend(None, model.ecfg.clone()).expect("backend");
    let pins = Arc::new(
        crate::seam::PlacementPins::for_model(
            &vk.capabilities(),
            &model.cfg,
            crate::seam::moe_experts_run_int8(&vk),
        )
        .with_decode_logits_of(&vk)
        .with_act_arena(vk.act_arena())
        .with_score_tile(vk.attn_score_tile()),
    );
    let _scope = crate::seam::PlacementScope::enter(pins);
    let (held, staging) =
        crate::seam::resident_load_held(&vk, &model.gguf, &model.cfg, &model.ecfg);
    let need = need(&model, &vk, held, staging);
    (probe_room + need).saturating_sub(vk.alloc_room())
}

/// The room above what is in use, in bytes, at which a backend holds the loaded weights, the
/// spill reserve at `want` tokens, the second slot's logits row and one and a half f16 caches
/// of `want` tokens: one cache fits whole beside the weights, with about half a cache to
/// spare, and two do not. Priced as placement prices it after the load, so without the upload
/// staging, which the load frees before the caches are placed. See [`room_for_need`].
fn two_slot_spill_room(
    path: &std::path::Path,
    reader: &infr_vulkan::VulkanBackend,
    want: usize,
) -> u64 {
    room_for_need(
        path,
        reader,
        want,
        Some(DType::F16),
        |model, vk, weights, _staging| {
            let reserve = kv_spill_reserve(
                &model.cfg,
                &model.ecfg,
                want,
                SPILL_UBATCH,
                false,
                infr_core::backend::DeviceMemory::post_kv_reserve(vk),
            );
            let cache = kv_bytes_estimate_fmt(
                &model.cfg,
                want,
                false,
                SPILL_UBATCH,
                KvAlign::of(vk),
                DType::F16,
                DType::F16,
            );
            let caches = cache + cache / 2;
            weights + reserve + extra_slot_logits_rows(&model.cfg, 2) + caches
        },
    )
}

/// Two serve slots on one backend under `kv.overflow`, with an f16 window per slot that one
/// cache holds beside the weights and two do not (the room is [`two_slot_spill_room`]; the
/// test skips where the device does not have that much free). The engine opens with at least a
/// whole cache's buffers in device memory (the first slot's, which the ladder serves whole and
/// allocates first, with no reserve; the backend's tally does not say which slot a buffer
/// belongs to), the second slot's fork spills past the one spill reserve the backend holds,
/// the room left after both is at least that reserve, and both slots then run the spill prompt
/// at once, taking turns on the GPU. One reserve serves every slot because the slots take
/// turns step by step (`sampling::StepGate`), and a step's activations are released with it.
/// The room is derived, not a fixed constant, and the premise is read off the placement itself.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn overflow_spills_a_second_slot_past_the_reserve() {
    let Some(path) = qwen3_06b() else {
        eprintln!("skip: Qwen3-0.6B is not in the HF cache");
        return;
    };
    let Some(reader) = reader() else {
        return;
    };
    if reader.capabilities().unified_memory {
        eprintln!("skip: nothing spills on a unified-memory device");
        return;
    }
    let want = 4096;
    let room = two_slot_spill_room(&path, reader, want);
    if let Err(why) = device_holds(reader, room) {
        eprintln!("skip: {why}");
        return;
    }
    let run = || -> Result<(), String> {
        let limit = settled_use(reader) + room;
        let two_slot_cfg = overflow_cfg(limit, Some(want), Some(DType::F16));
        let model = SeamModel::load_with(&path, None, two_slot_cfg).expect("model load");
        let cfg = model.cfg.clone();
        let ecfg = model.ecfg.clone();
        let engine =
            crate::parallel::ParallelSeam::new(model, 2, Some(SizeSpec::Bytes(want as u64)))
                .map_err(|e| format!("the two-slot engine did not open: {e}"))?;
        let be = engine.backend();
        let placed = be.kv_spill_counts();
        let _scope = crate::seam::PlacementScope::enter(engine.pins().clone());
        let reserve = kv_spill_reserve(
            &cfg,
            &ecfg,
            want,
            SPILL_UBATCH,
            false,
            infr_core::backend::DeviceMemory::post_kv_reserve(be),
        );
        let left = be.alloc_room();
        eprintln!("two slots of {want}: {placed:?}; {left} left, reserve {reserve}, room {room}");
        ensure(placed.host_bytes > 0, || {
            format!("nothing spilled: {placed:?}")
        })?;
        // The forks' spill is announced at startup (slot 0's own is reported by the backend
        // before them), naming the PCIe cost and the way to refuse instead.
        let note = engine.fork_spill_note();
        ensure(
            note.is_some_and(|n| n.contains("PCIe") && n.contains("INFR_KV_OVERFLOW=0")),
            || format!("the forks spilled and said nothing: {note:?}"),
        )?;
        ensure(placed.vram_bufs >= 2 * cfg.n_layer as u64, || {
            format!("less than a whole cache in device memory: {placed:?}")
        })?;
        ensure(left + RESIDUAL_SLACK * placed.vram_bufs >= reserve, || {
            format!("the slots left {left} bytes free, short of the reserve {reserve}")
        })?;
        let greedy = crate::sampling::RequestSampling {
            temp: Some(0.0),
            ..Default::default()
        };
        let prompt = long_prompt(SPILL_PROMPT_WORDS);
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    let req = engine.request_ctx(greedy.clone());
                    let (engine, prompt) = (&engine, &prompt);
                    s.spawn(move || engine.generate(prompt, SPILL_DECODE, None, &req, |_| {}))
                })
                .collect();
            handles.into_iter().try_for_each(|h| {
                let stats = h
                    .join()
                    .expect("sequence thread")
                    .map_err(|e| format!("a slot's run failed: {e}"))?;
                ensure(stats.n_gen > 0, || "a slot decoded nothing".to_string())
            })
        })
    };
    retry_if_moved("two slots", run).unwrap_or_else(|e| panic!("{e}"));
}

/// How far below the room where placement's spill rung keeps the weights resident the
/// streamed-spill test runs. Measured on the RX 7900 XTX on 2026-11-25 with Qwen3-1.7B: the
/// rung took the weights resident from about 1940 MiB of room, and the arenas held their floor
/// with the whole cache spilled down to about 1810.
const STREAM_SPILL_BELOW_RESIDENT: u64 = 64 * MIB;

/// The room above what is in use, in MiB, at which placement's spill rung would keep the model
/// at `path` resident with `want` tokens spilled, priced as the rung prices it: the weights at
/// the least the arena commits for them and the upload staging past the reserve
/// (`resident_load_held`), and the spill reserve at the spilled chunk. Read off one limited
/// backend: what its room holds less
/// what the rung needs. The probe's room is held to what the device has free, since a limit
/// past it caps nothing and the backend would hold less than the room the sum assumes.
fn spill_resident_room(
    path: &std::path::Path,
    reader: &infr_vulkan::VulkanBackend,
    want: usize,
) -> u64 {
    room_for_need(path, reader, want, None, |model, vk, held, staging| {
        let ubatch = crate::seam::spill_ubatch(&model.ecfg);
        held + staging
            + kv_spill_reserve(
                &model.cfg,
                &model.ecfg,
                want,
                ubatch,
                false,
                infr_core::backend::DeviceMemory::post_kv_reserve(vk),
            )
    }) / MIB
}

/// A model whose weights do not fit the device even without its cache streams them, with the
/// whole cache in system RAM, when the cache would leave the streaming arenas less than their
/// floor: Qwen3-1.7B under `kv.overflow`, its trained window set explicitly, the spill prompt
/// and a short decode, at [`STREAM_SPILL_BELOW_RESIDENT`] below the room where the weights
/// would stay resident ([`spill_resident_room`]). Skips, saying so, where that room leaves the
/// arenas short of their floor too (no streamed spill exists between the two on that device),
/// and where the device does not have that room free ([`device_holds`]). Not on a
/// unified-memory device, where nothing spills.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn overflow_streams_weights_beside_a_wholly_spilled_cache() {
    let Some(path) = crate::test_hub_gguf("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_K_M.gguf")
    else {
        eprintln!("skip: Qwen3-1.7B is not in the HF cache");
        return;
    };
    let Some(reader) = reader() else {
        return;
    };
    if reader.capabilities().unified_memory {
        eprintln!("skip: nothing spills on a unified-memory device");
        return;
    }
    let want = SeamModel::load_with(&path, None, overflow_cfg(u64::MAX, None, None))
        .expect("model load")
        .cfg
        .n_ctx_train;
    let resident = spill_resident_room(&path, reader, want);
    let room = resident * MIB - STREAM_SPILL_BELOW_RESIDENT;
    eprintln!(
        "weights resident from {resident} MiB of room; running at {} MiB",
        room / MIB
    );
    if let Err(why) = device_holds(reader, room) {
        eprintln!("skip: {why}");
        return;
    }
    let run = || -> Result<bool, String> {
        let limit = settled_use(reader) + room;
        let model = SeamModel::load_with(&path, None, overflow_cfg(limit, Some(want), None))
            .expect("model load");
        let ran = match spilled_run(&model, |m| m.vulkan_session(want)) {
            Err(e) if e.contains("below the streaming floor") => {
                eprintln!("skip: no streamed spill below the resident room here: {e}");
                return Ok(false);
            }
            ran => ran?,
        };
        ensure(ran.ctx == want, || {
            format!("asked {want}, served {}", ran.ctx)
        })?;
        ensure(ran.streamed, || "the weights did not stream".to_string())?;
        ensure(
            ran.counts.host_bytes > 0 && ran.counts.vram_bytes == 0,
            || format!("not a whole spill: {:?}", ran.counts),
        )?;
        Ok(true)
    };
    retry_if_moved("the streamed spill", run).unwrap_or_else(|e| panic!("{e}"));
}

/// The line the child prints when it ran the whole check, which the parent requires.
const SPILL_BESIDE_TIER_RAN: &str = "spill beside tier: the child ran the check";

/// The prefix of the line the child prints, with the reason, when it skipped.
const SPILL_BESIDE_TIER_SKIP: &str = "spill beside tier: the child skipped: ";

/// The memory limit of the child's cgroup: what makes the host's spare memory small enough for
/// a spilled Qwen3-1.7B window to need most of it, on a machine with far more free.
const SPILL_BESIDE_TIER_HOST: u64 = 8 << 30;

/// How much of what the host can spare the child leaves to the weights' host tier beside the
/// spill: the automatic arena it should build, above `infr_core::hostmem`'s worth-building
/// floor, and the drift in host memory between the child's reading and placement's it absorbs
/// (half of a drop in available memory comes off the spare).
const SPILL_BESIDE_TIER_ARENA: u64 = 512 * MIB;

/// A session whose weights stream with the whole cache in system RAM (`kv.overflow`) prices the
/// spill before the weights' automatic host tier, so a spill that fits what the host can spare
/// loads beside an arena sized from what it leaves. Qwen3-1.7B,
/// as [`overflow_streams_weights_beside_a_wholly_spilled_cache`] runs it, at the window whose
/// spill leaves [`SPILL_BESIDE_TIER_ARENA`] of the spare, where sizing the arena first takes the
/// spill's room and refuses the load. The host's memory is made small by running the test
/// again in a child process under a cgroup limit (`systemd-run --user --scope`,
/// [`SPILL_BESIDE_TIER_HOST`]); skips, saying so, where that cannot start, where the limit does
/// not reach the host-memory probe, or where the device does not have the room the window runs
/// at free ([`device_holds`]). Not on a unified-memory device, where nothing spills. The
/// parent passes only when the child says it ran the check ([`SPILL_BESIDE_TIER_RAN`]), and
/// reports a child's skip as a skip.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_streamed_spill_is_priced_before_an_automatic_host_tier() {
    const NAME: &str = "seam::model::max_vram_tests::spill::\
                        a_streamed_spill_is_priced_before_an_automatic_host_tier";
    let Some(path) = crate::test_hub_gguf("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_K_M.gguf")
    else {
        eprintln!("skip: Qwen3-1.7B is not in the HF cache");
        return;
    };
    // Set in the child process this test runs itself in, under a host memory limit.
    if std::env::var_os("INFR_TEST_SPILL_BESIDE_TIER_CHILD").is_none() {
        let exe = std::env::current_exe().expect("the test binary");
        let limit = format!("MemoryMax={SPILL_BESIDE_TIER_HOST}");
        let out = std::process::Command::new("systemd-run")
            .args(["--user", "--scope", "--quiet", "-p", &limit, "--"])
            .arg(exe)
            .args([NAME, "--exact", "--include-ignored", "--nocapture"])
            .args(["--test-threads", "1"])
            .env("INFR_TEST_SPILL_BESIDE_TIER_CHILD", "1")
            .stdin(std::process::Stdio::null())
            .output();
        let out = match out {
            Ok(out) => out,
            Err(e) => {
                eprintln!("skip: systemd-run did not start ({e}), so no host limit");
                return;
            }
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        eprintln!("child stdout:\n{stdout}\nchild stderr:\n{stderr}");
        assert!(
            !stdout.contains("running 0 tests"),
            "the child's filter {NAME} matched no test"
        );
        if let Some(reason) = stderr
            .lines()
            .find_map(|l| l.strip_prefix(SPILL_BESIDE_TIER_SKIP))
        {
            eprintln!("skip: the child under {limit} skipped: {reason}");
            return;
        }
        if stdout.contains("running 1 test") {
            assert!(
                stdout.contains("test result: ok. 1 passed")
                    && stderr.lines().any(|l| l == SPILL_BESIDE_TIER_RAN),
                "the child under {limit} failed, or passed without running the check: {}",
                out.status
            );
            return;
        }
        eprintln!(
            "skip: systemd-run did not start the child under {limit}: {}",
            out.status
        );
        return;
    }
    let skip = |reason: &str| eprintln!("{SPILL_BESIDE_TIER_SKIP}{reason}");
    let Some(reader) = reader() else {
        skip("no Vulkan backend opened on the test environment's device");
        return;
    };
    if reader.capabilities().unified_memory {
        skip("nothing spills on a unified-memory device");
        return;
    }
    // `MemoryMax` is ignored where the user's systemd does not delegate the memory
    // controller; the probe then reads the whole host, and nothing here would mean anything.
    match infr_plat::mem::available() {
        Some(a)
            if a.source == infr_plat::mem::Source::LinuxCgroupClamped
                && a.bytes <= SPILL_BESIDE_TIER_HOST => {}
        other => {
            skip(&format!(
                "the cgroup limit did not reach the host-memory probe ({other:?}); is the \
                 memory controller delegated to the user's systemd?"
            ));
            return;
        }
    }
    let probe =
        SeamModel::load_with(&path, None, overflow_cfg(u64::MAX, None, None)).expect("model load");
    let trained = probe.cfg.n_ctx_train;
    let align = KvAlign::of(reader);
    let (k, v) = (DType::F16, DType::F16);
    let ring = crate::seam::placement_ring(&probe.cfg, &probe.ecfg, k, v);
    // The whole cache in system RAM, as placement prices a streamed spill.
    let host_part = |ctx: usize| {
        kv_spill_split(
            &probe.cfg,
            ctx,
            ring,
            SPILL_UBATCH,
            align,
            k,
            v,
            1,
            0,
            0,
            None,
        )
        .host
    };
    // The streamed weights, near enough to say whether an arena sized before the spill takes
    // its room: every layer tensor.
    let streamable: u64 = infr_core::WeightSource::tensors(&probe.gguf)
        .iter()
        .filter(|t| t.name.starts_with("blk."))
        .map(|t| t.nbytes as u64)
        .sum();
    let available = infr_core::hostmem::available_bytes().expect("a host-memory probe");
    let spare = infr_core::hostmem::spare_bytes(available, 0);
    let target = spare.saturating_sub(SPILL_BESIDE_TIER_ARENA);
    // The longest window whose spill is at most the target.
    let want = {
        let (mut lo, mut hi) = (MIN_SESSION_CTX, trained);
        assert!(
            host_part(lo) <= target && host_part(hi) > target,
            "{available} bytes available: no window between {lo} and {hi} spills {target}"
        );
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if host_part(mid) <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let spill = host_part(want);
    let old_arena = spare.min(streamable);
    eprintln!(
        "{available} bytes available, {spare} spare; ctx {want} spills {spill}; an arena sized \
         first would take {old_arena} and leave {}",
        infr_core::hostmem::spare_bytes(available, old_arena)
    );
    assert!(
        infr_core::hostmem::spare_bytes(available, old_arena) < spill,
        "this window would load with the arena sized first: it tests nothing"
    );
    drop(probe);
    let resident = spill_resident_room(&path, reader, want);
    let room = resident * MIB - STREAM_SPILL_BELOW_RESIDENT;
    if let Err(why) = device_holds(reader, room) {
        skip(&why);
        return;
    }
    let run = || -> Result<(), String> {
        let limit = settled_use(reader) + room;
        let mut cfg = overflow_cfg(limit, Some(want), None);
        // This case is the whole cache in system RAM, as the test above says. The room a
        // small-heap device's reserves leave can now hold a buffer or two, so pin the
        // diagnostic cap at 0 (`kv.overflow_vram_mib`) and keep the cache off the device.
        std::sync::Arc::get_mut(&mut cfg)
            .expect("a fresh config")
            .kv
            .overflow_vram_mib = Some(0);
        let model = SeamModel::load_with(&path, None, cfg).expect("model load");
        let ran = spilled_run(&model, |m| m.vulkan_session(want))?;
        ensure(ran.ctx == want, || {
            format!("asked {want}, served {}", ran.ctx)
        })?;
        ensure(ran.streamed, || "the weights did not stream".to_string())?;
        ensure(
            ran.counts.vram_bytes == 0 && ran.counts.host_bytes == spill,
            || {
                format!(
                    "placement priced {spill} bytes in system RAM: {:?}",
                    ran.counts
                )
            },
        )
    };
    retry_if_moved("the spill beside the host tier", run).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("{SPILL_BESIDE_TIER_RAN}");
}
