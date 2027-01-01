//! The paged MoE lowering: one `Op::MoeFfn` whose expert banks the pager streams.

use super::*;
use crate::recorder::{ActBias, DownBias, GateUp, Q8Out};
use infr_core::precision::Rounds;

mod kq_fma;

/// Get-or-alloc a pooled buffer with an explicit `usage` (unlike [`pooled`], which is always
/// `Activations`) — the paged MoE router-ids scratch needs `Staging` (host-visible, so the
/// small-m split path's readback is a plain mapped memcpy with no extra submit).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn pooled_usage(
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    tag: &'static str,
    bytes: usize,
    usage: BufferUsage,
) -> Result<ScratchKey> {
    pool.fallback_usage(be_, tag, bytes, usage)
}

/// Execute ONE paged `Op::MoeFfn`, recording INLINE into the ambient segment wherever residency
/// allows — the host-orchestration rework that removed the old per-layer
/// submit→readback→touch/upload→submit cadence (~4 full-pipeline syncs per layer per ubatch
/// chunk; INFR_PROF_OPS measured the GPU ~89% idle on Scout pp512 under it). Three paths:
///
///   - BATCHED chunks (`rows·n_used >= 3·n_expert`): the router readback is dropped entirely —
///     routing that wide touches every expert of the layer with overwhelming probability
///     (P(expert unrouted) < 1e-8 at the 3x bound), so all `n_expert` are staged up front and
///     the GPU-side bucket count/scan/scatter pipeline needs no host decision at all. The
///     per-expert path records the whole chunk into one submission; misses ride recorded
///     ring→arena copies whose only backpressure is the fenced ring-half rotation (`rotate_stream`
///     — CPU staging overlaps GPU execution instead of serializing with it). On a device whose
///     staging ring landed in device-local host-visible memory (ReBAR/UMA), a `touch_all` layer
///     that fits one ring half takes the whole-layer A/B path instead (`stage_whole_layer`): its
///     banks are written directly into alternating halves and read by the non-LUT expert kernels
///     via contiguous BDA addressing, skipping the per-expert ring copies and LUT windows; a layer
///     that does not fit one half, or a non-ReBAR ring, keeps the per-expert ring/LUT path.
///   - Small-m (decode) layers whose full expert set is resident: `touch_all_hits` (recency
///     upkeep — one group touch per role, O(1), no residency/LUT mutation) + a frozen LUT window,
///     recorded inline — zero host syncs. The residency check is O(1) per role too
///     (`MoePagerSession::all_resident`).
///   - Small-m layers with any absent expert: the ONE remaining blocking sync (`sync_stream`) to
///     read the router's ids — a mapped memcpy, the ids buffer is `Staging` — then routed-only
///     staging into the fresh ambient segment (which stays open for the next layer). Where every
///     role's pool can hold every expert of the model, such a layer also asks the session's
///     background reader for its experts no token routed to (`MoePagerSession::request_fills`),
///     and admits what the reader has ready into free slots just before its sync, until every
///     layer is wholly resident and takes the arm above.
///
/// Every path runs layer-LOCAL expert ids; the per-expert paths read them against a frozen
/// per-(layer, role) LUT window in the session's tape (`lut[window + local_id]` — see
/// `MoePagerSession::lut_window`), never the live pool LUT, which later layers' staging keeps
/// mutating while earlier recorded work is still in flight. The whole-layer A/B path needs no LUT
/// at all — its non-LUT kernels address the expert bank contiguously from the ring half's 64-bit
/// device address. The arena itself is BDA-addressed (`48ad9c1`): the paged dispatches deref it by
/// 64-bit pointer (`native_weight_addr.glsl`) and deliberately never bind it as a descriptor
/// (binding 0 takes a small `lut` filler instead), so the generic buffer hazard tracker
/// (`Recorder::sync`) never sees the read and cannot order it against the ring→arena staging
/// copies on its own. Ordering is instead explicit, mirroring the dense streamer's
/// `arena_stream_barrier` (`36bcbf5`): one WAR `arena_stream_barrier()` before this op's staging
/// begins (orders every prior arena read — this layer's or an earlier one's — before any copy that
/// may overwrite a slot still being read) and one RAW `arena_stream_barrier()` after all of this
/// op's staging completes and before the first dispatch that reads the arena (`matmul_mmq_experts_paged`
/// batched / `linear_native_id_multi_paged` small-m). A rotation's `seed_barrier` additionally
/// covers the cross-segment case (a miss that spills into a fresh ring half); the two
/// `arena_stream_barrier` calls here cover the within-segment case a rotation never reaches. The
/// whole-layer A/B path writes a ring half only after the recording that last read it completed
/// and reads it only through dispatches recorded after the host write (the rotation also opens
/// its fresh segment with `seed_barrier`), so it needs no arena barrier of its own.
///
/// Only reached from `execute_static`'s loop, and only for a `MoeFfn` whose `gate_exps` buffer is
/// registered in the backend's `MoePagerSession` (see `pager.rs`'s module doc for why that check —
/// not a graph-level flag — is the paging signal). Mirrors the resident arms' math exactly
/// (batched bucket-scatter mmq pipeline / small-m id-GEMV path), including the fused gate_up
/// shape: a fused `ffn_gate_up_exps` bank (gemma-4 MoE / DiffusionGemma) is registered under
/// `Role::Gate` with a double-width ([ne, 2*nff]) slot, so its GEMV/GEMM reads the same
/// arena+window hop with `out_f = 2*nff` and the activation splits gate|up per row exactly like
/// the resident fused arms. `rows`/`n_used` are general (not hardcoded to llama4's rows=1/
/// n_used=1).
#[expect(
    clippy::too_many_arguments,
    reason = "`execute_static`'s state, borrowed field by field: the pool, recorder and stream mutably"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn execute_paged_moe<'a>(
    be_: &'a VulkanBackend,
    graph: &Graph,
    op: &Op,
    scratch: &[Option<Box<dyn Buffer>>],
    bindings: &Bindings,
    pool: &mut ScratchPool,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
    moe_add: Option<FusedMoeAdd>,
    handoff: Option<&HandoffAttempt>,
    op_idx: usize,
) -> Result<()> {
    let Op::MoeFfn {
        x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale,
        down_scale,
        fused_gate_up,
        ungated,
        router_ne,
        dst,
        ne,
        n_expert,
        n_used,
        n_ff_exp,
        scale,
        act,
        gating,
        norm_w,
        weight_before,
        exp_probs_b,
        n_expert_groups,
        n_expert_groups_used,
        swiglu_clamp,
        expert_ids,
        router_b,
        gate_exps_b,
        up_exps_b,
        down_exps_b,
        ..
    } = op
    else {
        unreachable!("execute_paged_moe only ever called for an Op::MoeFfn");
    };
    if *ungated && *fused_gate_up {
        return Err(be(
            "vulkan adapter: paged MoeFfn ungated is incompatible with fused_gate_up",
        ));
    }
    let gating_u32 = match gating {
        infr_core::graph::MoeGating::Softmax => 0u32,
        infr_core::graph::MoeGating::Sigmoid => 1u32,
        infr_core::graph::MoeGating::SqrtSoftplus => 2u32,
        infr_core::graph::MoeGating::SoftmaxWeight => 3u32,
    };
    let (ne, n_expert, n_used, nff) = (
        *ne as usize,
        *n_expert as usize,
        *n_used as usize,
        *n_ff_exp as usize,
    );
    let r_ne = if *router_ne == 0 {
        ne
    } else {
        *router_ne as usize
    };
    if graph.desc(*router).numel() != r_ne * n_expert {
        return Err(be(format!(
            "vulkan adapter: paged MoeFfn router numel {} != router_ne {r_ne} * n_expert {n_expert}",
            graph.desc(*router).numel()
        )));
    }
    // Fused gate_up: the expert slice (and thus the GEMV/GEMM output width) is [ne, 2*nff] —
    // mirrors the resident arms' `gu_width`, which sizes the arm functions' pooled scratch
    // (`stride` is unused by the paged kernels themselves, the LUT bakes the base).
    let gu_width = if *fused_gate_up { 2 * nff } else { nff };
    let primary_gate_exps = if *ungated { *up_exps } else { *gate_exps };
    let (gdt, udt, ddt) = (
        graph.desc(primary_gate_exps).dtype,
        graph.desc(*up_exps).dtype,
        graph.desc(*down_exps).dtype,
    );
    let rows = graph.desc(*x).numel() / ne;
    if graph.desc(*router_x).numel() < rows * r_ne {
        return Err(be(format!(
            "vulkan adapter: paged MoeFfn router_x holds {} elements, short of {} (rows={rows}, router_ne={r_ne})",
            graph.desc(*router_x).numel(),
            rows * r_ne
        )));
    }
    let n_slots = rows * n_used;
    // Never an alias: `execute_static` takes this path only for a `MoeFfn` whose gate bank is
    // still registered, and a promoted layer is unregistered after its aliases go in.
    let r = |id: TensorId| resolve(scratch, bindings, None, id);

    // Placeholder bias binding when exp_probs_b is absent (the shader ignores it when has_bias==0).
    let bias_buf: &dyn Buffer = if let Some(epb) = exp_probs_b {
        r(*epb)?
    } else {
        be_.unused_binding()?
    };
    let has_bias = exp_probs_b.is_some();
    let bias = |id: &Option<TensorId>| id.map(r).transpose();
    let (router_b, gate_exps_b, up_exps_b, down_exps_b) = (
        bias(router_b)?,
        bias(gate_exps_b)?,
        bias(up_exps_b)?,
        bias(down_exps_b)?,
    );
    // Hash routing (`expert_ids`): the selection arrives pre-gathered, so `moe_topk` copies it in
    // and skips its selection phase (`moe_topk.comp`), matching `lower::moe`.
    let hash_buf: &dyn Buffer = if let Some(hid) = expert_ids {
        r(*hid)?
    } else {
        be_.unused_binding()?
    };
    let hash = expert_ids.is_some();
    if hash && (has_bias || *n_expert_groups > 1) {
        return Err(be(
            "vulkan adapter: paged MoeFfn expert_ids (hash routing) supplies the selection — \
             exp_probs_b and group routing have nothing to select",
        ));
    }
    let swiglu_clamp = moe_fields::check_swiglu_clamp(*swiglu_clamp, *act, "paged MoeFfn")?;
    if swiglu_clamp.is_some()
        && (*ungated
            || matches!(act, Activation::Sigmoid | Activation::ReluSquared)
            || *weight_before)
    {
        return Err(be(
            "vulkan adapter: paged MoeFfn swiglu_clamp needs a gated SiLU/GELU with \
             output-side weighting",
        ));
    }

    // ── Router GEMV + top-k, recorded into the AMBIENT segment (no dedicated submit). `ids` is
    // `Staging` (ReBAR device-local host-visible): the layer's bucket and expert-GEMV kernels
    // read it on the GPU, and the ONE remaining host readback — the split path of
    // `stage_paged_experts` — is then a mapped memcpy after `sync_stream`, no one-shot copy
    // submit and no fresh readback allocation per layer.
    let logits = pooled(pool, be_, "moe_paged_logits", rows * n_expert * 4)?;
    let ids_key = pooled_usage(
        pool,
        be_,
        "moe_paged_ids",
        n_slots * 4,
        BufferUsage::Staging,
    )?;
    let wts = pooled(pool, be_, "moe_paged_wts", n_slots * 4)?;
    {
        let rc = rec.as_ref().expect("segment always Some between ops");
        let rxb = r(*router_x)?;
        let rw = r(*router)?;
        let rdt = graph.desc(*router).dtype;
        rc.op_part(Part::Router);
        if native_dense_supported(rdt) {
            rc.linear_native(
                rdt,
                rw,
                0,
                rxb,
                pool[&logits].as_ref(),
                rows,
                r_ne,
                n_expert,
            );
        } else if matches!(rdt, infr_core::DType::F32) {
            rc.linear_f32(rw, rxb, pool[&logits].as_ref(), rows, r_ne, n_expert);
        } else {
            rc.linear(rw, rxb, pool[&logits].as_ref(), rows, r_ne, n_expert);
        }
        rc.op_part(Part::ExpertsGateUp);
        rc.moe_topk_biased(
            router_b,
            pool[&logits].as_ref(),
            pool[&ids_key].as_ref(),
            pool[&wts].as_ref(),
            bias_buf,
            rows,
            n_expert,
            n_used,
            *scale,
            gating_u32,
            *norm_w,
            has_bias,
            *n_expert_groups,
            *n_expert_groups_used,
            hash_buf,
            hash,
        )?;
    }

    let batched_arm = paged_batched_arm(
        be_,
        gdt,
        udt,
        ddt,
        *act,
        *fused_gate_up,
        *ungated,
        ne,
        nff,
        gu_width,
        rows,
    );
    let spec_target = if batched_arm.is_some() {
        None
    } else {
        handoff.and_then(|h| {
            h.slot(op_idx).map(|slot| SpecTarget {
                slot,
                args: h.args.as_ref(),
                miss: h.miss.as_ref(),
            })
        })
    };
    let cx = PagedFfn {
        be_,
        scratch,
        bindings,
        x: *x,
        gate_exps: primary_gate_exps,
        up_exps: *up_exps,
        down_exps: *down_exps,
        dst: moe_add.map_or(*dst, |f| f.dst),
        residual: moe_add.map(|f| (f.residual, f.dst_is_a)),
        in_scale: *in_scale,
        down_scale: *down_scale,
        gate_exps_b,
        up_exps_b,
        down_exps_b,
        fused_gate_up: *fused_gate_up,
        ungated: *ungated,
        weight_before: *weight_before,
        act: *act,
        swiglu_clamp,
        gdt,
        udt,
        ddt,
        ne,
        n_expert,
        n_used,
        nff,
        gu_width,
        rows,
        n_slots,
        ids_key,
        wts,
    };
    let (placement, spec_hit) = stage_paged_experts(&cx, pool, rec, ps, spec_target)?;
    let rc = rec.as_ref().expect("segment always Some between ops");
    // ── BATCHED arm (rows > threshold, Scout's chunked prefill): the same GPU-resident
    // bucket count/scan/scatter → dp4a mmq expert-GEMM pipeline as the resident batched arm
    // (`lower::moe::batched`), with the GEMMs reading the pager arena through the frozen
    // tape window (`matmul_mmq_experts_paged`) instead of a resident bank — recorded INLINE
    // into the ambient segment. Every ROUTED expert is resident-at-execution:
    // `stage_paged_experts` covers all `n_expert` on the touch-all path, or exactly the readback's
    // routed set — up to `n_expert` distinct simultaneously, which the pager budget floor in
    // `seam::moe_fit` guarantees fits; buckets with count 0 never read the window. Gated on the
    // exact dtype set that has `_xpg` kernel builds (`infr_core::tensor::MOE_MMQ_PAGED_DTYPES` —
    // the FULL `MOE_MMQ_DTYPES` set, mirror checked by `moe_mmq_drift_test`) + activation + dp4a
    // support, with `moe.int8_experts` on, at widths the GEMMs' column tile divides
    // (`infr_core::tensor::moe_expert_gemm_widths_ok`); anything else stays on the id-GEMV arm
    // (`paged_small_m_ffn`), which is shape-general (the seam caps such a model's prefill chunk,
    // as for the resident arm).
    if let Some(float_tiles) = batched_arm {
        return paged_batched_ffn(&cx, &placement, float_tiles, pool, rc);
    }

    if let Some(hit) = spec_hit {
        let target = spec_target.expect("a hit-check hit needs its speculative target");
        let sm_i8 =
            rows > 1 && be_.tuning().int8_dot_active(be_.caps()) && be_.tuning().moe_int8_experts;
        let grid = |out_f: usize, int8: bool| {
            let nr = if int8 {
                crate::kernels::NATIVE_MMV_IDM_NR
            } else {
                1
            };
            let (gx, gy) = Recorder::wide_grid(
                (rows * n_used * out_f.div_ceil(nr)) as u32,
                Recorder::split_point_x(),
            );
            [gx, gy]
        };
        let gate_grid = grid(gu_width, sm_i8 && lower::moe::small_m_int8_dtype_ok(gdt));
        let single_gu = *fused_gate_up || *ungated;
        let up_grid = if single_gu {
            [0, 1]
        } else {
            grid(nff, sm_i8 && lower::moe::small_m_int8_dtype_ok(udt))
        };
        let down_grid = grid(ne, sm_i8 && lower::moe::small_m_int8_dtype_ok(ddt));
        let roles = if single_gu { 2u32 } else { 3u32 };
        let guard = be_.moe_pager().lock().expect("moe pager poisoned");
        let sess = guard.as_ref().expect("paged execution requires a session");
        rc.moe_paged_hit(
            pool[&ids_key].as_ref(),
            sess.tape(),
            target.args,
            target.miss,
            n_slots,
            n_expert,
            hit.gate_w,
            hit.up_w,
            hit.down_w,
            roles,
            spec_args_base(hit.slot),
            hit.slot as u32,
            gate_grid,
            up_grid,
            down_grid,
        );
    }

    // ── Small-m id-GEMV arm: the paged expert GEMVs (arena + frozen tape window, LOCAL ids)
    // through the rest of this MoeFfn's math — activation, down-projection, weighted accumulate —
    // exactly mirroring the non-paged small-m arm (including its fused-gate_up shape: one
    // double-width GEMV into a gate|up buffer, split by the fused activation kernel). Recorded
    // inline into the ambient segment like `paged_batched_ffn`.
    paged_small_m_ffn(&cx, &placement, pool, rc, spec_target.zip(spec_hit))
}

/// Whether the batched paged expert GEMM arm serves this layer, and whether it runs on the fp32
/// tile (`Some(true)`) or the int8 mmq tile (`Some(false)`). Factored so the handoff's
/// speculative path can omit its hit-check for layers that never take the small-m id-GEMV arm.
#[expect(
    clippy::too_many_arguments,
    reason = "the layer's dtype, activation and shape facts the arm gate reads"
)]
fn paged_batched_arm(
    be_: &VulkanBackend,
    gdt: infr_core::DType,
    udt: infr_core::DType,
    ddt: infr_core::DType,
    act: Activation,
    fused_gate_up: bool,
    ungated: bool,
    ne: usize,
    nff: usize,
    gu_width: usize,
    rows: usize,
) -> Option<bool> {
    if lower::moe::batched_kq_fma_ok(
        be_.tuning(),
        be_.caps().max_shared_memory_bytes,
        gdt,
        udt,
        ddt,
        act,
        fused_gate_up,
        ungated,
        ne,
        nff,
        gu_width,
        rows,
    ) {
        return Some(true);
    }
    let paged_mmq_ok = infr_core::tensor::moe_paged_mmq_ok;
    let act_ok = lower::moe::batched_act_ok(act, fused_gate_up, ungated);
    let int8_ok = rows > moe_small_m_threshold(be_)
        && be_.tuning().int8_dot_active(be_.caps())
        && be_.tuning().moe_int8_experts
        && act_ok
        && paged_mmq_ok(gdt)
        && paged_mmq_ok(udt)
        && paged_mmq_ok(ddt)
        && infr_core::tensor::moe_expert_gemm_widths_ok(gu_width, ne);
    int8_ok.then_some(false)
}

/// What the phases of one paged MoE FFN share: the op's operands and shape, and the pooled router
/// outputs.
struct PagedFfn<'a, 'c> {
    be_: &'a VulkanBackend,
    scratch: &'c [Option<Box<dyn Buffer>>],
    bindings: &'c Bindings<'c>,
    x: TensorId,
    gate_exps: TensorId,
    up_exps: TensorId,
    down_exps: TensorId,
    dst: TensorId,
    residual: Option<(TensorId, bool)>,
    in_scale: Option<TensorId>,
    down_scale: Option<TensorId>,
    gate_exps_b: Option<&'c dyn Buffer>,
    up_exps_b: Option<&'c dyn Buffer>,
    down_exps_b: Option<&'c dyn Buffer>,
    fused_gate_up: bool,
    ungated: bool,
    weight_before: bool,
    act: Activation,
    swiglu_clamp: Option<infr_core::graph::SwigluClamp>,
    gdt: infr_core::DType,
    udt: infr_core::DType,
    ddt: infr_core::DType,
    ne: usize,
    n_expert: usize,
    n_used: usize,
    nff: usize,
    gu_width: usize,
    rows: usize,
    n_slots: usize,
    ids_key: ScratchKey,
    wts: ScratchKey,
}

/// Where each role's experts are for this layer's dispatches: the role's bank (`buffer_identity`)
/// and the word base of its frozen LUT window in the session tape.
struct ExpertWindows {
    gate_id: usize,
    up_id: usize,
    down_id: usize,
    gate_w: u32,
    up_w: u32,
    down_w: u32,
}

/// How the layer's expert banks were made resident for this layer's dispatches.
enum ExpertPlacement {
    /// Per-expert staging into the pager arena, read through frozen per-role LUT windows.
    Luts(ExpertWindows),
    /// Whole-layer A/B prefill: the layer's banks lie contiguously in one ring half and are read
    /// directly by the non-LUT expert kernels from its device addresses.
    WholeLayer(crate::pager::WholeLayerBank),
}

/// Make every expert the dispatches of this layer read resident, staging the absent ones into the
/// stream, and freeze the per-role LUT windows (see [`execute_paged_moe`]). A `touch_all` layer
/// that fits one device-local ring half uses the whole-layer A/B path and returns its dispatch
/// addresses instead (no per-expert copies, no LUT windows, and no arena LRU bookkeeping —
/// `begin_batch`/`touch_staged`/`request_fills` are skipped because the kernels read only the
/// staging ring).
fn stage_paged_experts<'a>(
    cx: &PagedFfn<'a, '_>,
    pool: &ScratchPool,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
    spec: Option<SpecTarget<'_>>,
) -> Result<(ExpertPlacement, Option<SpecHit>)> {
    use crate::pager::buffer_identity;
    let &PagedFfn {
        be_,
        scratch,
        bindings,
        gate_exps,
        up_exps,
        down_exps,
        fused_gate_up,
        ungated,
        n_expert,
        n_used,
        rows,
        n_slots,
        ids_key,
        ..
    } = cx;
    let single_gu = fused_gate_up || ungated;
    let r = |id: TensorId| resolve(scratch, bindings, None, id);
    let gate_buf = r(gate_exps)?;
    let up_buf = r(up_exps)?;
    let down_buf = r(down_exps)?;
    let (gate_id, up_id, down_id) = (
        buffer_identity(gate_buf),
        buffer_identity(up_buf),
        buffer_identity(down_buf),
    );

    // ── Residency: pick the staging strategy (`execute_paged_moe`'s doc), ending with every
    // NEEDED expert resident-at-execution and a frozen per-role LUT window in the session tape.
    let touch_all = rows * n_used >= 3 * n_expert;
    // Layer-LOCAL ids to stage; empty = residency already guaranteed (all-resident inline path).
    let mut stage_ids: Vec<u32> = Vec::new();
    // Whether this layer fills its experts no token has routed to (see below), and its roles'
    // tensors (a fused gate_up bank has no Up source).
    let mut fill = false;
    let mut spec_used = false;
    let roles: &[usize] = if single_gu {
        &[gate_id, down_id]
    } else {
        &[gate_id, up_id, down_id]
    };
    if touch_all {
        // Whole-layer A/B ReBAR streaming: direct CPU writes into alternating ring halves, read
        // without a per-expert LUT window. It returns before the per-expert arena LRU bookkeeping
        // (`begin_batch`/`touch_staged`/`request_fills`), since the kernels read only the staging
        // ring. `None` means the ring is not device-local host-visible or the layer does not fit
        // one half, so it falls back to the per-expert path below.
        let layer_roles = crate::pager::LayerRoles {
            gate: gate_id,
            up: if single_gu { None } else { Some(up_id) },
            down: down_id,
        };
        if let Some(bank) = stage_whole_layer(be_, rec, ps, layer_roles, n_expert)? {
            return Ok((ExpertPlacement::WholeLayer(bank), None));
        }
        stage_ids = (0..n_expert as u32).collect();
    } else {
        let inline_ok = {
            let guard = be_.moe_pager().lock().expect("moe pager poisoned");
            let sess = guard
                .as_ref()
                .expect("execute_static only reaches here when be_.moe_paged() is true");
            sess.all_resident(gate_id, n_expert)
                // Fused gate_up or ungated: single bank registered once under `Role::Gate` —
                // there is no separate Up source to check or touch.
                && (single_gu || sess.all_resident(up_id, n_expert))
                && sess.all_resident(down_id, n_expert)
        };
        if inline_ok {
            let mut guard = be_.moe_pager().lock().expect("moe pager poisoned");
            let sess = guard.as_mut().expect("checked above");
            sess.touch_all_hits(gate_id, n_expert)?;
            if !fused_gate_up {
                sess.touch_all_hits(up_id, n_expert)?;
            }
            sess.touch_all_hits(down_id, n_expert)?;
        } else if spec.is_some() {
            // Opt-in GPU-resident decode handoff: leave the router's routed ids on the GPU. The
            // caller's hit-check tests them against this layer's frozen LUT window below; no
            // host readback and no routed-expert staging happen here. Fills still request and
            // admit what the background reader has ready (arena state stays valid on a miss).
            spec_used = true;
            {
                let mut guard = be_.moe_pager().lock().expect("moe pager poisoned");
                let sess = guard.as_mut().expect("checked above");
                fill = sess.fills_layer(roles);
                if fill {
                    sess.stage_ready_fills(rec.as_ref().expect("segment always Some between ops"))?;
                }
            }
        } else {
            // Fill the layer's other absent experts so that it becomes wholly resident and takes
            // the inline arm above — but only where every role's pool has a slot for every expert
            // registered in it: then a fill never evicts, now or later. With any pool short of
            // that, the layer stays on this arm as before, so a budget that cannot hold the model
            // never fills. What the background reader has ready (any layer's) is admitted HERE:
            // one recorded copy per expert from the reader's staging buffer, into the segment
            // `sync_stream` is about to submit and wait for, so the staging slots are free again
            // once that wait returns. The forward copies no bytes itself.
            {
                let mut guard = be_.moe_pager().lock().expect("moe pager poisoned");
                let sess = guard.as_mut().expect("checked above");
                fill = sess.fills_layer(roles);
                if fill {
                    sess.stage_ready_fills(rec.as_ref().expect("segment always Some between ops"))?;
                }
            }
            // Split: the router's routing is host-unknown and some routed expert may be absent —
            // block once, read the ids off the mapped Staging buffer, stage exactly the routed
            // set into the fresh ambient segment (which then stays open for the layers after).
            sync_stream(be_, rec, ps)?;
            let mut id_bytes = vec![0u8; n_slots * 4];
            be_.download(pool[&ids_key].as_ref(), &mut id_bytes)
                .map_err(|e| be(e.to_string()))?;
            stage_ids = bytemuck::cast_slice(&id_bytes).to_vec();
        }
    }
    // WAR: order every arena read recorded so far (this layer's prior roles, or an earlier
    // layer's dispatch still in the ambient segment — a raw pointer deref, invisible to the buffer
    // hazard tracker) before this op's staging copies below, which may overwrite a slot that read
    // still targets. One call covers all three roles' copy loops (`stage_and_window` batches many
    // misses per role); harmless when `stage_ids` is empty (the inline all-resident path records
    // no copies at all).
    rec.as_ref()
        .expect("segment always Some between ops")
        .arena_stream_barrier();
    let gate_w = stage_and_window(be_, rec, ps, gate_id, &stage_ids, n_expert, touch_all)?;
    let up_w = if fused_gate_up {
        gate_w // never dispatched (no Up GEMV on the fused shape) — placeholder
    } else {
        stage_and_window(be_, rec, ps, up_id, &stage_ids, n_expert, touch_all)?
    };
    let down_w = stage_and_window(be_, rec, ps, down_id, &stage_ids, n_expert, touch_all)?;
    if fill {
        // Ask the reader for this layer's absent experts, now that its routed ones are staged.
        // The reads run off this thread, and a later readback layer admits them — in this
        // forward or a later one.
        let mut guard = be_.moe_pager().lock().expect("moe pager poisoned");
        let sess = guard.as_mut().expect("paged execution requires a session");
        sess.request_fills(be_, roles)?;
    }
    // RAW: order every ring→arena copy this op just staged (gate/up/down, TRANSFER writes
    // invisible to the buffer hazard tracker) before the first dispatch of an arm function that
    // reads the arena by pointer — covers both the batched `matmul_mmq_experts_paged` arm and the
    // small-m `linear_native_id_multi_paged` arm, whichever this op takes.
    rec.as_ref()
        .expect("segment always Some between ops")
        .arena_stream_barrier();
    let windows = ExpertWindows {
        gate_id,
        up_id,
        down_id,
        gate_w,
        up_w,
        down_w,
    };
    let hit = spec_used.then(|| {
        let target = spec.expect("speculative staging needs its target");
        SpecHit {
            slot: target.slot,
            gate_w,
            up_w,
            down_w,
        }
    });
    Ok((ExpertPlacement::Luts(windows), hit))
}

/// The batched arm of [`execute_paged_moe`]: the expert ids bucketed on the GPU, then the expert
/// GEMMs (fp32 tiles when `float_tiles`, else int8 mmq) over the pager arena.
fn paged_batched_ffn(
    cx: &PagedFfn<'_, '_>,
    placement: &ExpertPlacement,
    float_tiles: bool,
    pool: &mut ScratchPool,
    rec: &Recorder<'_>,
) -> Result<()> {
    let &PagedFfn {
        be_,
        scratch,
        bindings,
        x,
        dst,
        in_scale,
        down_scale,
        gate_exps_b,
        up_exps_b,
        down_exps_b,
        fused_gate_up,
        ungated,
        weight_before,
        act,
        swiglu_clamp,
        gdt,
        udt,
        ddt,
        ne,
        n_expert,
        n_used,
        nff,
        gu_width,
        rows,
        n_slots,
        ids_key,
        wts,
        residual,
        ..
    } = cx;
    let r = |id: TensorId| resolve(scratch, bindings, None, id);
    let n_pairs = n_slots;
    // The GEMM As stage reads up to 63 rows past a segment end — pad the packed row
    // dimension so the LAST expert's overread stays in-bounds (the resident arm's npad).
    let npad = n_pairs.div_ceil(64) * 64 + 64;
    let counts = pooled(pool, be_, "moe_pgb_counts", n_expert * 4)?;
    let offsets = pooled(pool, be_, "moe_pgb_offsets", n_expert * 4)?;
    let fill = pooled(pool, be_, "moe_pgb_fill", n_expert * 4)?;
    let bucket_rows = pooled(pool, be_, "moe_pgb_brows", n_pairs * 4)?;
    let bucket_wts = pooled(pool, be_, "moe_pgb_bwts", n_pairs * 4)?;
    let inv_pos = pooled(pool, be_, "moe_pgb_ipos", n_pairs * 4)?;
    let bucket_ids = if in_scale.is_some() || gate_exps_b.is_some() || up_exps_b.is_some() {
        Some(pooled(pool, be_, "moe_pgb_bids", n_pairs * 4)?)
    } else {
        None
    };
    let xa = if float_tiles {
        Some(pooled(pool, be_, "moe_pgb_xa", n_pairs * ne * 4)?)
    } else {
        None
    };
    let qa = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qa", npad * ne)?)
    };
    let qda = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qda", npad * (ne / 32) * 2)?)
    };
    let qsa = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qsa", npad * (ne / 32) * 2)?)
    };
    // The gate/up input rows quantized once each (`rows`), then gathered into the packed
    // `n_pairs` slots: the same Q8 codes a per-slot quantize would write, at `rows` rows of work
    // instead of `n_pairs`.
    let qa_row = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qa_row", rows * ne)?)
    };
    let qda_row = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qda_row", rows * (ne / 32) * 2)?)
    };
    let qsa_row = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qsa_row", rows * (ne / 32) * 2)?)
    };
    // Fused: `ge` holds the single wide [n_pairs, 2*nff] gate|up GEMM output (the
    // resident batched fused arm's shape); `ue` is unused/unallocated.
    let ge = pooled(pool, be_, "moe_pgb_ge", npad * gu_width * 4)?;
    let ue = if fused_gate_up || ungated {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_ue", npad * nff * 4)?)
    };
    let ae = pooled(pool, be_, "moe_pgb_ae", npad * nff * 4)?;
    let dqa = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_dqa", npad * nff)?)
    };
    let dda = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_dda", npad * (nff / 32) * 2)?)
    };
    let dsa = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_dsa", npad * (nff / 32) * 2)?)
    };
    let ye = pooled(pool, be_, "moe_pgb_ye", npad * ne * 4)?;
    // `ae` stays allocated as an unread sink: the `-DQ8` shaders unconditionally write `y[i] = v`.
    let fuse_act_q8 = !float_tiles && lower::moe::fuses_act_q8(act, ungated, false, n_pairs, nff);

    let xb = r(x)?;
    rec.zero(pool[&counts].as_ref(), n_expert);
    // Clear the scatter's `fill` counters here (independent of `counts`) so the parallel
    // clear overlaps the count/scan rather than riding the 1-lane serial scan.
    rec.zero(pool[&fill].as_ref(), n_expert);
    rec.moe_bucket_count(pool[&ids_key].as_ref(), pool[&counts].as_ref(), n_pairs);
    rec.moe_bucket_scan(pool[&counts].as_ref(), pool[&offsets].as_ref(), n_expert);
    let dsb: Option<&dyn Buffer> = match down_scale {
        Some(ds) => Some(r(ds)?),
        None => None,
    };
    match &bucket_ids {
        Some(bids) => rec.moe_bucket_scatter_ids(
            pool[&ids_key].as_ref(),
            pool[&wts].as_ref(),
            pool[&offsets].as_ref(),
            pool[&fill].as_ref(),
            pool[&bucket_rows].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&inv_pos].as_ref(),
            pool[bids].as_ref(),
            dsb,
            n_pairs,
            n_used,
        ),
        None => rec.moe_bucket_scatter(
            pool[&ids_key].as_ref(),
            pool[&wts].as_ref(),
            pool[&offsets].as_ref(),
            pool[&fill].as_ref(),
            pool[&bucket_rows].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&inv_pos].as_ref(),
            dsb,
            n_pairs,
            n_used,
        ),
    }
    if let Some(xa) = xa {
        kq_fma::record_gate_up(
            cx,
            placement,
            pool,
            rec,
            xb,
            &bucket_rows,
            &xa,
            &counts,
            &offsets,
            &ge,
            ue.as_ref(),
            n_pairs,
        )?;
    } else {
        let (qa, qda, qsa) = (
            qa.expect("int8 paged batched qa"),
            qda.expect("int8 paged batched qda"),
            qsa.expect("int8 paged batched qsa"),
        );
        let (qa_row, qda_row, qsa_row) = (
            qa_row.expect("int8 paged batched qa_row"),
            qda_row.expect("int8 paged batched qda_row"),
            qsa_row.expect("int8 paged batched qsa_row"),
        );
        // Quantize every input row ONCE (`rows`, not the `n_pairs` slot rows), then gather the
        // codes and scales into the packed layout by `bucket_rows`: a row's Q8 codes do not depend
        // on which expert reads it, so each packed row gets the bits the per-slot
        // `quant_q8_gather` wrote, at a fraction of the rows (the resident batched arm's hoist).
        rec.quant_q8(
            xb,
            pool[&qa_row].as_ref(),
            pool[&qda_row].as_ref(),
            pool[&qsa_row].as_ref(),
            rows,
            ne,
        );
        let gather = lower::moe::QuantRowGather {
            rec,
            bucket_rows: pool[&bucket_rows].as_ref(),
            n_slots: n_pairs,
            n_tokens: rows,
            q: Rounds::ActInt8(crate::precision::Q8_PLAIN),
        };
        gather.copy(pool[&qa_row].as_ref(), pool[&qa].as_ref(), ne / 4);
        gather.copy(pool[&qda_row].as_ref(), pool[&qda].as_ref(), ne / 64);
        gather.copy(pool[&qsa_row].as_ref(), pool[&qsa].as_ref(), ne / 64);
        // Same `MOE_MMQ_SACT_DTYPES` split as the resident arm (gate/up can each independently be
        // any `paged_mmq_ok` member).
        let gate_needs_sact = infr_core::tensor::moe_mmq_needs_sact(gdt);
        match placement {
            ExpertPlacement::WholeLayer(bank) => {
                rec.matmul_mmq_experts_at(
                    gdt,
                    "expert_gateup",
                    pool[&qa].as_ref(),
                    pool[&qda].as_ref(),
                    gate_needs_sact.then(|| pool[&qsa].as_ref()),
                    bank.gate.addr,
                    0,
                    bank.gate.stride_bytes,
                    pool[&counts].as_ref(),
                    pool[&offsets].as_ref(),
                    pool[&ge].as_ref(),
                    rows,
                    ne,
                    gu_width,
                    n_expert,
                    n_used,
                );
                if let Some(ue) = &ue {
                    let up = bank.up.ok_or_else(|| {
                        be("vulkan adapter: split paged MoeFfn has no whole-layer up role")
                    })?;
                    // The up GEMM reads the same quantized activations and writes its own buffer —
                    // disjoint from the gate GEMM, no barrier needed (resident arm's pattern).
                    rec.suppress_sync(true);
                    let up_needs_sact = infr_core::tensor::moe_mmq_needs_sact(udt);
                    rec.matmul_mmq_experts_at(
                        udt,
                        "expert_gateup",
                        pool[&qa].as_ref(),
                        pool[&qda].as_ref(),
                        up_needs_sact.then(|| pool[&qsa].as_ref()),
                        up.addr,
                        0,
                        up.stride_bytes,
                        pool[&counts].as_ref(),
                        pool[&offsets].as_ref(),
                        pool[ue].as_ref(),
                        rows,
                        ne,
                        nff,
                        n_expert,
                        n_used,
                    );
                    rec.suppress_sync(false);
                }
            }
            ExpertPlacement::Luts(at) => {
                let guard = be_.moe_pager().lock().expect("moe pager poisoned");
                let sess = guard.as_ref().expect("paged execution requires a session");
                rec.matmul_mmq_experts_paged(
                    gdt,
                    "expert_gateup",
                    pool[&qa].as_ref(),
                    pool[&qda].as_ref(),
                    gate_needs_sact.then(|| pool[&qsa].as_ref()),
                    sess.arena_addr(at.gate_id)?,
                    sess.slot_bytes(at.gate_id)? as u32,
                    sess.tape(),
                    at.gate_w as usize,
                    pool[&counts].as_ref(),
                    pool[&offsets].as_ref(),
                    pool[&ge].as_ref(),
                    rows,
                    ne,
                    gu_width,
                    n_expert,
                    n_used,
                );
                if let Some(ue) = &ue {
                    // The up GEMM reads the same quantized activations and writes its own buffer —
                    // disjoint from the gate GEMM, no barrier needed (resident arm's pattern).
                    rec.suppress_sync(true);
                    let up_needs_sact = infr_core::tensor::moe_mmq_needs_sact(udt);
                    rec.matmul_mmq_experts_paged(
                        udt,
                        "expert_gateup",
                        pool[&qa].as_ref(),
                        pool[&qda].as_ref(),
                        up_needs_sact.then(|| pool[&qsa].as_ref()),
                        sess.arena_addr(at.up_id)?,
                        sess.slot_bytes(at.up_id)? as u32,
                        sess.tape(),
                        at.up_w as usize,
                        pool[&counts].as_ref(),
                        pool[&offsets].as_ref(),
                        pool[ue].as_ref(),
                        rows,
                        ne,
                        nff,
                        n_expert,
                        n_used,
                    );
                    rec.suppress_sync(false);
                }
            }
        }
    }
    if let Some(ins) = in_scale {
        let insb = r(ins)?;
        let bids = pool[bucket_ids
            .as_ref()
            .expect("paged batched: bucket_ids allocated when in_scale is Some")]
        .as_ref();
        rec.moe_id_scale(pool[&ge].as_ref(), insb, bids, n_pairs, gu_width);
        if let Some(ue) = &ue {
            rec.moe_id_scale(pool[ue].as_ref(), insb, bids, n_pairs, nff);
        }
    }
    if weight_before && act != Activation::Silu {
        rec.moe_weight_scale(
            pool[&ge].as_ref(),
            pool[&bucket_wts].as_ref(),
            n_pairs,
            gu_width,
        );
        if let Some(ue) = &ue {
            rec.moe_weight_scale(pool[ue].as_ref(), pool[&bucket_wts].as_ref(), n_pairs, nff);
        }
    }
    let q8_down = dqa.zip(dda).zip(dsa).map(|((a, d), s)| (a, d, s));
    let swiglu_oai = |gate_up: GateUp<'_>| {
        rec.swiglu_oai_mul(
            gate_up,
            ActBias {
                gate: gate_exps_b,
                up: up_exps_b,
                row_expert: bucket_ids.as_ref().map(|k| pool[k].as_ref()),
            },
            pool[&ae].as_ref(),
            if fuse_act_q8 {
                q8_down.map(|(dqa, dda, dsa)| Q8Out {
                    qa: pool[&dqa].as_ref(),
                    dact: pool[&dda].as_ref(),
                    sact: pool[&dsa].as_ref(),
                })
            } else {
                None
            },
            n_pairs,
            nff,
        )
    };
    match &ue {
        // Split: gate and up are separate [n_pairs, nff] buffers.
        Some(ue) if act == Activation::SwigluOai => {
            swiglu_oai(GateUp::Split(pool[&ge].as_ref(), pool[ue].as_ref()))?
        }
        Some(ue) if fuse_act_q8 => {
            let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
            match act {
                Activation::Silu if weight_before => rec.silu_mul_q8_weight_before(
                    pool[&ge].as_ref(),
                    pool[ue].as_ref(),
                    pool[&bucket_wts].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                ),
                Activation::Silu => rec.silu_mul_q8(
                    pool[&ge].as_ref(),
                    pool[ue].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                    swiglu_clamp,
                ),
                Activation::Gelu => rec.gelu_mul_q8(
                    pool[&ge].as_ref(),
                    pool[ue].as_ref(),
                    0,
                    0,
                    nff,
                    0,
                    nff,
                    0,
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                ),
                Activation::Situ { beta, linear_beta } => rec.situ_mul_q8(
                    pool[&ge].as_ref(),
                    pool[ue].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                    beta,
                    linear_beta,
                ),
                _ => unreachable!("fuses_act_q8 excludes non-SiLU/GELU/Situ activations"),
            }
        }
        Some(ue) if weight_before && act == Activation::Silu => rec.silu_mul_weight_before(
            pool[&ge].as_ref(),
            pool[ue].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&ae].as_ref(),
            n_pairs * nff,
            nff,
            swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
        ),
        Some(ue) if act == Activation::ReluSquared => rec.relu2_mul(
            pool[&ge].as_ref(),
            pool[ue].as_ref(),
            pool[&ae].as_ref(),
            n_pairs * nff,
        ),
        Some(ue) if matches!(act, Activation::Situ { .. }) => {
            let Activation::Situ { beta, linear_beta } = act else {
                unreachable!()
            };
            rec.situ_mul(
                pool[&ge].as_ref(),
                pool[ue].as_ref(),
                pool[&ae].as_ref(),
                n_pairs * nff,
                beta,
                linear_beta,
            )
        }
        Some(ue) => rec.silu_mul(
            pool[&ge].as_ref(),
            pool[ue].as_ref(),
            pool[&ae].as_ref(),
            n_pairs * nff,
            swiglu_clamp,
        ),
        None if ungated => match act {
            Activation::ReluSquared if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.relu_squared_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                );
            }
            Activation::ReluSquared => rec.relu_squared(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            Activation::Silu => rec.silu(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            Activation::Gelu if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                );
            }
            Activation::Gelu => rec.gelu(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            Activation::GeluErf if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_erf_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                );
            }
            Activation::GeluErf => rec.gelu_erf(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            _ => {
                return Err(be(format!(
                    "vulkan adapter: ungated paged batched MoeFfn does not implement {act:?}"
                )));
            }
        },
        // Fused: `ge` already holds [n_pairs, 2*nff] (gate half first, up half second per
        // row) from the single wide GEMM above — the resident batched fused arm's shape.
        None => match act {
            Activation::Silu if weight_before && fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.silu_mul_fused_q8_weight_before(
                    pool[&ge].as_ref(),
                    pool[&bucket_wts].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
            }
            Activation::Silu if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.silu_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp,
                );
            }
            Activation::Gelu if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
            }
            Activation::Silu if weight_before => rec.silu_mul_fused_weight_before(
                pool[&ge].as_ref(),
                pool[&bucket_wts].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            Activation::Silu => rec.silu_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp,
            ),
            Activation::Gelu => rec.gelu_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            Activation::Sigmoid => unreachable!("`execute_paged_moe` sends no Sigmoid here"),
            Activation::ReluSquared => {
                rec.relu2_mul_fused(pool[&ge].as_ref(), pool[&ae].as_ref(), n_pairs, nff)
            }
            Activation::SwigluOai => swiglu_oai(GateUp::Fused(pool[&ge].as_ref()))?,
            Activation::Situ { beta, linear_beta } if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.situ_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    beta,
                    linear_beta,
                );
            }
            Activation::Situ { beta, linear_beta } => rec.situ_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                beta,
                linear_beta,
            ),
            Activation::GeluErf if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_erf_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
            }
            Activation::GeluErf => rec.gelu_erf_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
        },
    }
    rec.op_part(Part::ExpertsDown);
    if let Some((dqa, dda, dsa)) = q8_down {
        if !fuse_act_q8 {
            rec.quant_q8(
                pool[&ae].as_ref(),
                pool[&dqa].as_ref(),
                pool[&dda].as_ref(),
                pool[&dsa].as_ref(),
                n_pairs,
                nff,
            );
        }
        let down_needs_sact = infr_core::tensor::moe_mmq_needs_sact(ddt);
        match placement {
            ExpertPlacement::WholeLayer(bank) => {
                rec.matmul_mmq_experts_at(
                    ddt,
                    "expert_down",
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    down_needs_sact.then(|| pool[&dsa].as_ref()),
                    bank.down.addr,
                    0,
                    bank.down.stride_bytes,
                    pool[&counts].as_ref(),
                    pool[&offsets].as_ref(),
                    pool[&ye].as_ref(),
                    rows,
                    nff,
                    ne,
                    n_expert,
                    n_used,
                );
            }
            ExpertPlacement::Luts(at) => {
                let guard = be_.moe_pager().lock().expect("moe pager poisoned");
                let sess = guard.as_ref().expect("paged execution requires a session");
                rec.matmul_mmq_experts_paged(
                    ddt,
                    "expert_down",
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    down_needs_sact.then(|| pool[&dsa].as_ref()),
                    sess.arena_addr(at.down_id)?,
                    sess.slot_bytes(at.down_id)? as u32,
                    sess.tape(),
                    at.down_w as usize,
                    pool[&counts].as_ref(),
                    pool[&offsets].as_ref(),
                    pool[&ye].as_ref(),
                    rows,
                    nff,
                    ne,
                    n_expert,
                    n_used,
                );
            }
        }
    } else {
        kq_fma::record_down(cx, placement, pool, rec, &ae, &counts, &offsets, &ye)?;
    }
    let residual_in = match residual {
        Some((res, dst_is_a)) => Some((r(res)?, dst_is_a)),
        None => None,
    };
    if let Some(bias) = down_exps_b {
        rec.moe_scatter_reduce_bias(
            pool[&ye].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&inv_pos].as_ref(),
            DownBias {
                bias,
                ids: pool[&ids_key].as_ref(),
            },
            residual_in,
            r(dst)?,
            rows,
            ne,
            n_used,
        );
        return Ok(());
    }
    match residual_in {
        Some((res, dst_is_a)) => rec.moe_scatter_reduce_res(
            pool[&ye].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&inv_pos].as_ref(),
            res,
            r(dst)?,
            rows,
            ne,
            n_used,
            weight_before,
            dst_is_a,
        ),
        None => rec.moe_scatter_reduce(
            pool[&ye].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&inv_pos].as_ref(),
            r(dst)?,
            rows,
            ne,
            n_used,
            weight_before,
        ),
    }
    Ok(()) // recorded inline — the ambient segment stays open
}

/// The id-GEMV arm of [`execute_paged_moe`]: the expert GEMVs over the pager arena, activation,
/// down-projection and weighted accumulate.
fn paged_small_m_ffn(
    cx: &PagedFfn<'_, '_>,
    placement: &ExpertPlacement,
    pool: &mut ScratchPool,
    rec: &Recorder<'_>,
    spec: Option<(SpecTarget<'_>, SpecHit)>,
) -> Result<()> {
    let &PagedFfn {
        be_,
        scratch,
        bindings,
        x,
        dst,
        in_scale,
        down_scale,
        gate_exps_b,
        up_exps_b,
        down_exps_b,
        fused_gate_up,
        ungated,
        weight_before,
        act,
        swiglu_clamp,
        gdt,
        udt,
        ddt,
        ne,
        n_used,
        nff,
        gu_width,
        rows,
        n_slots,
        ids_key,
        wts,
        residual,
        ..
    } = cx;
    let r = |id: TensorId| resolve(scratch, bindings, None, id);
    let gbuf = pooled(pool, be_, "moe_paged_g", n_slots * gu_width * 4)?;
    let ubuf = if fused_gate_up || ungated {
        None
    } else {
        Some(pooled(pool, be_, "moe_paged_u", n_slots * nff * 4)?)
    };
    let abuf = pooled(pool, be_, "moe_paged_a", n_slots * nff * 4)?;
    let ybuf = pooled(pool, be_, "moe_paged_y", n_slots * ne * 4)?;
    let (gu_int8, down_int8) = lower::moe::small_m_int8_roles(
        rows,
        be_.caps(),
        be_.tuning(),
        fused_gate_up || ungated,
        gdt,
        udt,
        ddt,
    );
    let gu_q8 = if gu_int8 {
        Some((
            pooled(pool, be_, "moe_paged_qa", rows * ne)?,
            pooled(pool, be_, "moe_paged_qda", rows * (ne / 32) * 2)?,
            pooled(pool, be_, "moe_paged_qsa", rows * (ne / 32) * 2)?,
        ))
    } else {
        None
    };
    let down_q8 = if down_int8 {
        Some((
            pooled(pool, be_, "moe_paged_dqa", n_slots * nff)?,
            pooled(pool, be_, "moe_paged_dda", n_slots * (nff / 32) * 2)?,
            pooled(pool, be_, "moe_paged_dsa", n_slots * (nff / 32) * 2)?,
        ))
    } else {
        None
    };
    let fuse_act_q8 =
        down_q8.is_some() && lower::moe::fuses_act_q8(act, ungated, false, n_slots, nff);
    let n_act = n_slots * nff;
    let xb = r(x)?;
    if let Some((qa, qda, qsa)) = &gu_q8 {
        rec.quant_q8(
            xb,
            pool[qa].as_ref(),
            pool[qda].as_ref(),
            pool[qsa].as_ref(),
            rows,
            ne,
        );
    }
    let indirect = |dispatch: u32| spec.map(|(t, _)| (t.args, spec_args_off(t.slot, dispatch)));
    match placement {
        ExpertPlacement::WholeLayer(bank) => {
            if let Some((qa, qda, qsa)) = &gu_q8
                && lower::moe::small_m_int8_dtype_ok(gdt)
            {
                rec.linear_mmv_id_multi_at(
                    gdt,
                    bank.gate.addr,
                    bank.gate.stride_bytes,
                    pool[qa].as_ref(),
                    pool[qda].as_ref(),
                    pool[qsa].as_ref(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    false,
                    pool[&gbuf].as_ref(),
                    ne,
                    gu_width,
                    rows,
                );
            } else {
                rec.linear_native_id_multi_at(
                    gdt,
                    bank.gate.addr,
                    bank.gate.stride_bytes,
                    pool[&ids_key].as_ref(),
                    n_used,
                    xb,
                    false,
                    pool[&gbuf].as_ref(),
                    ne,
                    gu_width,
                    rows,
                );
            }
            if let Some(ubuf) = &ubuf {
                let up = bank.up.ok_or_else(|| {
                    be("vulkan adapter: split paged MoeFfn has no whole-layer up role")
                })?;
                if let Some((qa, qda, qsa)) = &gu_q8
                    && lower::moe::small_m_int8_dtype_ok(udt)
                {
                    rec.linear_mmv_id_multi_at(
                        udt,
                        up.addr,
                        up.stride_bytes,
                        pool[qa].as_ref(),
                        pool[qda].as_ref(),
                        pool[qsa].as_ref(),
                        pool[&ids_key].as_ref(),
                        n_used,
                        false,
                        pool[ubuf].as_ref(),
                        ne,
                        nff,
                        rows,
                    );
                } else {
                    rec.linear_native_id_multi_at(
                        udt,
                        up.addr,
                        up.stride_bytes,
                        pool[&ids_key].as_ref(),
                        n_used,
                        xb,
                        false,
                        pool[ubuf].as_ref(),
                        ne,
                        nff,
                        rows,
                    );
                }
            }
        }
        ExpertPlacement::Luts(at) => {
            let guard = be_.moe_pager().lock().expect("moe pager poisoned");
            let sess = guard.as_ref().expect("paged execution requires a session");
            if let Some((qa, qda, qsa)) = &gu_q8
                && lower::moe::small_m_int8_dtype_ok(gdt)
            {
                mmv_idm_multi_paged(
                    rec,
                    gdt,
                    sess.arena_addr(at.gate_id)?,
                    sess.slot_bytes(at.gate_id)? as u32,
                    sess.tape(),
                    pool[qa].as_ref(),
                    pool[qda].as_ref(),
                    pool[qsa].as_ref(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    at.gate_w as usize,
                    false,
                    pool[&gbuf].as_ref(),
                    ne,
                    gu_width,
                    rows,
                    indirect(0),
                );
            } else {
                idm_multi_paged(
                    rec,
                    gdt,
                    sess.arena_addr(at.gate_id)?,
                    sess.slot_bytes(at.gate_id)? as u32,
                    sess.tape(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    at.gate_w as usize,
                    xb,
                    false,
                    pool[&gbuf].as_ref(),
                    ne,
                    gu_width,
                    rows,
                    indirect(0),
                );
            }
            if let Some(ubuf) = &ubuf {
                if let Some((qa, qda, qsa)) = &gu_q8
                    && lower::moe::small_m_int8_dtype_ok(udt)
                {
                    mmv_idm_multi_paged(
                        rec,
                        udt,
                        sess.arena_addr(at.up_id)?,
                        sess.slot_bytes(at.up_id)? as u32,
                        sess.tape(),
                        pool[qa].as_ref(),
                        pool[qda].as_ref(),
                        pool[qsa].as_ref(),
                        pool[&ids_key].as_ref(),
                        n_used,
                        at.up_w as usize,
                        false,
                        pool[ubuf].as_ref(),
                        ne,
                        nff,
                        rows,
                        indirect(1),
                    );
                } else {
                    idm_multi_paged(
                        rec,
                        udt,
                        sess.arena_addr(at.up_id)?,
                        sess.slot_bytes(at.up_id)? as u32,
                        sess.tape(),
                        pool[&ids_key].as_ref(),
                        n_used,
                        at.up_w as usize,
                        xb,
                        false,
                        pool[ubuf].as_ref(),
                        ne,
                        nff,
                        rows,
                        indirect(1),
                    );
                }
            }
        }
    }
    if let Some(ins) = in_scale {
        let insb = r(ins)?;
        rec.moe_id_scale(
            pool[&gbuf].as_ref(),
            insb,
            pool[&ids_key].as_ref(),
            n_slots,
            gu_width,
        );
        if let Some(ubuf) = &ubuf {
            rec.moe_id_scale(
                pool[ubuf].as_ref(),
                insb,
                pool[&ids_key].as_ref(),
                n_slots,
                nff,
            );
        }
    }
    if weight_before && act != Activation::Silu {
        rec.moe_weight_scale(pool[&gbuf].as_ref(), pool[&wts].as_ref(), n_slots, gu_width);
        if let Some(ubuf) = &ubuf {
            rec.moe_weight_scale(pool[ubuf].as_ref(), pool[&wts].as_ref(), n_slots, nff);
        }
    }
    let down_q8_bufs = if fuse_act_q8 {
        down_q8
            .as_ref()
            .map(|(qa, da, sa)| (pool[qa].as_ref(), pool[da].as_ref(), pool[sa].as_ref()))
    } else {
        None
    };
    let swiglu_oai = |gate_up: GateUp<'_>| {
        rec.swiglu_oai_mul(
            gate_up,
            ActBias {
                gate: gate_exps_b,
                up: up_exps_b,
                row_expert: Some(pool[&ids_key].as_ref()),
            },
            pool[&abuf].as_ref(),
            down_q8_bufs.map(|(qa, dact, sact)| Q8Out { qa, dact, sact }),
            n_slots,
            nff,
        )
    };
    match &ubuf {
        Some(ubuf) => match (act, down_q8_bufs) {
            (Activation::SwigluOai, _) => {
                swiglu_oai(GateUp::Split(pool[&gbuf].as_ref(), pool[ubuf].as_ref()))?
            }
            (Activation::Silu, Some((dqa, dda, dsa))) if weight_before => rec
                .silu_mul_q8_weight_before(
                    pool[&gbuf].as_ref(),
                    pool[ubuf].as_ref(),
                    pool[&wts].as_ref(),
                    pool[&abuf].as_ref(),
                    dqa,
                    dda,
                    dsa,
                    n_act,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                ),
            (Activation::Silu, Some((dqa, dda, dsa))) => rec.silu_mul_q8(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
                swiglu_clamp,
            ),
            (Activation::Gelu, Some((dqa, dda, dsa))) => rec.gelu_mul_q8(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                0,
                0,
                nff,
                0,
                nff,
                0,
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::Situ { beta, linear_beta }, Some((dqa, dda, dsa))) => rec.situ_mul_q8(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
                beta,
                linear_beta,
            ),
            (Activation::Silu, None) if weight_before => rec.silu_mul_weight_before(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&wts].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::Silu, None) => rec.silu_mul(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
                swiglu_clamp,
            ),
            (Activation::Sigmoid, _) => rec.mul_sigmoid(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
                0,
                0,
                0,
            ),
            (Activation::Gelu, None) => rec.gelu_mul_off(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                0,
                0,
                nff,
                0,
                nff,
                0,
                pool[&abuf].as_ref(),
                n_act,
            ),
            (Activation::ReluSquared, _) => rec.relu2_mul(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
            ),
            (Activation::Situ { beta, linear_beta }, None) => rec.situ_mul(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
                beta,
                linear_beta,
            ),
            (Activation::GeluErf, Some((dqa, dda, dsa))) => rec.gelu_erf_mul_q8(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                0,
                0,
                0,
                0,
                0,
                0,
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::GeluErf, None) => rec.gelu_erf_mul_off(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                0,
                0,
                0,
                0,
                0,
                0,
                pool[&abuf].as_ref(),
                n_act,
            ),
        },
        None if ungated => match (act, down_q8_bufs) {
            (Activation::ReluSquared, Some((dqa, dda, dsa))) => rec.relu_squared_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::ReluSquared, None) => {
                rec.relu_squared(pool[&gbuf].as_ref(), pool[&abuf].as_ref(), n_act as u32)
            }
            (Activation::Silu, None) => {
                rec.silu(pool[&gbuf].as_ref(), pool[&abuf].as_ref(), n_act as u32)
            }
            (Activation::Gelu, Some((dqa, dda, dsa))) => rec.gelu_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::Gelu, None) => {
                rec.gelu(pool[&gbuf].as_ref(), pool[&abuf].as_ref(), n_act as u32)
            }
            (Activation::GeluErf, Some((dqa, dda, dsa))) => rec.gelu_erf_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::GeluErf, None) => {
                rec.gelu_erf(pool[&gbuf].as_ref(), pool[&abuf].as_ref(), n_act as u32)
            }
            _ => {
                return Err(be(format!(
                    "vulkan adapter: ungated paged MoeFfn does not implement {act:?}"
                )));
            }
        },
        // Fused: `gbuf` is [n_slots, 2*nff] gate|up rows; the fused activation kernels split it
        // (gate half first, up half second per row — `Op::GatedActFused`'s convention), exactly
        // like the resident small-m fused arm.
        None => match (act, down_q8_bufs) {
            (Activation::SwigluOai, _) => swiglu_oai(GateUp::Fused(pool[&gbuf].as_ref()))?,
            (Activation::Silu, Some((dqa, dda, dsa))) if weight_before => rec
                .silu_mul_fused_q8_weight_before(
                    pool[&gbuf].as_ref(),
                    pool[&wts].as_ref(),
                    pool[&abuf].as_ref(),
                    dqa,
                    dda,
                    dsa,
                    n_slots,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                ),
            (Activation::Silu, Some((dqa, dda, dsa))) => rec.silu_mul_fused_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_slots,
                nff,
                swiglu_clamp,
            ),
            (Activation::Gelu, Some((dqa, dda, dsa))) => rec.gelu_mul_fused_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::Situ { beta, linear_beta }, Some((dqa, dda, dsa))) => rec
                .situ_mul_fused_q8(
                    pool[&gbuf].as_ref(),
                    pool[&abuf].as_ref(),
                    dqa,
                    dda,
                    dsa,
                    n_slots,
                    nff,
                    beta,
                    linear_beta,
                ),
            (Activation::Silu, None) if weight_before => rec.silu_mul_fused_weight_before(
                pool[&gbuf].as_ref(),
                pool[&wts].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::Silu, None) => rec.silu_mul_fused(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                swiglu_clamp,
            ),
            (Activation::Gelu, None) => rec.gelu_mul_fused(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::Sigmoid, _) => {
                return Err(be(
                    "vulkan adapter: fused_gate_up paged MoeFfn Sigmoid unsupported",
                ));
            }
            (Activation::ReluSquared, _) => {
                rec.relu2_mul_fused(pool[&gbuf].as_ref(), pool[&abuf].as_ref(), n_slots, nff)
            }
            (Activation::Situ { beta, linear_beta }, None) => rec.situ_mul_fused(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                beta,
                linear_beta,
            ),
            (Activation::GeluErf, Some((dqa, dda, dsa))) => rec.gelu_erf_mul_fused_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::GeluErf, None) => rec.gelu_erf_mul_fused(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
        },
    }
    rec.op_part(Part::ExpertsDown);
    if let Some((dqa, dda, dsa)) = &down_q8 {
        if !fuse_act_q8 {
            rec.quant_q8(
                pool[&abuf].as_ref(),
                pool[dqa].as_ref(),
                pool[dda].as_ref(),
                pool[dsa].as_ref(),
                n_slots,
                nff,
            );
        }
        match placement {
            ExpertPlacement::WholeLayer(bank) => {
                rec.linear_mmv_id_multi_at(
                    ddt,
                    bank.down.addr,
                    bank.down.stride_bytes,
                    pool[dqa].as_ref(),
                    pool[dda].as_ref(),
                    pool[dsa].as_ref(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    true,
                    pool[&ybuf].as_ref(),
                    nff,
                    ne,
                    rows,
                );
            }
            ExpertPlacement::Luts(at) => {
                let guard = be_.moe_pager().lock().expect("moe pager poisoned");
                let sess = guard.as_ref().expect("paged execution requires a session");
                mmv_idm_multi_paged(
                    rec,
                    ddt,
                    sess.arena_addr(at.down_id)?,
                    sess.slot_bytes(at.down_id)? as u32,
                    sess.tape(),
                    pool[dqa].as_ref(),
                    pool[dda].as_ref(),
                    pool[dsa].as_ref(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    at.down_w as usize,
                    true,
                    pool[&ybuf].as_ref(),
                    nff,
                    ne,
                    rows,
                    indirect(2),
                );
            }
        }
    } else {
        match placement {
            ExpertPlacement::WholeLayer(bank) => {
                rec.linear_native_id_multi_at(
                    ddt,
                    bank.down.addr,
                    bank.down.stride_bytes,
                    pool[&ids_key].as_ref(),
                    n_used,
                    pool[&abuf].as_ref(),
                    true,
                    pool[&ybuf].as_ref(),
                    nff,
                    ne,
                    rows,
                );
            }
            ExpertPlacement::Luts(at) => {
                let guard = be_.moe_pager().lock().expect("moe pager poisoned");
                let sess = guard.as_ref().expect("paged execution requires a session");
                idm_multi_paged(
                    rec,
                    ddt,
                    sess.arena_addr(at.down_id)?,
                    sess.slot_bytes(at.down_id)? as u32,
                    sess.tape(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    at.down_w as usize,
                    pool[&abuf].as_ref(),
                    true,
                    pool[&ybuf].as_ref(),
                    nff,
                    ne,
                    rows,
                    indirect(2),
                );
            }
        }
    }
    let dstb = r(dst)?;
    if let Some(bias) = down_exps_b {
        let residual = match residual {
            Some((res, dst_is_a)) => Some((r(res)?, dst_is_a)),
            None => None,
        };
        rec.moe_accumulate_bias(
            pool[&ybuf].as_ref(),
            pool[&wts].as_ref(),
            DownBias {
                bias,
                ids: pool[&ids_key].as_ref(),
            },
            residual,
            dstb,
            ne,
            n_used,
            rows,
        );
    } else {
        match (down_scale, residual) {
            (Some(ds), Some((res, dst_is_a))) => rec.moe_accumulate_scaled_res(
                pool[&ybuf].as_ref(),
                pool[&wts].as_ref(),
                // `down_scale[expert_id]` indexes by the LOCAL id (the layer's own [n_expert] scale
                // array) — the same local-ids buffer the windowed GEMVs read.
                pool[&ids_key].as_ref(),
                r(ds)?,
                r(res)?,
                dstb,
                ne,
                n_used,
                rows,
                dst_is_a,
            ),
            (Some(ds), None) => rec.moe_accumulate_scaled(
                pool[&ybuf].as_ref(),
                pool[&wts].as_ref(),
                // `down_scale[expert_id]` indexes by the LOCAL id (the layer's own [n_expert] scale
                // array) — the same local-ids buffer the windowed GEMVs read.
                pool[&ids_key].as_ref(),
                r(ds)?,
                dstb,
                ne,
                n_used,
                rows,
            ),
            (None, Some((res, dst_is_a))) => rec.moe_accumulate_res(
                pool[&ybuf].as_ref(),
                pool[&wts].as_ref(),
                r(res)?,
                dstb,
                ne,
                n_used,
                rows,
                weight_before,
                dst_is_a,
            ),
            (None, None) => rec.moe_accumulate(
                pool[&ybuf].as_ref(),
                pool[&wts].as_ref(),
                dstb,
                ne,
                n_used,
                rows,
                weight_before,
            ),
        }
    }
    Ok(()) // recorded inline — the ambient segment stays open
}

/// Record one paged int8 `dp4a` id-GEMV through the direct recorder method or, for a speculative
/// handoff layer, through the indirect twin reading the hit-check's args window.
#[expect(
    clippy::too_many_arguments,
    reason = "forwards the paged int8 id-GEMV operands unchanged to one of its two recorder forms"
)]
fn mmv_idm_multi_paged(
    rec: &Recorder<'_>,
    dtype: infr_core::DType,
    arena_addr: u64,
    slot_bytes: u32,
    lut: &dyn Buffer,
    qa: &dyn Buffer,
    dact: &dyn Buffer,
    sact: &dyn Buffer,
    ids: &dyn Buffer,
    n_used: usize,
    lut_base: usize,
    x_per_slot: bool,
    y: &dyn Buffer,
    in_f: usize,
    out_f: usize,
    rows: usize,
    indirect: Option<(&dyn Buffer, u64)>,
) {
    match indirect {
        Some((args, args_off)) => {
            // SAFETY: the layer's `moe_paged_hit` was recorded earlier in this same recording and
            // wrote this layer slot's args triple (at the offset `spec_args_off` produced from
            // the same slot/dispatch indices) with grid dimensions derived from this call's shape;
            // the args buffer lives through the attempt's submissions.
            unsafe {
                rec.linear_mmv_id_multi_paged_indirect(
                    dtype, arena_addr, slot_bytes, lut, qa, dact, sact, ids, n_used, lut_base,
                    x_per_slot, y, in_f, out_f, rows, args, args_off,
                )
            }
        }
        None => rec.linear_mmv_id_multi_paged(
            dtype, arena_addr, slot_bytes, lut, qa, dact, sact, ids, n_used, lut_base, x_per_slot,
            y, in_f, out_f, rows,
        ),
    }
}

/// Record one paged id-GEMV through the direct recorder method or, for a speculative handoff
/// layer, through the indirect twin reading the hit-check's args window (`indirect` is the args
/// buffer and byte offset when the layer's ids are hit-check gated; `None` on the ordinary path).
#[expect(
    clippy::too_many_arguments,
    reason = "forwards the paged id-GEMV operands unchanged to one of its two recorder forms"
)]
fn idm_multi_paged(
    rec: &Recorder<'_>,
    dtype: infr_core::DType,
    arena_addr: u64,
    slot_bytes: u32,
    lut: &dyn Buffer,
    ids: &dyn Buffer,
    n_used: usize,
    lut_base: usize,
    x: &dyn Buffer,
    x_per_slot: bool,
    y: &dyn Buffer,
    in_f: usize,
    out_f: usize,
    rows: usize,
    indirect: Option<(&dyn Buffer, u64)>,
) {
    match indirect {
        Some((args, args_off)) => {
            // SAFETY: the layer's `moe_paged_hit` was recorded earlier in this same recording and
            // wrote this layer slot's args triple (at the offset `spec_args_off` produced from
            // the same slot/dispatch indices) with grid dimensions derived from this call's shape;
            // the args buffer lives through the attempt's submissions.
            unsafe {
                rec.linear_native_id_multi_paged_indirect(
                    dtype, arena_addr, slot_bytes, lut, ids, n_used, lut_base, x, x_per_slot, y,
                    in_f, out_f, rows, args, args_off,
                )
            }
        }
        None => rec.linear_native_id_multi_paged(
            dtype, arena_addr, slot_bytes, lut, ids, n_used, lut_base, x, x_per_slot, y, in_f,
            out_f, rows,
        ),
    }
}
