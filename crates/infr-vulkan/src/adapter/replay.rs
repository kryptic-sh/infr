//! The decode replay: the record-once command buffer a decode-eligible graph replays across tokens,
//! its streamed-weight slots and placement epoch, and the recording that builds it. `DecodeReplay`
//! itself stays in `adapter.rs`, and the eligibility checks are in `eligibility.rs`.

use super::*;

impl DecodeReplay {
    /// Replay the recording `n` times in one submit, or once in a submit a segment, and feed its
    /// time to decode's cap and to the pace of the cache it decoded into.
    pub(super) fn run(&self, be_: &VulkanBackend, bindings: &Bindings, n: usize) -> Result<()> {
        let took = if n == 1 {
            self.recorded.replay()?
        } else {
            self.recorded.replay_n(n)?
        };
        be_.observe_replay(took, n, self.recorded.dispatches());
        if let Some(cell) = self.pace(be_, bindings) {
            cell.set(crate::pacing::Pace {
                step_ns: u64::try_from(took.as_nanos()).unwrap_or(u64::MAX) / n as u64,
                depth: held_in_params(read_pos0(be_, self.params.as_ref())?)?,
            });
        }
        Ok(())
    }

    /// The pace of the cache this decodes into, kept on a device whose decode has a cap of its own
    /// and for a recording that can chain; `None` elsewhere, or where [`paced_cache`] found none.
    fn pace<'a>(
        &self,
        be_: &VulkanBackend,
        bindings: &'a Bindings,
    ) -> Option<&'a crate::pacing::PaceCell> {
        if !be_.shared.separate_decode_cap || self.ring.is_none() {
            return None;
        }
        let cache = bindings.get(self.paced_cache?)?;
        crate::buffer::as_vk_buf(cache).ok().map(|b| &b.pace)
    }

    /// How many of the `n` steps asked for may run in one submit over a cache holding `held` rows:
    /// under two, none may ([`crate::pacing::chain_steps`]). All of them on a device with one cap
    /// for every forward, which bounds them; on another, none without a pace, so that a decode
    /// this finds no cache for runs unchained and not unbounded.
    pub(super) fn chain_length(
        &self,
        be_: &VulkanBackend,
        bindings: &Bindings,
        held: usize,
        n: usize,
    ) -> usize {
        if !be_.shared.separate_decode_cap {
            return n;
        }
        let pace = self.pace(be_, bindings).and_then(|cell| cell.get());
        n.min(crate::pacing::chain_steps(pace, held))
    }
}

/// The KV cache a decode of `graph` keeps its pace with: the first one an attention that replays
/// reads (`Op::Attention` or `Op::MsaAttention`, the two `decode_refusal` counts as one).
pub(super) fn paced_cache(graph: &Graph) -> Option<TensorId> {
    graph.ops.iter().find_map(|op| match op {
        Op::Attention { k_cache, .. } | Op::MsaAttention { k_cache, .. } => Some(*k_cache),
        _ => None,
    })
}

/// The slot addresses a decode recording reads its streamed weights at
/// ([`record_decode_replay`]'s `slots`), and the placement epoch they were taken at.
struct StreamedSlots {
    /// `DensePagerSession::placement_epoch` when the addresses were read.
    epoch: u64,
    /// `buffer_identity(weight)` → its slot's arena byte address, for every streamed Linear weight
    /// of the graph.
    addrs: HashMap<usize, u64>,
}

/// The dense session's lock, held by a replay from its epoch check until it has completed.
type PlacementGuard<'a> = std::sync::MutexGuard<'a, Option<crate::pager::DensePagerSession>>;

/// How many times [`current_replay`] re-reads the placements before it gives up: a stale or
/// missing recording takes a staging pass, a recording, and the check that accepts it.
const REPLAY_PREPARE_ATTEMPTS: usize = 4;

/// Leave in `guard` a recording of `graph` that is valid for the current weight placements, making
/// one if there is none, and return the dense session's lock for the caller to hold across the
/// replay's submit and wait (`None` when no weight streams, and nothing to hold).
///
/// A dense streaming session reaches here only while its cache holds every block (`replays`).
/// The recording bakes each streamed weight's slot address, which stays right only while no
/// placement changes, so it carries the session's placement epoch and is checked against it, under
/// the session's lock, before every submit: a moved epoch drops it and records again, as a rebound
/// buffer does. Holding that lock until the replay completes is what keeps any `stage` call, for
/// this sequence or another, from landing between the check and the replay (the ordering argument
/// is on `DensePagerSession::stage`). Holding every block, nothing is ever evicted, so the epoch
/// moves only when a block is first placed or a placement is taken back.
///
/// Before recording, every streamed weight of the graph that is not resident yet (a decode that
/// starts on an empty cache, with no prefill before it) is staged in a forward of its own
/// ([`stage_for_replay`]); the addresses are then read without touching the pager.
///
/// A replayed step calls no `stage`, so it moves no recency and counts no hit. Recency decides
/// nothing while every block has a slot (there is no victim to choose), and the counters say what
/// they cover (`DensePagerSession::print_stats_if_enabled`).
///
/// `aliases` is the resident replacement map the caller holds for the whole recording and replay:
/// the recording resolves each promoted expert bank through it and carries its
/// revision, so a recording from another revision is refused by `replays` and dropped.
pub(super) fn current_replay<'a>(
    be_: &'a VulkanBackend,
    graph: &Graph,
    bindings: &Bindings,
    guard: &mut Option<DecodeReplay>,
    aliases: Option<&crate::pager::WeightAliases>,
) -> Result<Option<PlacementGuard<'a>>> {
    if !be_.dense_paged() {
        if guard.is_none() {
            *guard = Some(record_decode_replay(be_, graph, bindings, None, aliases)?);
        }
        return Ok(None);
    }
    if be_.take_dense_epoch_move()
        && let Some(sess) = be_
            .dense_pager()
            .lock()
            .expect("dense pager poisoned")
            .as_mut()
    {
        sess.force_epoch_move();
    }
    for _ in 0..REPLAY_PREPARE_ATTEMPTS {
        let placements = be_.dense_pager().lock().expect("dense pager poisoned");
        let sess = placements
            .as_ref()
            .ok_or_else(|| be("vulkan adapter: the dense streaming session went away"))?;
        let epoch = sess.placement_epoch();
        if guard.as_ref().is_some_and(|r| r.epoch == Some(epoch)) {
            return Ok(Some(placements));
        }
        let mut addrs = HashMap::new();
        let mut missing = Vec::new();
        for wid in streamed_linear_weights(sess, graph, bindings) {
            match sess.resident_addr(wid)? {
                Some(addr) => {
                    addrs.insert(wid, addr);
                }
                None => missing.push(wid),
            }
        }
        // Released before anything below takes it again: staging, and a recording's error path
        // (`forget_staged`).
        drop(placements);
        *guard = None;
        if missing.is_empty() {
            *guard = Some(record_decode_replay(
                be_,
                graph,
                bindings,
                Some(StreamedSlots { epoch, addrs }),
                aliases,
            )?);
        } else {
            stage_for_replay(be_, &missing)?;
        }
    }
    Err(be(format!(
        "vulkan adapter: the streamed weight placements kept changing over \
         {REPLAY_PREPARE_ATTEMPTS} attempts to record the decode replay"
    )))
}

/// Every streamed Linear weight `graph` reads, by `buffer_identity`, each once, in graph order.
fn streamed_linear_weights(
    sess: &crate::pager::DensePagerSession,
    graph: &Graph,
    bindings: &Bindings,
) -> Vec<usize> {
    let mut seen = std::collections::HashSet::new();
    graph
        .ops
        .iter()
        .filter_map(|op| match op {
            Op::Linear { weight, .. } => bindings.get(*weight),
            _ => None,
        })
        .map(crate::pager::buffer_identity)
        .filter(|&wid| sess.is_streamed(wid) && seen.insert(wid))
        .collect()
}

/// Stage the blocks of `wids` (streamed weights that are not resident) in a forward of their own,
/// before a decode recording reads them ([`current_replay`]). The copies go through
/// `DensePagerSession::stage` like a static forward's, with its barriers around each, and the
/// forward ends with a blocking submit, so they have run before the recording is replayed.
fn stage_for_replay(be_: &VulkanBackend, wids: &[usize]) -> Result<()> {
    let mut rec = Some(be_.recorder()?);
    let mut ps = PagedStream::default();
    for &wid in wids {
        if let Err(e) = stage_dense_linear(be_, &mut rec, &mut ps, wid) {
            return Err(abort_segment(be_, rec.take(), e));
        }
    }
    submit_wait(
        be_,
        rec.take().expect("segment always Some between stagings"),
    )?;
    ps.drain()
}

/// Every non-`Internal` tensor `bindings` supplies, with its buffer's identity: what a recording
/// resolves from `bindings` and freezes into its descriptors. Taken once, at record time.
fn recorded_bindings(
    scratch: &[Option<Box<dyn Buffer>>],
    bindings: &Bindings,
) -> Vec<(TensorId, BoundId)> {
    scratch
        .iter()
        .enumerate()
        .filter(|(_, s)| s.is_none())
        .filter_map(|(i, _)| {
            let id = TensorId(i as u32);
            bindings.get(id).map(|b| (id, bound_id(b)))
        })
        .collect()
}

/// The streamed Linear weights a recording made at `slots` has to find a slot address for: every
/// one `graph` reads, or none when nothing streams.
fn recorded_streamed_weights(
    be_: &VulkanBackend,
    graph: &Graph,
    bindings: &Bindings,
    slots: Option<&StreamedSlots>,
) -> std::collections::HashSet<usize> {
    match &slots {
        Some(_) => be_
            .dense_pager()
            .lock()
            .expect("dense pager poisoned")
            .as_ref()
            .map_or_default(|sess| streamed_linear_weights(sess, graph, bindings))
            .into_iter()
            .collect(),
        None => std::collections::HashSet::new(),
    }
}

/// Chained decode: when the graph ends in a device-side sampler (Argmax/Sample), log each
/// iteration's id into a host-visible ring so `execute_chain` reads the whole chunk in one go.
/// Records the logging dispatch into `rec` and returns the ring, or `None` for a graph with no
/// sampler. Only a self-advancing recording has one.
fn log_sampled_ids<'a>(
    be_: &VulkanBackend,
    graph: &Graph,
    rec: &Recorder<'_>,
    params: &dyn Buffer,
    buffer: impl Fn(TensorId) -> Result<&'a dyn Buffer>,
) -> Result<Option<Box<dyn Buffer>>> {
    graph
        .ops
        .iter()
        .find_map(|op| match op {
            Op::Argmax { dst, .. } | Op::Sample { dst, .. } => Some(*dst),
            _ => None,
        })
        .map(|dst| -> Result<Box<dyn Buffer>> {
            let dst_buf = buffer(dst)?;
            let rb = be_.alloc(64 * 4, BufferUsage::Readback)?;
            rec.id_log(params, dst_buf, rb.as_ref());
            if let Some((hist, prompt_len, seed_len)) = graph.ops.iter().find_map(|op| match op {
                Op::Penalties {
                    hist,
                    prompt_len,
                    seed_len,
                    ..
                } => Some((*hist, *prompt_len, *seed_len)),
                _ => None,
            }) {
                rec.hist_log(params, dst_buf, buffer(hist)?, prompt_len, seed_len);
            }
            Ok(rb)
        })
        .transpose()
}

/// Close the final segment (holds the trailing `id_log`) and assemble the recording. A discrete
/// GPU (a cap of 0) never split, so `segments` arrives empty and the result is a single-segment
/// [`RecordedCmd`] that replays in one submit. A failure to close frees the earlier segments.
fn close_recording(
    be_: &VulkanBackend,
    rec: Recorder<'_>,
    mut segments: Vec<crate::recorder::RecordedSegment>,
) -> Result<RecordedCmd> {
    match rec.end_segment() {
        Ok(seg) => segments.push(seg),
        Err(e) => {
            drop(RecordedCmd::from_segments(be_, segments));
            return Err(be(e.to_string()));
        }
    }
    Ok(RecordedCmd::from_segments(be_, segments))
}

#[cfg(test)]
thread_local! {
    /// Stops [`record_decode_replay`] on this test thread once the first position has passed its
    /// checks, before anything is recorded or run.
    pub(super) static TEST_STOP_AFTER_FIRST_POSITION: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Build the record-once decode replay: persistent scratch + params SSBO, one recording via the
/// `_dyn` (params-driven) kernels for the pos-dependent ops. Only called for a [`decode_eligible`]
/// graph.
///
/// `aliases` is the resident replacement map for promoted paged expert banks.
/// The recording bakes the buffers it resolves, so it takes the map — and stamps its
/// [`WeightAliases::revision`] into the recording — under the caller's read lock; a later install
/// moves the revision and `replays` refuses the tape. `None` when no alias exists, which is every
/// run that never promotes a layer.
///
/// The returned recording is replayed (not submitted here) — the caller updates `params` and
/// calls `replay()`.
///
/// `slots` is `Some` exactly when the model streams dense weights: every streamed Linear weight the
/// graph reads, at the slot address it is resident at (see [`current_replay`]). The Linear reads
/// the arena there, as `execute_static` does after staging, and no pager state changes. A streamed
/// weight missing from it is an error, never a read of the placeholder buffer.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn record_decode_replay(
    be_: &VulkanBackend,
    graph: &Graph,
    bindings: &Bindings,
    slots: Option<StreamedSlots>,
    aliases: Option<&crate::pager::WeightAliases>,
) -> Result<DecodeReplay> {
    let scratch = alloc_scratch(be_, graph)?;
    // `[pos, kv_len]` — Staging (host-visible mapped) so per-token `upload` is a plain memcpy.
    let params = be_.alloc(8, BufferUsage::Staging)?;
    let positions = graph
        .ops
        .iter()
        .find_map(|op| match op {
            Op::QkNormRope { positions, .. } | Op::Rope { positions, .. } => Some(*positions),
            _ => None,
        })
        .ok_or_else(|| be("vulkan adapter: eligible decode has no positions tensor"))?;
    // The first position the recording decodes, checked before `params` is seeded from it: a
    // self-advancing replay only counts up from there.
    let first = read_pos0(be_, resolve(&scratch, bindings, aliases, positions)?)?;
    let depth = replay_depth(graph);
    check_replay_depth(held_through(first)?, depth)?;
    #[cfg(test)]
    if TEST_STOP_AFTER_FIRST_POSITION.with(std::cell::Cell::get) {
        return Err(be(
            "test stop: the first position passed, and nothing was recorded",
        ));
    }
    // The depth the tape is recorded at: every layer's ladder step is chosen from it, and
    // `execute` records the tape again when the live count reaches another band.
    let record_kv_len = kv_len_at(first);
    let mut gqa: Vec<crate::kernels::DecodeGqa> = Vec::new();
    let epoch = slots.as_ref().map(|s| s.epoch);
    // Every streamed Linear weight the graph reads, taken under the session's lock once: the walk
    // below checks each Linear against it without locking again.
    let streamed = recorded_streamed_weights(be_, graph, bindings, slots.as_ref());
    let plan = infr_core::fusion::plan_fusions(graph, &fusion_cfg(be_));
    let fused_moe_add = fused_moe_add_map(&plan);
    let fused_shared_expert_add = fused_shared_expert_add_map(&plan);
    let fused_kv_write = plan.kv_write;
    let fused_add = plan.linear_add;
    let fused_add_rms_norm = plan.add_rms_norm;
    let fused_rmsnorm_act_quant = plan.rmsnorm_act_quant;
    let fused_softcap = plan.softcap;
    let fused_mla_kv = plan.mla_kv;
    let fused_indexer_kv = plan.indexer_kv;
    let fused_rope_gain = plan.rope_gain;
    let fused_indexer_mask = plan.indexer_mask;
    let mut skip_op = plan.skip;
    let folds = exl3_linear::Exl3Folds::plan(
        graph,
        be_.tuning().exl3_mmv_fuse_had,
        be_.cfg().kernels.vulkan.fuse_add,
        &fused_add_rms_norm,
    );
    // A streamed Linear's slot address; `None` for every other op.
    let streamed_addr = |op: &Op| -> Result<Option<u64>> {
        let (Some(slots), Op::Linear { weight, .. }) = (&slots, op) else {
            return Ok(None);
        };
        let wid = crate::pager::buffer_identity(resolve(&scratch, bindings, aliases, *weight)?);
        match slots.addrs.get(&wid) {
            Some(&addr) => Ok(Some(addr)),
            None if streamed.contains(&wid) => Err(be(
                "vulkan adapter: a decode recording reached a streamed weight that was not \
                 resident when its slot addresses were taken",
            )),
            None => Ok(None),
        }
    };

    let mut transient: Vec<Box<dyn Buffer>> = Vec::new();
    let mut dyn_args: Vec<DynAttnCtx> = Vec::new();
    let mut pool = ScratchPool::unplanned();
    // Watchdog splitter (mirrors `execute_static`): the GPU hang watchdog is armed per SUBMIT, so
    // recording the whole decode into ONE command buffer makes it one indivisible watchdog job —
    // fine on a discrete GPU (tens of ms) and fatal on a slow integrated one, where a big-model
    // decode step in a single submit exceeds the ~2 s TDR budget and hard-lasts the device. The cap
    // (0 = unlimited, the discrete default) bounds the dispatches per segment; each segment becomes
    // a SEPARATE submit at replay (`RecordedCmd::replay`) so the watchdog sees several short jobs
    // instead of one long one. This preserves the `_dyn`/params/ring decode semantics exactly — the
    // identical dispatch stream is just distributed across command buffers, with a seeded global
    // barrier at each continuation segment's head carrying the cross-segment ordering.
    let limits = decode_recording_limits(be_);
    let mut segments: Vec<crate::recorder::RecordedSegment> = Vec::new();
    let mut rec = be_.recorder_persistent()?;
    let mut tap = ForwardTap::open(graph);
    // Device-side position stream: seed params to [first-1, first] and record a one-thread
    // increment FIRST — every replay self-advances and the host never writes pos/params again
    // (no dyn kernel reads the `positions` buffer; they all read params). INFR_GPU_POS=0
    // keeps the per-replay host read_pos0 + params upload instead (A/B).
    let self_advancing = be_.cfg().kernels.vulkan.gpu_pos;
    // `Recorder` implements `Drop`, while a closed `RecordedSegment` is only freed once it is
    // inside a `RecordedCmd`, so every error from here on must tear both down (see `abort_segment`)
    // rather than leak a closed segment's command buffer and descriptor pools. Hence one fallible
    // block.
    let recorded_ops = (|| -> Result<Option<Box<dyn Buffer>>> {
        if self_advancing {
            let mut pbytes = [0u8; 8];
            pbytes[0..4].copy_from_slice(&first.wrapping_sub(1).to_le_bytes());
            pbytes[4..8].copy_from_slice(&first.to_le_bytes());
            be_.upload(params.as_ref(), &pbytes)?;
            // Cross-iteration fence for the chained decode (replay_n submits this recording n times
            // back-to-back): orders iteration i's tail writes (sampled id, id_log) before iteration
            // i+1's head reads (params_advance, EmbedGather). One extra barrier per token — noise.
            rec.global_barrier();
            rec.params_advance(params.as_ref());
        }
        let mode = RopeMode::Dynamic(params.as_ref());
        let mut mmv_memo: Option<MmvMemo> = None;
        for (op_idx, op) in graph.ops.iter().enumerate() {
            if skip_op.contains(&op_idx) {
                continue;
            }
            // A recording that has failed is given up before the next op is lowered.
            rec.take_failure()?;
            precision_begin(
                be_.precision_log(),
                graph,
                op_idx,
                &fused_kv_write,
                &fused_mla_kv,
                &fused_indexer_kv,
            );
            // Split BETWEEN ops, never inside one (a single op can lower to several dispatches sharing
            // transient scratch whose ordering is per-recorder): once the current segment reaches the
            // cap, close it and open a fresh persistent recorder. Its leading `seed_barrier` seeds the
            // cross-segment RAW/WAR ordering that per-recorder hazard tracking (which starts empty)
            // can't otherwise see — every layer reads the residual stream a prior segment wrote. A cap of
            // 0 (discrete) never trips this — ONE segment, byte-identical to the record-once fast path.
            if limits.cut(rec.dispatches(), rec.work_ns(), 0).is_some() {
                let fresh = be_.recorder_persistent()?;
                fresh.seed_barrier();
                let old = std::mem::replace(&mut rec, fresh);
                gqa.extend(old.take_gqa_decisions());
                segments.push(old.end_segment().map_err(|e| be(e.to_string()))?);
            }
            let wsub = streamed_addr(op)?;
            // A promoted paged expert bank resolves through `aliases` here
            // exactly as the static arm does, so a recording made after the pager retires reads
            // the resident bank rather than the small placeholder.
            if lower_e2b_gate(
                graph,
                op_idx,
                op,
                &rec,
                &scratch,
                bindings,
                wsub.is_some(),
                aliases,
            )? {
                if let Some(t) = &tap {
                    t.skipped(&[op_idx, op_idx + 1], "fused into e2b_gate");
                }
                skip_op.insert(op_idx + 1);
                continue;
            }
            let buffer = |id| resolve(&scratch, bindings, aliases, id);
            let fusions = TapFusions {
                kv_write: &fused_kv_write,
                add: &fused_add,
                add_rms_norm: &fused_add_rms_norm,
                rmsnorm_act_quant: &fused_rmsnorm_act_quant,
                softcap: &fused_softcap,
                moe_add: &fused_moe_add,
                shared_expert_add: &fused_shared_expert_add,
                mla_kv: &fused_mla_kv,
                indexer_kv: &fused_indexer_kv,
                rope_gain: &fused_rope_gain,
                indexer_mask: &fused_indexer_mask,
                folds: &folds,
            };
            // The e2b gate above takes its pair before this, so it is reported there.
            if wsub.is_some() {
                // The bound weight is the placeholder: the op reads the arena.
                if let Some(t) = &tap {
                    fusions.skip_unit(t, op_idx, "a streamed weight");
                }
            } else {
                crate::op_tap::before(&mut tap, be_, &rec, || fusions.unit(op_idx), buffer)?;
            }
            lower_op(
                LowerCtx {
                    be_,
                    graph,
                    folds: &folds,
                    op_idx,
                    rec: &rec,
                    scratch: &scratch,
                    bindings,
                    fused_kv_write: &fused_kv_write,
                    fused_add: &fused_add,
                    fused_add_rms_norm: &fused_add_rms_norm,
                    fused_rmsnorm_act_quant: &fused_rmsnorm_act_quant,
                    fused_softcap: &fused_softcap,
                    fused_moe_add: &fused_moe_add,
                    fused_shared_expert_add: &fused_shared_expert_add,
                    fused_mla_kv: &fused_mla_kv,
                    fused_indexer_kv: &fused_indexer_kv,
                    fused_rope_gain: &fused_rope_gain,
                    fused_indexer_mask: &fused_indexer_mask,
                    mode: &mode,
                    live_kv_len: record_kv_len,
                    transient: &mut transient,
                    dyn_args: &mut dyn_args,
                    pool: &mut pool,
                    mmv_memo: &mut mmv_memo,
                    wsub,
                    aliases,
                },
                op,
            )?;
            if let Some(t) = &mut tap {
                t.after(&rec, buffer)?;
            }
        }
        be_.precision_end();
        for c in dyn_args.drain(..) {
            transient.extend([c.args, c.pm, c.pl, c.pacc]);
        }
        pool.drain_into(&mut transient);
        Ok(if self_advancing {
            log_sampled_ids(be_, graph, &rec, params.as_ref(), |id| {
                resolve(&scratch, bindings, aliases, id)
            })?
        } else {
            None
        })
    })();
    let ring = match recorded_ops {
        Ok(ring) => ring,
        Err(e) => {
            drop(crate::recorder::RecordedCmd::from_segments(be_, segments));
            return Err(abort_segment(be_, Some(rec), e));
        }
    };
    gqa.extend(rec.take_gqa_decisions());
    let recorded = close_recording(be_, rec, segments)?;
    let bound = recorded_bindings(&scratch, bindings);
    // The alias revision this tape resolved its expert banks at (0 when none exist): `replays`
    // refuses it once an install moves the map past it.
    let aliases_rev = aliases.map_or(0, crate::pager::WeightAliases::revision);
    be_.shared
        .decode_recordings
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(DecodeReplay {
        bound,
        scratch,
        params,
        self_advancing,
        ring,
        positions,
        recorded,
        paced_cache: paced_cache(graph),
        epoch,
        aliases_rev,
        gqa,
        submit_cap: limits.dispatch_cap,
        tap,
        _transient: transient,
        depth,
    })
}
