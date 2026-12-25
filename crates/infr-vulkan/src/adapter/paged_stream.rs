//! The paged-weight staging ring (`PagedStream`), which streams pager-resident weights into the
//! ambient segment, and the dense-weight and expert-window stagers on it.

use super::*;

/// Host side of the paged-MoE execution stream, per `execute_static` call: the pipelined
/// in-flight segments plus the cursors into the session's upload ring and LUT tape (the buffers
/// live on `MoePagerSession`; every call ends fully drained, so cursors start at zero).
///
/// Ring rotation (`rotate_stream`): when the current ring half can't hold a miss, the ambient
/// recorder is submitted WITHOUT waiting (`Recorder::finish_nowait`) and staging continues into
/// the other half — the CPU's expert memcpys overlap the GPU's execution of the segment just
/// submitted. Before reusing a half, its previous segment's fence is waited (`pending`), which
/// is the whole ring-region-lifetime story: a region is never rewritten until the recording that
/// read it has fully executed.
#[derive(Default)]
pub(super) struct PagedStream {
    /// Per-ring-half in-flight segment (the one whose recorded copies read that half).
    pending: [Option<crate::recorder::PendingSegment>; 2],
    /// Which ring half `cursor` allocates from.
    half: usize,
    /// Bytes used in the current half.
    cursor: usize,
    /// Words used in the session's LUT tape (reset only after full drains — `sync_stream`).
    tape_cursor: usize,
}

impl PagedStream {
    pub(super) fn drain(&mut self) -> Result<()> {
        for p in &mut self.pending {
            if let Some(s) = p.take() {
                s.wait()?;
            }
        }
        Ok(())
    }
}

/// Submit the ambient segment without waiting and rotate to the other ring half (fencing out its
/// previous occupant) — the pipelined flush `PagedStream`'s doc describes. The fresh recorder
/// opens with `seed_barrier`: hazard tracking is per-recorder, so ordering against the in-flight
/// segment (pooled-scratch reuse, arena-slot rewrites vs its reads) must be seeded explicitly.
fn rotate_stream<'a>(
    be_: &'a VulkanBackend,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
) -> Result<()> {
    close_and_continue(be_, rec, |seg| {
        be_.note_segment_cut(crate::SegmentCut::Rotation);
        ps.pending[ps.half] = Some(seg);
        ps.half ^= 1;
        ps.cursor = 0;
        if let Some(prev) = ps.pending[ps.half].take() {
            prev.wait()?;
        }
        Ok(())
    })
}

/// Blocking submit of the ambient segment + full stream drain — the ONE
/// remaining host sync on the paged path, paid only by a small-m layer whose expert set is not
/// fully resident (its router ids must be read back before its GEMVs can be staged). Both ring
/// halves and the whole tape are reusable afterwards, and so are the background fills' staging
/// slots whose copies went into this segment or an earlier one (`MoePagerSession::fills_copied`).
pub(super) fn sync_stream<'a>(
    be_: &'a VulkanBackend,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
) -> Result<()> {
    let last = rec.take().expect("segment always Some between ops");
    let serial = last.serial();
    submit_wait(be_, last)?;
    be_.note_segment_cut(crate::SegmentCut::Drain);
    ps.drain()?; // fences already signaled (see below) — releases their transient objects
    ps.cursor = 0;
    ps.tape_cursor = 0;
    if let Some(sess) = be_.moe_pager().lock().expect("moe pager poisoned").as_mut() {
        // The waited segment opens with a global barrier over everything submitted before it
        // (a continuation segment) or is the forward's first (everything earlier was waited), so
        // its completion means every recording up to `last` completed.
        sess.fills_copied(serial);
    }
    *rec = Some(be_.recorder()?);
    Ok(())
}

/// Ensure a streamed dense Linear weight (`wid` — see `pager::buffer_identity`) is resident,
/// staging a miss through the session ring into the ambient segment and rotating the stream
/// (pipelined `finish_nowait` + fenced ring-half swap, exactly `rotate_stream`'s contract) when
/// the current half can't hold it. Returns the resident slot's arena base BYTE address for the
/// streamed dispatch (see `DensePagerSession::stage`, which also records the arena barriers around
/// a copy, and only around a copy). Progress is guaranteed: a ring half holds at least the largest
/// pool slot (asserted at session construction).
pub(super) fn stage_dense_linear<'a>(
    be_: &'a VulkanBackend,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
    wid: usize,
) -> Result<u64> {
    loop {
        let staged = {
            let mut guard = be_.dense_pager().lock().expect("dense pager poisoned");
            let sess = guard
                .as_mut()
                .expect("dense streamed execution requires a session");
            let half_base = ps.half * sess.ring_half_bytes();
            sess.stage(
                rec.as_ref().expect("segment always Some between ops"),
                half_base,
                &mut ps.cursor,
                wid,
            )?
        };
        match staged {
            Some(arena_addr) => return Ok(arena_addr),
            None => rotate_stream(be_, rec, ps)?,
        }
    }
}

/// Stage one whole MoE layer's expert banks into the next ring half for a non-LUT prefill
/// dispatch, returning its per-role dispatch addresses — or `None` when the layer cannot take the
/// whole-layer A/B path (the ring is not device-local host-visible, or the layer's banks do not fit
/// one half), leaving the caller on the per-expert ring/LUT path.
///
/// The layer is written directly into the mapped ReBAR half, read by the non-LUT kernels through
/// its 64-bit device address, and `ExpertBytes::Host` layers read one expert at a time through the
/// pool's host tier into the mapping, preserving the bounded-RAM host path. Rotation
/// (`rotate_stream`) runs first only when the open segment has recorded work to submit: it submits
/// that segment without waiting and switches halves, waiting only for the recording that last read
/// the half being overwritten, so the GPU executes the previous layer while this one's bytes are
/// written. With an empty recorder and an idle current half no rotation (and no empty submit) is
/// needed; a pending reader of the current half is waited in place before overwriting it.
pub(super) fn stage_whole_layer<'a>(
    be_: &'a VulkanBackend,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
    roles: crate::pager::LayerRoles,
    n_expert: usize,
) -> Result<Option<crate::pager::WholeLayerBank>> {
    // Resolve the layer's layout and ring half size under the session lock, then release it:
    // `rotate_stream` can relock the pager (on a submit failure) and must not run under the lock.
    let (layout, half_bytes) = {
        let guard = be_.moe_pager().lock().expect("moe pager poisoned");
        let sess = guard.as_ref().expect("paged execution requires a session");
        let Some(layout) = sess.whole_layer_layout(roles, n_expert)? else {
            return Ok(None);
        };
        (layout, sess.ring_half_bytes())
    };
    let rec_has_work = rec
        .as_ref()
        .expect("segment always Some between ops")
        .total_dispatches()
        > 0;
    if rec_has_work {
        rotate_stream(be_, rec, ps)?;
    } else if let Some(prev) = ps.pending[ps.half].take() {
        prev.wait()?;
    }
    let bank = {
        let mut guard = be_.moe_pager().lock().expect("moe pager poisoned");
        let sess = guard.as_mut().expect("paged execution requires a session");
        sess.stage_whole_layer(ps.half, &layout)?
    };
    // The open segment's dispatches read this half directly, so a later per-expert staging in the
    // same half must rotate first: `stage_role` treats the half as full and calls `rotate_stream`.
    ps.cursor = half_bytes;
    Ok(Some(bank))
}

/// Stage `ids` (layer-LOCAL) of `buf_id`'s role — recorded ring→arena copies for the misses,
/// rotating the stream whenever the ring half fills (`MoePagerSession::stage_role` never splits
/// one expert across a rotation, so progress per iteration is guaranteed) — then freeze the
/// layer's LUT window in the tape and return its word base. `ids` empty = residency already
/// guaranteed by the caller (`touch_all_hits`); only the window is written.
pub(super) fn stage_and_window<'a>(
    be_: &'a VulkanBackend,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
    buf_id: usize,
    ids: &[u32],
    n_expert: usize,
    scan: bool,
) -> Result<u32> {
    // One epoch batch per (layer, role) — spans ring rotations (the epoch, not LRU position, is
    // what protects this batch's earlier ids from its later misses on the cold-insert path).
    {
        let mut guard = be_.moe_pager().lock().expect("moe pager poisoned");
        let sess = guard.as_mut().expect("paged execution requires a session");
        sess.begin_batch(buf_id)?;
    }
    let mut start = 0;
    while start < ids.len() {
        let done = {
            let mut guard = be_.moe_pager().lock().expect("moe pager poisoned");
            let sess = guard.as_mut().expect("paged execution requires a session");
            let half_base = ps.half * sess.ring_half_bytes();
            sess.stage_role(
                rec.as_ref().expect("segment always Some between ops"),
                half_base,
                &mut ps.cursor,
                buf_id,
                &ids[start..],
                scan,
            )?
        };
        start += done;
        if start < ids.len() {
            rotate_stream(be_, rec, ps)?;
        }
    }
    let mut guard = be_.moe_pager().lock().expect("moe pager poisoned");
    let sess = guard.as_mut().expect("paged execution requires a session");
    sess.lut_window(&mut ps.tape_cursor, buf_id, n_expert)
}
