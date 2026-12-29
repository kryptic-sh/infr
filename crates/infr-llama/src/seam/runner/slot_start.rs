//! Doing what the start of a turn asks of its slot: restore or zero the recurrent state, apply
//! the SWA ring's rewind guard and settle the position to prefill from.
use super::session_start::{Start, SwaRing, Turn, session_start};
use crate::Config;
use crate::seam::sc::DenoiseReq;
use crate::seam::weights::MtpDeltaCkpt;
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Buffer};
use infr_core::tensor::DType;

/// What settling a turn's start reads of the call and the slot, and the slot state it writes.
pub(super) struct SlotStartCtx<'a, 'r> {
    pub(super) be: &'a dyn Backend,
    pub(super) c: &'a Config,
    pub(super) req: Option<&'a crate::sampling::RequestCtx>,
    pub(super) prompt: &'a [u32],
    pub(super) denoise_req: &'a Option<DenoiseReq<'r>>,
    pub(super) max_ctx: usize,
    pub(super) kv_ring: bool,
    pub(super) ring_ubatch: usize,
    pub(super) k_fmt: DType,
    pub(super) kbufs: &'a [Box<dyn Buffer>],
    pub(super) vbufs: &'a [Box<dyn Buffer>],
    pub(super) cbufs: &'a [Vec<Box<dyn Buffer>>],
    pub(super) q4_ple_state: &'a Option<Box<dyn Buffer>>,
    pub(super) cached: &'a mut Vec<u32>,
    pub(super) written_end: &'a mut usize,
    pub(super) mtp_delta_ckpt: &'a mut Option<MtpDeltaCkpt>,
}

fn swa_ring(
    be: &dyn Backend,
    c: &Config,
    max_ctx: usize,
    kv_ring: bool,
    ring_ubatch: usize,
) -> SwaRing {
    SwaRing {
        max_ctx,
        window: c.swa_window,
        rows: (0..c.n_layer)
            .filter(|&l| kv_ring && c.is_swa_layer(l))
            .map(|l| crate::seam::kv_rows_at(c, l, max_ctx, true, ring_ubatch, be.kv_row_align()))
            .collect(),
    }
}

/// The position `settle_start` would choose for a non-denoise turn over `prompt` on `kv`,
/// without mutating `kv`.
pub fn preview_slot_start(
    be: &dyn Backend,
    c: &Config,
    kv: &crate::seam::SeamKv,
    prompt: &[u32],
) -> usize {
    let ring = swa_ring(be, c, kv.max_ctx, kv.kv_ring, kv.ubatch);
    let turn = Turn {
        cached: &kv.cached,
        prompt,
        denoise: false,
        unrewindable: c.has_unrewindable_state(),
        written_end: kv.written_end,
        snapshot: crate::seam::weights::delta_snapshot_len(&kv.mtp_delta_ckpt),
        ring: &ring,
    };
    let start = match session_start(turn) {
        Start::Reuse(s) | Start::Resume(s) => s,
        Start::Reset => 0,
    };
    if ring.keeps(start, kv.written_end) {
        start
    } else {
        0
    }
}

/// The position this turn prefills from, with the slot brought to it.
pub(super) fn settle_start(cx: SlotStartCtx<'_, '_>) -> AResult<usize> {
    let SlotStartCtx {
        be,
        c,
        req,
        prompt,
        denoise_req,
        max_ctx,
        kv_ring,
        ring_ubatch,
        k_fmt,
        kbufs,
        vbufs,
        cbufs,
        q4_ple_state,
        cached,
        written_end,
        mtp_delta_ckpt,
    } = cx;
    // The rings' geometry, for the rewind guard (`SwaRing::keeps`).
    let ring = swa_ring(be, c, max_ctx, kv_ring, ring_ubatch);
    let turn = Turn {
        cached,
        prompt,
        denoise: denoise_req.is_some(),
        unrewindable: c.has_unrewindable_state(),
        written_end: *written_end,
        snapshot: crate::seam::weights::delta_snapshot_len(mtp_delta_ckpt),
        ring: &ring,
    };
    let start = match session_start(turn) {
        Start::Reuse(start) => start,
        Start::Resume(p) => {
            let _gp = req.and_then(|r| r.gate_pass());
            // The slot describes nothing while the copy runs: a copy that fails after some layers
            // were restored leaves the state half snapshot, half live. With `cached` empty the next
            // turn zeroes instead of reusing it, and the snapshot — which a failed copy may also
            // have been read from mid-write — is dropped.
            cached.truncate(p);
            let kept = std::mem::take(cached);
            *written_end = 0;
            if let Err(e) = crate::seam::weights::restore_delta(
                be,
                kbufs,
                vbufs,
                q4_ple_state.as_deref(),
                mtp_delta_ckpt,
            ) {
                crate::seam::weights::invalidate_delta(mtp_delta_ckpt);
                return Err(e);
            }
            *cached = kept;
            *written_end = p;
            p
        }
        Start::Reset => {
            // Non-extending prompt (divergent / identical resend / first-ever call / empty
            // `cached`): the append-only recurrent state can't rewind to an arbitrary prefix, so
            // zero every recurrent layer's state and re-prefill from scratch. ALWAYS zero — a
            // stateful backend's warmup generation (CPU is a no-op, but Vulkan/Metal run a
            // throwaway "Hi") and `SeamKv::reset` both leave `cached` empty over dirty buffers.
            // `cached` is cleared first so a failed upload below cannot leave it claiming a
            // half-zeroed state.
            cached.clear();
            *written_end = 0;
            crate::seam::weights::invalidate_delta(mtp_delta_ckpt);
            zero_unrewindable_state(
                be,
                c,
                req,
                max_ctx,
                k_fmt,
                kbufs,
                vbufs,
                cbufs,
                q4_ple_state.as_deref(),
            )?;
            0
        }
    };
    // A rewind the SWA ring cannot serve (see `SwaRing::keeps`) falls back to a full re-prefill
    // (start = 0 — correctness over reuse; the full cache never hits this). Even a turn that
    // extends `cached` is checked. The recurrent-state arm above should never get here: it only
    // reuses a state whose `written_end` equals `cached.len()`, and then `SwaRing::keeps` holds
    // whenever `start` came from a ring that `cached` itself wrote. Should it ever, the state it
    // kept has consumed `start` tokens, so it is zeroed with the rest rather than read from 0.
    let start = if ring.keeps(start, *written_end) {
        start
    } else {
        debug_assert!(
            !c.has_unrewindable_state(),
            "the SWA ring refused a reuse the recurrent-state arm allowed"
        );
        if c.has_unrewindable_state() {
            cached.clear();
            *written_end = 0;
            crate::seam::weights::invalidate_delta(mtp_delta_ckpt);
            zero_unrewindable_state(
                be,
                c,
                req,
                max_ctx,
                k_fmt,
                kbufs,
                vbufs,
                cbufs,
                q4_ple_state.as_deref(),
            )?;
        }
        0
    };
    cached.truncate(start);
    // From position 0 every row is rewritten in order before anything reads it.
    if start == 0 {
        *written_end = 0;
    }
    // qwen35: every prefill step advances the DeltaNet state past `start`, and that cannot be
    // undone. What keeps an error return in between (a cancelled prefill, a failed submit) from
    // reusing that state is `written_end`: it is raised before each execute, so it ends up past
    // `cached.len()` and the reuse arm above refuses. Emptying `cached` until this call records
    // what it fed (the verify return and `drive`'s teardown) is a deliberate backstop to that.
    // The one effect of its own: with `cached` empty, the next call cannot take the
    // snapshot-resume arm either, so it re-prefills from zero rather than from the snapshot.
    if c.has_unrewindable_state() && denoise_req.is_none() {
        cached.clear();
    }

    Ok(start)
}

/// Zero every recurrent layer's state (`Config::recurrent_state_elems`) in `kbufs`/`vbufs` and
/// every V4 compressor state ring in `cbufs`, the start a turn that cannot reuse the state
/// prefills from (`Config::has_unrewindable_state`).
///
/// A V4 compressed cache is left as it is, because of the invariant the no-rewind rule keeps:
/// every ring row and compressed row a graph reads was written since the last reset, by the one
/// contiguous sequence `cached` describes (an extending turn reads the rows earlier turns of that
/// sequence wrote; every other turn resets first). Within that sequence a compressed row is read
/// only once its block is committed — the segment's `len` is the graph's widest visible count and
/// the attention masks each query row to its own `(pos+1)/ratio` — and a block pools only the
/// positions from its first to the one that completes it, every one written earlier in the
/// sequence (through the ring) or by this graph (its own rows). A position below 0 is not read
/// from any buffer: HCA reads none, and the overlapping CSA and LID compressors read block 0's
/// previous window as the sentinel, which `Op::GatherRows` writes from its fill (value 0, score
/// `-inf`) for a negative index, so no ring row stands in for it. Zeroing a cache would cost a
/// context-sized upload for nothing; zeroing the rings is cheap and makes a reset session's state
/// equal a fresh one's.
///
/// The uploads run in the request's turn on the GPU: this takes the step gate itself, so the
/// caller must not hold it (the gate is not reentrant).
#[expect(
    clippy::too_many_arguments,
    reason = "the state buffers of the three layer kinds, the geometry that sizes them and the request whose turn this is"
)]
fn zero_unrewindable_state(
    be: &dyn Backend,
    c: &Config,
    req: Option<&crate::sampling::RequestCtx>,
    max_ctx: usize,
    k_fmt: DType,
    kbufs: &[Box<dyn Buffer>],
    vbufs: &[Box<dyn Buffer>],
    cbufs: &[Vec<Box<dyn Buffer>>],
    q4_ple_state: Option<&dyn Buffer>,
) -> AResult<()> {
    let _gp = req.and_then(|r| r.gate_pass());
    if let (Some(buf), Some(elems)) = (q4_ple_state, crate::seam::q4_ple_state_elems(c)) {
        be.upload(buf, bytemuck::cast_slice(&vec![0f32; elems]))
            .map_err(|e| anyhow!("{e}"))?;
    }
    for l in 0..c.n_layer {
        let geometry = crate::seam::dsv4_comp_bufs(c, l, max_ctx, k_fmt);
        for (b, buf) in geometry.iter().zip(&cbufs[l]).filter(|(b, _)| b.ring) {
            be.upload(buf.as_ref(), bytemuck::cast_slice(&vec![0f32; b.elems]))
                .map_err(|e| anyhow!("{e}"))?;
        }
        if let Some((k_elems, v_elems)) = c.recurrent_state_elems(l) {
            be.upload(
                kbufs[l].as_ref(),
                bytemuck::cast_slice(&vec![0f32; k_elems]),
            )
            .map_err(|e| anyhow!("{e}"))?;
            be.upload(
                vbufs[l].as_ref(),
                bytemuck::cast_slice(&vec![0f32; v_elems]),
            )
            .map_err(|e| anyhow!("{e}"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "slot_start_tests.rs"]
mod tests;
