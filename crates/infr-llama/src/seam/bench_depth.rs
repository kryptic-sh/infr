//! The depth a bench fills once and goes back to before each rep.
//!
//! An append-only KV cache goes back by truncating the token list. Recurrent state, wrapped
//! sliding-window rings and DeepSeek V4's compressor rings cannot: a rep overwrites them, so they
//! are copied once after the fill and copied back before each rep. Only `infr bench` calls this:
//! generation and the server never restore a snapshot of it.

use super::recurrent_ckpt::{MtpDeltaCkpt, invalidate_delta, restore_delta, snapshot_delta};
use super::session_state::SeamKv;
use crate::Config;
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Buffer};

/// How one bench cell brings its slot back to `depth` rows.
pub(super) struct BenchDepth {
    depth: usize,
    way: Way,
    /// This cell has filled the slot to `depth`, so its token list can be truncated there.
    filled: bool,
}

enum Way {
    /// Reset and prefill the whole depth before every rep.
    Refill,
    /// Drop the rows past the depth from the token list.
    Truncate,
    /// Copy the state after the first fill, and copy it back before every later rep.
    Snapshot,
    Restore(Box<DepthSnapshot>),
}

/// One ring buffer of a slot.
#[derive(Clone, Copy)]
enum RingBuffer {
    /// A window layer's K cache.
    K(usize),
    /// Its V cache.
    V(usize),
    /// One of a DeepSeek V4 layer's compressor state rings. Its compressed block caches are not
    /// rings: a rep writes only the blocks it completes, past the ones the depth holds.
    Compressor { layer: usize, index: usize },
}

impl RingBuffer {
    fn layer(self) -> usize {
        match self {
            Self::K(l) | Self::V(l) | Self::Compressor { layer: l, .. } => l,
        }
    }
}

/// The state at the depth that a rep overwrites, and the slot's record of it.
struct DepthSnapshot {
    recurrent: Option<MtpDeltaCkpt>,
    /// Every ring a rep can overwrite, with its copy.
    rings: Vec<(RingBuffer, Box<dyn Buffer>)>,
    cached: Vec<u32>,
    written_end: usize,
}

/// The device memory a new allocation may take, or `None` on a backend without a room of its own
/// (CPU, Metal), where the allocation's own failure is the only limit.
fn room_for_snapshot(be: &dyn Backend) -> Option<u64> {
    be.memory()
        .map(|m| m.alloc_room().saturating_add(m.reclaimable()))
}

/// Whether the session's weights are all resident. A paged or streamed model places weights in
/// whatever room is left, which a copy would take from it.
fn resident_weights(be: &dyn Backend) -> bool {
    !be.dense_paged() && be.memory().is_none_or(|m| m.moe_paged_layers().is_empty())
}

impl BenchDepth {
    /// A `pg` turn with no prompt tokens asks for the depth's own prompt again. A recurrent
    /// state cannot continue from there, so no copy would serve it; the other models refill
    /// for it too.
    pub(super) fn new(cfg: &Config, depth: usize, pg: Option<(usize, usize)>) -> Self {
        let way = if depth == 0 || pg.is_some_and(|(p, _)| p == 0) {
            Way::Refill
        } else if cfg.can_truncate_to_depth() {
            Way::Truncate
        } else if cfg.diffusion_gemma {
            Way::Refill
        } else {
            Way::Snapshot
        };
        Self {
            depth,
            way,
            filled: false,
        }
    }

    /// A cell that refills before every rep, for tests to compare the others with.
    #[cfg(test)]
    pub(super) fn refill(depth: usize) -> Self {
        Self {
            depth,
            way: Way::Refill,
            filled: false,
        }
    }

    /// Whether every rep prefills the depth again.
    #[cfg(test)]
    pub(super) fn refills(&self) -> bool {
        matches!(self.way, Way::Refill)
    }

    /// Whether the reps restore a copy of the state.
    #[cfg(test)]
    pub(super) fn restores(&self) -> bool {
        matches!(self.way, Way::Restore(_))
    }

    /// Make the copy one [`restore_delta`] refuses.
    #[cfg(test)]
    pub(super) fn spoil_the_copy(&mut self) {
        if let Way::Restore(snapshot) = &mut self.way {
            invalidate_delta(&mut snapshot.recurrent);
        }
    }

    /// Bring the slot to the depth before a rep: truncate it or restore the copy, else reset it
    /// and `fill` it, taking the copy after the first fill where the cell restores one. `host` is
    /// what `fill` runs on and `backend` its backend. A depth of zero only resets.
    pub(super) fn back_to_depth<H>(
        &mut self,
        cfg: &Config,
        host: &mut H,
        backend: fn(&H) -> &dyn Backend,
        state: &mut Option<SeamKv>,
        fill: impl FnOnce(&mut H, &mut Option<SeamKv>) -> AResult<()>,
    ) -> AResult<()> {
        if let Some(kv) = state.as_mut() {
            match &self.way {
                Way::Truncate if self.filled && kv.cached_len() >= self.depth => {
                    kv.truncate_to(self.depth);
                    return Ok(());
                }
                Way::Restore(snapshot) => return kv.restore_depth(backend(host), snapshot),
                Way::Truncate | Way::Refill | Way::Snapshot => {}
            }
            kv.reset();
        }
        if self.depth == 0 {
            return Ok(());
        }
        fill(host, state)?;
        self.filled = true;
        if let (Way::Snapshot, Some(kv)) = (&self.way, state.as_ref()) {
            self.way = copy_state(kv, backend(host), cfg);
        }
        Ok(())
    }
}

/// The way on from a slot just filled to the depth: restoring a copy of it, where the weights are
/// resident and the room holds the copy beside everything the timed reps still allocate, else
/// refilling.
fn copy_state(kv: &SeamKv, be: &dyn Backend, cfg: &Config) -> Way {
    if !resident_weights(be) {
        tracing::info!("bench: paged or streamed weights, so every rep prefills the depth");
        return Way::Refill;
    }
    let need = kv.room_for_depth_snapshot(be, cfg);
    if let Some(room) = room_for_snapshot(be).filter(|&room| room < need) {
        tracing::info!(
            need,
            room,
            "bench: no room to copy the state, so every rep prefills the depth"
        );
        return Way::Refill;
    }
    match kv.snapshot_depth(be, cfg) {
        Ok(snapshot) => {
            tracing::debug!(
                bytes = kv.depth_snapshot_bytes(be, cfg),
                "bench: copied the state at the depth"
            );
            Way::Restore(Box::new(snapshot))
        }
        Err(e) => {
            tracing::info!("bench: copying the state failed, so every rep prefills: {e:#}");
            Way::Refill
        }
    }
}

impl SeamKv {
    /// The rings a rep can overwrite ahead of the next one's reads: each window layer's K and V
    /// where the ring holds fewer rows than the slot (a layer with a row per position keeps them,
    /// since a rep writes past the depth only), and every V4 compressor ring.
    fn overwritten_rings(&self, be: &dyn Backend, cfg: &Config) -> Vec<RingBuffer> {
        let mut rings = Vec::new();
        for layer in 0..cfg.n_layer {
            let wraps = cfg.is_swa_layer(layer)
                && cfg.has_own_kv(layer)
                && !cfg.is_recurrent_layer(layer)
                && crate::seam::kv_rows_at(
                    cfg,
                    layer,
                    self.max_ctx,
                    self.kv_ring,
                    self.ubatch,
                    be.kv_row_align(),
                ) < self.max_ctx;
            if wraps {
                rings.extend([RingBuffer::K(layer), RingBuffer::V(layer)]);
            }
            let geometry = crate::seam::dsv4_comp_bufs(cfg, layer, self.max_ctx, self.k_fmt);
            rings.extend(
                geometry
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| b.ring)
                    .map(|(index, _)| RingBuffer::Compressor { layer, index }),
            );
        }
        rings
    }

    fn ring_buffer(&self, at: RingBuffer) -> &dyn Buffer {
        match at {
            RingBuffer::K(layer) => self.kbufs[layer].as_ref(),
            RingBuffer::V(layer) => self.vbufs[layer].as_ref(),
            RingBuffer::Compressor { layer, index } => self.cbufs[layer][index].as_ref(),
        }
    }

    /// Bytes the device commits for one copy of the state a rep overwrites: the recurrent state
    /// and the rings, each buffer whole. None of them grows with the depth.
    fn depth_snapshot_bytes(&self, be: &dyn Backend, cfg: &Config) -> u64 {
        let rings: u64 = self
            .overwritten_rings(be, cfg)
            .into_iter()
            .map(|at| {
                be.kv_alloc_cost()
                    .committed(self.ring_buffer(at).len_bytes() as u64)
            })
            .sum();
        rings + recurrent_bytes(be, cfg)
    }

    /// The room the copy needs: itself, and what the slot's fit holds back for the timed reps,
    /// which the copy must not take: the activations, the pipelines and descriptors after the
    /// cache, and the decode loop's own copy of the recurrent state where it has none yet.
    pub(super) fn room_for_depth_snapshot(&self, be: &dyn Backend, cfg: &Config) -> u64 {
        let pending = if self.mtp_delta_ckpt.is_none() {
            recurrent_bytes(be, cfg)
        } else {
            0
        };
        self.depth_snapshot_bytes(be, cfg)
            .saturating_add(pending)
            .saturating_add(crate::seam::dense_act_reserve_with_kv(
                cfg,
                self.max_ctx,
                self.ubatch,
                self.kv_ring,
                self.k_fmt,
                self.v_fmt,
            ))
            .saturating_add(be.memory().map_or(0, |m| m.post_kv_reserve()))
    }

    fn snapshot_depth(&self, be: &dyn Backend, cfg: &Config) -> AResult<DepthSnapshot> {
        let mut recurrent = None;
        snapshot_delta(
            be,
            cfg,
            &self.kbufs,
            &self.vbufs,
            self.q4_ple_state.as_deref(),
            &mut recurrent,
            self.cached.len(),
        )?;
        let rings = self
            .overwritten_rings(be, cfg)
            .into_iter()
            .map(|at| {
                let src = self.ring_buffer(at);
                let dst = be
                    .alloc_kv(src.len_bytes(), at.layer())
                    .map_err(|e| anyhow!("{e}"))?;
                be.copy_buffer(src, dst.as_ref(), src.len_bytes())
                    .map_err(|e| anyhow!("{e}"))?;
                Ok((at, dst))
            })
            .collect::<AResult<_>>()?;
        Ok(DepthSnapshot {
            recurrent,
            rings,
            cached: self.cached.clone(),
            written_end: self.written_end,
        })
    }

    fn restore_depth(&mut self, be: &dyn Backend, snapshot: &DepthSnapshot) -> AResult<()> {
        // The slot records nothing until every copy has landed.
        self.cached.clear();
        self.written_end = 0;
        invalidate_delta(&mut self.mtp_delta_ckpt);
        let restored = restore_delta(
            be,
            &self.kbufs,
            &self.vbufs,
            self.q4_ple_state.as_deref(),
            &snapshot.recurrent,
        )?;
        let want = snapshot.recurrent.as_ref().map(|_| snapshot.cached.len());
        if restored != want {
            return Err(anyhow!(
                "the copy of the recurrent state holds {restored:?} tokens, not the depth's {want:?}"
            ));
        }
        for (at, src) in &snapshot.rings {
            be.copy_buffer(src.as_ref(), self.ring_buffer(*at), src.len_bytes())
                .map_err(|e| anyhow!("{e}"))?;
        }
        self.cached.clone_from(&snapshot.cached);
        self.written_end = snapshot.written_end;
        Ok(())
    }
}

/// Bytes the device commits for one copy of every recurrent layer's state.
fn recurrent_bytes(be: &dyn Backend, cfg: &Config) -> u64 {
    let committed = |bytes: usize| be.kv_alloc_cost().committed(bytes as u64);
    (0..cfg.n_layer)
        .filter_map(|l| crate::seam::kv_recurrent_alloc_bytes(cfg, l))
        .map(|(k, v)| committed(k) + committed(v))
        .sum()
}
