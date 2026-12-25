//! `MoePagerSession`'s demand path: residency of the experts a dispatch reads, their staging
//! through the ring, and the buffers, addresses and LUT windows the dispatch binds.

use super::*;

impl MoePagerSession {
    /// Whether `buf_id` (see [`buffer_identity`]) is a registered paged tensor of `role` — the
    /// adapter's per-`MoeFfn` dispatch check.
    pub fn is_paged(&self, role: Role, buf_id: usize) -> bool {
        self.regs
            .sources
            .get(&buf_id)
            .is_some_and(|(r, ..)| *r == role)
    }

    /// The shared upload ring / its per-half capacity (see the `ring` field's doc). The CURSOR
    /// into it lives with the adapter's per-execute stream state, not here.
    pub fn ring(&self) -> &dyn Buffer {
        self.ring.as_ref()
    }

    pub fn ring_half_bytes(&self) -> usize {
        self.ring_half_bytes
    }

    /// The LUT tape buffer every windowed dispatch binds (see the `tape` field's doc).
    pub fn tape(&self) -> &dyn Buffer {
        self.tape.as_ref()
    }

    /// Whether ALL `n_expert` experts of `buf_id`'s layer are resident in its pool — the
    /// no-readback inline gate for a small-m (decode) layer: when true, any routing the GPU
    /// picks is covered, so the host needs no routing knowledge at all. O(1): the layer is one
    /// block group of its pool, whose resident count the pager keeps (`Pager::group_is_resident`).
    /// `false` for an unregistered buffer, or an `n_expert` other than the layer registered with.
    pub fn all_resident(&self, buf_id: usize, n_expert: usize) -> bool {
        match self.regs.sources.get(&buf_id) {
            Some((_, pool, src, n)) if *n as usize == n_expert => {
                self.pools[*pool].pager.is_group_resident(src.layer_base)
            }
            _ => false,
        }
    }

    /// Recency upkeep for an inline-recorded (no-readback) layer, in one call: the layer's
    /// experts are touched as one group (`Pager::touch_group`), which leaves the pool exactly as
    /// an MRU touch of every one of them in id order would — the same hits counted and the same
    /// recency order — without the per-expert work. Callers gate on [`Self::all_resident`]; a
    /// layer that is not wholly resident is an error, and touches nothing. No uploads and no LUT
    /// mutation (the property that makes inline recording safe while earlier segments are still in
    /// flight).
    ///
    /// The upkeep is what keeps a layer used every token wholly resident: a miss elsewhere evicts
    /// the least recently used block, and without it a fully resident layer's experts would age
    /// from the moment it last missed, become the victims, and send the layer down the split path
    /// (a blocking readback) on its next token. It is not what makes the step safe to record —
    /// the batch opened here is closed by the next `begin_batch` on the pool before any touch, and
    /// the slots the window names are ordered against later copies by the adapter's barriers.
    pub fn touch_all_hits(&mut self, buf_id: usize, n_expert: usize) -> Result<()> {
        let (_, pool, src, n) = self
            .regs
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: touch on an unregistered buffer"))?;
        if *n as usize != n_expert {
            return Err(be(format!(
                "moe pager: touch of {n_expert} experts on a {n}-expert layer"
            )));
        }
        let layer_base = src.layer_base;
        let pager = &mut self.pools[*pool].pager;
        pager.begin_batch();
        if !pager.pager.touch_group(layer_base) {
            return Err(be(format!(
                "moe pager: touch_all_hits on layer base {layer_base}, which is not wholly \
                 resident (the all_resident gate was not checked)"
            )));
        }
        Ok(())
    }

    /// Open a touch batch on `buf_id`'s pool — call once per (layer, role) residency resolution,
    /// BEFORE the first [`Self::stage_role`] call of that batch (rotations re-call `stage_role`
    /// WITHIN the same batch; the epoch protection must span them).
    pub fn begin_batch(&mut self, buf_id: usize) -> Result<()> {
        let (_, pool, ..) = self
            .regs
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: begin_batch on an unregistered buffer"))?;
        self.pools[*pool].pager.begin_batch();
        Ok(())
    }

    /// Stage `local_ids`' residency for `buf_id`'s layer through `rec`-recorded ring→arena
    /// copies: hits are marked MRU, misses memcpy into the ring at `half_base + *cursor` and
    /// record the slot copy ([`GpuPager::touch_staged`]). Stops when the current ring half can't
    /// hold the next miss and returns how many ids were FULLY staged — the caller rotates the
    /// ring (submitting the recorder, fencing the half) and re-calls with the remainder; an
    /// expert's bytes are never split across a rotation. Progress is guaranteed: a half holds at
    /// least one slot of every pool (asserted at construction).
    ///
    /// Within-batch eviction safety (`infr_core::pager::Pager`'s invariant) holds across
    /// rotations: a rotation performs no touches, and every id staged earlier in this batch is
    /// MRU-protected from the batch's later touches exactly as in the one-shot path.
    /// `scan` selects the residency policy: `true` = the touch-all full-set sweep (batched
    /// prefill) → scan-resistant cold-end insertion; `false` = classic LRU (decode's routed-only
    /// readback path). See `infr_core::pager::Pager::touch_cold`.
    pub fn stage_role(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        half_base: usize,
        cursor: &mut usize,
        buf_id: usize,
        local_ids: &[u32],
        scan: bool,
    ) -> Result<usize> {
        let (pool_idx, stride, layer_base, bytes_arc) = {
            let (_, pool, src, n_expert) = self
                .regs
                .sources
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: stage on an unregistered buffer"))?;
            // Refused before anything is touched. On the host-backed path nothing else would
            // catch it: `layer_base + lid` past this layer's experts is a valid block of the NEXT
            // layer, which would be read and cached as if this layer had asked for it.
            if let Some(&lid) = local_ids.iter().find(|&&lid| lid >= *n_expert) {
                return Err(be(format!(
                    "moe pager: expert id {lid} out of range for a {n_expert}-expert layer"
                )));
            }
            let arc = match &src.bytes {
                ExpertBytes::Mmap(a) => Some(Arc::clone(a)),
                ExpertBytes::Host => None,
            };
            (*pool, src.stride_bytes, src.layer_base, arc)
        };
        let bank = bytes_arc.as_ref().map(expert_bytes);
        // Disjoint field borrows (the pool mutably, the ring by ref) — destructure once.
        let Self {
            pools,
            ring,
            ring_half_bytes,
            ..
        } = self;
        let Pool { pager, host, .. } = &mut pools[pool_idx];
        let half_bytes = *ring_half_bytes;
        debug_assert!(
            half_bytes >= pager.slot_bytes(),
            "ring half smaller than a slot (construction floor violated)"
        );
        for (i, &lid) in local_ids.iter().enumerate() {
            let id = layer_base + lid;
            if !pager.is_resident(id) && *cursor + pager.slot_bytes() > half_bytes {
                return Ok(i); // half full — caller rotates and continues from here
            }
            let ring_off = half_base + *cursor;
            // Everything that can be checked without the tier below is checked before the touch
            // (the id range above, the bank slice here); only producing the bytes goes into the
            // miss-only `fill`.
            *cursor += match bank {
                Some(bytes) => {
                    let off = lid as usize * stride;
                    let slice = bytes.get(off..off + stride).ok_or_else(|| {
                        be("moe pager: expert id out of range for this layer's bank")
                    })?;
                    pager.touch_staged(rec, ring.as_ref(), ring_off, id, scan, |dst| {
                        copy_block(slice, dst)
                    })?
                }
                None => {
                    let host = host
                        .as_ref()
                        .ok_or_else(|| be(format!("moe pager: expert {id} has no host tier")))?;
                    if host.caches() {
                        // Tier below, under the SAME insertion policy the arena above uses for this
                        // batch: a full-set prefill sweep inserts cold, a routed decode touch MRU.
                        // It sees only the arena's misses, as the dense path's tier below does.
                        let insert = if scan { Insert::Cold } else { Insert::Mru };
                        pager.touch_staged(rec, ring.as_ref(), ring_off, id, scan, |dst| {
                            copy_block(&host.pin(id, insert)?, dst)
                        })?
                    } else {
                        // Unified memory: nothing is cached below, so read the expert straight
                        // into the ring rather than through an arena that does not exist — one
                        // copy instead of the read-then-copy a host arena would cost.
                        pager.touch_staged(rec, ring.as_ref(), ring_off, id, scan, |dst| {
                            host.fill(id, dst).map(|_| ())
                        })?
                    }
                }
            };
        }
        Ok(local_ids.len())
    }

    /// Freeze `buf_id`'s layer LUT window — `n_expert` slot indices starting at its `layer_base`,
    /// copied from the pool's host mirror into the tape at `*tape_cursor` — and return the tape
    /// word offset the layer's dispatches pass as `lut_base` (`lut[base + local_id]`). Must be
    /// called AFTER every `stage_role` call for that (layer, role) batch completed (the
    /// within-batch LUT rule: the window must reflect every id the batch touched). Errors on
    /// tape overflow instead of wrapping — a wrapped window could alias one an in-flight segment
    /// still reads (the cursor only resets after a full drain; see the `tape` field's doc).
    pub fn lut_window(
        &mut self,
        tape_cursor: &mut usize,
        buf_id: usize,
        n_expert: usize,
    ) -> Result<u32> {
        let (_, pool, src, _) = self
            .regs
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: lut_window on an unregistered buffer"))?;
        if *tape_cursor + n_expert > self.tape_words {
            return Err(be(format!(
                "moe pager: LUT tape overflow ({} + {n_expert} > {} words) — one drain cycle \
                 recorded more layer windows than the tape holds",
                *tape_cursor, self.tape_words,
            )));
        }
        let window = self.pools[*pool]
            .pager
            .lut_words(src.layer_base as usize, n_expert);
        // The tape is session-owned Staging (persistently mapped) and the region written is
        // fresh this drain cycle — no in-flight reader can see a partial window.
        let base = as_vk_buf(self.tape.as_ref())?
            .mapped_ptr()
            .ok_or_else(|| be("pager LUT tape is not persistently mapped"))?;
        // SAFETY: `base` maps the tape's `tape_words` words, the check above keeps the `n_expert`
        // written inside them, `window` holds exactly that many, and both pointers are
        // word-aligned.
        unsafe {
            std::ptr::copy_nonoverlapping(
                window.as_ptr(),
                base.add(*tape_cursor * 4).cast::<u32>(),
                n_expert,
            );
        }
        let w = *tape_cursor as u32;
        *tape_cursor += n_expert;
        self.lut_windows += 1;
        Ok(w)
    }

    fn pool_of(&self, buf_id: usize) -> Result<&Pool> {
        let (_, pool, ..) = self
            .regs
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: arena/lut lookup on an unregistered buffer"))?;
        Ok(&self.pools[*pool])
    }

    /// The arena buffer `buf_id`'s pool dispatches against (callers gate on [`Self::is_paged`]
    /// first — this errors on an unregistered buffer).
    pub fn arena(&self, buf_id: usize) -> Result<&dyn Buffer> {
        Ok(self.pool_of(buf_id)?.pager.arena_buffer())
    }

    /// `buf_id`'s pool arena's 64-bit `VkDeviceAddress` — the base the paged kernels scale the LUT
    /// slot index onto (`arena_addr + slot * slot_bytes`). Passed to the shader as a push constant.
    pub fn arena_addr(&self, buf_id: usize) -> Result<u64> {
        Ok(self.pool_of(buf_id)?.pager.arena_addr())
    }

    /// `buf_id`'s pool per-slot byte stride — the multiplier the paged kernels apply to the LUT
    /// slot index (see [`Self::arena_addr`]).
    pub fn slot_bytes(&self, buf_id: usize) -> Result<usize> {
        Ok(self.pool_of(buf_id)?.slot_bytes)
    }

    /// [`Self::arena`]'s LUT twin.
    pub fn lut(&self, buf_id: usize) -> Result<&dyn Buffer> {
        Ok(self.pool_of(buf_id)?.pager.lut_buffer())
    }
}
