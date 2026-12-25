//! `MoePagerSession`'s construction, its layers' registration and the promotion of a layer out of
//! the pager.

use super::*;

impl MoePagerSession {
    pub fn new(vk: &VulkanBackend, layout: MoePagerLayout) -> Result<Self> {
        let mut pools = Vec::with_capacity(layout.pools.len());
        let mut max_slot = 4usize;
        let trace = TraceFile::for_config(vk.cfg().paging.trace.as_deref())?;
        for spec in &layout.pools {
            // MoE pools are pointer-addressed (`bufferDeviceAddress`) — no per-arena SSBO cap.
            let mut pager = GpuPager::new(vk, layout.n_blocks, spec.n_slots, spec.slot_bytes)?;
            if let Some(t) = &trace {
                let label = format!("moe {}/{}B", spec.role.name(), spec.slot_bytes);
                if let Some(h) = &spec.host {
                    h.trace_to(t, format!("{label} host"), layout.n_blocks)?;
                }
                pager.trace_to(
                    t,
                    PoolInfo {
                        tier: Tier::Vram,
                        label,
                        n_blocks: layout.n_blocks,
                    },
                )?;
            }
            pools.push(Pool {
                role: spec.role,
                slot_bytes: spec.slot_bytes,
                pager,
                host: spec.host.clone(),
            });
            max_slot = max_slot.max(spec.slot_bytes);
        }
        // Each ring half must hold the largest slot, or `touch_staged` could never make progress
        // on that pool (the adapter rotates halves when one fills; a slot bigger than a half
        // would fit in neither).
        let ring_total = if layout.ring_bytes > 0 {
            layout.ring_bytes
        } else {
            // 0 budget → the clamp floor; the configured `paging.ring` override still wins.
            ring_bytes(0, vk.cfg().paging.ring)
        };
        let ring_half_bytes = (ring_total / 2).max(max_slot);
        // BDA-addressed staging ring: the two halves double as whole-layer A/B ReBAR prefill
        // buffers when the ring landed in device-local host-visible memory (see
        // `layer_stream.rs`).
        let ring = vk.alloc_staging_bda(2 * ring_half_bytes)?;
        let ring_addr = ring
            .device_addr()
            .ok_or_else(|| be("moe pager: staging ring has no device address"))?;
        let ring_device_local = crate::mapped_device_local(ring.as_ref()) == Some(true);
        // One graph's windows = paged layers x roles x n_expert words (Scout: 48 x 3 x 16 = 2.3k)
        // — 64k words (256 KiB) leaves an order of magnitude of headroom; `lut_window` hard-errors
        // on overflow rather than wrapping into a region an in-flight segment may still read.
        let tape_words = 64 * 1024;
        let tape = vk.alloc_uninit(tape_words * 4, BufferUsage::Staging)?;
        Ok(Self {
            pools,
            regs: Registrations::new(layout.pools.len()),
            ring,
            ring_half_bytes,
            ring_addr,
            ring_device_local,
            layer_stream_layers: 0,
            lut_windows: 0,
            tape,
            tape_words,
            print_stats: vk.cfg().paging.stats,
            trace_failure_reported: false,
            fills: Fills::default(),
        })
    }

    /// Register one paged layer's `role` tensor — called from the seam's weight-load closure
    /// (once per paged `_exps` tensor) instead of uploading it. `buf_id` is the placeholder
    /// buffer's identity (see [`buffer_identity`]); `source` is where its bytes actually live.
    /// The pool is picked by `(role, source.stride_bytes)` — errors if the layout has no matching
    /// pool (a seam sizing bug: the layout enumeration and this registration must derive the slot
    /// size from the same tensor bytes).
    ///
    /// `n_expert` is how many experts this layer's bank holds, checked against the tier below when
    /// there is one: every one of the layer's blocks must already be registered there, or a routed
    /// id would fail only later, mid-generation, on the first miss that names it.
    pub fn register(
        &mut self,
        role: Role,
        buf_id: usize,
        source: ExpertSource,
        n_expert: usize,
    ) -> Result<()> {
        let pool = self
            .pools
            .iter()
            .position(|p| p.role == role && p.slot_bytes == source.stride_bytes)
            .ok_or_else(|| {
                be(format!(
                    "moe pager: no ({:?}, {} B/expert) pool in the layout for this tensor",
                    role, source.stride_bytes,
                ))
            })?;
        // The layer is one block group of its pool, which is what makes the decode fast path's
        // residency check and recency upkeep one call per layer instead of one per expert
        // (`all_resident`, `touch_all_hits`). Its experts must be exactly one group.
        if n_expert == 0 || !source.layer_base.is_multiple_of(n_expert as u32) {
            return Err(be(format!(
                "moe pager: layer base {} is not a whole number of {n_expert}-expert layers",
                source.layer_base
            )));
        }
        self.pools[pool].pager.group_by(n_expert as u32)?;
        if matches!(source.bytes, ExpertBytes::Host) {
            let host = self.pools[pool].host.as_ref().ok_or_else(|| {
                be(format!(
                    "moe pager: pool ({role:?}, {} B) has no host tier for a host-backed bank",
                    source.stride_bytes,
                ))
            })?;
            for e in 0..n_expert as u32 {
                let id = source.layer_base + e;
                match host.block_bytes(id) {
                    Some(n) if n == source.stride_bytes => {}
                    other => {
                        return Err(be(format!(
                            "moe pager: expert block {id} is {other:?} bytes in the host tier, \
                             expected {}",
                            source.stride_bytes
                        )));
                    }
                }
            }
        }
        self.regs
            .insert(buf_id, role, pool, source, n_expert as u32);
        Ok(())
    }

    /// Every registered role of one paged layer, in `buf_ids` order, with each role's placeholder
    /// identity: `(buf_id, role, where its bytes live, n_expert)`. `buf_ids` are the layer's
    /// `_exps` tensors' placeholder identities (see [`buffer_identity`]). A tensor named twice (a
    /// fused gate_up bank binds one handle to `gate_exps` and `up_exps`) appears once — the layer
    /// registered it once. Empty for a layer that is resident or already promoted.
    pub fn layer_banks(&self, buf_ids: &[usize]) -> Vec<(usize, Role, ExpertSource, usize)> {
        self.regs.layer_banks(buf_ids)
    }

    /// [`Self::layer_banks`] without the placeholder identity: what a caller sizing a resident
    /// copy from needs — each role, where the pager serves its bytes, and its expert count.
    pub fn layer_sources(&self, buf_ids: &[usize]) -> Vec<(Role, ExpertSource, usize)> {
        self.regs
            .layer_banks(buf_ids)
            .into_iter()
            .map(|(_, role, source, n_expert)| (role, source, n_expert))
            .collect()
    }

    /// Take one layer out of the pager — every role of it together, because the adapter's paged
    /// check reads only the gate role (`MoeFfn`'s `gate_exps`); unregistering the gate alone would
    /// send the layer down the resident arm while `up`/`down` were still served by the pager. Each
    /// pool's registered count drops by the experts it held, so `holds_every_expert` and
    /// `fills_layer` see the smaller set from here on. The layer's blocks stay in their arena slots
    /// — nothing dispatches them again, and an ordinary miss of a still-paged layer overwrites
    /// them — and its fill cursor goes with the registration.
    ///
    /// Call [`Self::stop_fills`] first: a fill already posted for these blocks would otherwise be
    /// admitted into the arena after the layer left the session.
    pub fn unregister_layer(&mut self, buf_ids: &[usize]) {
        for &buf_id in buf_ids {
            if let Some((_, _, src, _)) = self.regs.sources.get(&buf_id) {
                self.fills.layers.remove(&src.layer_base);
            }
        }
        self.regs.unregister_layer(buf_ids);
    }

    /// `buf_id`'s whole expert bank in host memory, read from exactly where the pager serves it:
    /// the mmap'd bank copied out, or the pool's host tier read one expert at a time with the same
    /// [`HostPager::read`] a miss uses. It never reads the arena, so the bytes a promotion uploads
    /// do not depend on which experts happen to be resident at that moment.
    pub fn bank_bytes(&self, buf_id: usize) -> Result<Vec<u8>> {
        let (_, pool, src, n) = self
            .regs
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: bank of an unregistered buffer"))?;
        let total = src.stride_bytes.checked_mul(*n as usize).ok_or_else(|| {
            be(format!(
                "moe pager: a {n}-expert bank of {} bytes each overflows",
                src.stride_bytes
            ))
        })?;
        let mut bytes = vec![0u8; total];
        match &src.bytes {
            ExpertBytes::Mmap(bank) => {
                let bank = expert_bytes(bank);
                let got = bank.get(..total).ok_or_else(|| {
                    be(format!(
                        "moe pager: a layer bank of {total} bytes is longer than its {}-byte source",
                        bank.len()
                    ))
                })?;
                bytes.copy_from_slice(got);
            }
            ExpertBytes::Host => {
                let host = self.pools[*pool].host.as_ref().ok_or_else(|| {
                    be(format!(
                        "moe pager: expert bank {buf_id} is host-backed but its pool has no host tier"
                    ))
                })?;
                for e in 0..*n as usize {
                    let at = e * src.stride_bytes;
                    host.read(
                        src.layer_base + e as u32,
                        &mut bytes[at..at + src.stride_bytes],
                    )?;
                }
            }
        }
        Ok(bytes)
    }

    /// Commit one promoted layer: alias each of its placeholders to the resident buffer that now
    /// holds its bytes ([`commit_promotion`]).
    ///
    /// `resident` is `Err` when an allocation or an upload was refused. Then nothing at all
    /// changes: no alias is installed, and the layer stays registered and paged, so the run keeps
    /// working exactly as it did before the attempt — promotion is an optimization a run may
    /// never get.
    pub(crate) fn commit_promotion(
        &mut self,
        aliases: &mut WeightAliases,
        buf_ids: &[usize],
        resident: Result<Vec<(usize, Box<dyn Buffer>)>>,
    ) -> Result<()> {
        commit_promotion(aliases, &mut self.regs, buf_ids, resident)
    }

    /// Whether the pager still serves a layer: `false` once every registered layer has been
    /// promoted, which is when the session has nothing left to do.
    pub fn has_paged_layers(&self) -> bool {
        !self.regs.sources.is_empty()
    }

    /// Stop the session for good, once [`Self::has_paged_layers`] is false: stop the fill reader so
    /// the session can be dropped. `Some` is the reader to drop OUTSIDE the session's lock (it
    /// joins the thread, waiting for a read in progress); `None` means the session must be kept,
    /// because an in-flight recording still reads a fill staging slot (`Fills::staged`) whose
    /// memory belongs to that reader — freeing it under the recording would read freed memory.
    pub fn retire(&mut self) -> Option<StoppedFillReader> {
        if !self.fills.staged.is_empty() {
            return None;
        }
        Some(self.stop_fills())
    }
}
