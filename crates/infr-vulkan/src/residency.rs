//! The backend's pager entry points.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Install this model's paged-MoE session (see `pager::MoePagerSession`), sized but with no
    /// tensors registered yet — called BEFORE the seam's weight-load closure runs (see
    /// `pager::MoePagerLayout`'s doc for why the ordering matters: `Backend::moe_paged` must
    /// already read true by the time that closure's placeholder buffers are bound). Replaces any
    /// previous session (there is only ever one loaded model per process today).
    pub fn init_moe_pager(&self, layout: crate::pager::MoePagerLayout) -> Result<()> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        let session = crate::pager::MoePagerSession::new(self, layout)?;
        *self.moe_pager.lock().expect("moe_pager lock poisoned") = Some(session);
        self.moe_paged_layers
            .lock()
            .expect("moe_paged_layers lock poisoned")
            .clear();
        Ok(())
    }

    /// Record one paged layer's role tensor identity, beside
    /// [`Self::register_paged_expert`] in the seam's weight-load closure: `layer`'s layer index,
    /// the placeholder's `buffer_identity`, and the resident bytes promoting that role bank takes.
    /// [`Self::paged_moe_layers`] reads it back in layer order, so the promotion
    /// policy asks for its next layer without scanning the tensor set.
    pub fn note_paged_layer(&self, layer: usize, buf_id: usize, bank_bytes: u64) {
        let mut table = self
            .moe_paged_layers
            .lock()
            .expect("moe_paged_layers lock poisoned");
        if table.len() <= layer {
            table.resize_with(layer + 1, Default::default);
        }
        table[layer].0.push(buf_id);
        table[layer].1 = table[layer].1.saturating_add(bank_bytes);
    }

    /// The expert layers still served by the pager, in layer order — the live table
    /// [`Self::note_paged_layer`] fills and a successful [`Self::promote_moe_layer`] shrinks. Empty
    /// whenever nothing is paged — and empty once the last promotion has dropped the session, since
    /// then every expert layer is resident whatever the table still holds.
    pub fn paged_moe_layers(&self) -> Vec<infr_core::backend::PagedMoeLayer> {
        // The session is the truth: without it nothing can page. This also covers a promotion
        // taken through `promote_moe_layer` directly rather than
        // `DeviceMemory::promote_paged_moe_layer`, which is what clears the table entry.
        if self
            .moe_pager
            .lock()
            .expect("moe_pager lock poisoned")
            .is_none()
        {
            return Vec::new();
        }
        self.moe_paged_layers
            .lock()
            .expect("moe_paged_layers lock poisoned")
            .iter()
            .enumerate()
            .filter(|(_, (ids, _))| !ids.is_empty())
            .map(|(layer, (ids, bytes))| infr_core::backend::PagedMoeLayer {
                layer,
                buf_ids: ids.clone(),
                bytes: *bytes,
            })
            .collect()
    }

    /// Register one paged layer's role tensor with the session `init_moe_pager` already installed
    /// — called from the seam's weight-load closure instead of uploading the tensor's full bytes.
    /// Errors if the layout has no pool matching the tensor's (role, per-expert bytes).
    ///
    /// # Panics
    ///
    /// Without [`Self::init_moe_pager`] first: the seam opens the pager before it registers.
    pub fn register_paged_expert(
        &self,
        role: crate::pager::Role,
        buf_id: usize,
        source: crate::pager::ExpertSource,
        n_expert: usize,
    ) -> Result<()> {
        self.moe_pager
            .lock()
            .expect("moe_pager lock poisoned")
            .as_mut()
            .expect("register_paged_expert called before init_moe_pager")
            .register(role, buf_id, source, n_expert)
    }

    /// Promote ONE paged MoE layer into resident VRAM: upload each of the
    /// layer's role banks into an owned `BufferUsage::Weights` buffer, alias the layer's
    /// placeholder buffers to them (see `pager::WeightAliases`) so the adapter's resident
    /// `MoeFfn` arm reads them, and then unregister the layer from the pager — all roles
    /// together, because the paged check reads only the gate role.
    ///
    /// `buf_ids` are the layer's placeholder identities (`pager::buffer_identity`), one per role
    /// tensor — the set `register_paged_expert` was called with. A layer that is resident or
    /// already promoted has none of them registered: `Ok(())`, nothing done.
    ///
    /// Call it between forwards, never during one. It stops the background fill reader first, so
    /// nothing is read or admitted for a layer the pager is about to stop owning.
    ///
    /// Failure is atomic with respect to the pager: every buffer is allocated and filled before
    /// any alias is installed or any registration removed, so a refused allocation (the VRAM
    /// guard, the addressing cap, the driver) drops the buffers it made and leaves the aliases
    /// untouched and the layer registered and paged exactly as before — the run keeps working the
    /// way it did. That is the failure mode worth guaranteeing: promotion is an optimization a run
    /// may never get.
    ///
    /// The bytes come from where the pager serves them (the mmap'd bank, or the pool's host tier),
    /// never from the arena: an expert may be in either, and one copy of the source is what every
    /// residency state needs.
    pub fn promote_moe_layer(&self, buf_ids: &[usize]) -> Result<()> {
        // One lock section: snapshot what to upload and stop the layer's fills. Nothing holds the
        // session across the uploads below.
        let (stopped, banks) = {
            let mut guard = self.moe_pager.lock().expect("moe_pager lock poisoned");
            let Some(sess) = guard.as_mut() else {
                return Ok(()); // no paged model: nothing is paged, nothing to promote
            };
            let banks = sess.layer_banks(buf_ids);
            if banks.is_empty() {
                // Nothing in `buf_ids` is still paged: resident, promoted already, or a stray id.
                // A session whose last layer went resident but whose reader was still held when
                // the drop was first tried gets the drop retried here, so a later safe point can
                // still retire it; otherwise this is the no-op it looks like.
                drop(guard);
                self.retire_pager();
                return Ok(());
            }
            (sess.stop_fills(), banks)
        };
        // Joining the reader thread waits for its read in progress: outside the session's lock.
        drop(stopped);

        let resident = self.upload_resident_layer(&banks);
        // Aliases before unregistration, both only once every role is resident — and under the
        // same lock order the adapter uses (`weight_aliases` then `moe_pager`), so a forward that
        // starts in between finds the alias and records against the resident bank.
        {
            let mut aliases = self
                .weight_aliases
                .write()
                .expect("weight_aliases lock poisoned");
            let mut guard = self.moe_pager.lock().expect("moe_pager lock poisoned");
            let sess = guard
                .as_mut()
                .ok_or_else(|| be("promote_moe_layer: the MoE pager session went away"))?;
            sess.commit_promotion(&mut aliases, buf_ids, resident)?;
        }
        // The last paged layer committed: the session has nothing left to serve, so drop it and
        // let the adapter's decode replay come back. The aliases stay — they are
        // now the only way those layers resolve.
        self.retire_pager();
        Ok(())
    }

    /// Drop the paged-MoE session once every layer it registered has been promoted,
    /// so [`Backend::moe_paged`] answers false and the record-once decode replay returns.
    ///
    /// A no-op while any layer is still paged, and no-op-safe when no session is installed. If the
    /// fill reader cannot be stopped — an in-flight recording still reads its staging memory —
    /// the session is kept and paging keeps working; that is reported, never fatal. `true` when
    /// the session is gone.
    fn retire_pager(&self) -> bool {
        let stopped = {
            let mut guard = self.moe_pager.lock().expect("moe_pager lock poisoned");
            let Some(sess) = guard.as_mut() else {
                return false;
            };
            if sess.has_paged_layers() {
                return false;
            }
            let Some(stopped) = sess.retire() else {
                tracing::warn!(
                    "[moe pager] every expert layer is resident, but a fill copy still reads the \
                     reader's staging memory; keeping the paged session until it is released"
                );
                return false;
            };
            *guard = None;
            stopped
        };
        // Stopping the reader joins its thread, which waits for a read in progress: outside the
        // session's lock. The pools are already freed above; the reader's own memory goes with it.
        drop(stopped);
        tracing::info!("[moe pager] all expert layers resident; pager session dropped");
        true
    }

    /// Allocate one resident `Weights` buffer per role of `banks` and fill it with that role's
    /// whole expert bank (see [`MoePagerSession::bank_bytes`] for where the bytes come from). The
    /// buffer is padded to a whole `u32` exactly as a resident weight upload is — the resident
    /// kernels read the tail in 4-byte units.
    ///
    /// All-or-nothing: a refused allocation or upload drops whatever was made so far and returns
    /// the error, so the caller can leave the pager untouched (see [`Self::promote_moe_layer`]).
    fn upload_resident_layer(
        &self,
        banks: &[(usize, crate::pager::Role, crate::pager::ExpertSource, usize)],
    ) -> Result<Vec<(usize, Box<dyn Buffer>)>> {
        let mut resident = Vec::with_capacity(banks.len());
        for (buf_id, role, source, n_expert) in banks {
            let bytes = source.stride_bytes.checked_mul(*n_expert).ok_or_else(|| {
                be(format!(
                    "promote_moe_layer: a {role:?} bank of {n_expert} experts x {} bytes overflows",
                    source.stride_bytes
                ))
            })?;
            let bank = {
                let guard = self.moe_pager.lock().expect("moe_pager lock poisoned");
                guard
                    .as_ref()
                    .ok_or_else(|| be("promote_moe_layer: the MoE pager session went away"))?
                    .bank_bytes(*buf_id)?
            };
            debug_assert_eq!(
                bank.len(),
                bytes,
                "bank_bytes sized the bank it was asked for"
            );
            let padded = crate::linear::pad_to_u32_align(&bank);
            let buffer = self.alloc_uninit(padded.len(), BufferUsage::Weights)?;
            self.upload(buffer.as_ref(), &padded)?;
            resident.push((*buf_id, buffer));
        }
        Ok(resident)
    }

    /// The resident replacements for promoted expert banks, held for one forward.
    ///
    /// The lock is taken even when the map is empty, and that is the point of returning it rather
    /// than an `Option`: holding it is what keeps a promotion from landing between a forward's
    /// snapshot and its paged-or-resident decision (which would leave it reading a placeholder
    /// after the layer was unregistered). With no aliases — every run that never promotes — it is
    /// an uncontended read lock taken once per forward, no allocation, and the caller's `None`
    /// drops per-resolution cost to one branch.
    pub(crate) fn weight_aliases(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, crate::pager::WeightAliases> {
        self.weight_aliases
            .read()
            .expect("weight_aliases lock poisoned")
    }

    /// `INFR_PAGER_STATS=1` reporting hook — a no-op when no paged model is loaded. Also where
    /// `paging.trace` is flushed, so the trace on disk covers what the printed counters cover.
    ///
    /// A run whose every expert layer was promoted has no session left, but it is not a run that
    /// never paged: the aliases say the layers are resident. That is what the line below reports.
    pub fn print_moe_pager_stats(&self) {
        let promoted = !self
            .weight_aliases
            .read()
            .expect("weight_aliases lock poisoned")
            .is_empty();
        match self
            .moe_pager
            .lock()
            .expect("moe_pager lock poisoned")
            .as_mut()
        {
            Some(s) => {
                if let Err(e) = s.flush_trace() {
                    tracing::warn!("[moe pager] {e}");
                }
                s.print_stats_if_enabled();
            }
            None if promoted && self.cfg().paging.stats => {
                tracing::info!("[moe pager] all expert layers resident; pager session dropped");
            }
            None => {}
        }
    }

    /// The paged-MoE session's VRAM counters summed over every pool, and how many experts it
    /// admitted as fills (`pager::MoePagerSession::fills`, also counted among the misses) — or
    /// `None` when no paged model is loaded.
    pub fn moe_pager_totals(&self) -> Option<(infr_core::pager::PagerStats, u64)> {
        let guard = self.moe_pager.lock().expect("moe_pager lock poisoned");
        let sess = guard.as_ref()?;
        let mut total = infr_core::pager::PagerStats::default();
        for (_, s, _) in sess.pool_stats() {
            total.hits += s.hits;
            total.misses += s.misses;
            total.evictions += s.evictions;
        }
        Some((total, sess.fills()))
    }

    /// [`Self::moe_pager_totals`]'s dense twin: the dense layer-streaming session's counters summed
    /// over every pool — or `None` when no weight of the loaded model streams. A replayed decode
    /// step stages nothing and is not counted (see `pager::DensePagerSession::pool_stats`).
    pub fn dense_pager_totals(&self) -> Option<crate::pager::DenseTotals> {
        let guard = self.dense_pager.lock().expect("dense_pager lock poisoned");
        let sess = guard.as_ref()?;
        let mut t = crate::pager::DenseTotals {
            groups: sess.n_streamed(),
            ..Default::default()
        };
        for (s, host) in sess.pool_stats() {
            t.vram.hits += s.hits;
            t.vram.misses += s.misses;
            t.vram.evictions += s.evictions;
            t.file_reads += host.map_or(0, |h| h.reads);
        }
        Some(t)
    }

    /// Locked access to the paged-MoE session for the adapter's `execute_static` — `pub(crate)`
    /// (only the adapter reaches into this); see `pager.rs`'s module doc for why this lives
    /// outside the `Graph`/`Bindings` seam instead of a per-op flag.
    pub(crate) fn moe_pager(&self) -> &crate::pager::MoePagerCell {
        &self.moe_pager
    }

    /// Install this model's dense layer-streaming session (see `pager::DensePagerSession`) —
    /// `init_moe_pager`'s dense twin, same call-order contract (BEFORE the seam's weight-load
    /// closure binds the first placeholder, so `Backend::dense_paged` already reads true).
    pub fn init_dense_pager(&self, layout: crate::pager::DensePagerLayout) -> Result<()> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        let session = crate::pager::DensePagerSession::new(self, layout)?;
        *self.dense_pager.lock().expect("dense_pager lock poisoned") = Some(session);
        Ok(())
    }

    /// Register one streamed dense block with the session `init_dense_pager` installed — called
    /// from the seam's weight-load closure instead of uploading the block's full bytes.
    ///
    /// # Panics
    ///
    /// Without [`Self::init_dense_pager`] first: the seam opens the pager before it registers.
    pub fn register_dense_stream(
        &self,
        pool: usize,
        buf_id: usize,
        source: crate::pager::DenseSource,
    ) -> Result<()> {
        self.dense_pager
            .lock()
            .expect("dense_pager lock poisoned")
            .as_mut()
            .expect("register_dense_stream called before init_dense_pager")
            .register(pool, buf_id, source)
    }

    /// `INFR_PAGER_STATS=1` reporting hook — a no-op when no dense-streamed model is loaded. Also
    /// flushes `paging.trace`, as [`Self::print_moe_pager_stats`] does.
    pub fn print_dense_pager_stats(&self) {
        if let Some(s) = self
            .dense_pager
            .lock()
            .expect("dense_pager lock poisoned")
            .as_mut()
        {
            if let Err(e) = s.flush_trace() {
                tracing::warn!("[dense pager] {e}");
            }
            s.print_stats_if_enabled();
        }
    }

    /// [`Self::moe_pager`]'s dense twin — locked access for the adapter's `execute_static`.
    pub(crate) fn dense_pager(&self) -> &crate::pager::DensePagerCell {
        &self.dense_pager
    }
}
