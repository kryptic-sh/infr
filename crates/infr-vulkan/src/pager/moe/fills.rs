//! `MoePagerSession`'s background fills: asking the reader for experts no token routed to,
//! admitting them and releasing their staging slots.

use super::*;

impl MoePagerSession {
    /// [`GpuPager::forget_unsubmitted`] over every pool: recording `serial` is being discarded.
    /// The fill staging slots its copies would have read are free again.
    pub fn forget_unsubmitted(&mut self, serial: u64) {
        for p in &mut self.pools {
            p.pager.forget_unsubmitted(serial);
        }
        self.release_staged_fills(|s| s == serial);
    }

    /// Stop the background fill reader and take back every fill it was asked for, because the
    /// session is about to stop owning a layer ([`Self::unregister_layer`]): a job already posted
    /// would be read for blocks the pager no longer holds, and the reader is writing into staging
    /// memory the promotion is about to free.
    ///
    /// [`Self::end_forward`] stops the reader only when that forward asked for nothing; this stops
    /// it regardless, which is what a promotion between forwards needs. Like `end_forward` it
    /// hands the reader back rather than stopping it here — dropping the returned value joins its
    /// thread, so drop it after releasing the session's lock. A recording whose staged copy may
    /// still read that thread's memory keeps the reader (and its held slots) alive until
    /// [`Self::fills_copied`] reports it ran.
    pub fn stop_fills(&mut self) -> StoppedFillReader {
        let fills = &mut self.fills;
        if let Some(reader) = &fills.reader {
            drop(reader.cancel_queued());
        }
        fills.in_flight.clear();
        fills.layers.clear();
        fills.asked = false;
        if fills.staged.is_empty() {
            StoppedFillReader(fills.reader.take())
        } else {
            StoppedFillReader(None)
        }
    }

    /// Whether `buf_id`'s pool has a slot for every expert registered into it (every layer's, not
    /// only this one's) — the condition [`Self::request_fills`] requires. `false` for an
    /// unregistered buffer.
    pub fn holds_every_expert(&self, buf_id: usize) -> bool {
        self.regs.sources.get(&buf_id).is_some_and(|(_, pool, ..)| {
            self.regs.registered[*pool] <= self.pools[*pool].pager.n_slots()
        })
    }

    /// Whether the layer whose roles' tensors are `buf_ids` fills: every role's pool holds every
    /// expert registered into it ([`Self::holds_every_expert`]), and filling has not been turned
    /// off (the reader died or could not start).
    pub fn fills_layer(&self, buf_ids: &[usize]) -> bool {
        !self.fills.off && buf_ids.iter().all(|&b| self.holds_every_expert(b))
    }

    /// Ask the background reader for the absent experts of one layer — `buf_ids` are its roles'
    /// tensors — so that a later [`Self::stage_ready_fills`] can admit them and the layer becomes
    /// wholly resident without a token ever routing to them: the decode path with no router
    /// readback ([`Self::all_resident`]). Experts are asked for in id order, every role of one id
    /// before the next, so the layer completes as a unit; each layer keeps a cursor, so a request
    /// looks only at experts it has not passed before. An expert is read from wherever a miss
    /// would read it — the bank in memory or the mapping, or the tier below through
    /// [`HostPager::read`], which neither pins nor keeps a copy there (its pool never evicts, so a
    /// copy below would never be read again) — straight into the reader's staging buffer, on the
    /// reader's thread. The buffer's slots ([`FILL_AHEAD_BYTES`]) bound what is asked for and not
    /// yet admitted. `vk` allocates that buffer on the first request.
    ///
    /// Demand reads come first: a layer's call requests nothing unless no expert was missed, in
    /// any pool, since that layer's previous call — a whole forward, every other layer's routing
    /// included — and a call that finds a miss takes back every request the reader has not
    /// started on. So the reader competes for the drive, and for the host's memory bandwidth, with
    /// a decode that is still warming its routed set for at most the read in progress.
    ///
    /// Refused unless every role's pool has a slot for every expert registered into it
    /// ([`Self::holds_every_expert`]): only then is a fill certain never to evict, nor to take a
    /// slot a routed expert would later have to evict something else to get. Does nothing once
    /// filling is off ([`Self::fills_layer`]); a reader that cannot be started turns it off with a
    /// warning rather than failing the forward, which needs no fill.
    pub fn request_fills(&mut self, vk: &VulkanBackend, buf_ids: &[usize]) -> Result<()> {
        if !buf_ids.iter().all(|&b| self.holds_every_expert(b)) {
            return Err(be(
                "moe pager: fill requested for a pool that cannot hold all its registered experts",
            ));
        }
        // (pool, layer base, expert count, source) per role; registered, per the check above.
        let roles: Vec<(usize, u32, u32, &ExpertSource)> = buf_ids
            .iter()
            .filter_map(|b| self.regs.sources.get(b))
            .map(|(_, pool, src, n)| (*pool, src.layer_base, *n, src))
            .collect();
        let Some(&(_, layer, ..)) = roles.first() else {
            return Ok(());
        };
        if roles.iter().any(|&(_, base, ..)| base != layer) {
            return Err(be(
                "moe pager: fill requested across tensors of different layers",
            ));
        }
        self.fills.asked = true;
        if self.fills.off {
            return Ok(());
        }
        let demand = self.demand_misses();
        let Self { pools, fills, .. } = self;
        let st = fills.layers.entry(layer).or_default();
        if st.quiet.replace(demand) != Some(demand) {
            // A token missed since this layer last asked: take back what the reader has not
            // started on, so it reads nothing more while routed experts are still being read.
            let Some(reader) = &fills.reader else {
                return Ok(());
            };
            let Some(jobs) = reader.cancel_queued() else {
                Self::fill_reader_died(fills);
                return Ok(());
            };
            for job in jobs {
                fills.in_flight.remove(&(job.pool, job.id));
                if let Some(l) = fills.layers.get_mut(&job.layer) {
                    l.in_flight -= 1;
                    l.cursor = l.cursor.min(job.id - job.layer);
                }
            }
            return Ok(());
        }
        if fills.reader.is_none() {
            let slot_bytes = pools.iter().map(|p| p.slot_bytes).max().unwrap_or(4);
            let n_slots = fill_slot_count(slot_bytes);
            // Host memory the GPU reads over the bus (`HostWeights`), not the ReBAR VRAM a
            // `Staging` buffer gets: it stays out of the VRAM budget, and the reader's writes stay
            // off the bus (measured no slower; `docs/internals/disk-streaming.md`).
            let started = vk
                .alloc_uninit(n_slots * slot_bytes, BufferUsage::HostWeights)
                .and_then(|b| FillReader::spawn(FillMemory::Gpu(b), slot_bytes, n_slots));
            match started {
                Ok(r) => fills.reader = Some(r),
                Err(e) => {
                    // Fills only save readbacks; a decode without them is the decode as before.
                    Self::fills_off(fills, e);
                    return Ok(());
                }
            }
        }
        let reader = fills.reader.as_ref().expect("started above");
        let mut room = reader
            .n_slots
            .saturating_sub(fills.in_flight.len() + fills.staged.len());
        let st = fills.layers.get_mut(&layer).expect("inserted above");
        let n_expert = roles.iter().map(|&(.., n, _)| n).min().unwrap_or(0);
        if room == 0 {
            return Ok(());
        }
        if st.cursor >= n_expert {
            if st.in_flight > 0 {
                return Ok(()); // every absent expert is asked for already
            }
            // Passed every expert with nothing in flight, yet the layer is not wholly resident
            // (the caller is on the readback arm): something came back out — a fill whose
            // recording was discarded — so look again from the start.
            st.cursor = 0;
        }
        let mut jobs = Vec::new();
        'scan: while st.cursor < n_expert {
            let lid = st.cursor;
            for &(pool_idx, base, _, src) in &roles {
                let pool = &pools[pool_idx];
                let id = base + lid;
                if pool.pager.is_resident(id) || fills.in_flight.contains(&(pool_idx, id)) {
                    continue;
                }
                if room == 0 {
                    break 'scan;
                }
                let from = match &src.bytes {
                    ExpertBytes::Mmap(bank) => FillFrom::Bank {
                        bank: Arc::clone(bank),
                        offset: lid as usize * src.stride_bytes,
                    },
                    ExpertBytes::Host => {
                        FillFrom::Host(Arc::clone(pool.host.as_ref().ok_or_else(|| {
                            be(format!("moe pager: expert {id} has no host tier"))
                        })?))
                    }
                };
                fills.in_flight.insert((pool_idx, id));
                st.in_flight += 1;
                room -= 1;
                jobs.push(FillJob {
                    pool: pool_idx,
                    layer,
                    id,
                    len: src.stride_bytes,
                    from,
                });
            }
            st.cursor += 1;
        }
        if !jobs.is_empty() && !reader.post(jobs) {
            Self::fill_reader_died(fills);
        }
        Ok(())
    }

    /// Admit every expert the background reader has finished reading ([`Self::request_fills`])
    /// into a free slot of its pool ([`GpuPager::fill_staged`]): each one's copy from the reader's
    /// staging buffer into its arena slot is recorded through `rec`, between two
    /// `arena_stream_barrier`s — so it is ordered after every arena read recorded before this
    /// call, and every dispatch recorded after it, in this recording or a later one, reads the
    /// filled bytes. An expert some token routed to while it was being read is already resident
    /// and is dropped. Returns how many were admitted.
    ///
    /// A fill that cannot be admitted — its read failed, or its pool refused it — never fails the
    /// caller's forward, which needs no fill: its staging slot is released, the others are
    /// admitted, and filling is turned off for the session with one warning. A token that does
    /// route to an expert that cannot be read still fails, through the demand path.
    ///
    /// The staging slots stay held until [`Self::fills_copied`] reports `rec` complete or
    /// [`Self::forget_unsubmitted`] reports it discarded — only then may the reader write them
    /// again.
    pub fn stage_ready_fills(&mut self, rec: &crate::recorder::Recorder<'_>) -> Result<usize> {
        let Self { pools, fills, .. } = self;
        let Some(reader) = fills.reader.as_ref().filter(|_| !fills.off) else {
            return Ok(0);
        };
        // Checked before anything is taken off the queue, so an error here strands no read.
        let Some(src) = reader.buffer() else {
            return Err(be("moe pager: fill staging memory is not a device buffer"));
        };
        let Some(ready) = reader.take_ready() else {
            Self::fill_reader_died(fills);
            return Ok(0);
        };
        let (mut admitted, mut free, mut failed) = (0, Vec::new(), None);
        for r in ready {
            fills.in_flight.remove(&(r.pool, r.id));
            if let Some(l) = fills.layers.get_mut(&r.layer) {
                l.in_flight -= 1;
            }
            if let Err(e) = r.read {
                free.push(r.slot);
                failed.get_or_insert(e);
                continue;
            }
            let pager = &mut pools[r.pool].pager;
            if pager.is_resident(r.id) {
                free.push(r.slot);
                continue;
            }
            if admitted == 0 {
                rec.arena_stream_barrier();
            }
            match pager.fill_staged(rec, src, r.slot * reader.slot_bytes, r.id) {
                Ok(_) => {
                    fills.staged.push((rec.serial(), r.slot));
                    admitted += 1;
                }
                Err(e) => {
                    free.push(r.slot);
                    failed.get_or_insert(e);
                }
            }
        }
        if admitted > 0 {
            rec.arena_stream_barrier();
        }
        if !free.is_empty() && !reader.release(free) {
            Self::fill_reader_died(fills);
        }
        if let Some(e) = failed {
            Self::fills_off(fills, format_args!("a fill could not be admitted: {e}"));
        }
        Ok(admitted)
    }

    /// Every recording up to `serial` (a `Recorder::serial`) has completed or been discarded: the
    /// adapter calls this once it has waited the queue idle after submitting recording `serial`,
    /// recordings being submitted in the order they were made. The fill staging slots their
    /// copies read ([`Self::stage_ready_fills`]) are free for the reader again.
    pub fn fills_copied(&mut self, serial: u64) {
        self.release_staged_fills(|s| s <= serial);
    }

    /// Free the fill staging slots whose copies went into a recording `done` accepts — one that
    /// has completed or will never run.
    fn release_staged_fills(&mut self, done: impl Fn(u64) -> bool) {
        let fills = &mut self.fills;
        let mut free = Vec::new();
        fills.staged.retain(|&(s, slot)| {
            if done(s) {
                free.push(slot);
            }
            !done(s)
        });
        if free.is_empty() {
            return;
        }
        match &fills.reader {
            Some(r) if !fills.off => {
                if !r.release(free) {
                    Self::fill_reader_died(fills);
                }
            }
            // A dead reader's memory outlives it until no recorded copy reads it.
            _ if fills.staged.is_empty() => fills.reader = None,
            _ => {}
        }
    }

    /// The forward that just ended asked for no fill ([`Self::request_fills`]) — every layer that
    /// could fill was wholly resident, or a prefill sweep staged all its experts — so whatever the
    /// reader still holds or is reading is for experts already resident: stop it and free its
    /// memory. Called by the adapter after each forward. A later forward that finds a layer not
    /// wholly resident again (a discarded recording took fills back) starts a new reader.
    ///
    /// The reader is handed back rather than stopped here: dropping the returned value stops it,
    /// which waits for a read in progress, so the caller drops it after releasing the session's
    /// lock and no other forward waits on that read.
    pub fn end_forward(&mut self) -> StoppedFillReader {
        let fills = &mut self.fills;
        if std::mem::take(&mut fills.asked) || fills.reader.is_none() || !fills.staged.is_empty() {
            return StoppedFillReader(None);
        }
        fills.in_flight.clear();
        fills.layers.clear();
        StoppedFillReader(fills.reader.take())
    }

    /// Staging slots of the background reader that are not free: a read in progress or finished
    /// and not yet admitted, or admitted with its copy not yet known to have run. `0` once the
    /// reader is stopped, its memory freed.
    pub fn fill_slots_held(&self) -> usize {
        match &self.fills.reader {
            None => 0,
            Some(r) => r
                .queue()
                .map_or(self.fills.staged.len(), |q| r.n_slots - q.free.len()),
        }
    }

    /// Experts asked of the background reader and neither admitted nor taken back yet.
    pub fn fills_pending(&self) -> usize {
        self.fills.in_flight.len()
    }

    /// Whether the background fill reader is running ([`Self::request_fills`] starts it,
    /// [`Self::end_forward`] stops it).
    pub fn fill_reader_active(&self) -> bool {
        self.fills.reader.is_some() && !self.fills.off
    }

    /// The reader thread ended or poisoned its queue — only a panic does either:
    /// [`Self::fills_off`].
    fn fill_reader_died(fills: &mut Fills) {
        Self::fills_off(fills, "the background fill reader stopped unexpectedly");
    }

    /// Turn fills off for good, saying why once; the forwards go on reading router ids back where
    /// a layer is not wholly resident, as they would with no fills. The reader is told to read
    /// nothing more, and its memory is freed once no recorded copy reads it.
    fn fills_off(fills: &mut Fills, why: impl std::fmt::Display) {
        if !fills.off {
            tracing::warn!("[moe pager] background filling is off for this session: {why}");
        }
        fills.off = true;
        if let Some(r) = &fills.reader {
            // What it has not started is dropped; a dead reader answers `None`, with nothing to
            // take back.
            drop(r.cancel_queued());
        }
        fills.in_flight.clear();
        fills.layers.clear();
        if fills.staged.is_empty() {
            fills.reader = None;
        }
    }

    /// Experts admitted by [`Self::stage_ready_fills`] across every pool, since the session was
    /// created.
    pub fn fills(&self) -> u64 {
        self.pools.iter().map(|p| p.pager.fills()).sum()
    }

    /// Misses of every pool that were not fills: the experts tokens routed to and found absent.
    fn demand_misses(&self) -> u64 {
        self.pools
            .iter()
            .map(|p| p.pager.stats().misses)
            .sum::<u64>()
            - self.fills()
    }
}
