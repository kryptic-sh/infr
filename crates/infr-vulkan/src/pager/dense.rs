//! The dense layer-streaming session.

use super::*;

// ─── Dense layer-streaming session ─────────────────────────────────────────────────────────────
//
// The MoE session (`pager/moe.rs`) is demand-driven (routing is GPU-decided, residency resolves per
// touch); dense streaming is the SCHEDULE-driven policy `infr_core::pager`'s module doc names: a dense
// forward visits layers in one fixed order every pass, so the host knows every "miss" in advance
// and needs NO readbacks, NO LUT hop and NO paged kernel twins at all. One block = one per-layer
// weight tensor GROUP exactly as the seam uploads it (a fused qkv or gate_up concat is one
// block; split tensors are one block each) — every dense kernel already reads its weight from a
// `w_off` ELEMENT offset (the stacked-MoE-tensor convention), so a streamed dispatch computes the
// resident slot's base BYTE address (`arena_addr + slot * slot_bytes`, 64-bit — see
// `GpuPager::arena_addr`/`DensePagerSession::stage`) and rides the op's own `w_off` on top as a
// within-slot element offset, exactly like the resident path's binding + offset.
// Pools are keyed per (dtype, padded byte stride) tensor class — same reasoning as the MoE
// per-(role, slot_bytes) pools (fixed slot offsets require uniform strides; mixed-precision GGUFs
// bump a subset of layers' tensors to a wider format).
//
// Rejected alternatives (design notes for the seam this replaces):
//   - Descriptor-level (buffer, offset) rebinding: `Recorder::bind_descriptors` binds
//     `(buffer, 0, WHOLE_SIZE)` through ~seventy dispatch helpers — threading a per-binding
//     offset through every signature is a much bigger, riskier diff than reusing the `w_off`
//     element offset the kernels already take, and buys nothing (same descriptor write count).
//   - `-DPAGED` LUT twins of the dense kernels (the MoE route): pointless indirection — the host
//     knows the slot at record time, so the offset can be baked directly; a LUT hop would add a
//     device dependency for information the host already has.
//   - Embeddings / lm_head / norms / biases stay RESIDENT: norms and biases are consumed by ops
//     with no weight-offset support and are tiny (a few KB/layer); token_embd/lm_head are read at
//     every token edge — streaming lm_head would add its full bytes to every token's PCIe bill
//     with zero locality to exploit, a strict loss.

/// The tier a streamed dense block's bytes come from when VRAM misses.
pub enum DenseBytes {
    /// One or more consecutive zero-copy views into the GGUF mmap, in upload order — a fused
    /// qkv/gate_up block lists its component tensors so the concat never materializes in host RAM.
    /// The fits-in-host-RAM fast path, and what every model took before the host tier existed.
    Mmap(Vec<Arc<dyn AsRef<[u8]> + Send + Sync>>),
    /// The pool's host DRAM tier ([`DensePoolSpec::host`]), under this block's own `block_id` —
    /// the model does not fit host RAM either, so its bytes are read from the model file into a
    /// bounded arena instead of being left to the OS page cache.
    Host,
}

/// Where one streamed dense block's bytes live ([`DenseBytes`]), plus the block's schedule id
/// within its pool (ascending layer order — the cyclic-sweep key
/// `infr_core::pager::Pager::schedule` expects). The id keys BOTH tiers: a pool's host pager holds
/// exactly the same block set under the same ids, so one number locates a block in either.
pub struct DenseSource {
    pub bytes: DenseBytes,
    pub block_id: u32,
}

/// A dense streaming session's counters summed over its pools
/// ([`crate::VulkanBackend::dense_pager_totals`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct DenseTotals {
    /// The VRAM arenas' residency counters.
    pub vram: PagerStats,
    /// Blocks the host tiers read off the model file; 0 without a host tier.
    pub file_reads: u64,
    /// Weight groups registered to stream.
    pub groups: usize,
}

/// One dense pool's fixed layout: every block in it is `dtype` and shares `slot_bytes` (the PADDED
/// stride, [`crate::linear::dense_stream_slot_stride`]: whole quant blocks at the dtype's slot
/// alignment, so every slot base is block- and kernel-aligned). The arena is a `bufferDeviceAddress` buffer read by 64-bit
/// pointer (see [`DensePagerSession`]), so `n_slots` is bounded only by the VRAM budget share (and
/// the seam's floor) — there is NO per-arena `maxStorageBufferRange` cap and NO u32 element-reach
/// cap (a slot's base byte address is computed in 64-bit; the op's `w_off` element offset rides on
/// top within the kernel). Contrast the resident/SSBO path, which those two caps DID bind.
pub struct DensePoolSpec {
    /// The weight dtype every block in the pool holds.
    pub dtype: infr_core::DType,
    pub slot_bytes: usize,
    pub n_slots: usize,
    pub n_blocks: usize,
    /// This pool's tier BELOW VRAM, or `None` to read every miss from the mmap (the fast path).
    ///
    /// One host pager per pool rather than one per model: a pool is already exactly a block-size
    /// class, which is the uniform-slot shape [`HostPager`] needs, so the two tiers agree on both
    /// the block set and its ids with no mapping table between them.
    pub host: Option<Arc<HostPager>>,
}

pub(super) struct DensePool {
    spec: DensePoolSpec,
    pub(super) pager: GpuPager,
}

impl DensePool {
    /// Slot `slot`'s base BYTE address: arena base + `slot * slot_bytes`, in 64-bit (the BDA
    /// arena's `arena_addr()`; the streamed kernel dereferences this pointer). No cap: the multiply
    /// and the address are 64-bit, so an arena of any size the VRAM budget allows is addressable.
    fn slot_addr(&self, slot: u32) -> u64 {
        self.pager.arena_addr() + slot as u64 * self.spec.slot_bytes as u64
    }
}

/// Layout for [`DensePagerSession::new`] — like [`MoePagerLayout`], sized up front so the session
/// exists (and `Backend::dense_paged` answers truthy) BEFORE the seam's weight-load closure binds
/// the first placeholder.
pub struct DensePagerLayout {
    pub pools: Vec<DensePoolSpec>,
    /// Pinned upload ring total bytes (two fence-rotated halves); `0` = [`ring_bytes`]'s
    /// floor. Each half is floored at the largest pool slot so one miss always fits.
    pub ring_bytes: usize,
}

/// One model's whole dense layer-streaming session: per-(dtype, stride) arena pools + the shared
/// pinned upload ring. Same ownership story as [`MoePagerSession`] (lives on the `VulkanBackend`
/// handle, `None` for every non-streamed model — zero cost on the resident path). A model is
/// either MoE-paged or dense-streamed, never both (the seam errors on the mixed case).
pub struct DensePagerSession {
    pub(super) pools: Vec<DensePool>,
    /// `buffer_identity(placeholder)` -> (pool index, source) for every streamed block. A
    /// resident tensor's buffer is never registered here — the adapter's lookup misses and the
    /// op lowers through the ordinary resident path.
    pub(super) sources: HashMap<usize, (usize, DenseSource)>,
    pub(super) ring: Box<dyn Buffer>,
    pub(super) ring_half_bytes: usize,
    pub(super) print_stats: bool,
    /// Whether a `paging.trace` write failure was already reported (see [`flush_traces`]).
    pub(super) trace_failure_reported: bool,
    /// Epoch moves forced by [`Self::force_epoch_move`], added into [`Self::placement_epoch`].
    forced_epoch_moves: u64,
}

impl DensePagerSession {
    /// [`GpuPager::forget_unsubmitted`] over every pool: recording `serial` is being discarded.
    pub fn forget_unsubmitted(&mut self, serial: u64) {
        for p in &mut self.pools {
            p.pager.forget_unsubmitted(serial);
        }
    }

    pub fn new(vk: &VulkanBackend, layout: DensePagerLayout) -> Result<Self> {
        // The streamed kernels read the arena by 64-bit device address (native_weight_addr.glsl), so
        // BDA is required; device init refuses a device without it.
        let mut pools = Vec::with_capacity(layout.pools.len());
        let mut max_slot = 4usize;
        let trace = TraceFile::for_config(vk.cfg().paging.trace.as_deref())?;
        for (i, spec) in layout.pools.into_iter().enumerate() {
            max_slot = max_slot.max(spec.slot_bytes);
            // A slot sits at the arena base plus a multiple of `slot_bytes`, so it is aligned for
            // the pool's kernels exactly when the stride and the base both are.
            let align = crate::linear::dense_stream_slot_align(spec.dtype);
            if crate::linear::dense_stream_slot_stride(spec.dtype, spec.slot_bytes)
                != spec.slot_bytes
            {
                return Err(be(format!(
                    "dense pool {i}: a {:?} slot stride of {} bytes is not whole blocks at {align}-                     byte alignment",
                    spec.dtype, spec.slot_bytes
                )));
            }
            // Dense-streaming pool: the arena is a `bufferDeviceAddress` buffer the streamed
            // kernels read through a 64-bit pointer, so it may span as much VRAM as the budget
            // allows — no `maxStorageBufferRange` cap (the pre-BDA ~4 GiB-per-pool ceiling this
            // lifts), no u32 element-reach cap.
            let mut pager = GpuPager::new(vk, spec.n_blocks, spec.n_slots, spec.slot_bytes)?;
            if !pager.arena_addr().is_multiple_of(align as u64) {
                return Err(be(format!(
                    "dense pool {i}: arena address {:#x} is not {align}-byte aligned for {:?}",
                    pager.arena_addr(),
                    spec.dtype
                )));
            }
            if let Some(t) = &trace {
                let label = format!("dense pool{i}/{}B", spec.slot_bytes);
                if let Some(h) = &spec.host {
                    h.trace_to(t, format!("{label} host"), spec.n_blocks)?;
                }
                pager.trace_to(
                    t,
                    PoolInfo {
                        tier: Tier::Vram,
                        label,
                        n_blocks: spec.n_blocks,
                    },
                )?;
            }
            pools.push(DensePool { pager, spec });
        }
        let ring_total = if layout.ring_bytes > 0 {
            layout.ring_bytes
        } else {
            ring_bytes(0, vk.cfg().paging.ring)
        };
        // Each half must hold the largest slot or `stage` could never make progress on that pool.
        let ring_half_bytes = (ring_total / 2).max(max_slot);
        let ring = vk.alloc_uninit(2 * ring_half_bytes, BufferUsage::Staging)?;
        Ok(Self {
            pools,
            sources: HashMap::new(),
            ring,
            ring_half_bytes,
            print_stats: vk.cfg().paging.stats,
            trace_failure_reported: false,
            forced_epoch_moves: 0,
        })
    }

    /// The placement epoch: it moves whenever any pool places a block in a slot or takes one out
    /// ([`GpuPager::placements`], summed over the pools), and on [`Self::force_epoch_move`]. A
    /// recording that bakes slot addresses ([`Self::resident_addr`]) is valid exactly while this
    /// reads what it read when the addresses were taken.
    pub fn placement_epoch(&self) -> u64 {
        self.pools.iter().map(|p| p.pager.placements()).sum::<u64>() + self.forced_epoch_moves
    }

    /// Move [`Self::placement_epoch`] without changing any placement — a test's way to make a
    /// recording that baked slot addresses stale while every block stays where it was.
    pub fn force_epoch_move(&mut self) {
        self.forced_epoch_moves += 1;
    }

    /// The arena BYTE address `buf_id`'s block is resident at, or `None` when it is not resident.
    /// No mutation: no recency, no counters, no trace (contrast [`Self::stage`]). An error for a
    /// buffer that is not a registered streamed block.
    pub fn resident_addr(&self, buf_id: usize) -> Result<Option<u64>> {
        let (pool_idx, src) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("dense pager: address of an unregistered buffer"))?;
        let pool = &self.pools[*pool_idx];
        Ok(pool
            .pager
            .resident_slot(src.block_id)
            .map(|slot| pool.slot_addr(slot)))
    }

    /// Register one streamed block — called from the seam's weight-load closure (once per
    /// streamed weight group) instead of uploading it. `pool` indexes [`DensePagerLayout::pools`]
    /// (the seam enumerates the layout and the registrations from the same plan, so a mismatch is
    /// a seam bug — validated loudly here).
    pub fn register(&mut self, pool: usize, buf_id: usize, source: DenseSource) -> Result<()> {
        let p = self
            .pools
            .get(pool)
            .ok_or_else(|| be(format!("dense pager: pool index {pool} out of range")))?;
        let total: usize = match &source.bytes {
            DenseBytes::Mmap(segments) => segments.iter().map(|s| expert_bytes(s).len()).sum(),
            // Asking the host tier for the size doubles as the check that the seam registered the
            // block there first — a `Host` source whose block is unknown below would otherwise
            // fail only later, mid-generation, on the first miss.
            DenseBytes::Host => {
                let host = p.spec.host.as_ref().ok_or_else(|| {
                    be(format!(
                        "dense pager: pool {pool} has no host tier for host-backed block {}",
                        source.block_id
                    ))
                })?;
                host.block_bytes(source.block_id).ok_or_else(|| {
                    be(format!(
                        "dense pager: block {} is not registered with pool {pool}'s host tier",
                        source.block_id
                    ))
                })?
            }
        };
        if total > p.spec.slot_bytes {
            return Err(be(format!(
                "dense pager: block bytes ({total}) exceed pool {pool}'s slot stride ({})",
                p.spec.slot_bytes
            )));
        }
        if source.block_id as usize >= p.spec.n_blocks {
            return Err(be(format!(
                "dense pager: block id {} out of range for pool {pool} ({} blocks)",
                source.block_id, p.spec.n_blocks
            )));
        }
        self.sources.insert(buf_id, (pool, source));
        Ok(())
    }

    /// Whether `buf_id` (see [`buffer_identity`]) is a registered streamed block — the adapter's
    /// per-`Op::Linear` dispatch check.
    pub fn is_streamed(&self, buf_id: usize) -> bool {
        self.sources.contains_key(&buf_id)
    }

    /// Whether every pool has a slot for each of its blocks, so nothing is ever evicted: the
    /// residency pager hands out a free slot before it picks a victim
    /// (`infr_core::pager::Pager`'s `take_slot`), and a placement that is taken back (a failed
    /// fill, a discarded recording) returns its slot to the free list. Each block is then staged
    /// once and hit on every later pass.
    pub fn holds_every_block(&self) -> bool {
        self.pools
            .iter()
            .all(|p| p.pager.n_slots() >= p.spec.n_blocks)
    }

    /// How many weight groups are registered to stream.
    pub fn n_streamed(&self) -> usize {
        self.sources.len()
    }

    /// Ensure `buf_id`'s block is resident, staging a miss through `rec`-recorded ring→arena
    /// copies at `half_base + *cursor`. Returns the resident slot's arena base BYTE address (the
    /// streamed dispatch sets `w_addr` to it and adds the op's own `w_off` element offset on top —
    /// see native_weight_addr.glsl and [`crate::recorder::Recorder::linear_native_at`]), or
    /// `None` when the current ring half can't hold the miss — the caller rotates the ring
    /// (pipelined submit) and re-calls. The address is computed in 64-bit, so no arena size
    /// overflows it (the u32 element-reach the SSBO path needed is gone). Residency rides the exact
    /// cyclic-sweep policy (`infr_core::pager::Pager::schedule`); one block = one touch batch (the
    /// epoch guard protects it across the caller's rotations).
    ///
    /// # Ordering the arena
    ///
    /// A slot is written only by the ring→arena copies this records (`TRANSFER_WRITE`) and read
    /// only by streamed dispatches through a 64-bit pointer (`SHADER_READ`), which the recorder's
    /// buffer hazard tracker cannot see. So a COPY is bracketed by two
    /// [`crate::recorder::Recorder::arena_stream_barrier`]s, and a hit records none:
    ///
    /// - A pipeline barrier orders every command before it in submission order against every
    ///   command after it, across command buffers and submits on the backend's one queue. Arena
    ///   commands reach the queue in two ways. A static forward (the adapter's `execute_static`,
    ///   and the adapter's `stage_for_replay`, which records only copies) submits each segment
    ///   before opening the next and ends with a blocking submit, so its recording order is its
    ///   submission order. A decode replay (the adapter's `current_replay`) records no copy, only
    ///   reads, and is covered by the last item below. Other submits reach the same queue in
    ///   between (scratch zero-fills, uploads, the positions readback fallback) but none of them
    ///   reads or writes a dense arena; nothing outside this fn writes one. Two forwards never
    ///   interleave their recordings, and that is the caller's to guarantee: the backend does not
    ///   serialise executes itself, so a session does it by `&mut`, and `serve --parallel` by its
    ///   step baton (`RequestCtx::gate_pass`), held across each whole execute (a prefill chunk, a
    ///   decode step or a chained chunk). This session's mutex is no substitute: a static forward
    ///   holds it only for one `stage` call, so another thread could see a block placed whose copy
    ///   is recorded but not yet submitted. A replay holds it from its epoch check to its
    ///   completion (last item), which keeps `stage` calls out of that window but cannot make an
    ///   unsubmitted copy visible.
    /// - RAW: the barrier after a copy is recorded into the same recorder before this returns, and
    ///   segments are cut only between ops, so no cut can fall between a copy and its barrier.
    ///   Every dispatch that reads the slot's current bytes is recorded after that barrier: the
    ///   op this call stages for, the other Linears of a fused block that hit it later, any later
    ///   forward, whether an early-submit cut, a ring rotation or a blocking submit separates them.
    ///   A hit therefore needs no barrier of its own; its block's last write already has one.
    /// - WAR: a miss may overwrite a slot that dispatches recorded earlier still read (an evicted
    ///   block's, possibly in an earlier segment still executing). The barrier before the copy
    ///   orders all of them before it. A hit writes nothing, so it has no WAR to order.
    /// - WAW: a second copy into a slot is after the first copy's own trailing barrier.
    /// - A copy in a recording that is discarded never runs; [`Self::forget_unsubmitted`] takes its
    ///   placement back, so no later hit relies on it.
    /// - A replayed decode recording is made only for a session that holds every block, and bakes
    ///   the slot addresses [`Self::resident_addr`] gave it together with the
    ///   [`Self::placement_epoch`] they were read at. RAW: each block it reads was resident when
    ///   it was recorded, so that block's copy and its trailing barrier went into a static forward
    ///   or the staging pass, and that forward had ended with its blocking submit before the
    ///   recording was made (executes are serialised, above, and a copy whose recording was
    ///   discarded or failed to submit is taken back, which moves the epoch). The barrier is
    ///   therefore earlier in submission order than every replay, and its second scope
    ///   (`COMPUTE_SHADER`, `SHADER_READ`) covers the replay's pointer reads, so a replay needs
    ///   no barrier of its own for the arena: the leading global barrier a GPU-position recording
    ///   opens with is not what orders it, and a recording made with `INFR_NO_GPU_POS`, which has
    ///   none, is ordered the same way. WAR: holding every block, a miss copies only into a free
    ///   slot, and a slot a recording reads is not free while its block stays placed. A block
    ///   leaves its slot only through a placement change ([`Self::forget_unsubmitted`] or a
    ///   rolled-back miss), which moves the epoch. The adapter reads the epoch under this
    ///   session's lock immediately before every replay submit, re-records if it moved, and holds
    ///   the lock until the replay has completed, so no `stage` can run between the check and the
    ///   end of the replay, whichever sequence of `serve --parallel` it stages for. A replay whose
    ///   submit fails part-way first waits for the segments it did submit
    ///   (`RecordedCmd::replay`); one whose wait fails has lost the device, which runs nothing
    ///   more.
    ///
    /// The barrier is a full compute/transfer one, so recording it on a hit as well would also
    /// serialise independent dispatches the hazard tracker lets overlap, for no ordering gained.
    pub fn stage(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        half_base: usize,
        cursor: &mut usize,
        buf_id: usize,
    ) -> Result<Option<u64>> {
        let Self {
            pools,
            sources,
            ring,
            ring_half_bytes,
            ..
        } = self;
        let (pool_idx, src) = sources
            .get(&buf_id)
            .ok_or_else(|| be("dense pager: stage on an unregistered buffer"))?;
        let pool = &mut pools[*pool_idx];
        let id = src.block_id;
        let hit = pool.pager.is_resident(id);
        if !hit && *cursor + pool.spec.slot_bytes > *ring_half_bytes {
            return Ok(None); // half full — caller rotates and re-calls
        }
        pool.pager.begin_batch();
        if !hit {
            // WAR: every arena read recorded so far before this miss's copy (see the fn doc).
            rec.arena_stream_barrier();
        }
        // Pass the source through by reference — `schedule_staged` derefs mmap segments via
        // `expert_bytes` and pins a host block in place, so neither tier materializes a copy here.
        let (slot, consumed) = pool.pager.schedule_staged(
            rec,
            ring.as_ref(),
            half_base + *cursor,
            id,
            &src.bytes,
            pool.spec.host.as_deref(),
        )?;
        *cursor += consumed;
        if consumed > 0 {
            // RAW: the copy before every later dispatch that reads the slot (see the fn doc).
            rec.arena_stream_barrier();
        }
        Ok(Some(pool.slot_addr(slot)))
    }

    pub fn ring_half_bytes(&self) -> usize {
        self.ring_half_bytes
    }

    /// Per-pool `(VRAM residency, host tier)` counters, in pool order. Replayed decode steps are
    /// not in them (see [`Self::print_stats_if_enabled`]).
    ///
    /// The host half is what separates a VRAM miss the DRAM tier absorbed from one that reached the
    /// disk — the two are indistinguishable in every other number this session reports, and a
    /// three-tier path where one of those cases never runs looks exactly like one where it works.
    pub fn pool_stats(&self) -> Vec<(PagerStats, Option<infr_core::hostpager::HostPagerStats>)> {
        self.pools
            .iter()
            .map(|p| (p.pager.stats(), p.spec.host.as_ref().map(|h| h.stats())))
            .collect()
    }

    /// [`MoePagerSession::flush_trace`]'s dense twin.
    pub fn flush_trace(&mut self) -> Result<()> {
        let pools = self
            .pools
            .iter_mut()
            .map(|p| (&mut p.pager, p.spec.host.as_ref()));
        flush_traces(pools, &mut self.trace_failure_reported)
    }

    /// `paging.stats` (`INFR_PAGER_STATS=1`): per-pool hit/miss/eviction counters (cyclic-sweep
    /// hit rate = `(n_slots-1) / n_blocks` per pass at steady state — the honest expectation to
    /// check against).
    ///
    /// The counters count [`Self::stage`] calls, so they cover static forwards (prefill, and every
    /// decode step of a session that cannot hold every block) and the staging pass before a decode
    /// recording. A replayed decode step makes no `stage` call and counts nothing: on a session
    /// that holds every block, decode adds no hits once it replays.
    pub fn print_stats_if_enabled(&self) {
        if !self.print_stats {
            return;
        }
        for (i, p) in self.pools.iter().enumerate() {
            let s = p.pager.stats();
            tracing::info!(
                "[dense pager] pool{i}/{:.1}MB: {} slots={}/{}",
                p.spec.slot_bytes as f64 / 1e6,
                stats_suffix(&s),
                p.spec.n_slots,
                p.spec.n_blocks,
            );
            // The tier below, when there is one. Its READS are the line that matters: a VRAM miss
            // that the host tier also missed is what actually touched the disk, and nothing else
            // reported here distinguishes those two from each other.
            if let Some(h) = &p.spec.host {
                let hs = h.stats();
                tracing::info!(
                    "[dense pager]   host{i}: {} slots={} reads={} ({} streamed past the arena) \
                     {:.2}GB from disk",
                    stats_suffix(&hs.pager),
                    h.n_slots(),
                    hs.reads,
                    hs.streamed,
                    hs.bytes_read as f64 / 1e9,
                );
            }
        }
    }
}

/// `VulkanBackend::dense_pager`'s field type — same locking story as [`MoePagerCell`].
pub type DensePagerCell = Mutex<Option<DensePagerSession>>;
