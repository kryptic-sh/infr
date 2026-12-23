//! What an allocation is refused for: the guard on the memory budget and on the allocation
//! count.

use super::*;

/// `Ok` when one more `VkDeviceMemory` fits under the device's `limit`
/// (`maxMemoryAllocationCount`), else the error a KV allocation is refused with: every KV cache
/// buffer is its own allocation, so the count grows with layers times slots. `live` is the exact
/// count the heap holds (`VulkanBackend::device_memory_allocations`); the numbers and the message
/// are the only part of the check infr keeps.
pub(crate) fn admit_memory_allocation(live: u64, limit: u64) -> Result<()> {
    if live < limit {
        return Ok(());
    }
    Err(be(format!(
        "KV cache allocation refused: it would be device memory allocation {} of the {limit} this \
         device allows at once (maxMemoryAllocationCount), and every KV cache buffer takes its \
         own. Lower --parallel or INFR_KV_SLOTS (each slot allocates its own KV buffers), or run \
         a model with fewer layers.",
        live + 1,
    )))
}

/// Smallest device-local commitment the VRAM budget guard checks: an allocation of its own (every
/// KV buffer is one) below it is let through unasked, as is a pooled buffer that lands in a shared
/// block already open, which commits nothing; a pooled buffer that opens a block is checked for
/// the whole block. Public so a caller proving that an allocation set MUST be refused (the seam's
/// KV refuse rung) can count exactly the allocations the guard will see.
pub const VRAM_GUARD_MIN_ALLOC: u64 = 1 << 20;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Device-memory budget guard: hard-error BEFORE a device-local allocation of `want` bytes
    /// that would exceed the budget. Over-committing does not fail cleanly on GPUs — the driver
    /// accepts the allocation and then evicts, which on a discrete card means reading weights back
    /// across PCIe (measured: a 41 GiB device-local run on a 24 GiB 7900 XTX quietly placed 18 GiB
    /// in GTT) and can end in a device-lost (TDR) mid-inference. The only safe failure point is
    /// here, at allocation time (mirrors the Metal backend's working-set guard).
    ///
    /// The budget comes from [`vram_info`], which counts device-local heaps on a discrete card and
    /// EVERY heap on a unified-memory part (where they are one pool of DDR — see its doc). Uses the
    /// LIVE per-heap budget when VK_EXT_memory_budget is present (it accounts for other processes
    /// and everything we already hold); otherwise falls back to this backend's tracked bytes
    /// against the total heap. The snapshot's `guard_headroom` (`memory.guard_headroom_mib`)
    /// absorbs allocation slop (alignment, pool block rounding) and driver-internal
    /// allocations. `INFR_VRAM_GUARD=0` disables the check
    /// (restoring the old fail-late behavior).
    ///
    /// Sub-MiB allocations skip the check (no per-tiny-alloc driver query; they cannot
    /// individually blow the budget and stay covered by the next large allocation's check).
    ///
    /// This is the guard for an allocation of its own of `want` bytes; `make_buf_ex` asks
    /// [`check_vram_commit`](Self::check_vram_commit) with what a pooled buffer commits.
    ///
    /// A refusal gives the held activation buffers (`recycle.rs`) back to the allocator, destroys
    /// the pool's empty blocks, and asks once more, as they are memory the guard counts as in use
    /// that nothing is using.
    pub(crate) fn check_vram_budget(&self, want: u64) -> Result<()> {
        match self.check_vram_commit(pool::Commit::Own(want)) {
            Err(_) if self.release_recycled() > 0 => {
                self.check_vram_commit(pool::Commit::Own(want))
            }
            checked => checked,
        }
    }

    /// [`check_vram_budget`](Self::check_vram_budget) for what an allocation commits (see
    /// [`pool::Commit`]). The live budget counts every pool block whole from the moment
    /// it is opened (held at the budget at open where the driver's own figure does not:
    /// [`VulkanShared::budget_ceiling`]), so a pooled buffer that lands in an open block's free
    /// space is charged nothing, and is let through unasked, while one that opens a block is
    /// charged the whole block, whatever its own size. Exact as far as the heap's plan of its shared blocks
    /// (`pool`) is exact; `make_buf_ex` runs it under the pool's lock, so no other allocation can
    /// take the free range it counted on. The live budget it reads can still move between the
    /// check and the allocation: with other processes, and with this process's own allocations
    /// that do not go through the pool and so do not wait for its lock — P2P exports and imports
    /// (`p2p.rs`) — made on another thread. (The unified-memory spill, `INFR_KV_OVERFLOW`'s host
    /// KV and the system-placed staging ring, `alloc_vram_mapped`, are made under the pool's lock;
    /// the spill's own check, of its size, and the ring's on unified memory run before it takes
    /// the lock.)
    pub(crate) fn check_vram_commit(&self, commit: pool::Commit) -> Result<()> {
        if !self.cfg.kernels.vulkan.vram_guard {
            return Ok(());
        }
        // The decision is `pool::admits`, over the same snapshot arithmetic as `kv_stays_in_vram`
        // (`budget_snapshot`, `pool::fits_budget`), so the hard guard here and the VRAM-first KV
        // spill can never disagree. The driver is asked only for a commitment the guard checks.
        let mut seen = None;
        let admitted = pool::admits(commit, || {
            let snapshot = self.budget_snapshot();
            seen = Some(snapshot);
            (snapshot.1, snapshot.2)
        });
        if admitted {
            return Ok(());
        }
        let (v, used, budget) = seen.expect("a refused commitment was checked against a reading");
        let want = commit.bytes();
        let heaps = if v.uma {
            "unified memory (all heaps — this GPU shares system RAM)"
        } else {
            "device-local"
        };
        let requested = match commit {
            pool::Commit::NewBlock { block, request } => format!(
                "{} requested (the new shared block a {} buffer opens)",
                fmt_bytes(block),
                fmt_bytes(request),
            ),
            _ => format!("{} requested", fmt_bytes(want)),
        };
        Err(be(format!(
            "{} budget exceeded: {requested} + {} already in use ({}) > {} budget ({} {heaps}{} \
                 minus {} headroom). Refusing to over-commit: exceeding it doesn't fail \
                 cleanly — the driver evicts (weights get read back over the bus) or the device is \
                 lost (TDR) mid-inference. Use a smaller context (INFR_CTX), a smaller/more- \
                 quantized model, close other GPU processes, or run on the CPU backend \
                 (INFR_DEV=cpu). INFR_VRAM_GUARD=0 overrides at your own risk.",
            if v.uma { "Unified-memory" } else { "VRAM" },
            fmt_bytes(used),
            if v.live {
                "live driver budget"
            } else {
                "tracked by this process; no VK_EXT_memory_budget"
            },
            fmt_bytes(budget),
            fmt_bytes(v.total),
            v.limit_note(),
            fmt_bytes(v.guard_headroom),
        )))
    }

    /// The device memory snapshot the guard decides against, with the bytes it counts as used
    /// (the live figure, or this backend's own tally without a live budget) and the budget that
    /// `used` is charged against ([`budget_snapshot_of`](Self::budget_snapshot_of)).
    ///
    /// Runs under the pool's lock (the admit closure), so it reads the device as it is, held
    /// activation buffers counted as in use, and never gives them back, which takes that lock.
    pub(crate) fn budget_snapshot(&self) -> (VramInfo, u64, u64) {
        Self::budget_snapshot_of(
            vram_info(&self.shared, true),
            self.shared.device_used.load(Ordering::Relaxed),
        )
    }

    /// [`budget_snapshot`](Self::budget_snapshot)'s arithmetic over a snapshot and this backend's
    /// own byte tally, pure so it is testable without a device.
    ///
    /// The budget is the snapshot's [`alloc_room`](VramInfo::alloc_room) spelled as a whole figure
    /// for [`pool::fits_budget`]: a live `used` is measured from the same free figure the headroom
    /// is taken off, so it is added back on; without a live budget `used` is this backend's own
    /// tally, which `fits_budget` subtracts from the ceiling itself. Either way the headroom is
    /// subtracted exactly once, from the value the snapshot carries.
    pub(crate) fn budget_snapshot_of(v: VramInfo, tracked_used: u64) -> (VramInfo, u64, u64) {
        let used = if v.live {
            v.total.saturating_sub(v.available)
        } else {
            tracked_used
        };
        let budget = if v.live {
            used.saturating_add(v.alloc_room())
        } else {
            v.alloc_room()
        };
        (v, used, budget)
    }
}
