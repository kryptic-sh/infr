//! What a `BufferUsage::KvCache` allocation costs the driver, measured.

use super::*;

/// One of the two sizes [`kv_alloc_cost_from`] can split [`KvAllocCost`]'s classes at: 2 MiB,
/// the large page GPU MMUs map big allocations with. The probes measure each class separately
/// ([`KV_COST_PROBES`]), so a driver that maps large allocations with large pages does not have
/// that step charged to every small buffer.
pub const KV_LARGE_FROM: u64 = 2 * 1024 * 1024;

/// A probe size that is an exact multiple of every page up to its own size, so what a driver
/// commits past it is a cost per allocation, or a page coarser than it.
pub const KV_PROBE_EXACT: u64 = 64 * 1024;

/// A probe size a word past half of [`KV_PROBE_EXACT`]: a driver commits less than
/// [`KV_PROBE_EXACT`] for it only with a page of a quarter of that or less, past whose multiple it
/// then sits a word, so the step its class must take covers that page; [`kv_alloc_cost_from`] can
/// split the classes just past it.
pub const KV_PROBE_MID: u64 = KV_PROBE_EXACT / 2 + 4;

/// The dedicated allocations [`probe_kv_alloc_cost`] measures: a word (the placeholder's size),
/// [`KV_PROBE_MID`], [`KV_PROBE_EXACT`] and a word past it, and a word past [`KV_LARGE_FROM`].
/// Kept small on purpose: on a unified-memory device the pages a probe frees stay counted as in
/// use by the live budget for a while, so every probed byte is room the context fit does not see
/// (a probe a word past `DEDICATED_MIN` cost about 80 MiB of reported room on the integrated GPU
/// here). A driver that rounds only allocations larger than the largest probe further is not
/// seen; sizes between probes are priced by the step their class measured.
pub const KV_COST_PROBES: [u64; 5] = [
    4,
    KV_PROBE_MID,
    KV_PROBE_EXACT,
    KV_PROBE_EXACT + 4,
    KV_LARGE_FROM + 4,
];

/// Allocations [`dedicated_commit`] measures per attempt at a probe size.
const KV_COST_PROBE_ROUNDS: usize = 3;

/// How far one attempt's rounds may disagree and still count as one figure
/// ([`dedicated_commit`]): one [`KV_PROBE_EXACT`]. The driver commits the same for each round of
/// one size, so rounds that differ saw something else land in the usage between their readings;
/// when any of them was not, the attempt's figure is off by no more than this.
pub const KV_COST_PROBE_SPREAD: u64 = KV_PROBE_EXACT;

/// Attempts [`dedicated_commit`] makes before it calls a probe size unmeasured.
const KV_COST_PROBE_ATTEMPTS: usize = 3;

/// The most one probe allocation may add to the usage past its own size and still be taken as
/// what the driver commits for it ([`dedicated_commit`]): far past any per-allocation cost or
/// memory a driver sets up for a heap. A round past it saw something other than the probe's
/// allocation in the process-wide usage, and every round of an attempt can see the same, so
/// agreement alone does not rule it out.
pub const KV_COST_PROBE_MAX_OVER: u64 = 64 << 20;

/// The small-class step [`kv_alloc_cost_from`] assumes where it measured none (no
/// `VK_EXT_memory_budget`, a heap usage that does not move, or probes the device refused):
/// D3D12's default resource placement alignment, taken as a plausible driver granule. A guess, not
/// a figure measured on any device here.
pub const KV_SMALL_STEP_UNMEASURED: u64 = 64 * 1024;

/// The large-class step [`kv_alloc_cost_from`] assumes where it measured none: the large page
/// itself ([`KV_LARGE_FROM`]), the most a driver mapping large allocations with large pages
/// would round one up by. A guess, not a figure measured on any device here.
pub const KV_LARGE_STEP_UNMEASURED: u64 = KV_LARGE_FROM;

/// What the driver commits for a dedicated allocation of `buffer`'s memory requirements `req`,
/// measured as the process heap usage it adds, made in the first device-local type the buffer
/// accepts (the one the pool picks for a `Location::GpuOnly` request) with the flags a KV
/// buffer's memory carries.
///
/// Measured beside a warm-up allocation of the same size and type, held for the whole
/// measurement: a driver can set memory up for the first allocation a heap holds and release it
/// with the last, and a KV buffer is never a heap's only allocation, since the weights and
/// activations are there first, so priced on such a reading every buffer of a cache would carry
/// that memory. Each attempt makes [`KV_COST_PROBE_ROUNDS`] allocations one after the other, each
/// freed before the next; an attempt counts only when its rounds agree within
/// [`KV_COST_PROBE_SPREAD`], and then gives the largest, since the usage is the whole process's
/// and a free landing between two readings lowers a round as an allocation raises one, and a
/// price below the commitment lets the guard admit what the device then refuses. After
/// [`KV_COST_PROBE_ATTEMPTS`] attempts that disagree or saw a round past
/// [`KV_COST_PROBE_MAX_OVER`], or without a heap usage to read, when the usage does not move, or
/// when the device refuses the allocations: `None`.
fn dedicated_commit(
    s: &VulkanShared,
    buffer: vk::Buffer,
    req: &vk::MemoryRequirements,
) -> Option<u64> {
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed.
    let mp = unsafe {
        s.instance
            .get_physical_device_memory_properties(s.physical_device)
    };
    let ty = (0..reported_types(&mp).len() as u32).find(|&i| {
        req.memory_type_bits & (1 << i) != 0
            && mp.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    })?;
    let allocate = |dedicated_to: Option<vk::Buffer>| {
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default();
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        if let Some(b) = dedicated_to {
            dedicated = dedicated.buffer(b);
            info = info.push_next(&mut dedicated);
        }
        // SAFETY: `info` and what it chains are locals; the type is one the buffer accepts and the
        // size its requirement, and the device-address flag's feature is one device init requires.
        // `buffer`, when dedicated to, is not bound to any memory.
        unsafe { s.device.allocate_memory(&info, None) }.ok()
    };
    let warm = allocate(None)?;
    let measured = (0..KV_COST_PROBE_ATTEMPTS).find_map(|_| {
        let mut added = Vec::with_capacity(KV_COST_PROBE_ROUNDS);
        for _ in 0..KV_COST_PROBE_ROUNDS {
            let before = process_heap_usage(s)?;
            let memory = allocate(Some(buffer))?;
            let after = process_heap_usage(s);
            // SAFETY: `memory` was allocated just above and nothing was bound to it or submitted
            // with it.
            unsafe { s.device.free_memory(memory, None) };
            added.push(after?.saturating_sub(before));
        }
        probe_attempt_commit(&added, req.size)
    });
    // SAFETY: `warm` was allocated above and nothing was bound to it or submitted with it.
    unsafe { s.device.free_memory(warm, None) };
    measured.filter(|&c| c > 0)
}

/// What one attempt of [`dedicated_commit`] at an allocation of `size` bytes, whose rounds added
/// `rounds` to the usage, says the driver commits: the largest round, when every round lies within
/// [`KV_COST_PROBE_MAX_OVER`] past `size` and they agree within [`KV_COST_PROBE_SPREAD`];
/// otherwise `None`, for the next attempt.
pub fn probe_attempt_commit(rounds: &[u64], size: u64) -> Option<u64> {
    let (lo, hi) = (*rounds.iter().min()?, *rounds.iter().max()?);
    (hi <= size.saturating_add(KV_COST_PROBE_MAX_OVER) && hi - lo <= KV_COST_PROBE_SPREAD)
        .then_some(hi)
}

/// The smallest power of two, at least `floor`, that rounds `size` up to at least `committed`
/// bytes: the step an estimate must round `size` by so that it is never below what a dedicated
/// allocation of it was measured to commit.
pub fn rounding_that_covers(size: u64, floor: u64, committed: u64) -> u64 {
    let mut step = floor.max(1).next_power_of_two();
    while size.next_multiple_of(step) < committed {
        step *= 2;
    }
    step
}

/// One measured probe of [`KV_COST_PROBES`]: its size, its memory-requirements alignment, and
/// what a dedicated allocation of it committed (`None` when that could not be measured).
#[derive(Clone, Copy, Debug)]
pub struct KvProbe {
    pub(crate) size: u64,
    pub(crate) alignment: u64,
    pub(crate) committed: Option<u64>,
}

/// The [`KvAllocCost`] the probes support. Returns whether anything was measured.
///
/// The per-allocation overhead is the least any measured probe committed past its size: a cost
/// every allocation pays is never more than that, and a driver's rounding only adds to it, so the
/// figure can over-state the cost by a probe's rounding but never under-state it. 0 where nothing
/// was measured.
///
/// The classes split just past [`KV_PROBE_MID`] or at [`KV_LARGE_FROM`], whichever prices the
/// measured probes lower in all (a tie keeps [`KV_LARGE_FROM`]): a driver whose pages grow
/// between [`KV_PROBE_MID`] and [`KV_PROBE_EXACT`] would otherwise have the coarser page charged
/// to every small buffer. The finer split is a candidate only where [`KV_PROBE_MID`] was
/// measured and committed less than [`KV_PROBE_EXACT`]: then, as the largest probe of its small
/// class, it sets a step that covers the page at its size, and so every smaller size's, and every
/// size past it takes the large class's step, which over-prices a size between the two probes
/// rather than under-pricing it. Both rest on a driver's pages being powers of two that do not
/// shrink as the size grows. Each class's step is the smallest power of two, at least the class's
/// memory-requirements alignment, that prices every measured probe of the class, overhead added,
/// at no less than it committed; a class with no measured probe takes its unmeasured guess.
pub fn kv_alloc_cost_from(probes: &[KvProbe]) -> (KvAllocCost, bool) {
    let measured = || probes.iter().filter_map(|p| Some((p.size, p.committed?)));
    let overhead = measured()
        .map(|(size, c)| c.saturating_sub(size))
        .min()
        .unwrap_or(0);
    let cost_at = |large_from: u64| {
        let step = |large: bool, unmeasured: u64| {
            let class = || {
                probes
                    .iter()
                    .filter(move |p| (p.size >= large_from) == large)
            };
            let floor = class()
                .map(|p| p.alignment)
                .fold(fill_span(1), u64::max)
                .next_power_of_two();
            let covering = class()
                .filter_map(|p| {
                    let c = p.committed?;
                    Some(rounding_that_covers(
                        p.size,
                        floor,
                        c.saturating_sub(overhead),
                    ))
                })
                .max();
            (
                covering.unwrap_or(unmeasured).max(floor),
                covering.is_some(),
            )
        };
        let (small, small_measured) = step(false, KV_SMALL_STEP_UNMEASURED);
        let (large, large_measured) = step(true, KV_LARGE_STEP_UNMEASURED);
        (
            KvAllocCost::new(small, large, large_from, overhead),
            small_measured || large_measured,
        )
    };
    let priced =
        |cost: &KvAllocCost| -> u64 { measured().map(|(size, _)| cost.committed(size)).sum() };
    let default = cost_at(KV_LARGE_FROM);
    if !measured().any(|(size, c)| size == KV_PROBE_MID && c < KV_PROBE_EXACT) {
        return default;
    }
    let finer = cost_at(KV_PROBE_MID + 1);
    if priced(&finer.0) < priced(&default.0) {
        finer
    } else {
        default
    }
}

/// [`Backend::kv_alloc_cost`] for this device, measured off dedicated allocations of
/// [`KV_COST_PROBES`] with the KV usage ([`dedicated_commit`], [`kv_alloc_cost_from`]). Every KV
/// buffer has its own `VkDeviceMemory` (`make_alloc`), and Vulkan reports neither the driver's
/// rounding of one nor any cost per allocation, so they are measured. Run once, when the backend
/// is built and before anything reads its memory budget: on a unified-memory device the probes'
/// freed pages lower the live budget for a while, and a probe run between two budget reads of one
/// sizing decision (as running it on first use did) moved a run on the integrated GPU from an
/// f16 to a q8_0 cache at the same limit. Logged at debug level.
pub fn probe_kv_alloc_cost(s: &VulkanShared) -> (KvAllocCost, bool) {
    let probes: Vec<KvProbe> = KV_COST_PROBES
        .iter()
        .filter_map(|&size| {
            let ci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            // SAFETY: `ci` is a local with a non-zero size from `KV_COST_PROBES`.
            let buffer = match unsafe { s.device.create_buffer(&ci, None) } {
                Ok(b) => b,
                Err(e) => {
                    tracing::warn!("KV allocation probe of {size} B: create_buffer: {e}");
                    return None;
                }
            };
            // SAFETY: `buffer` was just created on this device.
            let req = unsafe { s.device.get_buffer_memory_requirements(buffer) };
            let committed = dedicated_commit(s, buffer, &req);
            // SAFETY: `buffer` was never bound or used by a command.
            unsafe { s.device.destroy_buffer(buffer, None) };
            Some(KvProbe {
                size,
                alignment: req.alignment,
                committed,
            })
        })
        .collect();
    let (cost, measured) = kv_alloc_cost_from(&probes);
    tracing::debug!(?probes, ?cost, measured, "KV allocation cost");
    (cost, measured)
}
