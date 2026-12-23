//! What a device is asked or measured: the extension property lists, the KV allocation cost and
//! the kernel self-tests run at init.

use super::*;

/// The UMA OVERFLOW memory type: a host-visible type on a NON-device-local heap. `None` on a
/// discrete GPU (never probed) and on any UMA part that doesn't expose one.
///
/// This is the other half of the unified-memory fix, and without it widening the budget is not
/// merely useless but actively harmful. `vram_info` budgets a UMA part against ALL heaps, but
/// The pool, asked for `Location::GpuOnly` (`heapr_vulkan::memory_type_for`), resolves it to the FIRST
/// DEVICE_LOCAL memory type and never falls back — so every allocation lands on the device-local
/// heap no matter how full it is. RADV does not enforce the heap size (a 41 GiB run of 1 GiB
/// allocations succeeded on a "21.47 GiB" heap), so nothing errors; the kernel simply can no longer
/// validate the buffer list and the next SUBMIT dies with "Not enough memory for command
/// submission" — a device-lost, i.e. exactly the silent-degradation failure the guard exists to
/// prevent, just moved later.
/// MEASURED on RAPHAEL_MENDOCINO with gemma-4-31B: weights + KV + activations cross the
/// device-local heap's 21.47 GiB and the guard sits there reporting 10.70 GiB "available" (which
/// is precisely heap 0's size — capacity nothing could reach) while the submit fails.
///
/// So the overflow must be PLACED, not just counted. On an APU heap 0 is the same DDR as the
/// synthetic device-local heap — the weights are read out of GTT either way (`mem_info_gtt_used`
/// accounts for them on both paths, under RADV) — so the spill moves no bytes out of DDR. That is
/// placement evidence, not a read-bandwidth measurement: under the AMD Windows driver the
/// host-visible types read at a fraction of the device-local one, so a spilled weight decodes
/// slower there (`docs/perf/vulkan-uma-memory.md`); RADV's read bandwidth per heap is not measured.
/// It is only on a DISCRETE card that the non-device-local heap means "across PCIe", which is why
/// this is probed for UMA parts alone.
pub fn probe_uma_overflow_type(mp: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    (0..mp.memory_type_count).find(|&i| {
        let t = mp.memory_types[i as usize];
        let heap = mp.memory_heaps[t.heap_index as usize];
        host_mappable(t.property_flags)
            && !t
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
    })
}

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
    let ty = (0..mp.memory_type_count).find(|&i| {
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

// ── VK_NV_cooperative_matrix2 property structs (ash 0.38 has no bindings for this extension) ───
// Feature struct (`Coopmat2FeaturesNv`) lives in `vkext.rs` alongside the other post-ash feature
// structs. Field order, types and `sType` values transcribed from `vulkan_core.h`. `#[repr(C)]`
// and field ORDER are the driver ABI — do not reorder. Nothing here is ever chained unless the
// device advertises the extension (see `probe_coopmat2`).

const ST_COOPMAT2_FLEXIBLE_DIMENSIONS_NV: i32 = 1_000_593_001;

const ST_COOPMAT2_PROPERTIES_NV: i32 = 1_000_593_002;

#[repr(C)]
#[derive(Clone, Copy)]
struct Coopmat2PropertiesNv {
    pub(crate) s_type: vk::StructureType,
    pub(crate) p_next: *mut std::ffi::c_void,
    workgroup_scope_max_workgroup_size: u32,
    pub(crate) flexible_dimensions_max_dimension: u32,
    workgroup_scope_reserved_shared_memory: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CoopmatFlexibleDimensionsNv {
    pub(crate) s_type: vk::StructureType,
    pub(crate) p_next: *mut std::ffi::c_void,
    pub(crate) m_granularity: u32,
    pub(crate) n_granularity: u32,
    pub(crate) k_granularity: u32,
    pub(crate) a_type: vk::ComponentTypeKHR,
    pub(crate) b_type: vk::ComponentTypeKHR,
    pub(crate) c_type: vk::ComponentTypeKHR,
    pub(crate) result_type: vk::ComponentTypeKHR,
    pub(crate) saturating_accumulation: vk::Bool32,
    pub(crate) scope: vk::ScopeKHR,
    pub(crate) workgroup_invocations: u32,
}

type PfnGetCoopmatFlexibleDimensionsNv = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *mut u32,
    *mut CoopmatFlexibleDimensionsNv,
) -> vk::Result;

/// Probe `VK_NV_cooperative_matrix2` into the facts [`crate::caps::check_coopmat2_support`] decides
/// over. Pure query, no policy: every early return leaves the corresponding fact at its "not
/// established" value (`has_ext` false, `flexible_dimensions_reported` false), which is what makes
/// the gate refuse.
///
/// NOT VALIDATED against a device that PASSES the gate. The only device on this machine advertising
/// the extension was lavapipe (the software rasterizer), which the gate refused; the discrete
/// RX 7900 XTX on RADV does not advertise it at all, so this function returns at the first line
/// there. What has been run here is the extension-absent path and lavapipe's extension-present
/// path — never a successful one. lavapipe is no longer listed (CPU devices take no `VulkanN`
/// index), so the extension-present path is not exercised any more.
pub fn probe_coopmat2(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    has_ext: &dyn Fn(&CStr) -> bool,
) -> crate::caps::Coopmat2Probe {
    let mut probe = crate::caps::Coopmat2Probe {
        // Device init refuses a device without bufferDeviceAddress before this probe runs.
        buffer_device_address: true,
        ..Default::default()
    };
    if !has_ext(c"VK_NV_cooperative_matrix2") {
        return probe;
    }
    probe.has_ext = true;

    // Feature bits. ash cannot `push_next` a struct it has no `Extends` impl for, so splice it in
    // as the chain head by raw pointer — `p_next` is a public field in ash 0.38.
    let mut feats = crate::vkext::Coopmat2FeaturesNv::default();
    let mut feat2 = vk::PhysicalDeviceFeatures2::default();
    feats.p_next = feat2.p_next;
    feat2.p_next = std::ptr::addr_of_mut!(feats).cast();
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed. The device lists the extension (checked above), and `feats`, chained at the head
    // with its own `sType`, outlives the call.
    unsafe { instance.get_physical_device_features2(physical_device, &mut feat2) };
    probe.workgroup_scope = feats.workgroup_scope != 0;
    probe.flexible_dimensions = feats.flexible_dimensions != 0;
    probe.reductions = feats.reductions != 0;
    probe.conversions = feats.conversions != 0;
    probe.per_element_operations = feats.per_element_operations != 0;
    probe.tensor_addressing = feats.tensor_addressing != 0;
    probe.block_loads = feats.block_loads != 0;

    let mut cm2_props = Coopmat2PropertiesNv {
        s_type: vk::StructureType::from_raw(ST_COOPMAT2_PROPERTIES_NV),
        p_next: std::ptr::null_mut(),
        workgroup_scope_max_workgroup_size: 0,
        flexible_dimensions_max_dimension: 0,
        workgroup_scope_reserved_shared_memory: 0,
    };
    let mut props2 = vk::PhysicalDeviceProperties2::default();
    cm2_props.p_next = props2.p_next;
    props2.p_next = std::ptr::addr_of_mut!(cm2_props).cast();
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed. The device lists the extension, and `cm2_props`, chained at the head with its own
    // `sType`, outlives the call.
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
    probe.flexible_dimensions_max_dimension = cm2_props.flexible_dimensions_max_dimension;

    // The flexible-dimension shape list, through a `vkGetInstanceProcAddr` lookup because ash has
    // no wrapper. A missing entry point or a failed call leaves `flexible_dimensions_reported`
    // false, i.e. UNKNOWN, and the gate refuses rather than reading an empty list as agreement.
    // SAFETY: `instance` is live and the name is NUL-terminated.
    let Some(raw) = (unsafe {
        entry.get_instance_proc_addr(
            instance.handle(),
            c"vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV".as_ptr(),
        )
    }) else {
        return probe;
    };
    // SAFETY: the loader returned a non-null pointer for this command's name, and
    // `PfnGetCoopmatFlexibleDimensionsNv` is the command's C signature.
    let get_dims: PfnGetCoopmatFlexibleDimensionsNv = unsafe { std::mem::transmute(raw) };
    let mut count = 0u32;
    // SAFETY: `physical_device` lists the extension, `count` is a valid out-pointer, and a null
    // list asks for the count alone.
    if unsafe { get_dims(physical_device, &mut count, std::ptr::null_mut()) } != vk::Result::SUCCESS
    {
        return probe;
    }
    let mut list = vec![
        CoopmatFlexibleDimensionsNv {
            s_type: vk::StructureType::from_raw(ST_COOPMAT2_FLEXIBLE_DIMENSIONS_NV),
            p_next: std::ptr::null_mut(),
            m_granularity: 0,
            n_granularity: 0,
            k_granularity: 0,
            a_type: vk::ComponentTypeKHR::FLOAT16,
            b_type: vk::ComponentTypeKHR::FLOAT16,
            c_type: vk::ComponentTypeKHR::FLOAT16,
            result_type: vk::ComponentTypeKHR::FLOAT16,
            saturating_accumulation: vk::FALSE,
            scope: vk::ScopeKHR::WORKGROUP,
            workgroup_invocations: 0,
        };
        count as usize
    ];
    if count > 0
        // SAFETY: `list` holds `count` entries, each with its `sType` set, and the command writes at
        // most `count` of them.
        && unsafe { get_dims(physical_device, &mut count, list.as_mut_ptr()) }
            != vk::Result::SUCCESS
    {
        return probe;
    }
    list.truncate(count as usize);
    probe.flexible_dimensions_reported = true;
    probe.flexible_dimensions_list = list
        .iter()
        .map(|d| crate::caps::FlexibleDimension {
            m_granularity: d.m_granularity,
            n_granularity: d.n_granularity,
            k_granularity: d.k_granularity,
            a_type: d.a_type,
            b_type: d.b_type,
            c_type: d.c_type,
            result_type: d.result_type,
            saturating_accumulation: d.saturating_accumulation != 0,
            scope: d.scope,
            workgroup_invocations: d.workgroup_invocations,
        })
        .collect();
    probe
}

// ── VK_NV_cooperative_vector property list (ash 0.38 has no bindings for this extension) ────────
// Field order, types and `sType` transcribed from `vulkan_core.h` (`VkCooperativeVectorPropertiesNV`,
// `PFN_vkGetPhysicalDeviceCooperativeVectorPropertiesNV`). `#[repr(C)]` and field ORDER are the
// driver ABI — do not reorder.

const ST_COOPERATIVE_VECTOR_PROPERTIES_NV: i32 = 1_000_491_002;

#[repr(C)]
#[derive(Clone, Copy)]
struct CooperativeVectorPropertiesNv {
    pub(crate) s_type: vk::StructureType,
    pub(crate) p_next: *mut std::ffi::c_void,
    input_type: vk::ComponentTypeKHR,
    input_interpretation: vk::ComponentTypeKHR,
    matrix_interpretation: vk::ComponentTypeKHR,
    bias_interpretation: vk::ComponentTypeKHR,
    pub(crate) result_type: vk::ComponentTypeKHR,
    transpose: vk::Bool32,
}

type PfnGetCooperativeVectorPropertiesNv = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *mut u32,
    *mut CooperativeVectorPropertiesNv,
) -> vk::Result;

/// The device's `VK_NV_cooperative_vector` type combinations, through a `vkGetInstanceProcAddr`
/// lookup because ash has no wrapper. Empty (so the coopvec kernels stay off) when the extension
/// is absent, the entry point is missing or a call fails: an unknown list is never agreement.
///
/// NOT VALIDATED on a device that advertises the extension: none on this machine does, so only
/// the extension-absent return has run here.
pub fn probe_coopvec_combos(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    has_coopvec_ext: bool,
) -> Vec<crate::caps::CoopvecCombo> {
    if !has_coopvec_ext {
        return Vec::new();
    }
    // SAFETY: `instance` is live and the name is NUL-terminated.
    let Some(raw) = (unsafe {
        entry.get_instance_proc_addr(
            instance.handle(),
            c"vkGetPhysicalDeviceCooperativeVectorPropertiesNV".as_ptr(),
        )
    }) else {
        return Vec::new();
    };
    // SAFETY: the loader returned a non-null pointer for this command's name, and
    // `PfnGetCooperativeVectorPropertiesNv` is the command's C signature.
    let get_props: PfnGetCooperativeVectorPropertiesNv = unsafe { std::mem::transmute(raw) };
    let mut count = 0u32;
    // SAFETY: the device lists the extension (`has_coopvec_ext`), `count` is a valid out-pointer,
    // and a null list asks for the count alone.
    if unsafe { get_props(physical_device, &mut count, std::ptr::null_mut()) }
        != vk::Result::SUCCESS
    {
        return Vec::new();
    }
    let blank = CooperativeVectorPropertiesNv {
        s_type: vk::StructureType::from_raw(ST_COOPERATIVE_VECTOR_PROPERTIES_NV),
        p_next: std::ptr::null_mut(),
        input_type: vk::ComponentTypeKHR::FLOAT16,
        input_interpretation: vk::ComponentTypeKHR::FLOAT16,
        matrix_interpretation: vk::ComponentTypeKHR::FLOAT16,
        bias_interpretation: vk::ComponentTypeKHR::FLOAT16,
        result_type: vk::ComponentTypeKHR::FLOAT16,
        transpose: vk::FALSE,
    };
    let mut list = vec![blank; count as usize];
    if count > 0
        // SAFETY: `list` holds `count` entries, each with its `sType` set, and the command writes at
        // most `count` of them.
        && unsafe { get_props(physical_device, &mut count, list.as_mut_ptr()) }
            != vk::Result::SUCCESS
    {
        return Vec::new();
    }
    list.truncate(count as usize);
    list.iter()
        .map(|p| {
            (
                p.input_type,
                p.input_interpretation,
                p.matrix_interpretation,
                p.bias_interpretation,
                p.result_type,
            )
        })
        .collect()
}

/// The tuning facts of a device that is listed but not opened (`infr devices`), for
/// [`llc::listed`]. The facts a table row can match on are read from the physical device as an
/// open reads them, but for the subgroup range: an open takes it from the subgroup-size-control
/// properties only when the device enables that feature, and the listing takes it whenever the
/// properties can be chained. `matrix_units` (the cooperative-matrix tier, which an open settles
/// from the device's enumerated shapes, its trust rules and the config's masks) is left `false`,
/// and `wave64` (the subgroup path) is `true` only where the config forces it. None of these
/// changes what a listing resolves: no row that sets `device.llc_bytes` matches on the subgroup
/// range (`llc::tests::rows_giving_the_figure_match_only_on_listed_facts` holds that), no row can
/// match on the other two, and the figure's default reads no fact.
pub fn listing_facts(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    props: &vk::PhysicalDeviceProperties,
    cfg: &Config,
    has_ext: &dyn Fn(&CStr) -> bool,
) -> tuning::DeviceFacts {
    let probe = probe_device_facts(instance, physical_device, props, has_ext);
    let (subgroup_min, subgroup_max) = if cfg.kernels.vulkan.force_wave64 {
        (64, 64)
    } else {
        (probe.subgroup_min, probe.subgroup_max)
    };
    tuning::DeviceFacts {
        name: device_name(props),
        vendor_id: probe.vendor_id,
        device_id: probe.device_id,
        driver: probe
            .driver_id_reported
            .then(|| tuning::driver_name(probe.driver_id)),
        driver_version: props.driver_version,
        arch: tuning::arch_name(crate::caps::device_architecture(&probe)),
        integrated: probe.integrated,
        compute_units: crate::caps::shader_core_count(&probe),
        subgroup_min,
        subgroup_max,
        wave64: cfg.kernels.vulkan.force_wave64,
        max_shared_memory: props.limits.max_compute_shared_memory_size,
        matrix_units: false,
        dot_accelerated: probe.dot4x8_signed_accelerated,
    }
}

/// Read the device facts [`crate::caps`]'s decisions are stated over — the PROBE half of the
/// capability split. No policy here: every field is a straight copy of a Vulkan query result.
///
/// Each chained property struct is guarded by the thing that makes chaining it legal — the core
/// version that promoted it, or the extension that defines it. Chaining a struct the driver does
/// not know is undefined behaviour (same rule as the `VK_AMD_shader_core_properties` guard in
/// `new`), and a driver that ignores a struct leaves it at ash's `Default`, which for
/// `DriverId` is `AMD_PROPRIETARY` and NOT a safe "unknown" — hence `driver_id_reported`.
pub fn probe_device_facts(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    base: &vk::PhysicalDeviceProperties,
    has_ext: &dyn Fn(&CStr) -> bool,
) -> crate::caps::DeviceProbe {
    // Core 1.2 (promoted from VK_KHR_driver_properties).
    let want_driver = crate::caps::feature_exposed(
        base.api_version,
        vk::API_VERSION_1_2,
        has_ext(c"VK_KHR_driver_properties"),
    );
    // Core 1.3 (promoted from VK_EXT_subgroup_size_control / VK_KHR_shader_integer_dot_product).
    let want_sgctl = crate::caps::feature_exposed(
        base.api_version,
        vk::API_VERSION_1_3,
        has_ext(c"VK_EXT_subgroup_size_control"),
    );
    let want_intdot = crate::caps::integer_dot_exposed(
        base.api_version,
        has_ext(c"VK_KHR_shader_integer_dot_product"),
    );
    let want_amd_core = has_ext(c"VK_AMD_shader_core_properties");
    let want_nv_sm = has_ext(c"VK_NV_shader_sm_builtins");

    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut sgctl = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut intdot = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
    let want_amd_core2 = has_ext(c"VK_AMD_shader_core_properties2");

    let mut amd_core = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
    let mut amd_core2 = vk::PhysicalDeviceShaderCoreProperties2AMD::default();
    let mut nv_sm = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default();
    if want_driver {
        props2 = props2.push_next(&mut driver);
    }
    if want_sgctl {
        props2 = props2.push_next(&mut sgctl);
    }
    if want_intdot {
        props2 = props2.push_next(&mut intdot);
    }
    if want_amd_core {
        props2 = props2.push_next(&mut amd_core);
    }
    if want_amd_core2 {
        props2 = props2.push_next(&mut amd_core2);
    }
    if want_nv_sm {
        props2 = props2.push_next(&mut nv_sm);
    }
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed. Every struct chained is one this device exposes (the guards above), and each is a
    // local that outlives the call. The call is core 1.1, which nothing here checks for a device
    // that is only listed.
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

    crate::caps::DeviceProbe {
        vendor_id: base.vendor_id,
        driver_id: driver.driver_id,
        driver_id_reported: want_driver,
        integrated: base.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
        subgroup_min: if want_sgctl {
            sgctl.min_subgroup_size
        } else {
            0
        },
        subgroup_max: if want_sgctl {
            sgctl.max_subgroup_size
        } else {
            0
        },
        device_id: base.device_id,
        wavefronts_per_simd: amd_core.wavefronts_per_simd,
        has_amd_shader_core: want_amd_core,
        shader_engine_count: amd_core.shader_engine_count,
        shader_arrays_per_engine_count: amd_core.shader_arrays_per_engine_count,
        compute_units_per_shader_array: amd_core.compute_units_per_shader_array,
        has_amd_shader_core2: want_amd_core2,
        active_compute_unit_count: amd_core2.active_compute_unit_count,
        has_integer_dot: want_intdot,
        dot4x8_signed_accelerated: intdot.integer_dot_product4x8_bit_packed_signed_accelerated != 0,
        dot4x8_mixed_accelerated: intdot
            .integer_dot_product4x8_bit_packed_mixed_signedness_accelerated
            != 0,
        has_shader_float8: has_ext(c"VK_EXT_shader_float8"),
        has_coopmat_ext: has_ext(c"VK_KHR_cooperative_matrix"),
        has_nv_sm_builtins: want_nv_sm,
        warps_per_sm: nv_sm.shader_warps_per_sm,
        sm_count: nv_sm.shader_sm_count,
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Dispatch `wave64_probe.comp` once and return its readback (see
    /// [`crate::caps::check_wave64_layout`] for what the words mean). Built through the fallible
    /// kernel path, outside the kernel cache, and torn down immediately.
    pub(crate) fn run_wave64_probe(&self) -> Result<Vec<u32>> {
        let k = crate::ops::try_make_compute_kernel(
            &self.shared.device,
            self.shared.pipeline_cache,
            "wave64_probe",
            crate::kernels::wave64_probe_spv(),
            1,
            0,
            None,
            self.shared.push_descriptor.is_some(),
            self.kernel_limits(),
            false,
            self.shared.wave64,
        )?;
        let words = crate::caps::WAVE64_PROBE_INVOCATIONS * 3;
        let run = || -> Result<Vec<u32>> {
            let dst = self.alloc(words * 4, BufferUsage::Readback)?;
            let vk_bufs = [as_vk_buf(dst.as_ref())?.buffer];
            let binding = self.eager_bind(&k, &vk_bufs)?;
            let shared = &self.shared;
            // SAFETY: `cmd` is recording (`one_shot`, which waits for it); the pipeline, its layout
            // and the bound set are `k`'s on this device, and the buffers bound outlive the wait.
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                binding.bind(cmd, k.pipeline_layout);
                shared.device.cmd_dispatch(cmd, 1, 1, 1);
            })?;
            let mut got = vec![0u8; words * 4];
            self.download(dst.as_ref(), &mut got)?;
            Ok(bytemuck::cast_slice(&got).to_vec())
        };
        let res = run();
        // A probe whose wait failed may still be running this pipeline (see `gpu_wait`).
        if !self.shared.poisoned() {
            // SAFETY: built above on this device and never cached; its only submissions were
            // waited for (a wait that failed poisons the backend), and `k` ends here.
            unsafe { crate::ops::destroy_compute_kernel(&self.shared.device, &k) };
        }
        res
    }

    /// Declare round-to-nearest-even on f16 kernels only where the driver does not already do it.
    ///
    /// SPIR-V leaves f32→f16 conversion rounding to the implementation, and AMD's proprietary
    /// driver truncates on RDNA2 while rounding to nearest on RDNA3 (and Mesa RADV rounds to
    /// nearest on both). Declaring the mode everywhere it is supported was tried and is NOT
    /// neutral: on the RDNA3 card, whose conversions were already correct, it still moved a GPU
    /// golden — the declaration changes more than conversions. So the patch is armed only after a
    /// known-answer dispatch shows this device rounding some other way, and every device that
    /// already rounds correctly keeps the exact modules it had.
    ///
    /// The probe itself runs an UNPATCHED `store_f16` (the KV-cache store) built outside the kernel
    /// cache, so nothing it builds survives into the forward. A probe that cannot run leaves the
    /// driver's default in place and says so.
    pub(crate) fn arm_f16_rounding(&self, supported: bool) {
        if !supported {
            return; // the declaration would be invalid on this device; nothing to decide
        }
        match self.f16_conversion_rounds_to_nearest() {
            Ok(true) => {}
            Ok(false) => {
                self.shared.rte_f16.store(true, Ordering::Relaxed);
                tracing::info!(
                    "[infr] this driver truncates f32->f16 conversions by default — declaring \
                     round-to-nearest-even on every f16 kernel"
                );
            }
            Err(e) => tracing::warn!(
                "[infr] f16 rounding probe could not run ({e}) — f16 kernels keep this driver's \
                 default rounding, which may truncate"
            ),
        }
    }

    /// Convert two f32 values that sit 3/4 of an f16 ulp above ±1.0 through an unpatched
    /// `store_f16`, and report whether both came back rounded to nearest (up, away from 1.0) rather
    /// than truncated.
    fn f16_conversion_rounds_to_nearest(&self) -> Result<bool> {
        const THREE_QUARTER_ULP: f32 = 0.75 / 1024.0; // f16 has 10 fraction bits
        let input = [1.0 + THREE_QUARTER_ULP, -(1.0 + THREE_QUARTER_ULP)];
        let k = crate::ops::try_make_compute_kernel(
            &self.shared.device,
            self.shared.pipeline_cache,
            "store_f16_rounding_probe",
            crate::kernels::store_f16_spv(),
            2,
            16,
            None,
            self.shared.push_descriptor.is_some(),
            self.kernel_limits(),
            false,
            self.shared.wave64,
        )?;
        let run = || -> Result<bool> {
            let src = self.alloc(std::mem::size_of_val(&input), BufferUsage::Staging)?;
            let dst = self.alloc(input.len() * 2, BufferUsage::Readback)?;
            self.upload(src.as_ref(), bytemuck::cast_slice(&input))?;
            let vk_bufs = [
                as_vk_buf(src.as_ref())?.buffer,
                as_vk_buf(dst.as_ref())?.buffer,
            ];
            let binding = self.eager_bind(&k, &vk_bufs)?;
            // store_f16's push block: n, dst offset, src offset, ring cap (unused here).
            let push: [u32; 4] = [input.len() as u32, 0, 0, 0];
            let shared = &self.shared;
            // SAFETY: `cmd` is recording (`one_shot`, which waits for it); the pipeline, its layout
            // and the bound set are `k`'s on this device, and the buffers bound outlive the wait.
            // The push block is the size the kernel was built with.
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                binding.bind(cmd, k.pipeline_layout);
                shared.device.cmd_push_constants(
                    cmd,
                    k.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&push),
                );
                shared.device.cmd_dispatch(cmd, 1, 1, 1);
            })?;
            let mut got = [0u8; 4];
            self.download(dst.as_ref(), &mut got)?;
            let want: Vec<u8> = input
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_bits().to_ne_bytes())
                .collect();
            Ok(got[..] == want[..])
        };
        let res = run();
        // A probe whose wait failed may still be running this pipeline (see `gpu_wait`).
        if !self.shared.poisoned() {
            // SAFETY: built above on this device and never cached; its only submissions were
            // waited for (a wait that failed poisons the backend), and `k` ends here.
            unsafe { crate::ops::destroy_compute_kernel(&self.shared.device, &k) };
        }
        res
    }

    /// The int8 coopmat accumulator layout the init-time probe recognised on this device, which
    /// picks the build of every int8 coopmat GEMM: `None` when the probe refused or never ran, and
    /// then nothing may dispatch one through the adapter (see
    /// [`Self::verify_i8_coopmat_layout`]).
    pub(crate) fn i8cm_layout(&self) -> Option<crate::caps::I8cmLayout> {
        self.shared.i8cm_layout.get().copied().flatten()
    }

    /// The layout whose int8 coopmat GEMM build the recorder dispatches: the probed one, else the
    /// RDNA3 build. The fallback only reaches a direct recorder caller that skips the adapter's
    /// gate, which is the resident-vs-streamed parity test: it compares two spellings of one
    /// build, which holds whatever the device's layout. Every production dispatch goes through
    /// [`Self::i8_coopmat_ready`] or [`Self::i8cm_kq_ready`], which need a probed layout.
    pub(crate) fn i8cm_build_layout(&self) -> crate::caps::I8cmLayout {
        self.i8cm_layout()
            .unwrap_or(crate::caps::I8cmLayout::Rdna3Interleaved)
    }

    /// The int8 cooperative-matrix GEMM tier is usable on this device: the hardware enumerates the
    /// SINT8 16x16x16 config, the caller opted in (`gemm.i8_coopmat_q8`), AND this driver was
    /// MEASURED to lay its accumulator fragment out in a layout the kernel has a build for (see
    /// [`Self::verify_i8_coopmat_layout`]). The adapter's dispatch gate reads exactly this.
    pub(crate) fn i8_coopmat_ready(&self) -> bool {
        self.tuning().gemm_i8_coopmat_q8 && self.i8cm_layout().is_some()
    }

    /// The int8 cooperative-matrix K-quant prefill GEMM (`native_gemm_i8cm_kq.comp`) may be
    /// dispatched: the accumulator-layout probe recognised the layout (the kernel descales
    /// in-fragment exactly like the Q8_0 one), and the `gemm_i8cm_kq.enabled` tuning parameter is
    /// on. Its generic default is off; the built-in table's `amd-proprietary-i8cm-kq` row turns it
    /// on under the AMD proprietary driver (`DriverId::AMD_PROPRIETARY`, which Linux AMDGPU-PRO
    /// reports as well as the Windows driver; only the Windows driver was measured, CHANGELOG),
    /// and `INFR_TUNE=gemm_i8cm_kq.enabled=false` turns it off. RADV stays on the f16 coopmat GEMM
    /// until someone measures it there: int8 coopmat hung an older Mesa (commit ad82a77), and the
    /// earlier Q8_0 int8 coopmat kernel lost to f16 on RDNA4 RADV (docs/perf/playbook.md). An
    /// RDNA4 card stays off under the AMD proprietary driver too (the
    /// `amd-proprietary-rdna4-i8cm-kq-off` row): the kernel was only timed on RDNA3.
    pub(crate) fn i8cm_kq_ready(&self) -> bool {
        self.i8cm_kq_wanted() && self.i8cm_layout().is_some()
    }

    /// Whether this run could dispatch the K-quant int8 coopmat GEMM, before the layout probe.
    fn i8cm_kq_wanted(&self) -> bool {
        self.tuning().i8cm_kq_enabled
    }

    /// Known-answer check of this driver's int8 coopmat accumulator fragment layout, run once at
    /// init when an int8 coopmat GEMM could be dispatched — and the ONLY thing standing between a
    /// driver that lays that fragment out differently and silently wrong GEMM results.
    ///
    /// `native_gemm_i8cm_q8_0.comp` and `native_gemm_i8cm_kq.comp` apply their per-block descale
    /// IN-FRAGMENT, reading `csub[i]` as one matrix element. `KHR_cooperative_matrix` fixes that
    /// mapping per IMPLEMENTATION, not across implementations, so each kernel has one build per
    /// layout it was written for ([`crate::caps::I8cmLayout`]). The tier is only armed once this
    /// device has multiplied two known matrices and its readback named one of those layouts, which
    /// then picks the build; any other layout leaves the tier OFF with a loud error, the one
    /// behaviour that cannot produce plausible wrong numbers on hardware nobody can test.
    ///
    /// Does nothing (and costs nothing) unless a tier is both enumerated and wanted (the Q8_0
    /// opt-in, or [`Self::i8cm_kq_wanted`]), so a run that could not use one pays no init
    /// dispatch.
    pub(crate) fn verify_i8_coopmat_layout(&self) {
        let wanted = self.tuning().gemm_i8_coopmat_q8 || self.i8cm_kq_wanted();
        if !(self.shared.caps.i8_coopmat() && wanted) {
            return; // no int8 coopmat tier reachable this run — nothing to arm, nothing to check
        }
        match self.run_i8_coopmat_layout_probe() {
            Ok(out) => match crate::caps::check_i8_coopmat_layout(&out) {
                Ok(layout) => {
                    let _ = self.shared.i8cm_layout.set(Some(layout));
                    tracing::info!(
                        "[infr] int8 coopmat: accumulator fragment layout verified on this driver \
                         as {} — int8 coopmat GEMM tiers armed",
                        layout.name()
                    );
                }
                Err(why) => {
                    let _ = self.shared.i8cm_layout.set(None);
                    tracing::error!(
                        "[infr] int8 coopmat REFUSED: {why}. The int8 coopmat GEMMs would \
                         return plausible wrong numbers on this driver, so they stay off and the \
                         dp4a/coopmat-f16 tiers run instead."
                    );
                }
            },
            Err(e) => {
                let _ = self.shared.i8cm_layout.set(None);
                tracing::error!(
                    "[infr] int8 coopmat REFUSED: the accumulator layout probe could not run \
                     on this device ({e}) — the int8 coopmat GEMMs stay off."
                );
            }
        }
    }

    /// Dispatch `coopmat_i8_layout.comp` once and return its readback (see
    /// [`crate::caps::check_i8_coopmat_layout`] for what the words mean). Built through the
    /// FALLIBLE kernel path and torn down immediately: a driver that refuses the pipeline for this
    /// coopmat config is answering the probe's question, not crashing the process.
    fn run_i8_coopmat_layout_probe(&self) -> Result<Vec<i32>> {
        let k = crate::ops::try_make_compute_kernel(
            &self.shared.device,
            self.shared.pipeline_cache,
            "coopmat_i8_layout",
            crate::kernels::coopmat_i8_layout_spv(),
            3,
            0,
            // The kernel this probes is dispatched at a pinned subgroup 32, and its lane->element
            // arithmetic only holds there; pin the probe identically.
            Some(32),
            self.shared.push_descriptor.is_some(),
            self.kernel_limits(),
            self.shared.rte_f16.load(Ordering::Relaxed),
            self.shared.wave64,
        )?;
        let run = || -> Result<Vec<i32>> {
            let (a, b) = crate::caps::frag_probe_inputs();
            let abuf = self.alloc(a.len(), BufferUsage::Staging)?;
            let bbuf = self.alloc(b.len(), BufferUsage::Staging)?;
            self.upload(abuf.as_ref(), bytemuck::cast_slice(&a))?;
            self.upload(bbuf.as_ref(), bytemuck::cast_slice(&b))?;
            // Zero-initialised (the `alloc` calloc contract) — which is what makes an element the
            // device never writes detectable as a mismatch rather than as stale VRAM.
            let out = self.alloc(crate::caps::FRAG_PROBE_WORDS * 4, BufferUsage::Readback)?;
            let vk_bufs = [
                as_vk_buf(abuf.as_ref())?.buffer,
                as_vk_buf(bbuf.as_ref())?.buffer,
                as_vk_buf(out.as_ref())?.buffer,
            ];
            let binding = self.eager_bind(&k, &vk_bufs)?;
            let shared = &self.shared;
            // SAFETY: `cmd` is recording (`one_shot`, which waits for it); the pipeline, its layout
            // and the bound set are `k`'s on this device, and the buffers bound outlive the wait.
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
                binding.bind(cmd, k.pipeline_layout);
                shared.device.cmd_dispatch(cmd, 1, 1, 1);
            })?;
            let mut bytes = vec![0u8; crate::caps::FRAG_PROBE_WORDS * 4];
            self.download(out.as_ref(), &mut bytes)?;
            Ok(bytemuck::cast_slice(&bytes).to_vec())
        };
        let res = run();
        // A probe whose wait failed may still be running this pipeline (see `gpu_wait`).
        if !self.shared.poisoned() {
            // SAFETY: built above on this device and never cached; its only submissions were
            // waited for (a wait that failed poisons the backend), and `k` ends here.
            unsafe { crate::ops::destroy_compute_kernel(&self.shared.device, &k) };
        }
        res
    }
}
