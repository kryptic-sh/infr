//! Device listing and selection: the shared instance, the device snapshot and the queue-family
//! choice.

use super::*;

/// Parse an `INFR_DEV` value into the Vulkan device index it asks for (`None` = "use the discrete
/// default"). `INFR_DEV` is the SINGLE device-selection env, sharing the CLI's `--dev` grammar, so
/// it can hold a non-Vulkan spec:
///   * `None` / empty / whitespace → `None` (discrete default),
///   * `metal` / `cpu` (case-insensitive) → `None` — TOLERATED, not an error: a process only
///     reaches the Vulkan constructor when it actually built a Vulkan backend (e.g. a non-macOS
///     build), so a leftover non-Vulkan spec must not hard-fail device selection,
///   * anything else is treated as a Vulkan index (`VulkanN`, `vulkanN`, or a bare `N`). An
///     unparseable value is a HARD ERROR — silently running on a different GPU than asked produces
///     plausible-but-wrong numbers, so a typo must fail loudly.
///
/// The range check is [`resolve_snapshot_index`]'s, against the snapshot the request resolves
/// through.
pub fn resolve_infr_dev_index(spec: Option<&str>) -> Result<Option<usize>> {
    // Which specs name a Vulkan device at all is `vulkan_dev_spec`'s to say, shared with the
    // test kit's skip policy.
    let (Some(spec), Some(s)) = (spec, infr_core::config::vulkan_dev_spec(spec)) else {
        return Ok(None);
    };
    let lower = s.to_ascii_lowercase();
    let idx_str = lower.strip_prefix("vulkan").unwrap_or(&lower);
    let idx: usize = idx_str.parse().map_err(|_| {
        be(format!(
            "INFR_DEV/--dev: expected `VulkanN` (e.g. Vulkan0, Vulkan1), got `{spec}`"
        ))
    })?;
    Ok(Some(idx))
}

/// What the selection rules know about one enumerated physical device.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceId {
    pub(crate) kind: vk::PhysicalDeviceType,
    pub(crate) uuid: Option<[u8; vk::UUID_SIZE]>,
    pub(crate) name: String,
}

/// The process's one Vulkan loader and `VkInstance`, which every backend and every
/// [`VulkanBackend::enumerate_devices`] use: a backend creates and destroys only its own
/// `VkDevice`. Drivers do not survive unbounded instance lifetimes in one process (NVIDIA's stops
/// listing its GPU after a fixed number of them), and creating one is slow, so the process creates
/// one and never destroys it.
/// Known issue: docs/known-issues.md,
/// "NVIDIA stops listing its GPU after 21 `VkInstance` lifetimes".
///
/// **Lifetime.** Created by the first [`shared_vk`] that succeeds and never destroyed: it is leaked
/// at exit, where the OS reclaims it with the process, as for any process-lifetime singleton. A
/// count of users that destroys it at zero would not do, since tests build backends one after
/// another and every return to zero would cost an instance lifetime. Because it outlives
/// everything, no `VkDevice` (or any object made from one) can outlive it, whatever order
/// backends drop in, and a backend that leaks its device after a GPU hang leaks nothing more.
/// `tests::the_shared_instance_is_never_destroyed` scans the crate's `src/` for a second creation
/// or any destruction of it, or of an instance-level child object; being a text scan, it cannot
/// see a call built by a macro or made outside `src/` (`tests/`, `examples/` and `benches/` are
/// not scanned, and the examples create instances of their own, in their own processes).
///
/// **Instance-level choices** are fixed here, once: Vulkan 1.3, the `infr` app info, no instance
/// extensions and no layers, as every backend asked for; a device listing, which used to send no
/// application or engine name, now sends this one too. Nothing in [`Config`] reaches instance
/// creation, so no backend can ask for a different instance. What the loader reads from the
/// environment at creation (`VK_LOADER_LAYERS_ENABLE`, `VK_INSTANCE_LAYERS`, `VK_DRIVER_FILES`
/// and the like) is read at the first creation only: a process that changes them later runs on
/// the instance they described then.
///
/// **Threads.** `ash::Entry` and `ash::Instance` are `Send + Sync` (function tables, a reference
/// to the loaded library, and the dispatchable handle ash declares both). Vulkan requires external
/// synchronisation of the instance handle only for `vkDestroyInstance`, which is never called; the
/// other instance-level calls used on it (among others `vkEnumeratePhysicalDevices`,
/// `vkEnumerateDeviceExtensionProperties`, the `vkGetPhysicalDevice*` queries,
/// `vkGetInstanceProcAddr` and `vkCreateDevice`) need none, so sharing it takes no lock. The
/// instance has no debug messenger or surface, whose destruction would need one.
pub struct SharedVk {
    pub(crate) entry: ash::Entry,
    pub(crate) instance: ash::Instance,
}

/// The process's [`SharedVk`], created on first use. A failure (no loader, no driver) is not kept:
/// the next call tries again, which costs no instance lifetime since none was created.
pub fn shared_vk() -> Result<&'static SharedVk> {
    static SHARED: OnceLock<SharedVk> = OnceLock::new();
    static CREATING: Mutex<()> = Mutex::new(());
    init_once(&SHARED, &CREATING, create_shared_vk)
}

/// The value in `cell`, `create`d when there is none yet, at most once per success however many
/// threads ask at once: `creating` serialises the creators, and a creator that finds the cell
/// filled after taking it returns that value. An `Err` leaves the cell empty.
pub fn init_once<'a, T>(
    cell: &'a OnceLock<T>,
    creating: &Mutex<()>,
    create: impl FnOnce() -> Result<T>,
) -> Result<&'a T> {
    if let Some(v) = cell.get() {
        return Ok(v);
    }
    // A creator that panicked left nothing in the cell, so the lock guards nothing broken.
    let _guard = creating
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = cell.get() {
        return Ok(v);
    }
    let v = create()?;
    Ok(cell.get_or_init(|| v))
}

/// Load the Vulkan loader and create the shared instance (see [`SharedVk`] for what it is created
/// with). The error texts are the ones the bench harness recognises as "no Vulkan here".
pub fn create_shared_vk() -> Result<SharedVk> {
    // SAFETY: loading the Vulkan loader runs its initialisers. It is the system's own library,
    // found by the platform's search, and `SharedVk` keeps it loaded for the process's life, so no
    // function pointer taken from it outlives it.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| be(format!("ash::Entry::load: {e}")))?;
    let app_info = vk::ApplicationInfo::default()
        .application_name(c"infr")
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(c"infr-vulkan")
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_3);
    // SAFETY: the create info and `app_info` live for the call and name no layer or extension. The
    // instance is never destroyed, so no child of it can outlive it.
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app_info),
            None,
        )
    }
    .map_err(|e| be(format!("create_instance: {e}")))?;
    Ok(SharedVk { entry, instance })
}

/// The `VulkanN` list as this process first saw it: the device behind each index for the rest of
/// the process. An index is only a position in the loader's answer at that moment, and that answer
/// can change mid-process when a driver stops listing its GPU, after which every index past it
/// would name the next device in line. Resolving every index through this one list keeps
/// `Vulkan0` and `Vulkan1` two devices for the whole run, or makes the gone one an error.
pub fn device_snapshot_cell() -> &'static OnceLock<Vec<DeviceId>> {
    static SNAPSHOT: OnceLock<Vec<DeviceId>> = OnceLock::new();
    &SNAPSHOT
}

/// The snapshot in `cell`, taking `ids` as it when there is none yet. An empty listing is not
/// taken, so a process that looked before its GPU was there is not left without one.
pub fn device_snapshot<'a>(cell: &'a OnceLock<Vec<DeviceId>>, ids: &[DeviceId]) -> &'a [DeviceId] {
    match cell.get() {
        Some(snap) => snap,
        None if ids.is_empty() => &[],
        // Two first selections racing both land here; `get_or_init` keeps one list for both.
        None => cell.get_or_init(|| ids.to_vec()),
    }
}

/// `VulkanN` resolved through the snapshot `snap` to a position in today's listing `ids`. Pure, so
/// the rule is testable without a GPU.
///
/// Outside the snapshot: no such device. A snapshot device with a UUID: that UUID wherever it now
/// sits, or an error when it is gone, never the device that took its position. A device without a
/// UUID cannot be found by identity, so it keeps its position, and only while that position still
/// holds a device without a UUID of the same class and name; anything else there is an error, so
/// it cannot alias a device another index names. `what` names the request in the errors.
fn resolve_snapshot_index(
    idx: usize,
    snap: &[DeviceId],
    ids: &[DeviceId],
    what: &str,
) -> Result<usize> {
    let listing = |list: &[DeviceId]| {
        let names: Vec<String> = list
            .iter()
            .enumerate()
            .map(|(i, d)| format!("Vulkan{i}={}", d.name))
            .collect();
        format!("{}: {}", list.len(), names.join(", "))
    };
    let Some(dev) = snap.get(idx) else {
        return Err(be(format!(
            "{what}: no such Vulkan device (this process's device list has {})",
            listing(snap)
        )));
    };
    let found = match dev.uuid {
        Some(uuid) => ids.iter().position(|d| d.uuid == Some(uuid)),
        None => ids
            .get(idx)
            .filter(|d| d.uuid.is_none() && d.kind == dev.kind && d.name == dev.name)
            .map(|_| idx),
    };
    found.ok_or_else(|| {
        let id = match dev.uuid {
            Some(uuid) => {
                let hex: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
                format!("UUID {hex}")
            }
            None => format!("no UUID, position {idx}"),
        };
        be(format!(
            "{what}: the selected Vulkan device {} ({id}) is no longer enumerated (this system \
             now has {}); refusing to bind another device in its place",
            dev.name,
            listing(ids)
        ))
    })
}

/// The request `req` (`Some(N)` = `VulkanN`, `None` = the discrete default) resolved through the
/// snapshot: `(N, position in ids)`. The default is the snapshot's first discrete GPU, else its
/// first device, so it too stays on the device it named first.
pub fn resolve_device(
    req: Option<usize>,
    snap: &[DeviceId],
    ids: &[DeviceId],
    what: &str,
) -> Result<(usize, usize)> {
    // No snapshot means no GPU was ever listed (one is never taken empty), whatever was asked for.
    // The bench harness skips on exactly this message. With a snapshot, an empty listing is a GPU
    // that went away, and resolves below to the error that names it.
    if snap.is_empty() {
        return Err(be("no Vulkan physical devices"));
    }
    let idx = match req {
        Some(idx) => idx,
        None => snap
            .iter()
            .position(|d| d.kind == vk::PhysicalDeviceType::DISCRETE_GPU)
            .unwrap_or(0),
    };
    Ok((idx, resolve_snapshot_index(idx, snap, ids, what)?))
}

/// Every snapshot index still present in `ids`, as `(N, position in ids)`, in index order: what a
/// listing reports once a snapshot exists. A device that has dropped out is left out and its index
/// stays taken, so the indices shown are the ones `--dev` and `new_on` bind.
pub fn snapshot_positions(snap: &[DeviceId], ids: &[DeviceId]) -> Vec<(usize, usize)> {
    (0..snap.len())
        .filter_map(|i| {
            resolve_snapshot_index(i, snap, ids, "")
                .ok()
                .map(|pos| (i, pos))
        })
        .collect()
}

/// Why [`VulkanBackend::pick_queue_family`] chose the family it did. Each outcome fixes the kind
/// of family that was taken, so [`QueueOutcome::reason`] cannot describe another one than the
/// family printed beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueOutcome {
    /// A COMPUTE-only family that writes timestamps, as `auto` or `compute` asked.
    ComputeOnly,
    /// The setting is `graphics`, and the universal family was taken.
    GraphicsAsked,
    /// The setting is `graphics`, but the device has no universal family: a COMPUTE-only one was
    /// taken.
    NoUniversalFamily,
    /// `auto` or `compute`, but the device has no COMPUTE-only family: the universal one was
    /// taken.
    NoComputeFamily,
    /// `auto` or `compute`, but no COMPUTE-only family writes timestamps: the universal one was
    /// taken.
    NoTimestamps,
    /// `auto` or `compute`, no COMPUTE-only family writes timestamps and the device has no
    /// universal family either: a COMPUTE-only family without timestamps was taken.
    OnlyUntimed,
}

/// What reads timestamps from the submit queue, for the outcomes that turn on them.
const QUEUE_TIMESTAMP_READERS: &str =
    "the submit splitter, the work bound, the dropped-work check and the per-op profile";

impl QueueOutcome {
    /// Whether the family taken under this outcome is the universal one (GRAPHICS and COMPUTE)
    /// rather than a COMPUTE-only one.
    pub(crate) fn takes_universal(self) -> bool {
        match self {
            Self::GraphicsAsked | Self::NoComputeFamily | Self::NoTimestamps => true,
            Self::ComputeOnly | Self::NoUniversalFamily | Self::OnlyUntimed => false,
        }
    }

    /// The outcome in words, for the startup log and `infr tune show`: the kind of family taken
    /// ([`Self::takes_universal`]), then why.
    pub(crate) fn reason(self) -> String {
        let family = if self.takes_universal() {
            "the universal family"
        } else {
            "a compute-only family"
        };
        match self {
            Self::ComputeOnly => format!("{family} that writes timestamps"),
            Self::GraphicsAsked => format!("{family}, as set"),
            Self::NoUniversalFamily => {
                format!("{family}: this device has no universal family to take as set")
            }
            Self::NoComputeFamily => {
                format!("{family}: this device has no compute-only family")
            }
            Self::NoTimestamps => format!(
                "{family}: no compute-only family writes timestamps (timestampValidBits 0), \
                 which {QUEUE_TIMESTAMP_READERS} need"
            ),
            Self::OnlyUntimed => format!(
                "{family} that writes no timestamps (timestampValidBits 0), which \
                 {QUEUE_TIMESTAMP_READERS} need: no family of this device that can compute \
                 writes them"
            ),
        }
    }

    /// Whether the fallback is worth a warning under `setting`: always when timestamps were the
    /// reason, and for a missing COMPUTE-only family only when `compute` asked for one by name.
    /// `graphics` never warns, whichever family it ends on.
    pub(crate) fn warns(self, setting: tuning::QueueFamily) -> bool {
        match self {
            Self::ComputeOnly | Self::GraphicsAsked | Self::NoUniversalFamily => false,
            Self::NoTimestamps | Self::OnlyUntimed => true,
            Self::NoComputeFamily => setting == tuning::QueueFamily::Compute,
        }
    }
}

/// Human-readable Vulkan device class for the enumeration listing.
pub fn device_type_str(t: vk::PhysicalDeviceType) -> &'static str {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
        vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
        vk::PhysicalDeviceType::CPU => "cpu",
        _ => "other",
    }
}

/// The device's name, read within its fixed array: empty when the driver did not terminate it.
pub fn device_name(props: &vk::PhysicalDeviceProperties) -> String {
    props
        .device_name_as_c_str()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// Whether `exts` lists the extension `name`. An entry whose name the driver did not terminate
/// within its array matches nothing.
pub fn lists_extension(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
}

/// `pd`'s `deviceUUID`, or `None` when it has none to compare: a Vulkan 1.0 device (no
/// `vkGetPhysicalDeviceProperties2` for it) or a driver reporting all zeros.
fn device_uuid(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<[u8; vk::UUID_SIZE]> {
    // SAFETY: `pd` is one of `instance`'s.
    let p = unsafe { instance.get_physical_device_properties(pd) };
    if p.api_version < vk::API_VERSION_1_1 {
        return None;
    }
    let mut id = vk::PhysicalDeviceIDProperties::default();
    {
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        // SAFETY: `pd` is one of `instance`'s and reports Vulkan 1.1 or later (checked above), and
        // `id`, chained, outlives the call.
        unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
    }
    Some(id.device_uuid).filter(|u| u.iter().any(|&b| b != 0))
}

/// The indices of `uuids` to keep: the first entry for each UUID, and every entry without one.
pub fn distinct_devices(uuids: &[Option<[u8; vk::UUID_SIZE]>]) -> Vec<usize> {
    let mut seen = Vec::new();
    (0..uuids.len())
        .filter(|&i| match uuids[i] {
            Some(u) if seen.contains(&u) => false,
            Some(u) => {
                seen.push(u);
                true
            }
            None => true,
        })
        .collect()
}

/// The indices of a raw enumeration that make up the `VulkanN` list: every GPU once
/// ([`distinct_devices`]), in enumeration order, without the CPU devices (llvmpipe, lavapipe).
/// The backend refuses those anyway, and listing them gave a CPU rasterizer an index that a
/// vanished GPU's request could fall onto. llama.cpp leaves them out too.
pub fn listed_devices(raw: &[DeviceId]) -> Vec<usize> {
    let gpus: Vec<usize> = (0..raw.len())
        .filter(|&i| raw[i].kind != vk::PhysicalDeviceType::CPU)
        .collect();
    let uuids: Vec<_> = gpus.iter().map(|&i| raw[i].uuid).collect();
    distinct_devices(&uuids)
        .into_iter()
        .map(|k| gpus[k])
        .collect()
}

/// A physical device as seen by [`VulkanBackend::enumerate_devices`]. `index` is the `VulkanN` /
/// `INFR_DEV` / [`VulkanBackend::new_on`] handle. The `external_memory*` flags report whether the
/// device could, in principle, participate in a host-less GPU↔GPU transfer (dma-buf / fd import) —
/// the P2P feasibility signal for the multi-GPU campaign; they do NOT imply a P2P path is wired.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub device_type: &'static str,
    pub integrated: bool,
    /// Sum of DEVICE_LOCAL heap sizes (a UMA part reports its GTT-backed heap here).
    pub vram_bytes: u64,
    /// True for the device `VulkanBackend::new()` would bind today (INFR_DEV, else discrete, else 0).
    pub is_default_pick: bool,
    /// The memory a backend on this device budgets against under `kernels.vulkan.max_vram`
    /// (`INFR_MAX_VRAM`), and the device's own figure it caps — the device-local heaps on a
    /// discrete device, every heap on an integrated one (see `vram_info`). `None` when no limit is
    /// set or it is at or above the device's figure.
    pub max_vram: Option<(u64, u64)>,
    pub external_memory: bool,
    pub external_memory_fd: bool,
    pub external_memory_dma_buf: bool,
    /// `device.llc_bytes` as far as a listing can tell without opening the device: a setting, a
    /// table row or a kept measurement, else not measured yet ([`LlcFigure`]).
    pub llc: LlcFigure,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Initialize Vulkan: create instance, pick a GPU (prefer discrete), create a logical
    /// device + compute queue with the required extensions/features, set up the allocator.
    /// `Err` on Apple (Vulkan is unsupported there — use the Metal backend), `Ok(())` everywhere
    /// else. Split into two `cfg` bodies so the guard is a runtime `Result` the caller `?`s: that
    /// keeps the Vulkan body in [`new`](Self::new) compiling on macOS while never executing it.
    #[cfg(target_os = "macos")]
    pub(crate) fn reject_on_apple() -> Result<()> {
        Err(be(
            "Vulkan is not supported on Apple. Use the native Metal backend: it is the default on \
             macOS, or select it explicitly with `--dev metal` (or INFR_DEV=metal). (The only \
             Vulkan on Apple is MoltenVK, which this backend deliberately does not target.)",
        ))
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn reject_on_apple() -> Result<()> {
        Ok(())
    }

    /// Every physical GPU once, in enumeration order, without the CPU devices: the list `VulkanN`
    /// indexes ([`listed_devices`]), each with what the selection rules read of it.
    ///
    /// The loader returns one entry per ICD that claims a device, so a box with two installs of
    /// the same vendor driver (one AMD package per GPU, say) lists every card twice, and every
    /// index past the first duplicate shifts. Entries whose `deviceUUID` was already seen are
    /// dropped; the first is kept. A device that cannot report a UUID (pre-1.1, or all zeros) is
    /// always kept, since nothing proves it is a duplicate.
    pub(crate) fn physical_devices(
        instance: &ash::Instance,
    ) -> Result<(Vec<vk::PhysicalDevice>, Vec<DeviceId>)> {
        // SAFETY: `instance` is live: it is never destroyed.
        let all = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| be(format!("enumerate_physical_devices: {e}")))?;
        let raw: Vec<DeviceId> = all
            .iter()
            .map(|&pd| {
                // SAFETY: `pd` came from the enumeration above.
                let p = unsafe { instance.get_physical_device_properties(pd) };
                DeviceId {
                    kind: p.device_type,
                    uuid: device_uuid(instance, pd),
                    name: device_name(&p),
                }
            })
            .collect();
        Ok(listed_devices(&raw)
            .into_iter()
            .map(|i| (all[i], raw[i].clone()))
            .unzip())
    }

    /// The device rule, as `(VulkanN, position in ids)`: an explicit index (`new_on`) if given,
    /// else `INFR_DEV=VulkanN` (the CLI's `--dev`, matching llama.cpp's naming) if set, else the
    /// first `DISCRETE_GPU`, else device 0. An out-of-range / unparseable Vulkan index is a hard
    /// error (silently running on a different GPU than asked produces plausible-but-wrong numbers).
    /// Every index, the default's included, means the device it named in the process's first
    /// listing (`snapshot`, taken here when there is none yet), found again by UUID or an error.
    ///
    /// `INFR_DEV` is the SINGLE device-selection env, so it can also hold `metal`/`cpu` (the
    /// non-Vulkan backends). The index resolver ([`resolve_infr_dev_index`]) TOLERATES those — a
    /// `metal`/`cpu` (or empty/unset) value falls back to the discrete default rather than erroring
    /// — since a process that reaches this Vulkan constructor built a Vulkan backend regardless.
    ///
    /// `spec` is `device.dev` off the caller's [`Config`] — the raw string, unparsed, exactly
    /// as `INFR_DEV` delivered it before. The CLI's `parse_dev_spec` and this
    /// crate's [`resolve_infr_dev_index`] are two DIFFERENT parsers of that one string and are
    /// deliberately NOT unified.
    pub(crate) fn pick_device(
        snapshot: &OnceLock<Vec<DeviceId>>,
        ids: &[DeviceId],
        explicit_index: Option<usize>,
        spec: Option<&str>,
    ) -> Result<(usize, usize)> {
        let (req, what) = match explicit_index {
            Some(idx) => (Some(idx), format!("VulkanBackend::new_on({idx})")),
            None => match resolve_infr_dev_index(spec)? {
                Some(idx) => (
                    Some(idx),
                    format!("INFR_DEV/--dev `{}`", spec.unwrap_or("")),
                ),
                None => (None, "the default Vulkan device".to_string()),
            },
        };
        resolve_device(req, device_snapshot(snapshot, ids), ids, &what)
    }

    /// Which queue family inference submits on, out of the device's families, and why: a pure
    /// function of the families' properties and the tuning parameter `queue.family`.
    ///
    /// `auto` and `compute` take the first COMPUTE-only family that writes timestamps: a long
    /// forward then runs on an engine the driver schedules beside graphics (amdgpu's `comp`
    /// rings) instead of on the ring the compositor renders on. A COMPUTE-only family with no
    /// valid timestamp bits is never taken while another family can compute: the submit
    /// splitter's segment timing, the work bound, the dropped-work check and the per-op profile
    /// all read timestamps written on the submit queue. Without a usable one, and under
    /// `graphics`, the universal (GRAPHICS and COMPUTE) family is taken; a device with no
    /// universal family is left with COMPUTE-only ones, a timed one first and an untimed one as
    /// the last resort, which only `auto` and `compute` warn about. `auto` and `compute` differ
    /// only in whether a fallback warns ([`QueueOutcome::warns`]). `None` = the device cannot
    /// compute at all.
    pub(crate) fn pick_queue_family(
        families: &[vk::QueueFamilyProperties],
        setting: tuning::QueueFamily,
    ) -> Option<(u32, QueueOutcome)> {
        let compute =
            |p: &vk::QueueFamilyProperties| p.queue_flags.contains(vk::QueueFlags::COMPUTE);
        let universal = |p: &vk::QueueFamilyProperties| {
            compute(p) && p.queue_flags.contains(vk::QueueFlags::GRAPHICS)
        };
        let compute_only = |p: &vk::QueueFamilyProperties| compute(p) && !universal(p);
        let timed = |p: &vk::QueueFamilyProperties| p.timestamp_valid_bits > 0;
        let asked = if setting == tuning::QueueFamily::Graphics {
            QueueOutcome::GraphicsAsked
        } else if let Some(i) = families.iter().position(|p| compute_only(p) && timed(p)) {
            return Some((i as u32, QueueOutcome::ComputeOnly));
        } else if families.iter().any(compute_only) {
            QueueOutcome::NoTimestamps
        } else {
            QueueOutcome::NoComputeFamily
        };
        if let Some(i) = families.iter().position(universal) {
            return Some((i as u32, asked));
        }
        // No universal family: every family left that can compute is COMPUTE-only, and the
        // outcome has to say so.
        let last_resort = if setting == tuning::QueueFamily::Graphics {
            QueueOutcome::NoUniversalFamily
        } else {
            QueueOutcome::OnlyUntimed
        };
        families
            .iter()
            .position(|p| compute(p) && timed(p))
            .or_else(|| families.iter().position(compute))
            .map(|i| (i as u32, last_resort))
    }

    /// Enumerate the Vulkan GPUs WITHOUT building a backend (`enumerate_physical_devices` on the
    /// process's shared instance, which every backend uses too, so a listing creates no instance
    /// of its own). Feeds the `infr devices` listing and the interconnect probe. Each entry's
    /// `index` is the `VulkanN` / `INFR_DEV` / `new_on` handle; CPU devices (llvmpipe, lavapipe)
    /// are not listed and take no index. The indices are those of the process's first listing, so
    /// they stay stable: a GPU gone since is left out and its index is not reused. Also reports the
    /// external-memory extensions each device exposes — the P2P / host-less-transfer feasibility
    /// signal the multi-GPU campaign needs.
    ///
    /// Takes the caller's [`Config`] because `is_default_pick` marks the device
    /// [`new_with`](Self::new_with) WOULD bind, which `device.dev` (`INFR_DEV`) steers.
    pub fn enumerate_devices(cfg: &Config) -> Result<Vec<DeviceInfo>> {
        Self::reject_on_apple()?;
        let instance = &shared_vk()?.instance;
        let (pdevices, ids) = Self::physical_devices(instance)?;
        let snapshot = device_snapshot_cell();
        let default_pick = Self::pick_device(snapshot, &ids, None, cfg.device.dev.as_deref())
            .ok()
            .map(|(index, _)| index);
        // Indexed as `--dev` and `new_on` bind them: a GPU gone since the process first looked
        // is left out, and its index stays taken.
        let listed = snapshot_positions(device_snapshot(snapshot, &ids), &ids);
        // One read of the user's tuning file for the whole listing, not one per device, and its
        // file- and config-level warnings once too (`llc::listed` resolves each device quietly).
        let tuning_file = tuning::resolve::read_tuning_file(cfg);
        if let Ok(file) = &tuning_file {
            tuning::resolve::check_file(cfg, file.as_ref());
        }
        let mut out = Vec::with_capacity(listed.len());
        for (index, pos) in listed {
            let pd = pdevices[pos];
            // SAFETY: `pd` is one of `instance`'s.
            let p = unsafe { instance.get_physical_device_properties(pd) };
            let name = ids[pos].name.clone();
            // SAFETY: `pd` is one of `instance`'s.
            let mp = unsafe { instance.get_physical_device_memory_properties(pd) };
            let vram_bytes: u64 = (0..reported_heaps(&mp).len())
                .filter(|&h| {
                    mp.memory_heaps[h]
                        .flags
                        .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                })
                .map(|h| mp.memory_heaps[h].size)
                .sum();
            // The figure the guard counts on this device (`vram_info`): every heap on a
            // unified-memory part, which is every integrated one.
            let integrated = p.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
            let budgeted = if integrated {
                (0..reported_heaps(&mp).len())
                    .map(|h| mp.memory_heaps[h].size)
                    .sum()
            } else {
                vram_bytes
            };
            let exts =
                // SAFETY: `pd` is one of `instance`'s.
                unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
            let has = |name: &CStr| lists_extension(&exts, name);
            out.push(DeviceInfo {
                index,
                name,
                device_type: device_type_str(p.device_type),
                integrated,
                vram_bytes,
                is_default_pick: default_pick == Some(index),
                max_vram: vram_cap(cfg.kernels.vulkan.max_vram, budgeted)
                    .map(|cap| (cap, budgeted)),
                external_memory: has(c"VK_KHR_external_memory"),
                external_memory_fd: has(c"VK_KHR_external_memory_fd"),
                external_memory_dma_buf: has(c"VK_EXT_external_memory_dma_buf"),
                llc: llc::listed(
                    &listing_facts(instance, pd, &p, cfg, &has),
                    cfg,
                    &tuning_file,
                ),
            });
        }
        Ok(out)
    }

    /// [`enumerate_devices`](Self::enumerate_devices) for callers with no [`Config`] — see
    /// [`new`](Self::new).
    pub fn enumerate_devices_from_env() -> Result<Vec<DeviceInfo>> {
        let cfg = Self::cfg_from_env()?;
        Self::enumerate_devices(&cfg)
    }
}
