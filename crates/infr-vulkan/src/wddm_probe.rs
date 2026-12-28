//! How does Windows' WDDM video-memory budget behave on this machine? Measurement only: nothing
//! here changes what the backend does.
//!
//! The Vulkan device `INFR_DEV` names is matched to its DXGI adapter by LUID
//! (`VkPhysicalDeviceIDProperties::deviceLUID` against `DXGI_ADAPTER_DESC1::AdapterLuid`), and
//! every snapshot reads DXGI's `QueryVideoMemoryInfo` for both segment groups beside
//! `VK_EXT_memory_budget`'s `heapBudget` and `heapUsage` of every heap, which the probe therefore
//! requires. For each heap it prints which group's Budget (and CurrentUsage) equals the heap's, or
//! is closest to it, so the heap-to-group mapping is a reading, not an assumption; the mapping the
//! `DEVICE_LOCAL` flag would suggest is printed beside it, labelled "assumed by flag". Every line
//! carries the milliseconds since the probe started.
//!
//! The steps, each answering one question:
//!
//! 1. Which DXGI adapter is this Vulkan device?
//! 2. `idle`: does the budget drift with nothing allocated? A snapshot, then one every
//!    [`SNAPSHOT_EVERY`] for the steady interval.
//! 3. `load`: what does the budget do as a model-sized load arrives, and while it is held? Device-
//!    local buffers in steps, a snapshot after each, then the allocation held for the steady
//!    interval to see whether the budget contracts and whether that follows our usage or time.
//!    The budget-change notification is registered from here to the end of step 5 (of step 6 with
//!    `INFR_WDDM_PROBE_RESERVE_FILL`), and every fire is counted, per step, and logged with a
//!    snapshot.
//! 4. `reserve`: does `SetVideoMemoryReservation` for the local group raise the budget or stop
//!    a contraction? First the working set, then `AvailableForReservation`, each held for the
//!    steady interval, then set back to 0 (also when the test panics).
//! 5. `window`: does the budget change when another process takes VRAM? The load held, waiting
//!    for the notification.
//! 6. `over-budget`: does going past DXGI's budget silently demote memory? The load's buffers
//!    (older than the over-budget allocations) are overwritten with `vkCmdFillBuffer` and timed,
//!    and so is a checksum read of one buffer allocated before the load; then more buffers are
//!    allocated until one of three things stops it (DXGI's usage past its budget, the Vulkan
//!    heap's size, which Vulkan does not allow passing, or a refused allocation; the probe says
//!    which), and the same work is timed again. The NON_LOCAL usage delta between the two is the
//!    demotion signal. The checksum is checked against the host's, as `uma_probe.rs` does.
//!    With `INFR_WDDM_PROBE_RESERVE_FILL`, does a reservation held here stop the contraction?
//!    `AvailableForReservation` of the local group is reserved just before the allocations, held
//!    until the re-timed work is done, then set back to 0 (also when the test panics).
//! 7. Everything is freed and a final snapshot taken.
//!
//! The load and over-budget allocations are raw `vkAllocateMemory` buffers filled with
//! `vkCmdFillBuffer` (so they are resident), not the backend's own allocator, whose guard would
//! refuse an allocation past the budget.
//!
//! Knobs, all read by this test alone: `INFR_WDDM_PROBE_MIB` the load's total (the
//! `DEFAULT_LOAD_MIB_*` constants, capped by [`LOAD_HEAP_SHARE`] of the heap),
//! `INFR_WDDM_PROBE_STEP_MIB` a load step (`DEFAULT_STEP_MIB`), `INFR_WDDM_PROBE_HOLD_SECS` the
//! steady interval in seconds (`DEFAULT_HOLD_SECS`; 0 skips it), `INFR_WDDM_PROBE_WAIT_SECS` the
//! notification window in seconds (`DEFAULT_WAIT_SECS`; 0 skips it),
//! `INFR_WDDM_PROBE_RESERVE_FILL` non-zero to reserve during step 6 (off when unset or 0). Without
//! `INFR_MEASURE=1` the test takes no timing and loads nothing: it checks that the device has the
//! memory budget, matches its DXGI adapter, takes one snapshot, registers the notification and
//! polls it once, sets a reservation of nothing, fills one small buffer (skipped where the heap
//! has no room for it) and verifies one checksum read. Run on the device `INFR_DEV` names:
//!
//!   INFR_MEASURE=1 INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --lib wddm_probe -- --ignored --nocapture
// `lib.rs` declares this file under `#[cfg(all(test, windows))]`, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its output as test output. The `tests` module
// gives the test its `wddm_probe::tests::…` path.
#[cfg(test)]
mod tests {
    use crate::recorder::Recorder;
    use crate::uma_probe::{AMD_BITS, max_buffer_size};
    use crate::{Backing, VkBuffer, VulkanBackend, VulkanShared, as_vk_buf, heap_readings_from};
    use ash::vk;
    use infr_core::backend::{Backend, Buffer, BufferUsage};
    use infr_plat::wddm::{Adapter, BudgetEvent, Luid, Segment, VideoMemory};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    /// The gap between snapshots while a step holds still.
    const SNAPSHOT_EVERY: Duration = Duration::from_secs(5);
    /// The load's total on a discrete GPU, standing in for loading Qwen3-8B Q4_K_M.
    const DEFAULT_LOAD_MIB_DISCRETE: u64 = 5120;
    /// The load's total on an integrated GPU, whose heap is much smaller.
    const DEFAULT_LOAD_MIB_INTEGRATED: u64 = 1024;
    const DEFAULT_STEP_MIB: u64 = 512;
    const DEFAULT_HOLD_SECS: u64 = 60;
    const DEFAULT_WAIT_SECS: u64 = 60;
    /// The load's share of the heap, at most, as (numerator, denominator).
    const LOAD_HEAP_SHARE: (u64, u64) = (3, 4);
    /// The checksum read's buffer: large enough to be a real share of a small card's memory.
    const WORK_BYTES: usize = 256 << 20;
    /// Bytes one timed checksum read covers, as passes over the buffer.
    const WORK_READ_BYTES: usize = 8 << 30;
    /// Workgroups of the checksum read.
    const WORK_GROUPS: usize = 1024;
    /// The checksum read's output buffer.
    const WORK_OUT_BYTES: usize = WORK_GROUPS * 256 * 16;
    /// How many times each state's work is timed.
    const WORK_TIMES: usize = 3;
    /// The one filler a run that measures nothing allocates.
    const CHECK_FILLER_BYTES: u64 = 64 * MIB;
    /// What the over-budget step leaves of the heap, so the last allocation is not refused.
    const HEAP_MARGIN: u64 = 128 * MIB;
    /// The over-budget step's allocation size.
    const OVER_STEP: u64 = 256 * MIB;
    /// What `vkCmdFillBuffer` writes into every filler.
    const FILL_WORD: u32 = 0xA5A5_A5A5;
    /// The steps whose budget-change notifications are counted separately.
    /// The last one is counted only with `INFR_WDDM_PROBE_RESERVE_FILL`.
    const NOTIFY_STEPS: [&str; 5] = ["load", "hold", "reserve", "window", "over-budget"];

    /// `value`, the variable `key` as read, as a number; `default` when it is unset. The caller
    /// reads it with the name spelled out, so the config layer's env-read guard sees it.
    fn number(
        key: &str,
        value: std::result::Result<String, std::env::VarError>,
        default: u64,
    ) -> u64 {
        value.map_or(default, |s| {
            s.parse::<u64>()
                .unwrap_or_else(|_| panic!("{key}: expected a number (got {s:?})"))
        })
    }

    /// A device-local buffer of its own memory, filled so it is resident. Freed on drop.
    struct Filler {
        shared: Arc<VulkanShared>,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        bytes: u64,
    }

    impl Drop for Filler {
        fn drop(&mut self) {
            // The device is idle before the free, so no submission (a fill that timed out, say)
            // still touches the memory; when that cannot be shown the buffer is leaked instead.
            // SAFETY: the device is live, and only the probe's own thread submits to its
            // queues, so none is in use by another thread during the wait.
            if unsafe { self.shared.device.device_wait_idle() }.is_ok() {
                // SAFETY: the device is idle, and this value alone owns both handles, which
                // are released once, here.
                unsafe {
                    self.shared.device.destroy_buffer(self.buffer, None);
                    self.shared.device.free_memory(self.memory, None);
                }
            }
        }
    }

    /// The memory type fillers use on `shared`: a device-local type the buffer accepts, without
    /// host visibility where there is such a type, and without the AMD-only bits (allocating
    /// those needs a feature the backend does not enable).
    fn filler_type(shared: &VulkanShared, mp: &vk::PhysicalDeviceMemoryProperties) -> u32 {
        use vk::MemoryPropertyFlags as F;
        let ci = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the device is live and `ci` outlives the call. The buffer is never bound or
        // used, and is destroyed once, here.
        let bits = unsafe {
            let b = shared
                .device
                .create_buffer(&ci, None)
                .expect("probe buffer");
            let bits = shared
                .device
                .get_buffer_memory_requirements(b)
                .memory_type_bits;
            shared.device.destroy_buffer(b, None);
            bits
        };
        let usable = |i: &u32| {
            let f = mp.memory_types[*i as usize].property_flags;
            bits & (1 << i) != 0 && f.contains(F::DEVICE_LOCAL) && !f.intersects(AMD_BITS)
        };
        let mut types = 0..mp.memory_type_count;
        types
            .clone()
            .filter(usable)
            .find(|&i| {
                !mp.memory_types[i as usize]
                    .property_flags
                    .contains(F::HOST_VISIBLE)
            })
            .or_else(|| types.find(usable))
            .expect("a device-local memory type for a transfer buffer")
    }

    impl Filler {
        fn new(be: &VulkanBackend, ty: u32, bytes: u64) -> std::result::Result<Self, String> {
            let sh = &be.shared;
            let max = max_buffer_size(sh);
            if bytes == 0 || bytes > max {
                return Err(format!(
                    "create_buffer({bytes}): a buffer is above 0 and at most maxBufferSize {max}"
                ));
            }
            let ci = vk::BufferCreateInfo::default()
                .size(bytes)
                .usage(vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            // SAFETY: the device is live and `ci` outlives the call; the size is above 0 and
            // within `maxBufferSize` (both checked above).
            let buffer = unsafe { sh.device.create_buffer(&ci, None) }
                .map_err(|e| format!("create_buffer({bytes}): {e}"))?;
            // SAFETY: `buffer` was just created on this device.
            let req = unsafe { sh.device.get_buffer_memory_requirements(buffer) };
            // SAFETY: the backend's physical device was enumerated from its live instance.
            let mp = unsafe {
                sh.instance
                    .get_physical_device_memory_properties(sh.physical_device)
            };
            let usable = ty < mp.memory_type_count && req.memory_type_bits & (1 << ty) != 0 && {
                let t = mp.memory_types[ty as usize];
                !t.property_flags.intersects(AMD_BITS)
                    && req.size <= mp.memory_heaps[t.heap_index as usize].size
            };
            if !usable {
                // SAFETY: nothing uses `buffer`, which is destroyed once: this returns.
                unsafe { sh.device.destroy_buffer(buffer, None) };
                return Err(format!(
                    "type {ty} does not take {} bytes of this buffer",
                    req.size
                ));
            }
            let ai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty);
            // SAFETY: the device is live and `ai` outlives the call. This buffer accepts `ty`,
            // which is not AMD-only, and the size is within its heap (all checked above).
            let memory = match unsafe { sh.device.allocate_memory(&ai, None) } {
                Ok(m) => m,
                Err(e) => {
                    // SAFETY: nothing uses `buffer`, which is destroyed once: this returns.
                    unsafe { sh.device.destroy_buffer(buffer, None) };
                    return Err(format!(
                        "allocate_memory({} bytes, type {ty}): {e}",
                        req.size
                    ));
                }
            };
            // From here the value owns both, and its drop frees them on any failure below.
            let filler = Self {
                shared: Arc::clone(sh),
                buffer,
                memory,
                bytes,
            };
            // SAFETY: `buffer` has no memory yet, and `memory` is of the size its requirements
            // ask and of a type they accept.
            unsafe { sh.device.bind_buffer_memory(buffer, memory, 0) }
                .map_err(|e| format!("bind_buffer_memory: {e}"))?;
            fill_all(be, &[&filler]).map_err(|e| format!("fill: {e}"))?;
            Ok(filler)
        }
    }

    /// Overwrite every filler of `fillers` in one submission; the seconds it took.
    fn fill_all(be: &VulkanBackend, fillers: &[&Filler]) -> infr_core::error::Result<f64> {
        let t = Instant::now();
        be.one_shot(|cmd| {
            for f in fillers {
                // SAFETY: `one_shot` hands a command buffer that is recording, and `f.buffer`
                // is live (`f` is borrowed), bound and made with `TRANSFER_DST`.
                unsafe {
                    be.shared
                        .device
                        .cmd_fill_buffer(cmd, f.buffer, 0, vk::WHOLE_SIZE, FILL_WORD)
                };
            }
        })?;
        Ok(t.elapsed().as_secs_f64())
    }

    /// The checksum read of one buffer, timed, and verified against the host's checksum.
    struct Work {
        src: Box<dyn Buffer>,
        out: Box<dyn Buffer>,
        expected: Vec<[u32; 4]>,
    }

    /// The `i`th word of the buffer's contents.
    fn word(i: usize) -> u32 {
        (i as u32).wrapping_mul(2_654_435_761) ^ 0x9E37_79B9
    }

    impl Work {
        fn new(be: &VulkanBackend) -> Self {
            let words: Vec<u32> = (0..WORK_BYTES / 4).map(word).collect();
            let src = be.alloc(WORK_BYTES, BufferUsage::Activations).unwrap();
            be.upload(src.as_ref(), bytemuck::cast_slice(&words))
                .unwrap();
            let out = be.alloc(WORK_OUT_BYTES, BufferUsage::Activations).unwrap();
            let expected = Recorder::bw_check_expected(&words, WORK_BYTES / 16, WORK_GROUPS);
            Self { src, out, expected }
        }

        /// Seconds for one timed read, and whether its checksum was right.
        fn run(&self, be: &VulkanBackend) -> (f64, bool) {
            self.read(be, WORK_READ_BYTES / WORK_BYTES)
        }

        /// [`Self::run`] over `passes` passes of the buffer.
        fn read(&self, be: &VulkanBackend, passes: usize) -> (f64, bool) {
            let t = Instant::now();
            let rec = be.recorder().unwrap();
            for _ in 0..passes {
                rec.bw_check_at(
                    self.src.as_ref(),
                    self.out.as_ref(),
                    WORK_BYTES / 16,
                    WORK_GROUPS,
                );
            }
            rec.finish().unwrap();
            let secs = t.elapsed().as_secs_f64();
            let mut got = vec![[0u32; 4]; WORK_GROUPS * 256];
            be.download(self.out.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            (secs, got == self.expected)
        }

        /// Where this work's buffers sit relative to heap `heap`. A pooled buffer is placed by
        /// the memory types its buffer accepts (`memoryTypeBits`) whose properties are its
        /// allocation's, as the pool chose it: all on that heap, none of them, or (also for
        /// a buffer that is not pooled) undecided.
        fn heap_split(
            &self,
            be: &VulkanBackend,
            mp: &vk::PhysicalDeviceMemoryProperties,
            heap: usize,
        ) -> HeapSplit {
            let mut split = HeapSplit::default();
            for b in [&self.src, &self.out] {
                let bytes = b.len_bytes() as u64;
                let Ok(VkBuffer {
                    backing: Backing::Pooled(a, _),
                    buffer,
                    ..
                }) = as_vk_buf(b.as_ref())
                else {
                    split.unknown += bytes;
                    continue;
                };
                // SAFETY: `buffer` is that of `b`, which `self` keeps alive.
                let bits = unsafe { be.shared.device.get_buffer_memory_requirements(*buffer) }
                    .memory_type_bits;
                let heaps: Vec<usize> = (0..mp.memory_type_count as usize)
                    .filter(|&t| {
                        bits & (1 << t) != 0
                            && mp.memory_types[t].property_flags == be.shared.pool.memory_flags(a)
                    })
                    .map(|t| mp.memory_types[t].heap_index as usize)
                    .collect();
                if heaps.is_empty() || (heaps.contains(&heap) && heaps.iter().any(|&h| h != heap)) {
                    split.unknown += bytes;
                } else if heaps.contains(&heap) {
                    split.in_heap += bytes;
                } else {
                    split.elsewhere += bytes;
                }
            }
            split
        }
    }

    /// Sets the local reservation back to 0 when dropped, so a panic cannot leave one held.
    struct ReservationGuard(Adapter);

    impl Drop for ReservationGuard {
        fn drop(&mut self) {
            if let Err(e) = self.0.set_reservation(Segment::Local, 0) {
                println!("could not reset the local reservation to 0: {e}");
            }
        }
    }

    fn mib(bytes: u64) -> u64 {
        bytes / MIB
    }

    /// Which of DXGI's two groups has `value` as `local` / `non_local` reads it: the groups that
    /// equal it, or when neither does, the closest.
    fn matches(value: u64, local: u64, non_local: u64) -> String {
        match (value == local, value == non_local) {
            (true, true) => "both groups".into(),
            (true, false) => "LOCAL".into(),
            (false, true) => "NON_LOCAL".into(),
            (false, false) => {
                let (name, other) = if value.abs_diff(local) <= value.abs_diff(non_local) {
                    ("LOCAL", local)
                } else {
                    ("NON_LOCAL", non_local)
                };
                format!(
                    "neither (closest {name}, {} MiB off)",
                    mib(value.abs_diff(other))
                )
            }
        }
    }

    /// How many bytes of the checksum buffers sit in the filler heap, in another heap, or where
    /// their flags cannot settle it.
    #[derive(Default)]
    struct HeapSplit {
        in_heap: u64,
        elsewhere: u64,
        unknown: u64,
    }

    /// Why the over-budget allocation loop stopped.
    enum Exit {
        PastBudget,
        HeapGuard,
        Refused(String),
    }

    /// The probe's state: the adapter, the clock and the notification.
    struct Probe {
        start: Instant,
        adapter: Adapter,
        shared: Arc<VulkanShared>,
        event: Option<BudgetEvent>,
        /// The step that notifications are counted under (one of [`NOTIFY_STEPS`]).
        step: &'static str,
        fires: [u32; NOTIFY_STEPS.len()],
    }

    impl Probe {
        fn log(&self, msg: impl std::fmt::Display) {
            println!("[{:>8} ms] {msg}", self.start.elapsed().as_millis());
        }

        fn dxgi(&self, segment: Segment) -> VideoMemory {
            self.adapter
                .query(segment)
                .unwrap_or_else(|e| panic!("{e}"))
        }

        /// DXGI's two segment groups beside every Vulkan heap, with the group each heap's
        /// figures match.
        fn snapshot(&self, label: &str) {
            // Vulkan first and DXGI right after, so the three readings are as close as they get.
            let heaps = heap_readings_from(&self.shared);
            let local = self.dxgi(Segment::Local);
            let non_local = self.dxgi(Segment::NonLocal);
            for (name, m) in [("LOCAL", local), ("NON_LOCAL", non_local)] {
                self.log(format_args!(
                    "{label} | DXGI {name:<9} budget {:>6} MiB  usage {:>6} MiB  \
                     avail_for_reservation {:>6} MiB  reservation {:>6} MiB",
                    mib(m.budget),
                    mib(m.current_usage),
                    mib(m.available_for_reservation),
                    mib(m.current_reservation)
                ));
            }
            for (h, (size, device_local, budget, usage)) in heaps.into_iter().enumerate() {
                self.log(format_args!(
                    "{label} | Vulkan heap {h} ({} {:>6} MiB) heapBudget {:>6} MiB ({:>5.1}% of \
                     the heap)  heapUsage {:>6} MiB | budget matches {}; usage matches {}; \
                     assumed by flag: {}",
                    if device_local { "DEVICE_LOCAL" } else { "host" },
                    mib(size),
                    mib(budget),
                    budget as f64 / size as f64 * 100.0,
                    mib(usage),
                    matches(budget, local.budget, non_local.budget),
                    matches(usage, local.current_usage, non_local.current_usage),
                    if device_local { "LOCAL" } else { "NON_LOCAL" },
                ));
            }
        }

        /// Count and log every notification already waiting, with a snapshot each.
        fn poll(&mut self, label: &str) {
            while self.fired(Duration::ZERO) {
                self.noted(label);
            }
        }

        /// Wait up to `timeout` for the notification; `false` on a timeout or without one.
        fn fired(&self, timeout: Duration) -> bool {
            let Some(ev) = &self.event else {
                std::thread::sleep(timeout);
                return false;
            };
            // A 0 ms wait polls; a longer one is rounded up so it never turns into a poll.
            let ms = timeout
                .as_millis()
                .clamp(u128::from(!timeout.is_zero()), 1 << 30) as u32;
            ev.wait(ms).unwrap_or_else(|e| panic!("{e}"))
        }

        fn noted(&mut self, label: &str) {
            let ix = NOTIFY_STEPS
                .iter()
                .position(|&s| s == self.step)
                .expect("a counted step");
            self.fires[ix] += 1;
            self.log(format_args!(
                "{label} | budget-change notification #{} in {}",
                self.fires.iter().sum::<u32>(),
                self.step
            ));
            self.snapshot(label);
        }

        /// `SetVideoMemoryReservation` for the local group, its outcome logged under `label`.
        fn reserve_local(&self, label: &str, bytes: u64) -> std::result::Result<(), String> {
            let outcome = self.adapter.set_reservation(Segment::Local, bytes);
            match &outcome {
                Ok(()) => self.log(format_args!(
                    "{label}: SetVideoMemoryReservation(LOCAL, {} MiB) succeeded",
                    mib(bytes)
                )),
                Err(e) => self.log(format_args!("{label}: {e}")),
            }
            outcome
        }

        /// Unregister the notification and log its fires over the first `steps` of
        /// [`NOTIFY_STEPS`].
        fn unregister(&mut self, steps: usize) {
            self.event = None;
            let total: u32 = self.fires.iter().sum();
            self.log(format_args!(
                "budget-change notification unregistered: it fired {total} times ({})",
                NOTIFY_STEPS
                    .iter()
                    .zip(self.fires)
                    .take(steps)
                    .map(|(s, n)| format!("{s} {n}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }

        /// Hold still for `secs`, with a snapshot every [`SNAPSHOT_EVERY`] and one more at the
        /// end.
        fn dwell(&mut self, label: &str, secs: u64) {
            if secs == 0 {
                self.log(format_args!("{label} | steady interval skipped (0 s)"));
                return;
            }
            let end = Instant::now() + Duration::from_secs(secs);
            let mut next = Instant::now() + SNAPSHOT_EVERY;
            while Instant::now() < end {
                let stop = next.min(end);
                while let Some(left) = stop.checked_duration_since(Instant::now()) {
                    if self.fired(left) {
                        self.noted(label);
                    }
                }
                if stop == next {
                    self.snapshot(label);
                    next += SNAPSHOT_EVERY;
                }
            }
            self.snapshot(&format!("{label} (end)"));
        }
    }

    /// Which DXGI adapter is this Vulkan device? The probe's state is built around the answer.
    fn open_probe(
        start: Instant,
        be: &VulkanBackend,
        caps: &infr_core::backend::Capabilities,
    ) -> Probe {
        let sh = &be.shared;
        let mut id = vk::PhysicalDeviceIDProperties::default();
        {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            // SAFETY: the physical device was enumerated from this live instance, and `p2`
            // with the struct chained to it outlives the call.
            unsafe {
                sh.instance
                    .get_physical_device_properties2(sh.physical_device, &mut p2)
            };
        }
        assert!(
            id.device_luid_valid == vk::TRUE,
            "{}: Vulkan reports no valid deviceLUID, so its DXGI adapter cannot be matched",
            caps.name
        );
        let luid = Luid::from_vulkan(id.device_luid);
        let adapter = Adapter::by_luid(luid).unwrap_or_else(|e| panic!("{e}"));
        let p = Probe {
            start,
            adapter,
            shared: Arc::clone(sh),
            event: None,
            step: NOTIFY_STEPS[0],
            fires: [0; NOTIFY_STEPS.len()],
        };
        p.log(format_args!(
            "Vulkan device {} ({}), driver {:?}",
            caps.name,
            if caps.integrated {
                "integrated"
            } else {
                "discrete"
            },
            sh.driver_id
        ));
        p.log(format_args!(
            "DXGI adapter {:?} LUID {:?} (Vulkan deviceLUID {luid:?})",
            p.adapter.name(),
            p.adapter.luid()
        ));
        p
    }

    /// Where the fillers go: their memory type and its heap.
    struct FillerHeap {
        mp: vk::PhysicalDeviceMemoryProperties,
        ty: u32,
        index: usize,
        size: u64,
    }

    fn find_filler_heap(p: &Probe) -> FillerHeap {
        let sh = &p.shared;
        // SAFETY: the backend's physical device was enumerated from its live instance.
        let mp = unsafe {
            sh.instance
                .get_physical_device_memory_properties(sh.physical_device)
        };
        let ty = filler_type(sh, &mp);
        let heap = mp.memory_types[ty as usize].heap_index as usize;
        let heap_size = mp.memory_heaps[heap].size;
        p.log(format_args!(
            "fillers go in memory type {ty} ({:?}) of heap {heap} ({} MiB)",
            mp.memory_types[ty as usize].property_flags,
            mib(heap_size)
        ));
        FillerHeap {
            mp,
            ty,
            index: heap,
            size: heap_size,
        }
    }

    /// The knobs, with the load capped by the filler heap.
    struct Settings {
        /// The steady interval in seconds.
        hold: u64,
        /// The notification window in seconds.
        wait: u64,
        /// A load step's bytes.
        step: u64,
        /// Whether step 6 runs under a reservation.
        reserve_fill: bool,
        /// The load's total bytes.
        load: u64,
    }

    fn read_settings(integrated: bool, heap_size: u64) -> Settings {
        let hold = number(
            "INFR_WDDM_PROBE_HOLD_SECS",
            std::env::var("INFR_WDDM_PROBE_HOLD_SECS"),
            DEFAULT_HOLD_SECS,
        );
        let wait = number(
            "INFR_WDDM_PROBE_WAIT_SECS",
            std::env::var("INFR_WDDM_PROBE_WAIT_SECS"),
            DEFAULT_WAIT_SECS,
        );
        let step = number(
            "INFR_WDDM_PROBE_STEP_MIB",
            std::env::var("INFR_WDDM_PROBE_STEP_MIB"),
            DEFAULT_STEP_MIB,
        ) * MIB;
        assert!(step > 0, "INFR_WDDM_PROBE_STEP_MIB must be above 0");
        let reserve_fill = infr_testkit::switch(
            "INFR_WDDM_PROBE_RESERVE_FILL",
            std::env::var_os("INFR_WDDM_PROBE_RESERVE_FILL"),
        ) == Some(true);
        let load = number(
            "INFR_WDDM_PROBE_MIB",
            std::env::var("INFR_WDDM_PROBE_MIB"),
            if integrated {
                DEFAULT_LOAD_MIB_INTEGRATED
            } else {
                DEFAULT_LOAD_MIB_DISCRETE
            },
        ) * MIB;
        let load = load.min(heap_size / LOAD_HEAP_SHARE.1 * LOAD_HEAP_SHARE.0);
        Settings {
            hold,
            wait,
            step,
            reserve_fill,
            load,
        }
    }

    /// Allocate the load in steps, with the budget-change notification registered for the rest of
    /// the load. Returns the buffers and the bytes they hold.
    fn arrive_load(
        p: &mut Probe,
        be: &VulkanBackend,
        ty: u32,
        load: u64,
        step: u64,
    ) -> (Vec<Filler>, u64) {
        p.event = Some(BudgetEvent::register(&p.adapter).unwrap_or_else(|e| panic!("{e}")));
        p.log("budget-change notification registered");
        p.step = "load";
        let mut fillers: Vec<Filler> = Vec::new();
        let mut held = 0u64;
        while held < load {
            let n = step.min(load - held);
            let f = Filler::new(be, ty, n).unwrap_or_else(|e| panic!("load step: {e}"));
            held += f.bytes;
            fillers.push(f);
            p.log(format_args!(
                "load: +{} MiB, {} MiB held",
                mib(n),
                mib(held)
            ));
            p.poll("load");
            p.snapshot("load");
        }
        (fillers, held)
    }

    /// Reserve `bytes`, then watch the steady interval.
    fn hold_reservation(p: &mut Probe, label: &str, bytes: u64, hold: u64) {
        // A refusal is this step's reading: it is logged and the step carries on.
        let _ = p.reserve_local(label, bytes);
        p.poll(label);
        p.snapshot(label);
        p.dwell(label, hold);
    }

    /// Reserve the working set `own`, then `AvailableForReservation`, then set it back to 0.
    fn reservation_step(p: &mut Probe, own: u64, hold: u64) {
        hold_reservation(p, "reserve working set", own, hold);
        p.adapter
            .set_reservation(Segment::Local, 0)
            .unwrap_or_else(|e| panic!("{e}"));
        let available = p.dxgi(Segment::Local).available_for_reservation;
        hold_reservation(p, "reserve available", available, hold);
        p.adapter
            .set_reservation(Segment::Local, 0)
            .unwrap_or_else(|e| panic!("{e}"));
        p.snapshot("reservation back to 0");
    }

    /// Wait `wait` seconds for budget changes that another process causes.
    fn notification_window(p: &mut Probe, wait: u64) {
        p.step = "window";
        p.log(format_args!(
            "window: waiting {wait} s for budget changes (take VRAM from another process now)"
        ));
        let end = Instant::now() + Duration::from_secs(wait);
        while let Some(left) = end.checked_duration_since(Instant::now()) {
            if p.fired(left) {
                p.noted("window");
            }
        }
        p.snapshot("window (end)");
    }

    /// The work that is timed before and after going over budget: a fill of the load's buffers
    /// and a checksum read.
    struct TimedWork<'a> {
        be: &'a VulkanBackend,
        load_set: &'a [&'a Filler],
        work: &'a Work,
        /// The load's bytes.
        held: u64,
    }

    impl TimedWork<'_> {
        /// One untimed round, so neither the lazily built checksum pipeline nor a first touch is
        /// in a time.
        fn warm_up(&self) {
            fill_all(self.be, self.load_set).unwrap_or_else(|e| panic!("fill: {e}"));
            assert!(
                self.work.run(self.be).1,
                "the warm-up read returned the wrong bytes"
            );
        }

        /// The fill and read seconds of [`WORK_TIMES`] rounds.
        fn times(&self, p: &Probe, state: &str) -> (Vec<f64>, Vec<f64>) {
            (0..WORK_TIMES)
                .map(|i| {
                    let fill =
                        fill_all(self.be, self.load_set).unwrap_or_else(|e| panic!("fill: {e}"));
                    let (read, ok) = self.work.run(self.be);
                    p.log(format_args!(
                        "over-budget {state}: round {} of {WORK_TIMES}: fill of the load's {} MiB \
                         {:.1} ms ({:.1} GB/s), checksum read {:.1} ms, checksum {}",
                        i + 1,
                        mib(self.held),
                        fill * 1e3,
                        self.held as f64 / fill / 1e9,
                        read * 1e3,
                        if ok { "ok" } else { "MISMATCH" }
                    ));
                    assert!(ok, "the read returned bytes other than those written");
                    (fill, read)
                })
                .unzip()
        }
    }

    fn median(v: &[f64]) -> f64 {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        s[s.len() / 2]
    }

    /// Reserve `AvailableForReservation` of the local group ahead of the over-budget
    /// allocations. The guard sets it back to 0.
    fn reserve_over_budget(p: &mut Probe) -> ReservationGuard {
        p.step = "over-budget";
        // What fired during the untimed and `before` work is logged ahead of the reservation.
        p.poll("over-budget before");
        let guard = ReservationGuard(p.adapter.clone());
        let m = p.dxgi(Segment::Local);
        let bytes = m.available_for_reservation;
        // Without the reservation the run would not answer the knob's question.
        let numbers = format!(
            "{bytes} bytes (Budget {} MiB, CurrentUsage {} MiB)",
            mib(m.budget),
            mib(m.current_usage)
        );
        assert!(
            bytes > 0,
            "over-budget: nothing to reserve, AvailableForReservation is {numbers}"
        );
        p.reserve_local("over-budget", bytes)
            .unwrap_or_else(|e| panic!("over-budget: reserving {numbers} failed: {e}"));
        p.poll("over-budget reserved");
        p.snapshot("over-budget reserved");
        guard
    }

    /// Allocate into `over` until DXGI's budget is passed, the heap is full or an allocation is
    /// refused; `own` counts our bytes in the heap.
    fn fill_over_budget(
        p: &mut Probe,
        be: &VulkanBackend,
        filler: &FillerHeap,
        own: &mut u64,
        over: &mut Vec<Filler>,
    ) -> Exit {
        let exit = loop {
            let m = p.dxgi(Segment::Local);
            let usage = heap_readings_from(&p.shared)[filler.index].3;
            if m.current_usage > m.budget {
                break Exit::PastBudget;
            }
            if (*own).max(usage) + OVER_STEP + HEAP_MARGIN > filler.size {
                break Exit::HeapGuard;
            }
            match Filler::new(be, filler.ty, OVER_STEP) {
                Ok(f) => {
                    *own += f.bytes;
                    over.push(f);
                }
                Err(e) => break Exit::Refused(e),
            }
            p.poll("over-budget fill");
            p.snapshot("over-budget fill");
        };
        // Every `break` above skips the loop's own poll.
        p.poll("over-budget fill stopped");
        p.snapshot("over-budget after");
        exit
    }

    /// Time a fill of the buffers allocated last, when any were.
    fn time_last_fill(p: &Probe, be: &VulkanBackend, over: &[Filler]) {
        let over_set: Vec<&Filler> = over.iter().collect();
        if !over_set.is_empty() {
            let secs = fill_all(be, &over_set).unwrap_or_else(|e| panic!("fill: {e}"));
            let bytes = over.len() as u64 * OVER_STEP;
            p.log(format_args!(
                "over-budget after: fill of the {} MiB allocated last {:.1} ms ({:.1} GB/s)",
                mib(bytes),
                secs * 1e3,
                bytes as f64 / secs / 1e9
            ));
        }
    }

    /// DXGI's two groups, local first.
    fn usage_groups(p: &Probe) -> (VideoMemory, VideoMemory) {
        (p.dxgi(Segment::Local), p.dxgi(Segment::NonLocal))
    }

    /// The demotion signal: what `CurrentUsage` of each group moved over the over-budget step.
    fn log_usage_delta(
        p: &Probe,
        usage_before: (VideoMemory, VideoMemory),
        usage_after: (VideoMemory, VideoMemory),
    ) {
        let delta = |a: u64, b: u64| (b as i64 - a as i64) / MIB as i64;
        p.log(format_args!(
            "over-budget: DXGI CurrentUsage delta over the allocation and the reads: LOCAL {} MiB, \
             NON_LOCAL {} MiB (a NON_LOCAL rise is memory demoted to system memory)",
            delta(usage_before.0.current_usage, usage_after.0.current_usage),
            delta(usage_before.1.current_usage, usage_after.1.current_usage),
        ));
    }

    /// Why the over-budget allocations stopped, and where usage stands against the budget.
    fn log_stop(p: &Probe, exit: &Exit, filler: &FillerHeap, own: u64) {
        let (heap_usage, m) = (
            heap_readings_from(&p.shared)[filler.index].3,
            p.dxgi(Segment::Local),
        );
        p.log(format_args!(
            "over-budget: stopped by {}; we allocated {} MiB in this heap (heapUsage {} MiB of the \
             {} MiB heap), against DXGI LOCAL Budget {} MiB and CurrentUsage {} MiB: usage is {} \
             the budget",
            match exit {
                Exit::PastBudget => "DXGI usage past its budget".to_string(),
                Exit::HeapGuard => "the heap's size (the budget was not passed)".to_string(),
                Exit::Refused(e) => format!("a refused allocation ({e})"),
            },
            mib(own),
            mib(heap_usage),
            mib(filler.size),
            mib(m.budget),
            mib(m.current_usage),
            if m.current_usage > m.budget {
                "past"
            } else {
                "within"
            }
        ));
    }

    /// The medians of the timed rounds before and after, and their ratios.
    fn log_medians(p: &Probe, before: &(Vec<f64>, Vec<f64>), after: &(Vec<f64>, Vec<f64>)) {
        let (fb, fa, rb, ra) = (
            median(&before.0),
            median(&after.0),
            median(&before.1),
            median(&after.1),
        );
        p.log(format_args!(
            "over-budget: median fill of the load {:.1} ms before, {:.1} ms after: ratio {:.2}; \
             median checksum read {:.1} ms before, {:.1} ms after: ratio {:.2}",
            fb * 1e3,
            fa * 1e3,
            fa / fb,
            rb * 1e3,
            ra * 1e3,
            ra / rb
        ));
    }

    /// Set the over-budget reservation back to 0 and end the notification.
    fn release_over_budget(p: &mut Probe, guard: ReservationGuard) {
        p.poll("over-budget reserved work done");
        p.adapter
            .set_reservation(Segment::Local, 0)
            .unwrap_or_else(|e| panic!("{e}"));
        drop(guard);
        p.log("over-budget: reservation set back to 0");
        p.poll("over-budget reservation back to 0");
        p.snapshot("over-budget reservation back to 0");
        p.unregister(NOTIFY_STEPS.len());
    }

    /// The parts of the probe that judge something, at a small size, which every run takes: a
    /// snapshot, the notification's registration and one wait on it, a reservation of nothing,
    /// one filled buffer and one verified checksum read.
    fn check_probe(p: &mut Probe, be: &VulkanBackend, filler: &FillerHeap, work: &Work) {
        p.snapshot("check");
        p.event = Some(BudgetEvent::register(&p.adapter).unwrap_or_else(|e| panic!("{e}")));
        p.adapter
            .set_reservation(Segment::Local, 0)
            .unwrap_or_else(|e| panic!("{e}"));
        p.poll("check");
        p.event = None;
        // The measured steps count their own notifications.
        p.fires = [0; NOTIFY_STEPS.len()];
        // The fillers pass by the backend's allocation guard, so the room is checked here.
        let (_, _, budget, usage) = heap_readings_from(&p.shared)[filler.index];
        if usage + CHECK_FILLER_BYTES + HEAP_MARGIN <= budget.min(filler.size) {
            let buffer = Filler::new(be, filler.ty, CHECK_FILLER_BYTES)
                .unwrap_or_else(|e| panic!("check filler: {e}"));
            drop(buffer);
        } else {
            p.log(format_args!(
                "skip: no room for the check's filler ({} MiB used of a {} MiB budget)",
                mib(usage),
                mib(budget)
            ));
        }
        assert!(
            work.read(be, 1).1,
            "the checksum read returned bytes other than those written"
        );
    }

    #[test]
    #[ignore = "requires a Vulkan GPU on Windows (WDDM budget probe)"]
    fn wddm_budget_probe() {
        let start = Instant::now();
        let cfg = infr_testkit::env_device_config();
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
        else {
            return;
        };
        let caps = be.capabilities();
        assert!(
            be.shared.has_mem_budget,
            "{}: VK_EXT_memory_budget is not enabled, so there is no heapBudget to compare with \
             DXGI's budget and no heapUsage to guard the heap with",
            caps.name
        );
        // 1. Which DXGI adapter is this Vulkan device?
        let mut p = open_probe(start, &be, &caps);
        let filler = find_filler_heap(&p);
        let work = Work::new(&be);
        check_probe(&mut p, &be, &filler, &work);
        if !infr_testkit::measure_requested() {
            return;
        }

        let Settings {
            hold,
            wait,
            step,
            reserve_fill,
            load,
        } = read_settings(caps.integrated, filler.size);
        p.log(format_args!(
            "load {} MiB in steps of {} MiB; steady interval {hold} s, notification window {wait} s",
            mib(load),
            mib(step)
        ));
        // Our own bytes in the filler heap, which the heap guard counts beside `heapUsage`: the
        // checksum buffers only where they sit in that heap.
        let split = work.heap_split(&be, &filler.mp, filler.index);
        let mut own = split.in_heap;
        p.log(format_args!(
            "checksum buffers: {} MiB in the filler heap (counted in our bytes), {} MiB in another \
             heap, {} MiB unknown (not pooled, or their flags cannot settle the heap; not counted)",
            mib(split.in_heap),
            mib(split.elsewhere),
            mib(split.unknown)
        ));

        // 2. Does the budget drift with nothing allocated?
        p.snapshot("idle");
        p.dwell("idle", hold);

        // 3. What does the budget do as a load arrives, and while it is held? The notification
        // is registered for the rest of the load.
        let (fillers, held) = arrive_load(&mut p, &be, filler.ty, load, step);
        own += held;
        p.step = "hold";
        p.dwell("load held", hold);

        // 4. Does a reservation raise the budget or stop a contraction? The load stays held.
        p.step = "reserve";
        let _reservation = ReservationGuard(p.adapter.clone());
        reservation_step(&mut p, own, hold);

        // 5. Does the budget change when another process takes VRAM?
        notification_window(&mut p, wait);
        if !reserve_fill {
            p.unregister(NOTIFY_STEPS.len() - 1);
        }

        // 6. Does going past DXGI's budget silently demote memory? The load's buffers are the
        // oldest memory; the checksum buffer predates them.
        let load_set: Vec<&Filler> = fillers.iter().collect();
        let timed = TimedWork {
            be: &be,
            load_set: &load_set,
            work: &work,
            held,
        };
        timed.warm_up();
        let before = timed.times(&p, "before");
        p.snapshot("over-budget before");
        let usage_before = usage_groups(&p);
        let fill_reservation = reserve_fill.then(|| reserve_over_budget(&mut p));
        let mut over: Vec<Filler> = Vec::new();
        let exit = fill_over_budget(&mut p, &be, &filler, &mut own, &mut over);
        let after = timed.times(&p, "after");
        time_last_fill(&p, &be, &over);
        p.snapshot("over-budget after reads");
        log_usage_delta(&p, usage_before, usage_groups(&p));
        log_stop(&p, &exit, &filler, own);
        log_medians(&p, &before, &after);
        if let Some(guard) = fill_reservation {
            release_over_budget(&mut p, guard);
        }

        // 7. Free everything.
        drop(over);
        drop(fillers);
        drop(work);
        p.snapshot("final");
    }
}
