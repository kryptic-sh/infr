//! The `prof.vram` checkpoints, forward samples and memory breakdown.

use super::*;

/// Log a `prof.vram` checkpoint line labelled `at` for the Vulkan device that owns `buf`; nothing
/// for a buffer of another backend, nor for a tensor-, expert- or pipeline-parallel backend's
/// wrapper buffer, which this does not unwrap into its ranks. The caller checks `prof.vram`
/// first.
///
/// For `infr-llama`'s seam, which holds the backend only as `&dyn Backend` and has its own
/// points to mark (the context fit after the weight load): any buffer of the session reaches the
/// device's shared state, so this needs no `Backend` method. Hidden because it is a profiling
/// hook, not an API.
#[doc(hidden)]
pub fn prof_vram_checkpoint(buf: &dyn Buffer, at: &'static str) {
    if let Some(vk_buf) = buf.as_any().downcast_ref::<VkBuffer>() {
        vram_checkpoint(&vk_buf.shared, at, false);
    }
}

/// Log the `prof.vram` lines for a session whose one-time init has finished, for the Vulkan device
/// that owns `buf`: the live `post-load vram in use` figure, from which the VRAM-audit residual
/// math (in use minus the weights and KV estimate) starts, and the `after the session init`
/// checkpoint. Nothing for a buffer of another backend or a multi-device wrapper's buffer, as
/// [`prof_vram_checkpoint`]. The caller checks `prof.vram` first.
#[doc(hidden)]
pub fn prof_vram_session_init(buf: &dyn Buffer) {
    let Some(vk_buf) = buf.as_any().downcast_ref::<VkBuffer>() else {
        return;
    };
    let v = vram_info(&vk_buf.shared, false);
    tracing::info!(
        "post-load vram in use: {:.2} GiB of {:.2} GiB{} ({})",
        v.total.saturating_sub(v.available) as f64 / (1u64 << 30) as f64,
        v.total as f64 / (1u64 << 30) as f64,
        v.limit_note(),
        if v.live { "live" } else { "tracked" },
    );
    vram_checkpoint(&vk_buf.shared, "after the session init", false);
}

/// What the `prof.vram` checkpoints ([`vram_checkpoint`]) and per-forward samples
/// ([`vram_sample_forward`]) remember between lines: which of the once-only checkpoints have
/// logged, how many forwards were sampled, and the running maxima. Touched only with `prof.vram`
/// on.
#[derive(Default)]
pub(crate) struct VramCheckpoints {
    /// The first forward has logged (see [`ForwardClock::observe`]).
    pub(crate) forward: AtomicBool,
    /// Forwards sampled so far; a sample's index is its count at the time.
    forwards: AtomicU64,
    /// The highest figures any checkpoint or forward sample saw.
    peaks: Mutex<VramPeaks>,
}

/// Where a `prof.vram` reading was taken: a named checkpoint, or the `n`th forward sample.
#[derive(Clone, Copy)]
pub(crate) enum VramAt {
    Checkpoint(&'static str),
    Forward(u64),
}

impl std::fmt::Display for VramAt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VramAt::Checkpoint(at) => write!(f, "'{at}'"),
            VramAt::Forward(n) => write!(f, "forward {n}"),
        }
    }
}

/// The running maxima of [`VramCheckpoints`], each with where it was reached. A driver without
/// `VK_EXT_memory_budget` leaves `usage` and `untallied` empty.
#[derive(Default)]
pub(crate) struct VramPeaks {
    pub(crate) usage: Option<(u64, VramAt)>,
    pub(crate) device_used: Option<(u64, VramAt)>,
    /// `usage − device_used`.
    pub(crate) untallied: Option<(i64, VramAt)>,
}

impl VramPeaks {
    pub(crate) fn note(&mut self, usage: Option<u64>, device_used: u64, at: VramAt) {
        fn raise<T: PartialOrd + Copy>(peak: &mut Option<(T, VramAt)>, v: T, at: VramAt) {
            if peak.is_none_or(|(p, _)| v > p) {
                *peak = Some((v, at));
            }
        }
        raise(&mut self.device_used, device_used, at);
        if let Some(usage) = usage {
            raise(&mut self.usage, usage, at);
            raise(&mut self.untallied, usage as i64 - device_used as i64, at);
        }
    }
}

/// The counts `prof.vram` reads before and after a forward ([`VulkanShared::memory_counts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MemoryCounts {
    /// Live `VkDeviceMemory` objects.
    pub(crate) objects: u64,
    /// Blocks the pool has opened since it was made, live or not.
    pub(crate) opens: u64,
}

/// `run`'s result with `count()` read before and after it: how `prof.vram` brackets a forward.
pub(crate) fn vram_count_around<R, T>(
    count: impl Fn() -> T,
    run: impl FnOnce() -> R,
) -> (R, (T, T)) {
    let before = count();
    let out = run();
    (out, (before, count()))
}

/// The per-forward `prof.vram` line: forward `n` on `device`, with the live `VkDeviceMemory`
/// object count before and after it, the blocks the pool opened in between, and `empty_kept`, the
/// bytes of the device-local empty blocks the pool holds after it ([`pool::Pool::empty_bytes`]).
/// One fixed shape, so two builds' lines can be diffed.
pub(crate) fn vram_forward_line(
    n: u64,
    device: &str,
    (before, after): (MemoryCounts, MemoryCounts),
    empty_kept: u64,
) -> String {
    format!(
        "vram forward {n} on {device}: live memory objects {} -> {}, opened {}, empty kept \
         {:.1} MiB",
        before.objects,
        after.objects,
        after.opens - before.opens,
        empty_kept as f64 / (1u64 << 20) as f64
    )
}

/// One `prof.vram` sample after a forward's `Backend::execute` or `execute_chain` returns: both
/// wait for the forward's last submit to complete before returning, so the GPU work is done and
/// the driver's usage holds everything still allocated at that moment (the session's buffers,
/// pipelines and descriptor pools the forward built). Memory allocated and freed again within
/// the forward is gone by then and is not seen. Only raises the running maxima, which the
/// end-of-run line prints, and logs the forward's `vram forward` line ([`vram_forward_line`]) from
/// `counts`, the live memory object and block-open counts `(before, after)` around the forward
/// ([`vram_count_around`], which brackets only the backend's `execute` call).
/// Counted per call on this device: a multi-device backend calls each rank's `execute` once per
/// segment of its forward, so there `n` counts segments, not forwards.
pub(crate) fn vram_sample_forward(s: &VulkanShared, counts: (MemoryCounts, MemoryCounts)) {
    let n = s.vram_checkpoints.forwards.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::info!(
        "{}",
        vram_forward_line(n, &s.caps.name, counts, s.pool.empty_bytes())
    );
    let usage = CountedHeaps::read(s).reading.map(|(_, usage)| usage);
    let tallied = s.device_used.load(Ordering::Relaxed);
    s.vram_checkpoints
        .peaks
        .lock()
        .unwrap()
        .note(usage, tallied, VramAt::Forward(n));
}

/// One `prof.vram` line at checkpoint `at`: the counted heaps ([`CountedHeaps`]), the driver's
/// budget and usage over them, and what this backend accounts for itself.
///
/// The point is the driver's own memory, which nothing in the backend tallies: `usage −
/// device_used`. `device_used` charges each `GpuOnly` allocation by its own size, a sub-allocation
/// in a pooled block included, never the block whole, so that difference also holds
/// everything on the counted heaps the tally leaves out: the free space of the open blocks, every
/// non-`GpuOnly` allocation (upload staging, readback), the unified-memory spill buffers (`GpuOnly`
/// but uncharged, `spilled`), `kv.overflow` host KV buffers on unified memory and P2P
/// (`Backing::External`) allocations. The open blocks and the bytes their chunks hold are printed
/// beside it so the largest of those can be told apart. `end` adds the running maxima over every
/// checkpoint and forward sample. With the pool's breakdown on, further lines break the live
/// memory down by memory type and allocation kind ([`vram_breakdown_lines`]).
pub(crate) fn vram_checkpoint(s: &VulkanShared, at: &'static str, end: bool) {
    const MIB: f64 = (1u64 << 20) as f64;
    let mib = |b: u64| b as f64 / MIB;
    let heaps = CountedHeaps::read(s);
    let tallied = s.device_used.load(Ordering::Relaxed);
    let counted_types = heaps.counted_types();
    let (blocks, chunks) = s.pool.open_blocks(|ty| counted_types[ty]);
    let blocks = format!(
        "open pool blocks {:.1} MiB, {:.1} MiB of them sub-allocated",
        mib(blocks),
        mib(chunks)
    );
    let act_live = s.act_live.load(Ordering::Relaxed);
    let act_peak = s.act_peak.load(Ordering::Relaxed);
    let act_held = s.act_held.load(Ordering::Relaxed);
    let objects = s.memory_objects();
    let mut peaks = s
        .vram_checkpoints
        .peaks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    peaks.note(
        heaps.reading.map(|(_, usage)| usage),
        tallied,
        VramAt::Checkpoint(at),
    );
    let driver = match heaps.reading {
        None => "driver budget/usage unknown (no VK_EXT_memory_budget)".to_string(),
        Some((budget, usage)) => format!(
            "driver budget {:.1} MiB, usage {:.1} MiB; usage - device_used {:.1} MiB",
            mib(budget),
            mib(usage),
            (usage as i64 - tallied as i64) as f64 / MIB,
        ),
    };
    let peak = if end {
        let at_most = |p: Option<(u64, VramAt)>| match p {
            Some((v, seen)) => format!("{:.1} MiB at {seen}", mib(v)),
            None => "unknown".to_string(),
        };
        let untallied = match peaks.untallied {
            Some((v, seen)) => format!("{:.1} MiB at {seen}", v as f64 / MIB),
            None => "unknown".to_string(),
        };
        format!(
            "; over {} forward(s) and the checkpoints, highest usage {}, device_used {}, usage - \
             device_used {untallied}",
            s.vram_checkpoints.forwards.load(Ordering::Relaxed),
            at_most(peaks.usage),
            at_most(peaks.device_used),
        )
    } else {
        String::new()
    };
    drop(peaks);
    tracing::info!(
        "vram checkpoint '{at}' on {}: {} heap(s) {:.1} MiB; {driver}; device_used {:.1} MiB \
         (pooled sub-allocations by their own size); {blocks}; activations live {:.1} MiB, peak \
         {:.1} MiB, held for reuse {:.1} MiB (allocated, in device_used and the pool blocks); live \
         memory objects {objects}{peak}",
        s.caps.name,
        if s.caps.unified_memory {
            "unified"
        } else {
            "device-local"
        },
        mib(heaps.total),
        mib(tallied),
        mib(act_live),
        mib(act_peak),
        mib(act_held),
    );
    if let Some(breakdown) = s.pool.breakdown() {
        let types: Vec<(vk::MemoryPropertyFlags, usize)> = heaps.mp.memory_types
            [..heaps.mp.memory_type_count as usize]
            .iter()
            .map(|t| (t.property_flags, t.heap_index as usize))
            .collect();
        let usage = heaps.reading.map(|(_, usage)| usage);
        for line in vram_breakdown_lines(&breakdown, &types, &heaps.counted, usage) {
            tracing::info!("vram checkpoint '{at}' on {}: {line}", s.caps.name);
        }
    }
}

/// A memory type's property flags as the `prof.vram` breakdown prints them: the four that say
/// where the memory lives and how the host reaches it by name, any other bits raw.
fn mem_type_flags(flags: vk::MemoryPropertyFlags) -> String {
    use vk::MemoryPropertyFlags as F;
    let named = [
        (F::DEVICE_LOCAL, "DEVICE_LOCAL"),
        (F::HOST_VISIBLE, "HOST_VISIBLE"),
        (F::HOST_COHERENT, "HOST_COHERENT"),
        (F::HOST_CACHED, "HOST_CACHED"),
    ];
    let mut parts: Vec<String> = named
        .iter()
        .filter(|(f, _)| flags.contains(*f))
        .map(|(_, name)| name.to_string())
        .collect();
    let rest = named
        .iter()
        .fold(flags.as_raw(), |rest, (f, _)| rest & !f.as_raw());
    if rest != 0 {
        parts.push(format!("{rest:#x}"));
    }
    if parts.is_empty() {
        "no flags".to_string()
    } else {
        parts.join("|")
    }
}

/// Where a [`pool::MemKind`] sorts in a breakdown line, and what the line calls it.
fn mem_kind_order_and_name(kind: pool::MemKind) -> ((u8, u8), String) {
    use pool::MemKind as K;
    let loc = |l: Location| match l {
        Location::GpuOnly => 0,
        Location::CpuToGpu => 1,
        Location::GpuToCpu => 2,
    };
    match kind {
        K::Sub(l) => ((0, loc(l)), format!("{l:?}")),
        K::Own(l) => ((1, loc(l)), format!("{l:?} own blocks")),
        K::Mapped => ((2, 0), "mapped by the backend".to_string()),
        K::MappedSpill => ((3, 0), "mapped spill (uncharged)".to_string()),
        K::MappedStaging => ((4, 0), "mapped host staging (uncharged)".to_string()),
    }
}

/// The `prof.vram` breakdown of `b`'s live memory, as lines: one per memory type holding any,
/// with its flags and heap (`types`, by type index) and its bytes, which are its open shared
/// blocks whole plus every allocation with memory of its own; what the shared blocks hold is
/// listed inside them by location. Then the sum over the memory types on the `counted` heaps
/// beside the driver's `usage` of them, and the shared blocks and the tally's own blocks beside
/// the bytes of every block the heap itself holds.
pub(crate) fn vram_breakdown_lines(
    b: &pool::Breakdown,
    types: &[(vk::MemoryPropertyFlags, usize)],
    counted: &[bool],
    usage: Option<u64>,
) -> Vec<String> {
    const MIB: f64 = (1u64 << 20) as f64;
    let mib = |v: u64| format!("{:.1} MiB", v as f64 / MIB);
    let mut lines = Vec::new();
    let mut on_counted = 0u64;
    for (ty, &(flags, heap)) in types.iter().enumerate() {
        let mut kinds: Vec<_> = b
            .live
            .iter()
            .filter(|(t, _, bytes)| *t == ty && *bytes > 0)
            .map(|&(_, kind, bytes)| (mem_kind_order_and_name(kind), kind, bytes))
            .collect();
        kinds.sort_by_key(|(order, _, _)| order.0);
        let blocks = b.blocks.get(ty).copied().unwrap_or(0);
        if kinds.is_empty() && blocks == 0 {
            continue;
        }
        let (subs, owns): (Vec<_>, Vec<_>) = kinds
            .into_iter()
            .partition(|(_, kind, _)| matches!(kind, pool::MemKind::Sub(_)));
        let own: u64 = owns.iter().map(|(_, _, bytes)| bytes).sum();
        let held = subs
            .iter()
            .map(|((_, name), _, bytes)| format!("{name} {}", mib(*bytes)))
            .collect::<Vec<_>>();
        let held = if held.is_empty() {
            "nothing".to_string()
        } else {
            held.join(", ")
        };
        let mut parts = vec![format!("shared blocks {} holding {held}", mib(blocks))];
        parts.extend(
            owns.iter()
                .map(|((_, name), _, bytes)| format!("{name} {}", mib(*bytes))),
        );
        let total = blocks + own;
        let is_counted = counted.get(heap).copied().unwrap_or(false);
        let note = if is_counted { "" } else { ", not counted" };
        let head = format!(
            "memory type {ty} ({}; heap {heap}{note})",
            mem_type_flags(flags)
        );
        if is_counted {
            on_counted += total;
        }
        lines.push(format!("{head}: {} = {}", mib(total), parts.join(" + ")));
    }
    let shared: u64 = b.blocks.iter().sum();
    let own_blocks: u64 = b
        .live
        .iter()
        .filter(|(_, kind, _)| kind.own_block())
        .map(|(_, _, bytes)| bytes)
        .sum();
    let driver = match usage {
        Some(usage) => format!(
            "driver usage {}; usage - by type {:.1} MiB (the driver's own memory and anything \
             allocated outside the backend's allocators)",
            mib(usage),
            (usage as i64 - on_counted as i64) as f64 / MIB
        ),
        None => "driver usage unknown (no VK_EXT_memory_budget)".to_string(),
    };
    let ours = shared + own_blocks;
    let check = if ours == b.reserved {
        "agree".to_string()
    } else {
        format!("DISAGREE: the heap holds {}", mib(b.reserved))
    };
    lines.push(format!(
        "by memory type on the counted heaps {}; {driver}; the heap's blocks by type and tally {} \
         ({check} with the heap's own count)",
        mib(on_counted),
        mib(ours),
    ));
    lines
}
