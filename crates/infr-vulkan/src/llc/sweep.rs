//! The bandwidth sweep: its sizes and caps, the timed reads and the knee they show.

use std::time::Instant;

use ash::vk;
use heapr_vulkan::Location;
use infr_core::error::Result;
use infr_core::math;

use crate::{Backing, VkBuffer, VulkanBackend};

/// The smallest buffer the sweep reads: below every last-level cache we know of, so the drop is
/// inside the sweep even on an integrated GPU whose only shared cache is a small L2.
const SWEEP_MIN: u64 = 64 << 10;
/// The largest buffer the sweep reads, when the device has the room ([`FIXED_HEAP_SHARE`]): past
/// the largest last-level cache we know of by enough that the memory rate is a plateau, not a
/// slope.
const SWEEP_MAX: u64 = 1 << 30;
/// The largest buffer the device's fixed limits allow is at most this fraction of the largest
/// device-local heap ([`Caps::fixed`]). Tighter than [`LIVE_HEAP_SHARE`] (1/5 vs 1/4) so a
/// `<= 4 GiB` discrete GPU leaves 20% headroom for OS and driver VRAM reserves when idle,
/// letting [`Caps::live`] clear [`Caps::fixed`] so the sweep finishes as `full` and caches to
/// disk; on `>= 5 GiB` GPUs [`SWEEP_MAX`] already caps `fixed`.
const FIXED_HEAP_SHARE: u64 = 5;
/// The largest buffer is at most this fraction of the memory free to this process now
/// ([`Caps::live`]), so the sweep never crowds a loaded model.
const LIVE_HEAP_SHARE: u64 = 4;
/// Buffer sizes per doubling.
const STEPS_PER_OCTAVE: u32 = 4;
/// What one timed read covers at least, in bytes: a small buffer is read this many bytes' worth
/// of times over, so every size's time is long against the submit's fixed cost and the
/// timestamps' resolution.
const READ_BYTES: u64 = 256 << 20;
/// Timed reads per size; the fastest counts, as the one least disturbed by anything else.
const ROUNDS: usize = 3;
/// Workgroups per compute unit the read is spread over: enough waves in flight to cover memory
/// latency on every architecture we run.
const GROUPS_PER_CU: usize = 8;
/// The compute units assumed when the device reports none.
const UNKNOWN_CUS: usize = 64;
/// Threads per workgroup of `bw_check.comp`.
const WG_THREADS: usize = 256;

/// The memory rate is the median of this many of the largest sizes' rates (one octave).
const TAIL_POINTS: usize = STEPS_PER_OCTAVE as usize;
/// A size counts as served by a cache when it reads at least this many times the memory rate.
const RISE: f64 = 1.5;
/// The last cache level's rate is the best rate over this factor of sizes below its last cached
/// size: a span that reaches back into that level's plateau without reaching the level below it.
const PLATEAU_SPAN: f64 = 4.0;

/// One size of the sweep and the rate it read at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub bytes: u64,
    /// GB/s (10^9 bytes a second).
    pub gbs: f64,
}

/// Where the read rate falls from the last cache level's to the memory's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knee {
    /// The effective cache size: where the rate crosses halfway between the two levels, in bytes.
    pub bytes: u64,
    /// The last cache level's rate, GB/s.
    pub cache_gbs: f64,
    /// The memory rate, GB/s.
    pub memory_gbs: f64,
}

/// What caps the sweep's largest buffer, in bytes. It reads up to the smaller of the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Caps {
    /// What the device's fixed limits allow: [`SWEEP_MAX`], a [`FIXED_HEAP_SHARE`] of the largest
    /// device-local heap, `maxStorageBufferRange` (the kernel binds the buffer as one storage
    /// buffer) and `maxMemoryAllocationSize`. The same on every run of a device and driver.
    pub(super) fixed: u64,
    /// A [`LIVE_HEAP_SHARE`] of the memory free to this process now (after
    /// `kernels.vulkan.max_vram`), so the sweep never crowds a loaded model. Moves with load.
    pub(super) live: u64,
}

/// Pure calculation of [`Caps`] from the device's fixed limits and live free memory.
fn sweep_caps_from(heap: u64, available: u64, max_storage: u64, max_alloc: u64) -> Caps {
    Caps {
        fixed: SWEEP_MAX
            .min(heap / FIXED_HEAP_SHARE)
            .min(max_storage)
            .min(max_alloc),
        live: available / LIVE_HEAP_SHARE,
    }
}

/// A finished sweep.
#[derive(Clone, Debug)]
pub struct Sweep {
    /// Every size read, smallest first.
    pub points: Vec<Point>,
    /// `None` when the rates show no drop to a memory plateau inside the sweep.
    pub knee: Option<Knee>,
    /// The largest size read is the one the device's fixed limits allow ([`Caps::fixed`]), not
    /// one the memory free at the time cut short.
    pub full: bool,
    /// The sweep's wall time, seconds.
    pub secs: f64,
}

impl Sweep {
    /// The figure `device.llc_bytes` takes from this sweep in this process: the knee, or 0 (not
    /// known).
    pub(crate) fn llc_bytes(&self) -> u64 {
        self.knee.map_or(0, |k| k.bytes)
    }

    /// The figure to keep for later processes, or why there is none. Only a knee found over
    /// every size the device's fixed limits allow is kept: a sweep the free memory cut short may
    /// have stopped short of the memory plateau, and a sweep with no knee may be one of those or
    /// a passing disturbance, so either would otherwise stand until the next driver version.
    /// A knee of 0 bytes is not a figure at all (a degenerate measurement), and is never kept:
    /// `Some(0)` reads back as "not known", so a later process would neither use it nor sweep.
    pub(crate) fn to_keep(&self) -> std::result::Result<u64, &'static str> {
        if !self.full {
            return Err("not kept: the memory free at the time cut the sweep short");
        }
        match self.knee {
            Some(k) if k.bytes > 0 => Ok(k.bytes),
            Some(_) => Err("not kept: the knee is not a positive size"),
            None => Err("not kept: no drop to a memory plateau found"),
        }
    }

    /// One line for the log and `infr tune show`.
    pub(crate) fn describe(&self) -> String {
        let range = match (self.points.first(), self.points.last()) {
            (Some(a), Some(b)) => format!("{} to {}", mib(a.bytes), mib(b.bytes)),
            _ => "no sizes".to_string(),
        };
        match self.knee {
            Some(k) => format!(
                "knee at {}, {:.0} GB/s in cache and {:.0} GB/s from memory ({} sizes, {range}, \
                 {:.2} s)",
                mib(k.bytes),
                k.cache_gbs,
                k.memory_gbs,
                self.points.len(),
                self.secs
            ),
            None => format!(
                "no drop to a memory plateau found ({} sizes, {range}, {:.2} s)",
                self.points.len(),
                self.secs
            ),
        }
    }
}

fn mib(bytes: u64) -> String {
    format!("{:.2} MiB", bytes as f64 / (1u64 << 20) as f64)
}

/// The effective last-level cache size of a sweep's `points` (smallest size first), or `None`
/// when they show no drop to a memory plateau.
///
/// The memory rate is the median of the largest sizes' rates. The last cached size is the
/// largest whose rate is clearly above it ([`RISE`]); the cache's rate is the best within
/// [`PLATEAU_SPAN`] below that size, so a faster, smaller level further down (an L2 under an
/// Infinity Cache) does not count. The knee is where the rate crosses halfway between the two,
/// interpolated on a log scale of size: halfway is robust to noise on both plateaus, and on a
/// sharp drop it lands within one step of the capacity.
pub fn knee(points: &[Point]) -> Option<Knee> {
    let n = points.len();
    if n < TAIL_POINTS + 2 {
        return None;
    }
    // A rate the sweep could not measure (an infinite one from a zero time, a NaN, or a zero)
    // has no crossing to locate: the interpolation below would take a NaN and round it to 0
    // bytes, a figure a full sweep would then keep.
    if !points.iter().all(|p| p.gbs.is_finite() && p.gbs > 0.0) {
        return None;
    }
    let mut tail: Vec<f64> = points[n - TAIL_POINTS..].iter().map(|p| p.gbs).collect();
    tail.sort_by(f64::total_cmp);
    let memory_gbs = tail[TAIL_POINTS / 2];
    let top = points.iter().rposition(|p| p.gbs >= RISE * memory_gbs)?;
    // The drop has to be inside the sweep, ahead of the sizes the memory rate is taken from.
    if top >= n - TAIL_POINTS {
        return None;
    }
    let floor = points[top].bytes as f64 / PLATEAU_SPAN;
    let cache_gbs = points[..=top]
        .iter()
        .filter(|p| p.bytes as f64 >= floor)
        .map(|p| p.gbs)
        .fold(f64::MIN, f64::max);
    let half = (cache_gbs + memory_gbs) / 2.0;
    let i = points.iter().rposition(|p| p.gbs >= half)?;
    if i + 1 >= n {
        return None;
    }
    let (a, b) = (points[i], points[i + 1]);
    let frac = ((a.gbs - half) / (a.gbs - b.gbs)) as f32;
    let (la, lb) = (math::ln(a.bytes as f32), math::ln(b.bytes as f32));
    Some(Knee {
        bytes: math::exp(la + frac * (lb - la)).round() as u64,
        cache_gbs,
        memory_gbs,
    })
}

/// The sizes the sweep reads, `STEPS_PER_OCTAVE` to a doubling from [`SWEEP_MIN`] up to `max`,
/// each a whole number of 4 KiB pages (so of `bw_check.comp`'s 16-byte words).
pub(super) fn sweep_sizes(max: u64) -> Vec<u64> {
    const PAGE: u64 = 4 << 10;
    (0..)
        .map(|i: u32| {
            // The whole doublings as a shift, so every octave's first size is exact.
            let octave = SWEEP_MIN << (i / STEPS_PER_OCTAVE);
            let step = (i % STEPS_PER_OCTAVE) as f32 / STEPS_PER_OCTAVE as f32;
            (octave as f64 * f64::from(math::powf(2.0, step))) as u64 / PAGE * PAGE
        })
        .take_while(|&s| s <= max)
        .collect()
}

/// Whether `buf`'s memory is device-local: neither a system-memory type nor an integrated GPU's
/// spill past its device-local heap.
fn device_local(buf: &VkBuffer) -> bool {
    match &buf.backing {
        Backing::Pooled(a, _) => buf
            .shared
            .pool
            .memory_flags(a)
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
        Backing::Vram { spilled, .. } => !spilled,
        _ => false,
    }
}

impl VulkanBackend {
    /// Run the bandwidth sweep on this device ([`Sweep`]). Refused when its buffer does not land
    /// in device-local memory: a spill to system memory would time the wrong memory.
    pub(crate) fn sweep_llc(&self) -> Result<Sweep> {
        let t0 = Instant::now();
        let caps = self.sweep_caps();
        let sizes = sweep_sizes(caps.fixed.min(caps.live));
        let max = *sizes
            .last()
            .ok_or_else(|| crate::be("the device has no room for the cache sweep's buffer"))?;
        let cus = match self.shared.caps.compute_units {
            0 => UNKNOWN_CUS,
            n => n as usize,
        };
        let full_groups = cus * GROUPS_PER_CU;
        // Plain device buffers, not `BufferUsage::Activations`: the sweep is not a forward, and
        // must not raise the activation high-water mark the seam's reserve is checked against.
        let src = self.make_buf(max as usize, Location::GpuOnly, "llc-sweep")?;
        if !device_local(&src) {
            return Err(crate::be(
                "the sweep's buffer is not in device-local memory",
            ));
        }
        let out = self.make_buf(
            full_groups * WG_THREADS * 16,
            Location::GpuOnly,
            "llc-sweep",
        )?;
        let mut points = Vec::with_capacity(sizes.len());
        for &bytes in &sizes {
            let n_vec4 = (bytes / 16) as usize;
            let groups = (n_vec4 / WG_THREADS).clamp(1, full_groups);
            let passes = READ_BYTES.div_ceil(bytes) as usize;
            // Brings a size that fits into the cache before it is timed.
            self.gpu_secs(|rec| rec.bw_sweep_at(&src, &out, n_vec4, 1, groups))?;
            let mut best = f64::MAX;
            for _ in 0..ROUNDS {
                let secs =
                    self.gpu_secs(|rec| rec.bw_sweep_at(&src, &out, n_vec4, passes, groups))?;
                best = best.min(secs);
            }
            points.push(Point {
                bytes,
                gbs: (passes as u64 * bytes) as f64 / best / 1e9,
            });
        }
        Ok(Sweep {
            knee: knee(&points),
            full: sweep_sizes(caps.fixed).last() == Some(&max),
            points,
            secs: t0.elapsed().as_secs_f64(),
        })
    }

    /// The two caps on the sweep's largest buffer ([`Caps`]).
    pub(super) fn sweep_caps(&self) -> Caps {
        let sh = &self.shared;
        // SAFETY: `physical_device` is the one the backend's device was created from, on the
        // process's instance, which outlives every backend.
        let mp = unsafe {
            sh.instance
                .get_physical_device_memory_properties(sh.physical_device)
        };
        let heap = mp.memory_heaps[..mp.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        sweep_caps_from(
            heap,
            crate::vram_info(sh, true).available,
            u64::from(crate::max_storage_buffer_range()),
            sh.max_mem_alloc_size,
        )
    }

    /// The GPU time of one command buffer `record` fills, in seconds: its segment's timestamps,
    /// or the wall time from before recording through the submit and wait where the queue writes
    /// none ([`crate::ForwardClock`]).
    pub(crate) fn gpu_secs(&self, record: impl FnOnce(&crate::Recorder<'_>)) -> Result<f64> {
        let clock = self.forward_clock();
        let rec = self.recorder()?;
        record(&rec);
        rec.finish()?;
        Ok(clock.busy_ns(self) as f64 * 1e-9)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::llc) const MIB: f64 = (1u64 << 20) as f64;

    /// A sweep's sizes from [`SWEEP_MIN`] to [`SWEEP_MAX`], with `rate(bytes)` read at each and a
    /// fixed pseudo-random wobble of up to `noise` either way.
    fn curve(rate: impl Fn(f64) -> f64, noise: f64) -> Vec<Point> {
        sweep_sizes(SWEEP_MAX)
            .into_iter()
            .enumerate()
            .map(|(i, bytes)| {
                // A small linear congruential sequence: the same wobble every run.
                let r = ((i as u64 * 1_103_515_245 + 12_345) % 1000) as f64 / 1000.0;
                Point {
                    bytes,
                    gbs: rate(bytes as f64) * (1.0 + noise * (2.0 * r - 1.0)),
                }
            })
            .collect()
    }

    /// A cache level of `size` bytes read at `fast`, dropping to `slow` past it over about a
    /// quarter octave either side (a smooth step in log size).
    fn level(bytes: f64, size: f64, fast: f64, slow: f64) -> f64 {
        let x = (bytes / size).log2() * 8.0;
        slow + (fast - slow) / (1.0 + x.exp())
    }

    /// The RX 7900 XTX's shape: a 6 MiB L2 far faster than the 96 MiB Infinity Cache, then
    /// memory. The knee is the Infinity Cache's, not the L2's.
    fn xtx_like(bytes: f64) -> f64 {
        let below_l2 = level(bytes, 96.0 * MIB, 3500.0, 900.0);
        level(bytes, 6.0 * MIB, 9000.0, below_l2)
    }

    pub(in crate::llc) fn within_a_step(got: u64, want: f64) -> bool {
        let step = 2f64.powf(1.0 / f64::from(STEPS_PER_OCTAVE));
        let got = got as f64;
        got >= want / step && got <= want * step
    }

    #[test]
    fn knee_is_the_last_cache_level_not_the_fastest() {
        let k = knee(&curve(xtx_like, 0.03)).expect("a knee");
        assert!(
            within_a_step(k.bytes, 96.0 * MIB),
            "knee at {} MiB, want 96",
            k.bytes as f64 / MIB
        );
        assert!((k.memory_gbs - 900.0).abs() < 900.0 * 0.05, "{k:?}");
        assert!((k.cache_gbs - 3500.0).abs() < 3500.0 * 0.05, "{k:?}");
    }

    #[test]
    fn knee_of_a_single_small_cache() {
        // An integrated GPU's shape: a 2 MiB L2, then shared system memory.
        let k = knee(&curve(|b| level(b, 2.0 * MIB, 400.0, 60.0), 0.03)).expect("a knee");
        assert!(
            within_a_step(k.bytes, 2.0 * MIB),
            "knee at {} MiB, want 2",
            k.bytes as f64 / MIB
        );
    }

    #[test]
    fn knee_of_a_sharp_drop_is_within_a_step() {
        for size in [1.0, 8.0, 32.0, 96.0, 128.0] {
            let pts = curve(
                |b| {
                    if b <= size * MIB {
                        2000.0
                    } else {
                        500.0
                    }
                },
                0.0,
            );
            let k = knee(&pts).expect("a knee");
            assert!(
                within_a_step(k.bytes, size * MIB),
                "{size} MiB: knee at {} MiB",
                k.bytes as f64 / MIB
            );
        }
    }

    #[test]
    fn no_knee_without_a_drop() {
        // Flat: no cache the sweep can see.
        assert_eq!(knee(&curve(|_| 500.0, 0.03)), None);
        // A cache larger than the largest size: no memory plateau to fall to.
        assert_eq!(
            knee(&curve(|b| level(b, 4096.0 * MIB, 3000.0, 800.0), 0.03)),
            None
        );
        // Too few sizes to tell.
        assert_eq!(knee(&curve(xtx_like, 0.0)[..TAIL_POINTS + 1]), None);
    }

    /// A rate the sweep could not measure has no crossing to locate. A zero best time makes the
    /// last cached size read at an infinite rate, and the crossing after it interpolates to NaN,
    /// which rounds to 0 bytes: a figure a full sweep would then keep.
    #[test]
    fn no_knee_from_a_rate_that_is_not_measurable() {
        let mut pts = curve(|b| if b <= 32.0 * MIB { 2000.0 } else { 500.0 }, 0.0);
        let top = pts.iter().rposition(|p| p.gbs >= 1000.0).unwrap();
        pts[top].gbs = f64::INFINITY;
        assert_eq!(knee(&pts), None);
        let mut pts = curve(xtx_like, 0.03);
        pts[0].gbs = f64::NAN;
        assert_eq!(knee(&pts), None);
        let mut pts = curve(xtx_like, 0.03);
        pts[0].gbs = 0.0;
        assert_eq!(knee(&pts), None);
    }

    /// A drop inside the top octave, the one the memory rate is taken from, is not a knee: the
    /// sweep did not reach the memory plateau past it.
    #[test]
    fn no_knee_from_a_drop_inside_the_top_octave() {
        let sizes = sweep_sizes(SWEEP_MAX);
        // Cached through the top octave's first size, from memory after it: the median of the
        // top octave is the memory rate, and the last cached size is inside that octave.
        let last_cached = sizes[sizes.len() - TAIL_POINTS] as f64;
        let pts = curve(|b| if b <= last_cached { 2000.0 } else { 500.0 }, 0.0);
        assert_eq!(knee(&pts), None);
    }

    #[test]
    fn sweep_sizes_are_pages_on_a_quarter_octave_grid() {
        let s = sweep_sizes(SWEEP_MAX);
        assert_eq!(s.first(), Some(&SWEEP_MIN));
        assert_eq!(s.last(), Some(&SWEEP_MAX));
        assert!(s.iter().all(|b| b % (4 << 10) == 0));
        assert!(s.windows(2).all(|w| w[0] < w[1]));
        let octaves = (SWEEP_MAX / SWEEP_MIN).ilog2() as usize;
        assert_eq!(s.len(), octaves * STEPS_PER_OCTAVE as usize + 1);
        assert!(sweep_sizes(SWEEP_MIN - 1).is_empty());
    }

    #[test]
    fn sweep_caps_leave_headroom_for_small_discrete_gpus() {
        const GIB: u64 = 1 << 30;
        const MIB_U64: u64 = 1 << 20;
        let storage = u64::from(u32::MAX);
        let alloc = 4 * GIB;
        let is_full = |caps: Caps| {
            let sizes = sweep_sizes(caps.fixed.min(caps.live));
            let max = sizes.last().copied();
            max.is_some() && sweep_sizes(caps.fixed).last().copied() == max
        };

        // 24 GiB GPU: SWEEP_MAX (1 GiB) caps fixed; idle is full, loaded cuts short.
        let c24_idle = sweep_caps_from(24 * GIB, 23 * GIB, storage, alloc);
        assert_eq!(c24_idle.fixed, SWEEP_MAX);
        assert!(is_full(c24_idle));
        let c24_loaded = sweep_caps_from(24 * GIB, 2 * GIB, storage, alloc);
        assert_eq!(c24_loaded.fixed, SWEEP_MAX);
        assert!(!is_full(c24_loaded));

        // 4 GiB GPU: fixed is 1/5 heap (~819.2 MiB); idle with ~10% OS/driver reserve (~3.5 GiB
        // free -> live 900 MiB) clears fixed, while a loaded model (2 GiB free -> live 512 MiB)
        // cuts the sweep short.
        let c4_idle = sweep_caps_from(4 * GIB, 3600 * MIB_U64, storage, alloc);
        assert_eq!(c4_idle.fixed, 4 * GIB / FIXED_HEAP_SHARE);
        assert!(c4_idle.live >= c4_idle.fixed);
        assert!(is_full(c4_idle));
        let c4_loaded = sweep_caps_from(4 * GIB, 2 * GIB, storage, alloc);
        assert!(!is_full(c4_loaded));

        // 2 GiB GPU (e.g. MX550): fixed is 1/5 heap (~409.6 MiB -> 362.04 MiB step); idle with
        // ~15% OS/driver reserve (~1750 MiB free -> live 437.5 MiB) clears fixed and caches to
        // disk, while a loaded model (1024 MiB free -> live 256 MiB) cuts short.
        let c2_idle = sweep_caps_from(2 * GIB, 1750 * MIB_U64, storage, alloc);
        assert_eq!(c2_idle.fixed, 2 * GIB / FIXED_HEAP_SHARE);
        assert!(c2_idle.live >= c2_idle.fixed);
        assert!(is_full(c2_idle));
        let c2_loaded = sweep_caps_from(2 * GIB, 1024 * MIB_U64, storage, alloc);
        assert!(!is_full(c2_loaded));

        // Tighter storage/allocation limits still bound fixed.
        let c_storage = sweep_caps_from(24 * GIB, 23 * GIB, 256 * MIB_U64, alloc);
        assert_eq!(c_storage.fixed, 256 * MIB_U64);
        assert!(is_full(c_storage));
        let c_alloc = sweep_caps_from(24 * GIB, 23 * GIB, storage, 128 * MIB_U64);
        assert_eq!(c_alloc.fixed, 128 * MIB_U64);
        assert!(is_full(c_alloc));

        // Zero heap or zero available memory produces empty sweep sizes and is never full.
        let c_no_heap = sweep_caps_from(0, 2 * GIB, storage, alloc);
        assert_eq!(c_no_heap.fixed, 0);
        assert!(sweep_sizes(c_no_heap.fixed.min(c_no_heap.live)).is_empty());
        assert!(!is_full(c_no_heap));
        let c_no_avail = sweep_caps_from(2 * GIB, 0, storage, alloc);
        assert_eq!(c_no_avail.live, 0);
        assert!(sweep_sizes(c_no_avail.fixed.min(c_no_avail.live)).is_empty());
        assert!(!is_full(c_no_avail));
    }

    fn sweep(full: bool, knee_bytes: Option<u64>) -> Sweep {
        Sweep {
            points: Vec::new(),
            knee: knee_bytes.map(|bytes| Knee {
                bytes,
                cache_gbs: 3000.0,
                memory_gbs: 800.0,
            }),
            full,
            secs: 0.0,
        }
    }

    /// Only a knee found over every size the fixed limits allow is kept: a sweep the free memory
    /// cut short, a sweep with no knee, and a knee that is not a size, give a figure for the
    /// process alone.
    #[test]
    fn only_a_full_sweeps_knee_is_kept() {
        assert_eq!(sweep(true, Some(96 << 20)).to_keep(), Ok(96 << 20));
        // Cut short by the memory free at the time: used now, never kept.
        let capped = sweep(false, Some(64 << 20));
        assert_eq!(capped.llc_bytes(), 64 << 20);
        assert!(capped.to_keep().is_err());
        // No knee is not kept as 0, full or not.
        assert!(sweep(true, None).to_keep().is_err());
        assert!(sweep(false, None).to_keep().is_err());
        assert_eq!(sweep(true, None).llc_bytes(), 0);
        // A 0-byte knee would read back as "not known" and stop every later process sweeping.
        assert_eq!(sweep(true, Some(0)).llc_bytes(), 0);
        assert!(sweep(true, Some(0)).to_keep().is_err());
    }
}
