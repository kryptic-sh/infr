//! `device.llc_bytes`: the GPU's last-level cache size (`docs/plan/26-cache-aware-gpu-sizing.md`).
//!
//! Vulkan reports no cache size, so the figure comes from, in order of what wins: a setting
//! (`INFR_TUNE`, config, command line), a tuning-table row holding the card's published figure,
//! or a measurement. A setting or row resolves at device open with every other parameter; the
//! measurement is settled the first time something reads the figure ([`VulkanBackend::llc`]),
//! from the kept file or, failing that, a sweep run then, so an open pays nothing for a figure
//! no decision reads.
//!
//! **The sweep** reads buffers of growing size, several times each, and times the reads: a
//! buffer that fits the cache is served from it after the first pass, one that does not streams
//! from memory. The effective cache size is where the read rate falls from the last cache level's
//! to the memory's ([`knee`]). The read is `bw_check.comp`'s `-DSWEEP` build, the same linear read
//! the placement probe (`uma_probe.rs`) and `bw_scan.comp` time.
//!
//! **The store** keeps the result beside the pipeline cache, in the infr cache directory, one
//! file per device and keyed by its driver version and name, sealed like every other file there
//! (`infr_core::kernel_cache::seal`), so the sweep runs once per device and driver. Deleting the
//! file ([`store_path`]) measures again at the next read. With `kernels.vulkan.pipeline_cache_disk
//! = false` the store is off with the pipeline cache: nothing is read or written, and every
//! process that reads the figure sweeps.

use std::path::{Path, PathBuf};
use std::time::Instant;

use ash::vk;
use heapr_vulkan::Location;
use infr_core::config::Config;
use infr_core::error::Result;
use infr_core::kernel_cache::{seal, unseal, write_sealed, Rejected};
use infr_core::math;

use crate::tuning::resolve::TuningFile;
use crate::tuning::{DeviceFacts, TuningReport};
use crate::{Backing, VkBuffer, VulkanBackend};

/// The tuning parameter this module settles.
pub(crate) const KEY: &str = "device.llc_bytes";

/// The store's producer magic and layout version. A change to how the sweep measures bumps it,
/// so a figure taken the old way is measured again.
const STORE_MAGIC: [u8; 8] = *b"INFRLLC1";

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
pub(crate) struct Point {
    pub bytes: u64,
    /// GB/s (10^9 bytes a second).
    pub gbs: f64,
}

/// Where the read rate falls from the last cache level's to the memory's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Knee {
    /// The effective cache size: where the rate crosses halfway between the two levels, in bytes.
    pub bytes: u64,
    /// The last cache level's rate, GB/s.
    pub cache_gbs: f64,
    /// The memory rate, GB/s.
    pub memory_gbs: f64,
}

/// What caps the sweep's largest buffer, in bytes. It reads up to the smaller of the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Caps {
    /// What the device's fixed limits allow: [`SWEEP_MAX`], a [`FIXED_HEAP_SHARE`] of the largest
    /// device-local heap, `maxStorageBufferRange` (the kernel binds the buffer as one storage
    /// buffer) and `maxMemoryAllocationSize`. The same on every run of a device and driver.
    fixed: u64,
    /// A [`LIVE_HEAP_SHARE`] of the memory free to this process now (after
    /// `kernels.vulkan.vram_limit`), so the sweep never crowds a loaded model. Moves with load.
    live: u64,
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
pub(crate) struct Sweep {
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
pub(crate) fn knee(points: &[Point]) -> Option<Knee> {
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
fn sweep_sizes(max: u64) -> Vec<u64> {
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

/// The store's file for a device: one per PCI vendor and device id, with a hash of the device
/// name because two cards can share an id (0x744c is the RX 7900 XT and XTX), and the key that
/// tells them apart cannot be read before the file is found.
pub(crate) fn store_path(dir: &Path, facts: &DeviceFacts) -> PathBuf {
    dir.join(format!(
        "vk-llc-{:08x}-{:08x}-{:016x}.bin",
        facts.vendor_id,
        facts.device_id,
        infr_core::kernel_cache::fnv1a(facts.name.as_bytes())
    ))
}

/// What makes a kept figure stale: another driver version, or another device behind the same ids.
fn store_key(facts: &DeviceFacts) -> Vec<u8> {
    let mut key = facts.driver_version.to_le_bytes().to_vec();
    key.extend_from_slice(facts.name.as_bytes());
    key
}

/// The byte count in a store file's payload, or why it is not one. A zero is not a figure: it
/// reads back as "not known", so a later process would neither use it nor sweep.
fn stored_figure(payload: &[u8]) -> std::result::Result<u64, &'static str> {
    let bytes: [u8; 8] = payload
        .try_into()
        .map_err(|_| "its payload is not a byte count")?;
    match u64::from_le_bytes(bytes) {
        0 => Err("its payload is not a positive figure"),
        bytes => Ok(bytes),
    }
}

/// Remove a store file that cannot be read, warning if the removal fails.
fn discard(path: &Path) {
    if let Err(e) = std::fs::remove_file(path) {
        tracing::warn!(
            "[infr] vulkan: could not remove the damaged {}: {e}",
            path.display()
        );
    }
}

/// The figure kept for this device and driver under `dir`, or `None` when there is none (no
/// file, or another driver behind the same path). A file that cannot be read, or whose payload
/// is not a positive figure, is removed, so a damaged one does not make every later process
/// sweep.
pub(crate) fn load(dir: &Path, facts: &DeviceFacts) -> Option<u64> {
    let path = store_path(dir, facts);
    let data = std::fs::read(&path).ok()?;
    match unseal(&data, STORE_MAGIC, &store_key(facts)) {
        Ok(payload) => match stored_figure(payload) {
            Ok(bytes) => Some(bytes),
            Err(why) => {
                tracing::warn!(
                    "[infr] vulkan: discarding the store {}: {why}",
                    path.display()
                );
                discard(&path);
                None
            }
        },
        Err(Rejected::Key) => None,
        Err(Rejected::Malformed | Rejected::Checksum) => {
            discard(&path);
            None
        }
    }
}

/// Keep `llc_bytes` for this device and driver under `dir`.
pub(crate) fn save(dir: &Path, facts: &DeviceFacts, llc_bytes: u64) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let bytes = seal(STORE_MAGIC, &store_key(facts), &llc_bytes.to_le_bytes())?;
    write_sealed(&store_path(dir, facts), &bytes)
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

/// `device.llc_bytes` and where it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlcFigure {
    /// The figure in bytes, `Some(0)` when it is not known; `None` when a device listing, which
    /// does not open the device, cannot tell: the figure has not been measured yet, or the
    /// tuning does not resolve.
    pub bytes: Option<u64>,
    /// Where it came from, as `infr tune show` words it: the setting or row, or the measurement.
    pub source: String,
}

/// The setting or row that gives `device.llc_bytes` in `report`, if one does: a source other
/// than the default.
fn set_by(report: &TuningReport) -> Option<(u64, String)> {
    let p = report.params.iter().find(|p| p.key == KEY)?;
    if p.is_default() {
        return None;
    }
    let bytes = if p.value.eq_ignore_ascii_case("max") {
        u64::MAX
    } else {
        p.value
            .parse()
            .expect("device.llc_bytes resolves to an integer or \"max\"")
    };
    Some((bytes, p.source.clone()))
}

/// The kept figure for this device under `store`, worded as a source.
fn kept(store: Option<&Path>, facts: &DeviceFacts) -> Option<(u64, String)> {
    let dir = store?;
    let bytes = load(dir, facts)?;
    Some((
        bytes,
        format!(
            "measured by the bandwidth sweep, kept in {}",
            store_path(dir, facts).display()
        ),
    ))
}

/// The order the figure settles in: a setting or row, else the kept measurement, else `measure`.
/// Each later source is consulted only when every earlier one gave nothing.
fn settle(
    set: Option<(u64, String)>,
    kept: impl FnOnce() -> Option<(u64, String)>,
    measure: impl FnOnce() -> (u64, String),
) -> LlcFigure {
    let (bytes, source) = set.or_else(kept).unwrap_or_else(measure);
    LlcFigure {
        bytes: Some(bytes),
        source,
    }
}

/// The infr cache directory the figure is kept in, `None` when the store is off.
pub(crate) fn store_dir(cfg: &Config) -> Option<PathBuf> {
    cfg.kernels
        .vulkan
        .pipeline_cache_disk
        .then(infr_core::kernel_cache::cache_dir)
        .flatten()
}

/// The figure a device listing prints for an unopened device with `facts`: a setting, a row or
/// a kept measurement, else not measured yet. Never measures. `file` is the user's tuning file,
/// read once for the whole listing ([`crate::tuning::resolve::read_tuning_file`]), whose own
/// warnings the listing gives once ([`crate::tuning::resolve::check_file`]) rather than once per
/// device.
pub(crate) fn listed(
    facts: &DeviceFacts,
    cfg: &Config,
    file: &std::result::Result<Option<TuningFile>, String>,
) -> LlcFigure {
    let not_resolved = |e: &str| LlcFigure {
        bytes: None,
        source: format!("not known: the tuning does not resolve ({e})"),
    };
    let report = match file {
        Ok(file) => {
            match crate::tuning::resolve::resolve_with_file_quiet(facts, cfg, file.as_ref()) {
                Ok(r) => r.report,
                Err(e) => return not_resolved(&e),
            }
        }
        Err(e) => return not_resolved(e),
    };
    match set_by(&report).or_else(|| kept(store_dir(cfg).as_deref(), facts)) {
        Some((bytes, source)) => LlcFigure {
            bytes: Some(bytes),
            source,
        },
        None => LlcFigure {
            bytes: None,
            source: "not measured yet (`infr tune show` measures it)".to_string(),
        },
    }
}

impl VulkanBackend {
    /// `device.llc_bytes`, settled on the first call: a setting or row, else the kept
    /// measurement, else a bandwidth sweep run now, kept only when it found a knee over every
    /// size the device's fixed limits allow. Every later call returns the same figure. A sweep
    /// that cannot run, or whose buffer is not in device-local memory, gives 0 (not known) for
    /// this process and keeps nothing, so a later process tries again.
    ///
    /// Call it at a quiet point: after the device opens, or before or between forwards, never
    /// while a forward's segments are in flight. Every segment's GPU time is added to one
    /// backend-wide counter that both the submit splitter's clock and the sweep read as a
    /// difference: a sweep inside a forward's window is charged to that forward, skewing the
    /// splitter's learned throughput, and a forward completing inside the sweep's window is
    /// charged to the sweep, lowering the rate it measures. While it runs (up to about a second,
    /// on an integrated GPU) every other caller blocks here.
    pub fn llc(&self) -> &LlcFigure {
        self.shared.llc.get_or_init(|| {
            let report = &self.shared.tuning_report;
            let store = self.shared.llc_store.as_deref();
            settle(
                set_by(report),
                || kept(store, &report.device),
                || self.measure_llc(store, &report.device),
            )
        })
    }

    /// The tuning report with `device.llc_bytes` settled ([`Self::llc`]), which may run the
    /// sweep: what `infr tune show` prints. Its hash is [`Self::tuning_report`]'s, since a
    /// measured figure is not hashed.
    pub fn tuning_report_measured(&self) -> TuningReport {
        let mut report = self.shared.tuning_report.clone();
        if set_by(&report).is_none() {
            let f = self.llc();
            report.settle(KEY, &f.bytes.unwrap_or(0).to_string(), &f.source);
        }
        report
    }

    /// Sweep, keep the figure in `store`, and word where it came from.
    fn measure_llc(&self, store: Option<&Path>, facts: &DeviceFacts) -> (u64, String) {
        let sweep = match self.sweep_llc() {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("[infr] vulkan: {KEY}: the bandwidth sweep did not run: {e}");
                return (
                    0,
                    format!("not known: the bandwidth sweep did not run ({e})"),
                );
            }
        };
        let bytes = sweep.llc_bytes();
        let kept = match (sweep.to_keep(), store) {
            (Err(why), _) => {
                tracing::warn!(
                    "[infr] vulkan: {KEY}: {why}; {bytes} holds for this process only, and a \
                     later one measures again"
                );
                why.to_string()
            }
            (Ok(keep), Some(d)) => match save(d, facts, keep) {
                Ok(()) => format!("kept in {}", store_path(d, facts).display()),
                Err(e) => format!("not kept: {e}"),
            },
            (Ok(_), None) => "not kept: the disk store is off or unavailable".to_string(),
        };
        let source = format!(
            "measured by the bandwidth sweep: {}, {kept}",
            sweep.describe()
        );
        tracing::info!("[infr] vulkan: {KEY} = {bytes}: {source}");
        (bytes, source)
    }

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
    fn sweep_caps(&self) -> Caps {
        let sh = &self.shared;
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
mod tests {
    use super::*;

    const MIB: f64 = (1u64 << 20) as f64;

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

    fn within_a_step(got: u64, want: f64) -> bool {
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

    fn facts() -> DeviceFacts {
        crate::tuning::tests::fixture("raphael-igpu-amdwin")
    }

    /// A store directory of one test's own, removed with the one file the tests write in it.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("infr-llc-test-{}-{tag}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let file = store_path(&self.0, &facts());
            if file.exists() {
                if let Err(e) = std::fs::remove_file(&file) {
                    eprintln!("note: could not remove {}: {e}", file.display());
                }
            }
            if let Err(e) = std::fs::remove_dir(&self.0) {
                eprintln!("note: could not remove {}: {e}", self.0.display());
            }
        }
    }

    #[test]
    fn store_round_trips_and_is_keyed_by_driver_and_name() {
        let dir = Scratch::new("round-trip");
        let f = facts();
        assert_eq!(load(&dir.0, &f), None);
        save(&dir.0, &f, 2 << 20).unwrap();
        assert_eq!(load(&dir.0, &f), Some(2 << 20));

        let newer = DeviceFacts {
            driver_version: f.driver_version + 1,
            ..f.clone()
        };
        assert_eq!(load(&dir.0, &newer), None);
        let renamed = DeviceFacts {
            name: format!("{} (another)", f.name),
            ..f.clone()
        };
        // Two cards can share PCI ids (0x744c is the RX 7900 XT and XTX): the name is in the
        // path, so they cannot overwrite each other's figure.
        assert_ne!(store_path(&dir.0, &renamed), store_path(&dir.0, &f));
        assert_eq!(load(&dir.0, &renamed), None);
        // Another device id is another file.
        let other = DeviceFacts {
            device_id: f.device_id + 1,
            ..f.clone()
        };
        assert_ne!(store_path(&dir.0, &other), store_path(&dir.0, &f));
    }

    #[test]
    fn a_damaged_store_is_removed() {
        let dir = Scratch::new("damaged");
        let f = facts();
        save(&dir.0, &f, 2 << 20).unwrap();
        let path = store_path(&dir.0, &f);
        let mut data = std::fs::read(&path).unwrap();
        *data.last_mut().unwrap() ^= 1;
        std::fs::write(&path, &data).unwrap();
        assert_eq!(load(&dir.0, &f), None);
        assert!(!path.exists());
    }

    /// A store that is not this producer's file, or whose payload is not a byte count, is
    /// removed like a damaged one: left in place, it would make every later process sweep.
    #[test]
    fn a_store_that_cannot_be_read_is_removed() {
        let dir = Scratch::new("unreadable");
        let f = facts();
        let path = store_path(&dir.0, &f);
        let wrong_length = seal(STORE_MAGIC, &store_key(&f), &7u32.to_le_bytes()).unwrap();
        for data in [b"not a sealed store".to_vec(), wrong_length] {
            std::fs::write(&path, &data).unwrap();
            assert_eq!(load(&dir.0, &f), None);
            assert!(!path.exists(), "an unreadable store was left in place");
        }
    }

    /// A store sealed with a zero payload is not a figure: left in place, every later process
    /// would read `Some(0)` ("not known") and never sweep again.
    #[test]
    fn a_zero_store_is_removed() {
        let dir = Scratch::new("zero");
        let f = facts();
        let path = store_path(&dir.0, &f);
        let zero = seal(STORE_MAGIC, &store_key(&f), &0u64.to_le_bytes()).unwrap();
        std::fs::write(&path, &zero).unwrap();
        assert_eq!(load(&dir.0, &f), None);
        assert!(!path.exists(), "a zero store was left in place");
    }

    #[test]
    fn the_figure_settles_on_a_setting_then_the_kept_file_then_a_sweep() {
        let no_kept = || -> Option<(u64, String)> { panic!("read the kept file past a setting") };
        let no_sweep = || -> (u64, String) { panic!("swept past a setting or a kept file") };
        let row = "device row amd-proprietary-rx7900xtx-llc".to_string();
        assert_eq!(
            settle(Some((96 << 20, row.clone())), no_kept, no_sweep),
            LlcFigure {
                bytes: Some(96 << 20),
                source: row
            }
        );
        assert_eq!(
            settle(None, || Some((5, "kept".to_string())), no_sweep),
            LlcFigure {
                bytes: Some(5),
                source: "kept".to_string()
            }
        );
        let mut swept = false;
        let f = settle(
            None,
            || None,
            || {
                swept = true;
                (7, "swept".to_string())
            },
        );
        assert!(swept);
        assert_eq!(f.bytes, Some(7));
    }

    /// The rows among `rows` that set `device.llc_bytes` and match on a fact `listing_facts`
    /// does not read as an open does (the subgroup range), by id: `infr devices` could list
    /// another figure for them than an open settles.
    fn rows_a_listing_misreads(rows: &[crate::tuning::table::Row]) -> Vec<String> {
        rows.iter()
            .filter(|r| r.params.iter().any(|(k, _)| k == KEY))
            .filter(|r| r.matcher.subgroup_min.is_some() || r.matcher.subgroup_max.is_some())
            .map(|r| r.id.clone())
            .collect()
    }

    #[test]
    fn rows_giving_the_figure_match_only_on_listed_facts() {
        let builtin = crate::tuning::table::builtin();
        assert!(
            builtin
                .iter()
                .any(|r| r.params.iter().any(|(k, _)| k == KEY)),
            "no row gives the figure, so the check below checks nothing"
        );
        assert_eq!(rows_a_listing_misreads(builtin), Vec::<String>::new());
        // The check can fail: a row keyed on the subgroup range is caught.
        let planted = crate::tuning::table::parse(
            r#"
[[row]]
id = "planted"
match = { vendor = "amd", subgroup_min = 32 }
params = { "device.llc_bytes" = 1 }
"#,
            "planted",
        )
        .unwrap();
        assert_eq!(
            rows_a_listing_misreads(&planted),
            vec!["planted".to_string()]
        );
    }

    #[test]
    fn a_listing_never_measures() {
        let mut off = Config::default();
        off.kernels.vulkan.pipeline_cache_disk = false;
        // A row: the published figure.
        let xtx = crate::tuning::tests::fixture("rx7900xtx-amdwin");
        let f = listed(&xtx, &off, &Ok(None));
        assert_eq!(f.bytes, Some(96 << 20));
        assert_eq!(f.source, "device row amd-proprietary-rx7900xtx-llc");
        // No row and nothing kept: not measured yet, and nothing ran to find out.
        let f = listed(&facts(), &off, &Ok(None));
        assert_eq!(f.bytes, None);
        assert!(f.source.contains("infr tune show"), "{}", f.source);
        // A setting.
        let mut set = off.clone();
        set.kernels
            .vulkan
            .tune
            .entries
            .push(infr_core::config::tune::TuneEntry {
                level: infr_core::config::TuneLevel::Env,
                key: KEY.to_string(),
                value: "12345".to_string(),
            });
        assert_eq!(listed(&facts(), &set, &Ok(None)).bytes, Some(12345));
    }

    /// The sweep on a real device, through the lazy path, with every row that gives the figure
    /// bypassed and the store off, so it must measure: run on the device `INFR_DEV` names.
    ///
    ///   INFR_DEV=Vulkan1 cargo test -p infr-vulkan --release --lib llc::tests::llc_sweep -- \
    ///     --ignored --nocapture
    #[test]
    #[ignore = "requires a Vulkan GPU (last-level cache sweep)"]
    fn llc_sweep() {
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.vulkan.pipeline_cache_disk = false;
        // The sweep has to run, so a tuning file row that sets the figure must not decide it.
        cfg.kernels.vulkan.tuning.file = None;
        cfg.kernels.vulkan.tuning.disable = crate::tuning::table::builtin()
            .iter()
            .filter(|r| r.params.iter().any(|(k, _)| k == KEY))
            .map(|r| r.id.clone())
            .collect();
        let Some(be) =
            infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
        else {
            return;
        };
        let d = &be.tuning_report().device;
        println!("device: {} ({}, {:?})", d.name, d.arch, d.driver);
        // Opening settles nothing and sweeps nothing.
        assert!(be.shared.llc.get().is_none(), "the open settled the figure");
        let peak = infr_core::backend::DeviceMemory::activation_peak(&be);
        let f = be.llc();
        println!("{f:?}");
        assert!(
            f.source.starts_with("measured by the bandwidth sweep: ")
                && f.source
                    .ends_with("not kept: the disk store is off or unavailable"),
            "{}",
            f.source
        );
        assert_eq!(be.llc(), f, "a second read settles again");
        assert_eq!(
            infr_core::backend::DeviceMemory::activation_peak(&be),
            peak,
            "the sweep charged the activations"
        );
        let measured = be.tuning_report_measured();
        assert_eq!(measured.hash(), be.tuning_report().hash());

        // One read of the caps for the check below: the sweep reads them itself before it
        // allocates, and `caps.live` moves with load, so a read after the sweep could see another
        // live cap than the one that cut it short.
        let caps = be.sweep_caps();
        let sweep = be.sweep_llc().expect("the sweep runs");
        for p in &sweep.points {
            println!(
                "  {:>12} B  {:>9.2} MiB  {:>8.1} GB/s",
                p.bytes,
                p.bytes as f64 / MIB,
                p.gbs
            );
        }
        println!("{}", sweep.describe());
        println!("{caps:?}, read up to the fixed cap: {}", sweep.full);
        assert_eq!(
            sweep.points.len(),
            sweep_sizes(caps.fixed.min(caps.live)).len()
        );
        assert!(sweep
            .points
            .iter()
            .all(|p| p.gbs.is_finite() && p.gbs > 0.0));
        let k = sweep
            .knee
            .expect("a knee on every device this runs on so far");
        // The knee against the published figure, where a row covers this card (the rows the
        // sweep above bypassed). Every other card's figure is still owed. Only the device rows
        // set the key, one per card and driver, so at most one matches a device today; the pick
        // is resolution's — the later of two equally specific rows wins.
        let published = crate::tuning::table::builtin()
            .iter()
            .filter(|r| r.matcher.matches(d))
            .filter(|r| r.params.iter().any(|(key, _)| key == KEY))
            .max_by_key(|r| (r.matcher.is_device(), r.matcher.fields()))
            .and_then(|r| r.params.iter().find(|(key, _)| key == KEY).map(|(_, v)| v))
            .map(|v| v.parse::<u64>().expect("a byte count"));
        match published {
            Some(want) => assert!(
                within_a_step(k.bytes, want as f64),
                "knee at {} MiB, the published figure is {} MiB",
                k.bytes as f64 / MIB,
                want as f64 / MIB
            ),
            None => println!("no built-in row gives {KEY} on this device: the knee is unchecked"),
        }
    }

    #[test]
    fn set_by_parses_max_and_numeric_values_without_panicking() {
        let facts = DeviceFacts {
            name: "Synthetic GPU".to_string(),
            vendor_id: 0x1002,
            device_id: 0x0001,
            driver: Some("MESA_RADV".to_string()),
            driver_version: 1,
            arch: "Other",
            integrated: false,
            compute_units: 16,
            subgroup_min: 32,
            subgroup_max: 64,
            wave64: false,
            max_shared_memory: 65536,
            matrix_units: false,
            dot_accelerated: false,
        };
        let resolve = |raw: Option<&str>| {
            let mut cfg = Config::default();
            if let Some(val) = raw {
                cfg.kernels
                    .vulkan
                    .tune
                    .entries
                    .push(infr_core::config::TuneEntry {
                        key: KEY.to_string(),
                        value: val.to_string(),
                        level: infr_core::config::TuneLevel::Env,
                    });
            }
            crate::tuning::resolve::resolve_with(&facts, &cfg, &[], None)
                .expect("resolves")
                .report
        };

        assert_eq!(set_by(&resolve(None)), None);
        assert_eq!(
            set_by(&resolve(Some("max"))),
            Some((u64::MAX, format!("env INFR_TUNE ({KEY})")))
        );
        assert_eq!(
            set_by(&resolve(Some("18446744073709551615"))),
            Some((u64::MAX, format!("env INFR_TUNE ({KEY})")))
        );
        assert_eq!(
            set_by(&resolve(Some("0"))),
            Some((0, format!("env INFR_TUNE ({KEY})")))
        );
        assert_eq!(
            set_by(&resolve(Some("33554432"))),
            Some((33_554_432, format!("env INFR_TUNE ({KEY})")))
        );
    }
}
