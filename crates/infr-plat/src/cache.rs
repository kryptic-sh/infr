//! The host's data caches: how big each level is and how many logical processors share each
//! instance of it, so a kernel can size its blocking for the cache one of its threads actually
//! gets rather than for the whole chip's.
//!
//! [`Caches::detect`] asks the OS first, then the CPU itself (CPUID, x86 only), then falls back
//! to [`Caches::fallback`]; [`Caches::source`] says which answered. [`Caches::share`] turns
//! a level's instances into the bytes one of `threads` worker threads can count on there, and
//! [`Caches::per_thread`] gathers what a kernel's blocking reads (the L2 share and the
//! last-level instance).

mod cpuid;
#[cfg(any(target_os = "linux", target_os = "android", test))]
mod linux;
#[cfg(any(target_os = "macos", test))]
mod macos;
#[cfg(any(windows, test))]
mod win32;

use cpuid::cpuid;
#[cfg(test)]
use cpuid::decode_cpuid_cache;
#[cfg(any(target_os = "linux", target_os = "android"))]
use linux as imp;
#[cfg(test)]
use linux::{cpu_list_len, sysfs, sysfs_size};
#[cfg(target_os = "macos")]
use macos as imp;
#[cfg(test)]
use macos::sysctl;
#[cfg(windows)]
use win32 as imp;
#[cfg(test)]
use win32::parse_cache_records;

/// Where a [`Caches`] came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The operating system's own topology report.
    Os,
    /// The CPU's deterministic cache parameters (CPUID leaf 4 or `0x8000001D`), when the OS
    /// reported nothing usable.
    Cpuid,
    /// Neither answered: [`Caches::fallback`]'s sizes.
    Fallback,
}

/// One cache instance (or one representative of a set of identical ones).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instance {
    /// Its size.
    pub bytes: usize,
    /// How many logical processors share it: the SMT siblings of a core for a private L1/L2, a
    /// whole CCX, cluster or die for a shared one.
    pub logical: usize,
}

/// The data (or unified) caches at each level. Hybrid parts list an instance per core type, so
/// each level can hold instances of different sizes and sharing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Caches {
    /// The level-1 data caches.
    pub l1d: Vec<Instance>,
    /// The level-2 caches.
    pub l2: Vec<Instance>,
    /// The level-3 caches; empty where the part has none the OS reports (Apple silicon).
    pub l3: Vec<Instance>,
    /// The logical processors the instances cover.
    pub logical: usize,
    /// Who answered.
    pub source: Source,
}

/// A cache level, for [`Caches::share`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// The level-1 data caches.
    L1d,
    /// The level-2 caches.
    L2,
    /// The level-3 caches.
    L3,
}

/// What a kernel sizes its blocking from (see [`Caches::per_thread`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreadShare {
    /// One worker thread's share of a level-2 cache.
    pub l2: usize,
    /// The smallest whole instance of the last level (L3, or L2 where there is no L3): the
    /// cache the threads on it share, so data every one of them reads is held there once.
    pub llc: usize,
}

/// [`Caches::fallback`]'s level-1 data cache per logical processor. A guess, not a measurement:
/// smaller than most cores have, so blocking sized from it under-uses a bigger cache rather
/// than overflowing a smaller one.
pub const FALLBACK_L1D: usize = 32 << 10;

/// [`Caches::fallback`]'s level-2 cache per logical processor; as [`FALLBACK_L1D`].
pub const FALLBACK_L2: usize = 256 << 10;

impl Caches {
    /// This host's caches, read once per process: the OS's report, else CPUID on x86, else
    /// [`Self::fallback`]. An answer without both an L1d and an L2 counts as no answer.
    pub fn detect() -> &'static Self {
        static CACHES: std::sync::OnceLock<Caches> = std::sync::OnceLock::new();
        CACHES.get_or_init(|| {
            imp::os()
                .filter(Self::usable)
                .or_else(|| cpuid().filter(Self::usable))
                .unwrap_or_else(|| Self::fallback(available()))
        })
    }

    /// [`FALLBACK_L1D`] and [`FALLBACK_L2`] private to each of `logical` processors, and no L3.
    pub fn fallback(logical: usize) -> Self {
        let one = |bytes| vec![Instance { bytes, logical: 1 }];
        Self {
            l1d: one(FALLBACK_L1D),
            l2: one(FALLBACK_L2),
            l3: Vec::new(),
            logical: logical.max(1),
            source: Source::Fallback,
        }
    }

    fn usable(&self) -> bool {
        let ok = |v: &[Instance]| !v.is_empty() && v.iter().all(|i| i.bytes > 0 && i.logical > 0);
        ok(&self.l1d) && ok(&self.l2) && self.l3.iter().all(|i| i.bytes > 0 && i.logical > 0)
    }

    /// The bytes of `level` one of `threads` worker threads can count on, when the workers may
    /// run on `allowed` logical processors (the process affinity:
    /// [`crate::cpu::allowed_logical`]), or `None` when the part has no such level.
    ///
    /// The workers are taken to spread evenly over the allowed processors, one per core before
    /// any core gets a second (what the OS scheduler and `infr_plat::cpu::spread_placement` do),
    /// so an instance shared by `l` of them has `ceil(threads · l / allowed)` workers on it,
    /// at least one and at most `l` or `threads`, whichever is fewer (an instance wider than
    /// the affinity has no more users than the workers there are). Each gets that fraction of
    /// it. With SMT on and both siblings running workers, a core's L1d and L2 are split two
    /// ways; with one worker per core, not at all.
    ///
    /// A level whose instances differ (a hybrid part's core types) answers with the SMALLEST
    /// per-thread share among them: the workers run on every core type, and blocking that fits
    /// the smallest share fits all of them, where blocking sized for the bigger core overflows
    /// the smaller one's cache.
    pub fn share(&self, level: Level, threads: usize, allowed: usize) -> Option<usize> {
        let threads = threads.max(1);
        let allowed = allowed.clamp(1, self.logical.max(1));
        let instances = match level {
            Level::L1d => &self.l1d,
            Level::L2 => &self.l2,
            Level::L3 => &self.l3,
        };
        instances
            .iter()
            .map(|i| {
                let users = threads
                    .saturating_mul(i.logical)
                    .div_ceil(allowed)
                    .clamp(1, i.logical.max(1))
                    .min(threads);
                i.bytes / users
            })
            .min()
    }

    /// One of `threads` workers' [`Self::share`] of the L2 (else [`FALLBACK_L2`]), and the
    /// smallest whole last-level instance, on `allowed` logical processors.
    pub fn per_thread(&self, threads: usize, allowed: usize) -> ThreadShare {
        let smallest = |v: &[Instance]| v.iter().map(|i| i.bytes).min();
        let l2 = self
            .share(Level::L2, threads, allowed)
            .unwrap_or(FALLBACK_L2);
        ThreadShare {
            l2,
            llc: smallest(&self.l3)
                .or_else(|| smallest(&self.l2))
                .unwrap_or(l2),
        }
    }
}

pub(crate) fn available() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// A data or unified cache as the OS or CPUID reports it, before it is sorted into [`Caches`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Raw {
    level: u8,
    bytes: usize,
    logical: usize,
}

fn sort(raws: impl IntoIterator<Item = Raw>, logical: usize, source: Source) -> Caches {
    let mut c = Caches {
        l1d: Vec::new(),
        l2: Vec::new(),
        l3: Vec::new(),
        logical: logical.max(1),
        source,
    };
    for r in raws {
        // No instance is shared by more processors than there are: a VM guest can report the
        // host's cluster, wider than itself, and `Caches::share` counts users from this.
        let i = Instance {
            bytes: r.bytes,
            logical: r.logical.min(c.logical),
        };
        match r.level {
            1 => c.l1d.push(i),
            2 => c.l2.push(i),
            3 => c.l3.push(i),
            _ => {} // an L4 (eDRAM) is never what a thread's blocking should fill
        }
    }
    c
}

/// No OS cache report here: [`Caches::detect`] tries CPUID, then the fallback.
#[cfg(not(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "macos"
)))]
mod imp {
    pub(super) fn os() -> Option<super::Caches> {
        None
    }
}

#[cfg(test)]
#[path = "cache/cache_tests.rs"]
mod tests;
