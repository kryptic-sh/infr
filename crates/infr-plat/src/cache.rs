//! The host's data caches: how big each level is and how many logical processors share each
//! instance of it, so a kernel can size its blocking for the cache one of its threads actually
//! gets rather than for the whole chip's.
//!
//! [`Caches::detect`] asks the OS first, then the CPU itself (CPUID, x86 only), then falls back
//! to [`Caches::fallback`]; [`Caches::source`] says which answered. [`Caches::share`] turns
//! a level's instances into the bytes one of `threads` worker threads can count on there, and
//! [`Caches::per_thread`] gathers what a kernel's blocking reads (the L2 share and the
//! last-level instance).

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

/// Parse the `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` records `GetLogicalProcessorInformationEx`
/// returns for `RelationCache`, or `None` if the buffer does not parse. Each record is
/// `Relationship` (`u32`, 2 for a cache), `Size` (`u32`, the whole record), then a
/// `CACHE_RELATIONSHIP`: `Level` (`u8`) at 8, `CacheSize` (`u32`) at 12, `Type` (`u32`: 0
/// unified, 1 instruction, 2 data, 3 trace) at 16, `GroupCount` (`u16`) at 38 and that many
/// 16-byte `GROUP_AFFINITY`s (`Mask` a `u64`, `Group` a `u16`) from 40. A `GroupCount` of 0 is
/// a Windows 10 record, which has exactly one mask. The logical count is the processors the
/// level-1 data caches cover.
///
/// This is the 64-bit layout (`KAFFINITY` is 8 bytes); a 32-bit Windows build does not call it
/// and goes on to CPUID (`imp::os`).
#[cfg(any(windows, test))]
fn parse_cache_records(buf: &[u8]) -> Option<Caches> {
    const MASKS: usize = 40;
    const AFFINITY: usize = 16;
    let (mut at, mut raws, mut covered) = (0usize, Vec::new(), 0usize);
    while at < buf.len() {
        let word = |o: usize| -> Option<u32> {
            Some(u32::from_ne_bytes(
                buf.get(at + o..at + o + 4)?.try_into().ok()?,
            ))
        };
        let (rel, size) = (word(0)?, word(4)? as usize);
        if size < MASKS + AFFINITY || at + size > buf.len() {
            return None;
        }
        let r = &buf[at..at + size];
        if rel == 2 && matches!(word(16)?, 0 | 2) {
            let groups = (u16::from_ne_bytes([r[38], r[39]]) as usize).max(1);
            if MASKS + groups * AFFINITY > size {
                return None;
            }
            let logical: usize = (0..groups)
                .map(|g| {
                    let m = &r[MASKS + g * AFFINITY..MASKS + g * AFFINITY + 8];
                    u64::from_ne_bytes(m.try_into().expect("8 bytes")).count_ones() as usize
                })
                .sum();
            if r[8] == 1 {
                covered += logical;
            }
            raws.push(Raw {
                level: r[8],
                bytes: word(12)? as usize,
                logical,
            });
        }
        at += size;
    }
    (!raws.is_empty()).then(|| sort(raws, covered, Source::Os))
}

/// The number of processors in a Linux CPU list (`0-3,8,10-11`), or `None` if it does not parse.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn cpu_list_len(s: &str) -> Option<usize> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    s.split(',')
        .map(|part| match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (usize, usize) = (a.parse().ok()?, b.parse().ok()?);
                (b >= a).then(|| b - a + 1)
            }
            None => part.parse::<usize>().ok().map(|_| 1),
        })
        .sum()
}

/// A Linux sysfs cache size (`48K`, `1024K`, `96M`) in bytes.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn sysfs_size(s: &str) -> Option<usize> {
    let s = s.trim();
    let (num, mul) = match s.as_bytes().last()? {
        b'K' => (&s[..s.len() - 1], 1usize << 10),
        b'M' => (&s[..s.len() - 1], 1 << 20),
        b'G' => (&s[..s.len() - 1], 1 << 30),
        _ => (s, 1),
    };
    num.parse::<usize>().ok()?.checked_mul(mul)
}

/// The caches under a sysfs CPU directory (`/sys/devices/system/cpu`): every
/// `cpuN/cache/indexM/{level,type,size,shared_cpu_list}`, each instance counted once (an
/// instance is its level and its `shared_cpu_list`). `None` when no CPU there has a cache
/// directory.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn sysfs(root: &std::path::Path) -> Option<Caches> {
    let numbered = |name: &str, prefix: &str| {
        name.strip_prefix(prefix)
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    };
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok();
    let mut seen: Vec<(u8, String)> = Vec::new();
    let (mut raws, mut cpus) = (Vec::new(), 0usize);
    for cpu in std::fs::read_dir(root).ok()?.flatten() {
        if !numbered(&cpu.file_name().to_string_lossy(), "cpu") {
            continue;
        }
        let Ok(indices) = std::fs::read_dir(cpu.path().join("cache")) else {
            continue;
        };
        cpus += 1;
        for index in indices.flatten() {
            if !numbered(&index.file_name().to_string_lossy(), "index") {
                continue;
            }
            let p = index.path();
            let Some(kind) = read(p.join("type")) else {
                continue;
            };
            if !matches!(kind.trim(), "Data" | "Unified") {
                continue;
            }
            let (Some(level), Some(size), Some(shared)) = (
                read(p.join("level")).and_then(|s| s.trim().parse::<u8>().ok()),
                read(p.join("size")).and_then(|s| sysfs_size(&s)),
                read(p.join("shared_cpu_list")),
            ) else {
                continue;
            };
            let key = (level, shared.trim().to_owned());
            if seen.contains(&key) {
                continue;
            }
            let Some(logical) = cpu_list_len(&shared) else {
                continue;
            };
            seen.push(key);
            raws.push(Raw {
                level,
                bytes: size,
                logical,
            });
        }
    }
    (!raws.is_empty()).then(|| sort(raws, cpus, Source::Os))
}

/// The caches macOS reports through `sysctlbyname`, read with `int` (an integer value by name,
/// `None` when the name is unknown) and `cacheconfig` (`hw.cacheconfig`'s first four entries:
/// the logical processors sharing each level, `[1]` = L1, `[2]` = L2, ...). Apple silicon: one
/// representative instance per level and performance level (`hw.perflevelN.*`: P-cores are 0).
/// Where no performance level reports a cache (Intel Macs): `hw.l{1d,2,3}cachesize` with
/// `hw.cacheconfig`'s sharing.
#[cfg(any(target_os = "macos", test))]
fn sysctl(
    int: impl Fn(&str) -> Option<u64>,
    cacheconfig: impl FnOnce() -> Option<[u64; 4]>,
) -> Option<Caches> {
    let logical = int("hw.logicalcpu")? as usize;
    let mut raws = Vec::new();
    let levels = int("hw.nperflevels").unwrap_or(0);
    for p in 0..levels {
        let key = |k: &str| int(&format!("hw.perflevel{p}.{k}")).map(|v| v as usize);
        if let Some(b) = key("l1dcachesize") {
            raws.push(Raw {
                level: 1,
                bytes: b,
                logical: 1,
            });
        }
        if let (Some(b), Some(n)) = (key("l2cachesize"), key("cpusperl2")) {
            raws.push(Raw {
                level: 2,
                bytes: b,
                logical: n,
            });
        }
        if let (Some(b), Some(n)) = (key("l3cachesize"), key("cpusperl3")) {
            raws.push(Raw {
                level: 3,
                bytes: b,
                logical: n,
            });
        }
    }
    if raws.is_empty() {
        let share = cacheconfig()?;
        for (level, name) in [
            (1u8, "hw.l1dcachesize"),
            (2, "hw.l2cachesize"),
            (3, "hw.l3cachesize"),
        ] {
            if let Some(b) = int(name).filter(|&b| b > 0) {
                raws.push(Raw {
                    level,
                    bytes: b as usize,
                    logical: (share[level as usize] as usize).max(1),
                });
            }
        }
    }
    (!raws.is_empty()).then(|| sort(raws, logical, Source::Os))
}

/// One CPUID deterministic-cache-parameters subleaf (leaf 4 on Intel, `0x8000001D` on AMD, same
/// layout) as `(level, bytes, logical processors sharing it)`, or `None` for the terminating
/// null subleaf. Instruction caches come back as level 0, which [`sort`] drops. The sharing
/// field is the most logical-processor ids the cache's sharing can address, an upper bound on
/// the processors that really share it, so a share computed from it errs small.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
fn decode_cpuid_cache(eax: u32, ebx: u32, ecx: u32) -> Option<Raw> {
    let kind = eax & 0x1F;
    if kind == 0 {
        return None;
    }
    let level = if matches!(kind, 1 | 3) {
        ((eax >> 5) & 0x7) as u8
    } else {
        0 // instruction
    };
    let ways = ((ebx >> 22) & 0x3FF) as usize + 1;
    let parts = ((ebx >> 12) & 0x3FF) as usize + 1;
    let line = (ebx & 0xFFF) as usize + 1;
    let sets = ecx as usize + 1;
    Some(Raw {
        level,
        bytes: ways * parts * line * sets,
        logical: ((eax >> 14) & 0xFFF) as usize + 1,
    })
}

/// The caches CPUID describes, one representative instance per level (CPUID describes the core
/// it runs on, so a hybrid part's other core type is not seen), or `None` when it has no
/// deterministic cache leaf.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn cpuid() -> Option<Caches> {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{__cpuid, __cpuid_count};
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    // AMD's leaf (topology extensions, `0x80000001` ECX bit 22) first: AMD parts answer leaf 4
    // with zeros.
    let ext_max = __cpuid(0x8000_0000).eax;
    let topoext = ext_max >= 0x8000_001D && __cpuid(0x8000_0001).ecx & (1 << 22) != 0;
    let leaf = if topoext {
        0x8000_001D
    } else if __cpuid(0).eax >= 4 {
        4
    } else {
        return None;
    };
    let raws: Vec<Raw> = (0..16)
        .map_while(|sub| {
            let r = __cpuid_count(leaf, sub);
            decode_cpuid_cache(r.eax, r.ebx, r.ecx)
        })
        .collect();
    (!raws.is_empty()).then(|| sort(raws, available(), Source::Cpuid))
}

/// No CPUID off x86: [`Caches::detect`] goes from the OS straight to the fallback.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn cpuid() -> Option<Caches> {
    None
}

#[cfg(windows)]
mod imp {
    use super::{parse_cache_records, Caches};
    use windows::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationCache,
    };

    pub(super) fn os() -> Option<Caches> {
        if cfg!(not(target_pointer_width = "64")) {
            return None; // `parse_cache_records` reads the 64-bit record layout
        }
        let mut len = 0u32;
        // SAFETY: a size query — no buffer; the call writes the length needed to `len` and fails
        // with ERROR_INSUFFICIENT_BUFFER by design.
        let _ = unsafe { GetLogicalProcessorInformationEx(RelationCache, None, &mut len) };
        if len == 0 {
            return None;
        }
        // `u64` words: the records hold `u64` masks, so the buffer carries their alignment.
        let mut words = vec![0u64; (len as usize).div_ceil(8)];
        // SAFETY: `words` is a live, 8-aligned buffer of at least `len` bytes, and the call is
        // told exactly that; it writes at most `len` bytes and reports what it wrote.
        unsafe {
            GetLogicalProcessorInformationEx(
                RelationCache,
                Some(words.as_mut_ptr().cast()),
                &mut len,
            )
        }
        .ok()?;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        parse_cache_records(&bytes[..len as usize])
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod imp {
    use super::Caches;

    pub(super) fn os() -> Option<Caches> {
        super::sysfs(std::path::Path::new("/sys/devices/system/cpu"))
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::Caches;

    /// An integer `sysctlbyname` value (4 or 8 bytes wide), or `None` when the name is unknown.
    pub(super) fn int(name: &str) -> Option<u64> {
        let c = std::ffi::CString::new(name).ok()?;
        let mut v = [0u8; 8];
        let mut len = v.len();
        // SAFETY: `c` is NUL-terminated; `v` is a live buffer of `len` bytes, which the call
        // fills and shrinks `len` to; no new value is written.
        let rc = unsafe {
            libc::sysctlbyname(
                c.as_ptr(),
                v.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        match (rc, len) {
            (0, 4) => Some(u32::from_ne_bytes(v[..4].try_into().ok()?) as u64),
            (0, 8) => Some(u64::from_ne_bytes(v)),
            _ => None,
        }
    }

    /// `hw.cacheconfig`: logical processors sharing each level (`[1]` = L1, `[2]` = L2, ...).
    fn cacheconfig() -> Option<[u64; 4]> {
        let c = std::ffi::CString::new("hw.cacheconfig").ok()?;
        let mut v = [0u64; 10];
        let mut len = std::mem::size_of_val(&v);
        // SAFETY: as in `int`, for a `u64` array.
        let rc = unsafe {
            libc::sysctlbyname(
                c.as_ptr(),
                v.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0 && len >= 32).then(|| [v[0], v[1], v[2], v[3]])
    }

    /// [`super::sysctl`] over this host's live values.
    pub(super) fn os() -> Option<Caches> {
        super::sysctl(int, cacheconfig)
    }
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
