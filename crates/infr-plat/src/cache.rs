//! The host's data caches: how big each level is and how many logical processors share each
//! instance of it, so a kernel can size its blocking for the cache one of its threads actually
//! gets rather than for the whole chip's.
//!
//! [`Caches::detect`] asks the OS first, then the CPU itself (CPUID, x86 only), then falls back
//! to [`Caches::fallback`]; [`Caches::source`] says which answered. [`Caches::per_thread`] turns
//! the instances into the bytes one of `threads` worker threads can count on at each level.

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

/// The cache bytes one worker thread can count on, at each level (see [`Caches::per_thread`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreadShare {
    /// Its share of a level-1 data cache.
    pub l1d: usize,
    /// Its share of a level-2 cache.
    pub l2: usize,
    /// Its share of a level-3 cache; 0 when there is none.
    pub l3: usize,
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
    pub fn detect() -> &'static Caches {
        static CACHES: std::sync::OnceLock<Caches> = std::sync::OnceLock::new();
        CACHES.get_or_init(|| {
            imp::os()
                .filter(Caches::usable)
                .or_else(|| cpuid().filter(Caches::usable))
                .unwrap_or_else(|| Caches::fallback(available()))
        })
    }

    /// [`FALLBACK_L1D`] and [`FALLBACK_L2`] private to each of `logical` processors, and no L3.
    pub fn fallback(logical: usize) -> Caches {
        let one = |bytes| vec![Instance { bytes, logical: 1 }];
        Caches {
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

    /// The bytes of each level one of `threads` worker threads can count on, when the workers
    /// may run on `allowed` logical processors (the process affinity: [`allowed_logical`]).
    ///
    /// The workers are taken to spread evenly over the allowed processors, one per core before
    /// any core gets a second (what the OS scheduler and `infr_plat::cpu::spread_placement` do),
    /// so an instance shared by `l` of them has `ceil(threads · l / allowed)` workers on it,
    /// at least one and at most `l`. Each gets that fraction of it. With SMT on and both
    /// siblings running workers, a core's L1d and L2 are split two ways; with one worker per
    /// core, not at all.
    ///
    /// A level whose instances differ (a hybrid part's core types) answers with the SMALLEST
    /// per-thread share among them: the workers run on every core type, and blocking that fits
    /// the smallest share fits all of them, where blocking sized for the bigger core overflows
    /// the smaller one's cache.
    pub fn per_thread(&self, threads: usize, allowed: usize) -> ThreadShare {
        let threads = threads.max(1);
        let allowed = allowed.clamp(1, self.logical.max(1));
        let share = |v: &[Instance]| {
            v.iter()
                .map(|i| {
                    let users = (threads * i.logical).div_ceil(allowed).clamp(1, i.logical);
                    i.bytes / users
                })
                .min()
        };
        let smallest = |v: &[Instance]| v.iter().map(|i| i.bytes).min();
        let l2 = share(&self.l2).unwrap_or(FALLBACK_L2);
        ThreadShare {
            l1d: share(&self.l1d).unwrap_or(FALLBACK_L1D),
            l2,
            l3: share(&self.l3).unwrap_or(0),
            llc: smallest(&self.l3)
                .or_else(|| smallest(&self.l2))
                .unwrap_or(l2),
        }
    }
}

/// The logical processors this process may run on: the process affinity on Windows and Linux
/// (`std::thread::available_parallelism` reads `sched_getaffinity` there; on Windows it does
/// not, so the affinity mask is read here), the logical count elsewhere.
pub fn allowed_logical() -> usize {
    crate::cpu::allowed_logical().unwrap_or_else(available)
}

fn available() -> usize {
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
        let i = Instance {
            bytes: r.bytes,
            logical: r.logical,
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
    use super::{sort, Caches, Raw, Source};

    /// An integer `sysctlbyname` value (4 or 8 bytes wide), or `None` when the name is unknown.
    fn int(name: &str) -> Option<u64> {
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

    /// Apple silicon: one representative instance per level and performance level
    /// (`hw.perflevelN.*`: P-cores are 0). Intel Macs: `hw.l{1d,2,3}cachesize` with
    /// `hw.cacheconfig`'s sharing.
    pub(super) fn os() -> Option<Caches> {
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
mod tests {
    use super::*;

    fn inst(bytes: usize, logical: usize) -> Instance {
        Instance { bytes, logical }
    }

    const K: usize = 1 << 10;
    const M: usize = 1 << 20;

    /// A homogeneous part: `cores` cores of `smt` threads, private L1d / L2, and `l3s` L3
    /// instances of `l3` bytes splitting the cores evenly.
    fn part(cores: usize, smt: usize, l1d: usize, l2: usize, l3: usize, l3s: usize) -> Caches {
        let logical = cores * smt;
        Caches {
            l1d: vec![inst(l1d, smt); cores],
            l2: vec![inst(l2, smt); cores],
            l3: vec![inst(l3, logical / l3s); l3s],
            logical,
            source: Source::Os,
        }
    }

    /// SMT on, one worker per core: each keeps its core's L1d and L2 whole; both siblings
    /// running workers halve them. The L3 is divided among the workers on it.
    #[test]
    fn smt_siblings_split_a_core_only_when_both_run_workers() {
        // Zen 5 X3D: 16 cores x 2, 48K L1d, 1M L2, 96M + 32M L3 (one per CCD of 8 cores).
        let mut x3d = part(16, 2, 48 * K, M, 96 * M, 2);
        x3d.l3[1].bytes = 32 * M;
        let one_per_core = x3d.per_thread(16, 32);
        assert_eq!(
            one_per_core,
            ThreadShare {
                l1d: 48 * K,
                l2: M,
                l3: 4 * M, // the smaller CCD's 32M over its 8 workers
                llc: 32 * M,
            }
        );
        let both = x3d.per_thread(32, 32);
        assert_eq!((both.l1d, both.l2, both.l3), (24 * K, 512 * K, 2 * M));
        // SMT off in firmware: 16 logical, the same caches per logical processor.
        let no_smt = part(16, 1, 48 * K, M, 32 * M, 2).per_thread(16, 16);
        assert_eq!((no_smt.l1d, no_smt.l2, no_smt.l3), (48 * K, M, 4 * M));
    }

    /// A many-core part with a small L3 per thread gets a far smaller L3 share than an X3D part
    /// with a big one, at the same L2.
    #[test]
    fn l3_share_follows_cache_per_thread() {
        // 64 cores x 2, 32M L3 per 8-core CCX, all 128 threads working: 2M / 16 workers.
        let server = part(64, 2, 48 * K, M, 32 * M, 8).per_thread(128, 128);
        assert_eq!(server.l3, 2 * M);
        assert_eq!(server.l2, 512 * K);
        let x3d = part(8, 2, 48 * K, M, 96 * M, 1).per_thread(8, 16);
        assert_eq!(x3d.l3, 12 * M);
        assert!(x3d.l3 >= 6 * server.l3);
    }

    /// A hybrid part answers with the smaller core type's share at each level.
    #[test]
    fn hybrid_parts_size_for_the_smaller_share() {
        // 8 P-cores x 2 (48K L1d, 2M L2 each) and 16 E-cores (32K L1d each, 4M L2 per four),
        // one 36M L3 over all 32 logical processors.
        let mut c = Caches {
            l1d: vec![inst(48 * K, 2); 8],
            l2: vec![inst(2 * M, 2); 8],
            l3: vec![inst(36 * M, 32)],
            logical: 32,
            source: Source::Os,
        };
        c.l1d.extend(vec![inst(32 * K, 1); 16]);
        c.l2.extend(vec![inst(4 * M, 4); 4]);
        let all = c.per_thread(32, 32);
        // P: 2M over its two siblings; E: 4M over four cores — 1M either way. L1d: the E-core.
        assert_eq!((all.l1d, all.l2), (24 * K, M));
        let eight = c.per_thread(8, 32);
        // 8 workers on 32: one per P-core (2M), one per E cluster (4M); the smaller wins.
        assert_eq!((eight.l1d, eight.l2, eight.l3), (32 * K, 2 * M, 36 * M / 8));
        // Apple M-series: 128K L1d per P-core, 16M L2 per 4-core P cluster; 64K L1d, 4M L2 per
        // 4-core E cluster; no L3, so the L2 is the last level.
        let apple = Caches {
            l1d: vec![inst(128 * K, 1), inst(64 * K, 1)],
            l2: vec![inst(16 * M, 4), inst(4 * M, 4)],
            l3: Vec::new(),
            logical: 8,
            source: Source::Os,
        };
        let a = apple.per_thread(8, 8);
        assert_eq!(
            a,
            ThreadShare {
                l1d: 64 * K,
                l2: M,
                l3: 0,
                llc: 4 * M
            }
        );
    }

    /// A narrower affinity puts more workers on each shared instance; more workers than
    /// processors never pushes an instance past the processors it has.
    #[test]
    fn affinity_and_oversubscription_bound_the_sharing() {
        let c = part(16, 2, 48 * K, M, 32 * M, 2);
        // 16 workers held to 16 of the 32 processors: both siblings of eight cores.
        assert_eq!(c.per_thread(16, 16).l2, 512 * K);
        assert_eq!(c.per_thread(64, 32).l2, 512 * K);
    }

    /// The fallback is the documented sizes, private, with no L3; its last level is the L2.
    #[test]
    fn fallback_is_the_documented_default() {
        let f = Caches::fallback(4);
        assert_eq!(f.source, Source::Fallback);
        assert_eq!(
            f.per_thread(4, 4),
            ThreadShare {
                l1d: FALLBACK_L1D,
                l2: FALLBACK_L2,
                l3: 0,
                llc: FALLBACK_L2,
            }
        );
        assert!(f.usable());
    }

    fn record(level: u8, kind: u32, size: u32, masks: &[(u64, u16)], groups_field: u16) -> Vec<u8> {
        let len = 40 + 16 * masks.len().max(1);
        let mut r = vec![0u8; len];
        r[0..4].copy_from_slice(&2u32.to_ne_bytes());
        r[4..8].copy_from_slice(&(len as u32).to_ne_bytes());
        r[8] = level;
        r[12..16].copy_from_slice(&size.to_ne_bytes());
        r[16..20].copy_from_slice(&kind.to_ne_bytes());
        r[38..40].copy_from_slice(&groups_field.to_ne_bytes());
        for (i, (m, g)) in masks.iter().enumerate() {
            r[40 + 16 * i..48 + 16 * i].copy_from_slice(&m.to_ne_bytes());
            r[48 + 16 * i..50 + 16 * i].copy_from_slice(&g.to_ne_bytes());
        }
        r
    }

    /// The Windows records: data and unified caches kept, instruction caches dropped, sharing
    /// counted across every group mask, and a Windows 10 record (`GroupCount` 0) read as one.
    #[test]
    fn windows_cache_records_parse() {
        let mut buf = Vec::new();
        for core in 0..2u64 {
            let sibs = 0b11 << (2 * core);
            buf.extend(record(1, 2, 48 << 10, &[(sibs, 0)], 1));
            buf.extend(record(1, 1, 32 << 10, &[(sibs, 0)], 1)); // L1i: dropped
            buf.extend(record(2, 0, 1 << 20, &[(sibs, 0)], 0)); // Windows 10 shape
        }
        buf.extend(record(3, 0, 32 << 20, &[(0b1111, 0), (0b1, 1)], 2));
        let c = parse_cache_records(&buf).expect("parses");
        assert_eq!(c.l1d, vec![inst(48 * K, 2); 2]);
        assert_eq!(c.l2, vec![inst(M, 2); 2]);
        assert_eq!(c.l3, vec![inst(32 * M, 5)]);
        assert_eq!(c.logical, 4);
        // A record claiming more bytes than the buffer has is refused, not read past.
        let mut short = record(1, 2, 1, &[(1, 0)], 1);
        short[4..8].copy_from_slice(&999u32.to_ne_bytes());
        assert_eq!(parse_cache_records(&short), None);
    }

    #[test]
    fn linux_lists_and_sizes_parse() {
        assert_eq!(cpu_list_len("0-3,8,10-11\n"), Some(7));
        assert_eq!(cpu_list_len("5"), Some(1));
        assert_eq!(cpu_list_len(""), None);
        assert_eq!(cpu_list_len("3-1"), None);
        assert_eq!(sysfs_size("48K\n"), Some(48 * K));
        assert_eq!(sysfs_size("96M"), Some(96 * M));
        assert_eq!(sysfs_size("512"), Some(512));
        assert_eq!(sysfs_size("x"), None);
    }

    /// The sysfs walk over a fixture tree: two SMT cores, each instance counted once however
    /// many CPUs list it, the instruction cache skipped, non-CPU entries ignored.
    #[test]
    fn linux_sysfs_tree_reads_each_instance_once() {
        let dir = tempfile::tempdir().unwrap();
        let put = |cpu: usize, idx: usize, level: u8, kind: &str, size: &str, shared: &str| {
            let p = dir.path().join(format!("cpu{cpu}/cache/index{idx}"));
            std::fs::create_dir_all(&p).unwrap();
            for (f, v) in [
                ("level", level.to_string()),
                ("type", kind.to_owned()),
                ("size", size.to_owned()),
                ("shared_cpu_list", shared.to_owned()),
            ] {
                std::fs::write(p.join(f), format!("{v}\n")).unwrap();
            }
        };
        for cpu in 0..4 {
            // Core 0 is cpus 0 and 2, core 1 cpus 1 and 3.
            let sibs = if cpu % 2 == 0 { "0,2" } else { "1,3" };
            put(cpu, 0, 1, "Data", "48K", sibs);
            put(cpu, 1, 1, "Instruction", "32K", sibs);
            put(cpu, 2, 2, "Unified", "1024K", sibs);
            put(cpu, 3, 3, "Unified", "32768K", "0-3");
        }
        std::fs::create_dir_all(dir.path().join("cpufreq")).unwrap();
        std::fs::create_dir_all(dir.path().join("cpu9")).unwrap(); // no cache dir: offline
        let c = sysfs(dir.path()).expect("reads the tree");
        assert_eq!(c.l1d, vec![inst(48 * K, 2); 2]);
        assert_eq!(c.l2, vec![inst(M, 2); 2]);
        assert_eq!(c.l3, vec![inst(32 * M, 4)]);
        assert_eq!(c.logical, 4);
        assert_eq!(sysfs(&dir.path().join("missing")), None);
    }

    /// CPUID subleaves decode to the size the fields multiply out to; known values from a
    /// Zen 4/5 L1d (48K, 12-way, 64-byte lines, 64 sets, shared by 2) and L3 (32M, 16-way,
    /// 32768 sets, shared by 16).
    #[test]
    fn cpuid_cache_leaf_decodes() {
        let enc = |kind: u32, level: u32, share: u32, ways: u32, line: u32, sets: u32| {
            (
                kind | (level << 5) | ((share - 1) << 14),
                (line - 1) | ((ways - 1) << 22),
                sets - 1,
            )
        };
        let (a, b, c) = enc(1, 1, 2, 12, 64, 64);
        assert_eq!(
            decode_cpuid_cache(a, b, c),
            Some(Raw {
                level: 1,
                bytes: 48 * K,
                logical: 2
            })
        );
        let (a, b, c) = enc(3, 3, 16, 16, 64, 32768);
        assert_eq!(decode_cpuid_cache(a, b, c).map(|r| r.bytes), Some(32 * M));
        let (a, b, c) = enc(2, 1, 2, 8, 64, 64); // instruction: level 0, dropped by `sort`
        assert_eq!(decode_cpuid_cache(a, b, c).map(|r| r.level), Some(0));
        assert_eq!(decode_cpuid_cache(0, 0, 0), None);
    }

    /// This host's detection answers from the OS (Windows and Linux always report caches), and
    /// on x86 CPUID agrees with it on the L1d and L2 sizes where every core has the same ones
    /// (CPUID describes only the core it runs on).
    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn this_host_reports_its_caches() {
        let c = Caches::detect();
        assert_eq!(c.source, Source::Os, "{c:?}");
        assert!(c.usable(), "{c:?}");
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(id) = cpuid() {
            let one_size = |v: &[Instance]| v.iter().all(|i| i.bytes == v[0].bytes);
            if one_size(&c.l1d) && one_size(&c.l2) {
                assert_eq!(
                    id.l1d[0].bytes, c.l1d[0].bytes,
                    "L1d: cpuid {id:?} vs os {c:?}"
                );
                assert_eq!(
                    id.l2[0].bytes, c.l2[0].bytes,
                    "L2: cpuid {id:?} vs os {c:?}"
                );
            }
        }
    }
}
