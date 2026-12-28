use super::*;

fn inst(bytes: usize, logical: usize) -> Instance {
    Instance { bytes, logical }
}

const K: usize = 1 << 10;
const M: usize = 1 << 20;

/// `(L1d, L2, L3)` shares for `threads` workers on `allowed` processors (L3 0 when none).
fn levels(c: &Caches, threads: usize, allowed: usize) -> (usize, usize, usize) {
    let at = |l| c.share(l, threads, allowed).unwrap_or(0);
    (at(Level::L1d), at(Level::L2), at(Level::L3))
}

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
    // The smaller CCD's 32M over its 8 workers is the L3 share.
    assert_eq!(levels(&x3d, 16, 32), (48 * K, M, 4 * M));
    assert_eq!(x3d.per_thread(16, 32), ThreadShare { l2: M, llc: 32 * M });
    assert_eq!(levels(&x3d, 32, 32), (24 * K, 512 * K, 2 * M));
    // SMT off in firmware: 16 logical, the same caches per logical processor.
    let no_smt = part(16, 1, 48 * K, M, 32 * M, 2);
    assert_eq!(levels(&no_smt, 16, 16), (48 * K, M, 4 * M));
}

/// A many-core part with a small L3 per thread gets a far smaller L3 share than an X3D part
/// with a big one, at the same L2.
#[test]
fn l3_share_follows_cache_per_thread() {
    // 64 cores x 2, 32M L3 per 8-core CCX, all 128 threads working: 2M / 16 workers.
    let (_, l2, server_l3) = levels(&part(64, 2, 48 * K, M, 32 * M, 8), 128, 128);
    assert_eq!((l2, server_l3), (512 * K, 2 * M));
    let (_, _, x3d_l3) = levels(&part(8, 2, 48 * K, M, 96 * M, 1), 8, 16);
    assert_eq!(x3d_l3, 12 * M);
    assert!(x3d_l3 >= 6 * server_l3);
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
    // P: 2M over its two siblings; E: 4M over four cores — 1M either way. L1d: the P-core's
    // 48K over its two siblings.
    assert_eq!(levels(&c, 32, 32), (24 * K, M, 36 * M / 32));
    // 8 workers on 32: one per P-core (2M), one per E cluster (4M); the smaller wins.
    assert_eq!(levels(&c, 8, 32), (32 * K, 2 * M, 36 * M / 8));
    // Apple M-series: 128K L1d per P-core, 16M L2 per 4-core P cluster; 64K L1d, 4M L2 per
    // 4-core E cluster; no L3, so the L2 is the last level.
    let apple = Caches {
        l1d: vec![inst(128 * K, 1), inst(64 * K, 1)],
        l2: vec![inst(16 * M, 4), inst(4 * M, 4)],
        l3: Vec::new(),
        logical: 8,
        source: Source::Os,
    };
    assert_eq!(apple.share(Level::L1d, 8, 8), Some(64 * K));
    assert_eq!(apple.share(Level::L3, 8, 8), None);
    assert_eq!(apple.per_thread(8, 8), ThreadShare { l2: M, llc: 4 * M });
}

/// A narrower affinity puts more workers on each shared instance; more workers than
/// processors never pushes an instance past the processors it has.
#[test]
fn affinity_and_oversubscription_bound_the_sharing() {
    let c = part(16, 2, 48 * K, M, 32 * M, 2);
    // 16 workers held to 16 of the 32 processors: both siblings of eight cores.
    assert_eq!(c.per_thread(16, 16).l2, 512 * K);
    assert_eq!(c.per_thread(64, 32).l2, 512 * K);
    assert_eq!(c.share(Level::L2, usize::MAX, 32), Some(512 * K));
}

/// The fallback is the documented sizes, private, with no L3; its last level is the L2.
#[test]
fn fallback_is_the_documented_default() {
    let f = Caches::fallback(4);
    assert_eq!(f.source, Source::Fallback);
    assert_eq!(
        f.per_thread(4, 4),
        ThreadShare {
            l2: FALLBACK_L2,
            llc: FALLBACK_L2,
        }
    );
    assert_eq!(f.share(Level::L1d, 4, 4), Some(FALLBACK_L1D));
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
    // Two processors alone in group 1, each with its own L1d and L2; the L3 covers the
    // first, so it is narrower than the logical count and the clamp in `sort` leaves it be.
    for cpu in [0b01u64, 0b10] {
        buf.extend(record(1, 2, 48 << 10, &[(cpu, 1)], 1));
        buf.extend(record(2, 0, 1 << 20, &[(cpu, 1)], 1));
    }
    buf.extend(record(3, 0, 32 << 20, &[(0b1111, 0), (0b1, 1)], 2));
    let c = parse_cache_records(&buf).expect("parses");
    let lone = |bytes| [vec![inst(bytes, 2); 2], vec![inst(bytes, 1); 2]].concat();
    assert_eq!(c.l1d, lone(48 * K));
    assert_eq!(c.l2, lone(M));
    assert_eq!(c.l3, vec![inst(32 * M, 5)]);
    assert_eq!(c.logical, 6);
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

/// A list whose processor count does not fit a `usize`, in one range or summed, does not parse.
#[test]
fn a_cpu_list_too_long_to_count_is_refused() {
    assert_eq!(cpu_list_len("0-18446744073709551615"), None);
    assert_eq!(cpu_list_len("0-18446744073709551614,5"), None);
}

/// A CPUID subleaf whose fields multiply past a `usize` is not a cache.
#[test]
fn a_cpuid_cache_too_big_to_size_is_refused() {
    assert_eq!(decode_cpuid_cache(1, u32::MAX, u32::MAX), None);
}

/// The sysfs walk over a fixture tree: two SMT cores, each instance counted once however
/// many CPUs list it, the instruction cache skipped, non-CPU entries ignored.
#[test]
fn linux_sysfs_tree_reads_each_instance_once() {
    let dir = crate::test_support::retry_denied(tempfile::tempdir).unwrap();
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

/// The macOS reading over `sysctl` values keyed by the names macOS uses. An M1 Mac mini's
/// recorded values read as one instance per performance level, P-cores first, without asking
/// for `hw.cacheconfig` or reading the flat names (which carry the E-cores' values there). A
/// synthetic level with an L3 reads its per-level L3 names, and a synthetic guest reporting
/// a cluster wider than itself is held to its own processors. A synthetic Intel Mac reads the
/// flat names with `hw.cacheconfig`'s sharing for each level, and drops a level reported as
/// zero bytes.
#[test]
fn macos_sysctl_values_read() {
    let lookup = |values: &[(&str, u64)]| {
        let map: std::collections::HashMap<String, u64> =
            values.iter().map(|&(k, v)| (k.to_owned(), v)).collect();
        move |name: &str| map.get(name).copied()
    };
    let no_cacheconfig = || panic!("a performance-level reading read hw.cacheconfig");
    // Recorded: `sysctl hw` on an M1 Mac mini, https://pastebin.com/hSESZBT9.
    let m1 = lookup(&[
        ("hw.logicalcpu", 8),
        ("hw.nperflevels", 2),
        ("hw.perflevel0.l1dcachesize", 131072),
        ("hw.perflevel0.l2cachesize", 12582912),
        ("hw.perflevel0.cpusperl2", 4),
        ("hw.perflevel1.l1dcachesize", 65536),
        ("hw.perflevel1.l2cachesize", 4194304),
        ("hw.perflevel1.cpusperl2", 4),
        ("hw.l1dcachesize", 65536),
        ("hw.l2cachesize", 4194304),
    ]);
    let c = sysctl(&m1, no_cacheconfig).expect("reads");
    assert_eq!(c.l1d, vec![inst(128 * K, 1), inst(64 * K, 1)]);
    assert_eq!(c.l2, vec![inst(12 * M, 4), inst(4 * M, 4)]);
    assert_eq!(c.l3, Vec::new());
    assert_eq!((c.logical, c.source), (8, Source::Os));
    assert!(c.usable());

    // Synthetic: one performance level with an L3.
    let with_l3 = lookup(&[
        ("hw.logicalcpu", 8),
        ("hw.nperflevels", 1),
        ("hw.perflevel0.l1dcachesize", 64 << 10),
        ("hw.perflevel0.l2cachesize", 2 << 20),
        ("hw.perflevel0.cpusperl2", 2),
        ("hw.perflevel0.l3cachesize", 16 << 20),
        ("hw.perflevel0.cpusperl3", 8),
    ]);
    let c = sysctl(&with_l3, no_cacheconfig).expect("reads");
    assert_eq!(c.l2, vec![inst(2 * M, 2)]);
    assert_eq!(c.l3, vec![inst(16 * M, 8)]);

    // Synthetic: a three-processor guest that reports its host's four-core cluster.
    let guest = lookup(&[
        ("hw.logicalcpu", 3),
        ("hw.nperflevels", 1),
        ("hw.perflevel0.l1dcachesize", 128 << 10),
        ("hw.perflevel0.l2cachesize", 16 << 20),
        ("hw.perflevel0.cpusperl2", 4),
    ]);
    let c = sysctl(&guest, no_cacheconfig).expect("reads");
    assert_eq!(c.l2, vec![inst(16 * M, 3)]);
    assert_eq!(c.logical, 3);

    // Synthetic: an Intel Mac, with a different sharing at each level.
    let intel = [
        ("hw.logicalcpu", 8),
        ("hw.l1dcachesize", 32 << 10),
        ("hw.l2cachesize", 256 << 10),
        ("hw.l3cachesize", 8 << 20),
    ];
    let c = sysctl(lookup(&intel), || Some([8, 2, 4, 8])).expect("reads");
    assert_eq!(c.l1d, vec![inst(32 * K, 2)]);
    assert_eq!(c.l2, vec![inst(256 * K, 4)]);
    assert_eq!(c.l3, vec![inst(8 * M, 8)]);
    assert_eq!(c.logical, 8);
    let mut no_l3 = intel;
    no_l3[3].1 = 0;
    let c = sysctl(lookup(&no_l3), || Some([8, 2, 4, 8])).expect("reads");
    assert_eq!((c.l2.len(), c.l3.len()), (1, 0));
    // No performance levels and no `hw.cacheconfig`: no answer.
    assert_eq!(sysctl(lookup(&intel), || None), None);
    // No processor count, with everything else there: no answer.
    assert_eq!(sysctl(lookup(&intel[1..]), || Some([8, 2, 4, 8])), None);
}

/// Workers held to fewer processors than share an instance are its only users: two workers
/// on two processors of a sixteen-way L3 each get half of it, not a sixteenth. A worker on
/// every processor still splits it sixteen ways.
#[test]
fn narrow_affinity_counts_only_the_workers() {
    let c = part(8, 2, 48 * K, M, 32 * M, 1);
    assert_eq!(c.share(Level::L3, 2, 2), Some(16 * M));
    assert_eq!(c.share(Level::L3, 16, 16), Some(2 * M));
}

/// This host's detection answers from the OS (Windows, Linux and macOS always report caches)
/// with sizes each level plausibly has and sharing that widens level by level (`sort`, not
/// this test, holds the sharing to the processors there are). On Apple silicon the answer is the performance-level reading, one instance per level and
/// performance level. On x86 CPUID agrees with it on the L1d and L2 sizes where every core
/// has the same ones (CPUID describes only the core it runs on).
#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
#[test]
fn this_host_reports_its_caches() {
    let c = Caches::detect();
    if cfg!(target_os = "linux") && c.source != Source::Os {
        crate::test_support::note_skip(&format_args!(
            "this_host_reports_its_caches: no cache information under \
             /sys/devices/system/cpu (a container or VM that hides it); detection fell back \
             to {:?}",
            c.source
        ));
        return;
    }
    // Printed on success too (`.config/nextest.toml`), so each CI host's report is logged.
    eprintln!("{c:?}");
    assert_eq!(c.source, Source::Os, "{c:?}");
    assert!(c.usable(), "{c:?}");
    assert!(c.logical >= available(), "{c:?}");
    // No sharing bound here: `sort` holds every instance to `c.logical`.
    let plausible = |v: &[Instance], bytes: std::ops::RangeInclusive<usize>| {
        v.iter().all(|i| bytes.contains(&i.bytes))
    };
    assert!(plausible(&c.l1d, 8 * K..=M), "L1d: {c:?}");
    assert!(plausible(&c.l2, 64 * K..=64 * M), "L2: {c:?}");
    assert!(plausible(&c.l3, M..=1 << 30), "L3: {c:?}");
    let widest = |v: &[Instance]| v.iter().map(|i| i.logical).max().unwrap_or(0);
    assert!(widest(&c.l1d) <= widest(&c.l2), "{c:?}");
    assert!(c.l3.is_empty() || widest(&c.l2) <= widest(&c.l3), "{c:?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        // Whether a VM guest reports a cluster wider than itself.
        eprintln!(
            "hw.perflevel0.cpusperl2 {:?}, hw.logicalcpu {:?}",
            imp::int("hw.perflevel0.cpusperl2"),
            imp::int("hw.logicalcpu")
        );
        let levels = imp::int("hw.nperflevels").expect("Apple silicon has performance levels");
        assert!(levels >= 1, "hw.nperflevels {levels}");
        assert_eq!(
            c.l1d.len() as u64,
            levels,
            "one L1d per performance level: {c:?}"
        );
        assert_eq!(
            c.l2.len() as u64,
            levels,
            "one L2 per performance level: {c:?}"
        );
        for (p, i) in c.l1d.iter().enumerate() {
            let read = imp::int(&format!("hw.perflevel{p}.l1dcachesize"));
            assert_eq!(read, Some(i.bytes as u64), "perflevel{p} L1d: {c:?}");
        }
    }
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
