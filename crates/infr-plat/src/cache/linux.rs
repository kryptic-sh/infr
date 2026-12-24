//! The caches Linux and Android report under sysfs.

use super::{Caches, Raw, Source, sort};

/// The number of processors in a Linux CPU list (`0-3,8,10-11`), or `None` if it does not parse.
pub(super) fn cpu_list_len(s: &str) -> Option<usize> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    s.split(',')
        .map(|part| match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (usize, usize) = (a.parse().ok()?, b.parse().ok()?);
                b.checked_sub(a)?.checked_add(1)
            }
            None => part.parse::<usize>().ok().map(|_| 1),
        })
        .try_fold(0usize, |total, n| total.checked_add(n?))
}

/// A Linux sysfs cache size (`48K`, `1024K`, `96M`) in bytes.
pub(super) fn sysfs_size(s: &str) -> Option<usize> {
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
pub(super) fn sysfs(root: &std::path::Path) -> Option<Caches> {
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

#[cfg(any(target_os = "linux", target_os = "android"))]
pub(super) fn os() -> Option<Caches> {
    sysfs(std::path::Path::new("/sys/devices/system/cpu"))
}
