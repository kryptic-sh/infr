//! The caches macOS reports through `sysctlbyname`.

use super::{sort, Caches, Raw, Source};

/// The caches macOS reports through `sysctlbyname`, read with `int` (an integer value by name,
/// `None` when the name is unknown) and `cacheconfig` (`hw.cacheconfig`'s first four entries:
/// the logical processors sharing each level, `[1]` = L1, `[2]` = L2, ...). Apple silicon: one
/// representative instance per level and performance level (`hw.perflevelN.*`: P-cores are 0).
/// Where no performance level reports a cache (Intel Macs): `hw.l{1d,2,3}cachesize` with
/// `hw.cacheconfig`'s sharing.
pub(super) fn sysctl(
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

/// An integer `sysctlbyname` value (4 or 8 bytes wide), or `None` when the name is unknown.
#[cfg(target_os = "macos")]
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
#[cfg(target_os = "macos")]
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

/// [`sysctl`] over this host's live values.
#[cfg(target_os = "macos")]
pub(super) fn os() -> Option<Caches> {
    sysctl(int, cacheconfig)
}
