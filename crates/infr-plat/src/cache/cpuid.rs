//! The caches the CPU describes itself with CPUID (x86).

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
use super::Caches;
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
use super::Raw;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::{Caches, Source, available, sort};

/// One CPUID deterministic-cache-parameters subleaf (leaf 4 on Intel, `0x8000001D` on AMD, same
/// layout) as `(level, bytes, logical processors sharing it)`, or `None` for the terminating null
/// subleaf and for one whose size does not fit a `usize`. Instruction caches come back as level 0,
/// which [`sort`] drops. The sharing field is the most logical-processor ids the cache's sharing
/// can address, an upper bound on the processors that really share it, so a share computed from it
/// errs small.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
pub(super) fn decode_cpuid_cache(eax: u32, ebx: u32, ecx: u32) -> Option<Raw> {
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
    let sets = (ecx as usize).checked_add(1)?;
    Some(Raw {
        level,
        bytes: ways
            .checked_mul(parts)?
            .checked_mul(line)?
            .checked_mul(sets)?,
        logical: ((eax >> 14) & 0xFFF) as usize + 1,
    })
}

/// The caches CPUID describes, one representative instance per level (CPUID describes the core
/// it runs on, so a hybrid part's other core type is not seen), or `None` when it has no
/// deterministic cache leaf.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) fn cpuid() -> Option<Caches> {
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
pub(super) fn cpuid() -> Option<Caches> {
    None
}
