//! The caches Windows reports, and the parser of its records.

use super::{Caches, Raw, Source, sort};
#[cfg(windows)]
use windows::Win32::System::SystemInformation::{GetLogicalProcessorInformationEx, RelationCache};

/// Parse the `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` records `GetLogicalProcessorInformationEx`
/// returns for `RelationCache`, or `None` if the buffer does not parse. Each record is
/// `Relationship` (`u32`, 2 for a cache), `Size` (`u32`, the whole record), then a
/// `CACHE_RELATIONSHIP`: `Level` (`u8`) at 8, `CacheSize` (`u32`) at 12, `Type` (`u32`: 0
/// unified, 1 instruction, 2 data, 3 trace) at 16, `GroupCount` (`u16`) at 38 and that many
/// 16-byte `GROUP_AFFINITY`s (`Mask` a `u64`, `Group` a `u16`) from 40. A `GroupCount` of 0 is
/// a Windows 10 record, which has exactly one mask. The logical count is the processors the
/// level-1 data caches cover.
///
/// This is the 64-bit layout (`KAFFINITY` is 8 bytes); a 32-bit Windows build does not call it and
/// goes on to CPUID (`os`).
pub(super) fn parse_cache_records(buf: &[u8]) -> Option<Caches> {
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
                    u64::from_ne_bytes(m.try_into().expect("the range is eight bytes long"))
                        .count_ones() as usize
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

#[cfg(windows)]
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
        GetLogicalProcessorInformationEx(RelationCache, Some(words.as_mut_ptr().cast()), &mut len)
    }
    .ok()?;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
    parse_cache_records(&bytes[..len as usize])
}
