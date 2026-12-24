//! The human size grammar (`256m`, `80%`) every size setting shares.

/// A parsed human size/count value: an absolute amount, or a percentage the CALLER resolves
/// against the base that knob documents: for the Vulkan paged-weight cache (`paging.cache`) the
/// room the allocator can still hand out (free VRAM less the allocation guard's headroom), for a
/// Vulkan context (`device.ctx`) the KV capacity that room fits, for a context on a path with no
/// VRAM fit the model's trained window, and for the Vulkan memory limit
/// (`kernels.vulkan.max_vram`, `INFR_MAX_VRAM`) the device's total memory as its guard counts
/// it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SizeSpec {
    /// Absolute amount in the knob's base unit (bytes for sizes, tokens for counts).
    Bytes(u64),
    /// Fraction in `(0.0, ..]` of the caller's base (e.g. `80%` → `0.8`).
    Percent(f64),
}

impl SizeSpec {
    /// Resolve against `base` (the knob's own base — see the enum doc). Absolute values pass
    /// through untouched; percentages scale `base`.
    pub fn resolve(self, base: u64) -> u64 {
        match self {
            Self::Bytes(b) => b,
            Self::Percent(f) => (base as f64 * f) as u64,
        }
    }
}

/// Parse a human size/count string: a plain number is the base unit (bytes for sizes, tokens for
/// counts); an optional case-insensitive suffix scales by 1024-powers — `k`, `m`, `g`, `t` (a
/// trailing `b` is tolerated: `256mb` == `256m`; a bare `b` is the base unit, so
/// `INFR_CACHE=256b` == `256`); a `%` suffix yields [`SizeSpec::Percent`], which the caller
/// resolves against the knob's own base ([`SizeSpec`], [`SizeSpec::resolve`]). Fractional mantissas
/// work (`1.5g`, `12.5%`). `None` on anything else — callers treat unparseable values as unset
/// rather than guessing.
///
/// This is the shared grammar for every size/count env the engine reads (`INFR_CACHE`,
/// `INFR_CTX`, ...): one parser so `256m` never means something different between knobs.
pub fn parse_size(s: &str) -> Option<SizeSpec> {
    let s = s.trim().to_ascii_lowercase();
    if let Some(head) = s.strip_suffix('%') {
        let v: f64 = head.trim().parse().ok()?;
        if !v.is_finite() || v <= 0.0 {
            return None;
        }
        return Some(SizeSpec::Percent(v / 100.0));
    }
    let (num, mult): (&str, u64) = match s.as_bytes() {
        [head @ .., b'k', b'b'] | [head @ .., b'k'] => (std::str::from_utf8(head).ok()?, 1 << 10),
        [head @ .., b'm', b'b'] | [head @ .., b'm'] => (std::str::from_utf8(head).ok()?, 1 << 20),
        [head @ .., b'g', b'b'] | [head @ .., b'g'] => (std::str::from_utf8(head).ok()?, 1 << 30),
        [head @ .., b't', b'b'] | [head @ .., b't'] => (std::str::from_utf8(head).ok()?, 1 << 40),
        [head @ .., b'b'] => (std::str::from_utf8(head).ok()?, 1),
        _ => (s.as_str(), 1),
    };
    let num = num.trim();
    if num.is_empty() {
        return None;
    }
    if let Ok(n) = num.parse::<u64>() {
        return n.checked_mul(mult).map(SizeSpec::Bytes);
    }
    let v: f64 = num.parse().ok()?;
    if !v.is_finite() || v < 0.0 {
        return None;
    }
    let bytes = v * mult as f64;
    // `u64::MAX as f64` rounds UP to 2^64, so require strictly less than 2^64 so `bytes as u64`
    // never saturates to `u64::MAX`.
    if !bytes.is_finite() || bytes >= (1u128 << 64) as f64 {
        return None;
    }
    Some(SizeSpec::Bytes(bytes as u64))
}

#[cfg(test)]
mod parse_size_tests {
    use super::{SizeSpec, parse_size};

    #[test]
    fn parse_size_grammar() {
        let b = |v: u64| Some(SizeSpec::Bytes(v));
        assert_eq!(parse_size("256"), b(256));
        assert_eq!(parse_size("256b"), b(256));
        assert_eq!(parse_size("256k"), b(256 << 10));
        assert_eq!(parse_size("256K"), b(256 << 10));
        assert_eq!(parse_size("256kb"), b(256 << 10));
        assert_eq!(parse_size("3m"), b(3 << 20));
        assert_eq!(parse_size("19g"), b(19u64 << 30));
        assert_eq!(parse_size("1t"), b(1 << 40));
        assert_eq!(parse_size("1.5g"), b((1.5 * (1u64 << 30) as f64) as u64));
        assert_eq!(parse_size(" 8G "), b(8u64 << 30));
        assert_eq!(parse_size("0"), b(0));
        assert_eq!(parse_size("80%"), Some(SizeSpec::Percent(0.8)));
        assert_eq!(parse_size("12.5 %"), Some(SizeSpec::Percent(0.125)));
        assert_eq!(parse_size("0%"), None);
        assert_eq!(parse_size("-5%"), None);
        assert_eq!(parse_size(""), None);
        assert_eq!(parse_size("g"), None);
        assert_eq!(parse_size("-1g"), None);
        assert_eq!(parse_size("abc"), None);
        assert_eq!(parse_size("1q"), None);
        // Overflowing and non-finite inputs must be rejected rather than saturating to `u64::MAX`.
        assert_eq!(parse_size("1e308g"), None);
        assert_eq!(parse_size("99999999999999999999g"), None);
        assert_eq!(parse_size("infg"), None);
        assert_eq!(parse_size("NaNg"), None);
        assert_eq!(parse_size("18446744073709551616"), None);
        assert_eq!(parse_size("18446744073709551615.0"), None);
        assert_eq!(parse_size("17179869184g"), None);
        assert_eq!(parse_size("16777216t"), None);
        // Valid boundaries up to `u64::MAX` still parse cleanly.
        assert_eq!(parse_size("18446744073709551615"), b(u64::MAX));
        assert_eq!(parse_size("17179869183g"), b(((1u64 << 34) - 1) << 30));
        assert_eq!(parse_size("16777215t"), b(((1u64 << 24) - 1) << 40));
        assert_eq!(SizeSpec::Percent(0.5).resolve(24 << 30), 12 << 30);
        assert_eq!(SizeSpec::Bytes(42).resolve(24 << 30), 42);
    }
}
