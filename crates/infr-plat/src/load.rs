//! System 1-minute load average.

/// The 1-minute load average, or `None` where this platform has no probe.
///
/// - **Linux**: first field of `/proc/loadavg`.
/// - **macOS**: `getloadavg(3)`.
/// - **Windows** and other targets: `None` (no POSIX load average).
pub fn load_1min() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        parse_loadavg(&std::fs::read_to_string("/proc/loadavg").ok()?)
    }
    #[cfg(target_os = "macos")]
    {
        let mut avg = [0.0_f64; 1];
        // SAFETY: `avg` holds one `c_double` (`f64`), matching `nelem = 1`.
        let n = unsafe { libc::getloadavg(avg.as_mut_ptr(), 1) };
        (n == 1 && avg[0].is_finite() && avg[0] >= 0.0).then_some(avg[0])
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// The first field of a `/proc/loadavg` line.
pub fn parse_loadavg(text: &str) -> Option<f64> {
    let val: f64 = text.split_whitespace().next()?.parse().ok()?;
    (val.is_finite() && val >= 0.0).then_some(val)
}

/// Format a 1-minute load average to two decimals, or `"not recorded"` when `None`.
pub fn format_load_1min(load: Option<f64>) -> String {
    match load {
        Some(v) if v.is_finite() && v >= 0.0 => format!("{v:.2}"),
        _ => crate::host::NOT_RECORDED.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_load_is_the_first_loadavg_field() {
        assert_eq!(
            parse_loadavg("0.73 6.19 11.30 2/2000 2194431\n"),
            Some(0.73)
        );
        assert_eq!(parse_loadavg(""), None);
        assert_eq!(parse_loadavg("busy 1 2"), None);
        assert_eq!(parse_loadavg("NaN 1 2"), None);
        assert_eq!(parse_loadavg("-0.5 1 2"), None);
    }

    #[test]
    fn missing_load_formats_as_not_recorded() {
        assert_eq!(format_load_1min(None), "not recorded");
        assert_eq!(format_load_1min(Some(f64::NAN)), "not recorded");
        assert_eq!(format_load_1min(Some(0.734)), "0.73");
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn this_host_reports_a_finite_non_negative_load() {
        let load = load_1min().expect("Linux and macOS always report 1-min load");
        assert!(load.is_finite() && load >= 0.0, "{load}");
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    #[test]
    fn platforms_without_load_average_answer_none() {
        assert_eq!(load_1min(), None);
    }
}
