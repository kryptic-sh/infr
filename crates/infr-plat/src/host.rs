//! Host identity readers: operating system + kernel version and CPU model, plus `"not recorded"`
//! formatting for unavailable fields.

/// Placeholder printed when a host or load probe is unavailable on this platform.
pub const NOT_RECORDED: &str = "not recorded";

/// Format an optional host text field, returning [`NOT_RECORDED`] when `None` or empty.
pub fn display_or_not_recorded(value: Option<&str>) -> &str {
    value
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(NOT_RECORDED)
}

/// Operating system and kernel version, or `None` when the platform provides no probe.
///
/// - **Linux**: `uname`'s `sysname` and `release` (for example `Linux 7.3.10-arch1-1`).
/// - **macOS**: `kern.osproductversion` and `uname` (for example `macOS 15.3.1 (Darwin 24.3.0)`),
///   falling back to `Darwin <release>` if `kern.osproductversion` is unavailable.
/// - **Windows**: `RtlGetVersion` from `ntdll` (for example `Windows 10.0.26300`), falling back
///   to `GetVersionExW`.
pub fn os_kernel() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        unix_uname_os_kernel()
    }
    #[cfg(target_os = "macos")]
    {
        let uname = unix_uname_os_kernel();
        match (sysctl_string("kern.osproductversion"), uname) {
            (Some(ver), Some(kernel)) => Some(format!("macOS {ver} ({kernel})")),
            (Some(ver), None) => Some(format!("macOS {ver}")),
            (None, kernel) => kernel,
        }
    }
    #[cfg(windows)]
    {
        windows_os_kernel()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        None
    }
}

/// Host CPU model string, or `None` when the platform provides no probe or reports none.
///
/// - **Linux**: `/proc/cpuinfo` (`model name`, falling back to `Model`, `Hardware`, or `cpu model`).
/// - **macOS**: `sysctlbyname("machdep.cpu.brand_string")`.
/// - **Windows**: on x86/x86_64, the CPUID processor brand string (`0x8000_0002..=0x8000_0004`);
///   `None` elsewhere.
pub fn cpu_model() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        parse_cpuinfo_model(&std::fs::read_to_string("/proc/cpuinfo").ok()?)
    }
    #[cfg(target_os = "macos")]
    {
        sysctl_string("machdep.cpu.brand_string")
    }
    #[cfg(windows)]
    {
        windows_cpu_model()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        None
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn unix_uname_os_kernel() -> Option<String> {
    let mut u = std::mem::MaybeUninit::<libc::utsname>::zeroed();
    // SAFETY: `u` is a live, zeroed `utsname` buffer; `libc::uname` initializes its fields and
    // returns 0 on success.
    if unsafe { libc::uname(u.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: `uname` returned 0, so `u` is initialized.
    let u = unsafe { u.assume_init() };
    let sysname = cstr_bytes(&u.sysname)?;
    let release = cstr_bytes(&u.release)?;
    Some(format!("{sysname} {release}"))
}

#[cfg(any(target_os = "linux", target_os = "macos", all(unix, test)))]
fn cstr_bytes(bytes: &[libc::c_char]) -> Option<String> {
    let raw: Vec<u8> = bytes
        .iter()
        .copied()
        .take_while(|&b| b != 0)
        .map(|b| b as u8)
        .collect();
    let s = String::from_utf8(raw).ok()?;
    let trimmed = s.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &str) -> Option<String> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut len = 0usize;
    // SAFETY: `c` is NUL-terminated; passing a null output buffer queries the required byte
    // length in `len` without modifying kernel state.
    if unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            std::ptr::null_mut(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    } != 0
        || len == 0
    {
        return None;
    }
    let mut buf = vec![0u8; len];
    // SAFETY: `buf` is live and writable for `len` bytes, which bounds what `sysctlbyname` writes.
    if unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    } != 0
    {
        return None;
    }
    buf.truncate(len);
    while buf.last() == Some(&0) {
        buf.pop();
    }
    let s = String::from_utf8(buf).ok()?;
    let trimmed = s.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

#[cfg(windows)]
fn windows_os_kernel() -> Option<String> {
    use windows::Win32::System::SystemInformation::{GetVersionExW, OSVERSIONINFOW};

    // `GetVersionExW` caps at 6.2 without an application manifest; `RtlGetVersion` reports the
    // real OS version and build number on Windows 10/11/Server.
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn RtlGetVersion(lp_version_information: *mut OSVERSIONINFOW) -> i32;
    }

    let mut info = OSVERSIONINFOW {
        dwOSVersionInfoSize: std::mem::size_of::<OSVERSIONINFOW>() as u32,
        ..Default::default()
    };
    // SAFETY: `info` is a live `OSVERSIONINFOW` whose `dwOSVersionInfoSize` matches its byte
    // size, as required by both `RtlGetVersion` and `GetVersionExW`.
    let status = unsafe { RtlGetVersion(&mut info) };
    if status == 0 {
        return format_windows_version(
            info.dwMajorVersion,
            info.dwMinorVersion,
            info.dwBuildNumber,
        );
    }
    // SAFETY: `info` has `dwOSVersionInfoSize` set above and is exclusively ours.
    unsafe { GetVersionExW(&mut info) }.ok()?;
    format_windows_version(info.dwMajorVersion, info.dwMinorVersion, info.dwBuildNumber)
}

#[cfg(any(windows, test))]
fn format_windows_version(major: u32, minor: u32, build: u32) -> Option<String> {
    (major > 0).then(|| format!("Windows {major}.{minor}.{build}"))
}

#[cfg(windows)]
fn windows_cpu_model() -> Option<String> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::__cpuid;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::__cpuid;

        if __cpuid(0x8000_0000).eax < 0x8000_0004 {
            return None;
        }
        let leaves = [0x8000_0002, 0x8000_0003, 0x8000_0004].map(|leaf| {
            let r = __cpuid(leaf);
            [r.eax, r.ebx, r.ecx, r.edx]
        });
        decode_cpuid_brand(leaves)
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        None
    }
}

/// Decode the 48-byte ASCII CPUID processor brand string from leaves `0x8000_0002..=0x8000_0004`.
#[cfg(any(all(windows, any(target_arch = "x86", target_arch = "x86_64")), test))]
fn decode_cpuid_brand(leaves: [[u32; 4]; 3]) -> Option<String> {
    let mut bytes = Vec::with_capacity(48);
    for regs in leaves {
        for r in regs {
            bytes.extend_from_slice(&r.to_le_bytes());
        }
    }
    let nul = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let s = std::str::from_utf8(&bytes[..nul]).ok()?.trim();
    (!s.is_empty()).then(|| s.to_string())
}

/// Parse the CPU model name from `/proc/cpuinfo` text.
#[cfg(any(target_os = "linux", test))]
fn parse_cpuinfo_model(text: &str) -> Option<String> {
    for key in ["model name", "Model", "Hardware", "cpu model"] {
        for line in text.lines() {
            let Some((k, v)) = line.split_once(':') else {
                continue;
            };
            if k.trim() == key {
                let model = v.trim();
                if !model.is_empty() {
                    return Some(model.to_string());
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unavailable_host_fields_format_as_not_recorded() {
        assert_eq!(display_or_not_recorded(None), "not recorded");
        assert_eq!(display_or_not_recorded(Some("")), "not recorded");
        assert_eq!(display_or_not_recorded(Some("   ")), "not recorded");
        assert_eq!(display_or_not_recorded(Some(" Linux ")), "Linux");
    }

    #[test]
    fn parses_linux_cpuinfo_variants() {
        let x86 = "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD Ryzen 9 9950X3D 16-Core Processor\n";
        assert_eq!(
            parse_cpuinfo_model(x86).as_deref(),
            Some("AMD Ryzen 9 9950X3D 16-Core Processor")
        );

        let arm = "processor\t: 0\nBogoMIPS\t: 108.00\nHardware\t: BCM2835\nModel\t\t: Raspberry Pi 5 Model B\n";
        assert_eq!(
            parse_cpuinfo_model(arm).as_deref(),
            Some("Raspberry Pi 5 Model B")
        );

        assert_eq!(parse_cpuinfo_model("processor\t: 0\nmodel name\t:\n"), None);
        assert_eq!(parse_cpuinfo_model(""), None);
    }

    #[test]
    fn decodes_cpuid_brand_string() {
        let mut raw = [0u8; 48];
        let text = b"  Intel(R) Core(TM) i7-13700K\0";
        raw[..text.len()].copy_from_slice(text);
        let mut leaves = [[0u32; 4]; 3];
        for (i, leaf) in leaves.iter_mut().enumerate() {
            for (j, reg) in leaf.iter_mut().enumerate() {
                let off = (i * 4 + j) * 4;
                *reg = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            }
        }
        assert_eq!(
            decode_cpuid_brand(leaves).as_deref(),
            Some("Intel(R) Core(TM) i7-13700K")
        );
        assert_eq!(decode_cpuid_brand([[0; 4]; 3]), None);
    }

    #[test]
    fn formats_windows_version_and_c_strings() {
        assert_eq!(
            format_windows_version(10, 0, 26300).as_deref(),
            Some("Windows 10.0.26300")
        );
        assert_eq!(format_windows_version(0, 0, 0), None);
        #[cfg(unix)]
        {
            assert_eq!(
                cstr_bytes(&[
                    b'L' as libc::c_char,
                    b'i' as libc::c_char,
                    b'n' as libc::c_char,
                    0,
                    b'x' as libc::c_char,
                ])
                .as_deref(),
                Some("Lin")
            );
            assert_eq!(cstr_bytes(&[0, 0]), None);
        }
    }

    #[cfg(any(target_os = "linux", target_os = "macos", windows))]
    #[test]
    fn this_host_reports_os_kernel() {
        let got = os_kernel().expect("supported OS always reports os_kernel");
        assert!(!got.trim().is_empty(), "{got:?}");
        #[cfg(target_os = "linux")]
        assert!(got.starts_with("Linux "), "{got}");
        #[cfg(target_os = "macos")]
        assert!(
            got.contains("Darwin ") || got.starts_with("macOS "),
            "{got}"
        );
        #[cfg(windows)]
        assert!(got.starts_with("Windows "), "{got}");
    }

    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        all(windows, any(target_arch = "x86", target_arch = "x86_64"))
    ))]
    #[test]
    fn this_host_reports_cpu_model() {
        let got = cpu_model().expect("supported host always reports cpu_model");
        assert!(!got.trim().is_empty(), "{got:?}");
    }
}
