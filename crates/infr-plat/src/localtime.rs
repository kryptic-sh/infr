//! `strftime` over the machine's LOCAL time. The chat templates' `strftime_now` is the caller.
//!
//! The clock is `std`'s; turning an instant into local calendar fields is the C library's
//! (`localtime_r` / `localtime_s`), which is what llama.cpp's template engine does for the same
//! function. Rust has no local-time support of its own.
//!
//! The format string comes from a chat template, which ships inside a downloaded model, so it is
//! untrusted. It never reaches the C library: [`strftime_local`] walks it here, copies literal text
//! itself, and formats one conversion at a time, each drawn from a fixed set. That is what keeps a
//! hostile format from being a problem on any platform —
//!
//! - On Unix, each conversion is handed to `libc::strftime` one at a time; glibc and Apple's libc
//!   each accept extensions the other does not, so only the fixed C99 set is let through, and
//!   anything else is an [`StrftimeError::Conversion`].
//! - On Windows, all conversions except `%Z` are formatted in pure Rust over the calendar fields
//!   returned by `localtime_s` / `gmtime_s` (with `%z` computed from the local vs UTC calendar
//!   difference). Only `%Z` — a C89 conversion supported by both `msvcrt.dll` and UCRT — reaches
//!   the C runtime's `strftime`. This avoids the C runtime's invalid-parameter termination on
//!   unsupported C99 specifiers under MinGW's `msvcrt.dll` (`x86_64-pc-windows-gnu`) as well as
//!   Microsoft's wide-character / `CP_ACP` round-trip on literal text.
//! - A NUL in the format is literal text like any other, so no C string can be cut short by one.
//!
//! Day and month names are English as long as the process stays in the C library's startup "C"
//! locale, where `%c`, `%x`, `%X` and `%r` also have one fixed spelling. On Windows the pure-Rust
//! formatter always writes the "C" locale spellings. No Rust source in this workspace calls
//! `setlocale`; whether a C library loaded into the process does (the Vulkan loader, a GPU driver)
//! was not checked.
//!
//! **`%Z` on Windows can fail.** There the zone's name is the system's localized one, written in
//! the time locale's ANSI code page (`CP_ACP`). From the UCRT's source, not from a run: a name
//! that is not ASCII comes out as bytes that are not UTF-8 unless the ANSI code page is UTF-8,
//! which is a [`StrftimeError::NotUtf8`]; and if the conversion back from wide characters fails,
//! `strftime` returns zero, which is indistinguishable from a full buffer and so a
//! [`StrftimeError::FieldTooLong`]. Either way a format containing `%Z` is an error on such a
//! machine, and one without it is unaffected.
//!
//! Platforms: Unix (Linux glibc/musl, macOS) and Windows (`msvc`, `gnu`, `gnullvm`). On Unix the
//! pure-Rust formatter is also compiled in tests and verified byte-for-byte against `libc::strftime`
//! across every accepted conversion except `%Z`.

use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

/// The conversion characters accepted after `%` (besides `%%`): those C99 defines that glibc,
/// Apple's libc and Microsoft's UCRT all implement.
const CONVERSIONS: &[u8] = b"aAbBcCdDeFgGhHIjmMnprRStTuUVwWxXyYzZ";

/// The conversions that write one number, and so the ones `%-` (no padding) applies to.
const NUMERIC: &[u8] = b"CdegGHIjmMSuUVwWyY";

/// Room for one conversion's output. The widest fixed one is `%c`; `%Z` is as long as the zone's
/// name, which the UCRT caps well below this and which a POSIX `TZ` value can make arbitrarily
/// long — past this it is a [`StrftimeError::FieldTooLong`], not a truncated date.
const FIELD_CAPACITY: usize = 256;

/// Appended to every one-conversion format, so that a successful `strftime` never returns zero:
/// `%p` and `%Z` can legitimately produce nothing, and zero is also how `strftime` reports that
/// the buffer was too small.
const SENTINEL: u8 = b'.';

/// Why [`strftime_local`] produced no string.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StrftimeError {
    /// The format holds something other than literal text, `%%`, or `%` (optionally `%-` on a
    /// numeric field) followed by one of the accepted conversions. Carries the offending
    /// text.
    Conversion(String),
    /// The instant is outside what the C library's local-time conversion handles.
    Time,
    /// One conversion's output did not fit the buffer it is formatted into, or the C library
    /// failed to produce it. Carries the conversion.
    FieldTooLong(char),
    /// One conversion's output is not UTF-8. Carries the conversion.
    NotUtf8(char),
}

impl fmt::Display for StrftimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Conversion(text) => write!(f, "unsupported conversion {text:?}"),
            Self::Time => write!(f, "the time is outside the C library's local-time range"),
            Self::FieldTooLong(conv) => write!(f, "the output of %{conv} is too long"),
            Self::NotUtf8(conv) => write!(f, "the output of %{conv} is not UTF-8"),
        }
    }
}

impl std::error::Error for StrftimeError {}

/// A conversion character that is a member of [`CONVERSIONS`]. Only [`Conversion::parse`] makes
/// one, so [`LocalTm::field`] cannot be handed a character the C library might reject.
#[derive(Clone, Copy)]
struct Conversion(u8);

impl Conversion {
    fn parse(c: char) -> Option<Self> {
        let byte = u8::try_from(c).ok()?;
        CONVERSIONS.contains(&byte).then_some(Self(byte))
    }

    fn is_numeric(self) -> bool {
        NUMERIC.contains(&self.0)
    }

    fn char(self) -> char {
        char::from(self.0)
    }
}

#[cfg(unix)]
use libc::strftime;

// The `libc` crate declares no `strftime` for Windows. Both UCRT (`msvc`, `gnullvm`) and
// `msvcrt.dll` (`gnu`) export C89 `strftime`, and `tm` there is the same nine `int`s whichever
// width `time_t` has. On Windows we only ever pass `%Z` (C89) to it.
// SAFETY: the signature below is C89
// `size_t strftime(char *, size_t, const char *, const struct tm *)`.
#[cfg(windows)]
unsafe extern "C" {
    fn strftime(
        s: *mut libc::c_char,
        max: libc::size_t,
        format: *const libc::c_char,
        tm: *const libc::tm,
    ) -> libc::size_t;
}

#[cfg(not(any(unix, windows)))]
compile_error!("infr-plat's strftime_local is implemented for Unix and Windows");

/// Calendar fields, as the C library's local or UTC conversion filled them. Only
/// [`CalendarTm::at`] makes one, so the `tm` that reaches `strftime` is never caller-built: its
/// fields are in range, and its `tm_zone` pointer, where the platform has one, is the C
/// library's own.
struct CalendarTm {
    tm: libc::tm,
    /// Seconds east of UTC (`0` for [`Zone::Utc`], or the difference between local and UTC
    /// calendar fields for [`Zone::Local`]). Used by [`CalendarTm::pure_field`] for `%z`.
    #[cfg(any(windows, test))]
    utc_offset_secs: i32,
}

#[derive(Clone, Copy)]
enum Zone {
    Local,
    Utc,
}

#[cfg(any(windows, test))]
const WEEKDAYS_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
#[cfg(any(windows, test))]
const WEEKDAYS_LONG: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];
#[cfg(any(windows, test))]
const MONTHS_SHORT: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
#[cfg(any(windows, test))]
const MONTHS_LONG: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

#[cfg(any(windows, test))]
const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

#[cfg(any(windows, test))]
const fn days_in_year(year: i64) -> i64 {
    if is_leap_year(year) { 366 } else { 365 }
}

/// Proleptic Gregorian days before January 1 of `year` (relative to an arbitrary epoch).
#[cfg(any(windows, test))]
const fn days_before_year(year: i64) -> i64 {
    let y = year - 1;
    y * 365 + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400)
}

#[cfg(any(windows, test))]
fn tm_linear_secs(tm: &libc::tm) -> i64 {
    let year = i64::from(tm.tm_year) + 1900;
    let days = days_before_year(year) + i64::from(tm.tm_yday);
    days * 86_400 + i64::from(tm.tm_hour) * 3_600 + i64::from(tm.tm_min) * 60 + i64::from(tm.tm_sec)
}

/// ISO 8601 week-based year and week number (`1..=53`).
///
/// Every ISO week runs Monday (`1`) to Sunday (`7`) and belongs to the year containing its
/// Thursday (`4`).
#[cfg(any(windows, test))]
fn iso_week_date(year: i64, yday: i64, wday: i64) -> (i64, i64) {
    let iso_wday = if wday == 0 { 7 } else { wday };
    let thursday_yday = yday + (4 - iso_wday);
    if thursday_yday < 0 {
        let prev_year = year - 1;
        let prev_thursday = thursday_yday + days_in_year(prev_year);
        (prev_year, prev_thursday / 7 + 1)
    } else if thursday_yday >= days_in_year(year) {
        (year + 1, 1)
    } else {
        (year, thursday_yday / 7 + 1)
    }
}

impl CalendarTm {
    fn convert(time: &libc::time_t, zone: Zone) -> Result<libc::tm, StrftimeError> {
        // SAFETY: every field of `tm` is an integer or, on the platforms that carry `tm_zone`, a
        // raw pointer, so all-zero bytes are a valid value of it.
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        #[cfg(unix)]
        let converted = match zone {
            // SAFETY: both pointers are to locals that are live and exclusively ours for the call,
            // which reads one `time_t` and writes one `tm`. `localtime_r` may also read the `TZ`
            // environment variable without `std`'s environment lock; see `strftime_local`.
            Zone::Local => unsafe { !libc::localtime_r(time, &mut tm).is_null() },
            // SAFETY: both pointers are to locals that are live and exclusively ours for the call,
            // which reads one `time_t` and writes one UTC `tm`.
            Zone::Utc => unsafe { !libc::gmtime_r(time, &mut tm).is_null() },
        };
        #[cfg(windows)]
        let converted = match zone {
            // SAFETY: as above, with the Windows CRT's argument order (destination first). It
            // reports a time it cannot convert through its return value.
            Zone::Local => unsafe { libc::localtime_s(&mut tm, time) == 0 },
            // SAFETY: as above, converting `time` to UTC fields in `tm`.
            Zone::Utc => unsafe { libc::gmtime_s(&mut tm, time) == 0 },
        };
        if converted {
            Ok(tm)
        } else {
            Err(StrftimeError::Time)
        }
    }

    fn at(now: SystemTime, zone: Zone) -> Result<Self, StrftimeError> {
        // Whole seconds since the epoch, rounded toward the past on both sides of it.
        let secs = match now.duration_since(UNIX_EPOCH) {
            Ok(since) => i64::try_from(since.as_secs()).ok(),
            Err(before) => {
                let before = before.duration();
                i64::try_from(before.as_secs())
                    .ok()
                    .map(|secs| -secs - i64::from(before.subsec_nanos() > 0))
            }
        };
        // The C library's `time_t`, by inference from the call below: `i64` on the 64-bit targets
        // and narrower on some 32-bit ones, where this conversion is the range check.
        #[allow(
            clippy::useless_conversion,
            reason = "fires only where `time_t` is `i64`; elsewhere the conversion is the range check"
        )]
        let time = secs
            .and_then(|secs| secs.try_into().ok())
            .ok_or(StrftimeError::Time)?;
        let tm = Self::convert(&time, zone)?;
        #[cfg(any(windows, test))]
        let utc_offset_secs = match zone {
            Zone::Utc => 0,
            Zone::Local => {
                let utc = Self::convert(&time, Zone::Utc)?;
                let diff = tm_linear_secs(&tm) - tm_linear_secs(&utc);
                i32::try_from(diff).map_err(|_| StrftimeError::Time)?
            }
        };
        Ok(Self {
            tm,
            #[cfg(any(windows, test))]
            utc_offset_secs,
        })
    }

    /// Formats `%<conv>` via the C library's `strftime`.
    fn c_strftime_field(&self, conv: Conversion) -> Result<String, StrftimeError> {
        let format = [b'%', conv.0, SENTINEL, 0];
        let mut buf = [0u8; FIELD_CAPACITY];
        // SAFETY: `buf` is writable for the `buf.len()` bytes `strftime` is told it may use, NUL
        // included. `format` is NUL-terminated by its last element and holds no earlier NUL
        // (`conv.0` is one of `CONVERSIONS`). `self.tm` came from the C library's own time
        // conversion (see `CalendarTm`). On Unix `conv` is in the C99 set every supported libc
        // implements; on Windows this helper is only called for `%Z` (C89, supported on both
        // `msvcrt.dll` and UCRT), so the call cannot reach the CRT's invalid-parameter handler.
        let written = unsafe {
            strftime(
                buf.as_mut_ptr().cast(),
                buf.len(),
                format.as_ptr().cast(),
                &self.tm,
            )
        };
        field_text(conv, buf.get(..written).unwrap_or_default())
    }

    /// Pure-Rust C-locale formatter for every conversion in [`CONVERSIONS`] except `%Z`.
    #[cfg(any(windows, test))]
    fn pure_field(&self, conv: Conversion) -> Result<String, StrftimeError> {
        let tm = &self.tm;
        let year = i64::from(tm.tm_year) + 1900;
        let wday = usize::try_from(tm.tm_wday).ok();
        let mon = usize::try_from(tm.tm_mon).ok();
        let weekday_short = || {
            wday.and_then(|i| WEEKDAYS_SHORT.get(i).copied())
                .ok_or(StrftimeError::Time)
        };
        let weekday_long = || {
            wday.and_then(|i| WEEKDAYS_LONG.get(i).copied())
                .ok_or(StrftimeError::Time)
        };
        let month_short = || {
            mon.and_then(|i| MONTHS_SHORT.get(i).copied())
                .ok_or(StrftimeError::Time)
        };
        let month_long = || {
            mon.and_then(|i| MONTHS_LONG.get(i).copied())
                .ok_or(StrftimeError::Time)
        };
        let hour12 = || match tm.tm_hour % 12 {
            0 => 12,
            h => h,
        };
        let ampm = || if tm.tm_hour < 12 { "AM" } else { "PM" };

        let formatted = match conv.0 {
            b'a' => weekday_short()?.to_string(),
            b'A' => weekday_long()?.to_string(),
            b'b' | b'h' => month_short()?.to_string(),
            b'B' => month_long()?.to_string(),
            b'c' => format!(
                "{} {} {:2} {:02}:{:02}:{:02} {:04}",
                weekday_short()?,
                month_short()?,
                tm.tm_mday,
                tm.tm_hour,
                tm.tm_min,
                tm.tm_sec,
                year,
            ),
            b'C' => format!("{:02}", year.div_euclid(100)),
            b'd' => format!("{:02}", tm.tm_mday),
            b'D' | b'x' => format!(
                "{:02}/{:02}/{:02}",
                tm.tm_mon + 1,
                tm.tm_mday,
                year.rem_euclid(100),
            ),
            b'e' => format!("{:2}", tm.tm_mday),
            b'F' => format!("{:04}-{:02}-{:02}", year, tm.tm_mon + 1, tm.tm_mday),
            b'g' => {
                let (iso_year, _) =
                    iso_week_date(year, i64::from(tm.tm_yday), i64::from(tm.tm_wday));
                format!("{:02}", iso_year.rem_euclid(100))
            }
            b'G' => {
                let (iso_year, _) =
                    iso_week_date(year, i64::from(tm.tm_yday), i64::from(tm.tm_wday));
                format!("{iso_year:04}")
            }
            b'H' => format!("{:02}", tm.tm_hour),
            b'I' => format!("{:02}", hour12()),
            b'j' => format!("{:03}", tm.tm_yday + 1),
            b'm' => format!("{:02}", tm.tm_mon + 1),
            b'M' => format!("{:02}", tm.tm_min),
            b'n' => "\n".to_string(),
            b'p' => ampm().to_string(),
            b'r' => format!(
                "{:02}:{:02}:{:02} {}",
                hour12(),
                tm.tm_min,
                tm.tm_sec,
                ampm(),
            ),
            b'R' => format!("{:02}:{:02}", tm.tm_hour, tm.tm_min),
            b'S' => format!("{:02}", tm.tm_sec),
            b't' => "\t".to_string(),
            b'T' | b'X' => format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec),
            b'u' => {
                let iso_wday = if tm.tm_wday == 0 { 7 } else { tm.tm_wday };
                format!("{iso_wday}")
            }
            b'U' => format!("{:02}", (tm.tm_yday + 7 - tm.tm_wday) / 7),
            b'V' => {
                let (_, iso_week) =
                    iso_week_date(year, i64::from(tm.tm_yday), i64::from(tm.tm_wday));
                format!("{iso_week:02}")
            }
            b'w' => format!("{}", tm.tm_wday),
            b'W' => {
                let mon_wday = (tm.tm_wday + 6) % 7;
                format!("{:02}", (tm.tm_yday + 7 - mon_wday) / 7)
            }
            b'y' => format!("{:02}", year.rem_euclid(100)),
            b'Y' => format!("{year:04}"),
            b'z' => {
                let total_mins = self.utc_offset_secs / 60;
                let sign = if total_mins < 0 { '-' } else { '+' };
                let abs_mins = total_mins.unsigned_abs();
                format!("{sign}{:02}{:02}", abs_mins / 60, abs_mins % 60)
            }
            b'Z' => return self.c_strftime_field(conv),
            _ => return Err(StrftimeError::Conversion(format!("%{}", conv.char()))),
        };
        Ok(formatted)
    }

    /// What `%<conv>` formats to on this platform.
    fn field(&self, conv: Conversion) -> Result<String, StrftimeError> {
        #[cfg(unix)]
        {
            self.c_strftime_field(conv)
        }
        #[cfg(windows)]
        {
            self.pure_field(conv)
        }
    }
}

/// The text of one conversion's output, given what `strftime` wrote for it: `written` is empty
/// when the output did not fit, and otherwise ends with the sentinel.
fn field_text(conv: Conversion, written: &[u8]) -> Result<String, StrftimeError> {
    let field = written
        .strip_suffix(&[SENTINEL])
        .ok_or_else(|| StrftimeError::FieldTooLong(conv.char()))?;
    // A zone name is the one field that can be non-ASCII (the UCRT writes it in the ANSI code
    // page). It becomes prompt text, so bytes that are not UTF-8 are refused rather than replaced:
    // a `U+FFFD` in a prompt is a silent change to what the model reads.
    String::from_utf8(field.to_vec()).map_err(|_| StrftimeError::NotUtf8(conv.char()))
}

/// A numeric field without its padding, which is what `%-` asks for: `05` is `5`, ` 5` is `5`,
/// `00` is `0`.
fn unpadded(field: &str) -> &str {
    let digits = field.trim_start_matches(['0', ' ']);
    if digits.is_empty() && !field.is_empty() {
        &field[field.len() - 1..]
    } else {
        digits
    }
}

/// Formats `now`, in the machine's local time zone, by the `strftime` format `fmt`.
///
/// Accepted: literal text, `%%`, `%` followed by one of the C99 conversions that glibc, Apple's
/// libc and Microsoft's UCRT all implement (`aAbBcCdDeFgGhHIjmMnprRStTuUVwWxXyYzZ`; a test holds
/// this list to the set the function accepts), and `%-` (no padding) before one that writes a
/// single number. Anything else is an error, never a panic and never an abort. The work is
/// proportional to `fmt`'s length — one C library call per conversion — so a caller formatting
/// untrusted input bounds that length.
///
/// **Not the same string everywhere**: `%Z` is the zone's name as the C library has it — an
/// abbreviation such as `PST` on Unix, the system's localized long name on Windows, where it can
/// also make the call fail (see the module documentation). Every other conversion writes the same
/// text on every supported platform.
///
/// # Limitation: the environment must not be written while the zone is read
///
/// The C library takes the zone from the `TZ` environment variable, reading the process
/// environment directly and not under `std`'s environment lock. A `std::env::set_var` or
/// `remove_var` on another thread during that read is a data race, and this function cannot
/// prevent it: even though edition 2024 makes `set_var` `unsafe`, `std`'s lock is private. It
/// is the condition `set_var` itself documents — no other thread may be reading the environment
/// — seen from the reader's side.
///
/// When the read happens, and so how wide the window is and whether a later change to `TZ` is
/// seen, depends on the C library:
///
/// - **glibc** (run here, 2.44): the zone is read at the process's first local-time conversion
///   and is then fixed. A `setenv("TZ")` after it changes nothing for `localtime_r` or
///   `strftime`; only a `tzset` or `localtime` call, which nothing in this crate makes, takes
///   the new value. The window is that first read.
/// - **musl** (run here, the static libc of Rust's `x86_64-unknown-linux-musl` target; not a
///   target the project ships): a later `setenv("TZ")` is seen by the next `localtime_r`, so
///   every call reads the variable and every call is a window.
/// - **Apple's libc**: not checked. Assume the wider, musl-like window.
/// - **UCRT** (from its source, `ucrt/time/tzset.cpp`, not run): the zone is initialised once,
///   under the runtime's own lock, reading `TZ` through `_wgetenv_s`; later calls return early.
///   How that read interacts with a concurrent `std::env::set_var` was not checked.
///
/// It holds in this workspace because no production code mutates the process environment, which
/// `crates/infr-core/tests/no_env_mutation.rs` enforces across every crate's `src/` tree.
pub fn strftime_local(fmt: &str, now: SystemTime) -> Result<String, StrftimeError> {
    strftime_with(fmt, now, Zone::Local)
}

/// Formats `now` in UTC (`gmtime_r` / `gmtime_s`) by the `strftime` format `fmt`, using the same
/// conversion validation as [`strftime_local`].
///
/// On Windows, `struct tm` carries no timezone name field, so `%Z` still reflects the process's
/// local zone there (`%z` formats as `+0000` everywhere); callers formatting UTC timestamps should
/// write a literal `Z` (as [`utc_basic`] does).
pub fn strftime_utc(fmt: &str, now: SystemTime) -> Result<String, StrftimeError> {
    strftime_with(fmt, now, Zone::Utc)
}

/// Formats `now` in UTC as a basic ISO 8601 stamp without colons (`YYYYMMDDTHHMMSSZ`, e.g.
/// `20261221T081500Z`), which is safe in file names on Windows.
pub fn utc_basic(now: SystemTime) -> Result<String, StrftimeError> {
    strftime_utc("%Y%m%dT%H%M%SZ", now)
}

fn strftime_with(fmt: &str, now: SystemTime, zone: Zone) -> Result<String, StrftimeError> {
    let tm = CalendarTm::at(now, zone)?;
    let mut out = String::with_capacity(fmt.len());
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let first = chars.next();
        let (no_pad, second) = match first {
            Some('-') => (true, chars.next()),
            _ => (false, first),
        };
        if second == Some('%') && !no_pad {
            out.push('%');
            continue;
        }
        match second.and_then(Conversion::parse) {
            Some(conv) if !no_pad => out.push_str(&tm.field(conv)?),
            Some(conv) if conv.is_numeric() => out.push_str(unpadded(&tm.field(conv)?)),
            _ => {
                let mut text = String::from("%");
                text.extend(no_pad.then_some('-'));
                text.extend(second);
                return Err(StrftimeError::Conversion(text));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::time::Duration;

    /// 2024-07-05 12:00:00 UTC, a Friday: a single-digit day, for the padded fields.
    const NOON_UTC: Duration = Duration::from_secs(1_720_180_800);

    fn at_noon(fmt: &str) -> Result<String, StrftimeError> {
        strftime_local(fmt, UNIX_EPOCH + NOON_UTC)
    }

    /// Set in the child of [`fixed_zones_format_exactly`] to the zone it was started in.
    const ZONE_VAR: &str = "INFR_PLAT_LOCALTIME_TEST_ZONE";

    /// What every accepted conversion writes at [`NOON_UTC`] in a zone five and a half hours east
    /// of UTC, where it is 17:30 on the same Friday. `TZ` here is the POSIX form, whose sign is
    /// west-positive, with the three-letter name the UCRT's parser requires.
    const EAST_TZ: &str = "XXX-5:30";
    const EAST: &[(&str, &str)] = &[
        ("%a", "Fri"),
        ("%A", "Friday"),
        ("%b", "Jul"),
        ("%B", "July"),
        ("%c", "Fri Jul  5 17:30:00 2024"),
        ("%C", "20"),
        ("%d", "05"),
        ("%D", "07/05/24"),
        ("%e", " 5"),
        ("%F", "2024-07-05"),
        ("%g", "24"),
        ("%G", "2024"),
        ("%h", "Jul"),
        ("%H", "17"),
        ("%I", "05"),
        ("%j", "187"),
        ("%m", "07"),
        ("%M", "30"),
        ("%n", "\n"),
        ("%p", "PM"),
        ("%r", "05:30:00 PM"),
        ("%R", "17:30"),
        ("%S", "00"),
        ("%t", "\t"),
        ("%T", "17:30:00"),
        ("%u", "5"),
        ("%U", "26"),
        ("%V", "27"),
        ("%w", "5"),
        ("%W", "27"),
        ("%x", "07/05/24"),
        ("%X", "17:30:00"),
        ("%y", "24"),
        ("%Y", "2024"),
        ("%z", "+0530"),
        ("%Z", "XXX"),
        // The formats chat templates use, and the no-padding flag.
        ("%d %b %Y", "05 Jul 2024"),
        ("%B %d, %Y", "July 05, 2024"),
        ("%-d %B %Y, %-I:%M %p", "5 July 2024, 5:30 PM"),
        ("%-m/%-e/%-y %-H h, day %-j", "7/5/24 17 h, day 187"),
    ];

    /// Zones on the far side of midnight from UTC at [`NOON_UTC`]: the date is the LOCAL one.
    const FAR_EAST_TZ: &str = "YYY-13";
    const FAR_EAST: &[(&str, &str)] = &[("%F %T %z %Z", "2024-07-06 01:00:00 +1300 YYY")];
    const FAR_WEST_TZ: &str = "ZZZ12:30";
    const FAR_WEST: &[(&str, &str)] = &[("%F %T %z %Z", "2024-07-04 23:30:00 -1230 ZZZ")];

    const ZONES: &[(&str, &[(&str, &str)])] = &[
        (EAST_TZ, EAST),
        (FAR_EAST_TZ, FAR_EAST),
        (FAR_WEST_TZ, FAR_WEST),
    ];

    /// Runs the test named `name` in this module again, in a child process whose `TZ` is `tz`: the
    /// zone is process state that cannot be changed soundly once threads exist, so it is set
    /// before the child starts. The child finds `tz` in [`ZONE_VAR`] and is the half that compares.
    fn rerun_in_zone(name: &str, tz: &str) {
        let (_, tests) = module_path!()
            .split_once("::")
            .expect("a module path starts with the crate's name");
        let child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("{tests}::{name}"), "--nocapture"])
            .env("TZ", tz)
            .env(ZONE_VAR, tz)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&child.stdout);
        let stderr = String::from_utf8_lossy(&child.stderr);
        // Success alone would also be what a child that matched no test reports.
        assert!(
            child.status.success() && stdout.contains("1 passed"),
            "TZ={tz}: {}\n{stdout}\n{stderr}",
            child.status
        );
    }

    /// Exact output in known time zones.
    #[test]
    fn fixed_zones_format_exactly() {
        let Ok(zone) = std::env::var(ZONE_VAR) else {
            for (tz, _) in ZONES {
                rerun_in_zone("fixed_zones_format_exactly", tz);
            }
            return;
        };
        let (_, want) = ZONES
            .iter()
            .find(|(tz, _)| *tz == zone)
            .expect("the parent passes one of ZONES");
        let mut wrong: Vec<String> = want
            .iter()
            .filter_map(|&(fmt, want)| {
                let got = at_noon(fmt);
                (got.as_deref() != Ok(want)).then(|| format!("{fmt:?}: got {got:?}, want {want:?}"))
            })
            .collect();
        if zone == EAST_TZ {
            // The table has a row for every accepted conversion.
            for &conv in CONVERSIONS {
                let spec = format!("%{}", char::from(conv));
                if !want.iter().any(|(fmt, _)| *fmt == spec) {
                    wrong.push(format!("no row for {spec}"));
                }
            }
            // An instant before the epoch rounds toward the past, like one after it. Unix only:
            // the UCRT converts nothing before the epoch.
            #[cfg(unix)]
            {
                let got = strftime_local("%F %T", UNIX_EPOCH - Duration::from_millis(500));
                if got.as_deref() != Ok("1970-01-01 05:29:59") {
                    wrong.push(format!("half a second before the epoch: {got:?}"));
                }
            }
        }
        // UTC ignores `TZ` in every zone.
        if utc_basic(UNIX_EPOCH + NOON_UTC).as_deref() != Ok("20240705T120000Z") {
            wrong.push(format!(
                "utc_basic under {zone}: {:?}",
                utc_basic(UNIX_EPOCH + NOON_UTC)
            ));
        }
        assert!(wrong.is_empty(), "TZ={zone}\n{}", wrong.join("\n"));
    }

    /// A field that does not fit [`FIELD_CAPACITY`] is an error, not a truncated or empty string.
    /// Only glibc is known to take a zone name of any length from `TZ`, so only it runs this.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn an_overlong_zone_name_is_an_error() {
        if std::env::var(ZONE_VAR).is_err() {
            let tz = format!("<{}>0", "A".repeat(FIELD_CAPACITY));
            return rerun_in_zone("an_overlong_zone_name_is_an_error", &tz);
        }
        assert_eq!(at_noon("%Y %Z"), Err(StrftimeError::FieldTooLong('Z')));
        // The zone itself was understood: the other fields still format.
        assert_eq!(
            at_noon("%F %T %z").as_deref(),
            Ok("2024-07-05 12:00:00 +0000")
        );
    }

    /// In whatever zone this machine is in, noon UTC falls on that date or a neighbouring one, and
    /// the fields agree with the offset `%z` reports.
    #[test]
    fn the_local_date_is_within_a_day_of_utc() {
        let date = at_noon("%Y-%m-%d").unwrap();
        assert!(
            ["2024-07-04", "2024-07-05", "2024-07-06"].contains(&date.as_str()),
            "{date}"
        );
        let stamp = at_noon("%d %H %M %z").unwrap();
        let fields: Vec<&str> = stamp.split(' ').collect();
        let [day, hour, minute, offset] = fields[..] else {
            panic!("{stamp}");
        };
        let num = |s: &str| s.parse::<i64>().unwrap_or_else(|_| panic!("{stamp}"));
        let sign = if offset.starts_with('-') { -1 } else { 1 };
        let offset_minutes = sign * (num(&offset[1..3]) * 60 + num(&offset[3..5]));
        // Minutes since 2024-07-05 00:00 UTC, counted both ways.
        assert_eq!(
            (num(day) - 5) * 24 * 60 + num(hour) * 60 + num(minute),
            12 * 60 + offset_minutes,
            "{stamp}"
        );
    }

    #[test]
    fn literal_text_is_copied_untouched() {
        for (fmt, want) in [
            ("", ""),
            ("no conversions", "no conversions"),
            ("100%%", "100%"),
            ("%%Y", "%Y"),
            ("日付 \u{1F4C5} é", "日付 \u{1F4C5} é"),
            ("a\0b", "a\0b"),
        ] {
            assert_eq!(at_noon(fmt).as_deref(), Ok(want), "{fmt:?}");
        }
        // …around a conversion too.
        assert_eq!(at_noon("年\0%Y年").as_deref(), Ok("年\x002024年"));
    }

    /// Everything outside the accepted set is an error naming the offending text — including the
    /// glibc and chrono extensions, the modifiers, and a `%` with nothing after it.
    #[test]
    fn other_conversions_are_errors() {
        for (fmt, bad) in [
            ("%Q", "%Q"),
            ("%Y-%m-%q", "%q"),
            ("%", "%"),
            ("%Y%", "%"),
            ("%-", "%-"),
            ("%-%", "%-%"),
            ("%-b", "%-b"),
            ("%-Z", "%-Z"),
            ("%_d", "%_"),
            ("%0d", "%0"),
            ("%#d", "%#"),
            ("%Ey", "%E"),
            ("%Od", "%O"),
            ("%s", "%s"),
            ("%k", "%k"),
            ("%l", "%l"),
            ("%P", "%P"),
            ("%f", "%f"),
            ("%.3f", "%."),
            ("%v", "%v"),
            ("%+", "%+"),
            ("%:z", "%:"),
            ("%\0", "%\0"),
            ("%é", "%é"),
            ("%10Y", "%1"),
        ] {
            assert_eq!(
                at_noon(fmt),
                Err(StrftimeError::Conversion(bad.to_string())),
                "{fmt:?}"
            );
        }
    }

    /// The list the public documentation spells out is the accepted set.
    #[test]
    fn the_documented_conversions_are_the_accepted_ones() {
        assert_eq!(
            std::str::from_utf8(CONVERSIONS),
            Ok("aAbBcCdDeFgGhHIjmMnprRStTuUVwWxXyYzZ")
        );
        assert!(NUMERIC.iter().all(|conv| CONVERSIONS.contains(conv)));
    }

    #[test]
    fn unpadded_keeps_the_last_digit() {
        for (field, want) in [
            ("05", "5"),
            (" 5", "5"),
            ("15", "15"),
            ("007", "7"),
            ("00", "0"),
            ("0", "0"),
            ("2024", "2024"),
            ("", ""),
        ] {
            assert_eq!(unpadded(field), want, "{field:?}");
        }
    }

    /// What `strftime` wrote becomes text only if it ends with the sentinel and is UTF-8; the
    /// second is not reachable through the C library on this machine, so it is fed bytes here.
    #[test]
    fn a_field_is_its_bytes_before_the_sentinel() {
        let zone = Conversion::parse('Z').unwrap();
        assert_eq!(field_text(zone, b"CET.").as_deref(), Ok("CET"));
        assert_eq!(field_text(zone, b".").as_deref(), Ok(""));
        assert_eq!(
            field_text(zone, "Mitteleuropäische Zeit.".as_bytes()).as_deref(),
            Ok("Mitteleuropäische Zeit")
        );
        // The same name in Windows-1252, where `ä` is the single byte 0xE4.
        assert_eq!(
            field_text(zone, b"Mitteleurop\xE4ische Zeit."),
            Err(StrftimeError::NotUtf8('Z'))
        );
        assert_eq!(field_text(zone, b""), Err(StrftimeError::FieldTooLong('Z')));
        assert_eq!(
            field_text(zone, b"CET"),
            Err(StrftimeError::FieldTooLong('Z'))
        );
    }

    /// An instant the C library cannot convert is an error. Which instants those are differs: the
    /// UCRT refuses everything before the epoch, the Unix libraries a year that overflows `int`.
    #[test]
    fn an_unconvertible_time_is_an_error() {
        #[cfg(windows)]
        let unconvertible = UNIX_EPOCH - Duration::from_secs(86_400);
        #[cfg(unix)]
        let unconvertible = UNIX_EPOCH + Duration::from_secs(1 << 62);
        assert_eq!(
            strftime_local("%Y", unconvertible),
            Err(StrftimeError::Time)
        );
        assert_eq!(
            strftime_local("literal", unconvertible),
            Err(StrftimeError::Time)
        );
        assert_eq!(strftime_utc("%Y", unconvertible), Err(StrftimeError::Time));
    }

    #[test]
    fn utc_basic_formats_compact_stamp_without_colons() {
        assert_eq!(
            utc_basic(UNIX_EPOCH + NOON_UTC).as_deref(),
            Ok("20240705T120000Z")
        );
        assert_eq!(utc_basic(UNIX_EPOCH).as_deref(), Ok("19700101T000000Z"));
        let now_stamp = utc_basic(SystemTime::now()).expect("current system time formats");
        assert_eq!(now_stamp.len(), 16, "{now_stamp}");
        assert!(now_stamp.ends_with('Z'), "{now_stamp}");
        assert!(!now_stamp.contains(':'), "{now_stamp}");
        assert_eq!(
            strftime_utc("%F %T", UNIX_EPOCH + NOON_UTC).as_deref(),
            Ok("2024-07-05 12:00:00")
        );
        assert_eq!(
            strftime_utc("%z", UNIX_EPOCH + NOON_UTC).as_deref(),
            Ok("+0000")
        );
        assert_eq!(
            strftime_utc("%Q", UNIX_EPOCH + NOON_UTC),
            Err(StrftimeError::Conversion("%Q".to_string()))
        );
    }

    /// Converts a proleptic Gregorian UTC civil date-time to a `SystemTime`.
    fn utc_system_time(
        year: i64,
        month: i64,
        day: i64,
        hour: i64,
        min: i64,
        sec: i64,
    ) -> SystemTime {
        const MONTH_OFFSETS: [i64; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
        let yday = MONTH_OFFSETS[(month - 1) as usize]
            + i64::from(month > 2 && is_leap_year(year))
            + (day - 1);
        let days = (days_before_year(year) + yday) - days_before_year(1970);
        let secs = days * 86_400 + hour * 3_600 + min * 60 + sec;
        if secs >= 0 {
            UNIX_EPOCH + Duration::from_secs(secs as u64)
        } else {
            UNIX_EPOCH - Duration::from_secs(secs.unsigned_abs())
        }
    }

    /// Cross-platform check of leap day, midnight/noon, and ISO week-year boundaries via UTC.
    #[test]
    fn utc_formats_leap_days_clock_boundaries_and_iso_weeks() {
        for (time, fmt, want) in [
            (
                utc_system_time(2000, 2, 29, 0, 0, 0),
                "%F %H:%M:%S %I:%M:%S %p %r %j",
                "2000-02-29 00:00:00 12:00:00 AM 12:00:00 AM 060",
            ),
            (
                utc_system_time(2024, 2, 29, 12, 0, 0),
                "%F %H %I %p %r %j %e",
                "2024-02-29 12 12 PM 12:00:00 PM 060 29",
            ),
            (
                utc_system_time(2024, 3, 1, 0, 5, 9),
                "%F %e %d %j %c",
                "2024-03-01  1 01 061 Fri Mar  1 00:05:09 2024",
            ),
            (
                utc_system_time(2020, 12, 31, 23, 59, 59),
                "%G-%g-W%V-%u %w %U %W",
                "2020-20-W53-4 4 52 52",
            ),
            (
                utc_system_time(2021, 1, 1, 0, 0, 0),
                "%G-%g-W%V-%u %w %U %W",
                "2020-20-W53-5 5 00 00",
            ),
            (
                utc_system_time(2019, 12, 30, 12, 0, 0),
                "%G-%g-W%V-%u %w %U %W",
                "2020-20-W01-1 1 52 52",
            ),
        ] {
            assert_eq!(strftime_utc(fmt, time).as_deref(), Ok(want), "{fmt:?}");
        }
    }

    /// Compares [`CalendarTm::pure_field`] byte-for-byte against Unix `libc::strftime` for every
    /// accepted conversion except `%Z` across leap years (1900, 2000, 2024), ISO 8601 week-year
    /// boundaries (Dec 28–Jan 5 across 2015..=2027), midnight/noon, single-digit days, and all 12
    /// months.
    #[cfg(unix)]
    #[test]
    fn pure_formatter_matches_unix_strftime_exhaustively() {
        let mut instants: Vec<(&str, SystemTime)> = vec![
            // 1900 (non-leap century), 2000 (leap century), 2023 (common), 2024 (leap).
            (
                "1900-02-28 23:59:59",
                utc_system_time(1900, 2, 28, 23, 59, 59),
            ),
            ("1900-03-01 00:00:00", utc_system_time(1900, 3, 1, 0, 0, 0)),
            (
                "2000-02-28 12:00:00",
                utc_system_time(2000, 2, 28, 12, 0, 0),
            ),
            ("2000-02-29 00:00:00", utc_system_time(2000, 2, 29, 0, 0, 0)),
            (
                "2000-02-29 23:59:59",
                utc_system_time(2000, 2, 29, 23, 59, 59),
            ),
            ("2000-03-01 00:00:00", utc_system_time(2000, 3, 1, 0, 0, 0)),
            (
                "2023-02-28 23:59:59",
                utc_system_time(2023, 2, 28, 23, 59, 59),
            ),
            ("2023-03-01 00:00:00", utc_system_time(2023, 3, 1, 0, 0, 0)),
            (
                "2024-02-28 12:00:00",
                utc_system_time(2024, 2, 28, 12, 0, 0),
            ),
            (
                "2024-02-29 12:00:00",
                utc_system_time(2024, 2, 29, 12, 0, 0),
            ),
            ("2024-03-01 00:00:00", utc_system_time(2024, 3, 1, 0, 0, 0)),
            // Midnight, noon, AM/PM edges, single-digit and double-digit days.
            ("2024-07-01 00:00:00", utc_system_time(2024, 7, 1, 0, 0, 0)),
            ("2024-07-02 00:30:00", utc_system_time(2024, 7, 2, 0, 30, 0)),
            ("2024-07-03 01:05:09", utc_system_time(2024, 7, 3, 1, 5, 9)),
            (
                "2024-07-04 11:59:59",
                utc_system_time(2024, 7, 4, 11, 59, 59),
            ),
            ("2024-07-05 12:00:00", utc_system_time(2024, 7, 5, 12, 0, 0)),
            (
                "2024-07-06 12:30:00",
                utc_system_time(2024, 7, 6, 12, 30, 0),
            ),
            ("2024-07-07 13:05:09", utc_system_time(2024, 7, 7, 13, 5, 9)),
            (
                "2024-07-09 23:59:59",
                utc_system_time(2024, 7, 9, 23, 59, 59),
            ),
            (
                "2024-07-10 15:45:00",
                utc_system_time(2024, 7, 10, 15, 45, 0),
            ),
        ];
        // All 12 months on single-digit day 5.
        let mut owned: Vec<(String, SystemTime)> = Vec::new();
        for month in 1..=12 {
            owned.push((
                format!("2024-{month:02}-05 09:08:07"),
                utc_system_time(2024, month, 5, 9, 8, 7),
            ));
        }
        // ISO 8601 week-year boundaries: Dec 28..=31 and Jan 1..=5 across 2015..=2027 (covers all
        // 7 weekdays, leap years, and 52- vs 53-week ISO years).
        for year in 2015..=2027 {
            for day in 28..=31 {
                owned.push((
                    format!("{year}-12-{day:02} 12:00:00"),
                    utc_system_time(year, 12, day, 12, 0, 0),
                ));
            }
            for day in 1..=5 {
                owned.push((
                    format!("{}-01-{day:02} 12:00:00", year + 1),
                    utc_system_time(year + 1, 1, day, 12, 0, 0),
                ));
            }
        }
        for (label, time) in &owned {
            instants.push((label.as_str(), *time));
        }

        for &(label, time) in &instants {
            for zone in [Zone::Utc, Zone::Local] {
                let tm = CalendarTm::at(time, zone).unwrap();
                for &byte in CONVERSIONS {
                    if byte == b'Z' {
                        continue;
                    }
                    let conv = Conversion(byte);
                    let pure = tm.pure_field(conv);
                    let libc = tm.c_strftime_field(conv);
                    assert_eq!(
                        pure,
                        libc,
                        "mismatch for %{} at {label} ({:?})",
                        conv.char(),
                        zone as u8
                    );
                }
            }
        }
    }

    /// Verifies [`CalendarTm::pure_field`] (especially `%z` and date rollover across year and leap
    /// boundaries) byte-for-byte against Unix `libc::strftime` under zero, positive, negative,
    /// half-hour, and 45-minute UTC offsets.
    #[cfg(unix)]
    #[test]
    fn pure_formatter_matches_unix_strftime_across_offsets() {
        const OFFSET_ZONES: &[(&str, &str)] = &[
            ("UTC0", "+0000"),
            ("XXX-5:30", "+0530"),
            ("ZZZ12:30", "-1230"),
            ("YYY-13", "+1300"),
            ("WWW8", "-0800"),
            ("VVV-5:45", "+0545"),
        ];
        let Ok(zone) = std::env::var(ZONE_VAR) else {
            for &(tz, _) in OFFSET_ZONES {
                rerun_in_zone("pure_formatter_matches_unix_strftime_across_offsets", tz);
            }
            return;
        };
        let &(_, want_z) = OFFSET_ZONES
            .iter()
            .find(|(tz, _)| *tz == zone)
            .expect("the parent passes one of OFFSET_ZONES");

        let instants = [
            utc_system_time(2024, 7, 5, 12, 0, 0),
            utc_system_time(2024, 12, 31, 23, 0, 0),
            utc_system_time(2025, 1, 1, 1, 0, 0),
            utc_system_time(2024, 2, 29, 23, 30, 0),
            utc_system_time(2024, 3, 1, 0, 30, 0),
        ];
        for time in instants {
            let tm = CalendarTm::at(time, Zone::Local).unwrap();
            assert_eq!(
                tm.pure_field(Conversion(b'z')).as_deref(),
                Ok(want_z),
                "TZ={zone}"
            );
            for &byte in CONVERSIONS {
                if byte == b'Z' {
                    continue;
                }
                let conv = Conversion(byte);
                assert_eq!(
                    tm.pure_field(conv),
                    tm.c_strftime_field(conv),
                    "TZ={zone}, %{}",
                    conv.char()
                );
            }
        }
    }
}
