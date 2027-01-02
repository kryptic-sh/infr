//! `infr-plat` — the platform seam.
//!
//! One capability per module, each with an arm per operating system, so the OS-specific surface
//! of the workspace is a single crate a reviewer can read end to end. Everything here answers the
//! same shape of question: *how do I spell this on the host I was compiled for?* — a file lock, a
//! positioned read, the amount of memory left, whether a pid is alive.
//!
//! **A leaf, deliberately.** `infr-plat` depends on no other `infr-*` crate and must not grow
//! one: the signal handler takes its shutdown latch as a `fn` pointer rather than calling into
//! `infr-core` precisely so this stays true. Nothing here knows about tensors, backends or
//! models.
//!
//! **Not a hardware abstraction layer.** GPU backends plug in through
//! `infr_core::backend::Backend`; `infr-metal` is a backend and stays where it is. This crate is
//! about the OS, not the device.
//!
//! # What is NOT unified
//!
//! Giving two different guarantees one signature is how "unsupported here" arrives as "passed",
//! so where the platforms genuinely differ, the difference is in the API or in the doc comment
//! rather than sanded off:
//!
//! - [`mem::available`] is clamped by the cgroup limit on Linux and by the Job Object limit on
//!   Windows, and is host-wide on macOS — [`mem::Available`] reports which, because sizing an
//!   arena from an unclamped figure inside a container is an OOM kill.
//! - [`lock::FileLock`] is advisory on Unix and mandatory on Windows. It promises the weaker of
//!   the two.
//! - [`localtime::strftime_local`] writes `%Z` as the C library names the zone, which is not the
//!   same string on every platform.
//! - [`proc::pid_alive`] answers `true` on a platform with no probe — losing a tripwire rather
//!   than misreporting a live process as dead.
//! - [`helper::cap_memory`] fails an allocation past the cap on Linux and Windows, and ends the
//!   process shortly after it is passed on macOS.
//! - [`socket::activated_listener`] imports one systemd listener on Linux. Off Linux, a
//!   `LISTEN_PID` that names this process is an error, not `Ok(None)`.

pub mod cache;
pub mod cpu;
pub mod fileio;
pub mod helper;
pub mod host;
pub mod link;
pub mod load;
pub mod localtime;
pub mod lock;
pub mod mem;
pub mod paths;
pub mod persist;
pub mod proc;
pub mod signal;
pub mod socket;
#[cfg(unix)]
pub mod socket_file;
pub mod stdin;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
#[cfg(windows)]
pub mod wddm;
