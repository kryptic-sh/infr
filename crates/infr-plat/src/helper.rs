//! This program, run again as a helper process whose end the caller survives: how to start one, and
//! what the helper does first to confine itself.

use std::io;
use std::process::Command;

/// The environment a helper keeps: where the libraries of the program are and the local time zone.
const KEPT_VARIABLES: &[&str] = &[
    "TZ",
    "TZDIR",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    #[cfg(windows)]
    "PATH",
    #[cfg(windows)]
    "SystemRoot",
];

/// A command that runs this program again, apart from the terminal: a Ctrl-C meant for the caller
/// does not reach the helper, and on Windows it opens no console window. The helper gets none of
/// the caller's other variables, which can hold keys it has no use for.
pub fn command() -> io::Result<Command> {
    let mut cmd = Command::new(own_program()?);
    cmd.env_clear();
    cmd.envs(
        KEPT_VARIABLES
            .iter()
            .filter_map(|name| Some((name, std::env::var_os(name)?))),
    );
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(windows::Win32::System::Threading::CREATE_NO_WINDOW.0);
    }
    Ok(cmd)
}

/// The program this process runs, even when an upgrade has since replaced the file.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "the lookup can fail on every other platform"
)]
fn own_program() -> io::Result<std::path::PathBuf> {
    Ok("/proc/self/exe".into())
}

/// The path this process was started from. After an upgrade it names the new file, so a caller
/// whose helper must match it checks the version.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn own_program() -> io::Result<std::path::PathBuf> {
    std::env::current_exe()
}

/// Name this process in the system's process list, which on Linux calls one [`command`] started
/// `exe`. Called on the main thread; Linux keeps the first 15 bytes. Elsewhere a helper goes by the
/// name of its program, and this does nothing.
pub fn name_process(name: &std::ffi::CStr) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: the call only reads `name`, a live string that ends in a NUL.
    unsafe {
        libc::prctl(libc::PR_SET_NAME, name.as_ptr());
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = name;
}

/// Make this process one that may crash: it writes no core dump and shows no crash dialog, and on
/// Linux the kernel ends it before any other process when the machine runs out of memory.
///
/// Best effort: what the system refuses is left as it was.
pub fn expect_crashes() {
    // The highest score there is. A process may always raise its own, but it can no longer open
    // this file once it is not dumpable, so this comes first.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    std::fs::write("/proc/self/oom_score_adj", "1000").ok();
    #[cfg(unix)]
    forbid_core_dump();
    #[cfg(windows)]
    {
        use windows::Win32::System::Diagnostics::Debug::{
            SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SetErrorMode,
        };
        // SAFETY: sets flags of this process; no pointers.
        unsafe { SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX) };
    }
}

/// Linux hands a core to a crash collector whatever the limit on its size, 0 included, but for a
/// limit of one byte (the kernel's `fs/coredump.c`), which is also too small for a file. A process
/// started with a hard limit of 0 may not raise it to that one byte, so it is made not dumpable
/// instead: only then, since that also closes its `/proc` files to its own user.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn forbid_core_dump() {
    const NOT_DUMPABLE: libc::c_ulong = 0;
    if limit_core(1).is_err() {
        // SAFETY: sets a flag of this process; no pointers.
        unsafe { libc::prctl(libc::PR_SET_DUMPABLE, NOT_DUMPABLE) };
    }
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
fn forbid_core_dump() {
    // Lowering a limit is always allowed.
    limit_core(0).ok();
}

/// Set the soft and the hard limit on the size of this process's core dump.
#[cfg(unix)]
fn limit_core(max_bytes: libc::rlim_t) -> io::Result<()> {
    let limit = libc::rlimit {
        rlim_cur: max_bytes,
        rlim_max: max_bytes,
    };
    // SAFETY: `limit` is a live `rlimit`, which the call only reads.
    if unsafe { libc::setrlimit(libc::RLIMIT_CORE, &limit) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// End this process, or fail its allocations, once it takes more than `max_bytes` of memory. For
/// good: a helper calls it once, and does its work inside [`MemoryCap::during`].
///
/// **Linux** caps the address space, thread stacks and mapped files included, and **Windows** the
/// committed memory (a job object of its own): an allocation past the cap fails, which a Rust
/// allocation answers by aborting. **macOS** accepts such a limit without keeping to it, so there,
/// and on the other Unixes, a thread ends the process past the cap: [`memory_used`] is checked
/// every few milliseconds during the work.
/// Elsewhere `ErrorKind::Unsupported`.
pub fn cap_memory(max_bytes: u64) -> io::Result<MemoryCap> {
    cap_memory_os(max_bytes)
}

/// The cap [`cap_memory`] put on this process.
pub struct MemoryCap {
    #[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
    watch: watch::Watch,
}

impl MemoryCap {
    /// Do `work` under the cap. A process that is idle outside it wakes for no check.
    pub fn during<T>(&self, work: impl FnOnce() -> T) -> T {
        #[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
        let _working = self.watch.working();
        work()
    }
}

/// The memory this process holds now: resident on Linux, the footprint Activity Monitor shows on
/// macOS, committed on Windows. The other Unixes only tell the most it has ever been resident.
pub fn memory_used() -> io::Result<u64> {
    memory_used_os()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn memory_used_os() -> io::Result<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm")?;
    // Sizes in pages: total, then resident.
    let resident: u64 = statm
        .split_whitespace()
        .nth(1)
        .and_then(|pages| pages.parse().ok())
        .ok_or(io::ErrorKind::InvalidData)?;
    // SAFETY: no pointers.
    let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_bytes = u64::try_from(page_bytes).map_err(|_| io::Error::last_os_error())?;
    Ok(resident * page_bytes)
}

#[cfg(target_vendor = "apple")]
fn memory_used_os() -> io::Result<u64> {
    // SAFETY: `rusage_info_v4` is plain integers, for which all zeros is a value.
    let mut usage: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a live out-parameter of the layout its flavor names; the process is this
    // one.
    let failed = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            (&raw mut usage).cast(),
        )
    };
    if failed != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(usage.ri_phys_footprint)
}

#[cfg(all(
    unix,
    not(any(target_os = "linux", target_os = "android", target_vendor = "apple"))
))]
fn memory_used_os() -> io::Result<u64> {
    /// The unit of `ru_maxrss`.
    const KIB: u64 = 1024;
    // SAFETY: `rusage` is plain integers, for which all zeros is a value.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a live out-parameter.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(u64::try_from(usage.ru_maxrss).unwrap_or(0) * KIB)
}

#[cfg(windows)]
fn memory_used_os() -> io::Result<u64> {
    use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows::Win32::System::Threading::GetCurrentProcess;

    let mut counters = PROCESS_MEMORY_COUNTERS_EX {
        cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
        ..Default::default()
    };
    // SAFETY: the call takes the extended layout when `cb` is its size, and `counters` is live.
    unsafe {
        GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut counters).cast(), counters.cb)?;
    }
    Ok(counters.PrivateUsage as u64)
}

#[cfg(not(any(unix, windows)))]
fn memory_used_os() -> io::Result<u64> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn cap_memory_os(max_bytes: u64) -> io::Result<MemoryCap> {
    let max = libc::rlim_t::try_from(max_bytes).unwrap_or(libc::rlim_t::MAX);
    // A lower limit the process was started with stays.
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a live out-parameter.
    if unsafe { libc::getrlimit(libc::RLIMIT_AS, &mut limit) } != 0 {
        return Err(io::Error::last_os_error());
    }
    limit.rlim_cur = limit.rlim_cur.min(max);
    limit.rlim_max = limit.rlim_max.min(max);
    // SAFETY: `limit` is a live `rlimit`, which the call only reads.
    if unsafe { libc::setrlimit(libc::RLIMIT_AS, &limit) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(MemoryCap {})
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
fn cap_memory_os(max_bytes: u64) -> io::Result<MemoryCap> {
    let watch = watch::Watch::start(max_bytes)?;
    Ok(MemoryCap { watch })
}

/// The cap where the system keeps to none: built for the tests on every Unix.
#[cfg(all(unix, any(test, not(any(target_os = "linux", target_os = "android")))))]
mod watch {
    use std::io;
    use std::sync::{Arc, Condvar, Mutex, MutexGuard};
    use std::time::Duration;

    use super::memory_used;

    const CHECK_INTERVAL: Duration = Duration::from_millis(5);

    /// A thread that ends this process once it uses too much memory, while there is work.
    pub(super) struct Watch(Arc<Work>);

    #[derive(Default)]
    struct Work {
        under_way: Mutex<bool>,
        begun: Condvar,
    }

    impl Work {
        fn under_way(&self) -> MutexGuard<'_, bool> {
            self.under_way
                .lock()
                .expect("nothing panics while this lock is held")
        }
    }

    impl Watch {
        pub(super) fn start(max_bytes: u64) -> io::Result<Self> {
            memory_used()?;
            let work = Arc::new(Work::default());
            let watched = Arc::clone(&work);
            std::thread::Builder::new()
                .name("memory-cap".into())
                .spawn(move || {
                    loop {
                        let idle = watched.under_way();
                        let under_way = watched
                            .begun
                            .wait_while(idle, |under_way| !*under_way)
                            .expect("nothing panics while this lock is held");
                        drop(under_way);
                        if !memory_used().is_ok_and(|used| used <= max_bytes) {
                            std::process::abort();
                        }
                        std::thread::sleep(CHECK_INTERVAL);
                    }
                })?;
            Ok(Self(work))
        }

        /// Watch until what this returns is dropped.
        pub(super) fn working(&self) -> Working<'_> {
            *self.0.under_way() = true;
            self.0.begun.notify_one();
            Working(&self.0)
        }
    }

    pub(super) struct Working<'a>(&'a Work);

    impl Drop for Working<'_> {
        fn drop(&mut self) {
            *self.0.under_way() = false;
        }
    }
}

#[cfg(windows)]
fn cap_memory_os(max_bytes: u64) -> io::Result<MemoryCap> {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };
    use windows::Win32::System::Threading::GetCurrentProcess;

    // SAFETY: no attributes and no name.
    let job = unsafe { CreateJobObjectW(None, windows::core::PCWSTR::null()) }?;
    // The job outlives this handle: it lasts as long as a process is in it.
    // SAFETY: the handle was just created, and nothing else owns it.
    let _owner = unsafe { OwnedHandle::from_raw_handle(job.0) };
    let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    info.ProcessMemoryLimit = usize::try_from(max_bytes).unwrap_or(usize::MAX);
    // SAFETY: `job` is live, and `info` is of the type and size its information class names.
    unsafe {
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&raw const info).cast(),
            size_of_val(&info) as u32,
        )?;
        AssignProcessToJobObject(job, GetCurrentProcess())?;
    }
    Ok(MemoryCap {})
}

#[cfg(not(any(unix, windows)))]
fn cap_memory_os(_max_bytes: u64) -> io::Result<MemoryCap> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(all(test, any(unix, windows)))]
mod tests {
    use super::*;
    use std::process::{ExitStatus, Stdio};

    const CAP_BYTES: u64 = 512 << 20;

    /// Run `test` again in a helper process, which [`told`] gives `number`.
    fn run_as_helper(test: &str, number: u64) -> ExitStatus {
        command()
            .expect("this test binary")
            .args(["--exact", &format!("helper::tests::{test}"), "--nocapture"])
            .env("INFR_TEST_PLAT_HELPER_NUMBER", number.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("run the helper")
    }

    /// What this process was given, if it is the helper of a test.
    fn told() -> Option<u64> {
        let number = std::env::var("INFR_TEST_PLAT_HELPER_NUMBER").ok()?;
        Some(number.parse().expect("the parent wrote a number"))
    }

    /// Allocate `bytes` and hold them for long enough that a watch looks several times.
    fn hold(bytes: u64) {
        let block = vec![1u8; bytes.try_into().expect("a size of memory")];
        std::hint::black_box(&block);
        std::thread::sleep(std::time::Duration::from_millis(200));
    }

    #[test]
    fn a_helper_past_its_memory_cap_ends_and_one_under_it_does_not() {
        const TEST: &str = "a_helper_past_its_memory_cap_ends_and_one_under_it_does_not";
        if let Some(bytes) = told() {
            expect_crashes();
            let cap = cap_memory(CAP_BYTES).expect("cap this process");
            cap.during(|| hold(bytes));
            std::process::exit(0);
        }
        assert!(run_as_helper(TEST, CAP_BYTES / 8).success());
        assert!(!run_as_helper(TEST, CAP_BYTES * 2).success());
    }

    /// The way macOS is capped, on every Unix the tests run on. A second piece of work is watched
    /// like the first.
    #[cfg(unix)]
    #[test]
    fn the_memory_watch_ends_a_helper_past_the_cap_only() {
        const TEST: &str = "the_memory_watch_ends_a_helper_past_the_cap_only";
        if let Some(bytes) = told() {
            expect_crashes();
            let watch = watch::Watch::start(CAP_BYTES).expect("watch this process");
            for bytes in [0, bytes] {
                let _working = watch.working();
                hold(bytes);
            }
            std::process::exit(0);
        }
        assert!(run_as_helper(TEST, CAP_BYTES / 8).success());
        assert!(!run_as_helper(TEST, CAP_BYTES * 2).success());
    }

    #[cfg(unix)]
    #[test]
    fn the_memory_watch_sleeps_while_there_is_no_work() {
        const TEST: &str = "the_memory_watch_sleeps_while_there_is_no_work";
        if let Some(bytes) = told() {
            let watch = watch::Watch::start(CAP_BYTES).expect("watch this process");
            {
                let _working = watch.working();
                hold(0);
            }
            hold(bytes);
            std::process::exit(0);
        }
        assert!(run_as_helper(TEST, CAP_BYTES * 2).success());
    }

    #[test]
    fn the_memory_used_follows_what_is_held() {
        const TEST: &str = "the_memory_used_follows_what_is_held";
        const BLOCK_BYTES: u64 = 256 << 20;
        // In a process where no other test allocates.
        if told().is_some() {
            let before = memory_used().expect("measure this process");
            let block = vec![1u8; BLOCK_BYTES as usize];
            std::hint::black_box(&block);
            let held = memory_used().expect("measure this process");
            assert!(held >= before + BLOCK_BYTES / 2, "{before} then {held}");
            drop(block);
            let after = memory_used().expect("measure this process");
            // Where only the peak is known it stays.
            if cfg!(any(target_os = "linux", windows)) {
                assert!(after < before + BLOCK_BYTES / 2, "{before} then {after}");
            }
            std::process::exit(0);
        }
        assert!(run_as_helper(TEST, 0).success());
    }

    /// Also one that may not set the limit which keeps a crash collector out. It shows only where
    /// the system has a collector or writes core files.
    #[cfg(unix)]
    #[test]
    fn a_helper_that_crashes_dumps_no_core() {
        use std::os::unix::process::ExitStatusExt;
        const TEST: &str = "a_helper_that_crashes_dumps_no_core";
        const HARD_LIMIT_OF_0: u64 = 1;
        if let Some(case) = told() {
            if case == HARD_LIMIT_OF_0 {
                limit_core(0).expect("lower the limit");
            }
            expect_crashes();
            #[cfg(any(target_os = "linux", target_os = "android"))]
            assert_eq!(
                std::fs::read_to_string("/proc/self/oom_score_adj").unwrap(),
                "1000\n"
            );
            std::process::abort();
        }
        for case in [0, HARD_LIMIT_OF_0] {
            let status = run_as_helper(TEST, case);
            assert_eq!(status.signal(), Some(libc::SIGABRT), "{status}");
            assert!(!status.core_dumped(), "{status}, case {case}");
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn a_helper_goes_by_the_name_it_takes() {
        const TEST: &str = "a_helper_goes_by_the_name_it_takes";
        if told().is_some() {
            // The harness runs a test on a thread, and the name is its caller's.
            name_process(c"some-helper");
            let name = std::fs::read_to_string("/proc/thread-self/comm").unwrap();
            assert_eq!(name, "some-helper\n");
            std::process::exit(0);
        }
        assert!(run_as_helper(TEST, 0).success());
    }
}
