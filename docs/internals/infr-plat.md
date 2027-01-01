# `infr-plat` — the platform seam

**Landed.** This file is what remains binding after the plan shipped; the design
argument that produced it is in the commit range `577328e..be1870c`.

## The rule

`infr-plat` owns every place the workspace touches an operating system directly.
Nothing else may depend on `libc` or on the `windows` crate.

That is enforced, not asked for: `crates/infr-plat/tests/platform_seam.rs` reads
every crate's manifest and fails on a new edge, naming the crate. There is one
allow-listed exception, `infr-vulkan`, with its reason in the list — see
[`vulkan-sharing-on-windows`](../backlog/vulkan-sharing-on-windows.md).

New platform work goes in a module here, with an arm per platform and a test
that runs on the dev box. The crate is a **leaf**: it depends on no other
`infr-*` crate, which is why `signal::install_handlers` takes its shutdown latch
as a `fn(i32) -> bool` instead of calling `infr_core::shutdown` directly. Keep
it that way.

## What it owns

| module      | capability                                      |
| ----------- | ----------------------------------------------- |
| `cache`     | data-cache sizes and sharing per level          |
| `cpu`       | physical core count, compute-thread placement   |
| `fileio`    | positioned reads and writes                     |
| `helper`    | this program as a helper process, and its cap   |
| `host`      | OS/kernel version and CPU model                 |
| `link`      | the content-addressed store's link step         |
| `load`      | 1-minute system load average                    |
| `localtime` | `strftime` over local and UTC time              |
| `lock`      | an exclusive, crash-safe file lock              |
| `mem`       | committable host memory, mapped-page residency  |
| `paths`     | config / cache / home directory resolution      |
| `persist`   | crash-safe file commits (replace and exclusive) |
| `proc`      | process liveness and headless spawn options     |
| `signal`    | `SIGINT` / `SIGTERM`, or the local equivalent   |
| `stdin`     | an interruptible byte read from fd 0            |

`cache` reads the OS's report on each OS that has one: Windows
(`GetLogicalProcessorInformationEx`), Linux (the sysfs walk under
`/sys/devices/system/cpu`) and macOS (`sysctlbyname`: per performance level on
Apple silicon, `hw.cacheconfig` on Intel Macs). Elsewhere, where the OS answers
nothing usable, and on 32-bit Windows (the record layout it reads is 64-bit), it
tries CPUID on x86 and then a fallback. The Linux sysfs walk is tested against a
fixture tree on every platform. The macOS reading is tested against recorded M1
and Intel Mac values on every platform (`macos_sysctl_values_read`).
`this_host_reports_its_caches` checks the live host on Windows, Linux and macOS:
against real sysfs on CI's Linux jobs, and on the `macos` job (a one-level
Apple-silicon guest, its L2 shared by its 3 processors).

## What must not be sanded off

The recurring failure here is giving two different guarantees one signature, so
that "not supported on this platform" arrives at a caller as "passed". Each live
case is documented at its definition rather than smoothed over:

- **`mem::available`** is clamped by the cgroup limit on Linux and by the
  process's Job Object limit on Windows, and is **host-wide on macOS**
  (`host_statistics64`; macOS has no per-process commit limit to clamp by).
  `Available::source` carries which, because sizing an arena from an unclamped
  figure inside a container is an OOM kill.
- **`helper::cap_memory`** makes an allocation past the cap fail on Linux
  (`RLIMIT_AS`, address space) and Windows (a job object's `ProcessMemoryLimit`,
  commit). macOS accepts `RLIMIT_AS` without keeping to it, so there a thread
  ends the process past the cap: the process's footprint (`proc_pid_rusage`) is
  checked every few milliseconds while there is work
  (`helper::MemoryCap::during`), and never while idle. That thread's tests run
  on every Unix. `helper::command` clears the environment but for the library
  paths and the time zone, and keeps the file descriptors the caller was itself
  given to pass on (`gatr`'s lock is one).
- **`lock::FileLock`** is advisory on Unix (`flock`) and mandatory on Windows
  (`LockFileEx`). It promises the weaker of the two; a caller written against
  the stronger one would work on Windows and quietly do nothing on Linux.
- **`mem::release_mapped`** and **`mem::resident_bytes`** are implemented on
  Windows (`VirtualUnlock`, `QueryWorkingSetEx`) and Linux
  (`madvise(MADV_DONTNEED)`, `/proc/self/pagemap`) and answer
  `ErrorKind::Unsupported` everywhere else, macOS included. `release_mapped` is
  `unsafe`: on Linux `MADV_DONTNEED` discards private pages (anonymous memory
  reads back as zeros, a copy-on-write page loses its writes), so it is sound
  only on a file mapping with no private modification, which
  `infr_gguf::TensorBytes::release_resident` is the safe way to name.
- **`localtime::strftime_local`** writes `%Z` as the C library names the zone:
  an abbreviation on Unix, the system's localized long name on Windows, where a
  name that is not UTF-8 in the ANSI code page makes the call an error
  ([`windows-unverified`](../backlog/windows-unverified.md)). Every other
  conversion it accepts writes the same "C" locale text everywhere: on Unix
  through `libc::strftime`, and on Windows through a pure-Rust formatter over
  the calendar fields returned by `localtime_s` / `gmtime_s` (with `%z` computed
  from the local vs UTC calendar difference), so only C89 `%Z` ever reaches the
  Windows CRT's `strftime`. That supports `msvc`, `gnu` (`msvcrt.dll`), and
  `gnullvm` without risking invalid-parameter termination on C99 specifiers;
  Unix tests also compare the pure-Rust formatter byte-for-byte against
  `libc::strftime` across every accepted conversion except `%Z`. The C library
  reads `TZ` unsynchronised with `std::env::set_var`, and when it reads it
  differs by library; the doc comment says what was checked for each. This is
  the class of RUSTSEC-2020-0159, which `chrono` avoided by reading the zone
  files itself. The glibc 2.44 run was a C program and a Rust one: `setenv` one
  zone, `localtime_r` and `strftime`, `setenv` another, convert again; the musl
  run was the same Rust program built for `x86_64-unknown-linux-musl`,
  statically linked. No production code in this workspace mutates the process
  environment — `infr-cli`'s `publish_thread_count` configures rayon via
  `ThreadPoolBuilder::build_global` rather than `set_var`, and
  `crates/infr-core/tests/no_env_mutation.rs` enforces zero `set_var` /
  `remove_var` calls across all production `src/` files. Targets other than Unix
  and Windows fail to compile. `strftime_utc` and `utc_basic` use `gmtime_r` /
  `gmtime_s`; `%z` formats as `+0000` everywhere, while on Windows `struct tm`
  carries no zone name field so `%Z` still reflects the process's local zone and
  callers formatting UTC stamps use a literal `Z`.
- **`load::load_1min`** reads `/proc/loadavg` on Linux and `getloadavg(3)` on
  macOS, and returns `None` on Windows (which has no POSIX load average);
  `format_load_1min` formats `None` as `"not recorded"`.
- **`proc::pid_alive`** answers `true` where there is no probe — losing a
  tripwire rather than reporting a live process as dead. A new platform should
  get a real probe, not inherit that arm.
- **`socket::activated_listener`** takes the one inherited systemd listener over
  on Linux — fd 3 duplicated with `FD_CLOEXEC` and closed — for a TCP port or a
  filesystem Unix socket; an abstract or unnamed socket is an error. Off Linux,
  a `LISTEN_PID` that names this process is an error, not `Ok(None)`. An unset
  or foreign `LISTEN_PID` is "no listener" everywhere. On Linux a
  `LISTEN_PIDFDID` naming another process is "no listener" too, as
  `sd_listen_fds(3)` returns zero; off Linux the variable is read and discarded.
- **`cache::available`** is `std::thread::available_parallelism`, and 1 when
  that errs. It is the processor count of `Caches::fallback` and of the CPUID
  reading, and off Windows it is also the affinity: `cpu::allowed_logical` is
  `imp::allowed_logical().unwrap_or_else(cache::available)`, and the non-Windows
  arm returns `None`. infr-cpu passes that to `Caches::per_thread` to size the
  prefill blocking. `Caches::share` gives a smaller `allowed` a smaller share
  (`ceil(threads · l / allowed)` workers on an instance), so a cgroup CPU quota,
  which std counts as a narrower affinity on Linux, makes the blocks smaller.
  The over-count cases std documents (a sandbox that hides the affinity or the
  quota, a VM with CPU limits) would make them larger, up to `Caches::logical`,
  which `share` clamps `allowed` to. None of those cases was tested.

`fileio::write_all_at` is deliberately **not** in that list: std's unix
`write_all_at` loops internally over short writes and `EINTR`, and Windows has
no such wrapper, so the hand-rolled loop is the same operation. Classifying it
correctly matters as much as flagging the others.

Recorded 2026-11-13, when `persist::commit_file` was made to replace a blob
another process has memory-mapped, for a suspicion of the 2026-09-23 Windows
review:

- **Declined: keeping an existing blob instead of renaming over it.** The review
  suspected that committing a download over an already-cached blob would fail on
  Windows while another infr has that blob memory-mapped. std's `fs::rename`
  succeeds there (POSIX semantics, and std opens files with
  `FILE_SHARE_DELETE`); `MoveFileExW`, which `persist::commit_file` adopted on
  2026-11-12, does not ("Access is denied", run 2026-11-13). `commit_file` now
  falls back to std's rename plus a flush of the renamed file when `MoveFileExW`
  refuses, and `a_commit_replaces_a_mapped_file` holds the case on every OS.
- `persist::commit_file_noreplace` commits a file without replacing an existing
  destination (`renameat2` with `RENAME_NOREPLACE` on Linux, falling back to
  hard link + unlink; `renamex_np` with `RENAME_EXCL` on macOS; `MoveFileExW`
  without `MOVEFILE_REPLACE_EXISTING` on Windows, retrying briefly on
  `ERROR_ACCESS_DENIED`), returning `AlreadyExists` when taken and preserving
  the source temporary file if every non-replacing mechanism fails.
  `proc::headless` applies `CREATE_NO_WINDOW` to child commands on Windows.

## What is deliberately outside it

- **`infr-metal`.** It is a backend, and the hardware seam in this tree is
  `infr_core::backend::Backend`. Off macOS it compiles to an empty library with
  no dependencies. **Declined (2026-11-13, a decision the owner had delegated):
  a `cfg(metal)` set by build scripts in place of `cfg(target_os = "macos")`.**
  It would only make the "Metal is unavailable" arm buildable on a Mac. A Cargo
  feature does not help either: a build script cannot set one, and a crate
  cannot turn on its own feature per target, so the callers' gates would stay.
- **`infr-vulkan`'s `p2p.rs` / `tp_sem.rs`.**
  [`vulkan-sharing-on-windows`](../backlog/vulkan-sharing-on-windows.md).
- **`memmap2::Advice`** in `infr-gguf`, and the unix-only tests in
  `infr-core/src/kernel_cache.rs`. Neither names an OS library, so neither is
  what this rule is about.
