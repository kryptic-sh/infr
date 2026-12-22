//! A test of this binary run in a child process, for what a test can only show from outside: an
//! environment of its own, or what reaches the process's streams.

/// This test binary with `args` (a test's name and its libtest flags), its stdin closed.
pub fn test_child(args: &[&str]) -> std::process::Command {
    let exe = std::env::current_exe().expect("test binary path");
    let mut cmd = std::process::Command::new(exe);
    cmd.args(args).stdin(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        /// `CREATE_NO_WINDOW` from Win32 process-creation flags so the child never flashes a
        /// console window on Windows.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}
