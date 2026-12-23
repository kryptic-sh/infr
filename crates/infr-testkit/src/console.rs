//! The console window of a child process a test starts.

/// Keep `cmd`'s child from opening a console window of its own, as a console program started from
/// a test runner does on Windows. Other platforms have no such window.
pub fn no_console_window(cmd: &mut std::process::Command) -> &mut std::process::Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        /// `CREATE_NO_WINDOW` from the Win32 process-creation flags.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}
