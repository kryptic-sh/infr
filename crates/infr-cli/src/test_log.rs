//! Capturing what code under test logs.

/// Everything the code under test logs, for a test that must see what was logged.
pub fn logged(run: impl FnOnce()) -> String {
    infr_testkit::log_capture::capture_lines(run)
}
