//! The cases a GPU tolerance test left unscored. A skip is not a failure, so a test that skips one
//! of its cases still passes; a [`NotScored`] held by the test names each such case on a line
//! starting `NOT SCORED: ` when the test ends.

use std::io::Write;

/// Why a case cannot run, and the device that cannot run it, where one opened.
pub struct Skip {
    pub device: Option<String>,
    pub why: String,
}

impl Skip {
    pub fn no_device() -> Self {
        Self {
            device: None,
            why: "no Vulkan device".into(),
        }
    }

    /// The `skip:` line of the per-case log, for the case `subject`.
    pub fn log(&self, subject: &str) {
        match &self.device {
            Some(device) => eprintln!("skip: {subject} {}, on {device}", self.why),
            None => eprintln!("skip: {}", self.why),
        }
    }
}

/// The unscored cases of one test, printed when it is dropped: at the test's end, and while it
/// unwinds from a later case's panic. A test makes one before its first case and hands it to every
/// case.
pub struct NotScored {
    lines: Vec<String>,
    print: Box<dyn FnMut(&str)>,
}

impl Default for NotScored {
    fn default() -> Self {
        Self::to(|line| {
            // Straight to the process's stderr, past libtest's output capture, which hides what a
            // passing test printed. A failed write has nowhere else to be reported.
            let _ = writeln!(std::io::stderr(), "{line}");
        })
    }
}

impl NotScored {
    /// One whose lines go to `print`.
    pub fn to(print: impl FnMut(&str) + 'static) -> Self {
        Self {
            lines: Vec::new(),
            print: Box::new(print),
        }
    }

    /// Record the case `subject` as unscored, for a skip whose `skip:` line is already logged.
    pub fn record(&mut self, subject: &str, device: Option<&str>, why: &str) {
        let on = device.map_or_else(String::new, |d| format!(" on {d}"));
        // One line whatever the reason holds: the prefix is what a log is searched for.
        let why = why.split_whitespace().collect::<Vec<_>>().join(" ");
        self.lines.push(format!("NOT SCORED: {subject}{on}: {why}"));
    }

    /// Log `skip` for the case `subject` and record it.
    pub fn skip(&mut self, subject: &str, skip: Skip) {
        skip.log(subject);
        self.record(subject, skip.device.as_deref(), &skip.why);
    }
}

impl Drop for NotScored {
    fn drop(&mut self) {
        for line in std::mem::take(&mut self.lines) {
            (self.print)(&line);
        }
    }
}
