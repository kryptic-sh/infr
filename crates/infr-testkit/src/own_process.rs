//! A test that needs a process of its own, for what it cannot undo in a shared one, such as
//! latching the process-wide shutdown. `cargo test` runs a binary's tests in one process.

use std::io::Write;

/// Run `body` in a process of its own: the test `name` of the module `module` (its
/// `module_path!()`) runs its binary again as a child that runs only it, an `#[ignore]`d one
/// included. The child's output is printed as the test's own, so that a skip it reports is seen.
///
/// # Panics
/// When the child cannot be started, fails, or matches no test.
pub fn in_a_process_of_its_own(module: &str, name: &str, body: impl FnOnce()) {
    if std::env::var_os("INFR_TEST_OWN_PROCESS_CHILD").is_some() {
        body();
        return;
    }
    let (_, module) = module
        .split_once("::")
        .expect("a module path starts with the crate's name");
    let mut command = std::process::Command::new(std::env::current_exe().expect("the test binary"));
    command
        .args([
            &format!("{module}::{name}"),
            "--exact",
            "--nocapture",
            // The parent already runs this test, whether or not it is an ignored one.
            "--include-ignored",
        ])
        .env("INFR_TEST_OWN_PROCESS_CHILD", "1")
        .stdin(std::process::Stdio::null());
    let child = crate::console::no_console_window(&mut command)
        .output()
        .expect("spawn the child test");
    let stdout = String::from_utf8_lossy(&child.stdout);
    let stderr = String::from_utf8_lossy(&child.stderr);
    // Success alone would also be what a child that matched no test reports.
    assert!(
        child.status.success() && stdout.contains("1 passed"),
        "the child failed: {}\n{stdout}\n{stderr}",
        child.status
    );
    // print-ok: the child test's own output, a skip line included, under this test's capture.
    print!("{stdout}");
    // Written to the stream itself, which libtest does not capture: a skip line shows under
    // `cargo test` too.
    std::io::stderr().write_all(&child.stderr).expect("stderr");
}
