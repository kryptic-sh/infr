//! Bounding a test that could hang, and reading the message of a panic.

/// Run `body` on a thread of its own and return what it returns, failing if it takes longer
/// than a generous bound: a test of a hang otherwise waits forever instead of failing. A panic
/// in `body` fails the test with that panic's message.
pub(crate) fn within<T: Send + 'static>(body: impl FnOnce() -> T + Send + 'static) -> T {
    let limit = std::time::Duration::from_secs(if cfg!(miri) { 900 } else { 60 });
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
        tx.send(got).expect("the test is waiting for this")
    });
    match rx.recv_timeout(limit) {
        Ok(Ok(v)) => v,
        Ok(Err(p)) => panic!("the test body panicked: {}", payload_text(p)),
        Err(e) => panic!("no result after {limit:?} ({e}): hung"),
    }
}

/// Run `f` under `catch_unwind`: the message of its panic, or `None` when it returned.
pub(crate) fn panic_of(f: impl FnOnce()) -> Option<String> {
    let p = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).err()?;
    Some(payload_text(p))
}

/// A panic payload's message: the `String` or `&str` a `panic!` carries.
fn payload_text(p: Box<dyn std::any::Any + Send>) -> String {
    match p.downcast::<String>() {
        Ok(s) => *s,
        Err(p) => p
            .downcast::<&'static str>()
            .map(|s| (*s).to_owned())
            .unwrap_or_else(|_| "<a payload that is not a string>".to_owned()),
    }
}
