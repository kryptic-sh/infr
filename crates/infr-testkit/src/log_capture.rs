//! Process-wide `tracing` log capture for tests.
//!
//! `tracing` caches callsite interest for the whole process, so tests that install per-thread
//! subscribers via `tracing::subscriber::with_default` can miss events whose callsites another
//! test thread already cached as disabled. Installing one global subscriber for the test process
//! keeps every callsite enabled and routes events either to the active thread-local scope or to
//! the shared process-wide buffer.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::sync::{Mutex, Once};
use std::time::Duration;

/// One captured `tracing` event.
#[derive(Clone, Debug)]
pub struct CapturedEvent {
    /// Event severity level.
    pub level: tracing::Level,
    /// Rendered `message` field, if any.
    pub message: String,
    /// Recorded fields in emission order as `(name, debug_value)`.
    pub fields: Vec<(String, String)>,
    /// All fields as `name=value ` pairs followed by `level=<LEVEL> `.
    pub line: String,
}

impl CapturedEvent {
    /// The formatted value of `field`, if present on this event.
    pub fn field(&self, name: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

static GLOBAL_LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());
static STALLS: Mutex<Vec<(&'static str, Duration)>> = Mutex::new(Vec::new());

thread_local! {
    static SCOPED: RefCell<Vec<Vec<CapturedEvent>>> = const { RefCell::new(Vec::new()) };
}

struct GlobalCapture;

impl tracing::Subscriber for GlobalCapture {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn enter(&self, _: &tracing::span::Id) {}

    fn exit(&self, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        struct EventCollector {
            message: String,
            fields: Vec<(String, String)>,
            line: String,
        }
        impl tracing::field::Visit for EventCollector {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                let name = field.name();
                let formatted = format!("{value:?}");
                if name == "message" {
                    self.message.clone_from(&formatted);
                }
                self.fields.push((name.to_owned(), formatted.clone()));
                let _ = write!(self.line, "{name}={formatted} ");
            }

            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                let name = field.name();
                let formatted = format!("{value:?}");
                if name == "message" {
                    value.clone_into(&mut self.message);
                }
                self.fields.push((name.to_owned(), formatted.clone()));
                let _ = write!(self.line, "{name}={formatted} ");
            }
        }

        let mut collector = EventCollector {
            message: String::new(),
            fields: Vec::new(),
            line: String::new(),
        };
        event.record(&mut collector);
        let level = *event.metadata().level();
        // Last, after a space, so that a line's fields all read ` key=value `.
        let _ = write!(collector.line, "level={level} ");

        let captured = CapturedEvent {
            level,
            message: collector.message,
            fields: collector.fields,
            line: collector.line,
        };

        let routed_locally = SCOPED
            .try_with(|stack| {
                let mut stack = stack.borrow_mut();
                if let Some(frame) = stack.last_mut() {
                    frame.push(captured.clone());
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        if routed_locally {
            return;
        }

        let stall = STALLS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .find_map(|&(text, time)| captured.line.contains(text).then_some(time));
        GLOBAL_LINES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(captured.line);
        if let Some(time) = stall {
            std::thread::sleep(time);
        }
    }
}

/// Install the shared process-wide test `tracing` subscriber, once per process.
///
/// # Panics
///
/// If another global default `tracing` subscriber was already installed in this process.
pub fn install() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        tracing::subscriber::set_global_default(GlobalCapture)
            .expect("install shared test log subscriber");
    });
}

/// Capture every `tracing` event emitted on the current thread while `run` executes.
///
/// Events captured inside `run` stay isolated from other threads and are not forwarded to the
/// process-wide [`global_lines`] buffer.
pub fn capture<R>(run: impl FnOnce() -> R) -> (R, Vec<CapturedEvent>) {
    install();
    SCOPED.with(|stack| stack.borrow_mut().push(Vec::new()));

    struct PopGuard(bool);
    impl Drop for PopGuard {
        fn drop(&mut self) {
            if self.0 {
                let _ = SCOPED.try_with(|stack| {
                    stack.borrow_mut().pop();
                });
            }
        }
    }

    let mut guard = PopGuard(true);
    let out = run();
    guard.0 = false;
    let events = SCOPED
        .with(|stack| stack.borrow_mut().pop())
        .unwrap_or_default();
    (out, events)
}

/// Capture the `message` of every `WARN` event emitted on the current thread while `run` runs.
pub fn capture_warns<R>(run: impl FnOnce() -> R) -> (R, Vec<String>) {
    let (out, events) = capture(run);
    let warns = events
        .into_iter()
        .filter(|e| e.level == tracing::Level::WARN)
        .map(|e| e.message)
        .collect();
    (out, warns)
}

/// Capture every `INFO`/`WARN`/`ERROR` event emitted on the current thread while `run` runs,
/// joined as newline-separated lines.
pub fn capture_lines(run: impl FnOnce()) -> String {
    let ((), events) = capture(run);
    events
        .into_iter()
        .filter(|e| e.level <= tracing::Level::INFO)
        .map(|e| e.line)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Keep any thread that logs a global line containing `text` asleep for `time`.
pub fn stall_on(text: &'static str, time: Duration) {
    install();
    STALLS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push((text, time));
}

/// Every un-scoped event line captured across all threads since [`install`].
pub fn global_lines() -> Vec<String> {
    GLOBAL_LINES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_callsite_hit_before_capture_is_still_captured() {
        fn emit(tag: &str) {
            tracing::warn!(tag, "pre-cached callsite");
        }

        // Another thread hits this callsite first; before `install`, `tracing` has no subscriber
        // and may cache `Interest::never()` for the callsite.
        std::thread::spawn(|| emit("cold"))
            .join()
            .expect("worker thread");

        let ((), warns) = capture_warns(|| emit("warm"));
        assert_eq!(warns, vec!["pre-cached callsite"]);
    }

    #[test]
    fn scoped_capture_isolates_threads_and_unwinds_cleanly() {
        install();

        // Background thread logs into the global buffer, not into this thread's scope.
        let bg = std::thread::spawn(|| {
            tracing::info!("global-from-other-thread");
        });

        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = capture(|| {
                tracing::warn!("before-panic");
                panic!("boom");
            });
        }));
        assert!(caught.is_err());

        bg.join().expect("bg thread");

        let ((), events) = capture(|| {
            tracing::info!(prompt_tokens = 42, "scoped-event");
        });
        assert_eq!(events.len(), 1, "{events:?}");
        assert_eq!(events[0].message, "scoped-event");
        assert_eq!(events[0].field("prompt_tokens"), Some("42"));
        assert_eq!(events[0].field("missing"), None);

        let global = global_lines();
        assert!(
            global
                .iter()
                .any(|l| l.contains("global-from-other-thread")),
            "{global:?}"
        );
        assert!(
            !global.iter().any(|l| l.contains("scoped-event")),
            "scoped event must not leak into global_lines: {global:?}"
        );
    }

    #[test]
    fn capture_lines_filters_below_info_and_capture_warns_filters_to_warn() {
        let line_log = capture_lines(|| {
            tracing::debug!("hidden-debug");
            tracing::info!(field = "thinking", "kept-info");
            tracing::warn!("kept-warn");
        });
        assert!(!line_log.contains("hidden-debug"), "{line_log:?}");
        assert!(line_log.contains("field=\"thinking\""), "{line_log:?}");
        assert!(line_log.contains("kept-info"), "{line_log:?}");
        assert!(line_log.contains("kept-warn"), "{line_log:?}");

        let (res, warns) = capture_warns(|| {
            tracing::info!("ignored-info");
            tracing::warn!("only-warn");
            tracing::error!("ignored-error");
            7
        });
        assert_eq!(res, 7);
        assert_eq!(warns, vec!["only-warn"]);
    }
}
