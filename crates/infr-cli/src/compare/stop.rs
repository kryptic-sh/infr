//! Stopping `infr compare` on a signal: nothing more is started once one has come.
//!
//! No signal is forwarded to a child. Ctrl-C and `timeout` signal the whole process group
//! themselves, and killing `llama-bench` in the middle of a submit can wedge a GPU
//! (`docs/known-issues.md`), so where `compare` alone is signalled it waits for the child's run
//! to end. A run that then ends whole is kept, since its reps are all there, except `llama-cli`'s,
//! which ends its generation at the first signal and reports what it had; one that fails is
//! put down to the stop, not reported as the tool's error. An `infr bench` child that was
//! signalled too fails, whatever it printed: it exits with the signal's status. The run
//! `compare` makes in its own process fails where the latch cut a rep (`dg_bench_run`). A
//! second signal ends the process at once (`infr-plat`).

use std::fmt;
use std::rc::Rc;
use std::time::{Duration, Instant};

/// What a run that was not started, or that the stop ended, fails with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stopped;

impl fmt::Display for Stopped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("stopped: shutdown requested")
    }
}

impl std::error::Error for Stopped {}

/// The question "has a stop been requested?".
#[derive(Clone)]
pub struct Stop(Rc<dyn Fn() -> bool>);

impl Stop {
    /// The process's own latch, which the signal handler sets.
    pub fn latch() -> Self {
        Self::when(infr_core::shutdown::shutdown_requested)
    }

    /// A stop requested once `requested` says so.
    pub fn when(requested: impl Fn() -> bool + 'static) -> Self {
        Self(Rc::new(requested))
    }

    pub fn requested(&self) -> bool {
        (self.0)()
    }

    /// `run`, unless a stop is requested; a `run` that fails once one is fails as [`Stopped`],
    /// with its own error in the log. An `Ok` is kept, so `run` must give one only for work
    /// that ended whole.
    pub fn run<T, E: From<Stopped> + fmt::Debug>(
        &self,
        run: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        if self.requested() {
            return Err(Stopped.into());
        }
        run().map_err(|e| {
            if self.requested() {
                tracing::warn!("a run failed as the stop came: {e:?}");
                Stopped.into()
            } else {
                e
            }
        })
    }

    /// Sleep for `time`, or until a stop is requested.
    pub fn sleep(&self, time: Duration) {
        /// A signal does not end a `std` sleep, so the question is asked this often.
        const POLL: Duration = Duration::from_millis(100);
        let start = Instant::now();
        while !self.requested() {
            let Some(left) = time.checked_sub(start.elapsed()).filter(|d| !d.is_zero()) else {
                break;
            };
            std::thread::sleep(left.min(POLL));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    enum Failed {
        Tool,
        Stop,
    }

    impl From<Stopped> for Failed {
        fn from(_: Stopped) -> Self {
            Self::Stop
        }
    }

    /// A run that a stop ends is put down to the stop; one that ends whole is kept, and one that
    /// fails with no stop keeps its own error.
    #[test]
    fn only_a_failed_run_is_put_down_to_the_stop() {
        let came = std::rc::Rc::new(std::cell::Cell::new(false));
        let seen = came.clone();
        let stop = Stop::when(move || seen.get());
        assert_eq!(stop.run(|| Err::<(), _>(Failed::Tool)), Err(Failed::Tool));
        let during = |result: Result<(), Failed>| {
            came.set(false);
            stop.run(|| {
                came.set(true);
                result
            })
        };
        assert_eq!(during(Ok(())), Ok(()));
        assert_eq!(during(Err(Failed::Tool)), Err(Failed::Stop));
    }

    /// A child that runs out of memory as the stop comes leaves that in the log.
    #[test]
    fn the_error_of_a_run_the_stop_takes_is_logged() {
        let came = std::rc::Rc::new(std::cell::Cell::new(false));
        let seen = came.clone();
        let stop = Stop::when(move || seen.get());
        let log = crate::test_log::logged(|| {
            let run = stop.run(|| {
                came.set(true);
                Err::<(), _>(Failed::Tool)
            });
            assert_eq!(run, Err(Failed::Stop));
        });
        assert!(log.contains("a run failed as the stop came: Tool"), "{log}");
    }

    #[test]
    fn a_stop_ends_a_sleep() {
        let asked = std::cell::Cell::new(0);
        let stop = Stop::when(move || asked.replace(asked.get() + 1) >= 2);
        let start = Instant::now();
        stop.sleep(Duration::from_secs(600));
        assert!(start.elapsed() < Duration::from_secs(60));
    }
}
