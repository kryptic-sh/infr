//! A driver figure read once it has settled: what a GPU test waits on before it sizes anything
//! on a memory reading taken just after an earlier backend or run freed memory.
//!
//! Memory a process frees keeps counting in the driver's reported figures for a while after the
//! free, so a reading taken at once sees memory that is no longer anyone's. [`settled`] waits for
//! [`SETTLE_STEADY`] consecutive readings, [`SETTLE_PERIOD`] apart, within [`SETTLE_SLACK`] of each
//! other, and fails the test if that takes longer than [`SETTLE_WAIT`].
//!
//! It knows no backend: the caller passes the reading. `infr-llama`'s `vram_settle` wraps it on a
//! Vulkan backend's driver figure, and `infr-vulkan`'s `pool` tests on the guard's room.

/// How far apart [`settled`]'s readings are taken.
pub const SETTLE_PERIOD: std::time::Duration = std::time::Duration::from_millis(100);

/// Consecutive readings within [`SETTLE_SLACK`] of each other that [`settled`] takes as settled.
pub const SETTLE_STEADY: usize = 5;

/// How far two readings may differ and still count as the same figure: what the desktop sharing
/// the device moves by between readings.
pub const SETTLE_SLACK: u64 = 16 << 20;

/// The longest [`settled`] waits for the figure to settle before it fails.
pub const SETTLE_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// `read`'s figure, named `what` in the lines it prints, once [`SETTLE_STEADY`] consecutive
/// readings [`SETTLE_PERIOD`] apart lie within [`SETTLE_SLACK`] of each other; one that does not
/// settle within [`SETTLE_WAIT`] fails the test.
///
/// Settled means stable, not released: a driver that holds the figure flat for longer than the
/// readings span and only then moves it passes here early, with the freed memory still counted.
/// Known issue: docs/known-issues.md, "RADV's memory usage figure lags a process's own frees".
pub fn settled(what: &str, mut read: impl FnMut() -> u64) -> u64 {
    let start = std::time::Instant::now();
    let first = read();
    let mut window = vec![first];
    loop {
        let (lo, hi) = window
            .iter()
            .fold((u64::MAX, 0), |(lo, hi), &u| (lo.min(u), hi.max(u)));
        if window.len() >= SETTLE_STEADY && hi - lo <= SETTLE_SLACK {
            let settled = *window.last().expect("a reading");
            // print-ok: every caller is a GPU `#[test]`, and the line is what its later sizing is
            // read against.
            eprintln!(
                "{what}: {settled} bytes, settled after {} ms from a first reading of {first}",
                start.elapsed().as_millis()
            );
            return settled;
        }
        assert!(
            start.elapsed() < SETTLE_WAIT,
            "{what} did not settle within {SETTLE_WAIT:?}: first {first}, last readings \
             {window:?}"
        );
        std::thread::sleep(SETTLE_PERIOD);
        window.push(read());
        if window.len() > SETTLE_STEADY {
            window.remove(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A figure that drops once, by more than the slack, settles on the value after the drop,
    /// and only once the drop has left the window: one reading more than a flat figure takes.
    #[test]
    fn settles_past_a_drop() {
        let mut n = 0;
        let got = settled("test figure", || {
            n += 1;
            if n == 1 { SETTLE_SLACK + 1 } else { 0 }
        });
        assert_eq!((got, n), (0, SETTLE_STEADY + 1));
    }

    /// A flat figure settles on the first window of readings.
    #[test]
    fn flat_figure_settles_at_once() {
        let mut n = 0;
        let got = settled("test figure", || {
            n += 1;
            7
        });
        assert_eq!((got, n), (7, SETTLE_STEADY));
    }
}
