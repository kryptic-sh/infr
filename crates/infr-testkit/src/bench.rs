//! Backend-neutral bench policy and stats: how many repetitions fit a time budget, the best of
//! several timed samples, and bytes-per-second arithmetic. No backend, no GPU: a bench loop
//! supplies the closure that records and waits, and this module only decides and computes.

use std::time::Duration;

/// Repetitions that fit `budget`, given the measured time of one: at least one, at most `max`. A
/// zero probe time counts as one nanosecond, so an instantaneous probe gets `max`.
///
/// # Panics
///
/// If `max` is zero: the result must be at least one, which no `max` of zero allows.
pub fn reps_for(one: Duration, budget: Duration, max: usize) -> usize {
    let fit = budget.as_nanos() / one.as_nanos().max(1);
    usize::try_from(fit).unwrap_or(usize::MAX).clamp(1, max)
}

/// The fastest of `samples` timings drawn from `sample`. The fastest sample is the least disturbed
/// by clock ramping and other load, and the highest throughput is the lowest time, so
/// `gbps(bytes, best_of(..))` is the best-of-N bandwidth. Any untimed warm-up, and dividing a
/// sample by the repetitions inside it, are the caller's: each sample is one duration as given.
///
/// # Panics
///
/// If `samples` is zero: there is no best of nothing.
pub fn best_of(samples: usize, mut sample: impl FnMut() -> Duration) -> Duration {
    (0..samples)
        .map(|_| sample())
        .min()
        .expect("best_of needs at least one sample")
}

/// Gigabytes (1e9 bytes) per second for `bytes` moved in `time`.
pub fn gbps(bytes: usize, time: Duration) -> f64 {
    bytes as f64 / time.as_secs_f64() / 1e9
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn a_slower_probe_gets_fewer_reps_and_never_zero() {
        let budget = 50 * MS;
        let fast = reps_for(MS, budget, 64);
        let slow = reps_for(10 * MS, budget, 64);
        assert!(slow < fast, "slow {slow} fast {fast}");
        assert_eq!(fast, 50);
        assert_eq!(slow, 5);
        assert_eq!(reps_for(budget * 3, budget, 64), 1);
        assert_eq!(reps_for(MS, Duration::ZERO, 64), 1);
    }

    #[test]
    fn reps_are_capped_at_the_maximum() {
        assert_eq!(reps_for(Duration::ZERO, 50 * MS, 16), 16);
        assert_eq!(reps_for(Duration::from_nanos(1), 50 * MS, 16), 16);
    }

    #[test]
    fn gbps_matches_hand_computed_values() {
        let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        close(gbps(1_000_000_000, Duration::from_secs(1)), 1.0);
        close(gbps(2_000_000_000, Duration::from_millis(500)), 4.0);
        close(gbps(500_000_000, Duration::from_millis(10)), 50.0);
    }

    #[test]
    fn best_of_picks_the_fastest_sample() {
        let mut times = [5, 3, 9, 4].map(|n| n * MS).into_iter();
        let mut calls = 0;
        let best = best_of(4, || {
            calls += 1;
            times.next().unwrap()
        });
        assert_eq!(best, 3 * MS);
        assert_eq!(calls, 4);
    }

    #[test]
    #[should_panic(expected = "at least one sample")]
    fn best_of_nothing_is_refused() {
        best_of(0, || MS);
    }
}
