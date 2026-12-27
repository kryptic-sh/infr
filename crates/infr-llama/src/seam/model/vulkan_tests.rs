use super::*;
use std::time::Duration;
use std::time::Instant;

#[test]
fn a_rep_s_timed_work_starts_once_the_pause_has_passed() {
    let pause = Duration::from_millis(100);
    let before = Instant::now();
    let started = after_pause(pause, Instant::now);
    assert!(started - before >= pause);
}
