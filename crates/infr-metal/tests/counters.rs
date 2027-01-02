//! The counters-mode sample bookkeeping (`src/counters.rs`), built here on every target: the
//! crate itself compiles only on macOS, and this is how a run off macOS tests it.

#[path = "../src/counters.rs"]
mod counters;

use counters::{CSB_SAMPLE_CAPACITY, CounterLog, SampleSlot};

/// A slot as (buffer, first sample).
fn at(slot: SampleSlot) -> (usize, usize) {
    (slot.buffer, slot.start)
}

#[test]
fn each_dispatch_in_one_op_is_charged_to_its_own_kernel() {
    // A half-cast quantized Linear: the row-scale prepass, then the cooperative GEMM. Each takes
    // its own timestamp pair, so the GEMM's time is never charged to the prepass.
    let mut log = CounterLog::default();
    assert_eq!(at(log.reserve("row_scale_f16")), (0, 0));
    assert_eq!(at(log.reserve("linear_q4k_cmm")), (0, 2));
    let ts = [100, 110, 110, 1110];
    let got: Vec<_> = log.ticks(&ts).collect();
    assert_eq!(got, vec![("row_scale_f16", 10), ("linear_q4k_cmm", 1000)]);
}

#[test]
fn a_split_k_gemm_and_its_reduce_are_two_rows_with_one_dispatch_each() {
    let mut log = CounterLog::default();
    log.reserve("linear_f16_cmm_ks");
    log.reserve("cmm_ks_reduce_unscaled");
    log.reserve("linear_f16_cmm_ks");
    log.reserve("cmm_ks_reduce_unscaled");
    let ts = [0, 50, 50, 55, 60, 110, 110, 115];
    let got: Vec<_> = log.ticks(&ts).collect();
    assert_eq!(
        got,
        vec![
            ("linear_f16_cmm_ks", 50),
            ("cmm_ks_reduce_unscaled", 5),
            ("linear_f16_cmm_ks", 50),
            ("cmm_ks_reduce_unscaled", 5),
        ]
    );
}

#[test]
fn encoders_past_one_sample_buffer_spill_into_the_next_instead_of_going_unsampled() {
    let mut log = CounterLog::default();
    let pairs = CSB_SAMPLE_CAPACITY / 2;
    for _ in 0..pairs {
        log.reserve("rms_norm");
    }
    assert_eq!(log.buffers_used(), 1);
    assert_eq!(log.used_in(0), CSB_SAMPLE_CAPACITY);
    assert_eq!(at(log.next_slot()), (1, 0));
    assert_eq!(at(log.reserve("linear_q6k_cmm")), (1, 0));
    assert_eq!(log.buffers_used(), 2);
    assert_eq!(log.used_in(1), 2);

    // The resolved buffers, end to end: the first full, the second padded to its capacity.
    let mut ts = vec![0u64; CSB_SAMPLE_CAPACITY];
    for (i, t) in ts.iter_mut().enumerate() {
        *t = (i / 2 * 10 + i % 2) as u64;
    }
    let mut second = vec![u64::MAX; CSB_SAMPLE_CAPACITY];
    second[..2].copy_from_slice(&[7, 207]);
    ts.extend(second);
    let got: Vec<_> = log.ticks(&ts).collect();
    assert_eq!(got.len(), pairs + 1);
    assert_eq!(got.last(), Some(&("linear_q6k_cmm", 200)));
}

#[test]
fn pairs_that_read_padding_are_missing_or_run_backwards_are_skipped() {
    let mut log = CounterLog::default();
    log.reserve("padded");
    log.reserve("backwards");
    log.reserve("missing");
    let ts = [u64::MAX, u64::MAX, 50, 40];
    assert_eq!(log.ticks(&ts).count(), 0);
}

#[test]
fn unsampled_dispatches_keep_the_batch_reportable_until_cleared() {
    let mut log = CounterLog::default();
    assert!(log.is_empty());
    log.note_unsampled();
    assert!(!log.is_empty());
    assert_eq!(log.unsampled(), 1);
    log.reserve("linear_q8_0_cmm");
    log.clear();
    assert!(log.is_empty());
    assert_eq!(log.unsampled(), 0);
    assert_eq!(at(log.next_slot()), (0, 0));
}
