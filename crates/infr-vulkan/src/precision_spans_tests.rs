//! What the log holds a dispatch's inputs to when writers and readers bind one buffer at
//! different offsets.

use super::tests::{graph, run};
use super::*;

/// The buffer the cases write, and the bytes of the tensor in it.
const BUF: u64 = 2;
const LEN: u64 = 4096;
/// The bytes of one chunk of the tensor.
const CHUNK: u64 = 1024;

/// The tensor from `start` to its end, as a chunk of it is bound.
const fn from(start: u64) -> Span {
    Span {
        handle: BUF,
        start,
        len: LEN - start,
    }
}

const fn bytes(start: u64, len: u64) -> Span {
    Span {
        handle: BUF,
        start,
        len,
    }
}

const PLAIN: Rounds = Rounds::ActInt8(Q8_PLAIN);
const TWO_CODE: Rounds = Rounds::ActInt8(Q8_TWO_CODE);

fn quantize(log: &PrecisionLog, rounds: Rounds, span: Span) {
    run(log, Mark::Rounds(rounds), "quant", &[], &[span]);
}

/// What a plain int8 GEMM that reads `span` is flagged for: the roundings it read that it was not
/// declared with, `None` where it found no quantizer's codes.
fn flagged(records: impl FnOnce(&PrecisionLog), span: Span) -> Vec<Option<Rounds>> {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(&g, 0, &lin);
    records(&log);
    let out = Span::whole(9);
    run(&log, Mark::Math(int8(Q8_PLAIN)), "mmq", &[span], &[out]);
    let report = log.report();
    report.prefill.inconsistent.iter().map(|i| i.read).collect()
}

#[test]
fn a_write_replaces_what_an_older_writer_left_inside_it() {
    let got = flagged(
        |log| {
            quantize(log, TWO_CODE, bytes(CHUNK, 512));
            quantize(log, PLAIN, from(0));
        },
        from(CHUNK),
    );
    assert_eq!(got, []);
}

#[test]
fn a_wrong_writer_at_another_offset_of_the_bytes_read_is_reported() {
    for (wrong, read) in [
        (bytes(CHUNK, CHUNK), from(0)),
        (bytes(CHUNK, 2 * CHUNK), from(2 * CHUNK)),
    ] {
        let got = flagged(
            |log| {
                quantize(log, PLAIN, from(0));
                quantize(log, TWO_CODE, wrong);
            },
            read,
        );
        assert_eq!(got, [Some(TWO_CODE)], "{wrong:?} read at {read:?}");
    }
}

/// An output written in chunks, each bound to the tensor's end: a chunk's write leaves the rows
/// before it with what wrote them.
#[test]
fn a_chunked_write_keeps_the_rows_of_the_chunks_before_it() {
    let chunks = |log: &PrecisionLog, rounds: [Rounds; 3]| {
        for (i, r) in (0u64..).zip(rounds) {
            quantize(log, r, from(i * CHUNK));
        }
    };
    let reads = [
        from(0),
        from(CHUNK),
        from(2 * CHUNK),
        bytes(0, CHUNK),
        bytes(CHUNK, CHUNK),
    ];
    for read in reads {
        let got = flagged(|log| chunks(log, [PLAIN; 3]), read);
        assert_eq!(got, [], "{read:?}");
    }
    for wrong in 0..3 {
        let mut rounds = [PLAIN; 3];
        rounds[wrong] = TWO_CODE;
        let got = flagged(|log| chunks(log, rounds), from(0));
        assert_eq!(got, [Some(TWO_CODE)], "chunk {wrong}");
    }
}

/// A write inside an older one splits it: the bytes on both sides keep their rounding, and the
/// bytes written lose it.
#[test]
fn a_write_in_the_middle_keeps_both_sides() {
    let split = |log: &PrecisionLog| {
        quantize(log, PLAIN, from(0));
        run(log, Mark::Neutral, "copy", &[], &[bytes(CHUNK, CHUNK)]);
    };
    assert_eq!(flagged(split, bytes(0, CHUNK)), []);
    assert_eq!(flagged(split, bytes(2 * CHUNK, CHUNK)), []);
    assert_eq!(flagged(split, bytes(CHUNK, CHUNK)), [None]);
}

/// The host writing part of a buffer, and a freed buffer, forget what was rounded into those bytes
/// and no other.
#[test]
fn a_forgotten_span_takes_only_its_bytes() {
    let other = Span::whole(BUF + 1);
    let written = |log: &PrecisionLog| {
        quantize(log, PLAIN, from(0));
        quantize(log, TWO_CODE, other);
    };
    let part = |log: &PrecisionLog| {
        written(log);
        log.forget(bytes(0, CHUNK));
    };
    assert_eq!(flagged(part, bytes(0, CHUNK)), [None]);
    assert_eq!(flagged(part, from(CHUNK)), []);
    let whole = |log: &PrecisionLog| {
        written(log);
        log.forget(Span::whole(BUF));
    };
    assert_eq!(flagged(whole, from(CHUNK)), [None]);
    assert_eq!(flagged(whole, other), [Some(TWO_CODE)]);
}

/// A buffer of its own is bound to its end, which `vk::WHOLE_SIZE` names from any offset.
#[test]
fn a_span_to_the_buffers_end_reaches_every_later_offset() {
    let tail = Span {
        handle: BUF,
        start: CHUNK,
        len: vk::WHOLE_SIZE,
    };
    let records = |log: &PrecisionLog| {
        quantize(log, PLAIN, Span::whole(BUF));
        quantize(log, TWO_CODE, tail);
    };
    assert_eq!(flagged(records, bytes(u64::MAX - 1, 1)), [Some(TWO_CODE)]);
    assert_eq!(flagged(records, bytes(0, CHUNK)), []);
}
