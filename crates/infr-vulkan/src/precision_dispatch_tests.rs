//! The log's dispatch counts: every dispatch recorded, under a classified op, another op or none.

use super::tests::{X, Y, graph, run};
use super::*;

/// [`graph`]'s Linear beside an RMS norm and an add over its tensors: the last two are ops
/// `classify` does not name.
fn ops() -> (Graph, Op, Op, Op) {
    let (g, lin, _) = graph();
    let Op::Linear { x, weight, dst, .. } = lin else {
        unreachable!("the shared graph's first op is a Linear");
    };
    let norm = Op::RmsNorm {
        x,
        weight,
        dst,
        rows: 1,
        dim: 64,
        eps: 1e-6,
    };
    let add = Op::Add {
        a: x,
        b: dst,
        dst,
        n: 64,
    };
    (g, lin, norm, add)
}

/// A dispatch of `kernel` marked `m`.
fn mark(log: &PrecisionLog, m: Mark, kernel: &'static str) {
    run(log, m, kernel, &[X], &[Y]);
}

fn site(g: &Graph, index: u32, op: &'static str, kernel: &'static str) -> DispatchSite {
    DispatchSite {
        graph: graph_id(g),
        index,
        op,
        kernel,
    }
}

/// An op `classify` does not name has its dispatches listed with its graph, index and name, each
/// counted, and nothing else filed for them.
#[test]
fn an_unclassified_ops_dispatches_are_listed() {
    let (g, _, norm, add) = ops();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Decode);
    log.begin_op(&g, 3, &norm);
    mark(&log, Mark::Neutral, "rmsnorm");
    mark(&log, Mark::Neutral, "rmsnorm");
    log.begin_op(&g, 4, &add);
    mark(&log, Mark::Neutral, "add");
    log.end_op();
    let r = log.report();
    assert_eq!(
        r.decode.unclassified,
        [
            (site(&g, 3, "RmsNorm", "rmsnorm"), 2),
            (site(&g, 4, "Add", "add"), 1)
        ]
        .into()
    );
    assert!(r.prefill.unclassified.is_empty());
    let mut rest = r.clone();
    rest.decode.unclassified.clear();
    assert_eq!(rest, PrecisionReport::default());
}

/// Unclassified ops around classified ones change nothing the classified ones file: not their
/// tags, ops, untagged or inconsistent entries. Their own dispatches are counted apart.
#[test]
fn a_classified_ops_filing_is_unchanged_by_the_ops_around_it() {
    let (g, lin, norm, _) = ops();
    let report = |with_others: bool| {
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        if with_others {
            log.begin_op(&g, 0, &norm);
            mark(&log, Mark::Neutral, "rmsnorm");
        }
        log.begin_op(&g, 1, &lin);
        mark(&log, Mark::Math(F32_LINEAR), "gemv");
        mark(&log, Mark::Math(F32_LINEAR), "gemv");
        if with_others {
            log.begin_op(&g, 2, &norm);
            mark(&log, Mark::Neutral, "rmsnorm");
        }
        log.begin_op(&g, 3, &lin);
        mark(&log, Mark::Neutral, "bare");
        log.end_op();
        (log.tags(), log.report())
    };
    let (alone_tags, alone) = report(false);
    let (tags, mut with) = report(true);
    assert_eq!(tags, alone_tags);
    assert_eq!(
        with.prefill.dispatched,
        [
            (site(&g, 1, "Linear", "gemv"), 2),
            (site(&g, 3, "Linear", "bare"), 1)
        ]
        .into()
    );
    assert_eq!(with.prefill.unclassified.len(), 2);
    with.prefill.unclassified.clear();
    assert_eq!(with, alone);
}

/// A dispatch with no op open or no phase marked is filed under no op, and listed: with the open
/// forward's phase when it has no op, never with the phase last marked outside a forward.
#[test]
fn a_dispatch_outside_an_op_or_phase_is_listed_apart() {
    let (g, lin, norm, _) = ops();
    let log = PrecisionLog::default();
    mark(&log, Mark::Neutral, "while_off");
    log.enable();
    for op in [&norm, &lin] {
        log.begin_op(&g, 0, op);
        mark(&log, Mark::Math(F32_LINEAR), "no_phase");
        log.end_op();
    }
    log.set_phase(Phase::Decode);
    mark(&log, Mark::Neutral, "between_forwards");
    log.begin_forward(&g);
    mark(&log, Mark::Neutral, "params_advance");
    log.begin_op(&g, 0, &norm);
    log.end_op();
    mark(&log, Mark::Neutral, "id_log");
    mark(&log, Mark::Neutral, "id_log");
    log.forwards_ran(1);
    mark(&log, Mark::Neutral, "after_the_forward");
    let r = log.report();
    let loose = |phase, op, kernel| UnplacedSite { phase, op, kernel };
    let decode = Some(Phase::Decode);
    assert_eq!(
        r.unplaced,
        [
            (loose(None, Some("RmsNorm"), "no_phase"), 1),
            (loose(None, Some("Linear"), "no_phase"), 1),
            (loose(None, None, "between_forwards"), 1),
            (loose(decode, None, "params_advance"), 1),
            (loose(decode, None, "id_log"), 2),
            (loose(None, None, "after_the_forward"), 1),
        ]
        .into()
    );
    for p in [&r.prefill, &r.decode] {
        assert!(p.is_empty() && p.dispatched.is_empty() && p.unclassified.is_empty());
    }
}
