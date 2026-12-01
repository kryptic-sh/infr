//! The recording side of the op-math report ([`infr_core::op_math`]): which data type each
//! dispatch computed in.
//!
//! The adapter opens an op before lowering it ([`OpMathLog::begin_op`]), giving the op's role
//! and the KV formats it touches. Every recorder dispatch is marked as its kernel is chosen:
//! one doing matrix or attention arithmetic with the data type it computes in
//! ([`crate::recorder::Recorder::math`]), any other as neutral
//! ([`crate::recorder::Recorder::neutral`]: an activation quantize, a split-K reduce, a softmax
//! combine, a router's top-k). The recorder's dispatch chokepoint then files each dispatch of the
//! open op under the phase the runner last marked. A dispatch of a Linear or attention op that
//! carried neither mark is kept as [`Untagged`], as is such an op none of whose dispatches
//! carried a data type, so a kernel added without its mark shows, also beside tagged ones.
//!
//! Off unless a caller asks for it ([`crate::VulkanBackend::record_op_math`]): a recorder then
//! reads one bool per dispatch and the adapter one atomic per op.

use infr_core::graph::{Graph, Op};
use infr_core::op_math::{DispatchTag, Math, OpMathReport, OpRole, Phase, Untagged};
use infr_core::DType;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// What the next dispatch was marked as where its kernel was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mark {
    /// Matrix or attention arithmetic in this data type.
    Math(Math),
    /// No matrix or attention arithmetic of its own.
    Neutral,
}

/// The op being lowered.
#[derive(Clone, Copy)]
struct OpenOp {
    role: OpRole,
    name: &'static str,
    /// The KV formats the op reads or writes (K then V; one where they are the same).
    kv: [Option<DType>; 2],
    dispatched: bool,
    tagged: bool,
}

#[derive(Default)]
struct State {
    phase: Option<Phase>,
    op: Option<OpenOp>,
    /// The mark the next dispatch takes.
    next: Option<Mark>,
    tags: HashSet<DispatchTag>,
    untagged: HashSet<Untagged>,
}

/// One backend's op-math log.
#[derive(Default)]
pub(crate) struct OpMathLog {
    on: AtomicBool,
    state: Mutex<State>,
}

/// The role, name and KV formats of `op`, or `None` for an op that is neither a projection nor
/// attention over the KV cache, whose dispatches are not filed: norms, RoPE, activations,
/// residual adds, sampling; the recurrent ops (DeltaNet, short convolution); DeepSeek's
/// lightning indexer and compressed pooling, whose scores only select keys and pool rows; and
/// the hyper-connection mixes, small weighted sums of the residual streams.
fn classify(graph: &Graph, op: &Op) -> Option<(OpRole, &'static str, [Option<DType>; 2])> {
    let dt = |t| graph.desc(t).dtype;
    let pair = |k: DType, v: DType| [Some(k), (v != k).then_some(v)];
    Some(match op {
        Op::Linear { .. } => (OpRole::Linear, "Linear", [None, None]),
        Op::MoeFfn { .. } => (OpRole::Linear, "MoeFfn", [None, None]),
        // The router GEMV of a routed-expert layer lowered on its own: the same projection an
        // `Op::MoeFfn` runs inside itself.
        Op::MoeRoute { .. } => (OpRole::Linear, "MoeRoute", [None, None]),
        Op::Attention {
            k_cache, v_cache, ..
        } => (
            OpRole::Attention,
            "Attention",
            pair(dt(*k_cache), dt(*v_cache)),
        ),
        Op::Mla { k_cache, .. } => (OpRole::Attention, "Mla", [Some(dt(*k_cache)), None]),
        Op::WriteKv { cache, .. } => (OpRole::KvWrite, "WriteKv", [Some(dt(*cache)), None]),
        _ => return None,
    })
}

impl OpMathLog {
    pub(crate) fn enable(&self) {
        self.on.store(true, Ordering::Relaxed);
    }

    pub(crate) fn on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    /// File later dispatches under `phase`. A no-op while the log is off.
    pub(crate) fn set_phase(&self, phase: Phase) {
        if self.on() {
            self.state.lock().unwrap().phase = Some(phase);
        }
    }

    /// Close the open op and open `op` of `graph`. A no-op while the log is off.
    pub(crate) fn begin_op(&self, graph: &Graph, op: &Op) {
        if !self.on() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        close(&mut s);
        s.op = classify(graph, op).map(|(role, name, kv)| OpenOp {
            role,
            name,
            kv,
            dispatched: false,
            tagged: false,
        });
    }

    /// Close the open op: the end of a forward's ops.
    pub(crate) fn end_op(&self) {
        if self.on() {
            close(&mut self.state.lock().unwrap());
        }
    }

    /// Mark the next dispatch.
    pub(crate) fn mark_next(&self, m: Mark) {
        self.state.lock().unwrap().next = Some(m);
    }

    /// The mark the next dispatch would take, for a dispatcher that records one kernel as several
    /// dispatches and marks each the same.
    pub(crate) fn pending(&self) -> Option<Mark> {
        self.state.lock().unwrap().next
    }

    /// File one dispatch of `kernel` under the open op, with the mark set for it.
    pub(crate) fn dispatched(&self, kernel: &'static str) {
        let mut s = self.state.lock().unwrap();
        let mark = s.next.take();
        let (Some(phase), Some(op)) = (s.phase, s.op.as_mut()) else {
            return;
        };
        op.dispatched = true;
        let math = match mark {
            Some(Mark::Math(m)) => Some(m),
            _ => None,
        };
        op.tagged |= math.is_some();
        let (role, name, kv) = (op.role, op.name, op.kv);
        if mark.is_none() && role != OpRole::KvWrite {
            s.untagged.insert(Untagged {
                phase,
                role,
                op: name,
                kernel: Some(kernel),
            });
        }
        let mut add = |kv| {
            s.tags.insert(DispatchTag {
                phase,
                role,
                math,
                kv,
                kernel,
            });
        };
        match kv {
            [None, None] => add(None),
            _ => kv.into_iter().flatten().for_each(|f| add(Some(f))),
        }
    }

    /// The report of everything filed so far.
    pub(crate) fn report(&self) -> OpMathReport {
        let s = self.state.lock().unwrap();
        OpMathReport::from_tags(&s.tags, &s.untagged)
    }
}

/// Close `s`'s open op, keeping it as untagged when it dispatched and none of its dispatches
/// carried a data type, for a role that always does arithmetic. A mark still pending is dropped:
/// it belonged to a dispatch that was never recorded.
fn close(s: &mut State) {
    s.next = None;
    let (Some(op), Some(phase)) = (s.op.take(), s.phase) else {
        return;
    };
    if op.dispatched && !op.tagged && op.role != OpRole::KvWrite {
        s.untagged.insert(Untagged {
            phase,
            role: op.role,
            op: op.name,
            kernel: None,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::op_math::Int8Act;
    use infr_core::TensorDesc;

    /// A graph holding one Linear and one Attention over a q8_0 K and an f16 V cache.
    fn graph() -> (Graph, Op, Op) {
        let mut g = Graph::new();
        let t = |g: &mut Graph, dt| g.internal(TensorDesc::new(vec![64], dt));
        let (x, w, y) = (
            t(&mut g, DType::F32),
            t(&mut g, DType::Q4K),
            t(&mut g, DType::F32),
        );
        let (k, v) = (t(&mut g, DType::Q8_0), t(&mut g, DType::F16));
        let lin = Op::Linear {
            x,
            weight: w,
            dst: y,
            m: 1,
            in_f: 64,
            out_f: 1,
            w_off: 0,
        };
        let attn = Op::Attention {
            q: x,
            k_cache: k,
            v_cache: v,
            dst: y,
            rows: 1,
            kv_len: 1,
            n_head: 1,
            n_kv: 1,
            head_dim: 64,
            scale: 1.0,
            mask: infr_core::AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        };
        (g, lin, attn)
    }

    /// A mark lands on the dispatch after it and no other; the phase and KV formats are the open
    /// op's; nothing is filed while off.
    #[test]
    fn marks_file_under_the_open_op() {
        let (g, lin, attn) = graph();
        let log = OpMathLog::default();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, &lin);
        log.mark_next(Mark::Math(Math::F32));
        log.dispatched("k");
        assert_eq!(log.report(), OpMathReport::default(), "filed while off");
        log.enable();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, &lin);
        log.mark_next(Mark::Neutral);
        log.dispatched("quant_q8");
        log.mark_next(Mark::Math(Math::Int8(Int8Act::Block32)));
        log.dispatched("mmq");
        log.mark_next(Mark::Neutral);
        log.dispatched("reduce");
        log.set_phase(Phase::Decode);
        log.begin_op(&g, &attn);
        log.mark_next(Mark::Math(Math::F32));
        log.dispatched("split");
        log.end_op();
        let r = log.report();
        assert_eq!(r.prefill.linear, vec![Math::Int8(Int8Act::Block32)]);
        assert_eq!(
            r.prefill.linear_kernels(),
            vec![(Math::Int8(Int8Act::Block32), "mmq")]
        );
        assert!(r.prefill.untagged.is_empty() && r.decode.untagged.is_empty());
        assert_eq!(r.decode.attention, vec![Math::F32]);
        assert_eq!(r.decode.kv, vec![DType::F16, DType::Q8_0]);
        assert!(r.decode.linear.is_empty());
    }

    /// An unmarked dispatch is untagged even beside a tagged one in the same op, and an op with
    /// only neutral dispatches is untagged as a whole.
    #[test]
    fn an_unmarked_dispatch_is_untagged_beside_a_tagged_one() {
        let (g, lin, _) = graph();
        let log = OpMathLog::default();
        log.enable();
        log.set_phase(Phase::Decode);
        log.begin_op(&g, &lin);
        log.mark_next(Mark::Math(Math::F32));
        log.dispatched("router");
        log.dispatched("expert_gemm");
        log.begin_op(&g, &lin);
        log.mark_next(Mark::Neutral);
        log.dispatched("quant_only");
        log.end_op();
        let r = log.report();
        assert_eq!(r.decode.linear, vec![Math::F32]);
        assert_eq!(
            r.decode.untagged,
            vec![
                (OpRole::Linear, "Linear", None),
                (OpRole::Linear, "Linear", Some("expert_gemm")),
            ]
        );
    }

    /// Every dispatch the recorder records outside its dispatch helpers is marked in its source:
    /// a `self.math(..)` or `self.neutral()` since the dispatch before it in the same method. A
    /// dispatch in a `match` arm (`=> self.dispatch…`) shares the mark before its `match` with
    /// the other arms, so it needs one without taking it. Read off the source because the
    /// dispatches a model reaches depend on the device: a GPU run cannot see them all.
    #[test]
    fn every_recorder_dispatch_is_marked() {
        const HELPERS: &[&str] = &[
            "dispatch",
            "dispatch_wide",
            "dispatch3",
            "dispatch_indirect",
            "dispatch_gemv_chunked",
            "stamp",
        ];
        let src = include_str!("recorder.rs");
        let body = &src[..src
            .find("\nmod tests")
            .expect("recorder.rs has its tests module")];
        let (mut method, mut armed, mut checked) = ("", false, 0usize);
        let mut unmarked = Vec::new();
        for (i, line) in body.lines().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            let head = code
                .strip_prefix("    pub(crate) fn ")
                .or_else(|| code.strip_prefix("    pub fn "))
                .or_else(|| code.strip_prefix("    fn "));
            if let Some(h) = head {
                method = h.split(['(', '<']).next().unwrap_or("");
                armed = false;
                continue;
            }
            if HELPERS.contains(&method) {
                continue;
            }
            if code.contains("self.math(") || code.contains("self.neutral()") {
                armed = true;
                continue;
            }
            let dispatch = code.contains("self.stamp(")
                || code.match_indices("self.dispatch").any(|(at, m)| {
                    code[at + m.len()..]
                        .trim_start_matches(|c: char| c.is_alphanumeric() || c == '_')
                        .starts_with('(')
                });
            if !dispatch {
                continue;
            }
            checked += 1;
            if !armed {
                unmarked.push(format!("recorder.rs:{} in {method}", i + 1));
            }
            if !code.contains("=>") {
                armed = false;
            }
        }
        assert!(
            checked >= 150,
            "only {checked} dispatches found: the scan reads nothing"
        );
        assert!(unmarked.is_empty(), "unmarked dispatches: {unmarked:#?}");
    }

    /// A mark set and not taken before the op closes is dropped: the next op's first dispatch is
    /// untagged, not filed under it.
    #[test]
    fn a_pending_mark_is_cleared_at_an_op_boundary() {
        let (g, lin, _) = graph();
        let log = OpMathLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, &lin);
        log.mark_next(Mark::Math(Math::Int8(Int8Act::Block32)));
        log.begin_op(&g, &lin);
        assert_eq!(log.pending(), None);
        log.dispatched("gemv");
        log.end_op();
        let r = log.report();
        assert!(r.prefill.linear.is_empty(), "{}", r.prefill);
        assert!(r
            .prefill
            .untagged
            .contains(&(OpRole::Linear, "Linear", Some("gemv"))));
    }
}
