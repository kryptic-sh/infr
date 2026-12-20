//! The recording side of the precision report ([`infr_core::precision`]): the precision each
//! dispatch computed in, and what each dispatch rounded into the buffers it wrote.
//!
//! The adapter opens an op before lowering it ([`PrecisionLog::begin_op`]), giving the op's index
//! in its graph, its role and the KV formats it touches, and names the part of a routed-expert
//! FFN it is lowering ([`crate::recorder::Recorder::op_part`]). Every recorder dispatch is
//! marked as its kernel is chosen: one doing matrix or attention arithmetic with the
//! [`Precision`] it computes in ([`crate::recorder::Recorder::math`]), one that does none but
//! rounds what it writes with that rounding ([`crate::recorder::Recorder::rounds`]: an activation
//! quantize, an f16 store, a KV store or dequantize, the f16 probabilities), any other as neutral
//! ([`crate::recorder::Recorder::neutral`]: a split-K reduce, a softmax combine, a router's
//! top-k). The recorder's dispatch chokepoint then files each dispatch of the open op under the
//! phase the runner last marked. A dispatch of a Linear or attention op that carried no mark is
//! kept as [`Untagged`], as is such an op none of whose dispatches carried a precision, so a
//! kernel added without its mark shows, also beside tagged ones.
//!
//! Each tag is filed with the forward it ran in: the backend opens a forward per execute
//! ([`PrecisionLog::begin_forward`]), recorded or replayed, and numbers it by the forwards of the
//! same graph and phase before it ([`PrecisionLog::forwards_ran`]), so a report can tell a short
//! last prefill chunk's kernels from the chunks' before it.
//!
//! The chokepoint also sees the buffers each dispatch binds. The log remembers, per buffer, the
//! rounding the last dispatch to write it declared, and holds every dispatch of arithmetic to
//! what wrote its inputs ([`Precision::accepts`], [`Precision::needs`]): an int8 GEMM declared
//! with one quantizer that reads codes another one wrote, or that reads no quantizer's codes at
//! all, is kept as [`Inconsistent`]. A buffer is matched by its handle and the offset it is bound
//! at, which every quantizer and its GEMMs share.
//!
//! Off unless a caller asks for it ([`crate::VulkanBackend::record_precision`]): a recorder then
//! reads one bool per dispatch and the adapter one atomic per op.

use crate::recorder::FLASH_KV_TILE;
use infr_core::graph::{Graph, Op};
use infr_core::precision::{
    graph_id, Acc, Act, DispatchTag, GraphForwards, Inconsistent, Int8Block, Int8Quant,
    Int8Variant, KvRead, MinSum, OpRole, Part, Phase, Precision, PrecisionReport, QRound, Round,
    Rounds, ScaleType, Untagged, Weight,
};
use infr_core::DType;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// What the next dispatch was marked as where its kernel was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mark {
    /// Matrix or attention arithmetic in this precision.
    Math(Precision),
    /// No arithmetic of its own; rounds what it writes.
    Rounds(Rounds),
    /// No arithmetic of its own, and nothing rounded.
    Neutral,
}

/// A bound buffer: its handle and the offset it is bound at.
pub(crate) type BufKey = (u64, u64);

/// The op being lowered.
#[derive(Clone, Copy)]
struct OpenOp {
    role: OpRole,
    name: &'static str,
    /// The op's graph ([`graph_id`]).
    graph: u64,
    index: u32,
    part: Part,
    /// The KV formats the op reads or writes (K then V; one where they are the same).
    kv: [Option<DType>; 2],
    /// The data type of the weight each part of the op reads ([`part_weights`]).
    weights: PartWeights,
    dispatched: bool,
    tagged: bool,
}

/// The forward being executed.
#[derive(Clone, Copy)]
struct OpenForward {
    /// Its phase and graph ([`graph_id`]).
    key: (Phase, u64),
    /// Its number among that graph's forwards in that phase.
    n: u32,
    /// Whether an op of it was opened: a forward that replays a recording opens none.
    recorded: bool,
}

#[derive(Default)]
struct State {
    phase: Option<Phase>,
    op: Option<OpenOp>,
    /// The mark the next dispatch takes.
    next: Option<Mark>,
    forward: Option<OpenForward>,
    /// The forwards each graph has run in each phase.
    forwards_run: HashMap<(Phase, u64), GraphForwards>,
    /// Each distinct tag, with the forward it was filed in.
    tags: HashSet<(u32, DispatchTag)>,
    untagged: HashSet<Untagged>,
    inconsistent: HashSet<Inconsistent>,
    /// The rounding the last dispatch to write each buffer declared; a buffer whose last writer
    /// rounded nothing is absent.
    written: HashMap<BufKey, Rounds>,
}

/// One backend's precision log.
#[derive(Default)]
pub(crate) struct PrecisionLog {
    on: AtomicBool,
    state: Mutex<State>,
}

impl PrecisionLog {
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

    /// Open a forward of `graph` in the phase last set: the tags filed until
    /// [`Self::forwards_ran`] carry its number. Reopening the forward still open, as the
    /// execute after a declined chain does, keeps what that forward already recorded. A no-op
    /// while the log is off.
    pub(crate) fn begin_forward(&self, graph: &Graph) {
        if !self.on() {
            return;
        }
        let id = graph_id(graph);
        let mut s = self.state.lock().unwrap();
        let open = s.forward;
        s.forward = s.phase.map(|phase| {
            let key = (phase, id);
            let n = s.forwards_run.get(&key).map_or(0, |f| f.run);
            OpenForward {
                key,
                n,
                recorded: open.is_some_and(|o| o.key == key && o.n == n && o.recorded),
            }
        });
    }

    /// Close the open forward, which ran `n` forwards of its graph (a chained decode runs
    /// several from one recording). Every one replayed a recording but the first, when that one
    /// opened an op: it made the recording the rest replay. A forward opened but never run (a
    /// declined chain) is not counted, so the execute that runs it in its place takes its
    /// number.
    pub(crate) fn forwards_ran(&self, n: u32) {
        if !self.on() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        if let Some(open) = s.forward.take() {
            let f = s.forwards_run.entry(open.key).or_default();
            let first_replayed = open.n + u32::from(open.recorded);
            f.replayed.extend(first_replayed..open.n + n);
            f.run += n;
        }
    }

    /// Close the open op and open `op`, the op at `index` of `graph`. A no-op while the log is
    /// off.
    pub(crate) fn begin_op(&self, graph: &Graph, index: usize, op: &Op) {
        if !self.on() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        close(&mut s);
        let id = graph_id(graph);
        let phase = s.phase;
        if let Some(open) = s.forward.as_mut() {
            open.recorded |= Some(open.key) == phase.map(|p| (p, id));
        }
        let index = u32::try_from(index).expect("a graph holds fewer than 2^32 ops");
        s.op = infr_core::precision::classify(graph, op).map(|(role, name, kv)| OpenOp {
            role,
            name,
            graph: id,
            index,
            part: Part::Whole,
            kv,
            weights: part_weights(graph, op),
            dispatched: false,
            tagged: false,
        });
    }

    /// File the open op's later dispatches under `part`, until the op closes.
    pub(crate) fn set_part(&self, part: Part) {
        if let Some(op) = self.state.lock().unwrap().op.as_mut() {
            op.part = part;
        }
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

    /// File one dispatch of `kernel` under the open op, with the mark set for it. `buffers` are
    /// the buffers it binds, the last `n_out` of them the ones it writes.
    pub(crate) fn dispatched(&self, kernel: &'static str, buffers: &[BufKey], n_out: usize) {
        let mut s = self.state.lock().unwrap();
        let mark = s.next.take();
        let (reads, writes) = buffers.split_at(buffers.len() - n_out);
        if let (Some(phase), Some(op)) = (s.phase, s.op) {
            file(&mut s, phase, op, mark, kernel, reads);
        }
        for w in writes {
            match mark {
                Some(Mark::Rounds(r)) => {
                    s.written.insert(*w, r);
                }
                _ => {
                    s.written.remove(w);
                }
            }
        }
    }

    /// Drop what the log remembers of `buffer`'s last writer: the buffer was freed (its handle may
    /// come back for another buffer) or the host wrote it. A no-op while the log is off.
    pub(crate) fn forget(&self, buffer: BufKey) {
        if self.on() {
            self.state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .written
                .remove(&buffer);
        }
    }

    /// Every distinct dispatch tag filed so far, in a fixed order, for the per-kernel harness that
    /// holds each one to the precision table.
    #[cfg(test)]
    pub(crate) fn tags(&self) -> Vec<DispatchTag> {
        let mut tags: Vec<DispatchTag> = self
            .state
            .lock()
            .unwrap()
            .tags
            .iter()
            .map(|&(_, t)| t)
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        tags.sort_by_key(|t| (t.phase, t.graph, t.index, t.part, t.kernel));
        tags
    }

    /// Every distinct dispatch filed so far as `(forward, phase, op index, kernel)`, sorted.
    #[cfg(test)]
    fn forward_tags(&self) -> Vec<(u32, Phase, u32, &'static str)> {
        let s = self.state.lock().unwrap();
        let mut v: Vec<_> = s
            .tags
            .iter()
            .map(|(f, t)| (*f, t.phase, t.index, t.kernel))
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// The report of everything filed so far.
    pub(crate) fn report(&self) -> PrecisionReport {
        let s = self.state.lock().unwrap();
        PrecisionReport::from_forward_tags(
            s.tags.iter().map(|(f, t)| (*f, t)),
            s.forwards_run
                .iter()
                .map(|(&(phase, graph), f)| (phase, graph, f.clone())),
            &s.untagged,
            &s.inconsistent,
        )
    }
}

/// File a dispatch of `kernel` with `mark` under the open `op`: its tag, an untagged record when
/// it carried no mark, and an inconsistent one when its precision disagrees with what wrote the
/// buffers it `reads`.
fn file(
    s: &mut State,
    phase: Phase,
    op: OpenOp,
    mark: Option<Mark>,
    kernel: &'static str,
    reads: &[BufKey],
) {
    let role = if op.part == Part::Router {
        OpRole::Router
    } else {
        op.role
    };
    let open = s.op.as_mut().expect("filed under an open op");
    open.dispatched = true;
    let prec = match mark {
        Some(Mark::Math(p)) => Some(p),
        _ => None,
    };
    open.tagged |= prec.is_some();
    if mark.is_none() && role != OpRole::KvWrite {
        s.untagged.insert(Untagged {
            phase,
            role,
            op: op.name,
            kernel: Some(kernel),
        });
    }
    if let Some(p) = prec {
        let inputs: Vec<Rounds> = reads
            .iter()
            .filter_map(|b| s.written.get(b))
            .copied()
            .collect();
        let mut flag = |read, weight| {
            s.inconsistent.insert(Inconsistent {
                phase,
                op: op.name,
                graph: op.graph,
                index: op.index,
                kernel,
                declared: p,
                read,
                weight,
            });
        };
        for &r in &inputs {
            if !p.accepts(r) {
                flag(Some(r), None);
            }
        }
        if let Some(needs) = p.needs() {
            if !inputs.iter().any(|&r| needs(r)) {
                flag(None, None);
            }
        }
        // `Weight::F32` says the weight is stored F32, which exempts the dispatch from
        // `PhaseMath::mixed`: hold it to the weight the graph declares for this part.
        if let Precision::Linear {
            weight: Weight::F32,
            ..
        } = p
        {
            if let Some(dt) = op.weights.of(op.part).filter(|&dt| dt != DType::F32) {
                flag(None, Some(dt));
            }
        }
    }
    let rounds = match mark {
        Some(Mark::Rounds(r)) => Some(r),
        _ => None,
    };
    let router_row = crate::precision_table::is_f32_router_kernel(kernel);
    // A forward of another graph or phase than the open op's (an op opened outside an execute)
    // files as forward 0.
    let forward = match s.forward {
        Some(f) if f.key == (phase, op.graph) => f.n,
        _ => 0,
    };
    let mut add = |kv| {
        s.tags.insert((
            forward,
            DispatchTag {
                phase,
                role,
                op: op.name,
                graph: op.graph,
                index: op.index,
                part: op.part,
                prec,
                rounds,
                kv,
                kernel,
                router_row,
            },
        ));
    };
    match op.kv {
        [None, None] => add(None),
        kv => kv.into_iter().flatten().for_each(|f| add(Some(f))),
    }
}

/// The data type of the weight each part of a projection op reads, as the graph declares it:
/// `None` for a part that reads no weight the log knows of (attention, a KV store, a routed-expert
/// FFN's dispatches before it names a part). Where a part reads two weights (the experts' gate
/// and up banks), a non-F32 one is the one kept, so that `Weight::F32` over either is caught.
/// The two are folded because the log cannot tell them apart: the adapter files the gate and up
/// GEMMs alike under [`Part::ExpertsGateUp`], and no dispatch says which bank it read. The cost is
/// that a correct `Weight::F32` over an F32 gate bank beside a quantized up bank is flagged too;
/// telling them apart needs a part per bank.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PartWeights {
    whole: Option<DType>,
    router: Option<DType>,
    gate_up: Option<DType>,
    down: Option<DType>,
}

impl PartWeights {
    fn of(self, part: Part) -> Option<DType> {
        match part {
            Part::Whole => self.whole,
            Part::Router => self.router,
            Part::ExpertsGateUp => self.gate_up,
            Part::ExpertsDown => self.down,
        }
    }
}

/// [`PartWeights`] of `op` in `graph`.
fn part_weights(graph: &Graph, op: &Op) -> PartWeights {
    let dt = |t| graph.desc(t).dtype;
    match op {
        Op::Linear { weight, .. } => PartWeights {
            whole: Some(dt(*weight)),
            ..PartWeights::default()
        },
        Op::MoeRoute { router, .. } => PartWeights {
            whole: Some(dt(*router)),
            ..PartWeights::default()
        },
        Op::MoeFfn {
            router,
            gate_exps,
            up_exps,
            down_exps,
            ..
        } => {
            let (gate, up) = (dt(*gate_exps), dt(*up_exps));
            PartWeights {
                whole: None,
                router: Some(dt(*router)),
                gate_up: Some(if gate == DType::F32 { up } else { gate }),
                down: Some(dt(*down_exps)),
            }
        }
        _ => PartWeights::default(),
    }
}

/// Close `s`'s open op, keeping it as untagged when it dispatched and none of its dispatches
/// carried a precision, for a role that always does arithmetic. A mark still pending is dropped:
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

// ─── the precisions the recorder declares ─────────────────────────────────────────────────

/// `quant_q8.comp`'s plain build.
pub(crate) const Q8_PLAIN: Int8Quant = Int8Quant {
    block: Int8Block::B32,
    variant: Int8Variant::Plain,
    scale: ScaleType::F16,
    rounding: QRound::TiesEven,
};

/// `quant_q8.comp -DHI`.
pub(crate) const Q8_OUTLIER: Int8Quant = Int8Quant {
    variant: Int8Variant::Outlier,
    ..Q8_PLAIN
};

/// `quant_q8.comp -DLO`.
pub(crate) const Q8_TWO_CODE: Int8Quant = Int8Quant {
    variant: Int8Variant::TwoCode,
    ..Q8_PLAIN
};

/// `quant_q8_row.comp`.
pub(crate) const Q8_ROW: Int8Quant = Int8Quant {
    block: Int8Block::Row,
    ..Q8_PLAIN
};

/// The plain quantizer fused into `native_mmv_mrow -DFUSE_QUANT`, whose scales and sums stay
/// f32.
pub(crate) const Q8_FUSED: Int8Quant = Int8Quant {
    scale: ScaleType::F32,
    ..Q8_PLAIN
};

/// An f32 kernel over native f32 weights (no dequantization or widening): `linear_f32r*`,
/// `linear_f32_mo`, `native_gemm_fma_f32`, `matmul_f32`, `e2b_gate`.
pub(crate) const F32_WEIGHT_LINEAR: Precision = Precision::Linear {
    act: Act::F32,
    weight: Weight::F32,
    acc: Acc::F32,
};

/// An f32 kernel over weights decoded exactly: the dequantizing GEMVs and the fp32 GEMMs.
pub(crate) const F32_LINEAR: Precision = Precision::Linear {
    act: Act::F32,
    weight: Weight::Widened,
    acc: Acc::F32,
};

/// An int8 GEMM or GEMV over the weight's codes, reading activations `quant` wrote. Every int8
/// kernel takes a weight's minimum per 32-element block (Q4_K, Q5_K, Q4_1, Q5_1) against the
/// block sum its quantizer stored, so each declares [`MinSum::Stored`] whatever format it runs
/// on, and a routed-expert FFN's split gate and up GEMMs, whose formats can differ, declare
/// alike. The row quantizer stores no sum and no kernel reading it has a minimum.
pub(crate) const fn int8(quant: Int8Quant) -> Precision {
    let min = match quant.block {
        Int8Block::B32 => MinSum::Stored,
        Int8Block::Row => MinSum::None,
    };
    Precision::Linear {
        act: Act::Int8 {
            quant,
            fused: false,
        },
        weight: Weight::Int8Codes { min },
        acc: Acc::I32,
    }
}

/// The int8 GEMV that quantizes its own activations ([`Q8_FUSED`]).
pub(crate) const INT8_FUSED: Precision = Precision::Linear {
    act: Act::Int8 {
        quant: Q8_FUSED,
        fused: true,
    },
    weight: Weight::Int8Codes {
        min: MinSum::Stored,
    },
    acc: Acc::I32,
};

/// An f16 cooperative-matrix (or cooperative-vector) kernel over a weight of format `dt` staged
/// as f16.
pub(crate) fn f16_operand(dt: DType) -> Precision {
    Precision::Linear {
        act: Act::F16,
        weight: Weight::f16_from(dt),
        acc: Acc::F32,
    }
}

/// A bf16 kernel over a weight of format `dt` staged as bf16.
pub(crate) fn bf16_operand(dt: DType) -> Precision {
    Precision::Linear {
        act: Act::Bf16,
        weight: Weight::bf16_from(dt),
        acc: Acc::F32,
    }
}

/// The FP8 cooperative-matrix GEMM: row-scaled FP8 activations, the Q8_0 weight cast to FP8.
pub(crate) const FP8: Precision = Precision::Linear {
    act: Act::Fp8,
    weight: Weight::Fp8,
    acc: Acc::F32,
};

/// Attention with an f16 Q, K and V read as `k` and `v`, and scores and probabilities in f32
/// registers: the scalar decode and non-coopmat prefill kernels.
pub(crate) const fn attn_f32(k: KvRead, v: KvRead) -> Precision {
    Precision::Attention {
        q: Round::F16,
        k,
        v,
        s: Round::None,
        p: Round::None,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile: None,
    }
}

/// [`attn_f32`] over K and V as stored.
pub(crate) const ATTN_F32: Precision = attn_f32(KvRead::Stored, KvRead::Stored);

/// Cooperative-matrix flash attention reading K and V as `k` and `v`: f32 scores, f16
/// probabilities into P·V against each [`FLASH_KV_TILE`]-key block's running max.
pub(crate) const fn attn_flash(k: KvRead, v: KvRead) -> Precision {
    Precision::Attention {
        q: Round::F16,
        k,
        v,
        s: Round::None,
        p: Round::F16,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile: Some(FLASH_KV_TILE as u32),
    }
}

/// [`attn_flash`] over K and V as stored.
pub(crate) const ATTN_FLASH: Precision = attn_flash(KvRead::Stored, KvRead::Stored);

/// The three-pass cooperative-matrix attention: Q scaled and rounded to f16 again by Q·Kᵀ, which
/// stores f32 scores, and the softmax overwrites them with f16 probabilities. Every dispatch of
/// the op declares it alike, `attn_pv`'s too, so that the op files one precision.
pub(crate) const ATTN_THREE_PASS: Precision = Precision::Attention {
    q: Round::F16,
    k: KvRead::Stored,
    v: KvRead::Stored,
    s: Round::None,
    p: Round::F16,
    acc: Acc::F32,
    q_scaled: true,
    kv_tile: None,
};

/// [`ATTN_THREE_PASS`] with the scores rounded to f16 as well: the `F16_SCORES` builds of the
/// three-pass kernels, which take a tile too big to bind at 4 bytes a score.
pub(crate) const ATTN_THREE_PASS_S16: Precision = Precision::Attention {
    q: Round::F16,
    k: KvRead::Stored,
    v: KvRead::Stored,
    s: Round::F16,
    p: Round::F16,
    acc: Acc::F32,
    q_scaled: true,
    kv_tile: None,
};

/// Attention over an f32 Q and exactly decoded K and V, all in f32: multi-head latent attention
/// (`mla.comp`) and the standalone causal kernel (`attn.comp`).
pub(crate) const ATTN_F32_Q: Precision = Precision::Attention {
    q: Round::None,
    k: KvRead::Stored,
    v: KvRead::Stored,
    s: Round::None,
    p: Round::None,
    acc: Acc::F32,
    q_scaled: false,
    kv_tile: None,
};

/// How an attention kernel reads its K and V when `dt` names the quantized format it decodes
/// inline and rounds to f16 as the dequantize prepass would store it (`attn_partial`'s
/// `mlround`, the flash kernels' `-DDEQUANT` staging), or `None` when it reads them as stored.
pub(crate) fn kv_inline(dt: Option<DType>) -> KvRead {
    match dt {
        Some(_) => KvRead::F16Inline,
        None => KvRead::Stored,
    }
}

/// A KV store of a source rounded to f16 (the roped K) or kept f32 (V) into a cache of `dst`.
pub(crate) fn kv_store(src_f16: bool, dst: DType) -> Rounds {
    Rounds::Kv {
        src: if src_f16 { Round::F16 } else { Round::None },
        dst,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::precision::{Inconsistent, Int8Act, Math};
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

    /// Buffers standing for the activation `x`, its int8 codes `qa`, and an output `y`.
    const X: BufKey = (1, 0);
    const QA: BufKey = (2, 0);
    const Y: BufKey = (3, 0);

    /// A dispatch of `kernel` marked `m`, reading `reads` and writing `writes`.
    fn run(log: &PrecisionLog, m: Mark, kernel: &'static str, reads: &[BufKey], writes: &[BufKey]) {
        log.mark_next(m);
        let all: Vec<BufKey> = reads.iter().chain(writes).copied().collect();
        log.dispatched(kernel, &all, writes.len());
    }

    /// A mark lands on the dispatch after it and no other; the phase, op index and KV formats are
    /// the open op's; nothing is filed while off.
    #[test]
    fn marks_file_under_the_open_op() {
        let (g, lin, attn) = graph();
        let log = PrecisionLog::default();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, 0, &lin);
        run(&log, Mark::Math(F32_LINEAR), "k", &[X], &[Y]);
        assert_eq!(log.report(), PrecisionReport::default(), "filed while off");
        log.enable();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, 4, &lin);
        run(
            &log,
            Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
            "quant_q8",
            &[X],
            &[QA],
        );
        run(&log, Mark::Math(int8(Q8_PLAIN)), "mmq", &[QA], &[Y]);
        run(&log, Mark::Neutral, "reduce", &[Y], &[Y]);
        log.set_phase(Phase::Decode);
        log.begin_op(&g, 9, &attn);
        run(&log, Mark::Math(ATTN_F32), "split", &[X], &[Y]);
        log.end_op();
        let r = log.report();
        assert_eq!(r.prefill.linear, vec![Math::Int8(Int8Act::Block32)]);
        assert_eq!(
            r.prefill.linear_kernels(),
            vec![(Math::Int8(Int8Act::Block32), "mmq")]
        );
        assert!(r.prefill.untagged.is_empty() && r.decode.untagged.is_empty());
        assert!(r.inconsistent().next().is_none(), "{r}");
        let op = &r.prefill.ops[&(graph_id(&g), 4)];
        assert_eq!(op.math, vec![(Part::Whole, int8(Q8_PLAIN), "mmq")]);
        assert_eq!(op.rounds, vec![(Rounds::ActInt8(Q8_PLAIN), "quant_q8")]);
        assert_eq!(r.decode.attention, vec![Math::F32]);
        assert_eq!(r.decode.ops[&(graph_id(&g), 9)].name, "Attention");
        assert_eq!(r.decode.kv, vec![DType::F16, DType::Q8_0]);
        assert!(r.decode.linear.is_empty());
    }

    /// One forward of `g` that opens op 0 and files one dispatch of `kernel` under it, counted
    /// as run.
    fn recorded_forward(log: &PrecisionLog, g: &Graph, lin: &Op, kernel: &'static str) {
        log.begin_forward(g);
        log.begin_op(g, 0, lin);
        run(log, Mark::Math(F32_LINEAR), kernel, &[X], &[Y]);
        log.end_op();
        log.forwards_ran(1);
    }

    /// Each execute of a graph in a phase takes the next number, recorded or replayed, and the
    /// report counts them and names the replayed ones.
    #[test]
    fn forwards_are_numbered_per_graph_and_phase() {
        let (g, lin, _) = graph();
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        recorded_forward(&log, &g, &lin, "a");
        recorded_forward(&log, &g, &lin, "b");
        // A replay opens no op.
        log.begin_forward(&g);
        log.forwards_ran(1);
        recorded_forward(&log, &g, &lin, "c");
        assert_eq!(
            log.forward_tags(),
            vec![
                (0, Phase::Prefill, 0, "a"),
                (1, Phase::Prefill, 0, "b"),
                (3, Phase::Prefill, 0, "c"),
            ]
        );
        let r = log.report();
        assert_eq!(
            r.prefill.graph_forwards[&graph_id(&g)],
            GraphForwards {
                run: 4,
                replayed: vec![2],
            }
        );
        assert!(r.decode.graph_forwards.is_empty(), "{r}");
    }

    /// A chain of `n` steps counts `n` forwards: when it made its recording the first filed it
    /// and the rest replayed it; otherwise all of them replayed.
    #[test]
    fn a_chain_counts_every_step_it_ran() {
        let (g, lin, _) = graph();
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Decode);
        log.begin_forward(&g);
        log.begin_op(&g, 0, &lin);
        run(&log, Mark::Math(F32_LINEAR), "a", &[X], &[Y]);
        log.end_op();
        log.forwards_ran(3);
        log.begin_forward(&g);
        log.forwards_ran(2);
        recorded_forward(&log, &g, &lin, "b");
        assert_eq!(
            log.forward_tags(),
            vec![(0, Phase::Decode, 0, "a"), (5, Phase::Decode, 0, "b")]
        );
        assert_eq!(
            log.report().decode.graph_forwards[&graph_id(&g)],
            GraphForwards {
                run: 6,
                replayed: vec![1, 2, 3, 4],
            }
        );
    }

    /// A chain that declined runs nothing and counts nothing: the execute that runs its forward
    /// instead takes its number.
    #[test]
    fn a_declined_chain_counts_no_forward() {
        let (g, lin, _) = graph();
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Decode);
        log.begin_forward(&g);
        recorded_forward(&log, &g, &lin, "a");
        assert_eq!(log.forward_tags(), vec![(0, Phase::Decode, 0, "a")]);
        assert_eq!(
            log.report().decode.graph_forwards[&graph_id(&g)],
            GraphForwards {
                run: 1,
                replayed: vec![],
            }
        );
    }

    /// A chain that made its recording and then declined leaves its forward open; the execute
    /// that runs that forward in its place replays the recording, and the forward still counts
    /// as the one that filed it, not as a replay.
    #[test]
    fn a_forward_recorded_by_a_declined_chain_is_not_a_replay() {
        let (g, lin, _) = graph();
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Decode);
        log.begin_forward(&g);
        log.begin_op(&g, 0, &lin);
        run(&log, Mark::Math(F32_LINEAR), "a", &[X], &[Y]);
        log.end_op();
        // Declined: nothing counted. The execute replays what the chain recorded.
        log.begin_forward(&g);
        log.forwards_ran(1);
        log.begin_forward(&g);
        log.forwards_ran(1);
        assert_eq!(log.forward_tags(), vec![(0, Phase::Decode, 0, "a")]);
        assert_eq!(
            log.report().decode.graph_forwards[&graph_id(&g)],
            GraphForwards {
                run: 2,
                replayed: vec![1],
            }
        );
    }

    /// An op of another graph than the open forward's, or filed after the phase changed, files
    /// as forward 0 and marks the open forward as no recording.
    #[test]
    fn an_op_of_another_graph_or_phase_files_as_forward_0() {
        let (g, lin, _) = graph();
        let mut other = g.clone();
        other.push(lin.clone());
        assert_ne!(graph_id(&g), graph_id(&other));
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        recorded_forward(&log, &g, &lin, "a");
        log.begin_forward(&g);
        log.begin_op(&other, 0, &lin);
        run(&log, Mark::Math(F32_LINEAR), "other_graph", &[X], &[Y]);
        log.set_phase(Phase::Decode);
        log.begin_op(&g, 0, &lin);
        run(&log, Mark::Math(F32_LINEAR), "other_phase", &[X], &[Y]);
        log.end_op();
        log.forwards_ran(1);
        assert_eq!(
            log.forward_tags(),
            vec![
                (0, Phase::Prefill, 0, "a"),
                (0, Phase::Prefill, 0, "other_graph"),
                (0, Phase::Decode, 0, "other_phase"),
            ]
        );
        assert_eq!(
            log.report().prefill.graph_forwards[&graph_id(&g)],
            GraphForwards {
                run: 2,
                replayed: vec![1],
            }
        );
    }

    /// An unmarked dispatch is untagged even beside a tagged one in the same op, and an op with
    /// only neutral dispatches is untagged as a whole.
    #[test]
    fn an_unmarked_dispatch_is_untagged_beside_a_tagged_one() {
        let (g, lin, _) = graph();
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Decode);
        log.begin_op(&g, 0, &lin);
        run(&log, Mark::Math(F32_LINEAR), "router", &[X], &[Y]);
        log.dispatched("expert_gemm", &[X, Y], 1);
        log.begin_op(&g, 1, &lin);
        run(&log, Mark::Neutral, "quant_only", &[X], &[Y]);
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

    /// A mark set and not taken before the op closes is dropped: the next op's first dispatch is
    /// untagged, not filed under it.
    #[test]
    fn a_pending_mark_is_cleared_at_an_op_boundary() {
        let (g, lin, _) = graph();
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, 0, &lin);
        log.mark_next(Mark::Math(int8(Q8_PLAIN)));
        log.begin_op(&g, 1, &lin);
        assert_eq!(log.pending(), None);
        log.dispatched("gemv", &[X, Y], 1);
        log.end_op();
        let r = log.report();
        assert!(r.prefill.linear.is_empty(), "{}", r.prefill);
        assert!(r
            .prefill
            .untagged
            .contains(&(OpRole::Linear, "Linear", Some("gemv"))));
    }

    /// The planted mis-tag: an int8 GEMM declared with the plain quantizer that reads codes the
    /// outlier quantizer wrote is inconsistent, and so is one that reads no quantizer's codes;
    /// declared as what wrote its input it is not. The rounding a buffer carries is its last
    /// writer's, across ops: a later write that rounds nothing clears it.
    #[test]
    fn a_gemm_declared_with_another_quantizer_than_wrote_its_input_is_inconsistent() {
        let (g, lin, _) = graph();
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, 3, &lin);
        log.set_part(Part::ExpertsGateUp);
        run(
            &log,
            Mark::Rounds(Rounds::ActInt8(Q8_OUTLIER)),
            "quant_q8_hi",
            &[X],
            &[QA],
        );
        run(&log, Mark::Math(int8(Q8_OUTLIER)), "mmq_hi", &[QA], &[Y]);
        assert!(log.report().inconsistent().next().is_none());
        // The same codes, read by a GEMM of another op declared with the plain quantizer.
        log.begin_op(&g, 4, &lin);
        run(&log, Mark::Math(int8(Q8_PLAIN)), "mmq", &[QA], &[Y]);
        // An f32 GEMV reading int8 codes.
        run(&log, Mark::Math(F32_LINEAR), "gemv", &[QA], &[Y]);
        // `qa` rewritten by a dispatch that rounds nothing: an int8 GEMM reading it has no
        // quantizer behind it.
        run(&log, Mark::Neutral, "copy", &[X], &[QA]);
        run(&log, Mark::Math(int8(Q8_PLAIN)), "mmq_stale", &[QA], &[Y]);
        // A freed or host-written buffer forgets its writer: the codes are gone.
        run(
            &log,
            Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
            "quant_q8",
            &[X],
            &[QA],
        );
        log.forget(QA);
        run(
            &log,
            Mark::Math(int8(Q8_PLAIN)),
            "mmq_forgotten",
            &[QA],
            &[Y],
        );
        // The fused GEMV quantizes its own input and reads none.
        run(&log, Mark::Math(INT8_FUSED), "mmv_fuseq", &[X], &[Y]);
        log.end_op();
        let r = log.report();
        let bad = |kernel, declared, read| Inconsistent {
            phase: Phase::Prefill,
            op: "Linear",
            graph: graph_id(&g),
            index: 4,
            kernel,
            declared,
            read,
            weight: None,
        };
        assert_eq!(
            r.prefill.inconsistent,
            vec![
                bad("gemv", F32_LINEAR, Some(Rounds::ActInt8(Q8_OUTLIER))),
                bad("mmq", int8(Q8_PLAIN), Some(Rounds::ActInt8(Q8_OUTLIER))),
                bad("mmq_forgotten", int8(Q8_PLAIN), None),
                bad("mmq_stale", int8(Q8_PLAIN), None),
            ]
        );
        assert_eq!(
            r.prefill.ops[&(graph_id(&g), 3)].math,
            vec![(Part::ExpertsGateUp, int8(Q8_OUTLIER), "mmq_hi")]
        );
        assert!(r.to_string().contains("INCONSISTENT"), "{r}");
    }

    /// The parts of an op file their own precisions, so a router in f32 beside int8 experts is no
    /// conflict, while two precisions in one part are. The part resets when the next op opens.
    #[test]
    fn parts_separate_an_ops_precisions() {
        let (g, lin, _) = graph();
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Decode);
        log.begin_op(&g, 2, &lin);
        log.set_part(Part::Router);
        run(&log, Mark::Math(F32_LINEAR), "router", &[X], &[Y]);
        log.set_part(Part::ExpertsGateUp);
        run(
            &log,
            Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
            "quant_q8",
            &[X],
            &[QA],
        );
        run(&log, Mark::Math(int8(Q8_PLAIN)), "mmq", &[QA], &[Y]);
        log.begin_op(&g, 5, &lin);
        run(&log, Mark::Math(F32_LINEAR), "gemv", &[X], &[Y]);
        run(
            &log,
            Mark::Math(f16_operand(DType::Q4K)),
            "coopmat",
            &[X],
            &[Y],
        );
        log.end_op();
        let r = log.report();
        assert_eq!(
            r.decode.conflicts,
            vec![(graph_id(&g), 5, Part::Whole)],
            "{r}"
        );
        assert_eq!(r.decode.ops[&(graph_id(&g), 5)].math.len(), 2);
    }

    /// `Weight::F32` exempts a dispatch from `PhaseMath::mixed`, so the log holds it to the weight
    /// the graph declares for the part it runs in: over a non-F32 weight it is inconsistent, naming
    /// that weight's type; over an F32 one, or as `Weight::Widened` over a quantized one, it is
    /// not.
    #[test]
    fn an_f32_weight_declared_over_a_non_f32_weight_is_inconsistent() {
        let (g, lin_q4k, _) = graph();
        let Op::Linear { x, dst, .. } = lin_q4k else {
            unreachable!()
        };
        let mut g = g;
        let w_f32 = g.internal(TensorDesc::new(vec![64], DType::F32));
        let lin_f32 = Op::Linear {
            x,
            weight: w_f32,
            dst,
            m: 1,
            in_f: 64,
            out_f: 1,
            w_off: 0,
        };
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, 0, &lin_q4k);
        run(
            &log,
            Mark::Math(F32_WEIGHT_LINEAR),
            "f32_on_q4k",
            &[X],
            &[Y],
        );
        run(&log, Mark::Math(F32_LINEAR), "native_q4k", &[X], &[Y]);
        log.begin_op(&g, 1, &lin_f32);
        run(
            &log,
            Mark::Math(F32_WEIGHT_LINEAR),
            "linear_f32r_v4",
            &[X],
            &[Y],
        );
        log.end_op();
        let r = log.report();
        assert_eq!(
            r.prefill.inconsistent,
            vec![Inconsistent {
                phase: Phase::Prefill,
                op: "Linear",
                graph: graph_id(&g),
                index: 0,
                kernel: "f32_on_q4k",
                declared: F32_WEIGHT_LINEAR,
                read: None,
                weight: Some(DType::Q4K),
            }],
            "{r}"
        );
    }

    /// Plan 23 S5i through `PrecisionLog` + real `precision_table::TABLE` stems:
    /// - An int8-expert phase (`Op::MoeFfn` experts + `Op::MoeRoute` / `Part::Router`) with an
    ///   f32 router (`linear_f32r_v4`, `linear_f32_mo`) is NOT mixed.
    /// - A dense f32 `Op::Linear` running the exact same `linear_f32r_v4` kernel in an int8 phase
    ///   is not the router (`OpRole::Linear != OpRole::Router`), but its weight is stored F32, so
    ///   it is exempt as an F32-stored Linear and the phase is not mixed.
    /// - A router running on a non-router f32 kernel (`native_gemm_fma_f32`) is not the router but
    ///   is exempt as an F32-stored Linear; one on a widened-weight kernel (`native_q8_0`) mixes.
    /// - A router declared int8 conflicts.
    #[test]
    fn precision_log_applies_table_router_exemption_and_flags_int8_router_conflict() {
        use infr_core::graph::MoeGating;
        let mut g = Graph::new();
        let t = |g: &mut Graph, dt| g.internal(TensorDesc::new(vec![64], dt));
        let (x, y) = (t(&mut g, DType::F32), t(&mut g, DType::F32));
        let (w_f32, w_q4k) = (t(&mut g, DType::F32), t(&mut g, DType::Q4K));
        let lin = Op::Linear {
            x,
            weight: w_f32,
            dst: y,
            m: 1,
            in_f: 64,
            out_f: 1,
            w_off: 0,
        };
        let route = Op::MoeRoute {
            router_x: x,
            router: w_f32,
            exp_probs_b: None,
            dst_ids: y,
            dst_scores: None,
            ne: 64,
            n_expert: 4,
            n_used: 2,
            gating: MoeGating::Softmax,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        };
        let moe = Op::MoeFfn {
            x,
            router_x: x,
            router: w_f32,
            gate_exps: w_q4k,
            up_exps: w_q4k,
            down_exps: w_q4k,
            down_scale: None,
            fused_gate_up: false,
            dst: y,
            ne: 64,
            n_expert: 4,
            n_used: 2,
            n_ff_exp: 64,
            scale: 1.0,
            act: infr_core::Activation::Silu,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        };

        // 1. Int8-expert phase with f32 router (`MoeRoute` + `MoeFfn` Part::Router) -> NOT mixed.
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, 0, &route);
        run(
            &log,
            Mark::Math(F32_WEIGHT_LINEAR),
            "linear_f32r_mrow8_v4",
            &[X],
            &[Y],
        );
        run(&log, Mark::Neutral, "moe_topk", &[Y], &[Y]);
        log.begin_op(&g, 1, &moe);
        log.set_part(Part::Router);
        run(
            &log,
            Mark::Math(F32_WEIGHT_LINEAR),
            "linear_f32r_mrow8_v4",
            &[X],
            &[Y],
        );
        log.set_part(Part::ExpertsGateUp);
        run(&log, Mark::Neutral, "moe_topk", &[Y], &[Y]);
        run(
            &log,
            Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
            "quant_q8",
            &[X],
            &[QA],
        );
        run(
            &log,
            Mark::Math(int8(Q8_PLAIN)),
            "native_gemm_mmq_q4k_xp",
            &[QA],
            &[Y],
        );
        log.set_part(Part::ExpertsDown);
        run(
            &log,
            Mark::Math(int8(Q8_PLAIN)),
            "native_gemm_mmq_q4k_xp",
            &[QA],
            &[Y],
        );
        log.end_op();
        let r = log.report();
        assert!(!r.prefill.mixed(), "{r}");
        assert_eq!(r.prefill.linear, vec![Math::Int8(Int8Act::Block32)]);
        assert_eq!(r.prefill.router, vec![Math::F32]);
        assert!(r.prefill.conflicts.is_empty(), "{r}");
        assert!(r.prefill.untagged.is_empty(), "{r}");
        assert!(r.prefill.inconsistent.is_empty(), "{r}");
        for t in log.tags() {
            crate::precision_table::check_tag(&t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
        }

        // 2. Adding a dense f32 `Op::Linear` over its F32-stored weight on the EXACT SAME
        //    `linear_f32r_mrow8_v4` kernel -> not a router, but exempt as an F32-stored Linear.
        log.begin_op(&g, 2, &lin);
        run(
            &log,
            Mark::Math(F32_WEIGHT_LINEAR),
            "linear_f32r_mrow8_v4",
            &[X],
            &[Y],
        );
        log.end_op();
        let r_dense = log.report();
        assert!(!r_dense.prefill.mixed(), "{r_dense}");
        assert_eq!(r_dense.prefill.f32_weight, vec!["linear_f32r_mrow8_v4"]);
        assert!(r_dense.prefill.conflicts.is_empty(), "{r_dense}");
        for t in log.tags() {
            crate::precision_table::check_tag(&t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
        }

        // 3. Router on a non-router kernel -> not the exempt router: over an F32-stored weight
        //    (`native_gemm_fma_f32`) it is exempt as an F32-stored Linear, over a widened one
        //    (`native_q8_0`) it mixes.
        for (kernel, prec, mixed) in [
            ("native_gemm_fma_f32", F32_WEIGHT_LINEAR, false),
            ("native_q8_0", F32_LINEAR, true),
        ] {
            let log = PrecisionLog::default();
            log.enable();
            log.set_phase(Phase::Prefill);
            log.begin_op(&g, 0, &moe);
            log.set_part(Part::Router);
            run(&log, Mark::Math(prec), kernel, &[X], &[Y]);
            log.set_part(Part::ExpertsGateUp);
            run(
                &log,
                Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
                "quant_q8",
                &[X],
                &[QA],
            );
            run(
                &log,
                Mark::Math(int8(Q8_PLAIN)),
                "native_gemm_mmq_q4k_xp",
                &[QA],
                &[Y],
            );
            log.end_op();
            let r = log.report();
            assert_eq!(r.prefill.mixed(), mixed, "{kernel}: {r}");
            assert!(r.prefill.router.is_empty(), "{kernel}: {r}");
            assert!(r.prefill.inconsistent.is_empty(), "{kernel}: {r}");
        }

        // 4. Router declared int8 -> CONFLICTS (and fails `check_tag`).
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Decode);
        log.begin_op(&g, 0, &moe);
        log.set_part(Part::Router);
        run(
            &log,
            Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
            "quant_q8",
            &[X],
            &[QA],
        );
        run(
            &log,
            Mark::Math(int8(Q8_PLAIN)),
            "native_mmv_mrow_q4k",
            &[QA],
            &[Y],
        );
        log.end_op();
        let r = log.report();
        assert_eq!(
            r.decode.conflicts,
            vec![(graph_id(&g), 0, Part::Router)],
            "{r}"
        );
        assert!(log
            .tags()
            .iter()
            .any(|t| t.role == OpRole::Router && crate::precision_table::check_tag(t).is_err()));

        // 5. `Weight::F32` is held to each part's own weight: over the F32 router it agrees, over
        //    the Q4_K expert banks it is inconsistent.
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, 0, &moe);
        log.set_part(Part::Router);
        run(
            &log,
            Mark::Math(F32_WEIGHT_LINEAR),
            "linear_f32r_v4",
            &[X],
            &[Y],
        );
        log.set_part(Part::ExpertsGateUp);
        run(
            &log,
            Mark::Math(F32_WEIGHT_LINEAR),
            "f32_on_q4k",
            &[X],
            &[Y],
        );
        log.end_op();
        let r = log.report();
        let flagged: Vec<_> = r
            .prefill
            .inconsistent
            .iter()
            .map(|i| (i.kernel, i.weight))
            .collect();
        assert_eq!(flagged, vec![("f32_on_q4k", Some(DType::Q4K))], "{r}");

        // 6. The down bank is checked on its own: F32 gate and up banks beside a Q4_K down bank
        //    pass `Weight::F32` in `ExpertsGateUp` and flag it in `ExpertsDown`.
        let mut moe_q4k_down = moe.clone();
        if let Op::MoeFfn {
            gate_exps, up_exps, ..
        } = &mut moe_q4k_down
        {
            (*gate_exps, *up_exps) = (w_f32, w_f32);
        }
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, 0, &moe_q4k_down);
        log.set_part(Part::ExpertsGateUp);
        run(
            &log,
            Mark::Math(F32_WEIGHT_LINEAR),
            "gate_up_f32",
            &[X],
            &[Y],
        );
        log.set_part(Part::ExpertsDown);
        run(
            &log,
            Mark::Math(F32_WEIGHT_LINEAR),
            "down_on_q4k",
            &[X],
            &[Y],
        );
        log.end_op();
        let r = log.report();
        let flagged: Vec<_> = r
            .prefill
            .inconsistent
            .iter()
            .map(|i| (i.kernel, i.weight))
            .collect();
        assert_eq!(flagged, vec![("down_on_q4k", Some(DType::Q4K))], "{r}");

        // 7. A standalone `Op::MoeRoute` files under `Part::Whole`: `Weight::F32` over a Q4_K
        //    router weight is flagged there.
        let mut route_q4k = route.clone();
        if let Op::MoeRoute { router, .. } = &mut route_q4k {
            *router = w_q4k;
        }
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        log.begin_op(&g, 0, &route_q4k);
        run(
            &log,
            Mark::Math(F32_WEIGHT_LINEAR),
            "route_on_q4k",
            &[X],
            &[Y],
        );
        log.end_op();
        let r = log.report();
        let flagged: Vec<_> = r
            .prefill
            .inconsistent
            .iter()
            .map(|i| (i.kernel, i.weight))
            .collect();
        assert_eq!(flagged, vec![("route_on_q4k", Some(DType::Q4K))], "{r}");
    }

    /// The recorder's code: `recorder.rs` up to its tests module, then every file of the
    /// `recorder/` submodules that holds code (not the `_tests` files), so a dispatch added in
    /// one of them is read by the scans below as one in `recorder.rs` is.
    fn recorder_sources() -> String {
        let src = include_str!("recorder.rs");
        let mut all = src[..src
            .find("\nmod tests")
            .expect("recorder.rs has its tests module")]
            .to_string();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/recorder");
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .expect("the recorder submodule directory")
            .map(|e| e.expect("a submodule entry").path())
            .filter(|p| {
                p.extension().is_some_and(|x| x == "rs")
                    && !p.file_stem().unwrap().to_string_lossy().ends_with("_tests")
            })
            .collect();
        files.sort();
        assert!(!files.is_empty(), "no recorder submodule read");
        for f in files {
            all.push('\n');
            all.push_str(&std::fs::read_to_string(&f).expect("a readable submodule"));
        }
        all
    }

    /// What every shader that writes narrower than f32 stores, and where the recorder declares
    /// it: a kernel of arithmetic whose stores are part of its precision, the kernel names after
    /// which a dispatch rounds, or the recorder methods all of whose dispatches round.
    enum Narrow {
        Math,
        Kernel(&'static str),
        Methods(&'static [&'static str]),
        /// Stores f16 that is the format's own definition, bit-exact with the host: the dispatch
        /// is declared neutral, and the consuming GEMM declares `Weight::F16 { exact: true }`.
        Exact,
    }

    const NARROW: &[(&str, Narrow)] = &[
        ("attn_qk", Narrow::Math),
        ("attn_qk_warp", Narrow::Math),
        ("attn_softmax", Narrow::Kernel("attn_softmax")),
        ("dequant_kv_f16", Narrow::Methods(&["dequant_kv_f16"])),
        ("dequant_q8_f16", Narrow::Methods(&["dequant_q8_f16"])),
        ("dequant_turbo_f16", Narrow::Methods(&["dequant_turbo_f16"])),
        ("exl3_dequant", Narrow::Exact),
        (
            "qk_norm_rope",
            Narrow::Methods(&[
                "qk_norm_rope",
                "qk_norm_rope_at",
                "qk_norm_rope_dyn",
                "qk_norm_rope_dyn_at",
            ]),
        ),
        (
            "qk_norm_rope_interleaved",
            Narrow::Methods(&[
                "qk_norm_rope_interleaved",
                "qk_norm_rope_interleaved_at",
                "qk_norm_rope_interleaved_dyn",
                "qk_norm_rope_interleaved_dyn_at",
            ]),
        ),
        ("quant_f8_row", Narrow::Methods(&["quant_f8_row"])),
        ("quant_kv", Narrow::Methods(&["quant_kv"])),
        (
            "quant_q8",
            Narrow::Methods(&["quant_q8_with", "quant_q8_lo", "quant_q8_gather_with"]),
        ),
        ("quant_q8_row", Narrow::Methods(&["quant_q8_row"])),
        ("quant_turbo", Narrow::Methods(&["quant_turbo"])),
        (
            "repack_q8_to_f8",
            Narrow::Methods(&["repack_q8_to_f8", "repack_q8_to_f8_at"]),
        ),
        ("rmsnorm", Narrow::Methods(&["rmsnorm_f16"])),
        (
            "rope",
            Narrow::Methods(&["rope_f16", "rope_f16_at", "rope_f16_dyn", "rope_f16_dyn_at"]),
        ),
        (
            "store_f16",
            Narrow::Methods(&[
                "store_f16_cast",
                "store_f16_off_at",
                "store_f16_dyn",
                "store_f16_dyn_at",
            ]),
        ),
        ("store_kv_dense", Narrow::Methods(&["store_kv_dense"])),
        ("store_q8", Narrow::Methods(&["store_q8", "store_q8_dyn"])),
    ];

    /// `src` (a shader with its comments) writes something narrower than f32: a writable buffer
    /// of a 16- or 8-bit type, a KV store of one, or an f16 pair packed into a word
    /// (`packHalf2x16`, or a call of a shader's own `f16_pair_store`).
    fn writes_narrow(src: &str) -> bool {
        const TYPES: &[&str] = &[
            "float16_t",
            "f16vec",
            "int8_t",
            "i8vec",
            "uint8_t",
            "u8vec",
            "bfloat16_t",
            "bf16vec",
            "floate4m3_t",
            "floate5m2_t",
        ];
        src.lines().any(|line| {
            let code = line.split("//").next().unwrap_or("");
            let buffer = code.trim_start().starts_with("layout(")
                && code.contains(" buffer ")
                && !code.contains("readonly")
                && code.split_once('{').is_some_and(|(_, rest)| {
                    let ty = rest.trim_start();
                    TYPES.iter().any(|t| ty.starts_with(t))
                });
            let packed = code
                .match_indices("packHalf2x16(")
                .any(|(at, _)| !code[..at].ends_with("un"));
            // A shader that rounds to f16 in integer arithmetic and packs the bits itself (no
            // `packHalf2x16`, and a plain `uint` buffer) stores through `f16_pair_store(`.
            let own_pack = code.contains("f16_pair_store(");
            buffer
                || packed
                || own_pack
                || ["kv_store_half(", "kv_store_u16(", "kv_store_byte("]
                    .iter()
                    .any(|s| code.contains(s))
        })
    }

    /// Every shader that writes narrower than f32 is in [`NARROW`], and every entry still does:
    /// a new rounding store cannot land without the recorder saying where it is declared. Read
    /// off the shader sources, since no device runs every kernel.
    #[test]
    fn every_narrow_store_is_declared() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        let mut narrow = Vec::new();
        let mut read = 0usize;
        for e in std::fs::read_dir(&dir).expect("the shader directory") {
            let path = e.expect("a shader entry").path();
            if path.extension().is_some_and(|x| x == "comp") {
                read += 1;
                let src = std::fs::read_to_string(&path).expect("a readable shader");
                if writes_narrow(&src) {
                    let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
                    narrow.push(stem);
                }
            }
        }
        assert!(
            read >= 150,
            "only {read} shaders read: the scan reads nothing"
        );
        narrow.sort();
        let mut listed: Vec<String> = NARROW.iter().map(|(s, _)| s.to_string()).collect();
        listed.sort();
        assert_eq!(
            narrow, listed,
            "the shaders that write narrower than f32 (left) are not the ones `NARROW` declares \
             (right)"
        );
    }

    /// The shaders that decode a quantized KV cache and round it to f16 before their arithmetic
    /// (in registers, `mlround`, or in their `-DDEQUANT` staging), with the `gemm.rs` builders of
    /// those builds.
    const KV_F16_INLINE: &[(&str, &[&str])] = &[
        ("attn_flash_partial", &["attn_flash_partial_deq_spv"]),
        ("attn_flash_warp", &["attn_flash_warp_deq_spv"]),
        ("attn_partial", &["attn_partial_ml_kernel"]),
    ];

    /// `src` (a shader) decodes a quantized KV cache and rounds it to f16 before using it.
    fn rounds_decoded_kv(src: &str) -> bool {
        src.contains("mlround(")
            || (src.contains("defined(DEQUANT)") && src.contains("= float16_t("))
    }

    /// `mark`, one `self.math(..)` line of a method whose code lines are `method`, is
    /// `self.math(om::<fn>(k, v))` with `k` and `v` each a [`kv_inline`] call,
    /// [`KvRead::F16Inline`], or a name [`bound_once_to_kv_inline`] in `method`.
    fn kv_from_inline(mark: &str, method: &[&str]) -> bool {
        let Some(args) = mark
            .trim()
            .strip_prefix("self.math(om::")
            .and_then(|r| r.strip_suffix("));"))
            .and_then(|r| r.split_once('(').map(|(_, a)| a))
        else {
            return false;
        };
        // Split at the commas outside parentheses.
        let (mut depth, mut start, mut parts) = (0i32, 0, Vec::new());
        for (i, c) in args.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                ',' if depth == 0 => {
                    parts.push(args[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
        parts.push(args[start..].trim());
        parts.len() == 2
            && parts.iter().all(|a| {
                a.starts_with("om::kv_inline(")
                    || a.starts_with("kv_inline(")
                    || a.ends_with("KvRead::F16Inline")
                    || bound_once_to_kv_inline(method, a)
            })
    }

    /// `name` appears in `method` (its code lines, comments stripped) on exactly one line besides
    /// its `self.math(..)` marks, and that line binds it to a [`kv_inline`] call outright
    /// (`let <name> = om::kv_inline(..`). Text cannot tell
    /// a read from a rebinding (a second `let`, an assignment, a pattern, a closure parameter, a
    /// macro), so any other appearance of the name refuses it: the check fails safe.
    fn bound_once_to_kv_inline(method: &[&str], name: &str) -> bool {
        let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        let names_it = |l: &str| {
            l.match_indices(name).any(|(at, _)| {
                let before = l[..at].chars().next_back();
                let after = l[at + name.len()..].chars().next();
                !before.is_some_and(is_word) && !after.is_some_and(is_word)
            })
        };
        let mut uses = method
            .iter()
            .filter(|l| !l.contains("self.math(") && names_it(l));
        match (uses.next(), uses.next()) {
            (Some(l), None) => l
                .trim()
                .strip_prefix(&format!("let {name} = "))
                .is_some_and(|v| v.starts_with("om::kv_inline(") || v.starts_with("kv_inline(")),
            _ => false,
        }
    }

    /// The marks [`every_f16_rounding_kv_read_is_declared`] takes and refuses, and the bindings
    /// that make a name count as a `kv_inline` result.
    #[test]
    fn a_kv_read_counts_as_declared_only_from_kv_inline() {
        const LET: &str = "        let kv = om::kv_inline(match stage {";
        let mark = "self.math(om::attn_flash(kv, kv));";
        let ok = |m: &str, method: &[&str]| kv_from_inline(m, method);
        let method = [LET, "        let kv_len = n;", mark];
        assert!(ok(mark, &method), "one binding; `kv_len` is another name");
        assert!(ok(
            "self.math(om::attn_f32(om::kv_inline(kv_ml), om::kv_inline(kv_ml)));",
            &[]
        ));
        assert!(ok(
            "self.math(om::attn_flash(KvRead::F16Inline, kv));",
            &method
        ));
        assert!(!ok("self.math(om::ATTN_FLASH);", &method));
        assert!(!ok(
            "self.math(om::attn_flash(KvRead::Stored, kv));",
            &method
        ));
        assert!(!ok("self.math(om::attn_flash(kv, other));", &method));
        assert!(!ok("self.math(om::attn_flash(kv));", &method));
        // A mark split over lines is not read, so it is refused rather than passed.
        assert!(!ok("self.math(om::attn_flash(", &method));
        // Every other line naming `kv` refuses it, whatever it does.
        for other in [
            "        let kv = KvRead::Stored;",
            "        kv = KvRead::Stored;",
            "        let (kv, n) = (KvRead::Stored, 1);",
            "        if let Some(kv) = stored {",
            "            Some(kv) => {",
            "        let f = |kv| kv;",
            "        std::mem::swap(&mut kv, &mut other);",
            "        let kv = om::kv_inline(None);",
        ] {
            assert!(!ok(mark, &[LET, other, mark]), "{other}");
        }
        for binding in [
            "        let mut kv = om::kv_inline(None);",
            "        let kv: KvRead = om::kv_inline(None);",
            "        let kv = KvRead::Stored;",
            "        let kv = if deq { om::kv_inline(Some(dt)) } else { KvRead::Stored };",
            "        let kv = pick(om::kv_inline(None));",
        ] {
            assert!(!ok(mark, &[binding, mark]), "{binding}");
        }
        assert!(!ok(mark, &[mark]), "no binding at all");
    }

    /// Every shader that rounds a decoded KV cache to f16 is in [`KV_F16_INLINE`], and every
    /// recorder method that builds one of those variants marks each of its dispatches with K and V
    /// taken from [`kv_inline`] (or [`KvRead::F16Inline`]) as [`kv_from_inline`] reads it, never
    /// as stored: an attention kernel that rounds its KV inside cannot be declared as reading it
    /// as stored.
    #[test]
    fn every_f16_rounding_kv_read_is_declared() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        let mut found = Vec::new();
        for e in std::fs::read_dir(&dir).expect("the shader directory") {
            let path = e.expect("a shader entry").path();
            if path.extension().is_some_and(|x| x == "comp") {
                let src = std::fs::read_to_string(&path).expect("a readable shader");
                if rounds_decoded_kv(&src) {
                    found.push(path.file_stem().unwrap().to_string_lossy().into_owned());
                }
            }
        }
        found.sort();
        let mut listed: Vec<String> = KV_F16_INLINE.iter().map(|(s, _)| s.to_string()).collect();
        listed.sort();
        assert_eq!(
            found, listed,
            "the shaders that round a decoded KV cache to f16 (left) are not the ones \
             `KV_F16_INLINE` lists (right)"
        );
        let body = recorder_sources();
        let body = body.as_str();
        // Each method's name and lines.
        let mut methods: Vec<(&str, Vec<&str>)> = Vec::new();
        for line in body.lines() {
            let code = line.split("//").next().unwrap_or("");
            let head = code
                .strip_prefix("    pub(crate) fn ")
                .or_else(|| code.strip_prefix("    pub fn "))
                .or_else(|| code.strip_prefix("    fn "));
            if let Some(h) = head {
                methods.push((h.split(['(', '<']).next().unwrap_or(""), Vec::new()));
            } else if let Some((_, lines)) = methods.last_mut() {
                lines.push(code);
            }
        }
        let mut wrong = Vec::new();
        for (_, builders) in KV_F16_INLINE {
            for b in *builders {
                let call = format!("crate::gemm::{b}(");
                let users: Vec<_> = methods
                    .iter()
                    .filter(|(_, lines)| lines.iter().any(|l| l.contains(&call)))
                    .collect();
                assert!(!users.is_empty(), "no recorder method builds `{b}`");
                for (name, lines) in users {
                    let mut marks = 0;
                    for m in lines {
                        if m.contains("self.math(") {
                            marks += 1;
                            if !kv_from_inline(m, lines) {
                                wrong.push(format!("{name}: {}", m.trim()));
                            }
                        }
                    }
                    assert!(marks > 0, "`{name}` builds `{b}` and marks nothing");
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "methods building a kernel that rounds its KV to f16 declare it read as stored: \
             {wrong:#?}"
        );
    }

    /// Every dispatch the recorder records outside its dispatch helpers is marked in its source:
    /// a `self.math(..)`, `self.rounds(..)` or `self.neutral()` since the dispatch before it in
    /// the same method. A dispatch in a `match` arm (`=> self.dispatch…`) shares the mark before
    /// its `match` with the other arms, so it needs one without taking it. A dispatch of a kernel
    /// [`NARROW`] names (in a method it lists, or after a literal it lists) is marked as rounding.
    /// Read off the source because the dispatches a model reaches depend on the device: a GPU run
    /// cannot see them all.
    #[test]
    fn every_recorder_dispatch_is_marked() {
        #[derive(Clone, Copy, PartialEq)]
        enum Armed {
            No,
            Math,
            Rounds,
            Neutral,
        }
        const HELPERS: &[&str] = &[
            "dispatch",
            "dispatch_wide",
            "dispatch3",
            "dispatch_indirect",
            "dispatch_gemv_chunked",
            "stamp",
        ];
        let rounding_methods: Vec<&str> = NARROW
            .iter()
            .flat_map(|(_, n)| match n {
                Narrow::Methods(m) => m.to_vec(),
                _ => Vec::new(),
            })
            .collect();
        let literals: Vec<String> = NARROW
            .iter()
            .filter_map(|(_, n)| match n {
                Narrow::Kernel(k) => Some(format!("\"{k}\"")),
                _ => None,
            })
            .collect();
        let body = recorder_sources();
        let body = body.as_str();
        let (mut method, mut armed, mut checked) = ("", Armed::No, 0usize);
        let mut rounding_literal = false;
        let mut methods_seen = Vec::new();
        let mut literals_seen = 0usize;
        let mut unmarked = Vec::new();
        let mut not_rounding = Vec::new();
        for (i, line) in body.lines().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            let head = code
                .strip_prefix("    pub(crate) fn ")
                .or_else(|| code.strip_prefix("    pub fn "))
                .or_else(|| code.strip_prefix("    fn "));
            if let Some(h) = head {
                method = h.split(['(', '<']).next().unwrap_or("");
                methods_seen.push(method);
                armed = Armed::No;
                rounding_literal = false;
                continue;
            }
            if HELPERS.contains(&method) {
                continue;
            }
            if literals.iter().any(|l| code.contains(l.as_str())) {
                rounding_literal = true;
                literals_seen += 1;
            }
            if code.contains("self.math(") {
                armed = Armed::Math;
                continue;
            }
            if code.contains("self.rounds(") {
                armed = Armed::Rounds;
                continue;
            }
            if code.contains("self.neutral()") {
                armed = Armed::Neutral;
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
            let at = format!("recorder sources, line {} in {method}", i + 1);
            if armed == Armed::No {
                unmarked.push(at.clone());
            }
            let rounds = rounding_methods.contains(&method) || rounding_literal;
            if rounds && armed != Armed::Rounds {
                not_rounding.push(at);
            }
            if !code.contains("=>") {
                armed = Armed::No;
                rounding_literal = false;
            }
        }
        assert!(
            checked >= 150,
            "only {checked} dispatches found: the scan reads nothing"
        );
        let missing: Vec<_> = rounding_methods
            .iter()
            .filter(|m| !methods_seen.contains(m))
            .collect();
        assert!(missing.is_empty(), "`NARROW` names no method: {missing:?}");
        assert!(
            literals_seen >= literals.len(),
            "a `NARROW` kernel name is not in the recorder"
        );
        assert!(unmarked.is_empty(), "unmarked dispatches: {unmarked:#?}");
        assert!(
            not_rounding.is_empty(),
            "dispatches of a narrow-storing kernel not marked as rounding: {not_rounding:#?}"
        );
    }

    /// `src`'s `const uint <name> = <n>u;` for one of `names`, the first it declares.
    fn declared_width(src: &str, names: &[&str]) -> Option<(String, usize)> {
        src.lines().find_map(|l| {
            let rest = l.trim().strip_prefix("const uint ")?;
            let (name, value) = rest.split_once(" = ")?;
            let digits: String = value.chars().take_while(char::is_ascii_digit).collect();
            let n = digits
                .parse()
                .ok()
                .filter(|_| value[digits.len()..].starts_with('u'))?;
            names.contains(&name).then(|| (name.to_string(), n))
        })
    }

    /// Every flash kernel (a shader that includes `attn_flash_softmax.glsl` and loops over blocks
    /// of keys) holds [`FLASH_KV_TILE`] keys in a block, which is the `kv_tile` [`attn_flash`]
    /// declares: the CPU's emulation rounds P against the running max of each block of that
    /// many keys. The include itself fixes no width, so its includers are the ones that hold it.
    #[test]
    fn every_flash_kernel_blocks_keys_by_the_declared_tile() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        let mut flash = Vec::new();
        for e in std::fs::read_dir(&dir).expect("the shader directory") {
            let path = e.expect("a shader entry").path();
            if path.extension().is_none_or(|x| x != "comp") {
                continue;
            }
            let src = std::fs::read_to_string(&path).expect("a readable shader");
            if !src.contains("#include \"attn_flash_softmax.glsl\"") {
                continue;
            }
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            // The split-K combine merges partials: no block of keys.
            if name == "attn_flash_combine" {
                continue;
            }
            let (var, width) = declared_width(&src, &["BN", "BC"])
                .unwrap_or_else(|| panic!("{name} declares no block of keys"));
            assert_eq!(width, FLASH_KV_TILE, "{name}'s {var}");
            flash.push(name);
        }
        flash.sort();
        assert_eq!(
            flash,
            [
                "attn_flash",
                "attn_flash_cm2",
                "attn_flash_own",
                "attn_flash_partial",
                "attn_flash_reg",
                "attn_flash_sg",
                "attn_flash_warp"
            ]
        );
        assert!(std::fs::read_to_string(dir.join("attn_flash_softmax.glsl"))
            .expect("the shared softmax")
            .contains("FLASH_SOFTMAX_ROW"));
        assert_eq!(
            declared_width("const uint BN = 64u; // keys", &["BN"]),
            Some(("BN".into(), 64))
        );
        assert_eq!(declared_width("const uint BN = 64;", &["BN"]), None);
    }

    /// The descriptors say what their kernels do: the flash declaration carries the block width
    /// and no scaled Q, the three-pass one scales Q and holds a whole row, and the scalar and
    /// latent-attention ones do neither. Only `attn_qk` and `attn_qk_warp` scale Q into f16.
    #[test]
    fn the_attention_declarations_carry_their_kernels_q_scaling_and_block_width() {
        let fields = |p| match p {
            Precision::Attention {
                q_scaled, kv_tile, ..
            } => (q_scaled, kv_tile),
            Precision::Linear { .. } => unreachable!("an attention declaration"),
        };
        let tile = Some(FLASH_KV_TILE as u32);
        assert_eq!(fields(ATTN_FLASH), (false, tile));
        assert_eq!(
            fields(attn_flash(KvRead::F16Inline, KvRead::Stored)),
            (false, tile)
        );
        assert_eq!(fields(ATTN_THREE_PASS), (true, None));
        assert_eq!(fields(ATTN_THREE_PASS_S16), (true, None));
        for scalar in [
            ATTN_F32,
            ATTN_F32_Q,
            attn_f32(KvRead::F16Inline, KvRead::F16Inline),
        ] {
            assert_eq!(fields(scalar), (false, None));
        }
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        let mut scaling = Vec::new();
        for e in std::fs::read_dir(&dir).expect("the shader directory") {
            let path = e.expect("a shader entry").path();
            if path.extension().is_none_or(|x| x != "comp") {
                continue;
            }
            let src = std::fs::read_to_string(&path).expect("a readable shader");
            if src.contains("float16_t(float(q[") && src.contains("* pc.scale)") {
                scaling.push(path.file_stem().unwrap().to_string_lossy().into_owned());
            }
        }
        scaling.sort();
        assert_eq!(scaling, ["attn_qk", "attn_qk_warp"]);
    }
}
