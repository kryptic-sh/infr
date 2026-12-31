//! Which graph op a dispatch belongs to: the identity the report gives a graph, and the ops it
//! files.

use super::OpRole;
use crate::DType;
use crate::graph::{Graph, Op};

/// The identity the precision report gives `graph`: whether it is an MTP verify forward
/// ([`Graph::mtp_verify`](crate::graph::Graph::mtp_verify), which lowers the trunk's ops through
/// other kernels), its op count and each op's kind, in order. Trailing host-readback
/// [`Op::Copy`] ops whose destination is a [`TensorKind::Output`](crate::graph::TensorKind::Output)
/// are trimmed before hashing: a discrete GPU with staged device-local logits appends such a copy
/// on host-sampled steps while direct-placement backends (including
/// `CpuBackend::reference_emulating`) omit it, and a trailing readback copy never alters any
/// compute op or any classified op's index. The graphs of one forward shape (the chunks of a
/// prefill, the decode graph each token) share it; a verify forward, or a graph of other ops, does
/// not. Stable within one build.
pub fn graph_id(graph: &crate::graph::Graph) -> u64 {
    use crate::graph::TensorKind;
    use std::hash::{Hash, Hasher};
    let mut end = graph.ops.len();
    while let Some(Op::Copy { dst, .. }) = end.checked_sub(1).and_then(|i| graph.ops.get(i)) {
        if !graph
            .tensors
            .get(dst.0 as usize)
            .is_some_and(|t| t.kind == TensorKind::Output)
        {
            break;
        }
        end -= 1;
    }
    let ops = &graph.ops[..end];
    let mut h = std::hash::DefaultHasher::new();
    graph.mtp_verify.hash(&mut h);
    ops.len().hash(&mut h);
    for op in ops {
        std::mem::discriminant(op).hash(&mut h);
    }
    h.finish()
}

/// The role, name and KV formats of `op` as the precision report files it, or `None` for an op that
/// is neither a projection nor
/// attention over the KV cache, whose dispatches are not filed: norms, RoPE, activations,
/// residual adds, sampling; the recurrent ops (DeltaNet, short convolution); DeepSeek's
/// lightning indexer and compressed pooling, whose scores only select keys and pool rows; and
/// the hyper-connection mixes, small weighted sums of the residual streams.
pub fn classify(graph: &Graph, op: &Op) -> Option<(OpRole, &'static str, [Option<DType>; 2])> {
    let dt = |t| graph.desc(t).dtype;
    let pair = |k: DType, v: DType| [Some(k), (v != k).then_some(v)];
    Some(match op {
        Op::Linear { .. } => (OpRole::Linear, "Linear", [None, None]),
        // The self-conditioning softmax folded into its `sc_embT` projection: one GEMM's worth of
        // arithmetic, filed as a Linear so the emulated reference gets its precision.
        Op::SoftmaxLinear { .. } => (OpRole::Linear, "SoftmaxLinear", [None, None]),
        Op::MoeFfn { .. } => (OpRole::Linear, "MoeFfn", [None, None]),
        // The router GEMV of a routed-expert layer lowered on its own: the same projection an
        // `Op::MoeFfn` runs inside its `Part::Router`.
        Op::MoeRoute { .. } => (OpRole::Router, "MoeRoute", [None, None]),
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
