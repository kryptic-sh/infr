//! What a backend records: one tag per distinct kind of dispatch, and the dispatches it could not
//! place or found inconsistent with their inputs.

use super::serial::Name;
use super::{Math, OpRole, Part, Phase, Precision, Rounds};
#[cfg(doc)]
use super::{PhaseMath, Weight, graph_id};
use crate::DType;
use crate::emulate::order::ReduceOrder;

/// One distinct kind of dispatch a backend recorded: the phase and op it ran in, what it
/// computed in and the kernel that ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DispatchTag {
    pub phase: Phase,
    pub role: OpRole,
    /// The op's kind, as the graph names it.
    pub op: &'static str,
    /// The op's graph ([`graph_id`]).
    pub graph: u64,
    /// The op's index in its graph's op list.
    pub index: u32,
    pub part: Part,
    /// `None`: the dispatch carried no precision: one marked as doing no matrix or attention
    /// arithmetic of its own (a quantize, a split-K reduce, a KV store or dequantize), or one
    /// left unmarked, which is also an [`Untagged`].
    pub prec: Option<Precision>,
    /// The order the dispatch's kernel sums in, for one the backend declares it for: beside a
    /// [`prec`](Self::prec) only. `None`: not declared, which says nothing about the order.
    pub order: Option<ReduceOrder>,
    /// What the dispatch rounded into its output, for one that did no arithmetic of its own.
    pub rounds: Option<Rounds>,
    /// The KV cache format the op read or wrote (one tag per format where K and V differ);
    /// `None` for a Linear.
    pub kv: Option<DType>,
    pub kernel: &'static str,
    /// `true` when the backend's precision table marks `kernel`'s row as a router row whose
    /// allowed descriptors are strictly f32 activations with f32 weights. A dispatch is exempt from
    /// [`PhaseMath::mixed`] as a router only when this is `true`, `role` is [`OpRole::Router`], and
    /// `prec` is f32 activations with f32 weights ([`Precision::is_f32_linear`]).
    pub router_row: bool,
}

impl DispatchTag {
    /// The data type the dispatch computed in.
    pub fn math(&self) -> Option<Math> {
        self.prec.map(Precision::math)
    }

    /// Whether this dispatch is exempt from [`PhaseMath::mixed`] as a declared f32 router: its
    /// precision-table row marks it the router (allowing only f32 activations with f32 weights),
    /// its declared precision is f32 activations with f32 weights, and its [`OpRole`] is
    /// [`OpRole::Router`].
    pub fn is_router_exempt(&self) -> bool {
        self.router_row
            && self.role == OpRole::Router
            && self.prec.is_some_and(Precision::is_f32_linear)
    }

    /// Whether this dispatch is exempt from [`PhaseMath::mixed`] as a Linear over a weight stored
    /// F32: its [`OpRole`] is a projection's ([`OpRole::Linear`] or [`OpRole::Router`]), its
    /// declared precision is f32 activations with the weight read as stored in F32
    /// ([`Precision::is_f32_linear`]), and it is not already a router exempt by
    /// [`Self::is_router_exempt`]. The weight's data type comes from the file, not from a choice
    /// of route, so it does not mix the phase. A weight stored in another format that a kernel
    /// decodes to f32 ([`Weight::Widened`]), or an f32 weight computed in a narrower type, is not
    /// exempt.
    pub fn is_f32_weight_exempt(&self) -> bool {
        matches!(self.role, OpRole::Linear | OpRole::Router)
            && self.prec.is_some_and(Precision::is_f32_linear)
            && !self.is_router_exempt()
    }

    /// Whether this dispatch violates the router precision contract: a router op declaring
    /// non-f32 arithmetic (e.g. int8 or f16 operands), or a dispatch claiming a router-marked
    /// table row while declaring something other than f32 activations with f32 weights.
    pub fn is_router_conflict(&self) -> bool {
        let Some(prec) = self.prec else {
            return false;
        };
        (self.role == OpRole::Router && prec.math() != Math::F32)
            || (self.router_row && !prec.is_f32_linear())
    }
}

/// A dispatch of a Linear or attention op that its backend neither tagged with a data type nor
/// marked as doing no arithmetic, or such an op none of whose dispatches carried a data type: a
/// kernel the report cannot place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Untagged {
    pub phase: Phase,
    pub role: OpRole,
    /// The op's kind, as the graph names it.
    pub op: &'static str,
    /// The unmarked dispatch's kernel; `None` for the op as a whole.
    pub kernel: Option<&'static str>,
}

/// A dispatch whose declared precision disagrees with what wrote the buffers it read, or with
/// the weight it ran over: a mis-tag, or a kernel that does not read what its declaration says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Inconsistent {
    pub phase: Phase,
    /// The op's kind, as the graph names it.
    #[serde(deserialize_with = "super::serial::names")]
    pub op: Name,
    /// The op's graph ([`graph_id`]).
    pub graph: u64,
    /// The op's index in its graph.
    pub index: u32,
    #[serde(deserialize_with = "super::serial::names")]
    pub kernel: Name,
    pub declared: Precision,
    /// The rounding an input carried that `declared` does not accept; `None` when `declared`
    /// needs a rounding none of the inputs carried ([`Precision::needs`]), or when the weight
    /// disagrees instead (`weight`).
    pub read: Option<Rounds>,
    /// The data type the graph declares the op's weight in, when `declared` reads it as stored
    /// in F32 ([`Weight::F32`]) and it is not F32; `None` when the weight agrees.
    pub weight: Option<DType>,
}
