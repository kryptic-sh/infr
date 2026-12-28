//! The precision report: the precision each GPU dispatch computed its matrix and attention
//! arithmetic in, and what each dispatch that only rounds wrote, gathered per phase and per graph
//! op of a run (`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision report").
//!
//! A backend tags a dispatch where it chooses the kernel, never from the kernel's name after the
//! fact, with its [`Precision`] or its [`Rounds`], the op's index and its [`Part`], and keeps one
//! [`DispatchTag`] per distinct kind it saw, beside the dispatches it found [`Inconsistent`] with
//! what wrote their inputs. [`PrecisionReport::from_tags`](crate::precision::PrecisionReport::from_tags) folds those into
//! each phase's set of data types, the phase's effective class (the coarsest arithmetic it ran),
//! whether its Linears mixed data types, each op's precisions
//! ([`PhaseMath::ops`](crate::precision::PhaseMath::ops)), what each forward ran of an op whose
//! forwards filed it differently ([`PhaseMath::forwards`](crate::precision::PhaseMath::forwards)),
//! how many forwards of each graph ran
//! ([`PhaseMath::graph_forwards`](crate::precision::PhaseMath::graph_forwards)) and the ops whose
//! kernels declared two precisions in one forward
//! ([`PrecisionReport::conflicts`](crate::precision::PrecisionReport::conflicts)).
//! The report changes no verdict: it says what a run computed in, so that bounds can follow the
//! data type.

use crate::DType;
use crate::emulate::order::ReduceOrder;
use std::collections::BTreeMap;

mod descriptor;
mod serial;
pub use descriptor::{
    Acc, Act, Int8Act, Int8Block, Int8Quant, Int8Variant, KvRead, Math, MathClass, MinSum, OpRole,
    Part, Phase, Precision, QRound, Round, Rounds, ScaleType, Weight,
};
use serial::Name;
pub use serial::intern;
mod dispatches;
pub use dispatches::{DispatchCounts, DispatchSite, UnplacedSite};
mod graph_ops;
pub use graph_ops::{classify, graph_id};
mod tags;
pub use tags::{DispatchTag, Inconsistent, Untagged};

/// What one op of a phase ran: the precision of each of its kernels of matrix or attention
/// arithmetic, and the roundings its other dispatches wrote.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OpEntry {
    pub role: OpRole,
    /// The op's kind, as the graph names it.
    #[serde(deserialize_with = "serial::names")]
    pub name: Name,
    #[serde(deserialize_with = "serial::names")]
    pub math: Vec<(Part, Precision, &'static str)>,
    /// The order each kernel of [`Self::math`] was declared to sum in, for those that declared
    /// one. Kernels of one part may differ here: that is not a conflict.
    #[serde(deserialize_with = "serial::names")]
    pub orders: Vec<(Part, ReduceOrder, &'static str)>,
    #[serde(deserialize_with = "serial::names")]
    pub rounds: Vec<(Rounds, &'static str)>,
    pub kv: Vec<DType>,
}

impl OpEntry {
    /// An entry for the op `t` was filed under, holding nothing yet.
    fn new(t: &DispatchTag) -> Self {
        Self {
            role: t.role,
            name: t.op,
            math: Vec::new(),
            orders: Vec::new(),
            rounds: Vec::new(),
            kv: Vec::new(),
        }
    }

    /// Add what the dispatch `t` declared.
    fn file(&mut self, t: &DispatchTag) {
        // An op that carries both Router and Linear parts (`Op::MoeFfn`) keeps `OpRole::Linear`
        // regardless of which part's tag arrived first.
        if self.role == OpRole::Router && t.role == OpRole::Linear {
            self.role = OpRole::Linear;
        }
        if let Some(p) = t.prec {
            push_unique(&mut self.math, (t.part, p, t.kernel));
        }
        if let Some(o) = t.order {
            push_unique(&mut self.orders, (t.part, o, t.kernel));
        }
        if let Some(r) = t.rounds {
            push_unique(&mut self.rounds, (r, t.kernel));
        }
        if let Some(kv) = t.kv {
            push_unique(&mut self.kv, kv);
        }
    }

    /// Add everything `other`, an entry of the same op, holds.
    fn absorb(&mut self, other: &Self) {
        if self.role == OpRole::Router && other.role == OpRole::Linear {
            self.role = OpRole::Linear;
        }
        for &m in &other.math {
            push_unique(&mut self.math, m);
        }
        for &o in &other.orders {
            push_unique(&mut self.orders, o);
        }
        for &r in &other.rounds {
            push_unique(&mut self.rounds, r);
        }
        for &kv in &other.kv {
            push_unique(&mut self.kv, kv);
        }
    }

    /// Put the entry's lists in a fixed order: they fill from sets, in whatever order those
    /// iterate.
    fn sort(&mut self) {
        self.math.sort_unstable();
        self.orders.sort_unstable();
        self.rounds
            .sort_by_key(|&(r, kernel)| (format!("{r:?}"), kernel));
        self.kv.sort_by_key(|d| format!("{d:?}"));
    }

    /// The parts of the op whose kernels declared more than one precision.
    fn conflicts(&self) -> Vec<Part> {
        let mut out = Vec::new();
        for &(part, p, _) in &self.math {
            if !out.contains(&part)
                && self
                    .math
                    .iter()
                    .any(|&(q, other, _)| q == part && other != p)
            {
                out.push(part);
            }
        }
        out
    }
}

/// The forwards a run executed of one graph in one phase: how many, and which of them replayed a
/// recording made in an earlier forward, filing no tag of their own.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GraphForwards {
    /// Forwards executed, recorded or replayed; they are numbered from 0.
    pub run: u32,
    /// The numbers of the forwards that replayed a recording, ascending. Each ran what the last
    /// forward before it that filed tags ran.
    pub replayed: Vec<u32>,
}

/// What one phase of a run computed in.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PhaseMath {
    /// The data types the phase's non-exempt Linear dispatches computed in, finest first.
    pub linear: Vec<Math>,
    /// The kernels of the phase's Linear dispatches over weights stored F32
    /// ([`DispatchTag::is_f32_weight_exempt`]), sorted. They compute in [`Math::F32`], count
    /// toward [`PhaseMath::effective`] and are left out of [`PhaseMath::linear`],
    /// [`PhaseMath::kernels`] and [`PhaseMath::mixed`].
    #[serde(deserialize_with = "serial::names")]
    pub f32_weight: Vec<&'static str>,
    /// The data types the phase's router-exempt dispatches ([`DispatchTag::is_router_exempt`])
    /// computed in (strictly `Math::F32`), finest first.
    pub router: Vec<Math>,
    /// The data types its attention dispatches computed in, finest first.
    pub attention: Vec<Math>,
    /// The KV cache formats its attention read and its KV stores wrote.
    pub kv: Vec<DType>,
    /// Every kernel that computed in a data type, except those of [`PhaseMath::f32_weight`], with
    /// its reporting bucket (`OpRole::Router` only for router-exempt dispatches; non-exempt
    /// routers file under `OpRole::Linear` beside dense Linears and experts so
    /// [`PhaseMath::linear_kernels`] lists every kernel behind [`PhaseMath::linear`] and
    /// [`PhaseMath::mixed`]) and that type, sorted.
    #[serde(deserialize_with = "serial::names")]
    pub kernels: Vec<(OpRole, Math, &'static str)>,
    /// What the backend could not place, as `(role, op kind, kernel)` (see [`Untagged`]).
    #[serde(deserialize_with = "serial::names")]
    pub untagged: Vec<(OpRole, &'static str, Option<&'static str>)>,
    /// Each tagged op by its graph ([`graph_id`]) and its index in it: the precision of every
    /// kernel it ran (and its order, where declared), over every forward of the run. In a report
    /// [`merged`](PrecisionReport::merge) over several runs, the union of the runs' ops.
    #[serde(with = "serial::pairs")]
    pub ops: BTreeMap<(u64, u32), OpEntry>,
    /// The ops whose forwards filed different entries (a precision, a rounding, a KV format), by
    /// graph, index and forward ([`PrecisionReport::from_forward_tags`]): what each forward that
    /// filed the op ran. The chunks of a prefill share a graph id, and a short last chunk can run
    /// other kernels than the chunks before it; an emulation reproduces such an op forward by
    /// forward. An op every forward of which filed alike, or a conflicted op, is in
    /// [`Self::ops`] only.
    #[serde(with = "serial::pairs")]
    pub forwards: BTreeMap<(u64, u32, u32), OpEntry>,
    /// The forwards the run executed of each graph ([`graph_id`]) in the phase; empty for a
    /// report built without them ([`PrecisionReport::from_tags`]).
    #[serde(with = "serial::pairs")]
    pub graph_forwards: BTreeMap<u64, GraphForwards>,
    /// The ops, by graph, index and part, whose kernels declared more than one precision in one
    /// forward or violated the router precision contract: ones an emulation of the run cannot
    /// reproduce op by op, and must refuse.
    pub conflicts: Vec<(u64, u32, Part)>,
    /// The dispatches whose declared precision disagreed with what wrote their inputs.
    pub inconsistent: Vec<Inconsistent>,
    /// The dispatches recorded under the ops the report classifies, counted by site. Beside the
    /// ops' filed entries, which say what each computed in, not how often.
    #[serde(with = "serial::pairs")]
    pub dispatched: DispatchCounts,
    /// The dispatches recorded under the ops [`classify`] does not name (norms, activations,
    /// RoPE, the residual adds): they carry no precision, order or verdict, and nothing but the
    /// count is filed.
    #[serde(with = "serial::pairs")]
    pub unclassified: DispatchCounts,
}

impl PhaseMath {
    /// The coarsest class among the phase's Linear (those over F32-stored weights included),
    /// router and attention dispatches; `None` when the phase ran none. A phase whose only
    /// Linears are over F32-stored weights is [`MathClass::F32`] unless its attention is coarser.
    pub fn effective(&self) -> Option<MathClass> {
        let f32_weight = (!self.f32_weight.is_empty()).then_some(Math::F32);
        self.linear
            .iter()
            .chain(&self.router)
            .chain(&self.attention)
            .chain(&f32_weight)
            .map(|m| m.class())
            .max()
    }

    /// The phase's non-exempt Linears computed in more than one class: int8 beside float, f16
    /// operands beside f32. Int8 dispatches with different activation quantizers are one class.
    /// An f32 router is exempt as a router only where [`DispatchTag::is_router_exempt`] holds, and
    /// a Linear over a weight stored F32 computed in f32 is exempt
    /// ([`DispatchTag::is_f32_weight_exempt`]).
    pub fn mixed(&self) -> bool {
        let mut classes = self.linear.iter().map(|m| m.class());
        classes
            .next()
            .is_some_and(|first| classes.any(|c| c != first))
    }

    /// The phase ran no tagged op.
    pub fn is_empty(&self) -> bool {
        self.linear.is_empty()
            && self.f32_weight.is_empty()
            && self.router.is_empty()
            && self.attention.is_empty()
            && self.kv.is_empty()
            && self.untagged.is_empty()
            && self.inconsistent.is_empty()
            && self.conflicts.is_empty()
    }

    /// The Linear kernels of each class, for a mixed phase: which kernels computed in which
    /// data type.
    pub fn linear_kernels(&self) -> Vec<(Math, &'static str)> {
        self.kernels
            .iter()
            .filter(|(r, ..)| *r == OpRole::Linear)
            .map(|&(_, m, k)| (m, k))
            .collect()
    }

    fn add(&mut self, t: &DispatchTag) {
        if t.is_router_conflict() {
            push_unique(&mut self.conflicts, (t.graph, t.index, t.part));
        }
        if let Some(m) = t.math() {
            if t.is_router_exempt() {
                push_unique(&mut self.router, m);
                push_unique(&mut self.kernels, (OpRole::Router, m, t.kernel));
            } else if t.is_f32_weight_exempt() {
                push_unique(&mut self.f32_weight, t.kernel);
            } else {
                let (set, kernel_role) = match t.role {
                    OpRole::Linear | OpRole::Router => (&mut self.linear, OpRole::Linear),
                    OpRole::Attention | OpRole::KvWrite => (&mut self.attention, t.role),
                };
                push_unique(set, m);
                push_unique(&mut self.kernels, (kernel_role, m, t.kernel));
            }
        }
        if let Some(kv) = t.kv {
            push_unique(&mut self.kv, kv);
        }
        self.ops
            .entry((t.graph, t.index))
            .or_insert_with(|| OpEntry::new(t))
            .file(t);
    }

    fn sort(&mut self) {
        self.linear.sort_unstable();
        self.f32_weight.sort_unstable();
        self.router.sort_unstable();
        self.attention.sort_unstable();
        self.kv.sort_by_key(|d| format!("{d:?}"));
        self.kernels.sort_unstable();
        self.untagged.sort_unstable();
        self.conflicts.sort_unstable();
        self.inconsistent.sort_by_key(|i| {
            (
                i.graph,
                i.index,
                i.kernel,
                format!("{:?}", (i.declared, i.read, i.weight)),
            )
        });
        for e in self.ops.values_mut().chain(self.forwards.values_mut()) {
            e.sort();
        }
    }

    fn merge(&mut self, other: &Self) {
        for &m in &other.linear {
            push_unique(&mut self.linear, m);
        }
        for &k in &other.f32_weight {
            push_unique(&mut self.f32_weight, k);
        }
        for &m in &other.router {
            push_unique(&mut self.router, m);
        }
        for &m in &other.attention {
            push_unique(&mut self.attention, m);
        }
        for &kv in &other.kv {
            push_unique(&mut self.kv, kv);
        }
        for &k in &other.kernels {
            push_unique(&mut self.kernels, k);
        }
        for &u in &other.untagged {
            push_unique(&mut self.untagged, u);
        }
        for (&i, e) in &other.ops {
            match self.ops.get_mut(&i) {
                None => {
                    self.ops.insert(i, e.clone());
                }
                Some(mine) => mine.absorb(e),
            }
        }
        for (&i, e) in &other.forwards {
            match self.forwards.get_mut(&i) {
                None => {
                    self.forwards.insert(i, e.clone());
                }
                Some(mine) => mine.absorb(e),
            }
        }
        for (&g, f) in &other.graph_forwards {
            let mine = self.graph_forwards.entry(g).or_default();
            mine.run += f.run;
            for &n in &f.replayed {
                push_unique(&mut mine.replayed, n);
            }
            mine.replayed.sort_unstable();
        }
        for &c in &other.conflicts {
            push_unique(&mut self.conflicts, c);
        }
        for &c in &other.inconsistent {
            push_unique(&mut self.inconsistent, c);
        }
        dispatches::merge_counts(&mut self.dispatched, &other.dispatched);
        dispatches::merge_counts(&mut self.unclassified, &other.unclassified);
        self.sort();
    }
}

fn push_unique<T: PartialEq>(v: &mut Vec<T>, x: T) {
    if !v.contains(&x) {
        v.push(x);
    }
}

fn list<T: std::fmt::Display>(v: &[T]) -> String {
    if v.is_empty() {
        "none".to_string()
    } else {
        v.iter().map(T::to_string).collect::<Vec<_>>().join(" ")
    }
}

impl std::fmt::Display for PhaseMath {
    /// One line: the effective class, `MIXED` when the Linears mixed classes, then the Linear
    /// data types, the kernels over F32-stored weights (when any), the exempt-router data types
    /// (when any), the attention data types and the KV formats, every untagged op, how many ops
    /// differ by forward ([`Self::forwards`]), every conflicted op (multiple precisions in one
    /// part in one forward or a router precision contract violation), and every dispatch
    /// inconsistent with its inputs.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return f.write_str("no tagged op");
        }
        match self.effective() {
            Some(c) => write!(f, "{c}")?,
            None => f.write_str("no arithmetic")?,
        }
        if self.mixed() {
            f.write_str(" MIXED")?;
        }
        let kv = self.kv.iter().map(|d| format!("{d:?}")).collect::<Vec<_>>();
        write!(f, "; linear {}", list(&self.linear))?;
        if !self.f32_weight.is_empty() {
            write!(f, "; f32-weight {}", self.f32_weight.join(" "))?;
        }
        if !self.router.is_empty() {
            write!(f, "; router {}", list(&self.router))?;
        }
        write!(
            f,
            "; attention {}; KV {}",
            list(&self.attention),
            if kv.is_empty() {
                "none".to_string()
            } else {
                kv.join(" ")
            }
        )?;
        if !self.untagged.is_empty() {
            let u = self
                .untagged
                .iter()
                .map(|(r, op, k)| match k {
                    Some(k) => format!("{op} ({r:?}) {k}"),
                    None => format!("{op} ({r:?})"),
                })
                .collect::<Vec<_>>();
            write!(f, "; UNTAGGED {}", u.join(" "))?;
        }
        let by_forward = {
            let mut ops: Vec<(u64, u32)> = self.forwards.keys().map(|&(g, i, _)| (g, i)).collect();
            ops.dedup();
            ops.len()
        };
        if by_forward > 0 {
            write!(f, "; {by_forward} ops by forward")?;
        }
        if !self.conflicts.is_empty() {
            let c = self
                .conflicts
                .iter()
                .map(|(g, i, p)| format!("op {i}@{g:016x} {p:?}"))
                .collect::<Vec<_>>();
            write!(f, "; CONFLICT {}", c.join(" "))?;
        }
        if !self.inconsistent.is_empty() {
            let c = self
                .inconsistent
                .iter()
                .map(|i| {
                    let read = match (i.weight, i.read) {
                        (Some(w), _) => format!("an F32 weight stored {w:?}"),
                        (None, Some(r)) => format!("{r:?}"),
                        (None, None) => "no producer".to_string(),
                    };
                    format!(
                        "{} op {}@{:016x} {}: declared {:?}, read {read}",
                        i.op, i.index, i.graph, i.kernel, i.declared
                    )
                })
                .collect::<Vec<_>>();
            write!(f, "; INCONSISTENT {}", c.join("; "))?;
        }
        Ok(())
    }
}

/// What a run computed in, per phase.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PrecisionReport {
    pub prefill: PhaseMath,
    pub decode: PhaseMath,
    /// Empty but for a block-diffusion model's canvas denoise steps.
    pub denoise: PhaseMath,
    /// The dispatches made outside every op of a phase, counted by site. With each phase's
    /// [`PhaseMath::dispatched`] and [`PhaseMath::unclassified`] they are every dispatch
    /// recorded.
    #[serde(with = "serial::pairs")]
    pub unplaced: BTreeMap<UnplacedSite, u64>,
}

impl PrecisionReport {
    /// [`Self::from_forward_tags`] for tags that all belong to one forward of their graph, with
    /// no count of the forwards run.
    pub fn from_tags<'a>(
        tags: impl IntoIterator<Item = &'a DispatchTag>,
        untagged: impl IntoIterator<Item = &'a Untagged>,
        inconsistent: impl IntoIterator<Item = &'a Inconsistent>,
    ) -> Self {
        Self::from_forward_tags(tags.into_iter().map(|t| (0, t)), [], untagged, inconsistent)
    }

    /// Fold a backend's recorded tags, each with the forward it was filed in (the count of
    /// earlier forwards of its graph in its phase), the forwards it ran of each graph in each
    /// phase, the ops it could not tag, and the dispatches inconsistent with their inputs into
    /// the per-phase report. An op whose kernels declared two precisions for one part in one
    /// forward is a conflict; an op whose forwards filed anything differently (a precision, a
    /// rounding, a KV format) is kept forward by forward ([`PhaseMath::forwards`]).
    pub fn from_forward_tags<'a>(
        tags: impl IntoIterator<Item = (u32, &'a DispatchTag)>,
        forwards: impl IntoIterator<Item = (Phase, u64, GraphForwards)>,
        untagged: impl IntoIterator<Item = &'a Untagged>,
        inconsistent: impl IntoIterator<Item = &'a Inconsistent>,
    ) -> Self {
        let mut r = Self::default();
        let (mut prefill, mut decode) = (BTreeMap::new(), BTreeMap::new());
        let mut denoise = BTreeMap::new();
        for (forward, t) in tags {
            r.phase_mut(t.phase).add(t);
            let by_forward: &mut BTreeMap<(u64, u32, u32), OpEntry> = match t.phase {
                Phase::Prefill => &mut prefill,
                Phase::Decode => &mut decode,
                Phase::Denoise => &mut denoise,
            };
            by_forward
                .entry((t.graph, t.index, forward))
                .or_insert_with(|| OpEntry::new(t))
                .file(t);
        }
        for (phase, graph, f) in forwards {
            r.phase_mut(phase).graph_forwards.insert(graph, f);
        }
        for u in untagged {
            push_unique(&mut r.phase_mut(u.phase).untagged, (u.role, u.op, u.kernel));
        }
        for &i in inconsistent {
            push_unique(&mut r.phase_mut(i.phase).inconsistent, i);
        }
        for (p, mut by_forward) in [
            (&mut r.prefill, prefill),
            (&mut r.decode, decode),
            (&mut r.denoise, denoise),
        ] {
            for e in by_forward.values_mut() {
                e.sort();
            }
            for (&(g, i, _), e) in &by_forward {
                for part in e.conflicts() {
                    push_unique(&mut p.conflicts, (g, i, part));
                }
            }
            // The ops some forward filed differently from the op's first forward; a conflicted op
            // is refused whole, so it is not split.
            let mut differs = std::collections::BTreeSet::new();
            let mut first: BTreeMap<(u64, u32), &OpEntry> = BTreeMap::new();
            for (&(g, i, _), e) in &by_forward {
                if *first.entry((g, i)).or_insert(e) != e {
                    differs.insert((g, i));
                }
            }
            for &(g, i, _) in &p.conflicts {
                differs.remove(&(g, i));
            }
            p.forwards = by_forward
                .into_iter()
                .filter(|((g, i, _), _)| differs.contains(&(*g, *i)))
                .collect();
            p.sort();
        }
        r
    }

    pub fn phase(&self, p: Phase) -> &PhaseMath {
        match p {
            Phase::Prefill => &self.prefill,
            Phase::Decode => &self.decode,
            Phase::Denoise => &self.denoise,
        }
    }

    /// [`Self::phase`], to edit.
    pub fn phase_mut(&mut self, p: Phase) -> &mut PhaseMath {
        match p {
            Phase::Prefill => &mut self.prefill,
            Phase::Decode => &mut self.decode,
            Phase::Denoise => &mut self.denoise,
        }
    }

    /// Fold `other` in: the union of each phase's sets, as for one configuration's runs over
    /// several prompts. Conflicts stay those found within a forward of a run: two runs of one op
    /// on different kernels (a short and a long prompt) are not one. The forwards of an op are
    /// merged by number and the forward counts summed, so a merged report's
    /// [`PhaseMath::forwards`] and [`PhaseMath::graph_forwards`] describe no one run.
    pub fn merge(&mut self, other: &Self) {
        self.prefill.merge(&other.prefill);
        self.decode.merge(&other.decode);
        self.denoise.merge(&other.denoise);
        for (&site, &n) in &other.unplaced {
            self.add_unplaced(site, n);
        }
    }

    /// Any phase's Linears mixed classes.
    pub fn mixed(&self) -> bool {
        Phase::ALL.into_iter().any(|p| self.phase(p).mixed())
    }

    /// Everything any phase could not place, as `(phase, role, op kind, kernel)`.
    pub fn untagged(
        &self,
    ) -> impl Iterator<Item = (Phase, OpRole, &'static str, Option<&'static str>)> + '_ {
        Phase::ALL.into_iter().flat_map(|p| {
            self.phase(p)
                .untagged
                .iter()
                .map(move |&(r, op, k)| (p, r, op, k))
        })
    }

    /// Every dispatch of any phase whose declared precision disagreed with its inputs.
    pub fn inconsistent(&self) -> impl Iterator<Item = &Inconsistent> + '_ {
        Phase::ALL
            .into_iter()
            .flat_map(|p| &self.phase(p).inconsistent)
    }

    /// Every op of any phase whose kernels declared conflicting precisions in one forward or
    /// violated the router precision contract, as `(phase, graph, index, part)`.
    pub fn conflicts(&self) -> impl Iterator<Item = (Phase, u64, u32, Part)> + '_ {
        Phase::ALL.into_iter().flat_map(|p| {
            self.phase(p)
                .conflicts
                .iter()
                .map(move |&(g, i, part)| (p, g, i, part))
        })
    }
}

impl std::fmt::Display for PrecisionReport {
    /// Two lines, `prefill: …` and `decode: …` ([`PhaseMath`]'s line), and a third, `denoise: …`,
    /// when that phase ran a tagged op. Each is followed for a mixed phase by the Linear kernels
    /// of each data type.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, phase) in Phase::ALL.into_iter().enumerate() {
            let p = self.phase(phase);
            match phase {
                Phase::Denoise if p.is_empty() => continue,
                Phase::Prefill | Phase::Decode | Phase::Denoise => {}
            }
            let name = phase.name();
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "{name}: {p}")?;
            if p.mixed() {
                let k = p
                    .linear_kernels()
                    .iter()
                    .map(|(m, k)| format!("{k}={m}"))
                    .collect::<Vec<_>>();
                write!(f, "\n  {name} linear kernels: {}", k.join(" "))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "precision/precision_tests.rs"]
mod tests;
