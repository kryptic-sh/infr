//! The op-math report: which data type each GPU dispatch computed its matrix and attention
//! arithmetic in, gathered per phase of a run (`docs/gpu-tolerance.md`, "The op-math report").
//!
//! A backend tags a dispatch where it chooses the kernel, never from the kernel's name after the
//! fact, and keeps one [`DispatchTag`](crate::op_math::DispatchTag) per distinct kind it saw.
//! [`OpMathReport::from_tags`](crate::op_math::OpMathReport::from_tags) folds those into each
//! phase's set of data types, the phase's effective class (the coarsest arithmetic it ran) and
//! whether its Linears mixed data types. The report changes no verdict:
//! it says what a run computed in, so that bounds can follow the data type (plan 23).

use crate::DType;

/// The part of a run a forward belongs to: the batched prefill of the prompt, or the per-token
/// forwards after it. A model whose prompt takes no batched prefill feeds it through per-token
/// forwards, which are [`Phase::Decode`] here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Phase {
    Prefill,
    Decode,
}

/// The kind of graph op a dispatch was recorded for. Only these ops are tagged: the rest (norms,
/// RoPE, activations, residual adds, sampling) do no matrix or attention arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OpRole {
    /// A projection: a dense Linear, or a routed-expert FFN's router and expert GEMMs.
    Linear,
    /// Attention over the KV cache (multi-head, or multi-head latent).
    Attention,
    /// A store into the KV cache: no arithmetic of interest, tagged for the cache's format.
    KvWrite,
}

/// How an int8 kernel's activations were quantized. Every Vulkan activation quantizer works on
/// 32-element blocks or whole rows; the CPU's 256-element blocks have no GPU kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Int8Act {
    /// 32-element blocks, one scale each.
    Block32,
    /// 32-element blocks where a block's largest activation, when it stands far above the rest,
    /// keeps its remainder beside the block (the outlier quantizer, `quant_q8.experts_hi`).
    Block32Outlier,
    /// 32-element blocks with a second code holding each element's rounding remainder.
    Block32TwoCode,
    /// One scale per row (`kernels.vulkan.i8_row_scale`).
    Row,
}

/// The data type one dispatch computed its arithmetic in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Math {
    /// f32 arithmetic and accumulation, the activations not rounded on their way in. A weight
    /// stored narrower and widened exactly to f32 (a dequantized block, an f16 weight) counts
    /// here. Attention here reads an f16 Q, as every attention kernel does, and its KV cache in
    /// its storage format: those roundings are the attention's inputs, not this tag's.
    F32,
    /// f16 operands, f32 accumulation: the cooperative-matrix kernels, which round the
    /// activations (and, in attention, the scores or probabilities) to f16.
    F16Operand,
    /// bf16 operands, f32 accumulation: the bf16 cooperative-matrix GEMM.
    Bf16Operand,
    /// Activations quantized to int8, integer dot products.
    Int8(Int8Act),
    /// FP8 operands.
    Fp8,
}

/// The coarseness class of a [`Math`], in increasing order: a phase's effective class is the
/// greatest one it ran. bf16 sits past f16 (fewer mantissa bits) and FP8 past int8 until a
/// simulation of each says where it belongs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MathClass {
    F32,
    F16Operand,
    Bf16Operand,
    Int8,
    Fp8,
}

impl Math {
    pub fn class(self) -> MathClass {
        match self {
            Math::F32 => MathClass::F32,
            Math::F16Operand => MathClass::F16Operand,
            Math::Bf16Operand => MathClass::Bf16Operand,
            Math::Int8(_) => MathClass::Int8,
            Math::Fp8 => MathClass::Fp8,
        }
    }
}

impl std::fmt::Display for Math {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Math::F32 => "F32",
            Math::F16Operand => "F16-operand",
            Math::Bf16Operand => "BF16-operand",
            Math::Int8(Int8Act::Block32) => "Int8/b32",
            Math::Int8(Int8Act::Block32Outlier) => "Int8/b32-outlier",
            Math::Int8(Int8Act::Block32TwoCode) => "Int8/b32-two-code",
            Math::Int8(Int8Act::Row) => "Int8/row",
            Math::Fp8 => "FP8",
        })
    }
}

impl std::fmt::Display for MathClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MathClass::F32 => "F32",
            MathClass::F16Operand => "F16-operand",
            MathClass::Bf16Operand => "BF16-operand",
            MathClass::Int8 => "Int8",
            MathClass::Fp8 => "FP8",
        })
    }
}

/// One distinct kind of dispatch a backend recorded: the phase and op it ran in, what it
/// computed in and the kernel that ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DispatchTag {
    pub phase: Phase,
    pub role: OpRole,
    /// `None`: the dispatch carried no data type: one marked as doing no matrix or attention
    /// arithmetic of its own (an activation quantize, a split-K reduce, a KV store or
    /// dequantize), or one left unmarked, which is also an [`Untagged`].
    pub math: Option<Math>,
    /// The KV cache format the op read or wrote (one tag per format where K and V differ);
    /// `None` for a Linear.
    pub kv: Option<DType>,
    pub kernel: &'static str,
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

/// What one phase of a run computed in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PhaseMath {
    /// The data types the phase's Linear dispatches computed in, finest first.
    pub linear: Vec<Math>,
    /// The data types its attention dispatches computed in, finest first.
    pub attention: Vec<Math>,
    /// The KV cache formats its attention read and its KV stores wrote.
    pub kv: Vec<DType>,
    /// Every kernel that computed in a data type, with its op role and that type, sorted.
    pub kernels: Vec<(OpRole, Math, &'static str)>,
    /// What the backend could not place, as `(role, op kind, kernel)` (see [`Untagged`]).
    pub untagged: Vec<(OpRole, &'static str, Option<&'static str>)>,
}

impl PhaseMath {
    /// The coarsest class among the phase's Linear and attention dispatches; `None` when the
    /// phase ran none.
    pub fn effective(&self) -> Option<MathClass> {
        self.linear
            .iter()
            .chain(&self.attention)
            .map(|m| m.class())
            .max()
    }

    /// The phase's Linears computed in more than one class: int8 beside float, f16 operands
    /// beside f32. Int8 dispatches with different activation quantizers are one class.
    pub fn mixed(&self) -> bool {
        let mut classes = self.linear.iter().map(|m| m.class());
        classes
            .next()
            .is_some_and(|first| classes.any(|c| c != first))
    }

    /// The phase ran no tagged op.
    pub fn is_empty(&self) -> bool {
        self.linear.is_empty()
            && self.attention.is_empty()
            && self.kv.is_empty()
            && self.untagged.is_empty()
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
        if let Some(m) = t.math {
            let set = match t.role {
                OpRole::Linear => &mut self.linear,
                OpRole::Attention | OpRole::KvWrite => &mut self.attention,
            };
            push_unique(set, m);
            push_unique(&mut self.kernels, (t.role, m, t.kernel));
        }
        if let Some(kv) = t.kv {
            push_unique(&mut self.kv, kv);
        }
    }

    fn sort(&mut self) {
        self.linear.sort_unstable();
        self.attention.sort_unstable();
        self.kv.sort_by_key(|d| format!("{d:?}"));
        self.kernels.sort_unstable();
        self.untagged.sort_unstable();
    }

    fn merge(&mut self, other: &PhaseMath) {
        for &m in &other.linear {
            push_unique(&mut self.linear, m);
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
    /// and attention data types and the KV formats, and every untagged op.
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
        write!(
            f,
            "; linear {}; attention {}; KV {}",
            list(&self.linear),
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
        Ok(())
    }
}

/// What a run computed in, per phase.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpMathReport {
    pub prefill: PhaseMath,
    pub decode: PhaseMath,
}

impl OpMathReport {
    /// Fold a backend's recorded tags, and the ops it could not tag, into the per-phase report.
    pub fn from_tags<'a>(
        tags: impl IntoIterator<Item = &'a DispatchTag>,
        untagged: impl IntoIterator<Item = &'a Untagged>,
    ) -> Self {
        let mut r = OpMathReport::default();
        for t in tags {
            r.phase_mut(t.phase).add(t);
        }
        for u in untagged {
            push_unique(&mut r.phase_mut(u.phase).untagged, (u.role, u.op, u.kernel));
        }
        r.prefill.sort();
        r.decode.sort();
        r
    }

    pub fn phase(&self, p: Phase) -> &PhaseMath {
        match p {
            Phase::Prefill => &self.prefill,
            Phase::Decode => &self.decode,
        }
    }

    fn phase_mut(&mut self, p: Phase) -> &mut PhaseMath {
        match p {
            Phase::Prefill => &mut self.prefill,
            Phase::Decode => &mut self.decode,
        }
    }

    /// Fold `other` in: the union of each phase's sets, as for one configuration's runs over
    /// several prompts.
    pub fn merge(&mut self, other: &OpMathReport) {
        self.prefill.merge(&other.prefill);
        self.decode.merge(&other.decode);
    }

    /// Any phase's Linears mixed classes.
    pub fn mixed(&self) -> bool {
        self.prefill.mixed() || self.decode.mixed()
    }

    /// Everything either phase could not place, as `(phase, role, op kind, kernel)`.
    pub fn untagged(
        &self,
    ) -> impl Iterator<Item = (Phase, OpRole, &'static str, Option<&'static str>)> + '_ {
        [Phase::Prefill, Phase::Decode].into_iter().flat_map(|p| {
            self.phase(p)
                .untagged
                .iter()
                .map(move |&(r, op, k)| (p, r, op, k))
        })
    }
}

impl std::fmt::Display for OpMathReport {
    /// Two lines, `prefill: …` and `decode: …` ([`PhaseMath`]'s line), each followed for a mixed
    /// phase by the Linear kernels of each data type.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, (name, p)) in [("prefill", &self.prefill), ("decode", &self.decode)]
            .into_iter()
            .enumerate()
        {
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
mod tests {
    use super::*;

    fn tag(phase: Phase, role: OpRole, math: Option<Math>, kernel: &'static str) -> DispatchTag {
        DispatchTag {
            phase,
            role,
            math,
            kv: None,
            kernel,
        }
    }

    const B32: Math = Math::Int8(Int8Act::Block32);

    #[test]
    fn the_coarsest_class_wins() {
        let tags = [
            tag(Phase::Prefill, OpRole::Linear, Some(Math::F32), "a"),
            tag(
                Phase::Prefill,
                OpRole::Attention,
                Some(Math::F16Operand),
                "b",
            ),
            tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "c"),
            tag(Phase::Decode, OpRole::Attention, Some(Math::F32), "d"),
        ];
        let r = OpMathReport::from_tags(&tags, &[]);
        assert_eq!(r.prefill.effective(), Some(MathClass::F16Operand));
        assert_eq!(r.decode.effective(), Some(MathClass::F32));
        let mut int8 = tags.to_vec();
        int8.push(tag(Phase::Decode, OpRole::Linear, Some(B32), "e"));
        let r = OpMathReport::from_tags(&int8, &[]);
        assert_eq!(r.decode.effective(), Some(MathClass::Int8));
        assert_eq!(r.prefill.effective(), Some(MathClass::F16Operand));
        let fp8 = [tag(Phase::Prefill, OpRole::Linear, Some(Math::Fp8), "f")];
        let mut all = int8.clone();
        all.extend(fp8);
        let r = OpMathReport::from_tags(&all, &[]);
        assert_eq!(r.prefill.effective(), Some(MathClass::Fp8));
        assert!(MathClass::F32 < MathClass::F16Operand && MathClass::F16Operand < MathClass::Int8);
    }

    #[test]
    fn mixed_is_more_than_one_linear_class() {
        // Attention in another class than the Linears is not mixing: only the Linears count.
        let one = [
            tag(Phase::Prefill, OpRole::Linear, Some(B32), "mmq"),
            tag(
                Phase::Prefill,
                OpRole::Linear,
                Some(Math::Int8(Int8Act::Row)),
                "i8cm_row",
            ),
            tag(
                Phase::Prefill,
                OpRole::Attention,
                Some(Math::F16Operand),
                "fa",
            ),
            tag(Phase::Prefill, OpRole::Linear, None, "quant_q8"),
        ];
        let r = OpMathReport::from_tags(&one, &[]);
        assert!(!r.prefill.mixed(), "two int8 quantizers are one class");
        assert!(!r.mixed());
        let mut two = one.to_vec();
        two.push(tag(
            Phase::Prefill,
            OpRole::Linear,
            Some(Math::F32),
            "kq_fma",
        ));
        let r = OpMathReport::from_tags(&two, &[]);
        assert!(r.prefill.mixed() && r.mixed() && !r.decode.mixed());
        assert_eq!(
            r.prefill.linear_kernels(),
            vec![
                (Math::F32, "kq_fma"),
                (B32, "mmq"),
                (Math::Int8(Int8Act::Row), "i8cm_row")
            ]
        );
        let text = r.to_string();
        assert!(text.contains("prefill: Int8 MIXED;"), "{text}");
        assert!(text.contains("kq_fma=F32"), "{text}");
        // f16 operands beside f32 is mixing too.
        let float = [
            tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "gemv"),
            tag(Phase::Decode, OpRole::Linear, Some(Math::F16Operand), "cm"),
        ];
        assert!(OpMathReport::from_tags(&float, &[]).decode.mixed());
    }

    #[test]
    fn kv_formats_untagged_ops_and_merging() {
        let mut w = tag(Phase::Decode, OpRole::KvWrite, None, "store_q8");
        w.kv = Some(DType::Q8_0);
        let mut a = tag(Phase::Decode, OpRole::Attention, Some(Math::F32), "split");
        a.kv = Some(DType::F16);
        let u = Untagged {
            phase: Phase::Decode,
            role: OpRole::Linear,
            op: "Linear",
            kernel: Some("gemv"),
        };
        let r = OpMathReport::from_tags(&[w, a], &[u]);
        assert_eq!(r.decode.kv, vec![DType::F16, DType::Q8_0]);
        assert_eq!(
            r.decode.untagged,
            vec![(OpRole::Linear, "Linear", Some("gemv"))]
        );
        assert_eq!(
            r.untagged().collect::<Vec<_>>(),
            vec![(Phase::Decode, OpRole::Linear, "Linear", Some("gemv"))]
        );
        assert!(r.prefill.is_empty());
        assert!(r.to_string().contains("UNTAGGED Linear (Linear) gemv"));
        let mut m =
            OpMathReport::from_tags(&[tag(Phase::Decode, OpRole::Linear, Some(B32), "mmv")], &[]);
        assert!(!m.decode.mixed());
        m.merge(&OpMathReport::from_tags(
            &[tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "fma")],
            &[],
        ));
        assert!(m.decode.mixed(), "a union over prompts sees both classes");
    }
}
