//! What the emulating backend reads from the table, and its checks against the GPU run.

use super::{AttnEmu, Emulation, EntryKey, LinearEmu, OpKey};
use infr_core::graph::Graph;
use infr_core::precision::{classify, graph_id, Part, Phase, Round};
use std::collections::HashMap;

impl Emulation {
    /// Which of the report's entries for the op at `index` of `graph` in `phase` answers for the
    /// forward numbered `forward`, as this table takes it: `Some(Some(f))` for the one forward
    /// `f` filed ([`PhaseMath::forwards`](infr_core::precision::PhaseMath::forwards): the forward
    /// itself, or for a replayed one the last before it that filed the op), `Some(None)` for the
    /// entry every forward shares, `None` where no forward the run filed answers for it and an
    /// emulated run is refused.
    pub fn filed_forward(
        &self,
        phase: Phase,
        graph: u64,
        index: u32,
        forward: u32,
    ) -> Option<Option<u32>> {
        self.entry_key((phase, graph, index), forward)
            .map(|(.., filed)| filed)
    }

    /// The key the table files `op` under in the forward numbered `forward` of its graph and
    /// phase: the op's own for an op filed for every forward; for one filed forward by forward,
    /// that forward's, or for a forward the GPU replayed from a recording (it filed nothing, and
    /// ran what that recording's forward ran) the last forward before it that filed the op.
    /// `None` when neither holds: no forward the run filed answers for this one.
    pub(super) fn entry_key(&self, op: OpKey, forward: u32) -> Option<EntryKey> {
        let (phase, graph, index) = op;
        let Some(filed) = self.by_forward.get(&op) else {
            return Some((phase, graph, index, None));
        };
        let at = |f| Some((phase, graph, index, Some(f)));
        if filed.binary_search(&forward).is_ok() {
            return at(forward);
        }
        let replayed = self
            .graph_forwards
            .get(&(phase, graph))
            .is_some_and(|f| f.replayed.binary_search(&forward).is_ok());
        if !replayed {
            return None;
        }
        let before = filed.partition_point(|&f| f < forward);
        before.checked_sub(1).and_then(|i| at(filed[i]))
    }

    /// An error when the forward numbered `forward` of `graph` in `phase` is one the GPU run
    /// never executed: the emulated run has run more forwards of the graph than the run it
    /// emulates, so its numbering no longer matches the run's.
    pub(crate) fn check_forward(
        &self,
        phase: Phase,
        graph: u64,
        forward: u32,
    ) -> Result<(), String> {
        match self.graph_forwards.get(&(phase, graph)) {
            Some(f) if forward >= f.run => Err(format!(
                "the emulated run reached {phase:?} forward {forward} of graph {graph:016x}, \
                 which the GPU run ran {} times",
                f.run
            )),
            _ => Ok(()),
        }
    }

    /// An error unless the emulated run executed, of every graph the GPU run counted, as many
    /// forwards as the GPU run did (`ran`, by phase and graph): one short means the two runs'
    /// forwards were not the same forwards. A table made without counts
    /// ([`PrecisionReport::from_tags`](infr_core::precision::PrecisionReport::from_tags)) holds
    /// nothing to check.
    pub(crate) fn check_forwards_run(
        &self,
        ran: &HashMap<(Phase, u64), u32>,
    ) -> Result<(), String> {
        let mut short: Vec<String> = self
            .graph_forwards
            .iter()
            .filter_map(|(&(phase, graph), f)| {
                let n = ran.get(&(phase, graph)).copied().unwrap_or(0);
                (n != f.run)
                    .then(|| format!("{phase:?} graph {graph:016x}: GPU {}, emulated {n}", f.run))
            })
            .collect();
        short.sort();
        if short.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "the emulated run did not execute the GPU run's forwards: {}",
                short.join("; ")
            ))
        }
    }

    /// How the op at `index` of a graph with id `graph`, in the forward numbered `forward` of
    /// that graph in `phase`, emulates `part`; `None` when the report filed no precision for that
    /// part, which a backend about to compute it must refuse: [`Self::check_graph`] checks ops,
    /// not their parts.
    pub(crate) fn linear(
        &self,
        phase: Phase,
        graph: u64,
        forward: u32,
        index: u32,
        part: Part,
    ) -> Option<LinearEmu> {
        match &self.uniform {
            Some((parts, _)) => Some(parts[&part]),
            None => {
                let key = self.entry_key((phase, graph, index), forward)?;
                self.linears.get(&(key, part)).copied()
            }
        }
    }

    /// How a lone router (`Op::MoeRoute`) at `index` of `graph`, in its forward numbered
    /// `forward` in `phase`, is emulated: on a uniform table it takes [`Part::Router`] (as
    /// `Op::MoeFfn`'s router does, so the two routers are emulated alike); on a precision-report
    /// table it reads the op's filed [`Part::Whole`] row.
    pub(crate) fn router(
        &self,
        phase: Phase,
        graph: u64,
        forward: u32,
        index: u32,
    ) -> Option<LinearEmu> {
        match &self.uniform {
            Some((parts, _)) => Some(parts[&Part::Router]),
            None => {
                let key = self.entry_key((phase, graph, index), forward)?;
                self.linears.get(&(key, Part::Whole)).copied()
            }
        }
    }

    /// The rounding the KV store at `index` applies to its source in the forward numbered
    /// `forward` of its graph in `phase`.
    pub(crate) fn kv_source(&self, phase: Phase, graph: u64, forward: u32, index: u32) -> Round {
        match &self.uniform {
            Some((_, r)) => *r,
            None => self
                .entry_key((phase, graph, index), forward)
                .and_then(|key| self.kv_source.get(&key).copied())
                .unwrap_or(Round::None),
        }
    }

    /// How the attention op at `index` of a graph with id `graph`, in the forward numbered
    /// `forward` of that graph in `phase`, is emulated; `None` when the report filed no attention
    /// there, which a backend about to compute it must refuse. A table of [`Self::uniform`] and
    /// the like answers [`AttnEmu::F32`] for an op [`Self::with_attention`] did not set.
    pub(crate) fn attention(
        &self,
        phase: Phase,
        graph: u64,
        forward: u32,
        index: u32,
    ) -> Option<AttnEmu> {
        match (&self.uniform, self.uniform_attention) {
            (_, Some(a)) => Some(a),
            (Some(_), None) => Some(AttnEmu::F32),
            (None, None) => {
                let key = self.entry_key((phase, graph, index), forward)?;
                self.attention.get(&key).copied()
            }
        }
    }

    /// An error naming the first op of `g` (a graph run in `phase`) the report files ops like
    /// but did not file, which says the CPU built another graph than the GPU ran.
    pub(crate) fn check_graph(&self, phase: Phase, g: &Graph) -> Result<u64, String> {
        let id = graph_id(g);
        if self.uniform.is_some() {
            return Ok(id);
        }
        for (index, op) in g.ops.iter().enumerate() {
            if let Some((_, name, _)) = classify(g, op) {
                if !self.known.contains(&(phase, id, index as u32)) {
                    return Err(format!(
                        "the emulated GPU run filed no {name} at {phase:?} op {index} of graph \
                         {id:016x}: the CPU built another graph than the GPU ran"
                    ));
                }
            }
        }
        Ok(id)
    }
}
