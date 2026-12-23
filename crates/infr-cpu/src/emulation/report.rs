//! Building the table from a GPU run's precision report.

use super::{int8_arm, AttnEmu, Emulation, EntryKey, LinearEmu, Refusal};
use infr_core::precision::{OpEntry, OpRole, Phase, PrecisionReport, Round, Rounds};
use std::collections::HashSet;

impl Emulation {
    /// The emulation of the GPU run `report` describes, or why it cannot be one.
    pub fn from_report(report: &PrecisionReport) -> Result<Emulation, Refusal> {
        let conflicts: Vec<_> = report.conflicts().collect();
        if !conflicts.is_empty() {
            return Err(Refusal::Conflicted(conflicts));
        }
        let inconsistent = report.inconsistent().count();
        if inconsistent > 0 {
            return Err(Refusal::Inconsistent(inconsistent));
        }
        let untagged: Vec<String> = report
            .untagged()
            .map(|(p, role, op, kernel)| format!("{p:?} {role:?} {op} {kernel:?}"))
            .collect();
        if !untagged.is_empty() {
            return Err(Refusal::Untagged(untagged));
        }
        let mut e = Emulation::default();
        for phase in [Phase::Prefill, Phase::Decode] {
            let p = report.phase(phase);
            for &(graph, index) in p.ops.keys() {
                e.known.insert((phase, graph, index));
            }
            for &(graph, index, forward) in p.forwards.keys() {
                e.by_forward
                    .entry((phase, graph, index))
                    .or_default()
                    .push(forward);
            }
            for (&graph, f) in &p.graph_forwards {
                if p.ops.keys().any(|&(g, _)| g == graph) {
                    e.graph_forwards.insert((phase, graph), f.clone());
                }
            }
            let whole: Vec<(EntryKey, &OpEntry)> = p
                .ops
                .iter()
                .filter(|(&(g, i), _)| !e.by_forward.contains_key(&(phase, g, i)))
                .map(|(&(g, i), op)| ((phase, g, i, None), op))
                .collect();
            let forwards = p
                .forwards
                .iter()
                .map(|(&(g, i, f), op)| ((phase, g, i, Some(f)), op));
            for (key, op) in whole.into_iter().chain(forwards) {
                e.file(key, op)?;
            }
        }
        Ok(e)
    }

    /// File `op`, the report's entry for `key`, in the table.
    fn file(&mut self, key: EntryKey, op: &OpEntry) -> Result<(), Refusal> {
        let (phase, graph, index, _) = key;
        let unsupported = |why: String| Refusal::Unsupported {
            phase,
            graph,
            index,
            why,
        };
        for &(part, order, _) in &op.orders {
            let filed = self.orders.entry((key, part)).or_default();
            if let Err(at) = filed.binary_search(&order) {
                filed.insert(at, order);
            }
        }
        match op.role {
            OpRole::Linear | OpRole::Router => {
                if let Some(order) = int8_arm::declared_by_all(op) {
                    self.computed.insert(key, order);
                }
                for &(part, precision, _) in &op.math {
                    let l = LinearEmu::from_precision(precision).map_err(unsupported)?;
                    if op.name != "Linear" && l.weight != Round::None {
                        return Err(unsupported(format!(
                            "{} rounds its {part:?} weights to {:?}, which the expert \
                             and router decode does not emulate",
                            op.name, l.weight
                        )));
                    }
                    self.linears.insert((key, part), l);
                }
            }
            OpRole::KvWrite => {
                let srcs: HashSet<Round> = op
                    .rounds
                    .iter()
                    .filter_map(|(r, _)| match r {
                        Rounds::Kv { src, .. } => Some(*src),
                        _ => None,
                    })
                    .collect();
                let mut srcs = srcs.into_iter();
                match (srcs.next(), srcs.next()) {
                    (None, _) => {}
                    (Some(src), None) => {
                        self.kv_source.insert(key, src);
                    }
                    (Some(_), Some(_)) => {
                        return Err(unsupported(
                            "the KV store rounds its source two ways".into(),
                        ))
                    }
                }
            }
            OpRole::Attention => {
                let mut declared = op.math.iter().map(|&(_, p, _)| p);
                let first = declared
                    .next()
                    .ok_or_else(|| unsupported("declared no precision".into()))?;
                if declared.any(|p| p != first) {
                    return Err(unsupported("the attention declared two precisions".into()));
                }
                let a = AttnEmu::from_precision(op.name, first, &op.rounds, &op.kv)
                    .map_err(unsupported)?;
                self.attention.insert(key, a);
            }
        }
        Ok(())
    }
}
