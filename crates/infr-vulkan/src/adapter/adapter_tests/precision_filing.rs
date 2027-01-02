//! What the precision log files an op as, where a fold moves a `WriteKv` into another op's
//! dispatch.

use super::kv_write_fusion::{indexer_kv_case, mla_kv_case};
use super::*;
use crate::precision::PrecisionLog;
use infr_core::fusion::{FusionCfg, FusionPlan, MlaIndexerFolds, plan_fusions};
use infr_core::precision::{DispatchCounts, Phase, classify};

fn folds(graph: &Graph) -> FusionPlan {
    plan_fusions(
        graph,
        &FusionCfg {
            linear_add: None,
            kv_write: None,
            add_rms_norm: false,
            moe_add: false,
            shared_expert_add: false,
            rmsnorm_act_quant: false,
            mla_indexer: MlaIndexerFolds {
                mla_kv: true,
                indexer_kv: true,
                rope_gain: true,
                indexer_mask: true,
            },
            softcap: None,
        },
    )
}

/// The log of one forward of `graph` with one dispatch per live op of `plan`, each op opened by
/// `open`: what it counted under classified ops, then under the others.
fn logged(
    graph: &Graph,
    plan: &FusionPlan,
    open: impl Fn(&PrecisionLog, usize),
) -> [DispatchCounts; 2] {
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_forward(graph);
    for (op_idx, _) in infr_core::exec::live_ops(&graph.ops, &plan.skip) {
        open(&log, op_idx);
        log.dispatched("kernel", &[], 0);
    }
    log.end_op();
    log.forwards_ran(1);
    let report = log.report();
    [report.prefill.dispatched, report.prefill.unclassified]
}

fn filed(graph: &Graph, plan: &FusionPlan) -> [DispatchCounts; 2] {
    logged(graph, plan, |log, op_idx| {
        precision_begin(
            log,
            graph,
            op_idx,
            &plan.kv_write,
            &plan.mla_kv,
            &plan.indexer_kv,
        );
    })
}

/// Every op the report classifies is filed under the MLA and indexer KV folds, which absorb the
/// `WriteKv` into their own dispatch: an emulated reference asks for each.
#[test]
fn a_folded_kv_write_is_filed_as_the_write_it_absorbed() {
    for graph in [mla_kv_case(false).0, indexer_kv_case(false).0] {
        let plan = folds(&graph);
        assert_eq!(plan.mla_kv.len() + plan.indexer_kv.len(), 1, "no fold");
        let want: Vec<(u32, &str)> = (0u32..)
            .zip(&graph.ops)
            .filter_map(|(i, op)| classify(&graph, op).map(|(_, name, _)| (i, name)))
            .collect();
        assert!(want.iter().any(|&(_, name)| name == "WriteKv"), "{want:?}");
        let [classified, _] = filed(&graph, &plan);
        let got: Vec<(u32, &str)> = classified.keys().map(|s| (s.index, s.op)).collect();
        assert_eq!(got, want);
    }
}

/// Without such a fold every op is filed as itself.
#[test]
fn a_graph_without_the_folds_is_logged_as_its_own_ops() {
    for graph in [mla_kv_case(true).0, indexer_kv_case(true).0] {
        let plan = folds(&graph);
        assert!(plan.mla_kv.is_empty() && plan.indexer_kv.is_empty());
        let own = logged(&graph, &plan, |log, op_idx| {
            log.begin_op(&graph, op_idx, &graph.ops[op_idx]);
        });
        assert_eq!(filed(&graph, &plan), own);
    }
}
