//! The DeltaNet parameters.

use super::types::{Axis, Kind, Param, Ty, Value, fixed_set};
use crate::tuning::DeltaNetPrefill;

pub(super) const PARAMS: &[Param] = &[
    Param {
        family: "deltanet",
        name: "prefill_mode",
        kind: Kind::Variant,
        ty: Ty::Choice(DeltaNetPrefill::NAMES),
        axis: Axis::None,
        doc: "the DeltaNet kernels a batched (rows >= 2) forward takes, each falling back down \
              the list when it cannot serve the shape. seq: the token-serial scan with the state \
              in registers (deltanet_seq; head_k 128 and head_v a multiple of \
              deltanet_seq.ncol). chunked_split: the chunked delta rule with its prep pass split \
              out (coopmat on f16 cooperative-matrix devices, FMA otherwise). chunked: the \
              monolithic chunked kernel. serial: the one-token recurrence per row, as decode runs \
              it",
        rule: "seq",
        default: |_, _| Value::Text(DeltaNetPrefill::Seq.name().to_string()),
        get: |t, _| Value::Text(t.deltanet_prefill.name().to_string()),
        set: |t, _, v| {
            t.deltanet_prefill =
                DeltaNetPrefill::from_name(v.text()).expect("validated as a DeltaNet prefill mode");
        },
    },
    Param {
        family: "deltanet_seq",
        name: "ncol",
        kind: Kind::Fixed,
        ty: Ty::Set(&[2]),
        axis: Axis::None,
        doc: "state columns one deltanet_seq workgroup owns (deltanet_seq.comp's NCOL); head_v \
              must be a multiple of it for deltanet.prefill_mode = seq to take that kernel",
        rule: "2 (fixed: deltanet_seq.comp)",
        default: |_, _| Value::Uint(crate::recorder::DN_SEQ_NCOL as u64),
        get: |_, _| Value::Uint(crate::recorder::DN_SEQ_NCOL as u64),
        set: fixed_set,
    },
];
