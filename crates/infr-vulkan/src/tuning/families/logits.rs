//! The `logits.*` parameters.

use super::types::{Axis, Kind, Param, Ty, Value};
use crate::tuning::LogitsDecodeRow;

pub(super) const PARAMS: &[Param] = &[Param {
    family: "logits",
    name: "decode_row",
    kind: Kind::Host,
    ty: Ty::Choice(LogitsDecodeRow::NAMES),
    axis: Axis::None,
    doc: "where the LM head writes a session's decode logits row. auto: a device-local \
          buffer copied to the host once per row the host reads, unless the host buffer is \
          itself mapped device-local memory (the Intel Xe1 iGPU; the Raphael iGPU's is not, \
          so it copies), which is written directly. \
          direct: always the host buffer, with no device copy and no device bytes priced in \
          the context fit",
    rule: "auto (a device row sets direct for the RX 7900 XTX under RADV, whose LM head \
           loses its overlap with the surrounding work when it writes VRAM)",
    default: |_, _| Value::Text(LogitsDecodeRow::Auto.name().to_string()),
    get: |t, _| Value::Text(t.logits_decode_row.name().to_string()),
    set: |t, _, v| {
        t.logits_decode_row =
            LogitsDecodeRow::from_name(v.text()).expect("validated as a logits decode row");
    },
}];
