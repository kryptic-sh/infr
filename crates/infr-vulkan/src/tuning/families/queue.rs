//! The `queue.*` parameters.

use super::types::{Axis, Kind, Param, Ty, Value};
use crate::tuning::QueueFamily;

pub(super) const PARAMS: &[Param] = &[Param {
    family: "queue",
    name: "family",
    kind: Kind::Host,
    ty: Ty::Choice(QueueFamily::NAMES),
    axis: Axis::None,
    doc: "which queue family inference submits on. auto: a COMPUTE-only family when the \
          device has one that writes timestamps (amdgpu: the comp rings, scheduled beside \
          the ring the compositor renders on, so the desktop stays responsive), else the \
          universal family. compute: the same choice, with a warning that says why when it \
          falls back. graphics: always the universal (graphics and compute) family",
    rule: "auto on a discrete device; graphics on an integrated one, where the compute \
           ring's hang budget measured tighter under RADV (a measured driver's row sets auto)",
    default: |f, _| {
        let v = if f.integrated {
            QueueFamily::Graphics
        } else {
            QueueFamily::Auto
        };
        Value::Text(v.name().to_string())
    },
    get: |t, _| Value::Text(t.queue_family.name().to_string()),
    set: |t, _, v| {
        t.queue_family = QueueFamily::from_name(v.text()).expect("validated as a queue family");
    },
}];
