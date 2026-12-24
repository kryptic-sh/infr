//! The `device.*` parameters.

use super::types::{Axis, Kind, Param, Ty, Value, uint};
use crate::tuning::width;

pub(super) const PARAMS: &[Param] = &[
    Param {
        family: "device",
        name: "sg_pref",
        kind: Kind::Pin,
        ty: Ty::Set(&[16, 32]),
        axis: Axis::None,
        doc: "subgroup width the decode GEMV/reduction kernels that take one are pinned to \
              (the dense subgroup GEMV has its own, gemv_sg.width, which follows this one)",
        rule: "16 (or the minimum, if above 16) when the device can pin 16 or less, else 32; a \
               16 the device cannot pin falls back to 32",
        default: |f, _| width::sg_pref_default(f),
        get: |t, _| Value::Uint(u64::from(t.sg_pref)),
        set: |t, _, v| t.sg_pref = v.u32(),
    },
    Param {
        family: "device",
        name: "llc_bytes",
        kind: Kind::Host,
        ty: uint(0, u64::MAX),
        axis: Axis::None,
        doc: "the GPU's last-level cache, in bytes, for the choices that size work by it; a \
              setting of 0 means not known and turns the measurement off",
        rule: "0 here, standing for the measured figure: a read-bandwidth sweep over growing \
               buffers, taking the size where the rate falls halfway from the cache's to the \
               memory's, run when the figure is first read (`infr tune show` reads it) and kept \
               per device and driver in the infr cache directory; a device row with the card's \
               published figure is used instead where one matches",
        default: |_, _| Value::Uint(0),
        get: |t, _| Value::Uint(t.llc_bytes),
        set: |t, _, v| t.llc_bytes = v.uint(),
    },
];
