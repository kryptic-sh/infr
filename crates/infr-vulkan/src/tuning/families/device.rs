//! The `device.*` parameters.

use super::types::{Axis, Kind, Param, Ty, Value, uint};
use crate::tuning::{LinearLineup, width};

pub(super) const PARAMS: &[Param] = &[
    Param {
        family: "device",
        name: "sg_pref",
        kind: Kind::Pin,
        ty: Ty::Set(&[4, 8, 16, 32, 64]),
        axis: Axis::None,
        doc: "subgroup width the decode GEMV/reduction kernels that take one are pinned to \
              (the dense subgroup GEMV and the int8 multi-row GEMV's builds past eight rows have \
              their own, gemv_sg.width and mmv_mrow.m16_width, which follow this one)",
        rule: "64 on wave64-only (GCN) devices, 16 when the device can pin 16 (Intel), \
               subgroup_max on narrower-only devices (8 or 4), else 32 (RDNA, NVIDIA); a width \
               the device cannot pin falls back to the device's default",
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
    Param {
        family: "linear",
        name: "lineup",
        kind: Kind::Variant,
        ty: Ty::Choice(LinearLineup::NAMES),
        axis: Axis::None,
        doc: "activation lineup for quantized Linear and MoE lowering: float keeps prefill, \
              decode, multi-row (m = 2..=16), MTP verify, and resident/paged MoE on f32 \
              activations with no int8 dp4a or int8 cooperative-matrix routes (and turns on \
              gemm.kq_fma and gemv.kq_fma unless individually overridden); int8 allows int8 \
              activation paths when hardware supports them; auto chooses float without an \
              accelerated int8 dot and int8 otherwise",
        rule: "float where the driver does not report an accelerated packed int8 dot \
               (!dot_accelerated: GCN, Vega, Polaris, and non-dp4a cards), else auto",
        default: |f, _| {
            Value::Text(
                if f.dot_accelerated {
                    LinearLineup::Auto
                } else {
                    LinearLineup::Float
                }
                .name()
                .to_string(),
            )
        },
        get: |t, _| Value::Text(t.linear_lineup.name().to_string()),
        set: |t, _, v| {
            t.linear_lineup =
                LinearLineup::from_name(v.text()).expect("validated as a LinearLineup");
        },
    },
];
