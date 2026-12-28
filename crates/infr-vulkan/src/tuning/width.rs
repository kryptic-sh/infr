//! A subgroup width of a kernel family's own: its default, and which widths a device can take.
//! [`WIDTHS`] lists every such parameter.

use super::families::{Param, Value};
use super::{DeviceFacts, Tuning};
use crate::ops::WAVE64_WIDTH;

/// One family's width parameter.
struct Width {
    key: &'static str,
    /// Whether, left alone and off the wave64 path, it is the width `device.sg_pref` resolves to:
    /// only for a kernel that followed `device.sg_pref` before it had a width of its own. A kernel
    /// pinned to 32 keeps 32, on a device whose `sg_pref` is 16 too.
    follows_sg_pref: bool,
}

/// Every width parameter.
const WIDTHS: &[Width] = &[
    Width {
        key: "gemv_sg.width",
        follows_sg_pref: true,
    },
    Width {
        key: "mla.sg_width",
        follows_sg_pref: false,
    },
    Width {
        key: "mmv_mrow.m16_width",
        follows_sg_pref: true,
    },
];

fn width_of(p: &Param) -> Option<&'static Width> {
    WIDTHS.iter().find(|w| w.key == p.key())
}

/// `device.sg_pref`'s generic default:
/// - `64` on wave64-only (GCN) / wave64-path devices (converted kernels run natively at 64);
/// - `16` when the device can pin 16 (Intel Xe1/Xe2, narrow-16 devices);
/// - `subgroup_max` on narrow-only devices whose largest width is below 16 (`8` or `4`);
/// - `32` everywhere else (RDNA, NVIDIA, unknown).
pub(super) fn sg_pref_default(f: &DeviceFacts) -> Value {
    if f.wave64 {
        return Value::Uint(u64::from(WAVE64_WIDTH));
    }
    if f.subgroup_min > 0 && f.subgroup_min <= 16 && f.subgroup_max >= 16 {
        return Value::Uint(16);
    }
    if f.subgroup_max > 0 && f.subgroup_max < 32 {
        return Value::Uint(u64::from(f.subgroup_max));
    }
    Value::Uint(32)
}

/// Generic default for kernel families that were pinned to 32 before parameterization (e.g.
/// `attn_mrows.subgroup`): `64` on the wave64 path, `subgroup_max` on narrow-only devices
/// (`subgroup_max < 32`), and `32` on RDNA, NVIDIA, and Intel `[8, 32]` (where table rows move
/// measured families to 16).
pub(super) fn native_width_default(f: &DeviceFacts) -> Value {
    if f.wave64 {
        Value::Uint(u64::from(WAVE64_WIDTH))
    } else if f.subgroup_max > 0 && f.subgroup_max < 32 {
        Value::Uint(u64::from(f.subgroup_max))
    } else {
        Value::Uint(32)
    }
}

/// The generic default of a width that follows `device.sg_pref`: the whole wave on the wave64
/// path, else what `device.sg_pref` defaults to. A kernel pinned to 32 today needs a different
/// default function: this one is 16 where `device.sg_pref` is.
pub(super) fn default_width(f: &DeviceFacts) -> Value {
    if f.wave64 {
        Value::Uint(u64::from(WAVE64_WIDTH))
    } else {
        sg_pref_default(f)
    }
}

/// The value `p` takes when nothing set it and it follows `device.sg_pref`, with where that came
/// from: off the wave64 path, what `device.sg_pref` resolved to (`tuning` and `resolved` hold it
/// already, the `device` family resolving first). `resolved` gives a resolved parameter's source.
pub(super) fn follow<'a>(
    p: &Param,
    source: &str,
    f: &DeviceFacts,
    tuning: &Tuning,
    resolved: impl Fn(&str) -> Option<&'a str>,
) -> Option<(Value, String)> {
    if !width_of(p).is_some_and(|w| w.follows_sg_pref) || source != "default" || f.wave64 {
        return None;
    }
    let source = match resolved("device.sg_pref") {
        Some(from) if from != "default" => format!("follows device.sg_pref: {from}"),
        _ => source.to_string(),
    };
    Some((Value::Uint(u64::from(tuning.sg_pref)), source))
}

/// Whether the device `f` describes can run the value `v` of `p`: a width of a `params.glsl`
/// kernel is pinned, so it must be in the device's subgroup range, or on native wave64 the whole
/// 64-lane wave. Every other parameter passes.
pub(super) fn check(p: &Param, f: &DeviceFacts, v: &Value) -> Result<(), String> {
    if width_of(p).is_none() {
        return Ok(());
    }
    let width = v.u32();
    if f.wave64 {
        if width == WAVE64_WIDTH {
            return Ok(());
        }
        return Err(format!(
            "asks for {width} lanes, but this device runs native wave64, which only takes \
             {WAVE64_WIDTH}"
        ));
    }
    if f.subgroup_min <= width && width <= f.subgroup_max {
        return Ok(());
    }
    Err(format!(
        "asks for {width} lanes, but this device's subgroups are {} to {} lanes",
        f.subgroup_min, f.subgroup_max
    ))
}
