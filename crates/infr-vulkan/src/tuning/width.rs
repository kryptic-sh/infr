//! The subgroup width of a `params.glsl` kernel family: its default, and which widths a device
//! can take. [`WIDTHS`] lists every family with a width of its own.

use super::families::{Param, Value};
use super::{DeviceFacts, Tuning};
use crate::ops::WAVE64_WIDTH;
use crate::spec::EMULATED_WIDTH;

/// One `params.glsl` family's width parameter.
struct Width {
    key: &'static str,
    /// Whether, left alone and off the wave64 path, it is the width `device.sg_pref` resolves to:
    /// only for a kernel that followed `device.sg_pref` before it was converted. A kernel pinned
    /// to 32 keeps 32, on a device whose `sg_pref` is 16 too.
    follows_sg_pref: bool,
}

/// Every width parameter.
const WIDTHS: &[Width] = &[Width {
    key: "gemv_sg.width",
    follows_sg_pref: true,
}];

fn width_of(p: &Param) -> Option<&'static Width> {
    WIDTHS.iter().find(|w| w.key == p.key())
}

/// `device.sg_pref`'s generic default.
pub(super) fn sg_pref_default(f: &DeviceFacts) -> Value {
    Value::Uint(if f.subgroup_min <= 16 {
        16u64.max(u64::from(f.subgroup_min))
    } else {
        32
    })
}

/// `gemv_sg.width`'s generic default: the whole wave on the wave64 path, else what
/// `device.sg_pref` defaults to. A kernel pinned to 32 today needs a different default function:
/// this one is 16 where `device.sg_pref` is.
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
/// kernel is pinned, so it must be in the device's subgroup range, or on the wave64 path the
/// emulated or the whole width. Every other parameter passes.
pub(super) fn check(p: &Param, f: &DeviceFacts, v: &Value) -> Result<(), String> {
    if width_of(p).is_none() {
        return Ok(());
    }
    let width = v.u32();
    if f.wave64 {
        // The path pins 64; a kernel at the emulated width runs inside it.
        if width == WAVE64_WIDTH || width == EMULATED_WIDTH {
            return Ok(());
        }
        return Err(format!(
            "asks for {width} lanes, but this device runs the wave64 path, which takes \
             {EMULATED_WIDTH} (emulated) or {WAVE64_WIDTH}"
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
