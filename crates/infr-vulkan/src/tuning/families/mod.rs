//! Every tunable parameter, one descriptor each: what it is, what values it takes, its generic
//! default as a function of the device's facts, and how it reaches the typed
//! [`Tuning`](super::Tuning) struct.
//!
//! S1 of `docs/plan/10-tunable-kernels.md`: every value here is a runtime choice that existed
//! before the table did, migrated VERBATIM — the generic defaults in the submodules reproduce
//! exactly what the code chose before, on every device. Moving a default is a later, separate step.

mod attention;
mod deltanet;
mod device;
mod exl3;
mod gemm;
mod gemv;
mod logits;
mod memory;
mod moe;
mod norms;
mod queue;
mod submit;
mod types;

use super::DeviceFacts;

pub use types::parse_bool;
#[cfg(test)]
pub(crate) use types::Ty;
pub(crate) use types::{Axis, Kind, Param, Qual, Value};

/// The parameters whose default stands for a figure measured on the device rather than one the
/// facts decide (`device.llc_bytes`, see `crate::llc`). Their default is left out of the tuning
/// hash ([`super::TuningReport::hash`]), so a measurement's run-to-run noise never makes two
/// runs on the same card, driver and settings hash apart; a row or setting of them still counts.
pub(crate) const MEASURED: &[&str] = &["device.llc_bytes"];

/// The descriptor lists, in the order their parameters take in [`PARAMS`].
const GROUPS: &[&[Param]] = &[
    device::PARAMS,
    gemv::PARAMS,
    attention::PARAMS,
    moe::PARAMS,
    queue::PARAMS,
    memory::PARAMS,
    logits::PARAMS,
    submit::PARAMS,
    gemm::PARAMS,
    deltanet::PARAMS,
    norms::PARAMS,
    exl3::PARAMS,
];

const LEN: usize = {
    let mut len = 0;
    let mut g = 0;
    while g < GROUPS.len() {
        len += GROUPS[g].len();
        g += 1;
    }
    len
};

/// The groups copied end to end into one array of `N`, their total length.
const fn join<const N: usize>(groups: &[&[Param]]) -> [Param; N] {
    let mut out = [groups[0][0]; N];
    let mut at = 0;
    let mut g = 0;
    while g < groups.len() {
        let mut i = 0;
        while i < groups[g].len() {
            out[at] = groups[g][i];
            at += 1;
            i += 1;
        }
        g += 1;
    }
    assert!(at == N, "N is not the groups' total length");
    out
}

/// Every parameter. `infr tune list` prints them in this order.
pub(crate) static PARAMS: &[Param] = &join::<LEN>(GROUPS);

/// The parameter named `family.param`, if there is one.
pub(crate) fn find(key: &str) -> Option<&'static Param> {
    PARAMS.iter().find(|p| p.key() == key)
}

/// A setting's key split into its parameter and qualifier index.
pub(crate) fn lookup(key: &str) -> Result<(&'static Param, Qual), String> {
    let (name, qual) = infr_core::config::tune::split_key(key);
    let p = find(name).ok_or_else(|| {
        format!("`{name}` is not a tuning parameter (`infr tune list` names every one)")
    })?;
    let q = match (p.axis, qual) {
        (_, None) => None,
        (Axis::None, Some(q)) => {
            return Err(format!("`{name}` takes no qualifier (got `@{q}`)"));
        }
        (axis, Some(q)) => Some(axis.qualifiers().iter().position(|&n| n == q).ok_or_else(
            || {
                format!(
                    "`{name}` has no qualifier `@{q}` (one of: {})",
                    axis.qualifiers().join(", ")
                )
            },
        )?),
    };
    Ok((p, q))
}

/// The value a device can actually USE for `p` when the resolved value is `v`, if different, with
/// the reason: a 16-wide `device.sg_pref` or `attn_mrows.subgroup` on a device that cannot pin 16
/// runs at 32 (the rule the backend has always applied, now part of resolution so the report and
/// its hash show the width in use).
pub(crate) fn in_use(p: &Param, f: &DeviceFacts, v: &Value) -> Option<(Value, String)> {
    let is_16_pin = (p.family == "device" && p.name == "sg_pref")
        || (p.family == "attn_mrows" && p.name == "subgroup");
    if is_16_pin && *v == Value::Uint(16) {
        // The wave64 path pins 64 for every pipeline whatever a kernel asks for
        // (`ops::subgroup_pin`), which would run a 16-lane build wrong. It already reads [64, 64]
        // here, so the `wave64` test is defensive: it keeps 16 refused should that range change.
        let wave64 = f.wave64;
        if wave64 || f.subgroup_min > 16 || 16 > f.subgroup_max {
            let why = if wave64 {
                "16 requested, but this device runs the wave64 path, which cannot pin 16"
                    .to_string()
            } else {
                format!(
                    "16 requested, but this device's subgroup range [{}, {}] cannot pin 16",
                    f.subgroup_min, f.subgroup_max
                )
            };
            return Some((Value::Uint(32), why));
        }
    }
    None
}

/// The qualifier spelled for index `q` of `p`'s axis (`None` for an unqualified slot).
pub(crate) fn qual_name(p: &Param, q: Qual) -> Option<&'static str> {
    q.map(|i| p.axis.qualifiers()[i])
}

/// The slots a parameter resolves: one for an unqualified parameter, one per qualifier otherwise.
pub(crate) fn slots(p: &Param) -> Vec<Qual> {
    match p.axis {
        Axis::None => vec![None],
        axis => (0..axis.qualifiers().len()).map(Some).collect(),
    }
}
