//! Checks on the buffers a walk is handed, run before its first op: what [`Bindings`] holds comes
//! from the caller, and the op bodies lock, cast and slice it.

use crate::buffer::try_cpu_buf;
use infr_core::backend::Bindings;
use infr_core::error::{Error, Result};
use infr_core::graph::{Graph, TensorKind};
use infr_core::tensor::TensorId;

/// The error naming tensor `id` of `g` and `what` is wrong with its buffer.
pub(super) fn refused(g: &Graph, id: TensorId, what: impl std::fmt::Display) -> Error {
    let decl = &g.tensors[id.0 as usize];
    let label = decl.label.as_deref().unwrap_or("unlabelled");
    Error::backend(format!(
        "cpu backend: {:?} tensor {} ({label}) {what}",
        decl.kind, id.0
    ))
}

/// Every tensor an op reads or writes that lives in a bound buffer: each `Weight` and `Input` is
/// bound; each bound buffer is this backend's, is writable where an op writes it or the walk
/// writes it back, and holds the whole tensor where the dtype is dense.
pub(super) fn check_bindings(g: &Graph, bindings: &Bindings<'_>) -> Result<()> {
    let written: std::collections::HashSet<TensorId> = g
        .ops
        .iter()
        .flat_map(|op| op.io().1)
        .chain(infr_core::exec::write_back_targets(g))
        .collect();
    let touched = g.touched();
    for (i, decl) in g.tensors.iter().enumerate() {
        let id = TensorId(i as u32);
        if !touched.contains(&id) && !written.contains(&id) {
            continue;
        }
        let Some(buf) = bindings.get(id) else {
            if touched.contains(&id) && matches!(decl.kind, TensorKind::Weight | TensorKind::Input)
            {
                return Err(refused(g, id, "is not bound"));
            }
            continue;
        };
        let Some(cpu) = try_cpu_buf(buf) else {
            return Err(refused(g, id, "is bound to another backend's buffer"));
        };
        if written.contains(&id) && decl.desc.numel() != 0 && !cpu.is_owned() {
            return Err(refused(g, id, "is written, and its buffer is read-only"));
        }
        if let Some(need) = decl.desc.dtype.dense_bytes(decl.desc.numel()) {
            if buf.len_bytes() < need {
                let have = buf.len_bytes();
                return Err(refused(
                    g,
                    id,
                    format!("holds {need} bytes, and its buffer {have}"),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "bindings_tests.rs"]
mod tests;
