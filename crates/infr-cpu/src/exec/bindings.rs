//! Checks on the buffers a walk is handed, run before its first op: what [`Bindings`] holds comes
//! from the caller, and the op bodies lock, cast and slice it.

use crate::buffer::try_cpu_buf;
use infr_core::backend::{Bindings, Buffer};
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

/// The buffer bound to `id`. Every arm asks for a buffer here: what nothing binds, an `Internal`
/// operand say, is refused where it is read.
pub(super) fn bound<'a>(
    g: &Graph,
    bindings: &Bindings<'a>,
    id: TensorId,
) -> Result<&'a dyn Buffer> {
    bindings
        .get(id)
        .ok_or_else(|| refused(g, id, "is not bound"))
}

/// Goes over every tensor an op reads or writes and every one the walk writes back, and refuses:
/// a `Weight` or `Input` that an op touches and nothing binds; a bound buffer of another backend; a
/// read-only one for a tensor of at least one element that is written; for an `Output` of at least
/// one element, a buffer of any size but four bytes an element; and for an F32, F16, BF16, I32 or
/// U32 tensor, a buffer shorter than its elements at that dtype.
pub(super) fn check_bindings(g: &Graph, bindings: &Bindings<'_>) -> Result<()> {
    let (written, touched) = (g.written(), g.touched());
    // In declaration order, as the loop below goes.
    let mut write_back = infr_core::exec::write_back_targets(g).peekable();
    for (i, decl) in g.tensors.iter().enumerate() {
        let id = TensorId(i as u32);
        let back = write_back.next_if_eq(&id).is_some();
        let writes = back || written.contains(&id);
        if !touched.contains(&id) && !writes {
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
        if writes && decl.desc.numel() != 0 && !cpu.is_owned() {
            return Err(refused(g, id, "is written, and its buffer is read-only"));
        }
        // An output is copied out of the walk's f32 values, whatever dtype it declares, into a
        // buffer of exactly their size. An input is loaded and copied back as its whole buffer, so
        // a longer one is taken.
        let (have, values) = (buf.len_bytes(), decl.desc.numel() * 4);
        if back && decl.kind == TensorKind::Output && values != 0 && have != values {
            return Err(refused(
                g,
                id,
                format!("is {values} bytes, and its buffer is {have}"),
            ));
        }
        if let Some(need) = decl.desc.dtype.dense_bytes(decl.desc.numel()) {
            if have < need {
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
