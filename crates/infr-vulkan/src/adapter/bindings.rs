//! The check of the buffers a forward is handed, run before anything is recorded: what `Bindings`
//! holds comes from the caller, and the kernels index each buffer by its tensor's dimensions.

use super::*;

/// What one bound buffer offers the check.
pub(super) struct Bound {
    pub(super) len: usize,
    /// Whether this backend allocated it.
    pub(super) ours: bool,
}

/// What a pager, or the alias table, holds of a bound buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Held {
    /// The dense pager streams it.
    Streamed,
    /// The MoE pager serves it under this role.
    Expert(crate::pager::Role),
    /// A resident buffer stands in for it.
    Aliased,
}

/// [`check`] over what `bindings` holds for `graph`: each bound buffer resolved through `aliases`
/// as the lowering resolves it, and what the pagers hold told by the pagers.
pub(super) fn check_bindings(
    be_: &VulkanBackend,
    graph: &Graph,
    bindings: &Bindings,
    aliases: Option<&crate::pager::WeightAliases>,
) -> Result<()> {
    let alias = |b| aliases.and_then(|a| a.get(crate::pager::buffer_identity(b)));
    check(
        graph,
        |id| {
            let bound = bindings.get(id)?;
            let b = alias(bound).unwrap_or(bound);
            Some(Bound {
                len: b.len_bytes(),
                ours: b
                    .as_any()
                    .downcast_ref::<crate::VkBuffer>()
                    .is_some_and(|v| std::sync::Arc::ptr_eq(&v.shared, &be_.shared)),
            })
        },
        |id, held| {
            // Pagers and aliases are both keyed by the buffer the caller bound.
            bindings.get(id).is_some_and(|b| match held {
                Held::Aliased => alias(b).is_some(),
                Held::Streamed => be_
                    .dense_pager()
                    .lock()
                    .expect("dense pager poisoned")
                    .as_ref()
                    .is_some_and(|s| s.is_streamed(crate::pager::buffer_identity(b))),
                Held::Expert(role) => be_
                    .moe_pager()
                    .lock()
                    .expect("moe pager poisoned")
                    .as_ref()
                    .is_some_and(|s| s.is_paged(role, crate::pager::buffer_identity(b))),
            })
        },
    )
}

/// Whether `op` reads weight `id` from a pager, so that its bound buffer may be a placeholder: a
/// `Linear`'s streamed `weight`, or an expert bank of a `MoeFfn` whose gate bank is paged. A
/// resident stand-in for a `Linear`'s weight, or for a `MoeFfn`'s gate, is read instead of the
/// pager. A tensor the op also takes as another operand is read from its buffer.
fn served(op: &Op, id: TensorId, held: &impl Fn(TensorId, Held) -> bool) -> bool {
    use crate::pager::Role;
    // Each arm names every field, so that a new operand of the op forces a decision here. A `dst`
    // is written, and `check` refuses any weight an op writes.
    match *op {
        Op::Linear {
            x,
            weight,
            dst: _,
            m: _,
            in_f: _,
            out_f: _,
            w_off: _,
        } => id == weight && id != x && held(id, Held::Streamed) && !held(id, Held::Aliased),
        Op::MoeFfn {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            router_b,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
            in_scale,
            down_scale,
            exp_probs_b,
            expert_ids,
            fused_gate_up: _,
            ungated: _,
            router_ne: _,
            dst: _,
            ne: _,
            n_expert: _,
            n_used: _,
            n_ff_exp: _,
            scale: _,
            act: _,
            swiglu_clamp: _,
            gating: _,
            norm_w: _,
            weight_before: _,
            ep_band: _,
            n_expert_groups: _,
            n_expert_groups_used: _,
        } => {
            let also = [
                Some(x),
                Some(router_x),
                Some(router),
                router_b,
                gate_exps_b,
                up_exps_b,
                down_exps_b,
                in_scale,
                down_scale,
                exp_probs_b,
                expert_ids,
            ];
            !also.contains(&Some(id))
                && held(gate_exps, Held::Expert(Role::Gate))
                && !held(gate_exps, Held::Aliased)
                // A fused bank is bound as both gate and up.
                && (id == gate_exps
                    || id == up_exps && held(id, Held::Expert(Role::Up))
                    || id == down_exps && held(id, Held::Expert(Role::Down)))
        }
        _ => false,
    }
}

/// Goes over what each op of `g` reads and writes, `Internal` tensors aside (the adapter
/// allocates those itself and reads no binding for them), and refuses: a written `Weight`; a
/// tensor nothing binds; another backend's buffer; a tensor whose byte length overflows; and a
/// buffer shorter than the tensor's whole blocks (with an i2_s tensor's scale after them). A
/// longer buffer is taken. A short `Weight` is excused in an op that reads it from a pager
/// ([`served`]), and in no other. A format with no block geometry (EXL3) has no length to hold
/// here: `exl3_linear` checks its own.
pub(super) fn check(
    g: &Graph,
    bound: impl Fn(TensorId) -> Option<Bound>,
    held: impl Fn(TensorId, Held) -> bool,
) -> Result<()> {
    // Per tensor, once it has been looked at: the bytes a short buffer needs and has.
    let mut seen: Vec<Option<Option<(usize, usize)>>> = vec![None; g.tensors.len()];
    for op in &g.ops {
        let mut check_one = |id: TensorId, is_write: bool| -> Result<()> {
            let i = id.0 as usize;
            let decl = &g.tensors[i];
            if decl.kind == TensorKind::Internal {
                return Ok(());
            }
            let refused = |what: String| {
                let label = decl.label.as_deref().unwrap_or("unlabelled");
                be(format!(
                    "vulkan adapter: {:?} tensor {i} ({label}) {what}",
                    decl.kind
                ))
            };
            let weight = decl.kind == TensorKind::Weight;
            if weight && is_write {
                return Err(refused("is written, and is a weight".into()));
            }
            let short = match seen[i] {
                Some(short) => short,
                None => {
                    let Some(Bound { len, ours }) = bound(id) else {
                        return Err(refused("is not bound".into()));
                    };
                    if !ours {
                        return Err(refused("is bound to another backend's buffer".into()));
                    }
                    let dtype = decl.desc.dtype;
                    let (elems, _) = infr_core::decode_spec::block_layout(dtype);
                    let short = if elems == 0 {
                        None
                    } else {
                        let need = infr_gguf::checked_numel(&decl.desc.shape)
                            .and_then(|n| infr_gguf::checked_tensor_nbytes(dtype, n - n % elems))
                            .ok_or_else(|| refused("has a byte length that overflows".into()))?;
                        (len < need).then_some((need, len))
                    };
                    seen[i] = Some(short);
                    short
                }
            };
            if let Some((need, len)) = short
                && !(weight && served(op, id, &held))
            {
                return Err(refused(format!("holds {need} bytes, and its buffer {len}")));
            }
            Ok(())
        };
        // Visited once for the reads and once for the writes: `visit_io` takes both closures at
        // once, and each needs `check_one`. `io` would allocate on every static forward.
        let mut checked = Ok(());
        op.visit_io(
            |id| {
                if checked.is_ok() {
                    checked = check_one(id, false);
                }
            },
            |_| {},
        );
        op.visit_io(
            |_| {},
            |id| {
                if checked.is_ok() {
                    checked = check_one(id, true);
                }
            },
        );
        checked?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "bindings_tests.rs"]
mod tests;
