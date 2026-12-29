//! Which of the gated ops' newer fields the Vulkan backends refuse: `Activation::SwigluOai`,
//! `router_b` and the per-expert biases of `Op::MoeFfn` and `Op::MoeRoute`.

use infr_core::DType;
use infr_core::error::Result;
use infr_core::graph::{Activation, GatedFields, Graph, Op, SwigluClamp};
use infr_core::tensor::TensorId;

use crate::{VulkanBackend, be};

/// Validate `swiglu_clamp` against the op's activation: [`SwigluClamp::PostAct`] is implemented
/// on Vulkan for [`Activation::Silu`] only.
pub(super) fn check_swiglu_clamp(
    clamp: Option<SwigluClamp>,
    act: Activation,
    what: &str,
) -> Result<Option<SwigluClamp>> {
    match clamp {
        Some(SwigluClamp::PostAct(_)) if act != Activation::Silu => Err(be(format!(
            "vulkan adapter: {what} post-activation swiglu_clamp requires Activation::Silu"
        ))),
        _ => Ok(clamp),
    }
}

/// Refuses every one of the fields, for the expert-parallel, tensor-parallel and pipeline
/// backends, none of whose routes computes them.
pub fn check_multi_device_fields(graph: &Graph) -> Result<()> {
    infr_core::graph::check_unimplemented_gated_fields(graph)
        .map_err(|e| be(format!("vulkan adapter: multi-device: {e}")))?;
    for (i, op) in graph.ops.iter().enumerate() {
        match *op {
            Op::MoeFfn {
                act,
                ungated,
                router_ne,
                ne,
                swiglu_clamp: clamp,
                ..
            } => {
                if matches!(act, Activation::Situ { .. }) {
                    return Err(be(format!(
                        "vulkan adapter: multi-device op {i} (MoeFfn) uses Activation::Situ, which is not yet implemented"
                    )));
                }
                if ungated {
                    return Err(be(format!(
                        "vulkan adapter: multi-device op {i} (MoeFfn) ungated is not yet implemented"
                    )));
                }
                if router_ne != 0 && router_ne != ne {
                    return Err(be(format!(
                        "vulkan adapter: multi-device op {i} (MoeFfn) router_ne != ne is not yet implemented"
                    )));
                }
                check_swiglu_clamp(clamp, act, &format!("multi-device op {i} ({})", op.kind()))?;
            }
            Op::GatedAct {
                act,
                swiglu_clamp: clamp,
                ..
            }
            | Op::GatedActFused {
                act,
                swiglu_clamp: clamp,
                ..
            } => {
                check_swiglu_clamp(clamp, act, &format!("multi-device op {i} ({})", op.kind()))?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Validate `Activation::Situ` parameters: finite `beta > 0.0` and finite `linear_beta`.
pub(super) fn check_situ_params(act: Activation, what: &str) -> Result<()> {
    if let Activation::Situ { beta, linear_beta } = act
        && !(beta > 0.0 && beta.is_finite() && linear_beta.is_finite())
    {
        return Err(be(format!(
            "vulkan adapter: {what} Activation::Situ requires finite beta > 0 and finite \
             linear_beta; got {act:?}"
        )));
    }
    Ok(())
}

/// Refuses any of `fields` on the paged-expert route, whose kernels read none of them except
/// `Activation::Situ`.
pub(super) fn refuse_paged(fields: GatedFields) -> Result<()> {
    let unsupported = GatedFields {
        act: fields.act.filter(|a| !matches!(a, Activation::Situ { .. })),
        ..fields
    };
    match unsupported.first() {
        Some(what) => Err(be(format!(
            "vulkan adapter: the paged-expert MoeFfn route does not compute {what}"
        ))),
        None => Ok(()),
    }
}

/// Refuses a bias that is not `len` f32 values: the kernels index it by expert.
fn check_bias(graph: &Graph, id: Option<TensorId>, name: &str, len: usize) -> Result<()> {
    let Some(id) = id else {
        return Ok(());
    };
    let desc = graph.desc(id);
    if desc.dtype != DType::F32 || desc.numel() != len {
        return Err(be(format!(
            "vulkan adapter: {name} must hold {len} f32 values, got {} {:?}",
            desc.numel(),
            desc.dtype
        )));
    }
    Ok(())
}

/// Refuses, when a one-device backend compiles `graph`, what its routes do not compute of the
/// fields. Resident experts compute them all; paged and expert-parallel ones none, and a dense
/// gated act no `SwigluOai`. A combination the CPU backend refuses is refused here too.
pub(super) fn check_moe_fields(be_: &VulkanBackend, graph: &Graph) -> Result<()> {
    let paged = be_
        .moe_pager()
        .lock()
        .expect("moe pager poisoned")
        .is_some();
    for (i, op) in graph.ops.iter().enumerate() {
        let at = |why: String| be(format!("vulkan adapter: op {i} ({}) {why}", op.kind()));
        match *op {
            Op::GatedAct {
                act, swiglu_clamp, ..
            }
            | Op::GatedActFused {
                act, swiglu_clamp, ..
            } => {
                check_swiglu_clamp(swiglu_clamp, act, &format!("op {i} ({})", op.kind()))?;
                check_situ_params(act, &format!("op {i} ({})", op.kind()))?;
                if matches!(act, Activation::Situ { .. }) && swiglu_clamp.is_some() {
                    return Err(at("has swiglu_clamp with Activation::Situ".into()));
                }
            }
            Op::MoeRoute {
                router_b, n_expert, ..
            } => check_bias(graph, router_b, "router_b", n_expert as usize)?,
            Op::MoeFfn {
                act,
                router_b,
                gate_exps_b,
                up_exps_b,
                down_exps_b,
                down_scale,
                weight_before,
                swiglu_clamp,
                ep_band,
                fused_gate_up,
                ungated,
                ne,
                n_expert,
                n_ff_exp,
                ..
            } => {
                check_situ_params(act, &format!("op {i} ({})", op.kind()))?;
                if ungated && matches!(act, Activation::Situ { .. }) {
                    return Err(at("Activation::Situ requires gated up projections".into()));
                }
                if ungated && fused_gate_up {
                    return Err(at("ungated is incompatible with fused_gate_up".into()));
                }
                if ungated && gate_exps_b.is_some() {
                    return Err(at("ungated Op::MoeFfn takes no gate_exps_b".into()));
                }
                if ungated && swiglu_clamp.is_some() {
                    return Err(at("swiglu_clamp applies to gated activations only".into()));
                }
                check_swiglu_clamp(swiglu_clamp, act, &format!("op {i} ({})", op.kind()))?;
                let Some(fields) = GatedFields::of(op) else {
                    continue;
                };
                let Some(what) = fields.first() else {
                    continue;
                };
                if paged {
                    let paged_unsupported = GatedFields {
                        act: fields.act.filter(|a| !matches!(a, Activation::Situ { .. })),
                        ..fields
                    };
                    if let Some(what) = paged_unsupported.first() {
                        return Err(at(format!(
                            "uses {what}, which the paged-expert route does not compute"
                        )));
                    }
                }
                if ep_band.is_some() {
                    return Err(at(format!(
                        "uses {what}, which the expert-parallel route does not compute"
                    )));
                }
                let gate_up_b = gate_exps_b.is_some() || up_exps_b.is_some();
                if gate_up_b && act != Activation::SwigluOai {
                    return Err(at(format!(
                        "has gate/up expert biases, which only Activation::SwigluOai's kernels \
                         add, with {act:?}"
                    )));
                }
                let expert_b = gate_up_b || down_exps_b.is_some();
                if weight_before
                    && (matches!(act, Activation::SwigluOai | Activation::Situ { .. }) || expert_b)
                {
                    return Err(at(format!("has weight_before with {what}")));
                }
                if swiglu_clamp.is_some()
                    && matches!(act, Activation::SwigluOai | Activation::Situ { .. })
                {
                    return Err(at(format!("has swiglu_clamp with {act:?}")));
                }
                if down_scale.is_some() && expert_b {
                    return Err(at("has down_scale with expert biases".into()));
                }
                let (ne, ne_x, nff) = (ne as usize, n_expert as usize, n_ff_exp as usize);
                check_bias(graph, router_b, "router_b", ne_x)?;
                check_bias(graph, gate_exps_b, "gate_exps_b", ne_x * nff)?;
                check_bias(graph, up_exps_b, "up_exps_b", ne_x * nff)?;
                check_bias(graph, down_exps_b, "down_exps_b", ne_x * ne)?;
            }
            _ => {}
        }
    }
    Ok(())
}
