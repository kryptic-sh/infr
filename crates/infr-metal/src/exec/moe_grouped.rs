//! MoE device-path routing, expert kernel selection, and expert-grouped GEMM eligibility. Free of
//! Metal types: `tests/policy.rs` includes this file by path, which is how a Linux run checks it.
//! It is not in `policy.rs` because the kernel-name test scans only `exec.rs` and `exec/*.rs`.

use infr_core::config::MetalCfg;
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorId};

/// Expert GEMV kernel metadata for one weight dtype on the Metal MoE device path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeExpertKern {
    /// Unweighted expert-batched GEMV kernel (`dst = W_e * x`).
    pub plain: &'static str,
    /// Optional routing-weighted down-projection GEMV (`dst = w_e * W_e * x`), used when no
    /// `down_exps_b`, `down_scale`, or `weight_before` is active.
    pub acc: Option<&'static str>,
    /// Output rows computed per simdgroup (2 for Q4_K/Q6_K mul_mv bodies, 1 for DEC16/float).
    pub rows_per_sg: usize,
    /// Required inner-dimension (`in_f`) multiple for the format's native block decoder.
    pub in_f_align: usize,
}

/// Expert GEMV kernels for an expert bank's dtype; `None` sends `Op::MoeFfn` to its host path.
pub fn moe_expert_kerns(dt: DType) -> Option<MoeExpertKern> {
    const fn k(
        plain: &'static str,
        acc: Option<&'static str>,
        rows_per_sg: usize,
        in_f_align: usize,
    ) -> MoeExpertKern {
        MoeExpertKern {
            plain,
            acc,
            rows_per_sg,
            in_f_align,
        }
    }
    Some(match dt {
        DType::Q4K => k("linear_q4k_moe", Some("linear_q4k_moe_acc"), 2, 256),
        DType::Q6K => k("linear_q6k_moe", Some("linear_q6k_moe_acc"), 2, 256),
        DType::Q8_0 => k("linear_q8_0_moe", None, 1, 32),
        DType::Q4_0 => k("linear_q4_0_moe", None, 1, 32),
        DType::Q4_1 => k("linear_q4_1_moe", None, 1, 32),
        DType::Q5_0 => k("linear_q5_0_moe", None, 1, 32),
        DType::Q5_1 => k("linear_q5_1_moe", None, 1, 32),
        DType::Q2K => k("linear_q2k_moe", None, 1, 256),
        DType::Q3K => k("linear_q3k_moe", None, 1, 256),
        DType::Q5K => k("linear_q5k_moe", None, 1, 256),
        DType::Mxfp4 => k("linear_mxfp4_moe", None, 1, 32),
        DType::Nvfp4 => k("linear_nvfp4_moe", None, 1, 64),
        DType::Iq4Nl => k("linear_iq4nl_moe", None, 1, 32),
        DType::Iq4Xs => k("linear_iq4xs_moe", None, 1, 256),
        DType::Iq2S => k("linear_iq2s_moe", None, 1, 256),
        DType::Iq3S => k("linear_iq3s_moe", None, 1, 256),
        DType::Q2_0 => k("linear_q2_0_moe", None, 1, 64),
        DType::Pq2_0 => k("linear_pq2_0_moe", None, 1, 128),
        DType::Tq2_0 => k("linear_tq2_0_moe", None, 1, 256),
        DType::Q1_0 => k("linear_q1_0_moe", None, 1, 128),
        DType::Pq1_0 => k("linear_pq1_0_moe", None, 1, 64),
        DType::Tq1_0 => k("linear_tq1_0_moe", None, 1, 256),
        DType::Ptq1_0 => k("linear_ptq1_0_moe", None, 1, 128),
        DType::F16 => k("linear_f16_moe", None, 1, 1),
        DType::Bf16 => k("linear_bf16_moe", None, 1, 1),
        _ => return None,
    })
}

/// Does the `Op::MoeFfn` arm take its fully on-device path for `op`? The arm and `replay_shape`
/// both ask, so a graph whose MoE falls back to the host, which a tape cannot record, is never
/// admitted for replay. Supports all native quantized/F16/BF16 expert dtypes in
/// [`moe_expert_kerns`], separate or fused gate/up banks, ungated experts, `weight_before`,
/// `down_scale`, router/expert biases, `router_ne != ne`, arbitrary `n_used <= n_expert`, and
/// non-256-multiple widths that satisfy each bank's block alignment. Only `in_scale.is_some()`,
/// `n_expert > 1024`, `n_expert_groups > 64`, `m.moe == false`, or dtypes without a device expert
/// kernel (such as `F32`) fall back to the host path.
pub fn moe_ffn_on_device(op: &Op, g: &Graph, m: &MetalCfg) -> bool {
    let Op::MoeFfn {
        gate_exps,
        up_exps,
        down_exps,
        in_scale,
        fused_gate_up,
        ungated,
        ne,
        n_expert,
        n_used,
        n_ff_exp,
        n_expert_groups,
        ..
    } = *op
    else {
        return false;
    };
    if !m.moe
        || in_scale.is_some()
        || n_expert == 0
        || n_expert > 1024
        || n_used == 0
        || n_expert_groups > 64
    {
        return false;
    }
    let (ne, nffx) = (ne as usize, n_ff_exp as usize);
    if ne == 0 || nffx == 0 {
        return false;
    }
    let bank_ok = |t: TensorId, in_f: usize| {
        moe_expert_kerns(g.desc(t).dtype).is_some_and(|k| in_f.is_multiple_of(k.in_f_align))
    };
    let down_ok = bank_ok(down_exps, nffx);
    let gu_ok = if ungated {
        bank_ok(up_exps, ne)
    } else if fused_gate_up {
        bank_ok(gate_exps, ne)
    } else {
        bank_ok(gate_exps, ne) && bank_ok(up_exps, ne)
    };
    down_ok && gu_ok
}

/// Threads per threadgroup the `*_cmm_id` kernels are written for. The encoder narrows a
/// threadgroup to its pipeline's limit, and in a narrower one they compute a wrong tile.
pub const CMM_ID_THREADS: usize = 128;

/// The route's `[gate, up, down]` kernels for the three expert banks' dtypes, each Q4_K or Q6_K.
/// The down one (`_w`) also applies the routing weight.
pub fn cmm_id_kernels(gate: DType, up: DType, down: DType) -> [&'static str; 3] {
    let kernel = |dt: DType, weighted: bool| match (dt, weighted) {
        (DType::Q4K, false) => "linear_q4k_cmm_id",
        (DType::Q4K, true) => "linear_q4k_cmm_id_w",
        (DType::Q6K, false) => "linear_q6k_cmm_id",
        _ => "linear_q6k_cmm_id_w",
    };
    [kernel(gate, false), kernel(up, false), kernel(down, true)]
}

/// Whether the route takes these shapes and every one of `kernels`. `limit` gives a pipeline's
/// threads-per-threadgroup limit, or `None` when it cannot be built; it is asked only for shapes
/// the route takes, so that no other op builds these pipelines.
pub fn takes_grouped(
    rows: usize,
    ne: usize,
    nffx: usize,
    n_expert: usize,
    kernels: [&'static str; 3],
    mut limit: impl FnMut(&'static str) -> Option<usize>,
) -> bool {
    rows >= 16
        && ne.is_multiple_of(64)
        && nffx.is_multiple_of(64)
        && n_expert <= 1024
        && kernels.iter().enumerate().all(|(i, &kernel)| {
            kernels[..i].contains(&kernel) || limit(kernel).is_some_and(|l| l >= CMM_ID_THREADS)
        })
}
