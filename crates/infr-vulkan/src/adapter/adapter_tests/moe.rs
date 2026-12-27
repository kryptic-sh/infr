//! The mixture-of-experts kernels over resident weights.

use super::quant_blocks::{
    deq_iq4_nl, deq_iq4_xs, deq_q2_k, deq_q3_k, deq_q4_0, deq_q4_1, deq_q4k, deq_q5_1, deq_q5k,
    deq_q8, iq4_nl, iq4_xs, q2_k, q3_k, q4_0, q4_1, q4k, q5_1, q5k, q8_0,
};
use super::*;

/// `small_m_int8_roles`: only `rows > 1` Q4_K roles run the int8 id-GEMV, while SiLU and GELU
/// (split or fused) fuse activation Q8 into `down_q8`.
#[test]
fn small_m_int8_roles_are_q4k_only_above_one_row() {
    use crate::adapter::lower::moe::small_m_int8_roles;
    use infr_core::DType;
    let on = nc_caps(true);
    let off = nc_caps(false);
    for (rows, fused, gdt, udt, ddt, experts) in [
        (1, false, DType::Q4K, DType::Q4K, DType::Q4K, true),
        (2, false, DType::Q4K, DType::Q4K, DType::Q4K, true),
        (2, true, DType::Q4K, DType::Q4K, DType::Q4K, true),
        (4, false, DType::Q8_0, DType::Q4K, DType::Q4K, true),
        (4, false, DType::Q4K, DType::Q4K, DType::Q8_0, true),
        (4, false, DType::Q4K, DType::Q4K, DType::Q4K, false),
    ] {
        let (gu, down) = small_m_int8_roles(rows, &on, experts, fused, gdt, udt, ddt);
        assert_eq!(
            gu,
            rows > 1 && experts && (gdt == DType::Q4K || (!fused && udt == DType::Q4K)),
            "gu rows={rows} fused={fused} gdt={gdt:?} udt={udt:?} experts={experts}"
        );
        assert_eq!(
            down,
            rows > 1 && experts && ddt == DType::Q4K,
            "down rows={rows} ddt={ddt:?} experts={experts}"
        );
        assert_eq!(
            small_m_int8_roles(rows, &off, experts, fused, gdt, udt, ddt),
            (false, false),
            "no int8 dot means no int8 small-m role"
        );
    }
    for act in [Activation::Silu, Activation::Gelu] {
        assert!(crate::adapter::lower::moe::fuses_act_q8(act, false, 8, 256));
        assert!(crate::adapter::lower::moe::fuses_act_q8(act, false, 8, 256));
    }
}

/// The batched MoE activation→Q8 fusion predicate: only the plain down quantizer (`down_hi`
/// false) with a 32-aligned FFN width fuses, and only for activations that have a `-DQ8` build
/// (SiLU or GELU, split or fused) — never Sigmoid, ReluSquared or an unaligned width.
#[test]
fn batched_moe_act_q8_fusion_requires_plain_down_and_a_q8_activation() {
    use crate::adapter::lower::moe::fuses_act_q8;
    // Split SiLU: fused only when plain down, 32-aligned nff, and `n_pairs * nff` fits u32.
    assert!(fuses_act_q8(Activation::Silu, false, 16, 256));
    assert!(!fuses_act_q8(Activation::Silu, true, 16, 256));
    assert!(!fuses_act_q8(Activation::Silu, false, 16, 48));
    assert!(!fuses_act_q8(Activation::Silu, false, 16, 0));
    // Fused gate_up: SiLU and GELU both have fused `-DQ8` builds; GELU split has one too now.
    assert!(fuses_act_q8(Activation::Silu, false, 16, 32));
    assert!(fuses_act_q8(Activation::Gelu, false, 16, 32));
    assert!(!fuses_act_q8(Activation::Gelu, true, 16, 32));
    assert!(fuses_act_q8(Activation::Gelu, false, 16, 256));
    assert!(!fuses_act_q8(Activation::Gelu, true, 16, 256));
    // No `-DQ8` build for the other activations.
    assert!(!fuses_act_q8(Activation::Sigmoid, false, 16, 256));
    assert!(!fuses_act_q8(Activation::ReluSquared, false, 16, 256));
    // `n_pairs * nff` overflowing `usize` or `u32` is rejected: the fused kernel's push
    // constant is a u32.
    assert!(!fuses_act_q8(Activation::Silu, false, usize::MAX, 32));
    assert!(!fuses_act_q8(
        Activation::Silu,
        false,
        (u32::MAX as usize / 32) + 1,
        32
    ));
}

/// The batched MoE arms fuse the activation's Q8 quantization (`silu_mul_q8` /
/// `silu_mul_fused_q8` / `gelu_mul_fused_q8`) whenever the down-projection takes plain Q8. Run
/// each activation shape twice on the same tree — `quant_q8.experts_hi` on takes the two-step
/// `ae` + `quant_q8_hi` path (Q4_K down has an outlier build), off the fused path — with
/// gate/up rows within an expert all the same vector so every 32-element activation block is
/// constant and no block splits (the plain and outlier quantizers then write identical
/// `qa`/`dact`/`sact` bits). Require bit-identical output, and that the fused kernel is built
/// only on the fused backend while `quant_q8_hi` is built only on the reference backend.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_act_q8_matches_outlier_reference_bit_for_bit() {
    let backend = |hi: bool| {
        let mut cfg = crate::test_config();
        cfg.kernels
            .vulkan
            .tune
            .entries
            .push(infr_core::config::TuneEntry {
                key: "quant_q8.experts_hi".into(),
                value: hi.to_string(),
                level: infr_core::config::TuneLevel::Cli,
            });
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    };
    let Some(be_on) = backend(true) else {
        return; // no GPU — self-skip
    };
    if !be_on.caps().i8_dot {
        eprintln!(
            "moe_ffn_batched_fused_act_q8_matches_outlier_reference_bit_for_bit: no int8 dot \
             here — skipped"
        );
        return;
    }
    let be_off = backend(false).expect("the GPU found above");
    let (ne, n_expert, n_used, nff, rows) = (256usize, 4usize, 2usize, 256usize, 16usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    // Distinct per-expert router rows so top-k selection is unambiguous.
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // A stacked [n_expert, n_rows, ne] bank whose rows within an expert are identical: the
    // activation output is then constant over each 32-element block and cannot trip the
    // outlier split (`amax > 16 * next`).
    let uniform_bank = |n_rows: usize, seed: f32| -> Vec<f32> {
        let mut bank = Vec::with_capacity(n_expert * n_rows * ne);
        for e in 0..n_expert {
            let row: Vec<f32> = (0..ne)
                .map(|k| f(k + e * ne, seed) * 0.3 + 0.02 * (e as f32 + 1.0))
                .collect();
            for _ in 0..n_rows {
                bank.extend_from_slice(&row);
            }
        }
        bank
    };
    let split_gate = uniform_bank(nff, 0.017);
    let split_up = uniform_bank(nff, 0.023);
    let mut fused_gu = Vec::with_capacity(n_expert * 2 * nff * ne);
    for e in 0..n_expert {
        fused_gu.extend_from_slice(&split_gate[e * nff * ne..(e + 1) * nff * ne]);
        fused_gu.extend_from_slice(&split_up[e * nff * ne..(e + 1) * nff * ne]);
    }
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, split_gq, split_uq, fused_guq, dq) = (
        q8_0(&router),
        q8_0(&split_gate),
        q8_0(&split_up),
        q8_0(&fused_gu),
        q4k(&down),
    );
    let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) * 0.1 + 0.05).collect();
    let clamp = Some(1.5f32);

    let run =
        |be_: &VulkanBackend, fused: bool, act: Activation| -> (Vec<u32>, Vec<&'static str>) {
            let mut g = Graph::new();
            let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
            let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
            let gu_width = if fused { 2 * nff } else { nff };
            let gi = g.weight(TensorDesc::new(vec![n_expert, gu_width, ne], DType::Q8_0));
            let ui = if fused {
                gi
            } else {
                g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0))
            };
            let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
            let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
            g.push(Op::MoeFfn {
                x: xi,
                router_x: xi,
                router: ri,
                gate_exps: gi,
                up_exps: ui,
                down_exps: di,
                down_scale: None,
                fused_gate_up: fused,
                dst: yi,
                ne: ne as u32,
                n_expert: n_expert as u32,
                n_used: n_used as u32,
                n_ff_exp: nff as u32,
                scale: 1.0,
                act,
                gating: infr_core::graph::MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                ep_band: None,
                exp_probs_b: None,
                router_b: None,
                gate_exps_b: None,
                up_exps_b: None,
                down_exps_b: None,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                swiglu_clamp: clamp,
                expert_ids: None,
            });
            let mk = |bytes: &[u8], usage| {
                let b = be_.alloc(bytes.len(), usage).unwrap();
                be_.upload(b.as_ref(), bytes).unwrap();
                b
            };
            let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
            let rb = mk(&rq, BufferUsage::Weights);
            let gb = mk(
                if fused { &fused_guq } else { &split_gq },
                BufferUsage::Weights,
            );
            let db = mk(&dq, BufferUsage::Weights);
            let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
            let plan = be_.compile(&g).unwrap();
            let mut bind = Bindings::new();
            bind.bind(xi, xb.as_ref());
            bind.bind(ri, rb.as_ref());
            bind.bind(gi, gb.as_ref());
            let ub = if fused {
                None
            } else {
                Some(mk(&split_uq, BufferUsage::Weights))
            };
            if let Some(ub) = &ub {
                bind.bind(ui, ub.as_ref());
            }
            bind.bind(di, db.as_ref());
            bind.bind(yi, yb.as_ref());
            be_.execute(plan.as_ref(), &bind).unwrap();
            let mut got = vec![0f32; rows * ne];
            be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            assert!(got.iter().all(|v| v.is_finite()));
            assert!(got.iter().any(|&v| v != 0.0));
            (
                got.iter().map(|v| v.to_bits()).collect(),
                be_.built_kernel_names(),
            )
        };

    for (act, fused, expect) in [
        (Activation::Silu, false, "silu_mul_q8"),
        (Activation::Silu, true, "silu_mul_fused_q8"),
        (Activation::Gelu, true, "gelu_mul_fused_q8"),
    ] {
        let (on_bits, k_on) = run(&be_on, fused, act);
        let (off_bits, k_off) = run(&be_off, fused, act);
        assert!(
            k_off.contains(&expect),
            "{expect}: fused path (hi off) did not build {expect}: {k_off:?}"
        );
        assert!(
            !k_off
                .iter()
                .any(|k| *k == "quant_q8" || *k == "quant_q8_hi"),
            "{expect}: fused path still built a separate down quantizer: {k_off:?}"
        );
        assert!(
            k_on.contains(&"quant_q8_hi"),
            "{expect}: two-step reference (hi on) did not build quant_q8_hi: {k_on:?}"
        );
        assert!(
            !k_on.contains(&expect),
            "{expect}: two-step reference built the fused kernel: {k_on:?}"
        );
        assert_eq!(
            off_bits, on_bits,
            "{expect}: fused activation+Q8 output bits differ from the two-step quantize reference"
        );
    }
}

/// The paged batched arm (`paged_batched_ffn`) fuses the activation's Q8 output quantization the
/// same way: with a plain down bank and split SiLU, it builds `silu_mul_q8` and not `silu_mul`,
/// and skips the separate `quant_q8` over `ae` (the gate/up input still runs `quant_q8_gather`).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn paged_batched_ffn_fuses_act_q8() {
    use crate::pager::{
        ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role, buffer_identity,
    };
    use std::sync::Arc;

    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    if !be_.caps().i8_dot {
        eprintln!("paged_batched_ffn_fuses_act_q8: no int8 dot here — skipped");
        return;
    }
    let (ne, n_expert, n_used, nff, rows) = (256usize, 4usize, 2usize, 256usize, 16usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));
    let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) * 0.1 + 0.05).collect();

    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
    let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
    let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x: xi,
        router_x: xi,
        router: ri,
        gate_exps: gi,
        up_exps: ui,
        down_exps: di,
        down_scale: None,
        fused_gate_up: false,
        dst: yi,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let plan = be_.compile(&g).unwrap();

    let spec = |role: Role, bytes: usize| MoePoolSpec {
        role,
        slot_bytes: bytes / n_expert,
        n_slots: n_expert,
        host: None,
    };
    be_.init_moe_pager(MoePagerLayout {
        n_blocks: n_expert,
        pools: vec![
            spec(Role::Gate, gq.len()),
            spec(Role::Up, uq.len()),
            spec(Role::Down, dq.len()),
        ],
        ring_bytes: 0,
    })
    .unwrap();
    let mut binds: Vec<(TensorId, Box<dyn Buffer>)> = Vec::with_capacity(3);
    for (role, tid, bank) in [
        (Role::Gate, gi, gq.as_slice()),
        (Role::Up, ui, uq.as_slice()),
        (Role::Down, di, dq.as_slice()),
    ] {
        let placeholder = be_.alloc_uninit(4, BufferUsage::Weights).unwrap();
        be_.register_paged_expert(
            role,
            buffer_identity(placeholder.as_ref()),
            ExpertSource {
                bytes: ExpertBytes::Mmap(Arc::new(bank.to_vec())),
                stride_bytes: bank.len() / n_expert,
                layer_base: 0,
            },
            n_expert,
        )
        .unwrap();
        binds.push((tid, placeholder));
    }
    let mk = |bytes: &[u8], usage| {
        let b = be_.alloc(bytes.len(), usage).unwrap();
        be_.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
    let rb = mk(&rq, BufferUsage::Weights);
    let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(ri, rb.as_ref());
    for (tid, placeholder) in &binds {
        bind.bind(*tid, placeholder.as_ref());
    }
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; rows * ne];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    assert!(got.iter().all(|v| v.is_finite()));
    assert!(got.iter().any(|&v| v != 0.0));

    let built = be_.built_kernel_names();
    assert!(
        built.contains(&"silu_mul_q8"),
        "paged batched MoE did not build silu_mul_q8: {built:?}"
    );
    assert!(
        !built.contains(&"silu_mul"),
        "fused paged batched MoE still built silu_mul: {built:?}"
    );
    assert!(
        !built
            .iter()
            .any(|k| *k == "quant_q8" || *k == "quant_q8_hi"),
        "fused paged batched MoE still built the separate down quantizer: {built:?}"
    );
    assert!(
        built.contains(&"quant_q8_gather"),
        "paged batched MoE did not build quant_q8_gather: {built:?}"
    );
}

/// The drift guard the SSOT lists promise (`infr_core::tensor::MOE_MMQ_DTYPES`'s doc): every
/// dtype claimed by the batched-mmq family must ALSO have the small-m id-GEMV kernels its
/// per-token/decode fallback needs (a format on the fast path but not the slow one would
/// panic at decode time), the paged set must have its paged twins AND mirror the mmq set in
/// full (the pager is the sole MoE offload mechanism — an mmq dtype missing a paged build
/// would silently fall back to the far slower id-GEMV prefill segment when paged), and the
/// subset/sact relations must hold. Pure name-table checks — the per-format GPU parity tests
/// in this module exercise the actual `matmul_mmq_experts(_paged)` dispatch arms (whose `_ =>
/// unreachable!` is the runtime backstop for a listed-but-unwired format).
#[test]
fn moe_mmq_drift_test() {
    use infr_core::tensor::{MOE_MMQ_DTYPES, MOE_MMQ_PAGED_DTYPES, MOE_MMQ_SACT_DTYPES};
    for &dt in MOE_MMQ_DTYPES {
        assert!(
            crate::linear::native_id_kernel_name(dt).is_some(),
            "{dt:?} is mmq-covered but has no small-m id-GEMV kernel (decode fallback)"
        );
        assert!(
            crate::linear::native_idm_kernel_name(dt).is_some(),
            "{dt:?} is mmq-covered but has no multi-slot idm-GEMV kernel (decode fallback)"
        );
        assert!(
            infr_core::tensor::moe_paged_mmq_ok(dt),
            "{dt:?} is mmq-covered but has no paged (_xpg) batched build — paged prefill \
             would silently degrade to the id-GEMV segment"
        );
    }
    for &dt in MOE_MMQ_PAGED_DTYPES {
        assert!(
            infr_core::tensor::moe_mmq_ok(dt),
            "{dt:?} is paged-mmq but not in MOE_MMQ_DTYPES (subset violated)"
        );
        assert!(
            crate::linear::native_id_paged_kernel_name(dt).is_some()
                && crate::linear::native_idm_paged_kernel_name(dt).is_some(),
            "{dt:?} is paged-mmq but lacks a paged id/idm-GEMV kernel (paged decode fallback)"
        );
    }
    for &dt in MOE_MMQ_SACT_DTYPES {
        assert!(
            infr_core::tensor::moe_mmq_ok(dt),
            "{dt:?} is sact-classified but not in MOE_MMQ_DTYPES (subset violated)"
        );
    }
}

/// The precision report of a backend that ran one `MoeFfn` (op 0) in `phase`: nothing untagged,
/// inconsistent or conflicting, and each of the op's parts (the router, the experts' gate and
/// up, their down) declared a precision. Returns the op's `(part, precision, kernel)` list.
fn moe_precision(
    be_: &VulkanBackend,
    phase: infr_core::precision::Phase,
) -> Vec<(Part, infr_core::precision::Precision, &'static str)> {
    let r = be_.precision();
    let p = r.phase(phase);
    assert!(p.untagged.is_empty(), "untagged: {p}");
    assert!(p.inconsistent.is_empty(), "inconsistent: {p}");
    assert!(p.conflicts.is_empty(), "conflicting: {p}");
    let op = p
        .ops
        .iter()
        .find_map(|(&(_, index), op)| (index == 0).then_some(op))
        .unwrap_or_else(|| panic!("no op 0: {p}"));
    for part in [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown] {
        assert!(
            op.math.iter().any(|&(q, ..)| q == part),
            "{part:?} declared no precision: {:?}",
            op.math
        );
    }
    op.math.clone()
}

/// A one-op `MoeFfn` graph (Q8_0 router + stacked experts, split gate/up, unscaled — qwen3moe's
/// exact shape) through the seam must match a host reference that mirrors the CPU `Op::MoeFfn`
/// interpreter on the SAME q8-rounded weights: router softmax → top-`n_used` → per-expert
/// SwiGLU → weighted (×scale) accumulate. Runs rows=1 (decode) and rows=4 (a small prefill
/// chunk, e.g. `pp4`) — both ≤ `moe_small_m_threshold()`, so `gate`/`up` being Q8_0 (not
/// Q4_K) doesn't matter here: this exercises only the small-m fast path either way, covering
/// `linear_native_id_multi`'s multi-row widening and (unlike
/// `moe_ffn_batched_fused_scaled_matches_host`, which only exercises the SCALED accumulate at
/// multi-row) the plain `moe_accumulate`'s `rows` generalization. Q8_0 gate/up IS also
/// eligible for the BATCHED path above threshold since the `matmul_mmq_experts` dtype
/// widening — see `moe_ffn_batched_split_q5k_gate_up_matches_host` for that coverage. The
/// precision report files the router and the expert GEMVs under their parts, consistently
/// ([`moe_precision`]).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    be_.record_precision();
    be_.op_phase(infr_core::precision::Phase::Decode);
    // ne/nff = 32 is the native-block K floor, not an arbitrary small number: the expert
    // id-GEMV decodes whole 32-element sub-blocks (`nsub = in_f/32`), and the recorder's
    // `Recorder::native_k_fits` refuses anything below or off that grid. See
    // `id_gemv_multi_rejects_sub_block_in_f` (infr-vulkan tests) for what the unguarded
    // dispatch used to return instead.
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 2usize, 32usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5; // deterministic weight/act filler
    // Distinct per-expert router rows so top-k selection is unambiguous.
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));
    // Host reference uses the dequantized (q8-rounded) weights — same values the GPU reads.
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q8(&gq), deq_q8(&uq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());

    for &rows in &[1usize, 4usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            // router logits → softmax over all experts
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], xr);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], xr);
                        silu(g) * u
                    })
                    .collect();
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actv);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 3e-3,
                "moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
        // Every execute lowers the MoeFfn again, binding a placeholder in the absent
        // `exp_probs_b` slot. The weight arena never rewinds, so a placeholder taken from it
        // would grow it on every pass.
        let arena_bytes = || -> u64 {
            be_.bda_weight_arena
                .lock()
                .unwrap()
                .as_ref()
                .map_or(0, |a| a.blocks.iter().map(|b| b.cursor).sum())
        };
        let before = arena_bytes();
        for _ in 0..3 {
            be_.execute(plan.as_ref(), &bind).unwrap();
        }
        assert_eq!(
            arena_bytes(),
            before,
            "re-executing a MoeFfn plan grew the weight arena (rows={rows})"
        );
    }
    moe_precision(&be_, infr_core::precision::Phase::Decode);
}

/// diffusion-gemma's `MoeFfn` shape: a SEPARATE `router_x` (not `x`), a FUSED `gate_up_exps`
/// tensor (gate rows first, up rows second per expert), and a per-expert `down_scale`. Same
/// host-reference-vs-seam structure as `moe_ffn_graph_matches_host`, extended for the three
/// new fields (see `docs/models/diffusion-gemma.md` and the `Op::MoeFfn` doc comment).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_fused_scaled_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 2usize, 32usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5; // deterministic weight/act filler
    let x: Vec<f32> = (0..ne).map(|i| f(i, 0.11) + 0.05).collect();
    // A DIFFERENT router input row — if the seam mistakenly routed on `x`, the top-k pick
    // (and hence the whole output) would diverge from this host reference.
    let rx: Vec<f32> = (0..ne).map(|i| f(i, 0.19) - 0.03).collect();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // Fused gate|up: per-expert [2*nff, ne], gate rows first, up rows second.
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q8_0(&gate_up), q8_0(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q8(&guq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());
    // router logits over rx (NOT x) → softmax over all experts
    let logits: Vec<f32> = (0..n_expert)
        .map(|e| dot(&rd[e * ne..(e + 1) * ne], &rx))
        .collect();
    let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
    let psum: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= psum);
    let mut idx: Vec<usize> = (0..n_expert).collect();
    idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
    idx.truncate(n_used);
    let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
    let mut want = vec![0f32; ne];
    for &e in &idx {
        let gus = e * 2 * nff * ne;
        let ds = e * ne * nff;
        let actv: Vec<f32> = (0..nff)
            .map(|j| {
                let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &x);
                let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &x);
                silu(g) * u
            })
            .collect();
        let w_e = probs[e] / wsum * scale * down_scale[e];
        for (i, wi) in want.iter_mut().enumerate() {
            *wi += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actv);
        }
    }
    // graph
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
    let rxi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
    let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
    let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q8_0));
    let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
    let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
    let yi = g.output(TensorDesc::new(vec![1, ne], DType::F32));
    g.push(Op::MoeFfn {
        x: xi,
        router_x: rxi,
        router: ri,
        gate_exps: gui,
        up_exps: gui, // fused: same handle, never read
        down_exps: di,
        down_scale: Some(dsi),
        fused_gate_up: true,
        dst: yi,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale,
        act: Activation::Silu,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let mk = |bytes: &[u8], usage| {
        let b = be_.alloc(bytes.len(), usage).unwrap();
        be_.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
    let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
    let rb = mk(&rq, BufferUsage::Weights);
    let gub = mk(&guq, BufferUsage::Weights);
    let db = mk(&dq, BufferUsage::Weights);
    let dsb = mk(bytemuck::cast_slice(&down_scale), BufferUsage::Weights);
    let yb = be_.alloc(ne * 4, BufferUsage::Activations).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(rxi, rxb.as_ref());
    bind.bind(ri, rb.as_ref());
    bind.bind(gui, gub.as_ref());
    bind.bind(di, db.as_ref());
    bind.bind(dsi, dsb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; ne];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..ne {
        assert!(
            (got[i] - want[i]).abs() < 3e-3,
            "moe_ffn (fused+scaled) mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// llama4's exact routing shape on the SMALL-m path: sigmoid gating, NO top-k renorm, top-1
/// (n_used=1), and weight-before-FFN (the routing weight scales the expert INPUT — folded into
/// the `silu_mul*_weight_before` activation dispatch, with no separate `moe_weight_scale`
/// dispatch; see its doc). Host reference mirrors the CPU `Op::MoeFfn` interpreter's llama4 arm
/// bit-for-bit (sigmoid prob, no renorm, weight applied to gate/up pre-activation, not
/// re-applied at the output). Runs rows=1 (decode) and rows=4 (small prefill chunk) — both
/// ≤ `moe_small_m_threshold()`, so this exercises ONLY the small-m fast path; the batched-path
/// counterpart is `moe_ffn_llama4_batched_matches_host`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_llama4_small_m_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 1usize, 32usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q8(&gq), deq_q8(&uq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let sigmoid = |z: f32| 1.0 / (1.0 + (-z).exp());
    let silu = |z: f32| z / (1.0 + (-z).exp());

    for &rows in &[1usize, 4usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            // top-1 by raw logit — sigmoid is monotone, so this matches top-1-by-sigmoid-prob.
            let e = (0..n_expert)
                .max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap())
                .unwrap();
            let w = sigmoid(logits[e]) * scale; // no renorm: raw prob × scale
            let gs = e * nff * ne;
            let ds = e * ne * nff;
            let actv: Vec<f32> = (0..nff)
                .map(|j| {
                    let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], xr);
                    let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], xr);
                    // weight-before: w scales gate/up BEFORE the activation.
                    silu(w * g) * (w * u)
                })
                .collect();
            for i in 0..ne {
                want[t * ne + i] = dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actv);
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Sigmoid,
            norm_w: false,
            weight_before: true,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let built = be_.built_kernel_names();
        assert!(
            !built.contains(&"moe_weight_scale"),
            "llama4 small-m MoE still dispatched moe_weight_scale: {built:?}"
        );
        assert!(
            built.contains(&"silu_mul_weight_before"),
            "llama4 small-m MoE did not fold weight_before into silu_mul_weight_before: {built:?}"
        );
        assert!(
            !built
                .iter()
                .any(|k| *k == "silu_mul" || *k == "silu_mul_q8"),
            "llama4 small-m MoE still built the unweighted SiLU activation: {built:?}"
        );
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 3e-3,
                "llama4 small-m moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Small-batch `Op::MoeFfn` over resident Q4_K expert banks (`rows = 2, 4, 8`, split and fused
/// gate/up, Q4_K down) takes the int8 `dp4a` multi-row id-GEMV (`native_mmv_id_multi`) when
/// `caps.i8_dot && moe.int8_experts`, quantizing `x` once for gate/up and fusing each slot's
/// activation Q8 output into the down quantizer buffers (`silu_mul_q8` / `silu_mul_fused_q8`);
/// decode (`rows == 1`) and the paged small-batch arm stay on the f32 id-GEMV. The host
/// reference applies the same int8 activation rounding (`q8_0`/`deq_q8`) to the dequantized Q4_K
/// weights.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_small_m_q4k_int8_id_gemv_matches_host() {
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(&a, &b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q4k(&gate), q4k(&up), q4k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q4k(&dq));
    // Fused gate|up bank: per-expert [2*nff, ne], gate rows first, up rows second.
    let mut fused_w = vec![0f32; n_expert * 2 * nff * ne];
    for e in 0..n_expert {
        let gs = e * nff * ne;
        let fs = e * 2 * nff * ne;
        fused_w[fs..fs + nff * ne].copy_from_slice(&gate[gs..gs + nff * ne]);
        fused_w[fs + nff * ne..fs + 2 * nff * ne].copy_from_slice(&up[gs..gs + nff * ne]);
    }
    let guq = q4k(&fused_w);
    let gud = deq_q4k(&guq);

    for fused in [false, true] {
        for rows in [2usize, 4, 8] {
            let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(
                std::sync::Arc::new(crate::test_config()),
            )) else {
                return; // no GPU — self-skip
            };
            if !be_.caps().i8_dot {
                eprintln!(
                    "moe_ffn_small_m_q4k_int8_id_gemv_matches_host: no int8 dot here — skipped"
                );
                return;
            }
            let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) * 0.2 + 0.01).collect();
            let mut want = vec![0f32; rows * ne];
            for t in 0..rows {
                let xr = &x[t * ne..(t + 1) * ne];
                let logits: Vec<f32> = (0..n_expert)
                    .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                    .collect();
                let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
                let psum: f32 = probs.iter().sum();
                probs.iter_mut().for_each(|p| *p /= psum);
                let mut idx: Vec<usize> = (0..n_expert).collect();
                idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
                idx.truncate(n_used);
                let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
                let xq = deq_q8(&q8_0(xr));
                for &e in &idx {
                    let gs = e * 2 * nff * ne;
                    let gss = e * nff * ne;
                    let ds = e * ne * nff;
                    let actv: Vec<f32> = (0..nff)
                        .map(|j| {
                            let (g, u) = if fused {
                                (
                                    dot(&gud[gs + j * ne..gs + (j + 1) * ne], &xq),
                                    dot(&gud[gs + (nff + j) * ne..gs + (nff + j + 1) * ne], &xq),
                                )
                            } else {
                                (
                                    dot(&gd[gss + j * ne..gss + (j + 1) * ne], &xq),
                                    dot(&ud[gss + j * ne..gss + (j + 1) * ne], &xq),
                                )
                            };
                            silu(g) * u
                        })
                        .collect();
                    let actvq = deq_q8(&q8_0(&actv));
                    let w_e = probs[e] / wsum * scale;
                    for i in 0..ne {
                        want[t * ne + i] +=
                            w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                    }
                }
            }

            let mut g = Graph::new();
            let xi = g.input(TensorDesc::new(vec![rows * ne], DType::F32));
            let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
            let (gi, ui) = if fused {
                let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q4K));
                (gui, gui)
            } else {
                (
                    g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K)),
                    g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K)),
                )
            };
            let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
            let yi = g.output(TensorDesc::new(vec![rows * ne], DType::F32));
            g.push(Op::MoeFfn {
                x: xi,
                router_x: xi,
                router: ri,
                gate_exps: gi,
                up_exps: ui,
                down_exps: di,
                down_scale: None,
                fused_gate_up: fused,
                dst: yi,
                ne: ne as u32,
                n_expert: n_expert as u32,
                n_used: n_used as u32,
                n_ff_exp: nff as u32,
                scale,
                act: Activation::Silu,
                gating: infr_core::graph::MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                ep_band: None,
                exp_probs_b: None,
                router_b: None,
                gate_exps_b: None,
                up_exps_b: None,
                down_exps_b: None,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                swiglu_clamp: None,
                expert_ids: None,
            });
            let mk = |bytes: &[u8], usage| {
                let b = be_.alloc(bytes.len(), usage).unwrap();
                be_.upload(b.as_ref(), bytes).unwrap();
                b
            };
            let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
            let rb = mk(&rq, BufferUsage::Weights);
            let gb = mk(if fused { &guq } else { &gq }, BufferUsage::Weights);
            let ub = (!fused).then(|| mk(&uq, BufferUsage::Weights));
            let db = mk(&dq, BufferUsage::Weights);
            let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
            let plan = be_.compile(&g).unwrap();
            let mut bind = Bindings::new();
            bind.bind(xi, xb.as_ref());
            bind.bind(ri, rb.as_ref());
            bind.bind(gi, gb.as_ref());
            if let Some(ub) = &ub {
                bind.bind(ui, ub.as_ref());
            }
            bind.bind(di, db.as_ref());
            bind.bind(yi, yb.as_ref());
            be_.execute(plan.as_ref(), &bind).unwrap();
            let built = be_.built_kernel_names();
            assert!(
                built.iter().any(|k| k.starts_with("native_mmv_idm_q4k")),
                "fused={fused} rows={rows}: the small-m Q4_K MoE did not build \
                 native_mmv_idm_q4k: {built:?}"
            );
            assert!(
                !built.iter().any(|k| k.starts_with("native_idm_")),
                "fused={fused} rows={rows}: the small-m Q4_K MoE built the f32 \
                 native_idm_ id-GEMV instead of native_mmv_idm_q4k: {built:?}"
            );
            let fused_act = if fused {
                "silu_mul_fused_q8"
            } else {
                "silu_mul_q8"
            };
            assert!(
                built.contains(&fused_act),
                "fused={fused} rows={rows}: the small-m Q4_K MoE did not fuse the activation's \
                 Q8 output into {fused_act}: {built:?}"
            );
            assert!(
                !built.contains(&"silu_mul") && !built.contains(&"silu_mul_fused"),
                "fused={fused} rows={rows}: the small-m Q4_K MoE still built the f32 activation: \
                 {built:?}"
            );
            let mut got = vec![0f32; rows * ne];
            be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            assert!(
                want.iter().any(|v| v.abs() > 1e-3),
                "fused={fused} rows={rows}: reference is ~zero"
            );
            for i in 0..rows * ne {
                assert!(
                    (got[i] - want[i]).abs() < 3e-2,
                    "small-m Q4_K int8 moe_ffn mismatch fused={fused} rows={rows} at {i}: \
                     got {} want {}",
                    got[i],
                    want[i]
                );
            }
        }
    }
}

/// llama4's exact routing shape on the BATCHED path (large `rows`, id-native mmq experts):
/// sigmoid gating, no renorm, top-1, weight-before-FFN. Twin of
/// `moe_ffn_llama4_small_m_matches_host` — same math, but exercises the packed
/// bucket-scatter → `silu_mul*_weight_before` (post-GEMM, pre-activation, folded into the
/// activation with no separate `moe_weight_scale` dispatch) →
/// `moe_scatter_reduce(prescaled)` sequence the batched path uses instead of the small-m
/// path's per-slot GEMV + `moe_accumulate(prescaled)`. No shipped llama4 GGUF reaches this
/// path today (Scout's Q2_K expert banks have no dp4a-mmq kernel — see the `llama4` arch
/// note), but a future non-codebook-quant llama4 checkpoint would.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_llama4_batched_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 1usize, 256usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let sigmoid = |z: f32| 1.0 / (1.0 + (-z).exp());
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // 0.3x amplitude — see `moe_ffn_batched_split_q5k_down_matches_host`'s rationale (256-term
    // dots need damping to stay in the int8-activation-quant's well-conditioned range).
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q4k(&gate), q4k(&up), q8_0(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q8(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let e = (0..n_expert)
                .max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap())
                .unwrap();
            let w = sigmoid(logits[e]) * scale;
            let gs = e * nff * ne;
            let ds = e * ne * nff;
            // The batched path reads int8-quantized activations (quant_q8_gather for gate/up,
            // quant_q8 for the down input) — round-trip both so the reference matches.
            let xrq = deq_q8(&q8_0(xr));
            let actv: Vec<f32> = (0..nff)
                .map(|j| {
                    let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                    let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                    silu(w * g) * (w * u)
                })
                .collect();
            let actvq = deq_q8(&q8_0(&actv));
            for i in 0..ne {
                want[t * ne + i] = dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Sigmoid,
            norm_w: false,
            weight_before: true,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let built = be_.built_kernel_names();
        assert!(
            !built.contains(&"moe_weight_scale"),
            "llama4 batched MoE still dispatched moe_weight_scale: {built:?}"
        );
        assert!(
            built
                .iter()
                .any(|k| k.starts_with("silu_mul") && k.ends_with("_weight_before")),
            "llama4 batched MoE did not fold weight_before into a silu_mul*_weight_before build: \
             {built:?}"
        );
        assert!(
            !built.iter().any(|k| matches!(
                *k,
                "silu_mul" | "silu_mul_q8" | "silu_mul_fused" | "silu_mul_fused_q8"
            )),
            "llama4 batched MoE still built an unweighted SiLU activation: {built:?}"
        );
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "llama4 batched moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// The `rows>moe_small_m_threshold()` (batched, GPU-resident routing) twin of
/// `moe_ffn_fused_scaled_matches_host`: diffusion-gemma's ACTUAL production dtypes (fused Q4_K
/// gate_up, not Q8_0 — exercises `matmul_mmq_experts`'s Q4_K path with `gu_width = 2*nff`) +
/// Q8_0 down (exercises the new `native_gemm_mmq_q8_0_xp` kernel) + per-expert `down_scale`
/// (exercises the `moe_bucket_scatter_scaled` dscale-into-bucket_wts path) + a separate
/// `router_x` (exercises the batched routing prologue reading `router_x`, not `x`) + GELU
/// (gemma's activation, not qwen3moe's SiLU). `ne=256` is the minimum Q4_K superblock width
/// (256-element blocks); the real model's ne=2816=11×256. Runs rows=5 (below the small-m
/// threshold — exercises the id-indexed GEMV fast path's multi-row widening, `Op::MoeFfn`'s
/// OTHER new-code branch introduced alongside it), rows=9 (above threshold, a ragged non-
/// 64-aligned row count — exercises the batched GEMM's row-tile overread/clip path, the
/// scenario rows=5 used to cover before the small-m threshold existed), and rows=256
/// (diffusion-gemma's canvas width). The host reference's int8-activation rounding models the
/// BATCHED path's `quant_q8`/`quant_q8_gather` step exactly (rows=9, rows=256); for rows=5 the
/// small-m path skips that quantization (reads `x`/`actv` at full f32 precision via
/// `linear_native_id_multi`), so the reference only bounds the small-m result from above (its
/// error is quantization noise being ADDED to the reference, not present in `got`) — still
/// covered by the shared tolerance below, which was sized for the two-quantization-layer case.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_scaled_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 32usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let gelu = |z: f32| 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044715 * z * z * z)).tanh());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // Fused gate|up: per-expert [2*nff, ne], gate rows first, up rows second.
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q4k(&gate_up), q8_0(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q4k(&guq), deq_q8(&dq));
    let dsb_bytes = bytemuck::cast_slice(&down_scale).to_vec();

    for &rows in &[5usize, 9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        // A DIFFERENT router input row — if the seam mistakenly routed on `x`, the top-k pick
        // (and hence the whole output) would diverge from this host reference.
        let rx: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.19) - 0.03).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let rxr = &rx[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], rxr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            // The batched path's expert GEMMs read int8-quantized activations (`quant_q8`/
            // `quant_q8_gather`, symmetric per-32-block — SAME scheme as the `q8_0` weight
            // helper above), NOT full-precision `x` — unlike the per-token path's
            // `linear_native_id_multi` GEMV, which dequants weights against f32 x directly.
            // Round-trip `xr` (gate/up input) and `actv` (down input) through it so the host
            // reference matches what the GPU shader actually reads.
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gus = e * 2 * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &xrq);
                        let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &xrq);
                        gelu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale * down_scale[e];
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let rxi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: rxi,
            router: ri,
            gate_exps: gui,
            up_exps: gui, // fused: same handle, never read
            down_exps: di,
            down_scale: Some(dsi),
            fused_gate_up: true,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Gelu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gub = mk(&guq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let dsb = mk(&dsb_bytes, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(rxi, rxb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(dsi, dsb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        // Tolerance is looser than the single-quantization-layer precedent tests' 3e-3: this
        // path stacks TWO lossy layers the per-token tests never exercise — Q4_K (4-bit, ~10x
        // coarser than Q8_0) gate/up weights AND int8-quantized activations (`quant_q8`/
        // `quant_q8_gather`) on ne=256 (8x the precedent tests' ne=32) — verified in isolation
        // (`matmul_mmq_experts` alone, skewed non-64-aligned expert counts) at ~0.008 max
        // absolute error on comparable data; this loop's ~0.01-0.02 (measured empirically)
        // compounds that through GELU + a second (down) quantization. 2e-2 stays two orders of
        // magnitude below a wrong-dtype/stride/scale/routing bug (which corrupts a whole
        // expert's O(1) contribution, not a couple percent of it).
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched fused-scaled moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Batched split-gate MoeFfn with a Q5_K down bank — qwen35moe's unsloth-dynamic (UD) quant
/// shape (Q4_K gate/up + Q5_K down on most layers, SiLU, router_x == x, no down_scale).
/// Exercises the `native_gemm_mmq_q5k_xp` kernel (min-carrying like Q4_K → binds `sact`)
/// through the full GPU-resident routing pipeline at rows=9 (ragged, non-64-aligned row
/// tiles) and rows=256. Host reference structure and int8-activation rounding follow
/// `moe_ffn_batched_fused_scaled_matches_host` (see its tolerance rationale).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_split_q5k_down_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // 0.3x weight amplitude vs the precedent tests: this shape's dots run over 256 terms at
    // BOTH stages (Q5_K's 256-element superblock forces nff=256, vs the fused test's nff=32),
    // and full-amplitude weights push SwiGLU activations into a dynamic range where the
    // per-32-block int8 activation quant (f16-rounded scale + f16-rounded `sact` block sums —
    // neither modeled by the host reference) costs ~0.05-0.19 absolute; damped, both stages
    // stay well-conditioned and the shared 2e-2 tolerance holds with margin.
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q4k(&gate), q4k(&up), q5k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q5k(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            // The batched path reads int8-quantized activations (quant_q8_gather for gate/up,
            // quant_q8 for the down input) — round-trip both so the reference matches.
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        silu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q5K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched split q5k-down moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// The tuning parameter `quant_q8.experts_hi` through the batched MoE lowering, Q4_K experts,
/// four token rows carrying a massive activation. On (the default, and set on explicitly) both
/// stages' quantizers and GEMMs take their outlier builds and the output has the same bits
/// either way; off, no outlier build is made, and the rows with a massive activation land at
/// least four times further from the f64 reference of the float experts (dequantized weights,
/// unquantized activations) than the default does. The precision report holds each expert stage
/// to the quantizer that wrote its input, so the outlier GEMMs read outlier codes and the
/// plain ones plain codes ([`moe_precision`]).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_experts_hi_switch() {
    let backend = |hi: Option<bool>| {
        let mut cfg = crate::test_config();
        if let Some(on) = hi {
            cfg.kernels
                .vulkan
                .tune
                .entries
                .push(infr_core::config::TuneEntry {
                    key: "quant_q8.experts_hi".into(),
                    value: on.to_string(),
                    level: infr_core::config::TuneLevel::Cli,
                });
        }
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    };
    let Some(be_default) = backend(None) else {
        return; // no GPU — self-skip
    };
    if !be_default.caps().i8_dot {
        // The batched expert GEMMs, plain and outlier builds alike, need an int8 dot.
        eprintln!("moe_ffn_batched_experts_hi_switch: no int8 dot here — skipped");
        return;
    }
    let (ne, n_expert, n_used, nff, rows) = (256usize, 4usize, 2usize, 256usize, 16usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let bank = |s: f32, n: usize| (0..n).map(|i| f(i, s) * 0.3).collect::<Vec<f32>>();
    let rq = q8_0(&router);
    let (gq, uq, dq) = (
        q4k(&bank(0.017, n_expert * nff * ne)),
        q4k(&bank(0.023, n_expert * nff * ne)),
        q4k(&bank(0.029, n_expert * ne * nff)),
    );
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q4k(&dq));
    let mut x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) * 0.2 + 0.01).collect();
    // One massive activation at each byte position of a packed word (lane % 4: 3, 0, 1, 2).
    x[7] = 60.0;
    x[3 * ne + 100] = -40.0;
    x[5 * ne + 33] = 50.0;
    x[9 * ne + 66] = -45.0;
    let massive = [0usize, 3, 5, 9];

    // The f64 reference: the router's own selection, float experts, no activation rounding.
    let dot = |w: &[f32], v: &[f64]| w.iter().zip(v).map(|(&a, &b)| a as f64 * b).sum::<f64>();
    let mut want = vec![0f64; rows * ne];
    for t in 0..rows {
        let xr: Vec<f64> = x[t * ne..(t + 1) * ne].iter().map(|&v| v as f64).collect();
        let logits: Vec<f64> = (0..n_expert)
            .map(|e| dot(&rd[e * ne..(e + 1) * ne], &xr))
            .collect();
        let maxl = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let probs: Vec<f64> = logits.iter().map(|&v| (v - maxl).exp()).collect();
        let mut idx: Vec<usize> = (0..n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        idx.truncate(n_used);
        let wsum: f64 = idx.iter().map(|&e| probs[e]).sum();
        for &e in &idx {
            let (gs, ds) = (e * nff * ne, e * ne * nff);
            let act: Vec<f64> = (0..nff)
                .map(|j| {
                    let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xr);
                    let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xr);
                    g / (1.0 + (-g).exp()) * u
                })
                .collect();
            for i in 0..ne {
                want[t * ne + i] +=
                    probs[e] / wsum * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &act);
            }
        }
    }

    let run = |be_: &VulkanBackend| -> (Vec<f32>, Vec<&'static str>) {
        be_.record_precision();
        be_.op_phase(infr_core::precision::Phase::Prefill);
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let (rb, gb) = (mk(&rq, BufferUsage::Weights), mk(&gq, BufferUsage::Weights));
        let (ub, db) = (mk(&uq, BufferUsage::Weights), mk(&dq, BufferUsage::Weights));
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        for (t, b) in [
            (xi, &xb),
            (ri, &rb),
            (gi, &gb),
            (ui, &ub),
            (di, &db),
            (yi, &yb),
        ] {
            bind.bind(t, b.as_ref());
        }
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        // Each expert stage's GEMMs computed on the quantizer its kernels were built for.
        let hi = be_.built_kernel_names().iter().any(|k| k.ends_with("_hi"));
        let quant = if hi {
            crate::precision::Q8_OUTLIER
        } else {
            crate::precision::Q8_PLAIN
        };
        for (part, p, k) in moe_precision(be_, infr_core::precision::Phase::Prefill) {
            if part != Part::Router {
                assert_eq!(p, crate::precision::int8(quant), "{part:?} {k}");
            }
        }
        (got, be_.built_kernel_names())
    };
    let (y_default, k_default) = run(&be_default);
    drop(be_default);
    let (y_off, k_off) = run(&backend(Some(false)).expect("the GPU found above"));
    let (y_on, k_on) = run(&backend(Some(true)).expect("the GPU found above"));

    assert!(
        k_off.iter().all(|k| !k.ends_with("_hi")),
        "switch off: built an outlier kernel: {k_off:?}"
    );
    assert_eq!(
        k_on, k_default,
        "switch on: other kernels than the default's"
    );
    let ndiff = y_on
        .iter()
        .zip(&y_default)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        ndiff, 0,
        "switch on: {ndiff} outputs differ from the default's"
    );
    for k in ["quant_q8_gather_hi", "quant_q8_hi"] {
        assert!(
            k_default.contains(&k),
            "the default: {k} not built: {k_default:?}"
        );
    }
    assert!(
        k_default
            .iter()
            .any(|k| k.starts_with("native_gemm_mmq_q4k_") && k.ends_with("_hi")),
        "the default: no outlier expert GEMM built: {k_default:?}"
    );
    let err = |y: &[f32], t: usize| {
        (0..ne)
            .map(|i| (y[t * ne + i] as f64 - want[t * ne + i]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    for t in 0..rows {
        let (def, off) = (err(&y_default, t), err(&y_off, t));
        eprintln!(
            "row {t}: error against the float reference {def:.3e} default, {off:.3e} off \
             (off / default {:.1})",
            off / def
        );
        if massive.contains(&t) {
            assert!(
                def * 4.0 < off,
                "row {t} carries a massive activation: {def:.3e} default, {off:.3e} off"
            );
        }
    }
}

/// Whether a kernel-cache name carries `seg` as one of its `_`-separated parts. A variant
/// suffix can follow the one a test looks for (`native_mmv_mrow_q4k_o4_m4_res_packed_meta` is
/// the fused residual GEMV), so a suffix match misses it.
fn has_name_segment(name: &str, seg: &str) -> bool {
    name.split('_').any(|s| s == seg)
}

/// [`has_name_segment`] against Q4_K int8 decode GEMV names from their selectors, with and
/// without the fused residual: the four-outputs rows<=4 multi-row build, its packed-metadata
/// twin, its fused-quant twin, and the four-warp multi-warp build's `-DSG=16` twin. All but the
/// first carry a variant suffix after `_res`.
#[test]
fn name_segment_finds_res_before_a_variant_suffix() {
    let names = |res: bool| {
        [
            crate::kernels::native_mmv_mrow_variant_spv(DType::Q4K, true, true, res),
            crate::kernels::native_mmv_mrow_packed_meta_spv(DType::Q4K, true, true, res),
            crate::kernels::native_mmv_mrow_variant_fuseq_spv(DType::Q4K, true, true, res),
            crate::kernels::native_mmv_mw_spv(DType::Q4K, res, 4, true),
        ]
        .map(|v| v.expect("a Q4_K build").0)
    };
    for n in names(true) {
        assert!(has_name_segment(n, "res"), "{n}");
    }
    for n in names(false) {
        assert!(!has_name_segment(n, "res"), "{n}");
    }
}

/// Build the config for [`moe_decode_float_switch`]: pin the fp32 K-quant decode GEMVs off
/// (`gemv.kq_warp`, `gemv.kq_fma`) and pin `mmv_mw.decode_int8` to `!off_everywhere` so device
/// rows that bypass or disable Q4_K int8 decode (Intel Xe1, NVIDIA MX550, RDNA4 RADV) do not
/// mask `mmv_mw.moe_float`, while leaving `mmv_mw.moe_float` at its real default when `None`.
fn moe_decode_float_switch_config(
    mut cfg: infr_core::config::Config,
    moe_float: Option<bool>,
    off_everywhere: bool,
) -> infr_core::config::Config {
    cfg.kernels.vulkan.tune.pin("gemv.kq_warp", "false");
    cfg.kernels.vulkan.tune.pin("gemv.kq_fma", "false");
    cfg.kernels.vulkan.tune.pin(
        "mmv_mw.decode_int8",
        if off_everywhere { "false" } else { "true" },
    );
    if let Some(on) = moe_float {
        cfg.kernels
            .vulkan
            .tune
            .entries
            .push(infr_core::config::TuneEntry {
                key: "mmv_mw.moe_float".into(),
                value: on.to_string(),
                level: infr_core::config::TuneLevel::Cli,
            });
    }
    cfg
}

/// [`moe_decode_float_switch_config`] overrides device rows that bypass or disable Q4_K int8
/// decode on Xe1, MX550, RDNA4 RADV and RDNA3 RADV so Q4_K decode routes to `mmv_mw` when
/// `moe_float = false` and leaves it off when `moe_float = true` or `off_everywhere = true`.
#[test]
fn moe_decode_float_switch_config_routes_q4k_to_mmv_on_all_device_rows() {
    let vk = infr_core::config::VulkanCfg::default();
    for id in [
        "intel-rplu-igpu-anv",
        "mx550-nvidia",
        "rx9060xt-radv",
        "rx7900xtx-radv",
    ] {
        let facts = crate::tuning::tests::fixture(id);
        let caps = infr_core::backend::Capabilities {
            i8_dot: facts.dot_accelerated,
            ..Default::default()
        };
        let resolve = |moe_float, off_everywhere| {
            let cfg = moe_decode_float_switch_config(
                infr_core::config::Config::default(),
                moe_float,
                off_everywhere,
            );
            crate::tuning::resolve::resolve(&facts, &cfg)
                .expect("tuning resolves")
                .tuning
        };

        for (moe_float, off_everywhere) in [
            (None, false),
            (Some(false), false),
            (Some(true), false),
            (None, true),
        ] {
            let t = resolve(moe_float, off_everywhere);
            assert!(
                kq_warp_choice(
                    t.gemv_kq_warp,
                    t.gemv_kq_warp_rows,
                    t.gemv_kq_warp_act,
                    DType::Q4K,
                    1,
                    2048,
                    0,
                    false,
                    false,
                )
                .is_none(),
                "{id}: gemv.kq_warp must be pinned off"
            );
            assert!(
                kq_fma_choice(t.gemv_kq_fma, DType::Q4K, 1, 2048, 0, false, false).is_none(),
                "{id}: gemv.kq_fma must be pinned off"
            );
            let want_decode_int8 = !off_everywhere;
            assert_eq!(
                t.mmv_decode_int8(DType::Q4K),
                want_decode_int8,
                "{id}: mmv_mw.decode_int8@q4_k for off_everywhere={off_everywhere}"
            );
            assert_eq!(
                t.mmv_mw_moe_float,
                moe_float.unwrap_or(true),
                "{id}: mmv_mw.moe_float for moe_float={moe_float:?}"
            );
            for (in_f, out_f, res) in [(2048, 1024, false), (2048, 2048, true)] {
                let mw_choice = mmv_mw_choice(&caps, &vk, &t, DType::Q4K, in_f, out_f, res);
                assert_eq!(
                    mw_choice, want_decode_int8,
                    "{id} ({in_f}x{out_f}, res={res}): mmv_mw_choice for off_everywhere={off_everywhere}"
                );
                let moe_uses_int8 = !t.mmv_mw_moe_float && mw_choice;
                let want_moe_int8 = moe_float == Some(false) && !off_everywhere;
                assert_eq!(
                    moe_uses_int8, want_moe_int8,
                    "{id} ({in_f}x{out_f}, res={res}): MoE Q4_K decode int8 route for ({moe_float:?}, {off_everywhere})"
                );
            }
        }
    }
}

/// The tuning parameter `mmv_mw.moe_float` on two decode graphs (one row, two Q4_K `Linear`s
/// at int8-GEMV size, one with its residual `Add` fused in): one also running a routed-expert
/// `MoeFfn`, one without, and the MoE graph cut as the multi-GPU wrappers cut it
/// (`crate::multi::segment`) to a segment holding the `Linear`s and not the `MoeFfn`. On (the
/// default, and set on explicitly), the MoE graph and its segment build exactly the kernels of
/// `mmv_mw.decode_int8 = false` (no int8 GEMV) and get its output bits; the dense graph
/// builds the kernels of the switch set off and gets its bits. Set off, every graph takes the
/// int8 GEMV at both decode sites.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_decode_float_switch() {
    // `None`: the default configuration; `Some(on)`: the parameter set; `mmv_mw.decode_int8`
    // pinned off for every format when `off_everywhere`.
    let backend = |moe_float: Option<bool>, off_everywhere: bool| {
        let cfg = moe_decode_float_switch_config(crate::test_config(), moe_float, off_everywhere);
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    };
    let Some(probe) = backend(None, false) else {
        return; // no GPU — self-skip
    };
    if !probe.caps().i8_dot {
        eprintln!("moe_decode_float_switch: no int8 dot here — skipped");
        return;
    }
    drop(probe);
    let (ne, out2, n_expert, n_used, nff) = (2048usize, 1024usize, 4usize, 2usize, 256usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let x: Vec<f32> = (0..ne).map(|i| f(i, 0.11) * 0.2 + 0.01).collect();
    let w1 = q4k(&(0..ne * ne).map(|i| f(i, 0.013) * 0.3).collect::<Vec<_>>());
    let w2 = q4k(&(0..out2 * ne)
        .map(|i| f(i, 0.019) * 0.3)
        .collect::<Vec<_>>());
    let router = q8_0(
        &(0..n_expert * ne)
            .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
            .collect::<Vec<_>>(),
    );
    let bank = |s: f32| {
        q4k(&(0..n_expert * nff * ne)
            .map(|i| f(i, s) * 0.3)
            .collect::<Vec<_>>())
    };
    let (gq, uq, dq) = (bank(0.017), bank(0.023), bank(0.029));
    // The dense int8 decode GEMVs; `native_mmv_id_*` is the id-indexed expert GEMV, which no
    // `Linear` site takes.
    let int8_gemv = |k: &str| k.starts_with("native_mmv_") && !k.starts_with("native_mmv_id_");

    // `cut`: run only the segment of the first three ops (the `Linear`s and the `Add`).
    let run = |be_: &VulkanBackend, moe: bool, cut: bool| -> (Vec<u32>, Vec<&'static str>) {
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let w1i = g.weight(TensorDesc::new(vec![ne, ne], DType::Q4K));
        let w2i = g.weight(TensorDesc::new(vec![out2, ne], DType::Q4K));
        let hi = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
        let ri = g.output(TensorDesc::new(vec![1, ne], DType::F32));
        let y2i = g.output(TensorDesc::new(vec![1, out2], DType::F32));
        g.push(Op::Linear {
            x: xi,
            weight: w1i,
            dst: hi,
            m: 1,
            in_f: ne as u32,
            out_f: ne as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: hi,
            b: xi,
            dst: ri,
            n: ne as u32,
        });
        g.push(Op::Linear {
            x: xi,
            weight: w2i,
            dst: y2i,
            m: 1,
            in_f: ne as u32,
            out_f: out2 as u32,
            w_off: 0,
        });
        let mut outs = vec![(ri, ne), (y2i, out2)];
        let mut weights = vec![(w1i, &w1), (w2i, &w2)];
        if moe {
            let rti = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
            let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
            let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
            let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
            let y3i = g.output(TensorDesc::new(vec![1, ne], DType::F32));
            g.push(Op::MoeFfn {
                x: xi,
                router_x: xi,
                router: rti,
                gate_exps: gi,
                up_exps: ui,
                down_exps: di,
                down_scale: None,
                fused_gate_up: false,
                dst: y3i,
                ne: ne as u32,
                n_expert: n_expert as u32,
                n_used: n_used as u32,
                n_ff_exp: nff as u32,
                scale: 1.0,
                act: Activation::Silu,
                gating: infr_core::graph::MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                ep_band: None,
                exp_probs_b: None,
                router_b: None,
                gate_exps_b: None,
                up_exps_b: None,
                down_exps_b: None,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                swiglu_clamp: None,
                expert_ids: None,
            });
            outs.push((y3i, ne));
            weights.extend([(rti, &router), (gi, &gq), (ui, &uq), (di, &dq)]);
        }
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let wbufs: Vec<_> = weights
            .iter()
            .map(|&(t, w)| (t, mk(w, BufferUsage::Weights)))
            .collect();
        let obufs: Vec<_> = outs
            .iter()
            .map(|&(t, n)| (t, be_.alloc(n * 4, BufferUsage::Activations).unwrap(), n))
            .collect();
        if cut {
            g = crate::multi::segment(&g, 0..3);
            assert!(!g.ops.iter().any(|op| matches!(op, Op::MoeFfn { .. })));
        }
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        for (t, b) in wbufs.iter().filter(|(t, _)| g.touched().contains(t)) {
            bind.bind(*t, b.as_ref());
        }
        let obufs: Vec<_> = obufs
            .into_iter()
            .filter(|(t, _, _)| g.outputs.contains(t))
            .collect();
        for (t, b, _) in &obufs {
            bind.bind(*t, b.as_ref());
        }
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut bits = Vec::new();
        for (_, b, n) in &obufs {
            let mut got = vec![0f32; *n];
            be_.download(b.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            bits.extend(got.iter().map(|v| v.to_bits()));
        }
        (bits, be_.built_kernel_names())
    };
    let gpu = |moe_float, off_everywhere| backend(moe_float, off_everywhere).expect("the GPU");
    for (moe, cut) in [(true, false), (true, true), (false, false)] {
        let what = match (moe, cut) {
            (true, false) => "MoE graph",
            (true, true) => "MoE graph's segment without the MoeFfn",
            _ => "dense graph",
        };
        let (y_def, k_def) = run(&gpu(None, false), moe, cut);
        let (y_off, k_off) = run(&gpu(Some(false), false), moe, cut);
        let (y_on, k_on) = run(&gpu(Some(true), false), moe, cut);
        let (y_f32, k_f32) = run(&gpu(None, true), moe, cut);
        // Both lowering sites ran on the int8 GEMV with the switch off: the plain and the
        // fused one.
        assert!(
            k_off
                .iter()
                .any(|k| int8_gemv(k) && has_name_segment(k, "res"))
                && k_off
                    .iter()
                    .any(|k| int8_gemv(k) && !has_name_segment(k, "res")),
            "{what}: switch off took no int8 GEMV at one of the decode sites: {k_off:?}"
        );
        assert!(
            !k_f32.iter().any(|k| int8_gemv(k)),
            "{what}: mmv_mw.decode_int8 = false built an int8 GEMV: {k_f32:?}"
        );
        assert_eq!(k_on, k_def, "{what}: switch on built other kernels");
        assert!(y_on == y_def, "{what}: switch on changed the output bits");
        let (want_y, want_k) = if moe {
            (&y_f32, &k_f32)
        } else {
            (&y_off, &k_off)
        };
        assert_eq!(&k_def, want_k, "{what}: the default built other kernels");
        assert!(
            &y_def == want_y,
            "{what}: the default changed the output bits"
        );
    }
}

/// Batched split-gate MoeFfn with NON-Q4_K gate/up — the shape this test targets is exactly
/// what the batched path rejected before the `matmul_mmq_experts` dtype widening (`mmq_ok` in
/// `batched_ffn`): gate=Q5_K (min-carrying → binds `sact`, same kernel family as Q4_K),
/// up=Q8_0 (symmetric → NO `sact`), down=Q4_K. Deliberately gives gate and up DIFFERENT
/// dtypes with DIFFERENT `sact` requirements (unlike `moe_ffn_batched_split_q5k_down_matches_host`,
/// where gate/up share one dtype) — this is the case that would silently corrupt output (or
/// hit a binding-count mismatch) if `gate_needs_sact`/`up_needs_sact` weren't threaded
/// per-role and independently from `down_needs_sact`. Host reference structure and
/// int8-activation rounding follow `moe_ffn_batched_fused_scaled_matches_host`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_split_q5k_gate_up_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // 0.3x amplitude — same rationale as `moe_ffn_batched_split_q5k_down_matches_host`
    // (256-term dots at both stages need damping to stay in the int8-activation-quant's
    // well-conditioned range).
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q5k(&gate), q8_0(&up), q4k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q5k(&gq), deq_q8(&uq), deq_q4k(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        silu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q5K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched split q5k/q8_0 gate-up moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Batched fused-gate_up MoeFfn with a Q5_1 down bank — gemma-4-26B-A4B-it-GGUF's shipped
/// shape (Q4_K fused gate_up + Q5_1 down on 29/30 layers, GELU, per-expert `down_scale`,
/// separate `router_x`). Same structure as `moe_ffn_batched_fused_scaled_matches_host` (which
/// covers this exact shape with a Q8_0 down bank) with the down dtype swapped to Q5_1 —
/// exercises the new `native_gemm_mmq_q5_1_xp` kernel's min-term (`w = d*q + m`, PLUS
/// convention, no superblock) through the full GPU-resident batched routing pipeline at
/// rows=9 (ragged, non-64-aligned row tiles) and rows=256.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_q5_1_down_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 32usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let gelu = |z: f32| 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044715 * z * z * z)).tanh());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // Fused gate|up: per-expert [2*nff, ne], gate rows first, up rows second.
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q4k(&gate_up), q5_1(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q4k(&guq), deq_q5_1(&dq));
    let dsb_bytes = bytemuck::cast_slice(&down_scale).to_vec();

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let rx: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.19) - 0.03).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let rxr = &rx[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], rxr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gus = e * 2 * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &xrq);
                        let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &xrq);
                        gelu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale * down_scale[e];
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let rxi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q5_1));
        let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: rxi,
            router: ri,
            gate_exps: gui,
            up_exps: gui, // fused: same handle, never read
            down_exps: di,
            down_scale: Some(dsi),
            fused_gate_up: true,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Gelu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gub = mk(&guq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let dsb = mk(&dsb_bytes, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(rxi, rxb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(dsi, dsb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        // Same tolerance rationale as `moe_ffn_batched_fused_scaled_matches_host`: two lossy
        // layers (Q4_K gate/up + int8-quantized activations) stacked through GELU + a second
        // (Q5_1) down quantization.
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched fused q5_1-down moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Shared body for the new-format batched-fused-down parity tests below: same shape as
/// `moe_ffn_batched_fused_q5_1_down_matches_host` (Q4_K fused gate_up, GELU, per-expert
/// `down_scale`, separate `router_x`) with the down dtype/quantizer swapped in — proves each
/// new mmq kernel (Q4_0/Q4_1/IQ4_NL/IQ4_XS) through the full GPU-resident batched routing
/// pipeline at rows=9 (ragged, non-64-aligned row tiles) and rows=256.
fn fused_down_parity_check(
    down_dtype: DType,
    quant_down: fn(&[f32]) -> Vec<u8>,
    dequant_down: fn(&[u8]) -> Vec<f32>,
    label: &str,
) {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 32usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let gelu = |z: f32| 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044715 * z * z * z)).tanh());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q4k(&gate_up), quant_down(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q4k(&guq), dequant_down(&dq));
    let dsb_bytes = bytemuck::cast_slice(&down_scale).to_vec();

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let rx: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.19) - 0.03).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let rxr = &rx[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], rxr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gus = e * 2 * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &xrq);
                        let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &xrq);
                        gelu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale * down_scale[e];
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let rxi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], down_dtype));
        let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: rxi,
            router: ri,
            gate_exps: gui,
            up_exps: gui, // fused: same handle, never read
            down_exps: di,
            down_scale: Some(dsi),
            fused_gate_up: true,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Gelu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gub = mk(&guq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let dsb = mk(&dsb_bytes, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(rxi, rxb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(dsi, dsb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched fused {label}-down moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Q4_0 as the down bank: symmetric trivial family member — exercises
/// `native_gemm_mmq_q4_0_xp`/`_xp32` and confirms `mmq_ok`/`down_needs_sact` (false) handle it.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_q4_0_down_matches_host() {
    fused_down_parity_check(DType::Q4_0, q4_0, deq_q4_0, "q4_0");
}

/// Q4_1 as the down bank: min-carrying (Q5_1's pattern minus the highbit) — exercises
/// `native_gemm_mmq_q4_1_xp`/`_xp32`'s `sact` binding and confirms `down_needs_sact` (true).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_q4_1_down_matches_host() {
    fused_down_parity_check(DType::Q4_1, q4_1, deq_q4_1, "q4_1");
}

/// IQ4_NL as the down bank: codebook, symmetric — exercises
/// `native_gemm_mmq_iq4_nl_xp`/`_xp32`'s `kv_iq4nl` lookup-then-dp4a path.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_iq4_nl_down_matches_host() {
    fused_down_parity_check(DType::Iq4Nl, iq4_nl, deq_iq4_nl, "iq4_nl");
}

/// IQ4_XS as the down bank: codebook + Q4_K-shaped superblock, symmetric — exercises
/// `native_gemm_mmq_iq4_xs_xp`/`_xp32`'s sub-block `ls-32` scale + `kv_iq4nl` lookup. Real-model
/// relevance: unsloth's Qwen3.6-35B-A3B-UD-IQ3_S GGUF mixes IQ4_XS into most gate/up banks.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_iq4_xs_down_matches_host() {
    fused_down_parity_check(DType::Iq4Xs, iq4_xs, deq_iq4_xs, "iq4_xs");
}

/// Batched split-gate MoeFfn in Llama-4-Scout's actual shipped shape: gate=Q2_K, up=Q2_K
/// (min-carrying, but its 16-elem sub-block is HALF the activation's 32-elem `sact`
/// granularity, so it self-computes its own Σx in-shader instead of binding `sact` — see
/// `native_gemm_mmq_q2_k.comp`'s doc; exercises that kernel for BOTH gate/up roles at once),
/// down=Q3_K (symmetric, no min at all, no `sact` — exercises the new
/// `native_gemm_mmq_q3_k_xp` kernel and confirms `mmq_ok`/`down_needs_sact` handle it
/// correctly). SiLU, split gate/up (llama4's `dual_moe()` is false), separate `router_x`
/// unused (bound to `x`, matching qwen3moe/llama4's convention). Host reference structure
/// mirrors `moe_ffn_batched_split_q5k_gate_up_matches_host`; 0.3x amplitude damping for the
/// same int8-activation-quant conditioning reason. An earlier version of this kernel had a
/// real bug here, caught by an isolated single-expert diagnostic during development: Q2_K's
/// min term tried to reuse the shared 32-wide `sact` buffer, which silently mixed in the
/// wrong half's activation sum — fixed by computing the 16-wide sum in-shader from the
/// already-staged int8 codes instead.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_split_q2_k_q3_k_scout_shape_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q2_k(&gate), q2_k(&up), q3_k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q2_k(&gq), deq_q2_k(&uq), deq_q3_k(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        silu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q2K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q2K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q3K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched split q2_k/q3_k (Scout shape) moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Plan 23 S5i GPU verification on a real int8 MoE prefill:
/// 1. `Op::MoeRoute` + `Op::MoeFfn` with an F32 router (`native_gemv_f32*`) and Q4_K int8 experts
///    reports `mixed == false`, `router == [Math::F32]`, `linear` strictly Int8, zero
///    conflicts, and every dispatch tag passes `precision_table::check_tag`.
/// 2. Adding a dense F32 `Op::Linear` (running the exact same `native_gemv_f32*` kernel!) to the
///    same int8 phase files it as an F32-stored Linear (`f32_weight`), not as the router, and
///    reports `mixed == false` while still passing `check_tag`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn router_exemption_in_int8_moe_phase() {
    use infr_core::precision::{Math, MathClass, Phase};
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.tune.pin("quant_q8.experts_hi", "false");
    let Some(be_) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return;
    };
    if !be_.caps().i8_dot {
        eprintln!("skip: device lacks accelerated int8 dot (experts would not run int8)");
        return;
    }
    let (rows, ne, nff, n_expert, n_used) = (32usize, 256usize, 256usize, 4usize, 2usize);
    let fill = |n: usize, seed: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * seed + 0.13).sin()) * 0.25)
            .collect()
    };
    let x = fill(rows * ne, 0.07);
    let r_f32 = fill(n_expert * ne, 0.11);
    let (gq, uq, dq) = (
        q4k(&fill(n_expert * nff * ne, 0.17)),
        q4k(&fill(n_expert * nff * ne, 0.23)),
        q4k(&fill(n_expert * ne * nff, 0.29)),
    );
    let dense_w_f32 = fill(n_expert * ne, 0.31);

    let run_case = |with_dense_f32: bool| -> (
        infr_core::precision::PrecisionReport,
        Vec<infr_core::precision::DispatchTag>,
    ) {
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.tune.pin("quant_q8.experts_hi", "false");
        let be_ = VulkanBackend::new_with(std::sync::Arc::new(cfg)).expect("GPU checked above");
        be_.record_precision();
        be_.op_phase(Phase::Prefill);
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
        let route_ids = g.output(TensorDesc::new(vec![rows, n_used], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeRoute {
            router_x: xi,
            router: ri,
            exp_probs_b: None,
            router_b: None,
            dst_ids: route_ids,
            dst_scores: None,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            gating: infr_core::graph::MoeGating::Softmax,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        });
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let dense_pair = with_dense_f32.then(|| {
            let dwi = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
            let dyi = g.output(TensorDesc::new(vec![rows, n_expert], DType::F32));
            g.push(Op::Linear {
                x: xi,
                weight: dwi,
                dst: dyi,
                m: rows as u32,
                in_f: ne as u32,
                out_f: n_expert as u32,
                w_off: 0,
            });
            (dwi, dyi)
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(bytemuck::cast_slice(&r_f32), BufferUsage::Weights);
        let (gb, ub, db) = (
            mk(&gq, BufferUsage::Weights),
            mk(&uq, BufferUsage::Weights),
            mk(&dq, BufferUsage::Weights),
        );
        let route_ids_b = be_
            .alloc(rows * n_used * 4, BufferUsage::Activations)
            .unwrap();
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let dense_bufs = dense_pair.map(|(dwi, dyi)| {
            let dwb = mk(bytemuck::cast_slice(&dense_w_f32), BufferUsage::Weights);
            let dyb = be_
                .alloc(rows * n_expert * 4, BufferUsage::Activations)
                .unwrap();
            (dwi, dwb, dyi, dyb)
        });
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        for (t, b) in [
            (xi, &xb),
            (ri, &rb),
            (gi, &gb),
            (ui, &ub),
            (di, &db),
            (route_ids, &route_ids_b),
            (yi, &yb),
        ] {
            bind.bind(t, b.as_ref());
        }
        if let Some((dwi, ref dwb, dyi, ref dyb)) = dense_bufs {
            bind.bind(dwi, dwb.as_ref());
            bind.bind(dyi, dyb.as_ref());
        }
        be_.execute(plan.as_ref(), &bind).unwrap();
        (be_.precision(), be_.precision_log().tags())
    };

    // 1. Int8 experts + F32 router -> NOT mixed.
    let (clean, clean_tags) = run_case(false);
    eprintln!("clean int8 MoE + f32 router:\n{clean}");
    assert!(clean.prefill.untagged.is_empty(), "{clean}");
    assert!(clean.prefill.inconsistent.is_empty(), "{clean}");
    assert!(clean.prefill.conflicts.is_empty(), "{clean}");
    assert_eq!(clean.prefill.router, vec![Math::F32], "{clean}");
    assert!(
        !clean.prefill.linear.is_empty()
            && clean
                .prefill
                .linear
                .iter()
                .all(|m| m.class() == MathClass::Int8),
        "expected strictly Int8 experts: {clean}"
    );
    assert!(
        !clean.prefill.mixed(),
        "int8 experts + f32 router must not be mixed: {clean}"
    );
    for t in clean_tags.iter().filter(|t| t.kernel != "zero_fill") {
        crate::precision_table::check_tag(t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }

    // 2. Adding a dense F32 Linear on the same kernel -> exempt as F32-stored, not mixed.
    let (with_dense, dense_tags) = run_case(true);
    eprintln!("int8 MoE + f32 router + f32 dense Linear:\n{with_dense}");
    assert!(with_dense.prefill.untagged.is_empty(), "{with_dense}");
    assert!(with_dense.prefill.inconsistent.is_empty(), "{with_dense}");
    assert!(with_dense.prefill.conflicts.is_empty(), "{with_dense}");
    assert!(
        !with_dense.prefill.mixed(),
        "a dense Linear over an F32-stored weight must not mix the int8 phase: {with_dense}"
    );
    let router_tag = dense_tags
        .iter()
        .find(|t| t.role == infr_core::precision::OpRole::Router && t.prec.is_some())
        .expect("router dispatch tag");
    let dense_f32_tag = dense_tags
        .iter()
        .find(|t| t.op == "Linear" && t.prec.is_some())
        .expect("dense f32 Linear dispatch tag");
    assert!(router_tag.router_row && router_tag.is_router_exempt());
    assert_eq!(dense_f32_tag.role, infr_core::precision::OpRole::Linear);
    assert!(dense_f32_tag.router_row && !dense_f32_tag.is_router_exempt());
    assert!(dense_f32_tag.is_f32_weight_exempt());
    assert_eq!(
        with_dense.prefill.f32_weight,
        vec![dense_f32_tag.kernel],
        "{with_dense}"
    );
    assert_eq!(
        dense_f32_tag.kernel, router_tag.kernel,
        "dense f32 Linear must dispatch the exact same router-marked kernel"
    );
    for t in dense_tags.iter().filter(|t| t.kernel != "zero_fill") {
        crate::precision_table::check_tag(t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }
}
