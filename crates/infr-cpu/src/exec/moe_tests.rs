use super::*;
use infr_core::graph::MoeGating;
use infr_core::tensor::TensorDesc;

/// A NaN router score must not panic the group-limited (DeepSeek) routing: both of its sorts
/// order by `total_cmp`, where `partial_cmp(..).unwrap()` panics on a NaN pair. A NaN router
/// score reaches the expert sort; a group score skips NaN members and turns NaN only as
/// `+inf + -inf`, which the second case builds from the selection bias.
#[test]
fn moe_group_routing_survives_a_nan_router_score() {
    use infr_core::tensor::TensorDesc;
    let (ne, n_expert, n_used, nff) = (32usize, 8usize, 2usize, 16usize);
    let be = CpuBackend::new();
    let upload = |v: &[f32], usage| {
        let b = be.alloc(v.len() * 4, usage).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let fill = |n: usize, s: f32| (0..n).map(|i| (i as f32 * s).sin()).collect::<Vec<f32>>();
    let mut nan_router = fill(n_expert * ne, 0.37);
    // Expert 1's score is NaN.
    nan_router[ne] = f32::NAN;
    // Group 0 is experts 0 and 1: best `+inf`, and the NaN never fills the second slot.
    let mut bias = vec![0f32; n_expert];
    bias[0] = f32::INFINITY;
    bias[1] = f32::NAN;
    for (router, bias) in [(nan_router, None), (fill(n_expert * ne, 0.37), Some(bias))] {
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::F32));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::F32));
        let bi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let yi = g.output(TensorDesc::new(vec![1, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gui,
            up_exps: gui,
            down_exps: di,
            in_scale: None,
            down_scale: None,
            fused_gate_up: true,
            ungated: false,
            router_ne: 0,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: bias.is_some().then_some(bi),
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 4,
            n_expert_groups_used: 2,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let xb = upload(&fill(ne, 0.11), BufferUsage::Activations);
        let rb = upload(&router, BufferUsage::Weights);
        let gub = upload(&fill(n_expert * 2 * nff * ne, 0.017), BufferUsage::Weights);
        let db = upload(&fill(n_expert * ne * nff, 0.029), BufferUsage::Weights);
        let bb = upload(bias.as_deref().unwrap_or(&[0.0; 8]), BufferUsage::Weights);
        let yb = be.alloc(ne * 4, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(bi, bb.as_ref());
        bind.bind(yi, yb.as_ref());
        let plan = be.compile(&g).unwrap();
        be.execute(plan.as_ref(), &bind).unwrap();
    }
}

/// A prefill `Op::MoeFfn` gives the same bits under every cache blocking of its expert GEMMs
/// (`kernels.cpu.prefill_rows` / `prefill_tokens`, [`moe::ExpertBlocking`]) as with every
/// bucket in one token block, on every bank format with a route that holds rows: a split and
/// a fused (cached pack at AVX-512 VNNI) Q4_K gate/up, Q5_K, Q6_K (buckets on both sides of
/// its packed threshold), Q8_0 and Q5_0, at the host's tier and at AVX2 where the host has
/// more (the decode-once routes differ between them). The activations carry sparse parts, so
/// the sparse add runs after the blocked dense part (the rows past a bank's last 8-row group
/// are `moe::gemm::tests`' to check). With many rows a bucket, the forced blockings must have run
/// blocked on exactly the routes the rules, written here apart from `moe::gemm::expert_route`, give
/// the op's stages (the gate stage on the cached pack where there is one), and with
/// `kernels.cpu.moe_blocking` off on none. The packed formats also run every blocking at
/// every packed token tile (`kernels.cpu.packed_tile`), against the unblocked op at the
/// narrowest. The tier ceiling is process-wide, as in
/// `linear_prefill_is_bit_identical_under_every_blocking`.
#[test]
fn moe_prefill_is_bit_identical_under_every_blocking() {
    use crate::synth::{spiky_row, synth_weights};
    use infr_core::simd::{SimdTier, SimdTierGuard};
    use infr_core::tensor::TensorDesc;
    let (ne, nff, n_expert, n_used) = (768usize, 256usize, 4usize, 2usize);
    let _guard = SimdTierGuard::new();
    let mut tiers: Vec<Option<SimdTier>> = vec![None];
    if cfg!(target_arch = "x86_64")
        && SimdTier::Avx2.supported()
        && infr_core::simd::active() > SimdTier::Avx2
    {
        tiers.push(Some(SimdTier::Avx2));
    }
    let backend = |tier: Option<SimdTier>,
                   rows: Option<usize>,
                   tokens: Option<usize>,
                   tile: Option<repack::PackedTile>,
                   on: bool| {
        let mut cfg = Config::default();
        cfg.kernels.cpu.max_tier = tier;
        cfg.kernels.cpu.prefill_rows = rows;
        cfg.kernels.cpu.prefill_tokens = tokens;
        cfg.kernels.cpu.packed_tile = tile;
        cfg.kernels.cpu.moe_blocking = on;
        let be = CpuBackend::new_with(Arc::new(cfg));
        if let Some(t) = tier {
            assert_eq!(infr_core::simd::active(), t, "the ceiling did not hold");
        }
        be
    };
    let run = |be: &CpuBackend, dt: DType, fused: bool, w: &[Vec<u8>; 4], x: &[f32]| {
        let rows = x.len() / ne;
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let gu_rows = if fused { 2 * nff } else { nff };
        let gi = g.weight(TensorDesc::new(vec![n_expert, gu_rows, ne], dt));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], dt));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], dt));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: if fused { gi } else { ui },
            down_exps: di,
            in_scale: None,
            down_scale: None,
            fused_gate_up: fused,
            ungated: false,
            router_ne: 0,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: MoeGating::Softmax,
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
        let mut bind = Bindings::new();
        let mut bufs = Vec::new();
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        for (id, bytes, usage) in [
            (xi, &x_bytes, BufferUsage::Activations),
            (ri, &w[0], BufferUsage::Weights),
            (gi, &w[1], BufferUsage::Weights),
            (ui, &w[2], BufferUsage::Weights),
            (di, &w[3], BufferUsage::Weights),
        ] {
            if fused && id == ui {
                continue;
            }
            let b = be.alloc(bytes.len(), usage).unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            bufs.push((id, b));
        }
        for (id, b) in &bufs {
            bind.bind(*id, b.as_ref());
        }
        let yb = be.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();
        bind.bind(yi, yb.as_ref());
        let plan = be.compile(&g).unwrap();
        be.execute(plan.as_ref(), &bind).unwrap();
        let mut o = vec![0u8; rows * ne * 4];
        be.download(yb.as_ref(), &mut o).unwrap();
        o.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect::<Vec<f32>>()
    };
    // The route a bucket of many tokens runs blocked on, on a `dt` bank (with a resident
    // pack or not) at the active tier, from the routes' rules rather than
    // `moe::gemm::expert_route`: the packed GEMM at VNNI (Q4_K, Q5_K, Q6_K; Q4_K on its pack
    // where there is one), Q6_K's decode-once kernel from AVX2, Q4_K's and Q8_0's below AVX-512,
    // Q5_0's below VNNI.
    use moe::ExpertRoute;
    let route_of = |dt: DType, pack: bool| -> Option<ExpertRoute> {
        #[cfg(target_arch = "x86_64")]
        {
            let (avx2, avx512, vnni) = (
                simd::avx2::<true>(),
                simd::avx512::<true>(),
                simd::vnni::<true>(),
            );
            match dt {
                DType::Q4K if vnni && pack => Some(ExpertRoute::PackedCached),
                DType::Q4K | DType::Q5K | DType::Q6K if vnni => Some(ExpertRoute::Packed),
                DType::Q4K | DType::Q8_0 if avx2 && !avx512 => Some(ExpertRoute::DecodeOnce(dt)),
                DType::Q6K if avx2 => Some(ExpertRoute::DecodeOnce(dt)),
                DType::Q5_0 if avx2 && !vnni => Some(ExpertRoute::DecodeOnce(dt)),
                _ => None,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (dt, pack);
            None
        }
    };
    let ran_routes = |be: &CpuBackend| -> std::collections::BTreeSet<String> {
        let map = be.moe_blocked_routes.lock().unwrap();
        map.iter()
            .filter(|&(_, &n)| n > 0)
            .map(|(r, _)| format!("{r:?}"))
            .collect()
    };
    let blockings: [(Option<usize>, Option<usize>); 5] = [
        (Some(8), Some(1)),
        (Some(16), Some(3)),
        (Some(64), Some(5)),
        (None, Some(2)),
        (None, None),
    ];
    let cases = [
        (DType::Q4K, false),
        (DType::Q4K, true),
        (DType::Q5K, false),
        (DType::Q6K, false),
        (DType::Q8_0, false),
        (DType::Q5_0, false),
    ];
    let router: Vec<u8> = (0..n_expert * ne)
        .flat_map(|i| ((((i * 37) % 101) as f32 - 50.0) / 400.0).to_le_bytes())
        .collect();
    for (tier, (dt, fused)) in tiers
        .iter()
        .flat_map(|&t| cases.iter().map(move |&c| (t, c)))
    {
        let scales = [(1.0, 1.0), (-0.5, 2.0)];
        let gu_rows = if fused { 2 * nff } else { nff };
        let w = [
            router.clone(),
            synth_weights(dt, n_expert * gu_rows, ne, 0x41, &scales),
            synth_weights(dt, n_expert * nff, ne, 0x42, &scales),
            synth_weights(dt, n_expert * ne, nff, 0x43, &scales),
        ];
        let tiles: Vec<Option<repack::PackedTile>> =
            if matches!(dt, DType::Q4K | DType::Q5K | DType::Q6K) {
                std::iter::once(None)
                    .chain(repack::PackedTile::ALL.map(Some))
                    .collect()
            } else {
                vec![None]
            };
        // A few rows give buckets of one to three tokens (Q6_K's packed threshold); many give
        // buckets past every forced token block.
        for rows in [3usize, 61] {
            let x: Vec<f32> = (0..rows).flat_map(|r| spiky_row(r, ne)).collect();
            let narrowest = Some(repack::PackedTile::T4);
            let fixed = backend(tier, None, Some(usize::MAX), narrowest, true);
            let want = run(&fixed, dt, fused, &w, &x);
            assert_eq!(
                fixed.moe_blocked_tasks(),
                0,
                "{dt:?}: one token block ran blocked"
            );
            drop(fixed);
            // `kernels.cpu.moe_blocking = false` blocks nothing, whatever is forced.
            let off = backend(tier, Some(8), Some(1), None, false);
            let got = run(&off, dt, fused, &w, &x);
            let ran = off.moe_blocked_tasks();
            assert_eq!(
                ran, 0,
                "{dt:?} rows={rows}: blocking off, {ran} tasks ran blocked"
            );
            assert!(
                got.iter()
                    .map(|v| v.to_bits())
                    .eq(want.iter().map(|v| v.to_bits())),
                "{dt:?} rows={rows}: blocking off"
            );
            drop(off);
            for ((held, tokens), tile) in blockings
                .into_iter()
                .flat_map(|b| tiles.iter().map(move |&t| (b, t)))
            {
                let be = backend(tier, held, tokens, tile, true);
                let got = run(&be, dt, fused, &w, &x);
                let at = format!(
                    "{dt:?} fused={fused} rows={rows} tier {tier:?} rows {held:?} tokens \
                     {tokens:?} tile {tile:?}"
                );
                // Many rows a bucket: every stage's buckets pass every forced token block, so
                // each stage ran blocked on its route (the gate stage on the pack, if any).
                if rows > 3 && tokens.is_some() {
                    let want: std::collections::BTreeSet<String> =
                        [route_of(dt, fused), route_of(dt, false)]
                            .into_iter()
                            .flatten()
                            .map(|r| format!("{r:?}"))
                            .collect();
                    assert_eq!(ran_routes(&be), want, "{at}: the routes that ran blocked");
                }
                for (i, (g, e)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "{at}: row {} element {}: got {g}, unblocked {e}",
                        i / ne,
                        i % ne
                    );
                }
            }
        }
    }
}

/// `Op::EmbedGather`, `Op::GatherI32`, `Op::GatherRows`, and hash-routed `Op::MoeFfn` reject
/// negative `i32`, negative `f32`, `NaN`, `+inf`, and out-of-range (`i32::MAX`) indices with
/// `Err` instead of clamping to `0` or overflowing `tok + 1`.
#[test]
fn gather_and_hash_routed_moe_reject_negative_nan_and_out_of_range_indices() {
    let be = CpuBackend::new();
    let upload_bytes = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let bad_i32s: [i32; 3] = [-1, i32::MIN, i32::MAX];
    let bad_f32s: [f32; 5] = [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30];

    // 1. Op::EmbedGather (both I32 and F32 id tensors)
    let table_f32: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let tb_f32 = upload_bytes(bytemuck::cast_slice(&table_f32));
    for &bad in &bad_i32s {
        let mut g = Graph::new();
        let ids = g.input(TensorDesc::new(vec![1], DType::I32));
        let table = g.weight(TensorDesc::new(vec![2, 4], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1, 4], DType::F32));
        g.push(Op::EmbedGather {
            ids,
            table,
            dst,
            rows: 1,
            ne: 4,
            scale: 1.0,
        });
        let id_buf = upload_bytes(&bad.to_le_bytes());
        let out_buf = be.alloc(16, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(ids, id_buf.as_ref());
        bind.bind(table, tb_f32.as_ref());
        bind.bind(dst, out_buf.as_ref());
        let plan = be.compile(&g).unwrap();
        assert!(
            be.execute(plan.as_ref(), &bind).is_err(),
            "EmbedGather accepted bad i32 {bad}"
        );
    }
    for &bad in &bad_f32s {
        let mut g = Graph::new();
        let ids = g.input(TensorDesc::new(vec![1], DType::F32));
        let table = g.weight(TensorDesc::new(vec![2, 4], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1, 4], DType::F32));
        g.push(Op::EmbedGather {
            ids,
            table,
            dst,
            rows: 1,
            ne: 4,
            scale: 1.0,
        });
        let id_buf = upload_bytes(&bad.to_le_bytes());
        let out_buf = be.alloc(16, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(ids, id_buf.as_ref());
        bind.bind(table, tb_f32.as_ref());
        bind.bind(dst, out_buf.as_ref());
        let plan = be.compile(&g).unwrap();
        assert!(
            be.execute(plan.as_ref(), &bind).is_err(),
            "EmbedGather accepted bad f32 {bad}"
        );
    }

    // 2. Op::GatherI32 (both I32 and F32 id tensors, including +inf / i32::MAX)
    let table_i32: [i32; 4] = [10, 20, 30, 40];
    let tb_i32 = upload_bytes(bytemuck::cast_slice(&table_i32));
    for &bad in &bad_i32s {
        let mut g = Graph::new();
        let ids = g.input(TensorDesc::new(vec![1], DType::I32));
        let table = g.weight(TensorDesc::new(vec![2, 2], DType::I32));
        let dst = g.output(TensorDesc::new(vec![1, 2], DType::I32));
        g.push(Op::GatherI32 {
            ids,
            table,
            dst,
            rows: 1,
            ne: 2,
        });
        let id_buf = upload_bytes(&bad.to_le_bytes());
        let out_buf = be.alloc(8, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(ids, id_buf.as_ref());
        bind.bind(table, tb_i32.as_ref());
        bind.bind(dst, out_buf.as_ref());
        let plan = be.compile(&g).unwrap();
        assert!(
            be.execute(plan.as_ref(), &bind).is_err(),
            "GatherI32 accepted bad i32 {bad}"
        );
    }
    for &bad in &bad_f32s {
        let mut g = Graph::new();
        let ids = g.input(TensorDesc::new(vec![1], DType::F32));
        let table = g.weight(TensorDesc::new(vec![2, 2], DType::I32));
        let dst = g.output(TensorDesc::new(vec![1, 2], DType::I32));
        g.push(Op::GatherI32 {
            ids,
            table,
            dst,
            rows: 1,
            ne: 2,
        });
        let id_buf = upload_bytes(&bad.to_le_bytes());
        let out_buf = be.alloc(8, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(ids, id_buf.as_ref());
        bind.bind(table, tb_i32.as_ref());
        bind.bind(dst, out_buf.as_ref());
        let plan = be.compile(&g).unwrap();
        assert!(
            be.execute(plan.as_ref(), &bind).is_err(),
            "GatherI32 accepted bad f32 {bad}"
        );
    }

    // 3. Hash-routed Op::MoeFfn
    let (ne, n_expert, n_used, n_ff_exp) = (4usize, 2usize, 1usize, 4usize);
    let x_buf = upload_bytes(bytemuck::cast_slice(&[1.0f32; 4]));
    let router_buf = upload_bytes(bytemuck::cast_slice(&[0.5f32; 8]));
    let gate_buf = upload_bytes(bytemuck::cast_slice(&[0.25f32; 32]));
    let up_buf = upload_bytes(bytemuck::cast_slice(&[0.25f32; 32]));
    let down_buf = upload_bytes(bytemuck::cast_slice(&[0.25f32; 32]));
    for &(label, dt, raw_bytes) in &[
        ("i32 -1", DType::I32, (-1i32).to_le_bytes()),
        ("i32 MAX", DType::I32, i32::MAX.to_le_bytes()),
        ("f32 -1.0", DType::F32, (-1.0f32).to_le_bytes()),
        ("f32 NaN", DType::F32, f32::NAN.to_le_bytes()),
        ("f32 +inf", DType::F32, f32::INFINITY.to_le_bytes()),
    ] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let gate_exps = g.weight(TensorDesc::new(vec![n_expert, n_ff_exp, ne], DType::F32));
        let up_exps = g.weight(TensorDesc::new(vec![n_expert, n_ff_exp, ne], DType::F32));
        let down_exps = g.weight(TensorDesc::new(vec![n_expert, ne, n_ff_exp], DType::F32));
        let expert_ids = g.input(TensorDesc::new(vec![1, n_used], dt));
        let dst = g.output(TensorDesc::new(vec![1, ne], DType::F32));
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            ungated: false,
            router_ne: 0,
            dst,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: n_ff_exp as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: MoeGating::Softmax,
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
            expert_ids: Some(expert_ids),
            swiglu_clamp: None,
        });
        let eid_buf = upload_bytes(&raw_bytes);
        let dst_buf = be.alloc(ne * 4, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(x, x_buf.as_ref());
        bind.bind(router, router_buf.as_ref());
        bind.bind(gate_exps, gate_buf.as_ref());
        bind.bind(up_exps, up_buf.as_ref());
        bind.bind(down_exps, down_buf.as_ref());
        bind.bind(expert_ids, eid_buf.as_ref());
        bind.bind(dst, dst_buf.as_ref());
        let plan = be.compile(&g).unwrap();
        assert!(
            be.execute(plan.as_ref(), &bind).is_err(),
            "hash-routed MoeFfn accepted {label}"
        );
    }

    // 4. Op::GatherRows rejects out-of-range i32 indices while keeping negative fill sentinel.
    let src_buf = upload_bytes(bytemuck::cast_slice(&table_f32));
    for &bad in &[2i32, i32::MAX] {
        let mut g = Graph::new();
        let src = g.input(TensorDesc::new(vec![2, 4], DType::F32));
        let idx = g.input(TensorDesc::new(vec![1], DType::I32));
        let dst = g.output(TensorDesc::new(vec![1, 4], DType::F32));
        g.push(Op::GatherRows {
            src,
            idx,
            dst,
            rows: 1,
            idx_off: 0,
            src_stride: 4,
            src_col: 0,
            n: 4,
            group: 1,
            dst_group_stride: 1,
            dst_row_off: 0,
            fill: -7.0,
        });
        let idx_buf = upload_bytes(&bad.to_le_bytes());
        let dst_buf = be.alloc(16, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(src, src_buf.as_ref());
        bind.bind(idx, idx_buf.as_ref());
        bind.bind(dst, dst_buf.as_ref());
        let plan = be.compile(&g).unwrap();
        assert!(
            be.execute(plan.as_ref(), &bind).is_err(),
            "GatherRows accepted out-of-range i32 {bad}"
        );
    }
    assert!(checked_row_index(f32::NAN, 4, "test").is_err());
    assert!(checked_row_index(-1.0, 4, "test").is_err());
    assert!(checked_row_index(f32::INFINITY, 4, "test").is_err());
    assert!(checked_row_index(f32::NEG_INFINITY, 4, "test").is_err());
    assert!(checked_row_index(1.5, 4, "test").is_err());
    assert!(checked_row_index(4.0, 4, "test").is_err());
    assert_eq!(checked_row_index(3.0, 4, "test").unwrap(), 3);
}

#[test]
fn moe_ffn_applies_in_scale_and_down_scale() {
    let be = CpuBackend::new();
    let (ne, n_expert, n_used, nff, rows) = (4usize, 3usize, 2usize, 4usize, 2usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.23) + 0.1).collect();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.31) + (i / ne) as f32 * 0.2)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.17)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.19)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.29)).collect();
    let in_scale = [1.5f32, 0.5, 2.25];
    let down_scale = [0.75f32, 1.25, 0.4];

    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let mut want = vec![0.0f32; rows * ne];
    for r in 0..rows {
        let xr = &x[r * ne..(r + 1) * ne];
        let logits: Vec<f32> = (0..n_expert)
            .map(|e| dot(&router[e * ne..(e + 1) * ne], xr))
            .collect();
        let maxl = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
        let psum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= psum;
        }
        let mut idx: Vec<usize> = (0..n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        idx.truncate(n_used);
        let wsum: f32 = idx.iter().map(|&e| probs[e]).sum();
        for &e in &idx {
            let gs = e * nff * ne;
            let ds = e * ne * nff;
            let actv: Vec<f32> = (0..nff)
                .map(|j| {
                    let g = in_scale[e] * dot(&gate[gs + j * ne..gs + (j + 1) * ne], xr);
                    let u = in_scale[e] * dot(&up[gs + j * ne..gs + (j + 1) * ne], xr);
                    silu(g) * u
                })
                .collect();
            let w_e = probs[e] / wsum * down_scale[e];
            for i in 0..ne {
                want[r * ne + i] += w_e * dot(&down[ds + i * nff..ds + (i + 1) * nff], &actv);
            }
        }
    }

    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F32));
    let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F32));
    let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::F32));
    let isi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
    let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
    let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x: xi,
        router_x: xi,
        router: ri,
        gate_exps: gi,
        up_exps: ui,
        down_exps: di,
        in_scale: Some(isi),
        down_scale: Some(dsi),
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst: yi,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating: MoeGating::Softmax,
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
    let mk = |vals: &[f32], usage| {
        let b = be.alloc(vals.len() * 4, usage).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(vals)).unwrap();
        b
    };
    let xb = mk(&x, BufferUsage::Activations);
    let rb = mk(&router, BufferUsage::Weights);
    let gb = mk(&gate, BufferUsage::Weights);
    let ub = mk(&up, BufferUsage::Weights);
    let db = mk(&down, BufferUsage::Weights);
    let isb = mk(&in_scale, BufferUsage::Weights);
    let dsb = mk(&down_scale, BufferUsage::Weights);
    let yb = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let plan = be.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(ri, rb.as_ref());
    bind.bind(gi, gb.as_ref());
    bind.bind(ui, ub.as_ref());
    bind.bind(di, db.as_ref());
    bind.bind(isi, isb.as_ref());
    bind.bind(dsi, dsb.as_ref());
    bind.bind(yi, yb.as_ref());
    be.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0.0f32; rows * ne];
    be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() < 1e-5, "idx {i}: got {g} want {w}");
    }
}

/// Multi-threaded `Op::MoeFfn` writes disjoint `&mut` slices from `SendPtr` across workers in
/// `gate_up_gemms` (`gu_ptr` and split `up_ptr`) and `down_gemms` (`y_ptr`), with `ne` and
/// `n_ff_exp` past `GEMM_TASK_ROWS` (64) so two tasks also write disjoint column ranges of one
/// pair row concurrently, matching single-threaded execution bitwise.
#[test]
fn moe_workers_write_disjoint_gate_up_and_down_slices() {
    let fill = |n: usize, s: f32| -> Vec<f32> {
        (0..n).map(|i| ((i * 29 % 89) as f32 - 44.0) * s).collect()
    };

    let run_case = |threads: usize, ne: usize, nff: usize, fused_gate_up: bool| {
        let (n_expert, n_used, rows) = (2usize, 2usize, 2usize);
        let mut x = vec![0.0f32; rows * ne];
        for (r, row) in x.chunks_exact_mut(ne).enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = ((c + r * 7) % 19) as f32 * 0.05 - 0.4;
            }
        }
        let mut router = vec![0.0f32; n_expert * ne];
        router[0] = 2.0;
        router[ne + 1] = 2.0;
        x[0] = 2.0;
        x[1] = 1.0;
        x[ne] = 1.0;
        x[ne + 1] = 2.0;

        let be = CpuBackend::new_with(Arc::new(Config::default()));
        let gu_rows = if fused_gate_up { 2 * nff } else { nff };
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let gi = g.weight(TensorDesc::new(vec![n_expert, gu_rows, ne], DType::F32));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F32));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: if fused_gate_up { gi } else { ui },
            down_exps: di,
            in_scale: None,
            down_scale: None,
            fused_gate_up,
            ungated: false,
            router_ne: 0,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: MoeGating::Softmax,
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
        let mk = |vals: &[f32], usage| {
            let b = be.alloc(vals.len() * 4, usage).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(vals)).unwrap();
            b
        };
        let xb = mk(&x, BufferUsage::Activations);
        let rb = mk(&router, BufferUsage::Weights);
        let gb = mk(&fill(n_expert * gu_rows * ne, 0.005), BufferUsage::Weights);
        let ub =
            (!fused_gate_up).then(|| mk(&fill(n_expert * nff * ne, 0.007), BufferUsage::Weights));
        let db = mk(&fill(n_expert * ne * nff, 0.006), BufferUsage::Weights);
        let yb = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        if let Some(ref ub) = ub {
            bind.bind(ui, ub.as_ref());
        }
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        let plan = be.compile(&g).unwrap();
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| be.execute(plan.as_ref(), &bind).unwrap());
        assert_eq!(be.pool_threads(), Some(threads));
        let mut got = vec![0.0f32; rows * ne];
        be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        got
    };

    // Unfused `(4, 65)` splits `gate_up_gemms` (`gu_ptr` and `up_ptr`) past `GEMM_TASK_ROWS` (64),
    // unfused `(65, 4)` splits `down_gemms` (`y_ptr`) into disjoint column chunks (`0..64`,
    // `64..65`) per pair row, and fused `(4, 4)` covers the fused `gu_ptr` + `y_ptr` path.
    for (ne, nff, fused_gate_up) in [(4usize, 65usize, false), (65, 4, false), (4, 4, true)] {
        let want = run_case(1, ne, nff, fused_gate_up);
        assert!(want.iter().all(|v| v.is_finite()), "non-finite output");
        assert!(want.iter().any(|&v| v != 0.0), "vacuous test output");
        let got = run_case(2, ne, nff, fused_gate_up);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "ne={ne} nff={nff} fused={fused_gate_up} elem={i}: {g} vs {w}"
            );
        }
    }
}
