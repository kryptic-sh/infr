//! Shapes and ops the adapter refuses.

use super::*;

/// Guard: `mla.comp` keeps its whole working state in FIXED-size shared arrays, so an
/// `Op::Mla` whose latent does not fit must be refused BEFORE dispatch — a shared-memory
/// overrun has no diagnostic (corrupted neighbours or a lost device, not a fault). Both halves
/// of the condition get a case, and the boundary dims — `key_len` exactly `MLA_MAX_KEY_LEN` —
/// must still RUN: a guard that rejected everything would satisfy the negative cases alone.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn mla_oversized_dims_are_refused() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    // One token, one head, a 2-wide nope/value part so only the latent dims vary.
    let (rows, n_head, qk_nope, v_head_dim) = (1usize, 1usize, 2usize, 2usize);
    let run = |kv_lora: usize, qk_rope: usize| -> Result<()> {
        let key_len = kv_lora + qk_rope;
        let q_head_dim = qk_nope + qk_rope;
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, n_head, q_head_dim], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![rows, key_len], DType::F16));
        let wk_b = g.weight(TensorDesc::new(vec![n_head, kv_lora, qk_nope], DType::F32));
        let wv_b = g.weight(TensorDesc::new(
            vec![n_head, kv_lora, v_head_dim],
            DType::F32,
        ));
        let dst = g.output(TensorDesc::new(vec![rows, n_head, v_head_dim], DType::F32));
        g.push(Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows: rows as u32,
            kv_len: rows as u32,
            n_head: n_head as u32,
            q_head_dim: q_head_dim as u32,
            kv_lora_rank: kv_lora as u32,
            qk_nope_dim: qk_nope as u32,
            qk_rope_dim: qk_rope as u32,
            v_head_dim: v_head_dim as u32,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 0,
            theta: 10000.0,
            freq_factors: None,
            key_bias: None,
            sinks: None,
        });
        // Zeroed buffers of the exact shapes — the boundary case really dispatches over them.
        let qb = be_.alloc(rows * n_head * q_head_dim * 4, BufferUsage::Activations)?;
        let kb = be_.alloc(rows * key_len * 2, BufferUsage::Activations)?;
        let wkb = be_.alloc(n_head * kv_lora * qk_nope * 4, BufferUsage::Weights)?;
        let wvb = be_.alloc(n_head * kv_lora * v_head_dim * 4, BufferUsage::Weights)?;
        let db = be_.alloc(rows * n_head * v_head_dim * 4, BufferUsage::Activations)?;
        let plan = be_.compile(&g)?;
        let mut bind = Bindings::new();
        bind.bind(q, qb.as_ref());
        bind.bind(k_cache, kb.as_ref());
        bind.bind(wk_b, wkb.as_ref());
        bind.bind(wv_b, wvb.as_ref());
        bind.bind(dst, db.as_ref());
        be_.execute(plan.as_ref(), &bind)
    };
    // Positive control at the exact boundary: kv_lora_rank fills `sv[]` and key_len fills
    // `sq[]` to the last element.
    let rope = (MLA_MAX_KEY_LEN - MLA_MAX_KV_LORA_RANK) as usize;
    run(MLA_MAX_KV_LORA_RANK as usize, rope).expect("boundary dims must still dispatch");
    // kv_lora_rank past `sv[]` (and, with it, key_len past `sq[]`).
    let e = run(1024, 64).unwrap_err().to_string();
    assert!(
        e.contains("kv_lora_rank 1024") && e.contains("key_len 1088"),
        "oversized kv_lora_rank: unexpected error text: {e}"
    );
    // key_len past `sq[]` while kv_lora_rank alone still fits `sv[]`.
    let e = run(MLA_MAX_KV_LORA_RANK as usize, 128)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("key_len 640"),
        "oversized key_len: unexpected error text: {e}"
    );
}

/// #3: a strided-gate `Silu` (`gate_stride != 0`) is shape-legal but `silu_mul` reads the gate
/// contiguously — it must ERROR (recoverable), not silently compute the wrong thing. Executing
/// the graph must return `Err`, never succeed. (GPU-gated: reaches the guard via `lower_op`.)
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn gated_act_silu_strided_gate_errors() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (rows, nff) = (1usize, 4usize);
    let mut g = Graph::new();
    let gate = g.input(TensorDesc::new(vec![rows, nff], DType::F32));
    let up = g.input(TensorDesc::new(vec![rows, nff], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nff], DType::F32));
    g.push(Op::GatedAct {
        gate,
        up,
        dst,
        rows: rows as u32,
        nff: nff as u32,
        act: Activation::Silu,
        up_off: 0,
        up_stride: 0,
        gate_stride: (2 * nff) as u32, // strided gate — unsupported by silu_mul
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    let gb = be_.alloc(rows * nff * 4, BufferUsage::Activations).unwrap();
    let ub = be_.alloc(rows * nff * 4, BufferUsage::Activations).unwrap();
    let yb = be_.alloc(rows * nff * 4, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(gate, gb.as_ref());
    bind.bind(up, ub.as_ref());
    bind.bind(dst, yb.as_ref());
    let res = be_
        .compile(&g)
        .and_then(|plan| be_.execute(plan.as_ref(), &bind));
    assert!(
        res.is_err(),
        "strided-gate Silu must return Err (not compute silently-wrong / panic)"
    );
}

/// #4: a cross-dtype (F32→F16) `Op::Copy` with `src_off != 0` is structurally valid but
/// unsupported (`store_f16` has no source offset). It must return a recoverable `Err` — the old
/// `assert_eq!` aborted the whole process. (GPU-gated: reaches the guard via `lower_op`.)
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn cross_dtype_copy_src_off_errors() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![4usize], DType::F32));
    let dst = g.output(TensorDesc::new(vec![2usize], DType::F16));
    g.push(Op::Copy {
        src,
        src_off: 1, // nonzero source offset — unsupported for the cast-copy
        dst,
        dst_off: 0,
        n: 2,
    });
    let sb = be_.alloc(4 * 4, BufferUsage::Activations).unwrap();
    let db = be_.alloc(2 * 2, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(src, sb.as_ref());
    bind.bind(dst, db.as_ref());
    let res = be_
        .compile(&g)
        .and_then(|plan| be_.execute(plan.as_ref(), &bind));
    assert!(
        res.is_err(),
        "cross-dtype Copy with src_off!=0 must return Err (not panic the process)"
    );
}

/// Compile and execute `g` once over zero-filled buffers, one per bound (non-Internal) tensor,
/// `usage` naming any that need something other than Weights/Activations (KV caches, the
/// positions staging buffer). The refusal tests below only need `lower_op` to run.
fn zeroed(
    be_: &VulkanBackend,
    g: &Graph,
    usage: &[(TensorId, BufferUsage)],
) -> Result<Vec<(TensorId, Box<dyn crate::Buffer>)>> {
    let mut bufs = Vec::new();
    for (i, t) in g.tensors.iter().enumerate() {
        let id = TensorId(i as u32);
        let u = match (usage.iter().find(|(u, _)| *u == id), &t.kind) {
            (_, TensorKind::Internal) => continue,
            (Some((_, u)), _) => *u,
            (None, TensorKind::Weight) => BufferUsage::Weights,
            (None, _) => BufferUsage::Activations,
        };
        let d = g.desc(id);
        let (blk_elems, blk_bytes) = infr_core::decode_spec::block_layout(d.dtype);
        bufs.push((
            id,
            be_.alloc((d.numel() / blk_elems * blk_bytes).max(4), u)?,
        ));
    }
    Ok(bufs)
}

/// Compile and execute `g` over `bufs`.
fn execute_bound(
    be_: &VulkanBackend,
    g: &Graph,
    bufs: &[(TensorId, Box<dyn crate::Buffer>)],
) -> Result<()> {
    let mut bind = Bindings::new();
    for (id, b) in bufs {
        bind.bind(*id, b.as_ref());
    }
    let plan = be_.compile(g)?;
    be_.execute(plan.as_ref(), &bind)
}

/// [`execute_bound`] over [`zeroed`] buffers.
fn run_zeroed(be_: &VulkanBackend, g: &Graph, usage: &[(TensorId, BufferUsage)]) -> Result<()> {
    execute_bound(be_, g, &zeroed(be_, g, usage)?)
}

/// Assert `res` is an error whose text contains `want`.
fn refused(res: Result<()>, want: &str) {
    let e = res
        .err()
        .unwrap_or_else(|| panic!("expected a refusal naming `{want}`, but it ran"))
        .to_string();
    assert!(e.contains(want), "refused for another reason: {e}");
}

/// An `Op::QkNormRope` head wider than the kernels' shared head buffer is refused by name; a
/// head exactly at the bound still runs.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn qk_norm_rope_unservable_shapes_are_refused() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let run = |hd: usize| {
        let nh = 2usize;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![nh * hd], DType::F32));
        let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let dst = g.output(TensorDesc::new(vec![nh * hd], DType::F16));
        g.push(Op::QkNormRope {
            x,
            weight: w,
            positions: pos,
            dst,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        run_zeroed(&be_, &g, &[])
    };
    let max = QK_NORM_ROPE_MAX_HD as usize;
    run(max).expect("a head at the bound must run");
    refused(run(max + 64), "exceeds the kernel's");
}

/// A frequency table shorter than the pairs its op rotates is refused.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_short_frequency_table_is_refused() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, hd) = (2usize, 64usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![nh * hd], DType::F32));
    let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let f = g.weight(TensorDesc::new(vec![hd / 2 - 1], DType::F32));
    let dst = g.output(TensorDesc::new(vec![nh * hd], DType::F16));
    g.push(Op::QkNormRope {
        x,
        weight: w,
        positions: pos,
        dst,
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e4,
        eps: 1e-6,
        freq_factors: Some(f),
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    refused(run_zeroed(&be_, &g, &[]), "its frequency table holds 31");
}

/// `Op::QkNorm` has no strided build, and `Op::Rope` has only the f16 NORM forward strided build,
/// so a strided `x` on those shapes is refused by name where a dense one runs.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_strided_x_is_refused_by_qk_norm_and_rope() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, hd) = (2usize, 64usize);
    let run = |rope: bool, x_stride: u32| {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![2 * nh * hd], DType::F32));
        let dst = g.output(TensorDesc::new(vec![nh * hd], DType::F32));
        if rope {
            let pos = g.input(TensorDesc::new(vec![1], DType::I32));
            g.push(Op::Rope {
                x,
                positions: pos,
                dst,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e4,
                freq_factors: None,
                neox: false,
                backward: false,
                x_stride,
                x_off: 0,
                bias: None,
            });
        } else {
            let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
            g.push(Op::QkNorm {
                x,
                weight: Some(w),
                dst,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                eps: 1e-6,
                x_stride,
            });
        }
        run_zeroed(&be_, &g, &[])
    };
    run(false, 0).expect("a dense QkNorm must run");
    refused(run(false, (nh * hd) as u32), "Op::QkNorm with x_stride");
    run(true, 0).expect("a dense f32 Rope must run");
    refused(
        run(true, (nh * hd) as u32),
        "strided/bias Rope supports the f16 NORM forward form only",
    );
}

/// Kernel limits that used to be debug-only assertions are refused by name from `lower_op`,
/// in a release build too: the DeltaNet key head, the chunked-split prep step, the GPU
/// sampler's top-k range, a Q8_0 KV row that is not whole blocks, a non-f16 MLA latent cache
/// or odd MLA latent/rope dims, and a byte copy between dtypes. Each limit's admissible
/// neighbour still runs.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn op_limits_are_refused_by_name() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let f32d = |d: Vec<usize>| TensorDesc::new(d, DType::F32);

    let deltanet_heads = |nv: usize, nk: usize| {
        let (rows, kd, vd) = (1usize, 16usize, 32usize);
        let mut g = Graph::new();
        let q = g.input(f32d(vec![rows, nk * kd]));
        let k = g.input(f32d(vec![rows, nk * kd]));
        let v = g.input(f32d(vec![rows, nv * vd]));
        let b = g.input(f32d(vec![rows, nv]));
        let a = g.input(f32d(vec![rows, nv]));
        let a_coef = g.weight(f32d(vec![nv]));
        let dt_bias = g.weight(f32d(vec![nv]));
        let state = g.input(f32d(vec![nv * kd * vd]));
        let dst = g.output(f32d(vec![rows, nv * vd]));
        g.push(Op::DeltaNet {
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows: rows as u32,
            n_vhead: nv as u32,
            n_khead: nk as u32,
            head_k: kd as u32,
            head_v: vd as u32,
            eps: 1e-6,
            grouped_heads: true,
            src_stride: 0,
        });
        run_zeroed(&be_, &g, &[])
    };
    deltanet_heads(6, 2).expect("a non-power-of-two grouped head ratio must run");
    for (nv, nk) in [(0, 2), (4, 0), (5, 2)] {
        refused(deltanet_heads(nv, nk), "non-zero multiple of n_khead");
    }

    // DeltaNet: key head width.
    let deltanet = |rows: usize, kd: usize| {
        let (nv, nk, vd) = (1usize, 1usize, 32usize);
        let mut g = Graph::new();
        let q = g.input(f32d(vec![rows, nk * kd]));
        let k = g.input(f32d(vec![rows, nk * kd]));
        let v = g.input(f32d(vec![rows, nv * vd]));
        let b = g.input(f32d(vec![rows, nv]));
        let a = g.input(f32d(vec![rows, nv]));
        let a_coef = g.weight(f32d(vec![nv]));
        let dt_bias = g.weight(f32d(vec![nv]));
        let state = g.input(f32d(vec![nv * kd * vd]));
        let dst = g.output(f32d(vec![rows, nv * vd]));
        g.push(Op::DeltaNet {
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows: rows as u32,
            n_vhead: nv as u32,
            n_khead: nk as u32,
            head_k: kd as u32,
            head_v: vd as u32,
            eps: 1e-6,
            grouped_heads: false,
            src_stride: 0,
        });
        run_zeroed(&be_, &g, &[])
    };
    deltanet(1, DN_MAX_KD).expect("a key head at the bound must run");
    refused(deltanet(1, DN_MAX_KD + 1), "Op::DeltaNet head_k");
    // A chunked batch on a key head that is not whole coopmat prep steps: the non-coopmat FMA
    // prep pass (`deltanet_prep_nc`) serves it cleanly on both coopmat and non-coopmat devices.
    let odd = DN_MAX_KD - DN_PREP_KSTEP / 2;
    deltanet(2, odd).expect("non-coopmat FMA deltanet_prep_nc serves odd head_k <= DN_MAX_KD");

    // Sample: the GPU sampler's top-k range.
    let sample = |top_k: u32| {
        let n = 1024usize;
        let mut g = Graph::new();
        let x = g.input(f32d(vec![n]));
        let u = g.input(f32d(vec![1]));
        let dst = g.output(TensorDesc::new(vec![1], DType::I32));
        g.push(Op::Sample {
            x,
            u,
            dst,
            n: n as u32,
            top_k,
            temp: 1.0,
            top_p: 1.0,
            min_p: 0.0,
        });
        run_zeroed(&be_, &g, &[])
    };
    let kmax = crate::kernels::SAMPLE_KMAX as u32;
    sample(0).expect("top_k 0 (full-vocab) must run");
    sample(2).expect("top_k 2 must run");
    sample(kmax).expect("top_k at the bound must run");
    refused(sample(kmax + 1), "Op::Sample top_k");
    refused(sample(1), "Op::Sample top_k");

    // WriteKv into a Q8_0 cache: whole blocks per row.
    let q8_block = infr_core::decode_spec::block_layout(DType::Q8_0).0;
    let write_q8 = |rs: usize| {
        let rows_cap = 4usize;
        let mut g = Graph::new();
        let src = g.input(f32d(vec![rs]));
        let cache = g.input(TensorDesc::new(vec![rows_cap * rs], DType::Q8_0));
        g.push(Op::WriteKv {
            src,
            cache,
            rows: 1,
            row_stride: rs as u32,
            pos: 1,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        run_zeroed(&be_, &g, &[(cache, BufferUsage::KvCache)])
    };
    write_q8(2 * q8_block).expect("a whole-block Q8_0 row must run");
    refused(write_q8(q8_block + q8_block / 2), "multiple of the");

    // Mla: the latent cache must be f16, and both kv_lora_rank and qk_rope_dim must be even.
    let mla = |cache_dt: DType, kv_lora: usize, rope: usize, with_sinks: bool| {
        let (rows, n_head, nope, vd) = (1usize, 1, 2usize, 2);
        let key_len = kv_lora + rope;
        let mut g = Graph::new();
        let q = g.input(f32d(vec![rows, n_head, nope + rope]));
        let k_cache = g.input(TensorDesc::new(vec![rows, key_len], cache_dt));
        let wk_b = g.weight(f32d(vec![n_head, kv_lora, nope]));
        let wv_b = g.weight(f32d(vec![n_head, kv_lora, vd]));
        let sinks = with_sinks.then(|| g.weight(f32d(vec![n_head])));
        let dst = g.output(f32d(vec![rows, n_head, vd]));
        g.push(Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows: rows as u32,
            kv_len: rows as u32,
            n_head: n_head as u32,
            q_head_dim: (nope + rope) as u32,
            kv_lora_rank: kv_lora as u32,
            qk_nope_dim: nope as u32,
            qk_rope_dim: rope as u32,
            v_head_dim: vd as u32,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 0,
            theta: 10000.0,
            freq_factors: None,
            key_bias: None,
            sinks,
        });
        run_zeroed(&be_, &g, &[])
    };
    mla(DType::F16, 8, 4, false).expect("an f16 latent cache with even dims must run");
    refused(mla(DType::F32, 8, 4, false), "latent cache must be F16");
    refused(mla(DType::F16, 7, 4, false), "must both be even");
    refused(mla(DType::F16, 8, 3, false), "must both be even");
    mla(DType::F16, 8, 4, true).expect("an f16 latent cache with sinks must run");

    // Attention: head width, on the plain static route and on the sinks route.
    let attention = |hd: usize, sinks: bool| {
        let f16d = |n: usize| TensorDesc::new(vec![n], DType::F16);
        let mut g = Graph::new();
        let q = g.input(f16d(hd));
        let kc = g.input(f16d(hd));
        let vc = g.input(f16d(hd));
        let dst = g.output(f32d(vec![hd]));
        let sinks = sinks.then(|| g.weight(f32d(vec![1])));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: 1,
            n_kv: 1,
            head_dim: hd as u32,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 0,
            sinks,
            key_bias: None,
            comp: None,
        });
        run_zeroed(
            &be_,
            &g,
            &[(kc, BufferUsage::KvCache), (vc, BufferUsage::KvCache)],
        )
    };
    for sinks in [false, true] {
        attention(ATTN_KV_MAX_HD, sinks).expect("a head at the bound must run");
        refused(
            attention(ATTN_KV_MAX_HD + 4, sinks),
            "Op::Attention: head_dim",
        );
    }

    // Copy: only dense identity copies and F32→F16 convert.
    let copy_n = |sdt: DType, ddt: DType, n: usize| {
        let mut g = Graph::new();
        let src = g.input(TensorDesc::new(vec![n], sdt));
        let dst = g.output(TensorDesc::new(vec![n], ddt));
        g.push(Op::Copy {
            src,
            src_off: 0,
            dst,
            dst_off: 0,
            n: n as u32,
        });
        run_zeroed(&be_, &g, &[])
    };
    copy_n(DType::F16, DType::F16, 8).expect("an identity copy must run");
    copy_n(DType::F32, DType::F16, 8).expect("the F32→F16 conversion must run");
    refused(copy_n(DType::F16, DType::F32, 8), "Op::Copy F16→F32");
    refused(copy_n(DType::I32, DType::F32, 8), "Op::Copy I32→F32");
    refused(
        copy_n(DType::Q8_0, DType::Q8_0, 32),
        "Op::Copy requires a dense dtype",
    );

    // QkNorm: standalone norm kernels require matching x and dst dtypes (an F32→F16 mismatch
    // would otherwise write F32 bytes into an F16 buffer).
    let qk_norm = |xdt: DType, ddt: DType| {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![16], xdt));
        let w = g.weight(f32d(vec![16]));
        let dst = g.output(TensorDesc::new(vec![16], ddt));
        g.push(Op::QkNorm {
            x,
            weight: Some(w),
            dst,
            rows: 1,
            n_head: 1,
            head_dim: 16,
            eps: 1e-6,
            x_stride: 0,
        });
        run_zeroed(&be_, &g, &[])
    };
    qk_norm(DType::F32, DType::F32).expect("F32→F32 QkNorm must run");
    qk_norm(DType::F16, DType::F16).expect("F16→F16 QkNorm must run");
    refused(
        qk_norm(DType::F32, DType::F16),
        "Op::QkNorm x dtype F32 != dst dtype F16",
    );
    refused(
        qk_norm(DType::F16, DType::F32),
        "Op::QkNorm x dtype F16 != dst dtype F32",
    );
}

/// `((a + b) capped at 1) + b + a + b`, as four ops of which only the second uses `softcap`,
/// run with that kernel's build failing and then again on the same backend with it working.
/// The first run must return the build's error, the second the right values.
fn run_with_a_failed_build_then_again(be_: &VulkanBackend) {
    let n = 256usize;
    let mut g = Graph::new();
    let desc = || TensorDesc::new(vec![n], DType::F32);
    let a = g.input(desc());
    let b = g.input(desc());
    let sum = g.internal(desc());
    let capped = g.internal(desc());
    let next = g.internal(desc());
    let dst = g.output(desc());
    let add = |a, b, dst| Op::Add {
        a,
        b,
        dst,
        n: n as u32,
    };
    g.push(add(a, b, sum));
    g.push(Op::Softcap {
        x: sum,
        dst: capped,
        cap: 1.0,
        n: n as u32,
    });
    g.push(add(capped, b, next));
    g.push(add(next, a, dst));

    let host_a: Vec<f32> = (0..n).map(|i| (i % 17) as f32 * 0.25 - 2.0).collect();
    let host_b: Vec<f32> = (0..n).map(|i| (i % 5) as f32 * 0.5 - 1.0).collect();
    let buf = |v: &[f32]| {
        let buffer = be_.alloc(n * 4, BufferUsage::Staging).unwrap();
        be_.upload(buffer.as_ref(), bytemuck::cast_slice(v))
            .unwrap();
        buffer
    };
    let (ab, bb, db) = (buf(&host_a), buf(&host_b), buf(&vec![f32::NAN; n]));
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(a, ab.as_ref());
    bind.bind(b, bb.as_ref());
    bind.bind(dst, db.as_ref());

    crate::TEST_KERNEL_FAIL.with(|k| k.set(Some("softcap")));
    let failed = be_.execute(plan.as_ref(), &bind);
    crate::TEST_KERNEL_FAIL.with(|k| k.set(None));
    let why = failed.expect_err("the forward must fail").to_string();
    assert!(
        why.contains("planted build failure of kernel \"softcap\""),
        "{why}"
    );

    be_.execute(plan.as_ref(), &bind)
        .expect("the next forward must run");
    let mut bytes = vec![0u8; n * 4];
    be_.download(db.as_ref(), &mut bytes).unwrap();
    for (i, (got, (&a, &b))) in bytemuck::cast_slice::<u8, f32>(&bytes)
        .iter()
        .zip(host_a.iter().zip(&host_b))
        .enumerate()
    {
        let want = (a + b).tanh() + b + a;
        assert!(
            (got - want).abs() < 1e-4,
            "element {i}: {got}, expected {want}"
        );
    }
}

/// A kernel that fails to build at run time fails that forward with the kernel named, and the
/// backend goes on to run the next one right.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_failed_kernel_build_fails_the_forward_and_not_the_next() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    run_with_a_failed_build_then_again(&be_);
}

/// The same in a forward the submit splitter cuts into one command buffer per dispatch: a part
/// is already submitted when the build fails, and the check between two ops meets the failure.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_failed_kernel_build_in_a_later_part_of_a_split_forward_fails_it() {
    let mut cfg = crate::test_config();
    cfg.kernels
        .vulkan
        .tune
        .pin("submit.initial_dispatches", "1");
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return; // no GPU — self-skip
    };
    run_with_a_failed_build_then_again(&be_);
    assert!(be_.segment_cuts().watchdog > 0, "the forward was not split");
}

/// A stop that arrives in the forward a kernel failed to build in does not hide the failure: the
/// forward reports the kernel, not the shutdown.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_failed_kernel_build_is_not_reported_as_the_shutdown() {
    infr_testkit::own_process::in_a_process_of_its_own(
        module_path!(),
        "a_failed_kernel_build_is_not_reported_as_the_shutdown",
        || {
            let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
                return; // no GPU — self-skip
            };
            let n = 64usize;
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![n], DType::F32));
            let capped = g.internal(TensorDesc::new(vec![n], DType::F32));
            let dst = g.output(TensorDesc::new(vec![n], DType::F32));
            g.push(Op::Softcap {
                x,
                dst: capped,
                cap: 1.0,
                n: n as u32,
            });
            // An op after the failed one, where the forward polls for the shutdown.
            g.push(Op::Add {
                a: capped,
                b: x,
                dst,
                n: n as u32,
            });
            let xb = be_.alloc(n * 4, BufferUsage::Staging).unwrap();
            let db = be_.alloc(n * 4, BufferUsage::Staging).unwrap();
            let plan = be_.compile(&g).unwrap();
            let mut bind = Bindings::new();
            bind.bind(x, xb.as_ref());
            bind.bind(dst, db.as_ref());

            crate::TEST_STOP_AT_KERNEL_FAIL.with(|s| s.set(true));
            crate::TEST_KERNEL_FAIL.with(|k| k.set(Some("softcap")));
            let why = be_
                .execute(plan.as_ref(), &bind)
                .expect_err("the forward must fail")
                .to_string();
            assert!(infr_core::shutdown::shutdown_requested(), "no stop arrived");
            assert!(
                why.contains("planted build failure of kernel \"softcap\""),
                "{why}"
            );
        },
    );
}

/// How many times a kernel planted to fail was built while `run` ran.
fn builds_of_a_failing_kernel(name: &'static str, run: impl FnOnce()) -> usize {
    crate::TEST_KERNEL_FAILED_BUILDS.with(|n| n.set(0));
    crate::TEST_KERNEL_FAIL.with(|k| k.set(Some(name)));
    run();
    crate::TEST_KERNEL_FAIL.with(|k| k.set(None));
    crate::TEST_KERNEL_FAILED_BUILDS.with(std::cell::Cell::get)
}

/// The walk leaves at the op after the failed one: a forward of many ops with the same kernel
/// does not build it once for each.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_static_forward_stops_at_the_first_kernel_that_does_not_build() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let n = 64usize;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![n], DType::F32));
    let dst = g.output(TensorDesc::new(vec![n], DType::F32));
    for i in 0..100 {
        g.push(Op::Softcap {
            x: if i == 0 { x } else { dst },
            dst,
            cap: 1.0,
            n: n as u32,
        });
    }
    let (xb, db) = (
        be_.alloc(n * 4, BufferUsage::Activations).unwrap(),
        be_.alloc(n * 4, BufferUsage::Activations).unwrap(),
    );
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(x, xb.as_ref());
    bind.bind(dst, db.as_ref());
    let builds = builds_of_a_failing_kernel("softcap", || {
        let why = be_.execute(plan.as_ref(), &bind).unwrap_err().to_string();
        assert!(why.contains("\"softcap\""), "{why}");
    });
    assert_eq!(builds, 1);
}

/// The same for the walk that makes a decode recording, which is then not kept.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_decode_recording_stops_at_the_first_kernel_that_does_not_build() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, nkv, hd) = (2usize, 1usize, 128usize);
    let super::replay::RopeAttention {
        mut g,
        x,
        qw,
        pos,
        kc,
        vc,
        dst,
    } = super::replay::rope_attention(nh, nkv, hd, 1);
    for _ in 0..100 {
        g.push(Op::Softcap {
            x: dst,
            dst,
            cap: 1.0,
            n: (nh * hd) as u32,
        });
    }
    let plan = be_.compile(&g).unwrap();
    let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
    assert!(vk_plan.eligible, "the graph must take the replay path");
    let buf = |bytes: usize| {
        let buffer = be_.alloc(bytes, BufferUsage::Staging).unwrap();
        be_.upload(buffer.as_ref(), &vec![0u8; bytes]).unwrap();
        buffer
    };
    let xb = buf(nh * hd * 4);
    let qwb = buf(hd * 4);
    let pb = buf(4);
    let kcb = buf(nkv * hd * 2);
    let vcb = buf(nkv * hd * 2);
    let db = buf(nh * hd * 4);
    let mut bind = Bindings::new();
    for (id, b) in [
        (x, &xb),
        (qw, &qwb),
        (pos, &pb),
        (kc, &kcb),
        (vc, &vcb),
        (dst, &db),
    ] {
        bind.bind(id, b.as_ref());
    }
    let builds = builds_of_a_failing_kernel("softcap", || {
        let why = be_.execute(plan.as_ref(), &bind).unwrap_err().to_string();
        assert!(why.contains("\"softcap\""), "{why}");
    });
    assert_eq!(builds, 1);
    assert_eq!(be_.decode_recordings(), 0, "the recording was kept");
}

/// A kernel build failure in the trailing `id_log` dispatch hits `close_recording`'s failure arm
/// (every graph op succeeded and earlier watchdog-split segments are already closed), tears down
/// those earlier segments and the recorder without keeping a recording, and leaves the backend
/// able to record and run the next execute cleanly.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_failed_id_log_build_tears_down_earlier_decode_segments_and_recovers() {
    let mut cfg = crate::test_config();
    cfg.kernels
        .vulkan
        .tune
        .pin("submit.initial_dispatches", "1");
    cfg.kernels.vulkan.gpu_pos = true;
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return; // no GPU — self-skip
    };
    assert_eq!(
        be_.decode_submit_cap(),
        1,
        "test requires watchdog splitting so earlier segments exist before close_recording"
    );
    let (nh, nkv, hd) = (2usize, 1usize, 128usize);
    let super::replay::RopeAttention {
        mut g,
        x,
        qw,
        pos,
        kc,
        vc,
        dst,
    } = super::replay::rope_attention(nh, nkv, hd, 1);
    let id = g.output(TensorDesc::new(vec![1], DType::I32));
    g.push(Op::Argmax {
        x: dst,
        dst: id,
        n: (nh * hd) as u32,
        rows: 1,
    });
    let plan = be_.compile(&g).unwrap();
    let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
    assert!(vk_plan.eligible, "the graph must take the replay path");
    let buf = |bytes: usize| {
        let buffer = be_.alloc(bytes, BufferUsage::Staging).unwrap();
        be_.upload(buffer.as_ref(), &vec![0u8; bytes]).unwrap();
        buffer
    };
    let xb = buf(nh * hd * 4);
    let qwb = buf(hd * 4);
    let pb = buf(4);
    let kcb = buf(nkv * hd * 2);
    let vcb = buf(nkv * hd * 2);
    let db = buf(nh * hd * 4);
    let idb = buf(4);
    let mut bind = Bindings::new();
    for (tid, b) in [
        (x, &xb),
        (qw, &qwb),
        (pos, &pb),
        (kc, &kcb),
        (vc, &vcb),
        (dst, &db),
        (id, &idb),
    ] {
        bind.bind(tid, b.as_ref());
    }
    let builds = builds_of_a_failing_kernel("id_log", || {
        let why = be_.execute(plan.as_ref(), &bind).unwrap_err().to_string();
        assert!(
            why.contains("planted build failure of kernel \"id_log\""),
            "{why}"
        );
    });
    assert_eq!(builds, 1);
    assert_eq!(be_.decode_recordings(), 0, "the recording was kept");

    be_.execute(plan.as_ref(), &bind)
        .expect("the next execute must record and run cleanly");
    assert_eq!(be_.decode_recordings(), 1);
}

/// The bench runner leaves at the op that failed too, and not at the end of its segment.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_bench_run_stops_at_the_first_kernel_that_does_not_build() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let y = be_.alloc(64 * 4, BufferUsage::Activations).unwrap();
    let builds = builds_of_a_failing_kernel("softcap", || {
        let ran = crate::bench::run(&be_, 100, |rec, k| {
            // Ops the probe does not reach, so the failure comes in the middle of a segment.
            if k < 50 {
                rec.scale(y.as_ref(), 1.0, 64);
            } else {
                rec.softcap(y.as_ref(), y.as_ref(), 1.0, 64);
            }
            Ok(())
        });
        let why = ran.expect_err("the run must fail").to_string();
        assert!(why.contains("\"softcap\""), "{why}");
    });
    assert_eq!(builds, 1);
}

/// The eager runners (one submit each) return the build's error.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn an_eager_runner_returns_the_error_of_a_failed_build() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let builds = builds_of_a_failing_kernel("rmsnorm", || {
        let why = be_
            .rmsnorm(&[1.0; 64], &[1.0; 64], 1, 64, 1e-6)
            .unwrap_err()
            .to_string();
        assert!(why.contains("\"rmsnorm\""), "{why}");
    });
    assert_eq!(builds, 1);
}

/// The mapped read of a position refuses a buffer too short to hold one, and any read once a wait
/// has failed, when what was submitted may still be writing it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_position_read_refuses_a_short_buffer_and_a_poisoned_backend() {
    let be = VulkanBackend::new().unwrap();
    let short = be.alloc(2, BufferUsage::Staging).unwrap();
    let err = read_pos0(&be, short.as_ref())
        .expect_err("two bytes hold no position")
        .to_string();
    assert!(err.contains("positions buffer holds 2 bytes"), "{err}");

    let positions = be.alloc(4, BufferUsage::Staging).unwrap();
    assert_eq!(read_pos0(&be, positions.as_ref()).unwrap(), 0);
    let lost = be.shared.work_dropped("a planted loss");
    let err = read_pos0(&be, positions.as_ref()).expect_err("poisoned");
    assert_eq!(err.to_string(), lost.to_string());
}

/// [`read_rope_pos`] extracts uniform non-negative strides (`[2, 6, 10, 14]`) and refuses
/// negative or non-uniform row steps.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_rope_read_refuses_non_uniform_and_negative_step_positions() {
    let be = VulkanBackend::new().unwrap();
    let up = |vals: &[i32]| {
        let buf = be.alloc(vals.len() * 4, BufferUsage::Staging).unwrap();
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        be.upload(buf.as_ref(), &bytes).unwrap();
        buf
    };
    let strided = up(&[2, 6, 10, 14]);
    assert_eq!(
        read_rope_pos(&be, strided.as_ref(), 4).unwrap(),
        StaticRopePos { base: 2, step: 4 }
    );
    let non_uniform = up(&[0, 4, 5, 8]);
    let err = read_rope_pos(&be, non_uniform.as_ref(), 4)
        .expect_err("non-uniform step must refuse")
        .to_string();
    assert!(err.contains("non-uniform Op::Rope positions"), "{err}");
    let negative = up(&[4, 2]);
    let err = read_rope_pos(&be, negative.as_ref(), 2)
        .expect_err("negative step must refuse")
        .to_string();
    assert!(
        err.contains("negative or oversized Op::Rope position step"),
        "{err}"
    );
}

/// A small routed-expert graph asking for squared ReLU, and its `gate_exps` tensor.
fn squared_relu_moe_graph() -> (Graph, TensorId) {
    let (ne, n_expert, nff) = (32usize, 4usize, 32usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
    let gate_exps = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let up_exps = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let down_exps = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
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
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: 2,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: Activation::ReluSquared,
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
        ungated: false,
        router_ne: 0,
    });
    (g, gate_exps)
}

/// Install a MoE pager on `be_` that holds `gate`, `n_expert` experts' gate bank, so that a
/// `MoeFfn` reading it takes the paged route.
fn page_gate(be_: &VulkanBackend, gate: &dyn Buffer, n_expert: usize) {
    let slot_bytes = 1024usize;
    // One slot, where a token uses two experts: a refusal that came only after the experts were
    // staged would not be reached, the pager panicking first.
    be_.init_moe_pager(crate::pager::MoePagerLayout {
        n_blocks: n_expert,
        pools: vec![crate::pager::MoePoolSpec {
            role: crate::pager::Role::Gate,
            slot_bytes,
            n_slots: 1,
            host: None,
        }],
        ring_bytes: 0,
    })
    .unwrap();
    be_.register_paged_expert(
        crate::pager::Role::Gate,
        crate::pager::buffer_identity(gate),
        crate::pager::ExpertSource {
            bytes: crate::pager::ExpertBytes::Mmap(std::sync::Arc::new(vec![
                0;
                n_expert * slot_bytes
            ])),
            stride_bytes: slot_bytes,
            layer_base: 0,
        },
        n_expert,
    )
    .unwrap();
}

/// No clamped squared-ReLU kernel exists, so a `swiglu_clamp` beside it is refused by name, on
/// the separate and the fused gate/up form.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn gated_squared_relu_with_a_clamp_is_refused() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (rows, nff) = (2usize, 32usize);
    let mut g = Graph::new();
    let gate = g.input(TensorDesc::new(vec![rows, nff], DType::F32));
    let up = g.input(TensorDesc::new(vec![rows, nff], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nff], DType::F32));
    g.push(Op::GatedAct {
        gate,
        up,
        dst,
        rows: rows as u32,
        nff: nff as u32,
        act: Activation::ReluSquared,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: Some(infr_core::graph::SwigluClamp::PreAct(1.0)),
    });
    refused(
        run_zeroed(&be_, &g, &[]),
        "GatedAct ReluSquared swiglu_clamp unsupported",
    );
    let mut g = Graph::new();
    let gu = g.input(TensorDesc::new(vec![rows, 2 * nff], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nff], DType::F32));
    g.push(Op::GatedActFused {
        gu,
        dst,
        rows: rows as u32,
        nff: nff as u32,
        act: Activation::ReluSquared,
        swiglu_clamp: Some(infr_core::graph::SwigluClamp::PreAct(1.0)),
    });
    refused(
        run_zeroed(&be_, &g, &[]),
        "GatedActFused ReluSquared swiglu_clamp unsupported",
    );
}

/// A lone `Op::MoeRoute` with a router bias, which only one-device backends compute.
fn biased_route() -> Graph {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, 4], DType::F32));
    let router = g.weight(TensorDesc::new(vec![2, 4], DType::F32));
    let router_b = g.weight(TensorDesc::new(vec![2], DType::F32));
    let dst_ids = g.output(TensorDesc::new(vec![1, 1], DType::F32));
    g.push(Op::MoeRoute {
        router_x: x,
        router,
        exp_probs_b: None,
        router_b: Some(router_b),
        dst_ids,
        dst_scores: None,
        ne: 4,
        n_expert: 2,
        n_used: 1,
        gating: infr_core::graph::MoeGating::Softmax,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    });
    g
}

#[test]
fn the_multi_device_check_accepts_router_bias_and_refuses_situ() {
    check_multi_device_fields(&biased_route()).expect("multi-device backends accept router_b");
    check_multi_device_fields(&oai_moe_graph(OAI).0)
        .expect("multi-device backends accept SwigluOai and per-expert biases");
    let situ = oai_moe_graph(OaiMoe {
        act: Activation::Situ {
            beta: 1.0,
            linear_beta: 1.0,
        },
        ..OAI
    })
    .0;
    let e = check_multi_device_fields(&situ)
        .expect_err("Activation::Situ must be refused on multi-device")
        .to_string();
    assert!(
        e.contains("vulkan adapter: multi-device") && e.contains("Activation::Situ"),
        "{e}"
    );
    check_multi_device_fields(&Graph::new()).expect("a graph without any");
}

/// The multi-device backends, over two handles to one device, accept a router bias at compile
/// (while still refusing `Activation::Situ`).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn each_multi_device_backend_accepts_router_bias_and_refuses_situ_at_compile() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    be_.compile(&biased_route()).expect("one device takes it");
    let two = || {
        (0..2)
            .map(|_| VulkanBackend::new().expect("a second handle"))
            .collect::<Vec<_>>()
    };
    let ep = crate::ExpertParallelBackend::new(two(), 2, false).expect("ep");
    let tp = crate::TensorParallelBackend::new(two(), 2, 2, 2, false).expect("tp");
    let pipeline = crate::PipelineBackend::new(two(), vec![0, 1], false).expect("pipeline");
    let situ = oai_moe_graph(OaiMoe {
        act: Activation::Situ {
            beta: 1.0,
            linear_beta: 1.0,
        },
        ..OAI
    })
    .0;
    let backends: [&dyn Backend; 3] = [&ep, &tp, &pipeline];
    for b in backends {
        b.compile(&biased_route())
            .unwrap_or_else(|e| panic!("{} refused a router bias: {e}", b.name()));
        let Err(e) = b.compile(&situ) else {
            panic!("{} compiled Activation::Situ", b.name());
        };
        assert!(
            e.to_string().contains("multi-device") && e.to_string().contains("Activation::Situ"),
            "{}: {e}",
            b.name()
        );
    }
}

/// What a [`oai_moe_graph`] sets beyond `Activation::SwigluOai` experts with every bias.
#[derive(Clone, Copy)]
struct OaiMoe {
    act: Activation,
    gate_b: bool,
    down_b: bool,
    weight_before: bool,
    swiglu_clamp: Option<infr_core::graph::SwigluClamp>,
    down_scale: bool,
    ep_band: bool,
    /// The down bias's length and dtype, where they are not the right ones.
    down_b_shape: Option<(usize, DType)>,
}

const OAI: OaiMoe = OaiMoe {
    act: Activation::SwigluOai,
    gate_b: true,
    down_b: true,
    weight_before: false,
    swiglu_clamp: None,
    down_scale: false,
    ep_band: false,
    down_b_shape: None,
};

fn oai_moe_graph(o: OaiMoe) -> (Graph, TensorId) {
    let (ne, n_expert, nff) = (32usize, 4usize, 32usize);
    let (mut g, gate_exps) = squared_relu_moe_graph();
    let weight = |g: &mut Graph, n: usize, dt: DType| g.weight(TensorDesc::new(vec![n], dt));
    let gate_b = o.gate_b.then(|| weight(&mut g, n_expert * nff, DType::F32));
    let (len, dt) = o.down_b_shape.unwrap_or((n_expert * ne, DType::F32));
    let down_b = o.down_b.then(|| weight(&mut g, len, dt));
    let scale = o.down_scale.then(|| weight(&mut g, n_expert, DType::F32));
    let Some(Op::MoeFfn {
        act,
        gate_exps_b,
        down_exps_b,
        weight_before,
        swiglu_clamp,
        down_scale,
        ep_band,
        ..
    }) = g.ops.first_mut()
    else {
        unreachable!("the base graph is one MoeFfn");
    };
    *act = o.act;
    *gate_exps_b = gate_b;
    *down_exps_b = down_b;
    *weight_before = o.weight_before;
    *swiglu_clamp = o.swiglu_clamp;
    *down_scale = scale;
    *ep_band = o.ep_band.then_some((0, 2));
    (g, gate_exps)
}

/// What resident experts on one device do not compute of the newer fields is refused by name at
/// compile, and what they do compile is what the refusals leave.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn what_one_device_does_not_compute_is_refused_at_compile() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    be_.compile(&oai_moe_graph(OAI).0)
        .expect("resident SwigluOai experts with biases compile");
    let cases = [
        (
            OaiMoe {
                act: Activation::Silu,
                ..OAI
            },
            "gate/up expert biases",
        ),
        (
            OaiMoe {
                weight_before: true,
                ..OAI
            },
            "weight_before",
        ),
        (
            OaiMoe {
                swiglu_clamp: Some(infr_core::graph::SwigluClamp::PreAct(1.0)),
                ..OAI
            },
            "swiglu_clamp with Activation::SwigluOai",
        ),
        (
            OaiMoe {
                down_scale: true,
                ..OAI
            },
            "down_scale with expert biases",
        ),
        (
            OaiMoe {
                ep_band: true,
                ..OAI
            },
            "gate_exps_b must hold 64 f32 values",
        ),
        (
            OaiMoe {
                down_b_shape: Some((64, DType::F32)),
                ..OAI
            },
            "down_exps_b must hold 128 f32 values",
        ),
        (
            OaiMoe {
                down_b_shape: Some((128, DType::F16)),
                ..OAI
            },
            "down_exps_b must hold 128 f32 values",
        ),
    ];
    for (o, want) in cases {
        refused(be_.compile(&oai_moe_graph(o).0).map(drop), want);
    }
    for fused in [false, true] {
        let (rows, nff) = (2usize, 32usize);
        let mut g = Graph::new();
        let gu = g.input(TensorDesc::new(vec![rows, 2 * nff], DType::F32));
        let up = g.input(TensorDesc::new(vec![rows, nff], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows, nff], DType::F32));
        let (rows, nff, act) = (
            rows as u32,
            nff as u32,
            Activation::Situ {
                beta: 1.0,
                linear_beta: 1.0,
            },
        );
        g.push(if fused {
            Op::GatedActFused {
                gu,
                dst,
                rows,
                nff,
                act,
                swiglu_clamp: None,
            }
        } else {
            Op::GatedAct {
                gate: gu,
                up,
                dst,
                rows,
                nff,
                act,
                up_off: 0,
                up_stride: 0,
                gate_stride: 0,
                gate_block_width: 0,
                swiglu_clamp: None,
            }
        });
        refused(be_.compile(&g).map(drop), "no dense Vulkan kernel computes");
    }
}

/// With a MoE pager installed, `Activation::SwigluOai` and the router/expert biases compile
/// cleanly (while mismatched bias lengths under `ep_band` are still refused).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn paged_experts_compile_the_newer_fields() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (g, gate_exps) = oai_moe_graph(OAI);
    let bufs = zeroed(&be_, &g, &[]).unwrap();
    let gate = &bufs.iter().find(|(id, _)| *id == gate_exps).unwrap().1;
    page_gate(&be_, gate.as_ref(), g.desc(gate_exps).shape[0]);
    be_.compile(&g)
        .expect("paged experts compile Activation::SwigluOai and router/expert biases");
    let (ep_g, _) = oai_moe_graph(OaiMoe {
        ep_band: true,
        ..OAI
    });
    refused(
        be_.compile(&ep_g).map(drop),
        "gate_exps_b must hold 64 f32 values",
    );
}

/// [`rope_attention`]'s graph at two heads, the ids its tensors have (`x`, `qw`, `pos`, `kc`,
/// `vc`, `dst`) and a buffer of each one's length.
fn bound_rope_attention(
    be_: &VulkanBackend,
    replayed: bool,
) -> (Graph, [TensorId; 6], Vec<Box<dyn Buffer>>) {
    let mut case = super::replay::rope_attention(2, 1, 128, 4);
    case.g.no_decode_replay = !replayed;
    let ids = [case.x, case.qw, case.pos, case.kc, case.vc, case.dst];
    let usage = [
        BufferUsage::Activations,
        BufferUsage::Weights,
        BufferUsage::Staging,
        BufferUsage::KvCache,
        BufferUsage::KvCache,
        BufferUsage::Activations,
    ];
    let bufs = ids
        .into_iter()
        .zip(usage)
        .map(|(id, usage)| {
            let d = case.g.desc(id);
            let (elems, bytes) = infr_core::decode_spec::block_layout(d.dtype);
            be_.alloc(d.numel() / elems * bytes, usage).unwrap()
        })
        .collect();
    (case.g, ids, bufs)
}

fn bind_all<'a>(ids: &[TensorId], bufs: &[&'a dyn Buffer]) -> Bindings<'a> {
    let mut b = Bindings::new();
    for (&id, &buf) in ids.iter().zip(bufs) {
        b.bind(id, buf);
    }
    b
}

/// A static forward, a replay's first execute and a chain each refuse a bound buffer shorter than
/// its tensor, and no recording is made.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_bound_buffer_shorter_than_its_tensor_is_refused_before_recording() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let short = be_.alloc(1020, BufferUsage::Activations).unwrap();
    for replayed in [false, true] {
        let (g, ids, bufs) = bound_rope_attention(&be_, replayed);
        let mut refs: Vec<&dyn Buffer> = bufs.iter().map(|b| b.as_ref()).collect();
        refs[0] = short.as_ref();
        // Without `dst`, the last id: a refused forward then has nothing to run over `short` with.
        let bind = bind_all(&ids[..5], &refs[..5]);
        let plan = be_.compile(&g).unwrap();
        let refused = |why: String| {
            assert!(
                why.ends_with("holds 1024 bytes, and its buffer 1020"),
                "{why}"
            );
        };
        let (res, grids) =
            crate::recorder::capture_test_grids(|| be_.execute(plan.as_ref(), &bind));
        refused(res.unwrap_err().to_string());
        assert!(grids.is_empty(), "recorded before the refusal: {grids:?}");
        // Before any forward has recorded: a chain over a recording declines a rebound buffer
        // without reaching its own check.
        if replayed {
            let chain = be_.execute_chain(plan.as_ref(), &bind, 1);
            refused(chain.unwrap_err().to_string());
        }
        // The same capture sees a forward that runs.
        refs[0] = bufs[0].as_ref();
        let fits = bind_all(&ids, &refs);
        let (res, grids) =
            crate::recorder::capture_test_grids(|| be_.execute(plan.as_ref(), &fits));
        res.unwrap();
        assert!(!grids.is_empty(), "the capture saw no dispatch");
    }
    // The replayed arm's one recording is the one its fitting forward made.
    assert_eq!(be_.decode_recordings(), 1);
}

/// A recording is not replayed once a buffer it was made over is shorter: the same handle and
/// offset with another length is another binding.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_recording_is_not_replayed_over_a_buffer_that_became_shorter() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (g, ids, bufs) = bound_rope_attention(&be_, true);
    let mut x = be_
        .make_buf(1024, crate::Location::GpuOnly, "bound x")
        .unwrap();
    let pos = bufs[2].as_ref();
    be_.upload(pos, &0i32.to_le_bytes()).unwrap();
    let plan = be_.compile(&g).unwrap();
    let run = |x: &dyn Buffer| {
        let mut refs: Vec<&dyn Buffer> = bufs.iter().map(|b| b.as_ref()).collect();
        refs[0] = x;
        be_.execute(plan.as_ref(), &bind_all(&ids, &refs))
    };
    run(&x).unwrap();
    assert_eq!(be_.decode_recordings(), 1);
    x.size = 1020;
    let why = run(&x).unwrap_err().to_string();
    assert!(
        why.ends_with("holds 1024 bytes, and its buffer 1020"),
        "{why}"
    );
    x.size = 1024;
}

/// A buffer another backend allocated is refused, on the same device too.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_buffer_of_another_vulkan_backend_is_refused() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let other = VulkanBackend::new().unwrap();
    let theirs = other.alloc(1024, BufferUsage::Activations).unwrap();
    let (g, ids, bufs) = bound_rope_attention(&be_, false);
    let mut refs: Vec<&dyn Buffer> = bufs.iter().map(|b| b.as_ref()).collect();
    refs[0] = theirs.as_ref();
    let plan = be_.compile(&g).unwrap();
    let why = be_
        // `dst` stays unbound here too, so nothing can run over the foreign buffer.
        .execute(plan.as_ref(), &bind_all(&ids[..5], &refs[..5]))
        .unwrap_err()
        .to_string();
    assert!(
        why.ends_with("is bound to another backend's buffer"),
        "{why}"
    );
}

/// With a dense pager installed, a short weight is refused where no op reads it from the pager:
/// a `Linear`'s that the pager does not know, and one it streams, read by an op that takes its
/// buffer.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_short_weight_is_refused_beside_an_installed_pager() {
    use crate::pager::{DenseBytes, DensePagerLayout, DensePoolSpec, DenseSource};
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (g, ids, bufs) = bound_rope_attention(&be_, false);
    let bytes = g.desc(ids[1]).numel() * 4;
    let stride = crate::linear::dense_stream_slot_stride(DType::F32, bytes);
    be_.init_dense_pager(DensePagerLayout {
        pools: vec![DensePoolSpec {
            dtype: DType::F32,
            slot_bytes: stride,
            n_slots: 1,
            n_blocks: 1,
            host: None,
        }],
        ring_bytes: 2 * stride,
    })
    .unwrap();
    let streamed = be_.alloc(4, BufferUsage::Weights).unwrap();
    let data: std::sync::Arc<dyn AsRef<[u8]> + Send + Sync> = std::sync::Arc::new(vec![0; bytes]);
    be_.register_dense_stream(
        0,
        crate::pager::buffer_identity(streamed.as_ref()),
        DenseSource {
            bytes: DenseBytes::Mmap(vec![data]),
            block_id: 0,
        },
    )
    .unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut refs: Vec<&dyn Buffer> = bufs.iter().map(|b| b.as_ref()).collect();
    refs[1] = streamed.as_ref();
    // Each arm leaves `dst` unbound, so nothing can run over the short weight.
    let why = be_
        .execute(plan.as_ref(), &bind_all(&ids[..5], &refs[..5]))
        .unwrap_err()
        .to_string();
    assert!(why.ends_with("holds 512 bytes, and its buffer 4"), "{why}");

    let mut linear = Graph::new();
    let x = linear.input(TensorDesc::new(vec![32], DType::F32));
    let weight = linear.weight(TensorDesc::new(vec![32 * 8], DType::F32));
    let dst = linear.output(TensorDesc::new(vec![8], DType::F32));
    linear.push(Op::Linear {
        x,
        weight,
        dst,
        m: 1,
        in_f: 32,
        out_f: 8,
        w_off: 0,
    });
    let xb = be_.alloc(128, BufferUsage::Activations).unwrap();
    let unknown = be_.alloc(4, BufferUsage::Weights).unwrap();
    let plan = be_.compile(&linear).unwrap();
    let bind = bind_all(&[x, weight], &[xb.as_ref(), unknown.as_ref()]);
    let why = be_.execute(plan.as_ref(), &bind).unwrap_err().to_string();
    assert!(why.ends_with("holds 1024 bytes, and its buffer 4"), "{why}");
}

/// A `DISPATCH_BASE` twin pipeline build that fails during a cut dispatch returns an `Err` from
/// the forward without panicking or leaking pools, and leaves the backend able to cut and finish
/// the next forward cleanly.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_failed_dispatch_base_twin_build_fails_the_forward_and_not_the_next() {
    let (rows, kv_len, nh, nkv, hd) = (448usize, 2000usize, 16usize, 8usize, 128usize);
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.push_desc = false;
    cfg.kernels.vulkan.tune = infr_core::config::tune::TuneMap {
        entries: infr_core::config::tune::parse_list("submit.budget_ms=1,submit.prior_gflops=1")
            .expect("tune list"),
    };
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return; // no GPU — self-skip
    };

    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F16));
    let kc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let attn_out = g.internal(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst: attn_out,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0,
        mask: AttnMask::Canvas { lo: 0 },
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    g.push(Op::Softcap {
        x: attn_out,
        dst,
        cap: 1.0,
        n: (rows * nh * hd) as u32,
    });

    let qb = be_
        .alloc(rows * nh * hd * 2, BufferUsage::Activations)
        .unwrap();
    let kcb = be_
        .alloc(kv_len * nkv * hd * 2, BufferUsage::KvCache)
        .unwrap();
    let vcb = be_
        .alloc(kv_len * nkv * hd * 2, BufferUsage::KvCache)
        .unwrap();
    let db = be_
        .alloc(rows * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(q, qb.as_ref());
    bind.bind(kc, kcb.as_ref());
    bind.bind(vc, vcb.as_ref());
    bind.bind(dst, db.as_ref());

    let before_freed = crate::TEST_TRANSIENTS_FREED.with(std::cell::Cell::get);
    let fail = crate::TwinBuildFailGuard::set();
    let failed = be_.execute(plan.as_ref(), &bind);
    drop(fail);

    let why = failed
        .expect_err("the forward must fail on twin build error")
        .to_string();
    assert!(
        why.contains("DISPATCH_BASE twin of kernel"),
        "unexpected error: {why}"
    );
    assert_eq!(be_.work_splits(), 0, "a failed twin build must not split");
    assert_eq!(
        be_.segment_cuts().work,
        0,
        "a failed twin build must not submit"
    );
    assert_eq!(
        crate::TEST_TRANSIENTS_FREED.with(std::cell::Cell::get),
        before_freed + 1,
        "transient pools must be freed when the forward aborts"
    );
    assert_eq!(
        be_.shared.cmd_pools.idle(),
        be_.shared.cmd_pools.live(),
        "command buffer leaked on twin-build failure"
    );

    be_.execute(plan.as_ref(), &bind)
        .expect("the next forward must build its twin and run");
    assert!(be_.work_splits() > 0, "the recovery forward was not cut");
    assert!(
        be_.segment_cuts().work > 0,
        "the recovery forward did not submit work cuts"
    );
    assert_eq!(be_.shared.cmd_pools.idle(), be_.shared.cmd_pools.live());
}
