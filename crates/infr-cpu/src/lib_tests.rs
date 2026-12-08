thread_local! {
    /// The dispatching thread's placement as `execute` saw it once it had placed itself:
    /// what the placement tests read to see the walk ran placed.
    pub(crate) static EXEC_PLACEMENT: std::cell::Cell<Option<infr_plat::cpu::Placement>> =
        const { std::cell::Cell::new(None) };
}
use super::test_util::det_quant_rows;
use super::*;
use crate::kernels::{vec_dot_q4k, vec_dot_q5k, vec_dot_q6k};
use infr_core::graph::MoeGating;
use infr_core::tensor::TensorDesc;

/// One owned buffer bound to `Op::Mla`'s `k_cache` and to a weight it reads is refused by
/// name: the op holds the cache's lock while it reads `wk_b` and `wv_b`, so the second lock on
/// the same mutex would hang with no message.
#[test]
fn mla_refuses_one_owned_buffer_bound_to_the_cache_and_a_weight() {
    super::test_util::within(|| {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![1, 8], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![2, 8], DType::F32));
        let wk_b = g.weight(TensorDesc::new(vec![1, 4, 4], DType::F32));
        let wv_b = g.weight(TensorDesc::new(vec![1, 4, 4], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1, 4], DType::F32));
        g.push(Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows: 1,
            kv_len: 2,
            n_head: 1,
            q_head_dim: 8,
            kv_lora_rank: 4,
            qk_nope_dim: 4,
            qk_rope_dim: 4,
            v_head_dim: 4,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 1,
            theta: 1e4,
            freq_factors: None,
            key_bias: None,
        });
        let be = CpuBackend::new();
        let alloc = |n: usize| be.alloc(n * 4, BufferUsage::Activations).unwrap();
        let (qb, shared, wvb, yb) = (alloc(8), alloc(16), alloc(16), alloc(4));
        let mut bind = Bindings::new();
        bind.bind(q, qb.as_ref());
        bind.bind(k_cache, shared.as_ref());
        bind.bind(wk_b, shared.as_ref());
        bind.bind(wv_b, wvb.as_ref());
        bind.bind(dst, yb.as_ref());
        let plan = be.compile(&g).unwrap();
        let msg = super::test_util::panic_of(|| {
            let _ = be.execute(plan.as_ref(), &bind);
        })
        .expect("the doubly bound cache was not refused");
        assert!(
            msg.contains("Op::Mla: k_cache and wk_b are bound to the same owned buffer"),
            "{msg}"
        );
    })
}

/// B133: with `general.alignment` below 4 an F32 or I32 tensor can start at an address that is
/// not 4-aligned; reading it must decode, not panic in a cast.
#[test]
fn misaligned_tensor_bytes_decode() {
    let want = [1.5f32, -2.0, 3.25];
    let mut buf = vec![0u8; size_of_val(&want) + 4];
    let start = (1..4)
        .find(|&o| !(buf.as_ptr() as usize + o).is_multiple_of(4))
        .unwrap();
    let end = start + size_of_val(&want);
    for (i, v) in want.iter().enumerate() {
        buf[start + 4 * i..start + 4 * (i + 1)].copy_from_slice(&v.to_le_bytes());
    }
    assert_eq!(bytes_to_f32(&buf[start..end], DType::F32), want);
    assert_eq!(&*f32_row(&buf[start..end]), &want[..]);
    for (i, v) in [7i32, -1, 3].iter().enumerate() {
        buf[start + 4 * i..start + 4 * (i + 1)].copy_from_slice(&v.to_le_bytes());
    }
    assert_eq!(bytes_to_f32(&buf[start..end], DType::I32), [7.0, -1.0, 3.0]);
}

/// `Op::AttnTemp` against an f64 reference of `llm_graph_input_attn_temp`'s factor, out of
/// place and in place, on every shared case. Within a few f32 roundings: the factor and the
/// product are each rounded once, and the logarithm is the correctly rounded f32 one.
#[test]
fn attn_temp_matches_the_reference_factor() {
    let be = CpuBackend::new();
    for case in infr_testkit::attn_temp_cases() {
        infr_testkit::check_attn_temp(&be, case, f64::ln, 5e-7);
    }
}

// Naive serial reference: a byte-for-byte copy of the ORIGINAL shift-register conv loop. The
// parallel `conv1d_silu` must reproduce both `out` and the rebuilt `state` exactly.
fn conv1d_silu_ref(
    xs: &[f32],
    ws: &[f32],
    st: &mut [f32],
    rr: usize,
    cc: usize,
    kk: usize,
    silu: bool,
) -> Vec<f32> {
    let mut out = vec![0f32; rr * cc];
    for t in 0..rr {
        let xt = &xs[t * cc..t * cc + cc];
        for ch in 0..cc {
            let mut acc = 0f32;
            for j in 0..kk - 1 {
                acc += st[j * cc + ch] * ws[ch * kk + j];
            }
            acc += xt[ch] * ws[ch * kk + (kk - 1)];
            out[t * cc + ch] = if silu {
                acc / (1.0 + math::exp(-acc))
            } else {
                acc
            };
        }
        for j in 0..kk.saturating_sub(2) {
            for ch in 0..cc {
                st[j * cc + ch] = st[(j + 1) * cc + ch];
            }
        }
        if kk >= 2 {
            for ch in 0..cc {
                st[(kk - 2) * cc + ch] = xt[ch];
            }
        }
    }
    out
}

/// Deterministic pseudo-random pattern (no RNG) for the conv tests: a hashed ramp in [-1, 1).
fn conv_pat(seed: usize, i: usize) -> f32 {
    let h = (i
        .wrapping_mul(2654435761)
        .wrapping_add(seed.wrapping_mul(40503)))
        & 0xffff;
    (h as f32 / 32768.0) - 1.0
}

// `conv1d_silu` (the parallel `causal_conv`) must be BIT-IDENTICAL (exact f32 equality) to the
// naive serial reference for BOTH the output and the rebuilt state, across a matrix of
// (rows, kernel, channels) that spans: real-prefill sizes, decode (rr==1), rr == kk-1, a case
// with rr < kk-1 (rebuild reads leftover old state), kk==1 (no history), kk==2, small channel
// counts, and row counts that split across the pool's tasks.
#[test]
fn conv1d_silu_bit_identical_to_serial() {
    let pat = conv_pat;
    let be = CpuBackend::new();
    let pool = be.pool();
    for &(rr, kk) in &[
        (8usize, 4usize),
        (1, 4),
        (3, 4),
        (16, 4),
        (5, 1),
        (2, 2),
        (2, 4),
    ] {
        for cc in [40usize, 512] {
            let km1 = kk - 1;
            let xs: Vec<f32> = (0..rr * cc).map(|i| pat(1, i)).collect();
            let ws: Vec<f32> = (0..cc * kk).map(|i| pat(2, i)).collect();
            let st0: Vec<f32> = (0..km1 * cc).map(|i| pat(3, i)).collect();

            let mut st_ref = st0.clone();
            let out_ref = conv1d_silu_ref(&xs, &ws, &mut st_ref, rr, cc, kk, true);

            let mut st_par = st0.clone();
            let mut out_par = vec![f32::NAN; rr * cc];
            conv1d_silu(pool, &xs, &ws, &mut st_par, &mut out_par, rr, cc, kk);

            assert_eq!(
                out_par, out_ref,
                "output mismatch at rr={rr} kk={kk} cc={cc}"
            );
            assert_eq!(
                st_par, st_ref,
                "rebuilt state mismatch at rr={rr} kk={kk} cc={cc}"
            );
        }
    }
}

// `short_conv` must be BIT-IDENTICAL to the composition it fuses — `B ⊙ X`, the serial
// activation-free conv, then `C ⊙` — for the output and the advanced history, over LFM3's
// kernel width and the edge shapes of the test above: decode (rr==1), rr < kk-1 (the history
// shift reads old rows), kk==1 and kk==2, and a row count that splits across the pool's tasks.
#[test]
fn short_conv_bit_identical_to_composition() {
    let be = CpuBackend::new();
    let pool = be.pool();
    for &(rr, kk) in &[
        (1usize, 7usize),
        (3, 7),
        (6, 7),
        (64, 7),
        (8, 4),
        (5, 1),
        (2, 2),
    ] {
        for cc in [40usize, 512] {
            let km1 = kk - 1;
            let bcx: Vec<f32> = (0..rr * 3 * cc).map(|i| conv_pat(1, i)).collect();
            let ws: Vec<f32> = (0..cc * kk).map(|i| conv_pat(2, i)).collect();
            let st0: Vec<f32> = (0..km1 * cc).map(|i| conv_pat(3, i)).collect();

            let bx: Vec<f32> = (0..rr * cc)
                .map(|i| bcx[(i / cc) * 3 * cc + i % cc] * bcx[(i / cc) * 3 * cc + 2 * cc + i % cc])
                .collect();
            let mut st_ref = st0.clone();
            let mut out_ref = conv1d_silu_ref(&bx, &ws, &mut st_ref, rr, cc, kk, false);
            for (i, o) in out_ref.iter_mut().enumerate() {
                *o *= bcx[(i / cc) * 3 * cc + cc + i % cc];
            }

            let mut st = st0.clone();
            let mut out = vec![f32::NAN; rr * cc];
            short_conv(pool, &bcx, &ws, &mut st, &mut out, rr, cc, kk);

            assert_eq!(out, out_ref, "output mismatch at rr={rr} kk={kk} cc={cc}");
            assert_eq!(st, st_ref, "history mismatch at rr={rr} kk={kk} cc={cc}");
        }
    }
}

// Naive serial reference: a byte-for-byte copy of the ORIGINAL DeltaNet scan nest (loop order
// `for t { for h }`). The parallel `deltanet_scan` (loop order `for h (parallel) { for t }`)
// must reproduce both `out` and the mutated state EXACTLY.
#[allow(clippy::too_many_arguments)]
fn deltanet_scan_ref(
    qf: &[f32],
    kf: &[f32],
    vf: &[f32],
    bf: &[f32],
    af: &[f32],
    acoef: &[f32],
    dtb: &[f32],
    st: &mut [f32],
    rr: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0f32; rr * nv * vd];
    let qscale = 1.0 / (kd as f32).sqrt();
    let l2 = |slice: &[f32]| -> f32 { (slice.iter().map(|x| x * x).sum::<f32>() + eps).sqrt() };
    for t in 0..rr {
        let (qb, vb, bb) = (t * nk * kd, t * nv * vd, t * nv);
        for h in 0..nv {
            let kh_idx = h % nk;
            let mut qh = qf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
            let mut kh = kf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
            let vh = &vf[vb + h * vd..vb + h * vd + vd];
            let qn = l2(&qh);
            let kn = l2(&kh);
            for x in qh.iter_mut() {
                *x = *x / qn * qscale;
            }
            for x in kh.iter_mut() {
                *x /= kn;
            }
            let beta = 1.0 / (1.0 + math::exp(-bf[bb + h]));
            let sp = {
                let z = af[bb + h] + dtb[h];
                z.max(0.0) + math::ln_1p(math::exp(-z.abs()))
            };
            let decay = math::exp(acoef[h] * sp);
            let sh = &mut st[h * kd * vd..(h + 1) * kd * vd];
            for x in sh.iter_mut() {
                *x *= decay;
            }
            let mut kv = vec![0f32; vd];
            for kk in 0..kd {
                let kkv = kh[kk];
                let row = &sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    kv[d] += kkv * row[d];
                }
            }
            let delta: Vec<f32> = (0..vd).map(|d| (vh[d] - kv[d]) * beta).collect();
            for kk in 0..kd {
                let kkv = kh[kk];
                let row = &mut sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    row[d] += kkv * delta[d];
                }
            }
            let oh = &mut out[vb + h * vd..vb + h * vd + vd];
            for kk in 0..kd {
                let qv = qh[kk];
                let row = &sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    oh[d] += qv * row[d];
                }
            }
        }
    }
    out
}

// The head-parallel `deltanet_scan` must be BIT-IDENTICAL (exact f32 equality) to the naive
// serial reference for BOTH the output and the mutated state, across a matrix of
// (rows, n_vhead, n_khead, head_k, head_v) that spans: decode (rr==1) and prefill (rr>1),
// GQA (nk < nv) and nk==nv, small dims, and a large multi-head case that forces the pool's
// multi-task path (nv=16, kd=vd=128).
#[test]
fn deltanet_scan_bit_identical_to_serial() {
    // Deterministic pseudo-random pattern (no RNG): a cheap hashed ramp in [-1, 1).
    let pat = |seed: usize, i: usize| -> f32 {
        let h = (i
            .wrapping_mul(2654435761)
            .wrapping_add(seed.wrapping_mul(40503)))
            & 0xffff;
        (h as f32 / 32768.0) - 1.0
    };
    let be = CpuBackend::new();
    let pool = be.pool();
    let eps = 1e-6f32;
    for &(rr, nv, nk, kd, vd) in &[
        (1usize, 8usize, 2usize, 16usize, 16usize), // decode, GQA
        (4, 8, 2, 16, 16),                          // prefill, GQA
        (7, 16, 4, 32, 32),                         // prefill, GQA
        (3, 4, 4, 16, 16),                          // nk == nv
        (1, 4, 4, 32, 32),                          // decode, nk == nv
        (5, 16, 16, 128, 128),                      // large, multi-task, nk == nv
        (6, 16, 4, 128, 128),                       // large, multi-task, GQA
    ] {
        let qf: Vec<f32> = (0..rr * nk * kd).map(|i| pat(1, i)).collect();
        let kf: Vec<f32> = (0..rr * nk * kd).map(|i| pat(2, i)).collect();
        let vf: Vec<f32> = (0..rr * nv * vd).map(|i| pat(3, i)).collect();
        let bf: Vec<f32> = (0..rr * nv).map(|i| pat(4, i)).collect();
        let af: Vec<f32> = (0..rr * nv).map(|i| pat(5, i)).collect();
        let acoef: Vec<f32> = (0..nv).map(|i| pat(6, i)).collect();
        let dtb: Vec<f32> = (0..nv).map(|i| pat(7, i)).collect();
        let st0: Vec<f32> = (0..nv * kd * vd).map(|i| pat(8, i)).collect();

        let mut st_ref = st0.clone();
        let out_ref = deltanet_scan_ref(
            &qf,
            &kf,
            &vf,
            &bf,
            &af,
            &acoef,
            &dtb,
            &mut st_ref,
            rr,
            nv,
            nk,
            kd,
            vd,
            eps,
        );

        let mut st_par = st0.clone();
        let out_par = deltanet_scan(
            pool,
            &qf,
            &kf,
            &vf,
            &bf,
            &af,
            &acoef,
            &dtb,
            &mut st_par,
            rr,
            nv,
            nk,
            kd,
            vd,
            eps,
        );

        assert_eq!(
            out_par, out_ref,
            "output mismatch at rr={rr} nv={nv} nk={nk} kd={kd} vd={vd}"
        );
        assert_eq!(
            st_par, st_ref,
            "state mismatch at rr={rr} nv={nv} nk={nk} kd={kd} vd={vd}"
        );
    }
}

// #1: `sample_token` must not panic when top_k == 0 (the "disable top-k" sentinel) and must
// return a valid in-range token. Regression for the `select_nth_unstable_by(k - 1)` underflow.
#[test]
fn sample_top_k_zero_no_panic() {
    let logits = [0.1f32, 3.0, 0.2, 2.0, 0.05];
    // top_k == 0 => no truncation. Greedy-ish draw (u≈0) should land on the argmax (index 1).
    let tok = sample_token(&logits, 0.0, 0, 1.0, 1.0);
    assert!((tok as usize) < logits.len(), "token {tok} out of range");
    assert_eq!(tok, 1, "u≈0 with full softmax picks the max-logit index");
    // u≈1 walks the CDF to the last (sorted) entry — still a valid index.
    let tok_hi = sample_token(&logits, 0.999_999, 0, 1.0, 1.0);
    assert!((tok_hi as usize) < logits.len());
}

/// A NaN router score must not panic the group-limited (DeepSeek) routing: both of its sorts
/// compared with `partial_cmp(..).unwrap()`, which panics on the first NaN pair. A NaN router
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
            down_scale: None,
            fused_gate_up: true,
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

/// Equal logits are taken in index order: a uniform draw walking the CDF of a flat row picks
/// the token whose index it lands on, with or without a top-k cut. Turns red if the order of
/// ties is left to the unstable sorts.
#[test]
fn sample_token_breaks_ties_by_index() {
    let logits = vec![0.5f32; 300];
    for (top_k, n) in [(0usize, 300usize), (40, 40)] {
        for j in 0..n {
            let u = (j as f32 + 0.5) / n as f32;
            assert_eq!(
                sample_token(&logits, u, top_k, 1.0, 1.0),
                j as u32,
                "top_k {top_k}"
            );
        }
    }
}

/// A NaN logit must not panic the sampler: its comparator once called NaN "equal" to
/// everything, which is not a total order, and the selection then panicked.
#[test]
fn sample_token_survives_nan_logits() {
    let mut rng = rngr::XorShift64::new(rngr::GOLDEN_GAMMA);
    for n in [600usize, 1590, 3000] {
        for every in [2usize, 3, 5] {
            let logits: Vec<f32> = (0..n)
                .map(|i| {
                    let x = rng.next_f32();
                    if i % every == 0 {
                        f32::NAN
                    } else {
                        x * 10.0
                    }
                })
                .collect();
            for k in [0usize, 1, 24, 40, 64] {
                assert!((sample_token(&logits, 0.5, k, 0.8, 0.95) as usize) < n);
            }
        }
    }
}

// #1: top_k == 0 (no truncation) and top_k == len must agree — both consider every logit.
#[test]
fn sample_top_k_zero_equals_full_k() {
    let logits = [1.0f32, 5.0, 2.0, 4.0, 3.0, 0.5];
    for &u in &[0.0f32, 0.25, 0.5, 0.75, 0.999] {
        let a = sample_token(&logits, u, 0, 0.8, 0.95);
        let b = sample_token(&logits, u, logits.len(), 0.8, 0.95);
        assert_eq!(a, b, "top_k==0 must match top_k==len at u={u}");
    }
}

// #1: a normal top_k >= 1 still truncates and returns a valid token (path unchanged).
#[test]
fn sample_top_k_truncates() {
    let logits = [0.0f32, 9.0, 1.0, 8.0, 2.0];
    let tok = sample_token(&logits, 0.0, 2, 1.0, 1.0);
    // Only indices {1,3} survive top_k=2; u≈0 picks the larger (index 1).
    assert_eq!(tok, 1);
}

// #2: `cached_weight` keys on (buffer uid, dtype). Same key returns the CACHED value (even if
// the bytes changed — proves it dedups); a key differing in uid or dtype MISSES and dequants
// fresh.
#[test]
fn cached_weight_keys_on_uid_and_dtype() {
    let be = CpuBackend::new();
    let a = [1.0f32, 2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>();
    let key = (7u64, DType::F32);
    let w1 = be.cached_weight(key, &a);
    assert_eq!(&**w1, &[1.0, 2.0]);

    // Same key, DIFFERENT bytes => returns the cached f32 (not re-dequantized).
    let b = [9.0f32, 9.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>();
    let w2 = be.cached_weight(key, &b);
    assert_eq!(&**w2, &[1.0, 2.0], "same key must hit the cache");

    // Same uid but a DIFFERENT dtype => distinct key => fresh dequant (no collision).
    let c: Vec<u8> = [3i32, 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    let w3 = be.cached_weight((7, DType::I32), &c);
    assert_eq!(
        &**w3,
        &[3.0, 4.0],
        "different dtype must miss and dequant fresh"
    );

    // A different buffer (uid) with the same dtype is a distinct weight => fresh dequant.
    let d = [7.0f32, 8.0, 9.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>();
    let w4 = be.cached_weight((8, DType::F32), &d);
    assert_eq!(
        &**w4,
        &[7.0, 8.0, 9.0],
        "different uid must miss and dequant fresh"
    );
}

/// The property every derived-data cache in this backend now keys on: a buffer's `uid` is never
/// handed out twice, INCLUDING to a buffer that reuses a freed one's address. Freeing an
/// allocation and immediately re-allocating the same size is the shape a serve model reload
/// takes, and an allocator frequently returns the very same address for it — which is exactly
/// how an address-keyed `weight_cache`/`repack_cache` entry could be returned for a different
/// weight. The address may repeat here (that is not asserted, it is allocator-dependent); the
/// uid may not.
#[test]
fn buffer_uids_are_never_reused() {
    let be = CpuBackend::new();
    let first = be.alloc(4096, BufferUsage::Weights).expect("alloc");
    let first_uid = cpu_buf(first.as_ref()).uid;
    drop(first);
    let second = be.alloc(4096, BufferUsage::Weights).expect("alloc");
    assert_ne!(
        cpu_buf(second.as_ref()).uid,
        first_uid,
        "a uid was reused after the first buffer was freed"
    );
    // Two live buffers never collide either.
    let third = be.alloc(4096, BufferUsage::Weights).expect("alloc");
    assert_ne!(cpu_buf(third.as_ref()).uid, cpu_buf(second.as_ref()).uid);
}

/// `kernels.cpu.repack_mb` is the Q4_K/Q6_K repack caches' byte budget, in MiB, and BOTH
/// caches take it off the same field of the backend's own `Config` — no environment, so two
/// backends in one process can carry different budgets. The shipped default is still 4096 MiB;
/// what the number then DOES (insert vs. build-transient) is `repack::cache_insert_if_absent`'s
/// own test.
#[test]
fn repack_budget_comes_off_the_config() {
    assert_eq!(Config::default().kernels.cpu.repack_mb, 4096);
    let dflt = CpuBackend::new_with(Arc::new(Config::default()));
    assert_eq!(dflt.repack_budget_bytes(), 4096 * 1024 * 1024);

    let mut cfg = Config::default();
    cfg.kernels.cpu.repack_mb = 3;
    let small = CpuBackend::new_with(Arc::new(cfg));
    assert_eq!(small.repack_budget_bytes(), 3 * 1024 * 1024);
    // Independent values, live at the same time — the thing a process-wide env read could not do.
    assert_eq!(dflt.repack_budget_bytes(), 4096 * 1024 * 1024);
}

/// One RoPE frequency table per `(theta, rope_dim)` for the backend's life, holding exactly
/// [`math::rope_freqs`]' values. Turns red if `rope_freqs` builds a fresh table per call (the
/// per-op `powf` cost a one-row decode never amortizes).
#[test]
fn rope_freqs_are_built_once_per_shape() {
    let be = CpuBackend::new_with(Arc::new(Config::default()));
    let a = be.rope_freqs(10_000.0, 128);
    assert_eq!(&a[..], &math::rope_freqs(10_000.0, 128)[..]);
    assert!(Arc::ptr_eq(&a, &be.rope_freqs(10_000.0, 128)));
    let other_theta = be.rope_freqs(1_000_000.0, 128);
    assert_eq!(&other_theta[..], &math::rope_freqs(1_000_000.0, 128)[..]);
    assert!(!Arc::ptr_eq(&a, &other_theta));
    assert_eq!(be.rope_freqs(10_000.0, 64).len(), 32);
}

/// The packed prefill Linear writes the row-major output directly, with an `out_f % 8` tail
/// on the per-row kernels: every element must be the single-token kernel's bits, for every
/// dtype it takes, every token tile (`kernels.cpu.packed_tile`, unset and each width), a
/// token count that is not a whole number of any width's tiles, and a scratch group reused
/// across calls of different widths (it must not leak the previous call's rows).
#[cfg(target_arch = "x86_64")]
#[test]
fn linear_packed_matches_the_single_token_kernels_bitwise() {
    let (out_f, m) = (20usize, 2 * repack::MAX_TILE_TOKENS + 1);
    assert!(out_f % 8 != 0);
    assert!(repack::PackedTile::ALL
        .iter()
        .all(|t| m > t.tokens() && m % t.tokens() != 0));
    for tile in std::iter::once(None).chain(repack::PackedTile::ALL.map(Some)) {
        // One backend per tile, so its pool threads' scratch groups serve every call below.
        let mut cfg = Config::default();
        cfg.kernels.cpu.packed_tile = tile;
        let be = CpuBackend::new_with(Arc::new(cfg));
        for (dt, in_f) in [
            (DType::Q4K, 512usize),
            (DType::Q4K, 256),
            (DType::Q4K, 768),
            (DType::Q5K, 512),
            (DType::Q5K, 256),
            (DType::Q6K, 512),
        ] {
            if !linear_packed_ok::<false>(dt, in_f, out_f, m) {
                // Only AVX-512 VNNI hosts take this route; others run the per-row kernels,
                // which `linear_prefill_matches_the_single_token_kernels_bitwise` covers.
                eprintln!("SKIP linear_packed: this CPU lacks AVX-512BW + AVX-512 VNNI");
                return;
            }
            let nb = in_f / 256;
            let w = match dt {
                DType::Q4K => det_quant_rows(out_f, nb, 144, &[0, 2], in_f as u64),
                DType::Q5K => det_quant_rows(out_f, nb, 176, &[0, 2], in_f as u64),
                _ => det_quant_rows(out_f, nb, 210, &[208], in_f as u64),
            };
            let x: Vec<f32> = (0..m * in_f)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
                .collect();
            let q8s: Vec<Q8> = x.chunks(in_f).map(quantize_q8).collect();
            let mut out = vec![f32::NAN; m * out_f];
            be.linear_packed::<false>(dt, &w, in_f, out_f, &q8s, &mut out);
            let bpr = w.len() / out_f;
            for o in 0..out_f {
                let row = &w[o * bpr..(o + 1) * bpr];
                for (r, q8) in q8s.iter().enumerate() {
                    let want = match dt {
                        DType::Q4K => vec_dot_q4k::<false>(row, q8, in_f),
                        DType::Q5K => vec_dot_q5k::<false>(row, q8, in_f),
                        _ => vec_dot_q6k::<false>(row, q8, in_f),
                    };
                    let got = out[r * out_f + o];
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{dt:?} in_f={in_f} tile {tile:?} o={o} r={r}: got {got}, want {want}"
                    );
                }
            }
        }
    }
}

/// A causal prefill `Op::Attention` of `rows` query rows at position `pos` over an f16 K/V
/// cache, through `execute` on `be` inside a rayon pool of `threads` (which sizes the spin
/// pool), returning its `[rows, n_head * head_dim]` output.
fn run_attention(be: CpuBackend, threads: usize, rows: usize, pos: usize) -> Vec<f32> {
    let (nh, nkv, hd) = (4usize, 2usize, 64usize);
    let kv_len = pos + rows;
    let q: Vec<f32> = (0..rows * nh * hd)
        .map(|i| ((i * 31 % 97) as f32 - 48.0) / 40.0)
        .collect();
    let kv = |seed: usize| -> Vec<u8> {
        (0..kv_len * nkv * hd)
            .flat_map(|i| {
                let v = ((i * 17 + seed) % 89) as f32 / 30.0 - 1.4;
                half::f16::from_f32(v).to_le_bytes()
            })
            .collect()
    };
    let mut g = Graph::new();
    let qi = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    let ki = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
    let vi = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
    let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    g.push(Op::Attention {
        q: qi,
        k_cache: ki,
        v_cache: vi,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let up = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let (qb, kb, vb) = (up(&f32_bytes(&q)), up(&kv(3)), up(&kv(11)));
    let ob = be
        .alloc(rows * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let mut b = Bindings::new();
    b.bind(qi, qb.as_ref());
    b.bind(ki, kb.as_ref());
    b.bind(vi, vb.as_ref());
    b.bind(dst, ob.as_ref());
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(|| be.execute(be.compile(&g).unwrap().as_ref(), &b).unwrap());
    let mut bytes = vec![0u8; rows * nh * hd * 4];
    be.download(ob.as_ref(), &mut bytes).unwrap();
    bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Blocked prefill attention gives the bits of one (row, head) pair per task, the
/// decomposition it replaced, on one thread and on several: a whole number of blocks plus a
/// partial last one, from position 0 and from a later position.
#[test]
fn attention_blocks_match_one_pair_per_task_bitwise() {
    let rows = 2 * ATTN_QUERY_BLOCK + 5;
    for pos in [0usize, 9] {
        let mut per_pair = CpuBackend::new();
        per_pair.attn_query_block = 1;
        let want = run_attention(per_pair, 1, rows, pos);
        assert!(want.iter().all(|v| v.is_finite()), "non-finite output");
        let nonzero = want.iter().filter(|v| **v != 0.0).count();
        assert!(
            nonzero > want.len() / 2,
            "vacuous output: {nonzero} non-zero"
        );
        for threads in [1usize, 8] {
            let got = run_attention(CpuBackend::new(), threads, rows, pos);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "pos={pos} threads={threads} element {i}: {g} vs {w}"
                );
            }
        }
    }
}

/// A cache's bytes at `dt` for `n` values from a fixed pattern: f16 and f32 as they are,
/// Q8_0 as blocks of an f16 scale and 32 signed bytes.
fn kv_bytes(dt: DType, n: usize, seed: usize) -> Vec<u8> {
    let val = |i: usize| ((i * 17 + seed) % 89) as f32 / 30.0 - 1.4;
    match dt {
        DType::F16 => (0..n)
            .flat_map(|i| half::f16::from_f32(val(i)).to_le_bytes())
            .collect(),
        DType::F32 => (0..n).flat_map(|i| val(i).to_le_bytes()).collect(),
        DType::Q8_0 => (0..n / 32)
            .flat_map(|b| {
                let d = half::f16::from_f32(0.02 + (b % 5) as f32 / 100.0).to_le_bytes();
                let qs = (0..32).map(move |j| ((b * 7 + j * 5 + seed) % 255) as u8 as i8 as u8);
                d.into_iter().chain(qs)
            })
            .collect(),
        _ => unreachable!("no test cache at {dt:?}"),
    }
}

/// How an attention test binds its V cache.
#[derive(Clone, Copy)]
enum KvShare {
    /// Its own tensor and buffer.
    Apart,
    /// The K cache's tensor itself (deepseek4's attention reads K rows as V).
    OneTensor,
    /// A tensor of its own bound to the K cache's buffer.
    OneBuffer,
}

/// One `Op::Attention` of `rows` query rows at `pos` over caches of `kdt` and `vdt` holding
/// `cap_rows` rows (the ring a sliding window recycles when that is below the keys read).
#[allow(clippy::too_many_arguments)]
fn run_attention_kv(
    be: &CpuBackend,
    (rows, pos): (usize, usize),
    (nh, nkv, hd): (usize, usize, usize),
    (kdt, vdt): (DType, DType),
    cap_rows: Option<usize>,
    window: usize,
    share: KvShare,
) -> Vec<f32> {
    let kv_len = pos + rows;
    let cap_rows = cap_rows.unwrap_or(kv_len);
    let q: Vec<f32> = (0..rows * nh * hd)
        .map(|i| ((i * 31 % 97) as f32 - 48.0) / 40.0)
        .collect();
    let mut g = Graph::new();
    let qi = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    let ki = g.input(TensorDesc::new(vec![cap_rows * nkv * hd], kdt));
    let vi = match share {
        KvShare::OneTensor => ki,
        _ => g.input(TensorDesc::new(vec![cap_rows * nkv * hd], vdt)),
    };
    let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    g.push(Op::Attention {
        q: qi,
        k_cache: ki,
        v_cache: vi,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: if window > 0 {
            AttnMask::SlidingWindow(window)
        } else {
            AttnMask::Causal
        },
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let up = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let n = cap_rows * nkv * hd;
    let (qb, kb) = (up(&f32_bytes(&q)), up(&kv_bytes(kdt, n, 3)));
    // Only a V cache of its own has bytes to upload.
    let vb = matches!(share, KvShare::Apart).then(|| up(&kv_bytes(vdt, n, 11)));
    let ob = be
        .alloc(rows * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let mut b = Bindings::new();
    b.bind(qi, qb.as_ref());
    b.bind(ki, kb.as_ref());
    match share {
        KvShare::Apart => {
            b.bind(vi, vb.as_ref().expect("uploaded above").as_ref());
        }
        KvShare::OneTensor => {}
        KvShare::OneBuffer => {
            b.bind(vi, kb.as_ref());
        }
    }
    b.bind(dst, ob.as_ref());
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| be.execute(be.compile(&g).unwrap().as_ref(), &b).unwrap());
    let mut bytes = vec![0u8; rows * nh * hd * 4];
    be.download(ob.as_ref(), &mut bytes).unwrap();
    bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// An f16 or f32 KV cache read in place gives the bits of the same cache widened to f32 first,
/// the path it replaced: decode at lengths off the 4-key and 8-lane strides, prefill, GQA
/// groups of 1, 2 and 4, head sizes with and without a sub-8 tail, a sliding-window ring, and
/// K and V of different dtypes (one side in place, the other materialized).
#[test]
fn attention_reads_kv_in_place_bitwise_like_the_widened_copy() {
    use DType::{F16, F32, Q8_0};
    // (rows, pos), (n_head, n_kv, head_dim), (K dtype, V dtype), ring rows, window
    #[allow(clippy::type_complexity)]
    let cases: Vec<(
        (usize, usize),
        (usize, usize, usize),
        (DType, DType),
        Option<usize>,
        usize,
    )> = vec![
        ((1, 0), (4, 4, 64), (F16, F16), None, 0),
        ((1, 4), (4, 4, 64), (F16, F16), None, 0),
        ((1, 6), (4, 2, 64), (F16, F16), None, 0),
        ((1, 7), (8, 2, 128), (F16, F16), None, 0),
        ((1, 12), (4, 1, 64), (F16, F16), None, 0),
        ((1, 36), (4, 2, 40), (F16, F16), None, 0),
        ((1, 36), (4, 2, 36), (F16, F16), None, 0),
        ((1, 36), (4, 2, 64), (F16, F32), None, 0),
        ((1, 36), (4, 2, 64), (F16, Q8_0), None, 0),
        ((1, 36), (4, 2, 64), (Q8_0, F16), None, 0),
        ((1, 36), (4, 2, 64), (F32, F32), None, 0),
        ((9, 0), (4, 2, 64), (F16, F16), None, 0),
        ((13, 5), (8, 2, 128), (F16, F16), None, 0),
        ((5, 11), (4, 2, 40), (F16, F32), None, 0),
        // A ring of 12 rows under a window of 5, read after 39 positions.
        ((1, 39), (4, 2, 64), (F16, F16), Some(12), 5),
        ((3, 36), (4, 2, 64), (F16, F16), Some(12), 5),
    ];
    let in_place = CpuBackend::new();
    let mut widened = CpuBackend::new();
    widened.attn_kv_in_place = false;
    let sides = |be: &CpuBackend| {
        be.kv_sides_in_place
            .load(std::sync::atomic::Ordering::Relaxed)
    };
    for (shape, heads, dts, ring, window) in cases {
        let before = (sides(&widened), sides(&in_place));
        let want = run_attention_kv(&widened, shape, heads, dts, ring, window, KvShare::Apart);
        let nonzero = want.iter().filter(|v| **v != 0.0).count();
        assert!(
            want.iter().all(|v| v.is_finite()) && nonzero > want.len() / 2,
            "{shape:?} {heads:?} {dts:?}: vacuous output ({nonzero} non-zero)"
        );
        let got = run_attention_kv(&in_place, shape, heads, dts, ring, window, KvShare::Apart);
        // The switched-off run reads nothing in place; the other reads exactly the sides whose
        // dtype allows it. Without this both runs could materialize and still agree.
        let readable = |dt| usize::from(matches!(dt, F16 | F32));
        assert_eq!(sides(&widened), before.0, "{shape:?} {dts:?}: switched off");
        assert_eq!(
            sides(&in_place) - before.1,
            readable(dts.0) + readable(dts.1),
            "{shape:?} {heads:?} {dts:?}: sides read in place"
        );
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{shape:?} {heads:?} {dts:?} ring {ring:?} window {window} element {i}: \
                 {g} vs {w}"
            );
        }
    }
}

/// One task per GQA group gives the bits of one task per head, the decomposition it
/// replaced: groups of 2, 3, 4, 6 and 8 (and 1, which keeps the per-head task), decode and
/// prefill rows, head sizes with and without a sub-8 tail, a sliding-window ring, f16, f32
/// and Q8_0 (materialized) sides, and one cache serving as K and V.
#[test]
fn attention_gqa_group_task_matches_one_task_per_head_bitwise() {
    use DType::{F16, F32, Q8_0};
    // (rows, pos), (n_head, n_kv, head_dim), (K dtype, V dtype), ring rows, window, K == V
    #[allow(clippy::type_complexity)]
    let cases: Vec<(
        (usize, usize),
        (usize, usize, usize),
        (DType, DType),
        Option<usize>,
        usize,
        KvShare,
    )> = vec![
        ((1, 36), (4, 4, 64), (F16, F16), None, 0, KvShare::Apart),
        ((1, 36), (4, 2, 64), (F16, F16), None, 0, KvShare::Apart),
        ((1, 37), (6, 2, 128), (F16, F16), None, 0, KvShare::Apart),
        ((1, 38), (8, 2, 64), (F16, F16), None, 0, KvShare::Apart),
        ((1, 35), (12, 2, 64), (F16, F16), None, 0, KvShare::Apart),
        ((1, 36), (16, 2, 128), (F16, F16), None, 0, KvShare::Apart),
        ((1, 36), (8, 1, 36), (F16, F16), None, 0, KvShare::Apart),
        ((1, 36), (4, 2, 40), (F16, F16), None, 0, KvShare::Apart),
        ((1, 0), (4, 2, 64), (F16, F16), None, 0, KvShare::Apart),
        ((1, 36), (4, 2, 64), (F32, F32), None, 0, KvShare::Apart),
        ((1, 36), (6, 2, 64), (F16, F32), None, 0, KvShare::Apart),
        ((1, 36), (6, 2, 64), (F32, F16), None, 0, KvShare::Apart),
        ((1, 36), (4, 2, 64), (Q8_0, F16), None, 0, KvShare::Apart),
        ((1, 36), (4, 2, 64), (F16, Q8_0), None, 0, KvShare::Apart),
        ((1, 36), (4, 2, 64), (Q8_0, Q8_0), None, 0, KvShare::Apart),
        ((9, 0), (4, 2, 64), (F16, F16), None, 0, KvShare::Apart),
        ((13, 5), (8, 2, 128), (F16, F16), None, 0, KvShare::Apart),
        ((5, 11), (6, 2, 36), (F16, F32), None, 0, KvShare::Apart),
        ((1, 39), (4, 2, 64), (F16, F16), Some(12), 5, KvShare::Apart),
        ((3, 36), (6, 2, 64), (F16, F16), Some(12), 5, KvShare::Apart),
        ((1, 36), (4, 2, 64), (F16, F16), None, 0, KvShare::OneTensor),
        ((1, 36), (4, 2, 64), (F32, F32), None, 0, KvShare::OneTensor),
        ((1, 36), (4, 2, 64), (F16, F16), None, 0, KvShare::OneBuffer),
    ];
    let grouped = CpuBackend::new();
    let mut per_head = CpuBackend::new();
    per_head.attn_gqa_share = false;
    let tasks = |be: &CpuBackend| be.attn_gqa_tasks.load(std::sync::atomic::Ordering::Relaxed);
    for (shape, heads, dts, ring, window, share) in cases {
        let before = (tasks(&per_head), tasks(&grouped));
        let want = run_attention_kv(&per_head, shape, heads, dts, ring, window, share);
        let nonzero = want.iter().filter(|v| **v != 0.0).count();
        assert!(
            want.iter().all(|v| v.is_finite()) && nonzero > want.len() / 2,
            "{shape:?} {heads:?} {dts:?}: vacuous output ({nonzero} non-zero)"
        );
        let got = run_attention_kv(&grouped, shape, heads, dts, ring, window, share);
        // Without this both runs could take one task per head and still agree.
        let (nh, nkv) = (heads.0, heads.1);
        let n_blocks = shape.0.div_ceil(ATTN_QUERY_BLOCK);
        assert_eq!(
            tasks(&per_head),
            before.0,
            "{shape:?} {heads:?}: switched off"
        );
        assert_eq!(
            tasks(&grouped) - before.1,
            if nh > nkv { n_blocks * nkv } else { 0 },
            "{shape:?} {heads:?} {dts:?}: group tasks run"
        );
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{shape:?} {heads:?} {dts:?} ring {ring:?} window {window} element {i}: \
                 {g} vs {w}"
            );
        }
    }
}

/// One cache serving as K and V, as one tensor or as two tensors on one owned buffer, gives
/// the widened path's bits. One tensor reads in place under one guard; two tensors on one
/// owned buffer are materialized, since holding both guards would deadlock.
#[test]
fn attention_over_one_kv_cache_matches_the_widened_copy_bitwise() {
    // Two guards on one owned buffer would hang the run; `within` turns that into a failure.
    super::test_util::within(|| {
        let in_place = CpuBackend::new();
        let mut widened = CpuBackend::new();
        widened.attn_kv_in_place = false;
        let sides = |be: &CpuBackend| {
            be.kv_sides_in_place
                .load(std::sync::atomic::Ordering::Relaxed)
        };
        for (dt, share, want_sides) in [
            (DType::F16, KvShare::OneTensor, 1),
            (DType::F32, KvShare::OneTensor, 1),
            (DType::Q8_0, KvShare::OneTensor, 0),
            (DType::F16, KvShare::OneBuffer, 0),
            (DType::F32, KvShare::OneBuffer, 0),
        ] {
            let run = |be: &CpuBackend| {
                run_attention_kv(be, (1, 36), (4, 2, 64), (dt, dt), None, 0, share)
            };
            let want = run(&widened);
            let before = sides(&in_place);
            let got = run(&in_place);
            assert_eq!(sides(&widened), 0, "{dt:?}: switched off");
            assert_eq!(
                sides(&in_place) - before,
                want_sides,
                "{dt:?}: sides in place"
            );
            assert!(want.iter().any(|v| *v != 0.0), "{dt:?}: vacuous output");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{dt:?} element {i}: {g} vs {w}");
            }
        }
    });
}

/// Run `body` on a fresh thread inside a rayon pool of four threads (which sizes the spin
/// pool), with a backend whose pool is already built; skip, saying why, when this machine
/// gives a four-thread pool no placement.
#[cfg(windows)]
fn with_placed_pool(name: &str, body: impl FnOnce(&CpuBackend) + Send) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            let be = CpuBackend::new();
            if be.pool().placement.is_none() {
                eprintln!(
                    "SKIP {name}: no placement for four threads here (fewer than four \
                     allowed cores, nothing to narrow, or default CPU sets)"
                );
                return;
            }
            body(&be);
        });
}

/// A one-Linear graph and its bindings over `be`'s buffers; `bind_weight = false` leaves the
/// weight unbound so the walk panics after placing itself.
#[cfg(windows)]
fn small_linear(be: &CpuBackend, bind_weight: bool) -> std::thread::Result<()> {
    let (m, in_f, out_f) = (2usize, 256usize, 8usize);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F32));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let up = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let xb = up(&f32_bytes(&vec![0.5; m * in_f]));
    let wb = up(&f32_bytes(&vec![0.25; out_f * in_f]));
    let ob = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
    let mut b = Bindings::new();
    b.bind(xi, xb.as_ref());
    if bind_weight {
        b.bind(wi, wb.as_ref());
    }
    b.bind(dst, ob.as_ref());
    let plan = be.compile(&g).unwrap();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        be.execute(plan.as_ref(), &b).unwrap();
    }))
}

/// Every worker runs placed: a job with a task per worker reads the selection back on each
/// thread other than the dispatching one.
#[cfg(windows)]
#[test]
fn pool_workers_run_placed() {
    with_placed_pool("pool_workers_run_placed", |be| {
        let pool = be.pool();
        let me = std::thread::current().id();
        let seen = std::sync::Mutex::new(Vec::new());
        // Enough tasks, each slow enough, that every worker claims some.
        pool.run(64, &|_| {
            std::thread::sleep(std::time::Duration::from_millis(2));
            if std::thread::current().id() != me {
                seen.lock()
                    .unwrap()
                    .push(infr_plat::cpu::current_placement());
            }
        });
        let seen = seen.into_inner().unwrap();
        assert!(!seen.is_empty(), "no task ran on a worker");
        for p in &seen {
            assert_eq!(
                p, &pool.placement,
                "a worker ran without the pool's placement"
            );
        }
    });
}

/// The walk runs placed and leaves the dispatching thread unplaced afterwards, whether it
/// returns or panics (the "unbound Weight" panic message in the test output is that case).
#[cfg(windows)]
#[test]
fn execute_places_the_caller_only_for_the_walk() {
    with_placed_pool("execute_places_the_caller_only_for_the_walk", |be| {
        let want = be.pool().placement.clone();
        EXEC_PLACEMENT.set(None);
        small_linear(be, true).expect("the walk");
        assert_eq!(EXEC_PLACEMENT.take(), want, "the walk ran unplaced");
        assert_eq!(
            infr_plat::cpu::current_placement(),
            None,
            "left placed after return"
        );
        assert!(small_linear(be, false).is_err(), "an unbound weight panics");
        assert_eq!(
            EXEC_PLACEMENT.take(),
            want,
            "the panicking walk ran unplaced"
        );
        assert_eq!(
            infr_plat::cpu::current_placement(),
            None,
            "left placed after a panic"
        );
    });
}

/// A walk inside an outer placement leaves the outer one in force until the outer guard
/// drops, and a thread with a selection of its own keeps it through a walk.
#[cfg(windows)]
#[test]
fn execute_leaves_an_existing_placement_alone() {
    with_placed_pool("execute_leaves_an_existing_placement_alone", |be| {
        let want = be.pool().placement.clone();
        let outer = be.pool().place_caller().expect("outer placement");
        small_linear(be, true).expect("the inner walk");
        assert_eq!(
            infr_plat::cpu::current_placement(),
            want,
            "the inner walk cleared it"
        );
        drop(outer);
        assert_eq!(infr_plat::cpu::current_placement(), None);

        let own = infr_plat::cpu::spread_placement(1).expect("a one-thread placement");
        assert!(infr_plat::cpu::apply_placement(&own).expect("apply our own"));
        small_linear(be, true).expect("the walk");
        assert_eq!(
            infr_plat::cpu::current_placement().as_ref(),
            Some(&own),
            "the walk replaced or cleared the thread's own selection"
        );
        infr_plat::cpu::clear_placement().expect("clear our own");
    });
}

/// A prefill `Op::Linear` of `m` tokens through `execute`, returning its `[m, out_f]` output.
fn run_linear(dt: DType, w: &[u8], x: &[f32], m: usize, in_f: usize, out_f: usize) -> Vec<f32> {
    run_linear_on(&CpuBackend::new(), dt, w, x, m, in_f, out_f)
}

/// [`run_linear`] on `be`.
fn run_linear_on(
    be: &CpuBackend,
    dt: DType,
    w: &[u8],
    x: &[f32],
    m: usize,
    in_f: usize,
    out_f: usize,
) -> Vec<f32> {
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let up = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let (xb, wb) = (up(&f32_bytes(x)), up(w));
    let ob = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
    let mut b = Bindings::new();
    b.bind(xi, xb.as_ref());
    b.bind(wi, wb.as_ref());
    b.bind(dst, ob.as_ref());
    be.execute(be.compile(&g).unwrap().as_ref(), &b).unwrap();
    let mut bytes = vec![0u8; m * out_f * 4];
    be.download(ob.as_ref(), &mut bytes).unwrap();
    bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Every `Op::Linear` route that adds a sparse activation part (one row; the batch kernels,
/// tiles and packed GEMM with their row-major and o-major adds) gives, on every element, the
/// one-row dense kernel plus the sparse part dotted the way it was before the fast sparse dot
/// (`vec_dot_hi_reference`), for every format that takes `Q8` activations, at 1, 2, 5 and 19
/// rows, on rows of every spike pattern (`test_util::spike_patterns`) and some with none.
#[test]
fn linear_routes_add_the_reference_sparse_dot_bitwise() {
    use crate::kernels::{vec_dot_hi_reference, vec_dot_q8_any};
    use crate::test_util::{spiky_row, synth_weights, Q8_DTYPES};
    let (in_f, out_f) = (768usize, 19usize);
    let row = |r: usize| -> Vec<f32> {
        if r % 4 == 3 {
            (0..in_f)
                .map(|i| ((i * 7 + r) % 23) as f32 / 9.0 - 1.2)
                .collect()
        } else {
            spiky_row(r, in_f)
        }
    };
    let mut split = 0usize;
    for dt in Q8_DTYPES {
        let w = synth_weights(
            dt,
            out_f,
            in_f,
            0x7a,
            &[(1.0, 1.0), (-0.5, 2.0), (3.0, 0.0)],
        );
        let bpr = w.len() / out_f;
        for m in [1usize, 2, 5, 19] {
            let xs: Vec<Vec<f32>> = (0..m).map(row).collect();
            let got = run_linear(dt, &w, &xs.concat(), m, in_f, out_f);
            for (r, x) in xs.iter().enumerate() {
                let q8 = quantize_q8(x);
                for o in 0..out_f {
                    let wr = &w[o * bpr..(o + 1) * bpr];
                    let dense = vec_dot_q8_any::<false>(dt, wr, &q8, in_f);
                    let want = if q8.hi.is_empty() {
                        dense
                    } else {
                        split += 1;
                        dense + vec_dot_hi_reference::<false>(dt, wr, &q8, in_f)
                    };
                    let g = got[r * out_f + o];
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "{dt:?} m={m} row {r} o={o}: got {g}, want {want}"
                    );
                }
            }
        }
    }
    assert!(split > 0, "no row split");
}

/// Prefill `Op::Linear` on K-quant weights gives the single-token kernel's bits on every
/// element, whichever route this host takes: the packed GEMM (AVX-512 VNNI) or the per-row
/// batch kernels (any other CPU), and on both sides of each dtype's packed threshold
/// (`repack::packed_min_tokens`). On a VNNI host it also checks that each count takes the
/// route its threshold says. The thresholds' values are measurements, recorded where they
/// are defined; this test follows whatever they are set to.
#[test]
fn linear_prefill_matches_the_single_token_kernels_bitwise() {
    let (in_f, out_f) = (512usize, 20usize);
    let nb = in_f / 256;
    for (dt, blk, d_offs) in [
        (DType::Q4K, 144usize, &[0usize, 2][..]),
        (DType::Q5K, 176, &[0, 2]),
        (DType::Q6K, 210, &[208]),
    ] {
        let min = repack::packed_min_tokens(dt);
        let w = det_quant_rows(out_f, nb, blk, d_offs, blk as u64);
        // Below the threshold (when there is a below: prefill starts at two tokens), at it,
        // and past a whole number of the widest GEMM tiles.
        let mut counts = vec![min.max(2), 2 * repack::MAX_TILE_TOKENS + 1];
        if min > 2 {
            counts.push(min - 1);
        }
        for m in counts {
            let packed = linear_packed_ok::<false>(dt, in_f, out_f, m);
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni") {
                assert_eq!(packed, m >= min, "{dt:?} m={m}: wrong route");
            } else {
                eprintln!("{dt:?} m={m}: no AVX-512 VNNI, per-row kernels only");
            }
            let x: Vec<f32> = (0..m * in_f)
                .map(|i| ((i * 29 % 97) as f32 - 48.0) / 13.0)
                .collect();
            let got = run_linear(dt, &w, &x, m, in_f, out_f);
            let bpr = w.len() / out_f;
            for (r, xr) in x.chunks(in_f).enumerate() {
                let q8 = quantize_q8(xr);
                for o in 0..out_f {
                    let row = &w[o * bpr..(o + 1) * bpr];
                    let want = match dt {
                        DType::Q4K => vec_dot_q4k::<false>(row, &q8, in_f),
                        DType::Q5K => vec_dot_q5k::<false>(row, &q8, in_f),
                        _ => vec_dot_q6k::<false>(row, &q8, in_f),
                    };
                    let g = got[r * out_f + o];
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "{dt:?} m={m} packed={packed} o={o} r={r}: got {g}, want {want}"
                    );
                }
            }
        }
    }
}

/// Whether a prefill `Op::Linear` of `m` tokens over a `dt` weight of `in_f` inputs and
/// `out_f` rows runs on the decode-once kernels (`CpuBackend::linear_rows`), at the tier this
/// process runs at (so under `INFR_CPU_MAX_TIER` too), written from the route's rules rather
/// than its code: not on the packed GEMM, Q4_K only where its tiles do not take it, and Q8_0
/// only below AVX-512 (`q8_0_decodes_once`).
fn decodes_once(dt: DType, in_f: usize, out_f: usize, m: usize, per_row: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let packed = !per_row
            && matches!(dt, DType::Q4K | DType::Q5K | DType::Q6K)
            && out_f >= 8
            && in_f.is_multiple_of(256)
            && m >= repack::packed_min_tokens(dt)
            && simd::vnni::<true>();
        simd::avx2::<true>()
            && !packed
            && match dt {
                DType::Q8_0 => in_f.is_multiple_of(256) && !simd::avx512::<true>(),
                DType::Q6K => in_f.is_multiple_of(256),
                DType::Q5_0 => in_f.is_multiple_of(32),
                DType::Q4K => in_f.is_multiple_of(256) && (!simd::avx512::<true>() || out_f < 2),
                _ => false,
            }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dt, in_f, out_f, m, per_row);
        false
    }
}

/// The prefill `Op::Linear` gives the same bits under every cache blocking
/// (`kernels.cpu.prefill_*`, [`prefill`]) as under the fixed one it replaced (a task per eight
/// rows, every token in one block, one span), on every route: the packed GEMM where the host
/// has AVX-512 VNNI, and on every host the per-row int8 kernels on both activation layouts
/// (Q8_0 also at a sub-256 `in_f`), the 8-row Q4_K kernel, the per-row Q5_K and Q6_K kernels (a
/// host with the packed GEMM is pinned off it with `per_row_only`), the float dots, and the
/// Q6_K count below its packed threshold. Where the host has them, the decode-once kernels
/// (`kernels::rows`: Q5_0, Q6_K, and Q8_0 and Q4_K below AVX-512) take their formats, and the
/// test checks each weight took the route it should. The blockings include odd sizes, one token
/// and one row at a time, blocks that do not divide the token count, sizes far past the shape
/// (which once wrapped the task arithmetic and left output rows unwritten), and the automatic
/// one. On the packed dtypes every blocking also runs at every packed token tile
/// (`kernels.cpu.packed_tile`, unset and each width), against the fixed blocking at the
/// narrowest. Activations carry sparse parts, and the weight has a row tail past its last
/// full group.
#[test]
fn linear_prefill_is_bit_identical_under_every_blocking() {
    use crate::test_util::{spiky_row, synth_weights, Q8_DTYPES};
    let out_f = 37usize;
    let blockings: [(Option<usize>, Option<usize>, Option<usize>); 11] = [
        (Some(3), Some(2), Some(13)),
        (Some(5), Some(7), None),
        (None, Some(1), None),
        (Some(16), Some(5), Some(11)),
        (Some(24), Some(3), Some(7)),
        (Some(1), Some(1), Some(1)),
        (Some(1000), Some(4), Some(9)),
        (Some(40), Some(23), Some(2)),
        (Some(8), Some(6), None),
        (Some(1 << 62), Some(usize::MAX), Some(usize::MAX)),
        (None, None, None),
    ];
    use infr_core::simd::SimdTier;
    // The host's widest tier, then AVX2 where the host has more: the decode-once routes
    // differ between them (Q8_0's, Q4_K's), and `INFR_CPU_MAX_TIER` does not reach a backend
    // built from its own config. The ceiling is process-wide, and any backend another test
    // builds resets it, so the AVX2 pass is reliable only under nextest (one process per
    // test); the checks after every run make a reset fail loudly under plain `cargo test`
    // rather than pass at the host's tier. It cannot move to a binary of its own: it reads
    // the backend's `#[cfg(test)]` fields (`per_row_only`, `decoded_linears`).
    struct ResetCeiling;
    impl Drop for ResetCeiling {
        fn drop(&mut self) {
            infr_core::simd::set_max(None);
        }
    }
    let _reset = ResetCeiling;
    let ceiling_held = |tier: Option<SimdTier>| {
        if let Some(t) = tier {
            assert_eq!(infr_core::simd::active(), t, "the ceiling did not hold");
        }
    };
    let mut tiers: Vec<Option<SimdTier>> = vec![None];
    if cfg!(target_arch = "x86_64")
        && SimdTier::Avx2.supported()
        && infr_core::simd::active() > SimdTier::Avx2
    {
        tiers.push(Some(SimdTier::Avx2));
    }
    let backend = |tier: Option<SimdTier>,
                   b: (Option<usize>, Option<usize>, Option<usize>),
                   tile: Option<repack::PackedTile>,
                   per_row: bool| {
        let mut cfg = Config::default();
        cfg.kernels.cpu.max_tier = tier;
        cfg.kernels.cpu.packed_tile = tile;
        (
            cfg.kernels.cpu.prefill_rows,
            cfg.kernels.cpu.prefill_tokens,
            cfg.kernels.cpu.prefill_span,
        ) = b;
        let be = CpuBackend::new_with(Arc::new(cfg));
        ceiling_held(tier);
        be.per_row_only
            .store(per_row, std::sync::atomic::Ordering::Relaxed);
        be
    };
    // Three super-blocks a row, so a change in the order they are summed in shows.
    let mut cases: Vec<(DType, usize)> = Q8_DTYPES.iter().map(|&d| (d, 768)).collect();
    cases.extend(
        [
            DType::Q4_0,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Iq4Nl,
            DType::Mxfp4,
            DType::Q2_0,
            DType::Pq2_0,
            DType::Ptq1_0,
            DType::Q1_0,
            DType::Pq1_0,
            DType::Nvfp4,
        ]
        .map(|d| (d, 512)),
    );
    cases.extend([(DType::Q8_0, 544), (DType::Q4_0, 544)]);
    let float = |dt: DType, in_f: usize| -> Vec<u8> {
        let v = (0..out_f * in_f).map(|i| ((i * 13 % 31) as f32 - 15.0) / 17.0);
        match dt {
            DType::F32 => v.flat_map(f32::to_le_bytes).collect(),
            DType::F16 => v
                .flat_map(|x| half::f16::from_f32(x).to_le_bytes())
                .collect(),
            _ => v
                .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
                .collect(),
        }
    };
    let mut floats = vec![
        (DType::F32, 512usize),
        (DType::F16, 512),
        (DType::Bf16, 512),
    ];
    cases.append(&mut floats);
    for (tier, (dt, in_f)) in tiers
        .iter()
        .flat_map(|&t| cases.iter().map(move |&c| (t, c)))
    {
        let w = if matches!(dt, DType::F32 | DType::F16 | DType::Bf16) {
            float(dt, in_f)
        } else {
            synth_weights(dt, out_f, in_f, 0x3c, &[(1.0, 1.0), (-0.5, 2.0)])
        };
        // Four tokens make the absurd blocking's task arithmetic wrap without the caps.
        let counts: &[usize] = if dt == DType::Q6K {
            &[2, 4, 29]
        } else {
            &[4, 29]
        };
        // The packed dtypes also run pinned to the per-row routes, and at every token tile.
        let packed_dt = matches!(dt, DType::Q4K | DType::Q5K | DType::Q6K);
        let pins: &[bool] = if packed_dt { &[false, true] } else { &[false] };
        let tiles: Vec<Option<repack::PackedTile>> = if packed_dt {
            std::iter::once(None)
                .chain(repack::PackedTile::ALL.map(Some))
                .collect()
        } else {
            vec![None]
        };
        for (&m, &per_row) in counts.iter().flat_map(|m| pins.iter().map(move |p| (m, p))) {
            let x: Vec<f32> = (0..m).flat_map(|r| spiky_row(r, in_f)).collect();
            let fixed = backend(
                tier,
                (Some(8), Some(usize::MAX), Some(usize::MAX)),
                Some(repack::PackedTile::T4),
                per_row,
            );
            let want = run_linear_on(&fixed, dt, &w, &x, m, in_f, out_f);
            ceiling_held(tier);
            drop(fixed);
            let decoded = decodes_once(dt, in_f, out_f, m, per_row);
            for (b, tile) in blockings
                .into_iter()
                .flat_map(|b| tiles.iter().map(move |&t| (b, t)))
            {
                // One backend (and its pool) alive at a time.
                let be = backend(tier, b, tile, per_row);
                let got = run_linear_on(&be, dt, &w, &x, m, in_f, out_f);
                ceiling_held(tier);
                let ran = be
                    .decoded_linears
                    .load(std::sync::atomic::Ordering::Relaxed);
                assert_eq!(
                    ran > 0,
                    decoded,
                    "{dt:?} in_f={in_f} m={m} per_row={per_row} tier {tier:?}: \
                     decode-once route ran {ran}x"
                );
                for (i, (g, e)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "{dt:?} in_f={in_f} m={m} per_row={per_row} tier {tier:?} \
                         blocking {b:?} tile {tile:?}: token {} row {}: got {g}, fixed {e}",
                        i / out_f,
                        i % out_f
                    );
                }
            }
        }
    }
}

/// A prefill `Op::MoeFfn` gives the same bits under every cache blocking of its expert GEMMs
/// (`kernels.cpu.prefill_rows` / `prefill_tokens`, [`moe::ExpertBlocking`]) as with every
/// bucket in one token block, on every bank format with a route that holds rows: a split and
/// a fused (cached pack at AVX-512 VNNI) Q4_K gate/up, Q5_K, Q6_K (buckets on both sides of
/// its packed threshold), Q8_0 and Q5_0, at the host's tier and at AVX2 where the host has
/// more (the decode-once routes differ between them). The activations carry sparse parts, so
/// the sparse add runs after the blocked dense part (the rows past a bank's last 8-row group
/// are `moe::tests`' to check). With many rows a bucket, the forced blockings must have run
/// blocked on exactly the routes the rules, written here apart from `moe::expert_route`, give
/// the op's stages (the gate stage on the cached pack where there is one), and with
/// `kernels.cpu.moe_blocking` off on none. The packed formats also run every blocking at
/// every packed token tile (`kernels.cpu.packed_tile`), against the unblocked op at the
/// narrowest. The tier ceiling is process-wide, as in
/// `linear_prefill_is_bit_identical_under_every_blocking`.
#[test]
fn moe_prefill_is_bit_identical_under_every_blocking() {
    use crate::test_util::{spiky_row, synth_weights};
    use infr_core::simd::SimdTier;
    use infr_core::tensor::TensorDesc;
    let (ne, nff, n_expert, n_used) = (768usize, 256usize, 4usize, 2usize);
    struct ResetCeiling;
    impl Drop for ResetCeiling {
        fn drop(&mut self) {
            infr_core::simd::set_max(None);
        }
    }
    let _reset = ResetCeiling;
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
            down_scale: None,
            fused_gate_up: fused,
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
    // pack or not) at the active tier, from the routes' rules rather than `moe::expert_route`:
    // the packed GEMM at VNNI (Q4_K, Q5_K, Q6_K; Q4_K on its pack where there is one), Q6_K's
    // decode-once kernel from AVX2, Q4_K's and Q8_0's below AVX-512, Q5_0's below VNNI.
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
            .filter(|(_, &n)| n > 0)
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

/// `kernels.cpu.reference` is a plain field on the config the backend was handed, and
/// [`CpuBackend::reference`] is the shorthand that sets it. (The numeric consequence — an f32
/// decode dot instead of the int8-activation kernels — is
/// `decode_parity::cpu_reference_gemv_matches_the_shared_decoder_for_every_weight_quant`.)
#[test]
fn reference_mode_is_a_config_field() {
    assert!(!Config::default().kernels.cpu.reference);
    assert!(
        !CpuBackend::new_with(Arc::new(Config::default()))
            .cfg
            .kernels
            .cpu
            .reference
    );
    assert!(CpuBackend::reference().cfg.kernels.cpu.reference);
}

/// Bind `bound` (raw bytes per tensor) and a buffer for `out`, and run `g` once.
fn run_graph(g: &Graph, bound: &[(TensorId, Vec<u8>)], out: TensorId) {
    let be = CpuBackend::new();
    let mut bufs = Vec::new();
    for (id, bytes) in bound {
        let buf = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(buf.as_ref(), bytes).unwrap();
        bufs.push((*id, buf));
    }
    let ob = be
        .alloc(g.desc(out).numel() * 4, BufferUsage::Activations)
        .unwrap();
    let mut b = Bindings::new();
    for (id, buf) in &bufs {
        b.bind(*id, buf.as_ref());
    }
    b.bind(out, ob.as_ref());
    be.execute(be.compile(g).unwrap().as_ref(), &b).unwrap();
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A graph with one strided `QkNorm` or `Rope`; `rope` picks which.
fn strided_head_op(rope: bool) -> (Graph, Vec<(TensorId, Vec<u8>)>, TensorId) {
    let (nh, hd) = (2usize, 4usize);
    let stride = nh * 2 * hd;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![stride], DType::F32));
    let dst = g.output(TensorDesc::new(vec![nh * hd], DType::F32));
    let mut bound = vec![(x, f32_bytes(&vec![1.0; stride]))];
    if rope {
        let positions = g.input(TensorDesc::new(vec![1], DType::F32));
        bound.push((positions, f32_bytes(&[3.0])));
        g.push(Op::Rope {
            x,
            positions,
            dst,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: stride as u32,
            neox: false,
            backward: false,
        });
    } else {
        g.push(Op::QkNorm {
            x,
            weight: None,
            dst,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            eps: 1e-6,
            x_stride: stride as u32,
        });
    }
    (g, bound, dst)
}

/// B128: `QkNorm` and `Rope` read packed rows only; a strided `x` used to be read as packed
/// without a word. Metal asserts the same.
#[test]
#[should_panic(expected = "strided x")]
fn strided_qk_norm_is_refused() {
    let (g, bound, dst) = strided_head_op(false);
    run_graph(&g, &bound, dst);
}

#[test]
#[should_panic(expected = "strided x")]
fn strided_rope_is_refused() {
    let (g, bound, dst) = strided_head_op(true);
    run_graph(&g, &bound, dst);
}

/// Run RmsNorm → Linear → WriteKv (into a bound f32 cache) twice on a new backend under the
/// per-op hash tap writing to `path`, with the Linear weight's first element set to `w0`.
fn op_hash_run(path: &std::path::Path, w0: f32) {
    let (dim, out_f, ctx) = (8usize, 4usize, 3usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![dim], DType::F32));
    let wn = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let wl = g.weight(TensorDesc::new(vec![out_f, dim], DType::F32));
    let cache = g.input(TensorDesc::new(vec![ctx, out_f], DType::F32));
    let h = g.internal(TensorDesc::new(vec![dim], DType::F32));
    let y = g.output(TensorDesc::new(vec![out_f], DType::F32));
    g.push(Op::RmsNorm {
        x,
        weight: wn,
        dst: h,
        rows: 1,
        dim: dim as u32,
        eps: 1e-6,
    });
    g.push(Op::Linear {
        x: h,
        weight: wl,
        dst: y,
        m: 1,
        in_f: dim as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::WriteKv {
        src: y,
        cache,
        rows: 1,
        row_stride: out_f as u32,
        pos: 1,
    });
    let mut cfg = Config::default();
    cfg.debug.cpu_op_hash = Some(path.to_path_buf());
    let be = CpuBackend::new_with(Arc::new(cfg));
    let up = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let xs: Vec<f32> = (0..dim).map(|i| i as f32 * 0.25 - 1.0).collect();
    let mut wls: Vec<f32> = (0..out_f * dim)
        .map(|i| (i % 7) as f32 * 0.5 - 1.5)
        .collect();
    wls[0] = w0;
    let (xb, wnb, wlb) = (
        up(&f32_bytes(&xs)),
        up(&f32_bytes(&vec![1.5; dim])),
        up(&f32_bytes(&wls)),
    );
    let cb = up(&vec![0u8; ctx * out_f * 4]);
    let yb = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
    let mut b = Bindings::new();
    for (id, buf) in [(x, &xb), (wn, &wnb), (wl, &wlb), (cache, &cb), (y, &yb)] {
        b.bind(id, buf.as_ref());
    }
    let plan = be.compile(&g).unwrap();
    // Two executes: the tap numbers the graphs, and the second one reads the cache row the
    // first one wrote.
    be.execute(plan.as_ref(), &b).unwrap();
    be.execute(plan.as_ref(), &b).unwrap();
}

/// [`op_hash_run`]'s lines with the backend field (`b<n>`, which differs between backends)
/// dropped after checking it is the same on every line; the file is removed.
fn op_hash_lines(path: &std::path::Path, w0: f32) -> Vec<String> {
    op_hash_run(path, w0);
    let text = std::fs::read_to_string(path).unwrap();
    std::fs::remove_file(path).unwrap();
    let backends: std::collections::BTreeSet<&str> =
        text.lines().map(|l| l.split(' ').next().unwrap()).collect();
    assert_eq!(backends.len(), 1, "{backends:?}");
    text.lines()
        .map(|l| l.split_once(' ').unwrap().1.to_owned())
        .collect()
}

/// Two backends tapping into one file get their own `b<n>` ordinals, and each execute's
/// lines arrive whole and together.
#[test]
fn op_hash_tap_tells_backends_apart() {
    let path = std::env::temp_dir().join(format!("infr-op-hash-{}-two.txt", std::process::id()));
    if path.exists() {
        std::fs::remove_file(&path).unwrap();
    }
    std::thread::scope(|s| {
        s.spawn(|| op_hash_run(&path, -1.5));
        s.spawn(|| op_hash_run(&path, -1.25));
    });
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    // Two backends, two graphs each, seven lines per graph.
    assert_eq!(lines.len(), 28, "{text}");
    let mut blocks: Vec<(&str, &str)> = Vec::new();
    for l in &lines {
        let f: Vec<&str> = l.split(' ').collect();
        assert!(
            f.len() >= 8 && f[0].starts_with('b') && f[1].starts_with('g'),
            "{l}"
        );
        let key = (f[0], f[1]);
        if blocks.last() != Some(&key) {
            assert!(!blocks.contains(&key), "execute {key:?} was split:\n{text}");
            blocks.push(key);
        }
    }
    let backends: std::collections::BTreeSet<&str> = blocks.iter().map(|k| k.0).collect();
    assert_eq!((backends.len(), blocks.len()), (2, 4), "{blocks:?}");
}

/// The per-op hash tap (`debug.cpu_op_hash`) is reproducible run to run, records every op's
/// non-weight reads and its writes (an in-place cache as both), and a perturbed weight moves
/// the hashes from the first op that reads it on while leaving the ops before it alone.
#[test]
fn op_hash_tap_pins_the_first_differing_op() {
    let dir = std::env::temp_dir();
    let path = |tag: &str| dir.join(format!("infr-op-hash-{}-{tag}.txt", std::process::id()));
    let a = op_hash_lines(&path("a"), -1.5);
    let b = op_hash_lines(&path("b"), -1.5);
    assert_eq!(a, b, "two runs of one graph must hash identically");
    // Per graph: RmsNorm reads x and writes h; Linear reads h and writes y; WriteKv reads y
    // and the cache and writes the cache.
    let shape: Vec<(String, String)> = a
        .iter()
        .map(|l| {
            let f: Vec<&str> = l.split(' ').collect();
            (format!("{} {} {}", f[0], f[1], f[2]), f[6].to_owned())
        })
        .collect();
    let want = |g: u32| {
        [
            ("op0 R", "RmsNorm"),
            ("op0 W", "RmsNorm"),
            ("op1 R", "Linear"),
            ("op1 W", "Linear"),
            ("op2 R", "WriteKv"),
            ("op2 R", "WriteKv"),
            ("op2 W", "WriteKv"),
        ]
        .map(|(o, k)| (format!("g{g} {o}"), k.to_owned()))
    };
    let expect: Vec<_> = want(0).into_iter().chain(want(1)).collect();
    assert_eq!(shape, expect, "{a:#?}");
    // The first graph reads the zeroed cache, the second the row the first wrote.
    assert_ne!(a[5].split(' ').nth(5), a[12].split(' ').nth(5), "{a:#?}");

    let c = op_hash_lines(&path("c"), -1.25);
    let first_diff = a.iter().zip(&c).position(|(x, y)| x != y);
    // RmsNorm and Linear's read agree; Linear's write is the first line to differ.
    assert_eq!(first_diff, Some(3), "{a:#?}\n{c:#?}");
    assert!(c[3].contains(" op1 W "), "{c:#?}");
    // Everything downstream of it moves: WriteKv's read of `y` and the cache it wrote.
    for i in [4, 6] {
        assert_ne!(a[i], c[i], "line {i}");
    }
}

/// `Op::Attention` refuses owned buffers aliased between `k_cache`/`v_cache` and
/// `comp.cache`/`sinks` with an `Err` instead of self-deadlocking on a non-reentrant mutex.
#[test]
fn attention_rejects_aliased_comp_cache_and_sinks_without_deadlocking() {
    super::test_util::within(|| {
        use infr_core::graph::CompSegment;
        let be = CpuBackend::new();
        let alloc = |n: usize| be.alloc(n * 4, BufferUsage::Activations).unwrap();
        let (rows, kv_len, nh, nkv, hd) = (1usize, 2usize, 2usize, 1usize, 4usize);

        // Cases: (alias_with_v, alias_sinks)
        for (alias_v, alias_sinks) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut g = Graph::new();
            let q = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F32));
            let k_cache = g.input(TensorDesc::new(vec![kv_len, nkv * hd], DType::F32));
            let v_cache = g.input(TensorDesc::new(vec![kv_len, nkv * hd], DType::F32));
            let comp_cache = g.input(TensorDesc::new(vec![kv_len, nkv * hd], DType::F32));
            let sinks_t = g.weight(TensorDesc::new(vec![nh], DType::F32));
            let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
            g.push(Op::Attention {
                q,
                k_cache,
                v_cache,
                dst,
                rows: rows as u32,
                kv_len: kv_len as u32,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0,
                mask: AttnMask::Causal,
                pos: 0,
                sinks: alias_sinks.then_some(sinks_t),
                key_bias: None,
                comp: (!alias_sinks).then_some(CompSegment {
                    cache: comp_cache,
                    len: 1,
                    ratio: 2,
                    bias: None,
                }),
            });
            let qb = alloc(rows * nh * hd);
            let kb = alloc(kv_len * nkv * hd);
            let vb = alloc(kv_len * nkv * hd);
            let yb = alloc(rows * nh * hd);
            let mut bind = Bindings::new();
            bind.bind(q, qb.as_ref());
            bind.bind(k_cache, kb.as_ref());
            bind.bind(v_cache, vb.as_ref());
            let aliased = if alias_v { vb.as_ref() } else { kb.as_ref() };
            if alias_sinks {
                bind.bind(sinks_t, aliased);
            } else {
                bind.bind(comp_cache, aliased);
            }
            bind.bind(dst, yb.as_ref());
            let plan = be.compile(&g).unwrap();
            let err = be
                .execute(plan.as_ref(), &bind)
                .expect_err("aliased attention buffer must return Err instead of deadlocking");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("Op::Attention") && msg.contains("same owned buffer"),
                "alias_v={alias_v} alias_sinks={alias_sinks}: {msg}"
            );
        }
    });
}

/// `Op::RmsNormAdd` updates only rows `0..rows`, leaving trailing rows in `dst` untouched, and
/// refuses a `dst` or `x` buffer shorter than `rows * dim`.
#[test]
fn rmsnorm_add_updates_only_requested_rows_and_preserves_trailing_rows() {
    let be = CpuBackend::new();
    let (total_rows, active_rows, dim) = (4usize, 2usize, 4usize);
    let x_data: Vec<f32> = (0..total_rows * dim)
        .map(|i| (i as f32 + 1.0) * 0.5)
        .collect();
    let w_data: Vec<f32> = vec![1.0, 2.0, 0.5, -1.0];
    let dst_init: Vec<f32> = (0..total_rows * dim).map(|i| 100.0 + i as f32).collect();
    let eps = 1e-6f32;

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![total_rows, dim], DType::F32));
    let w = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let dst = g.input(TensorDesc::new(vec![total_rows, dim], DType::F32));
    let out = g.output(TensorDesc::new(vec![total_rows, dim], DType::F32));
    g.push(Op::RmsNormAdd {
        x,
        weight: w,
        dst,
        rows: active_rows as u32,
        dim: dim as u32,
        eps,
    });
    g.push(Op::Copy {
        src: dst,
        src_off: 0,
        dst: out,
        dst_off: 0,
        n: (total_rows * dim) as u32,
    });
    let upload = |v: &[f32]| {
        let b = be
            .alloc(std::mem::size_of_val(v), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let (xb, wb, db, ob) = (
        upload(&x_data),
        upload(&w_data),
        upload(&dst_init),
        be.alloc(total_rows * dim * 4, BufferUsage::Activations)
            .unwrap(),
    );
    let mut bind = Bindings::new();
    bind.bind(x, xb.as_ref());
    bind.bind(w, wb.as_ref());
    bind.bind(dst, db.as_ref());
    bind.bind(out, ob.as_ref());
    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &bind).unwrap();

    let mut raw = vec![0u8; total_rows * dim * 4];
    be.download(ob.as_ref(), &mut raw).unwrap();
    let got: Vec<f32> = bytemuck::cast_slice(&raw).to_vec();

    for r in 0..active_rows {
        let xrow = &x_data[r * dim..(r + 1) * dim];
        let ss: f32 = xrow.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let s = 1.0 / (ss + eps).sqrt();
        for i in 0..dim {
            let want = dst_init[r * dim + i] + xrow[i] * s * w_data[i];
            assert_eq!(
                got[r * dim + i].to_bits(),
                want.to_bits(),
                "row {r} col {i}"
            );
        }
    }
    // Trailing rows >= active_rows must remain completely untouched.
    assert_eq!(
        &got[active_rows * dim..],
        &dst_init[active_rows * dim..],
        "rows past `rows` were modified"
    );

    // Asking for more rows than `dst` holds returns an Err cleanly.
    let mut g_short = Graph::new();
    let xs = g_short.input(TensorDesc::new(vec![total_rows, dim], DType::F32));
    let ws = g_short.weight(TensorDesc::new(vec![dim], DType::F32));
    let ds = g_short.input(TensorDesc::new(vec![1, dim], DType::F32));
    g_short.push(Op::RmsNormAdd {
        x: xs,
        weight: ws,
        dst: ds,
        rows: 2,
        dim: dim as u32,
        eps,
    });
    let ds_buf = upload(&dst_init[..dim]);
    let mut bind_s = Bindings::new();
    bind_s.bind(xs, xb.as_ref());
    bind_s.bind(ws, wb.as_ref());
    bind_s.bind(ds, ds_buf.as_ref());
    let plan_s = be.compile(&g_short).unwrap();
    assert!(be.execute(plan_s.as_ref(), &bind_s).is_err());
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
            down_scale: None,
            fused_gate_up: false,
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
