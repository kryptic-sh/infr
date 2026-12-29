use super::*;

// Naive serial reference: a shift-register conv loop, one token at a time. The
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
            conv1d_silu(
                pool,
                &xs,
                &ws,
                None,
                &mut st_par,
                &mut out_par,
                ConvShape { rr, cc, kk },
            );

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

#[test]
fn conv1d_silu_with_bias_matches_serial_with_bias() {
    let be = CpuBackend::new();
    let (rr, cc, kk) = (5usize, 64usize, 4usize);
    let xs: Vec<f32> = (0..rr * cc).map(|i| conv_pat(10, i)).collect();
    let ws: Vec<f32> = (0..cc * kk).map(|i| conv_pat(11, i)).collect();
    let bs: Vec<f32> = (0..cc).map(|i| conv_pat(12, i) * 0.5).collect();
    let st0: Vec<f32> = (0..(kk - 1) * cc).map(|i| conv_pat(13, i)).collect();

    let mut st_ref = st0.clone();
    let mut out_ref = conv1d_silu_ref(&xs, &ws, &mut st_ref, rr, cc, kk, false);
    for t in 0..rr {
        for ch in 0..cc {
            let v = out_ref[t * cc + ch] + bs[ch];
            out_ref[t * cc + ch] = v / (1.0 + math::exp(-v));
        }
    }

    let mut st_par = st0;
    let mut out_par = vec![f32::NAN; rr * cc];
    conv1d_silu(
        be.pool(),
        &xs,
        &ws,
        Some(&bs),
        &mut st_par,
        &mut out_par,
        ConvShape { rr, cc, kk },
    );
    assert_eq!(out_par, out_ref);
    assert_eq!(st_par, st_ref);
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
            short_conv(pool, &bcx, &ws, &mut st, &mut out, ConvShape { rr, cc, kk });

            assert_eq!(out, out_ref, "output mismatch at rr={rr} kk={kk} cc={cc}");
            assert_eq!(st, st_ref, "history mismatch at rr={rr} kk={kk} cc={cc}");
        }
    }
}

// Naive serial reference: the DeltaNet scan as one serial nest (loop order
// `for t { for h }`). The parallel `deltanet_scan` (loop order `for h (parallel) { for t }`)
// must reproduce both `out` and the mutated state EXACTLY.
#[expect(
    clippy::too_many_arguments,
    reason = "the serial reference takes the arguments of `deltanet_scan` but the pool, so the two are called alike"
)]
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
    grouped_heads: bool,
) -> Vec<f32> {
    let mut out = vec![0f32; rr * nv * vd];
    let qscale = 1.0 / (kd as f32).sqrt();
    let l2 = |slice: &[f32]| -> f32 { (slice.iter().map(|x| x * x).sum::<f32>() + eps).sqrt() };
    let group_size = nv / nk;
    for t in 0..rr {
        let (qb, vb, bb) = (t * nk * kd, t * nv * vd, t * nv);
        for h in 0..nv {
            let kh_idx = if grouped_heads {
                h / group_size
            } else {
                h % nk
            };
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
// GQA (nk < nv) and nk==nv, small dims, head_k narrower and wider than head_v (equal widths
// cannot tell one from the other), and large multi-head cases that force the pool's multi-task
// path.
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
        (1, 8, 2, 16, 32),                          // decode, kd < vd
        (1, 8, 2, 32, 16),                          // decode, kd > vd
        (4, 8, 2, 16, 32),                          // prefill, kd < vd
        (4, 8, 2, 32, 16),                          // prefill, kd > vd
        (6, 16, 4, 64, 128),                        // large, multi-task, kd < vd
        (6, 16, 4, 128, 64),                        // large, multi-task, kd > vd
    ] {
        let qf: Vec<f32> = (0..rr * nk * kd).map(|i| pat(1, i)).collect();
        let kf: Vec<f32> = (0..rr * nk * kd).map(|i| pat(2, i)).collect();
        let vf: Vec<f32> = (0..rr * nv * vd).map(|i| pat(3, i)).collect();
        let bf: Vec<f32> = (0..rr * nv).map(|i| pat(4, i)).collect();
        let af: Vec<f32> = (0..rr * nv).map(|i| pat(5, i)).collect();
        let acoef: Vec<f32> = (0..nv).map(|i| pat(6, i)).collect();
        let dtb: Vec<f32> = (0..nv).map(|i| pat(7, i)).collect();
        let st0: Vec<f32> = (0..nv * kd * vd).map(|i| pat(8, i)).collect();

        for grouped_heads in [false, true] {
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
                grouped_heads,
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
                grouped_heads,
            );

            assert_eq!(
                out_par, out_ref,
                "output mismatch at rr={rr} nv={nv} nk={nk} kd={kd} vd={vd} grouped={grouped_heads}"
            );
            assert_eq!(
                st_par, st_ref,
                "state mismatch at rr={rr} nv={nv} nk={nk} kd={kd} vd={vd} grouped={grouped_heads}"
            );
        }
    }
}

#[test]
fn deltanet_grouped_heads_differs_from_tiled() {
    let pat = |seed: usize, i: usize| -> f32 {
        let h = (i
            .wrapping_mul(2654435761)
            .wrapping_add(seed.wrapping_mul(40503)))
            & 0xffff;
        (h as f32 / 32768.0) - 1.0
    };
    let be = CpuBackend::new();
    let pool = be.pool();
    let (rr, nv, nk, kd, vd) = (3usize, 4usize, 2usize, 8usize, 8usize);
    let qf: Vec<f32> = (0..rr * nk * kd).map(|i| pat(1, i)).collect();
    let kf: Vec<f32> = (0..rr * nk * kd).map(|i| pat(2, i)).collect();
    let vf: Vec<f32> = (0..rr * nv * vd).map(|i| pat(3, i)).collect();
    let bf: Vec<f32> = (0..rr * nv).map(|i| pat(4, i)).collect();
    let af: Vec<f32> = (0..rr * nv).map(|i| pat(5, i)).collect();
    let acoef: Vec<f32> = (0..nv).map(|i| -0.5 - 0.1 * i as f32).collect();
    let dtb: Vec<f32> = (0..nv).map(|i| pat(7, i)).collect();
    let mut st_tiled = vec![0f32; nv * kd * vd];
    let mut st_grouped = vec![0f32; nv * kd * vd];
    let out_tiled = deltanet_scan(
        pool,
        &qf,
        &kf,
        &vf,
        &bf,
        &af,
        &acoef,
        &dtb,
        &mut st_tiled,
        rr,
        nv,
        nk,
        kd,
        vd,
        1e-6,
        false,
    );
    let out_grouped = deltanet_scan(
        pool,
        &qf,
        &kf,
        &vf,
        &bf,
        &af,
        &acoef,
        &dtb,
        &mut st_grouped,
        rr,
        nv,
        nk,
        kd,
        vd,
        1e-6,
        true,
    );
    assert_ne!(
        out_grouped, out_tiled,
        "grouped head broadcast must differ from tiled when n_vhead > n_khead"
    );
}

/// Naive serial reference: Mamba-2 selective scan as `for t { for h }` matching
/// `ggml_compute_forward_ssm_scan_f32` plus `ssm_d`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches mamba2_scan arguments minus the pool"
)]
fn mamba2_scan_ref(
    xf: &[f32],
    bf: &[f32],
    cf: &[f32],
    dtf: &[f32],
    af: &[f32],
    df: &[f32],
    dtb: &[f32],
    st: &mut [f32],
    rr: usize,
    nh: usize,
    hd: usize,
    ds: usize,
    ng: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; rr * nh * hd];
    let group_size = nh / ng;
    for t in 0..rr {
        for h in 0..nh {
            let dt_sp = math::softplus(dtf[t * nh + h] + dtb[h]);
            let da = math::exp(dt_sp * af[h]);
            let g = h / group_size;
            let b_g = &bf[(t * ng + g) * ds..][..ds];
            let c_g = &cf[(t * ng + g) * ds..][..ds];
            for i1 in 0..hd {
                let x_val = xf[t * nh * hd + h * hd + i1];
                let x_dt = x_val * dt_sp;
                let s_row = &mut st[(h * hd + i1) * ds..][..ds];
                let mut sum = 0.0f32;
                for i0 in 0..ds {
                    let s = s_row[i0] * da + b_g[i0] * x_dt;
                    sum += s * c_g[i0];
                    s_row[i0] = s;
                }
                out[t * nh * hd + h * hd + i1] = sum + x_val * df[h];
            }
        }
    }
    out
}

#[test]
fn mamba2_scan_bit_identical_to_serial_and_chunked_equals_single_token() {
    let be = CpuBackend::new();
    let pool = be.pool();
    for &(rr, nh, hd, ds, ng) in &[
        (1usize, 4usize, 8usize, 16usize, 1usize),
        (5, 4, 8, 16, 1),
        (6, 16, 8, 16, 2),
        (3, 8, 4, 12, 4),
        (7, 32, 16, 32, 8),
    ] {
        let xf: Vec<f32> = (0..rr * nh * hd).map(|i| conv_pat(21, i)).collect();
        let bf: Vec<f32> = (0..rr * ng * ds).map(|i| conv_pat(22, i)).collect();
        let cf: Vec<f32> = (0..rr * ng * ds).map(|i| conv_pat(23, i)).collect();
        let dtf: Vec<f32> = (0..rr * nh).map(|i| conv_pat(24, i)).collect();
        let af: Vec<f32> = (0..nh).map(|i| -0.5 - 0.1 * (i as f32)).collect();
        let df: Vec<f32> = (0..nh).map(|i| conv_pat(25, i)).collect();
        let dtb: Vec<f32> = (0..nh).map(|i| conv_pat(26, i)).collect();
        let st0: Vec<f32> = (0..nh * hd * ds).map(|i| conv_pat(27, i)).collect();

        let mut st_ref = st0.clone();
        let out_ref = mamba2_scan_ref(
            &xf,
            &bf,
            &cf,
            &dtf,
            &af,
            &df,
            &dtb,
            &mut st_ref,
            rr,
            nh,
            hd,
            ds,
            ng,
        );

        let mut st_par = st0.clone();
        let out_par = mamba2_scan(
            pool,
            &xf,
            &bf,
            &cf,
            &dtf,
            &af,
            &df,
            &dtb,
            &mut st_par,
            rr,
            nh,
            hd,
            ds,
            ng,
        );
        assert_eq!(out_par, out_ref, "output mismatch rr={rr} nh={nh}");
        assert_eq!(st_par, st_ref, "state mismatch rr={rr} nh={nh}");

        // Stepping one token at a time must match chunked execution bit for bit.
        let mut st_step = st0;
        let mut out_step = Vec::with_capacity(out_par.len());
        for t in 0..rr {
            let o = mamba2_scan(
                pool,
                &xf[t * nh * hd..(t + 1) * nh * hd],
                &bf[t * ng * ds..(t + 1) * ng * ds],
                &cf[t * ng * ds..(t + 1) * ng * ds],
                &dtf[t * nh..(t + 1) * nh],
                &af,
                &df,
                &dtb,
                &mut st_step,
                1,
                nh,
                hd,
                ds,
                ng,
            );
            out_step.extend_from_slice(&o);
        }
        assert_eq!(out_step, out_par, "stepped output mismatch rr={rr}");
        assert_eq!(st_step, st_par, "stepped state mismatch rr={rr}");
    }
}

#[test]
fn mamba2_scan_ablations_move_output() {
    let be = CpuBackend::new();
    let pool = be.pool();
    let (rr, nh, hd, ds, ng) = (3usize, 4usize, 4usize, 8usize, 2usize);
    let xf: Vec<f32> = (0..rr * nh * hd).map(|i| conv_pat(31, i)).collect();
    let bf: Vec<f32> = (0..rr * ng * ds).map(|i| conv_pat(32, i)).collect();
    let cf: Vec<f32> = (0..rr * ng * ds).map(|i| conv_pat(33, i)).collect();
    let dtf: Vec<f32> = (0..rr * nh).map(|i| conv_pat(34, i)).collect();
    let af: Vec<f32> = vec![-0.4, -0.7, -1.1, -1.5];
    let df: Vec<f32> = vec![0.3, -0.2, 0.5, 0.8];
    let dtb: Vec<f32> = vec![0.1, -0.3, 0.2, 0.4];
    let st0: Vec<f32> = (0..nh * hd * ds).map(|i| conv_pat(35, i)).collect();

    let run = |a: &[f32], d: &[f32], dt_b: &[f32]| {
        let mut st = st0.clone();
        mamba2_scan(
            pool, &xf, &bf, &cf, &dtf, a, d, dt_b, &mut st, rr, nh, hd, ds, ng,
        )
    };
    let base = run(&af, &df, &dtb);
    let mut alt_a = af.clone();
    alt_a[0] = -3.0;
    assert_ne!(run(&alt_a, &df, &dtb), base, "ssm_a ablation moved nothing");
    let mut alt_d = df.clone();
    alt_d[0] = 0.0;
    assert_ne!(run(&af, &alt_d, &dtb), base, "ssm_d ablation moved nothing");
    let mut alt_dtb = dtb.clone();
    alt_dtb[0] = 2.0;
    assert_ne!(
        run(&af, &df, &alt_dtb),
        base,
        "dt_bias ablation moved nothing"
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "serial reference mirrors `kda_scan` without the thread pool"
)]
fn kda_scan_ref(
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
    gate_lower_bound: Option<f32>,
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
                *x /= qn;
            }
            for x in kh.iter_mut() {
                *x /= kn;
            }
            let beta = 1.0 / (1.0 + math::exp(-bf[bb + h]));
            let sh = &mut st[h * kd * vd..(h + 1) * kd * vd];
            for kk in 0..kd {
                let z = af[t * nv * kd + h * kd + kk] + dtb[h * kd + kk];
                let g = match gate_lower_bound {
                    Some(lb) => lb * (1.0 / (1.0 + math::exp(-((-acoef[h]) * z)))),
                    None => {
                        let sp = z.max(0.0) + math::ln_1p(math::exp(-z.abs()));
                        acoef[h] * sp
                    }
                };
                let decay = math::exp(g);
                let row = &mut sh[kk * vd..kk * vd + vd];
                for x in row.iter_mut() {
                    *x *= decay;
                }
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
            for x in oh.iter_mut() {
                *x *= qscale;
            }
        }
    }
    out
}

#[test]
fn kda_scan_bit_identical_to_serial() {
    let be = CpuBackend::new();
    let pool = be.pool();
    let eps = 1e-5f32;
    for &(rr, nv, nk, kd, vd) in &[
        (1usize, 4usize, 4usize, 16usize, 16usize),
        (5, 4, 4, 16, 16),
        (6, 16, 16, 128, 128),
        (4, 8, 2, 16, 32),
    ] {
        let qf: Vec<f32> = (0..rr * nk * kd).map(|i| conv_pat(11, i)).collect();
        let kf: Vec<f32> = (0..rr * nk * kd).map(|i| conv_pat(12, i)).collect();
        let vf: Vec<f32> = (0..rr * nv * vd).map(|i| conv_pat(13, i)).collect();
        let bf: Vec<f32> = (0..rr * nv).map(|i| conv_pat(14, i)).collect();
        let af: Vec<f32> = (0..rr * nv * kd).map(|i| conv_pat(15, i)).collect();
        let acoef: Vec<f32> = (0..nv).map(|i| -0.2 - 0.1 * i as f32).collect();
        let dtb: Vec<f32> = (0..nv * kd).map(|i| conv_pat(17, i)).collect();
        let st0: Vec<f32> = (0..nv * kd * vd).map(|i| conv_pat(18, i)).collect();

        for gate_lower_bound in [None, Some(-5.0)] {
            let mut st_ref = st0.clone();
            let out_ref = kda_scan_ref(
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
                gate_lower_bound,
            );
            let mut st_par = st0.clone();
            let out_par = kda_scan(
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
                gate_lower_bound,
            );
            assert_eq!(
                out_par, out_ref,
                "kda output mismatch at rr={rr} nv={nv} nk={nk} kd={kd} vd={vd} lb={gate_lower_bound:?}"
            );
            assert_eq!(
                st_par, st_ref,
                "kda state mismatch at rr={rr} nv={nv} nk={nk} kd={kd} vd={vd} lb={gate_lower_bound:?}"
            );
        }
    }
}

#[test]
fn kda_scan_chunked_equals_serial_state_and_output() {
    let be = CpuBackend::new();
    let pool = be.pool();
    let (rr, nv, nk, kd, vd) = (7usize, 4usize, 4usize, 16usize, 16usize);
    let qf: Vec<f32> = (0..rr * nk * kd).map(|i| conv_pat(21, i)).collect();
    let kf: Vec<f32> = (0..rr * nk * kd).map(|i| conv_pat(22, i)).collect();
    let vf: Vec<f32> = (0..rr * nv * vd).map(|i| conv_pat(23, i)).collect();
    let bf: Vec<f32> = (0..rr * nv).map(|i| conv_pat(24, i)).collect();
    let af: Vec<f32> = (0..rr * nv * kd).map(|i| conv_pat(25, i)).collect();
    let acoef: Vec<f32> = (0..nv).map(|i| -0.3 - 0.1 * i as f32).collect();
    let dtb: Vec<f32> = (0..nv * kd).map(|i| conv_pat(26, i)).collect();
    let st0: Vec<f32> = (0..nv * kd * vd).map(|i| conv_pat(27, i)).collect();

    for gate_lower_bound in [None, Some(-5.0)] {
        let mut st_whole = st0.clone();
        let out_whole = kda_scan(
            pool,
            &qf,
            &kf,
            &vf,
            &bf,
            &af,
            &acoef,
            &dtb,
            &mut st_whole,
            rr,
            nv,
            nk,
            kd,
            vd,
            1e-5,
            gate_lower_bound,
        );

        let mut st_chunked = st0.clone();
        let mut out_chunked = Vec::with_capacity(rr * nv * vd);
        let mut pos = 0usize;
        for chunk in [3usize, 2, 1, 1] {
            let out_c = kda_scan(
                pool,
                &qf[pos * nk * kd..(pos + chunk) * nk * kd],
                &kf[pos * nk * kd..(pos + chunk) * nk * kd],
                &vf[pos * nv * vd..(pos + chunk) * nv * vd],
                &bf[pos * nv..(pos + chunk) * nv],
                &af[pos * nv * kd..(pos + chunk) * nv * kd],
                &acoef,
                &dtb,
                &mut st_chunked,
                chunk,
                nv,
                nk,
                kd,
                vd,
                1e-5,
                gate_lower_bound,
            );
            out_chunked.extend_from_slice(&out_c);
            pos += chunk;
        }
        assert_eq!(out_chunked, out_whole);
        assert_eq!(st_chunked, st_whole);
    }
}

#[test]
fn kda_per_dim_decay_and_lower_bound_ablations() {
    let be = CpuBackend::new();
    let pool = be.pool();
    let (rr, nv, nk, kd, vd) = (4usize, 2usize, 2usize, 8usize, 8usize);
    let qf: Vec<f32> = (0..rr * nk * kd).map(|i| conv_pat(31, i)).collect();
    let kf: Vec<f32> = (0..rr * nk * kd).map(|i| conv_pat(32, i)).collect();
    let vf: Vec<f32> = (0..rr * nv * vd).map(|i| conv_pat(33, i)).collect();
    let bf: Vec<f32> = (0..rr * nv).map(|i| conv_pat(34, i)).collect();
    let af: Vec<f32> = (0..rr * nv * kd).map(|i| conv_pat(35, i)).collect();
    let acoef: Vec<f32> = (0..nv).map(|i| -0.4 - 0.2 * i as f32).collect();
    let dtb: Vec<f32> = (0..nv * kd).map(|i| conv_pat(36, i)).collect();
    let st0: Vec<f32> = (0..nv * kd * vd).map(|i| conv_pat(37, i)).collect();

    let mut st_full = st0.clone();
    let out_full = kda_scan(
        pool,
        &qf,
        &kf,
        &vf,
        &bf,
        &af,
        &acoef,
        &dtb,
        &mut st_full,
        rr,
        nv,
        nk,
        kd,
        vd,
        1e-5,
        None,
    );

    // Collapsing per-key-dim decay to a head-uniform scalar must change output and state.
    let af_uniform: Vec<f32> = (0..rr * nv)
        .flat_map(|i| std::iter::repeat_n(af[i * kd], kd))
        .collect();
    let mut st_uniform = st0.clone();
    let out_uniform = kda_scan(
        pool,
        &qf,
        &kf,
        &vf,
        &bf,
        &af_uniform,
        &acoef,
        &dtb,
        &mut st_uniform,
        rr,
        nv,
        nk,
        kd,
        vd,
        1e-5,
        None,
    );
    assert_ne!(out_full, out_uniform);
    assert_ne!(st_full, st_uniform);

    // Lower-bounded sigmoid gate must differ from unbounded softplus gate.
    let mut st_lb = st0;
    let out_lb = kda_scan(
        pool,
        &qf,
        &kf,
        &vf,
        &bf,
        &af,
        &acoef,
        &dtb,
        &mut st_lb,
        rr,
        nv,
        nk,
        kd,
        vd,
        1e-5,
        Some(-5.0),
    );
    assert_ne!(out_full, out_lb);
    assert_ne!(st_full, st_lb);
}

#[test]
fn kda_strided_execution_matches_packed() {
    use infr_core::backend::{Backend, Bindings, BufferUsage};
    use infr_core::graph::Graph;
    use infr_core::tensor::{DType, TensorDesc};

    let be = CpuBackend::new();
    let (rr, nv, nk, kd) = (3usize, 2usize, 2usize, 8usize);
    let inner = nv * kd;
    let stride = 3 * inner;
    let qf: Vec<f32> = (0..rr * inner).map(|i| conv_pat(41, i)).collect();
    let kf: Vec<f32> = (0..rr * inner).map(|i| conv_pat(42, i)).collect();
    let vf: Vec<f32> = (0..rr * inner).map(|i| conv_pat(43, i)).collect();
    let mut qkv = vec![0f32; rr * stride];
    for t in 0..rr {
        qkv[t * stride..t * stride + inner].copy_from_slice(&qf[t * inner..(t + 1) * inner]);
        qkv[t * stride + inner..t * stride + 2 * inner]
            .copy_from_slice(&kf[t * inner..(t + 1) * inner]);
        qkv[t * stride + 2 * inner..t * stride + 3 * inner]
            .copy_from_slice(&vf[t * inner..(t + 1) * inner]);
    }
    let bf: Vec<f32> = (0..rr * nv).map(|i| conv_pat(44, i)).collect();
    let af: Vec<f32> = (0..rr * nv * kd).map(|i| conv_pat(45, i)).collect();
    let acoef = [-0.5f32, -1.0f32];
    let dtb: Vec<f32> = (0..nv * kd).map(|i| conv_pat(46, i)).collect();
    let st0: Vec<f32> = (0..nv * kd * kd).map(|i| conv_pat(47, i)).collect();

    let run_case = |strided: bool| {
        let mut g = Graph::new();
        let f32s = |dims: &[usize]| TensorDesc::new(dims.to_vec(), DType::F32);
        let (q, k, v) = if strided {
            let s = g.input(f32s(&[rr, stride]));
            (s, s, s)
        } else {
            (
                g.input(f32s(&[rr, inner])),
                g.input(f32s(&[rr, inner])),
                g.input(f32s(&[rr, inner])),
            )
        };
        let b = g.input(f32s(&[rr, nv]));
        let a = g.input(f32s(&[rr, inner]));
        let a_coef = g.weight(f32s(&[nv]));
        let dt_bias = g.weight(f32s(&[inner]));
        let state = g.input(f32s(&[nv * kd * kd]));
        let dst = g.output(f32s(&[rr, inner]));
        g.push(Op::Kda {
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows: rr as u32,
            n_vhead: nv as u32,
            n_khead: nk as u32,
            head_k: kd as u32,
            head_v: kd as u32,
            eps: 1e-5,
            gate_lower_bound: None,
            src_stride: if strided { stride as u32 } else { 0 },
        });
        let alloc_upload = |usage, data: &[f32]| {
            let buf = be.alloc(std::mem::size_of_val(data), usage).unwrap();
            be.upload(buf.as_ref(), bytemuck::cast_slice(data)).unwrap();
            buf
        };
        let qkv_b = alloc_upload(BufferUsage::Activations, &qkv);
        let qb = alloc_upload(BufferUsage::Activations, &qf);
        let kb = alloc_upload(BufferUsage::Activations, &kf);
        let vb = alloc_upload(BufferUsage::Activations, &vf);
        let bb = alloc_upload(BufferUsage::Activations, &bf);
        let ab = alloc_upload(BufferUsage::Activations, &af);
        let acb = alloc_upload(BufferUsage::Weights, &acoef);
        let dtb_b = alloc_upload(BufferUsage::Weights, &dtb);
        let sb = alloc_upload(BufferUsage::KvCache, &st0);
        let ob = be.alloc(rr * inner * 4, BufferUsage::Staging).unwrap();
        let mut bindings = Bindings::new();
        if strided {
            bindings.bind(q, qkv_b.as_ref());
        } else {
            bindings
                .bind(q, qb.as_ref())
                .bind(k, kb.as_ref())
                .bind(v, vb.as_ref());
        }
        bindings
            .bind(b, bb.as_ref())
            .bind(a, ab.as_ref())
            .bind(a_coef, acb.as_ref())
            .bind(dt_bias, dtb_b.as_ref())
            .bind(state, sb.as_ref())
            .bind(dst, ob.as_ref());
        let plan = be.compile(&g).unwrap();
        be.execute(plan.as_ref(), &bindings).unwrap();
        let mut out = vec![0f32; rr * inner];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        let mut st_out = vec![0f32; st0.len()];
        be.download(sb.as_ref(), bytemuck::cast_slice_mut(&mut st_out))
            .unwrap();
        (out, st_out)
    };

    assert_eq!(run_case(true), run_case(false));
}
