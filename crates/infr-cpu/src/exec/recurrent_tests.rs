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
