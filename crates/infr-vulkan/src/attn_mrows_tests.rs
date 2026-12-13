//! Accuracy of the rows-batched split-K attention kernel (`attn_partial_mrows_c256`, and its
//! `_bda` twin the adapter dispatches) at the small row counts and the cache depths that
//! `attn_mrows.min_rows` / `attn_mrows.min_kv` admit on a device whose row lowers `min_rows`
//! (`radv-rdna4-mrows-min-rows`): 3 to 11 query rows over 8192 or more keys. On Qwen3 (8 kv heads,
//! hd 128) 8 or more rows take `attn_flash` at that depth (`rows * nkv >= attn_flash.min_head_rows`
//! at `kv >= attn_flash.min_kv_deep`), so the row moves 3 to 7 rows there; 8 to 11 rows only reach
//! the tier on shapes flash does not take, which the hd 64 shape stands for.
//!
//! No other check reaches that corner. `attn_partial_mrows_bda_matches_bound` compares the pointer
//! build with the bound build at 4 rows and 400 keys; the tolerance gate's prompts end below 8192
//! keys; and the bounded deep case (`gate_deep`) has no chunk-height knob, so its runs prefill in
//! chunks of 1024 or 32 rows (`measure_gpu_tolerance` with `INFR_TOL_DEPTH` and `INFR_TOL_UBATCH`
//! can run the deep prompt at a small chunk height; `docs/perf/devices/rx9060xt-radv.md` has what
//! it showed for this row).
//!
//! Each case is run through three routes against one host reference, which holds the same f16
//! inputs in f64: the bound build and the pointer build of the rows-batched kernel, and the per-row
//! split-K pass (`attn_partial_bda`) that those row counts take when the row is absent, so the
//! errors of the route a row replaces and the route it adds read side by side. The test exercises
//! the kernels, not the adapter's routing decision: which route a shape takes is read off the
//! profile run in the device page and held by `batched_attn_ok`'s unit tests.
//!
//! The inputs are made sharp on purpose. Near-uniform softmax weights over thousands of keys make
//! any one key's share tiny, so a wrong mask would hide under any tolerance. Here each row's own
//! newest key (position `pos + i`, the diagonal) is a dominant key, and its K and V differ per kv
//! head, so the rows see different numbers of dominant keys and the heads see different values: a
//! mask, a scale or a q-head to kv-head mapping that is wrong moves the output by far more than
//! the bound. That was shown, by perturbing the host reference, for a mask one position long, a
//! scale 1% off and the mapping `h % nkv`; a single wrong non-dominant key, or a dropped chunk of
//! them, is not claimed.
#[cfg(test)]
mod tests {
    use crate::adapter::{ATTN_MROWS_CHUNK, ATTN_SPLIT};
    use crate::recorder::capture_test_grids;
    use crate::VulkanBackend;
    use infr_core::backend::{Backend, Buffer, BufferUsage};

    /// `(nh, nkv, hd)`: Qwen3's attention shapes (0.6B and 1.7B, 8B) with a q-heads to
    /// kv-heads ratio above 1, and an hd = 64 shape the tier also admits (`hd <= 128`).
    const SHAPES: &[(usize, usize, usize)] = &[(16, 8, 128), (32, 8, 128), (8, 2, 64)];
    const ROWS: &[usize] = &[3, 4, 8, 11];
    /// 8192 is the default `attn_mrows.min_kv` and a multiple of the chunk; 8192 + 77 is not.
    const KV_LENS: &[usize] = &[8192, 8192 + 77];

    fn f16_round(v: f32) -> f32 {
        half::f16::from_f32(v).to_f32()
    }

    fn upload_f16(be: &VulkanBackend, usage: BufferUsage, v: &[f32]) -> Box<dyn Buffer> {
        let bits: Vec<u16> = v
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let b = be.alloc(bits.len() * 2, usage).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(&bits)).unwrap();
        b
    }

    /// The f16-exact Q, K and V of one case. Q has a positive bias, so its dot with a dominant K
    /// row is large; every other key is zero-mean noise. The dominant key of row `i` is at
    /// position `pos + i`; on kv head `g` its K is `1 + g / 16` in every element and its V is
    /// `1 + i / 2 + g`, so the heads, and the rows, see different values.
    fn inputs(
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let noise = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| f16_round((((i * 13 + salt) % 29) as f32 - 14.0) * 0.05))
                .collect()
        };
        let q: Vec<f32> = noise(rows * nh * hd, 1)
            .into_iter()
            .map(|x| f16_round(x + 0.5))
            .collect();
        let mut k = noise(kv_len * nkv * hd, 2);
        let mut v = noise(kv_len * nkv * hd, 3);
        let pos = kv_len - rows;
        for i in 0..rows {
            for g in 0..nkv {
                let at = ((pos + i) * nkv + g) * hd;
                k[at..at + hd].fill(1.0 + g as f32 / 16.0);
                v[at..at + hd].fill(1.0 + (i / 2) as f32 + g as f32);
            }
        }
        (q, k, v)
    }

    /// Row `i` attends to keys `0..=pos + i`; q head `h` reads kv head `h / (nh / nkv)`.
    #[allow(clippy::too_many_arguments)]
    fn host_reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
    ) -> Vec<f64> {
        let scale = 1.0 / (hd as f64).sqrt();
        let pos = kv_len - rows;
        let mut o = vec![0f64; rows * nh * hd];
        for i in 0..rows {
            let n = pos + i + 1;
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let qb = (i * nh + h) * hd;
                let score = |j: usize| -> f64 {
                    let kb = (j * nkv + kvh) * hd;
                    (0..hd)
                        .map(|x| f64::from(q[qb + x]) * f64::from(k[kb + x]))
                        .sum::<f64>()
                        * scale
                };
                let s: Vec<f64> = (0..n).map(score).collect();
                let mx = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let l: f64 = s.iter().map(|x| (x - mx).exp()).sum();
                for (j, sj) in s.iter().enumerate() {
                    let p = (sj - mx).exp() / l;
                    let vb = (j * nkv + kvh) * hd;
                    for x in 0..hd {
                        o[qb + x] += p * f64::from(v[vb + x]);
                    }
                }
            }
        }
        o
    }

    /// The pass-1 kernel a case is run through.
    #[derive(Clone, Copy)]
    enum Route {
        /// `attn_partial_mrows_c256`, K/V bound.
        MrowsBound,
        /// `attn_partial_mrows_c256_bda`, K/V by device address: what the adapter dispatches.
        MrowsBda,
        /// `attn_partial_bda`, one row per workgroup: the route below `attn_mrows.min_rows`.
        PerRowBda,
    }

    impl Route {
        fn kernel(self) -> &'static str {
            match self {
                Route::MrowsBound => "attn_partial_mrows_c256",
                Route::MrowsBda => "attn_partial_mrows_c256_bda",
                Route::PerRowBda => "attn_partial_bda",
            }
        }

        /// The chunk the adapter cuts `kv_len` keys into on this route: the rows-batched kernel's
        /// fixed one, and the per-row split-K pass's adaptive one.
        fn chunk(self, kv_len: usize) -> usize {
            match self {
                Route::PerRowBda => infr_core::tier::adaptive_chunk(kv_len, &ATTN_SPLIT),
                Route::MrowsBound | Route::MrowsBda => ATTN_MROWS_CHUNK,
            }
        }
    }

    /// The worst-case error of one route on one case, from the shape and the inputs alone.
    ///
    /// An output is a convex combination of V rows, so it is at most `vmax` in magnitude, and a
    /// relative error `e` in the normalised weights moves it by at most `2 * e * vmax` (the
    /// numerator and the denominator each carry it). Each weight is an f32 evaluation of
    /// `exp(score - max)` over the sum of a chunk's weights, so `e` collects: the sums within a
    /// chunk (`chunk` terms: the weight sum, and the weighted V sum) and the combine over the
    /// chunks (`n_chunks` terms), each `gamma_n = n u / (1 - n u)` with `u = 2^-24`; and the score
    /// itself, a dot product of `hd` terms, whose absolute error `gamma_hd * hd * qmax * kmax *
    /// scale` shifts the exponent and so the weight by the same relative amount.
    fn bound(route: Route, (q, k, v): (&[f32], &[f32], &[f32]), kv_len: usize, hd: usize) -> f64 {
        let u = f64::powi(2.0, -24);
        let gamma = |n: usize| n as f64 * u / (1.0 - n as f64 * u);
        let max_abs = |x: &[f32]| x.iter().fold(0f64, |m, e| m.max(f64::from(e.abs())));
        let chunk = route.chunk(kv_len);
        let score_err = gamma(hd) * hd as f64 * max_abs(q) * max_abs(k) / (hd as f64).sqrt();
        2.0 * max_abs(v) * (gamma(chunk + kv_len.div_ceil(chunk)) + score_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_route(
        be: &VulkanBackend,
        route: Route,
        (q, k, v): (&[f32], &[f32], &[f32]),
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
    ) -> (Vec<f32>, Vec<&'static str>) {
        let pos = kv_len - rows;
        let batched = !matches!(route, Route::PerRowBda);
        let chunk = route.chunk(kv_len);
        let n_chunks = kv_len.div_ceil(chunk);
        let bq = upload_f16(be, BufferUsage::Activations, q);
        let bk = upload_f16(be, BufferUsage::KvCache, k);
        let bv = upload_f16(be, BufferUsage::KvCache, v);
        let o_bytes = rows * nh * hd * 4;
        let o = be.alloc(o_bytes, BufferUsage::Activations).unwrap();
        let pm = be
            .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pl = be
            .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pacc = be
            .alloc(rows * nh * n_chunks * hd * 4, BufferUsage::Activations)
            .unwrap();
        let ((), grids) = capture_test_grids(|| {
            let rec = be.recorder().unwrap();
            if matches!(route, Route::MrowsBound) {
                rec.attn_kv_split(
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    o.as_ref(),
                    pm.as_ref(),
                    pl.as_ref(),
                    pacc.as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    0.0,
                    0,
                    None,
                    false,
                    false,
                    0,
                    batched,
                );
            } else {
                rec.attn_kv_split_at(
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    bk.device_addr().expect("a KvCache buffer has an address"),
                    bv.device_addr().expect("a KvCache buffer has an address"),
                    o.as_ref(),
                    pm.as_ref(),
                    pl.as_ref(),
                    pacc.as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    0.0,
                    0,
                    None,
                    false,
                    false,
                    0,
                    batched,
                    None,
                );
            }
            rec.finish().unwrap();
        });
        let mut bytes = vec![0u8; o_bytes];
        be.download(o.as_ref(), &mut bytes).unwrap();
        (
            bytemuck::cast_slice::<u8, f32>(&bytes).to_vec(),
            grids.into_iter().map(|(name, _)| name).collect(),
        )
    }

    /// Rows-batched split-K attention at 3 to 11 rows over 8192 or more keys, on the bound and the
    /// pointer builds, against an f64 host reference over the same f16 inputs; the per-row
    /// split-K pass it displaces is run on the same cases, each route held to its own [`bound`]
    /// (derived from the summation depths of its chunk and combine, not fitted to the outputs).
    /// The measured errors, printed per case, are far below it.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_partial_mrows_small_rows_deep_matches_host_reference() {
        let be = VulkanBackend::new_with(std::sync::Arc::new(crate::test_config())).unwrap();
        let routes = [Route::MrowsBound, Route::MrowsBda, Route::PerRowBda];
        let mut worst = [0f64; 3];
        for &(nh, nkv, hd) in SHAPES {
            for &rows in ROWS {
                for &kv_len in KV_LENS {
                    let (q, k, v) = inputs(rows, kv_len, nh, nkv, hd);
                    let want = host_reference(&q, &k, &v, rows, kv_len, nh, nkv, hd);
                    for (r, route) in routes.into_iter().enumerate() {
                        let (got, dispatched) =
                            run_route(&be, route, (&q, &k, &v), rows, kv_len, nh, nkv, hd);
                        // The route ran: its kernel is the only pass-1 kernel dispatched.
                        let pass1: Vec<_> = dispatched
                            .iter()
                            .filter(|n| n.starts_with("attn_partial"))
                            .collect();
                        assert_eq!(
                            pass1,
                            [&route.kernel()],
                            "pass-1 kernels dispatched, of all {dispatched:?}"
                        );
                        let tol = bound(route, (&q, &k, &v), kv_len, hd);
                        let err = got
                            .iter()
                            .zip(&want)
                            .map(|(a, b)| (f64::from(*a) - b).abs())
                            .fold(
                                0f64,
                                |m, e| if e.is_nan() { f64::INFINITY } else { m.max(e) },
                            );
                        println!(
                            "{} rows={rows} kv={kv_len} nh={nh}/{nkv} hd={hd}: max_err {err:e} \
                             (bound {tol:e})",
                            route.kernel()
                        );
                        assert!(
                            err < tol,
                            "{} rows={rows} kv={kv_len} nh={nh}/{nkv} hd={hd}: max_err {err:e} \
                             over the bound {tol:e}",
                            route.kernel()
                        );
                        worst[r] = worst[r].max(err);
                    }
                }
            }
        }
        for (route, w) in routes.into_iter().zip(worst) {
            println!("worst over every case: {} max_err {w:e}", route.kernel());
        }
    }
}
