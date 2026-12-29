//! Accuracy of the rows-batched split-K attention kernel (`attn_partial_mrows_c256`, and its
//! `_bda` twin the adapter dispatches) at the small row counts and cache depths that
//! `attn_mrows.min_rows` and `attn_mrows.min_kv` admit when `min_rows` is lowered: 3 to 11 query
//! rows over 8192 or more keys. On Qwen3 (8 kv heads, hd 128) 8 or more rows take `attn_flash` at
//! that depth (`rows * nkv >= attn_flash.min_head_rows` at `kv >= attn_flash.min_kv_deep`), so a
//! lowered `min_rows` moves 3 to 7 rows there; 8 to 11 rows reach the tier only on shapes flash
//! does not take, which the hd 64 shape stands for. The context is "The RDNA4 RADV mrows row, ub3
//! to ub7" in `docs/testing/gpu-tolerance/yarn-and-depth.md`.
//!
//! No other check reaches that corner. `attn_partial_mrows_bda_matches_bound` compares the pointer
//! build with the bound build at 4 rows and 400 keys; the tolerance gate's prompts end below 8192
//! keys; and the bounded deep case (`gate_deep`) has no chunk-height knob, so its runs prefill in
//! chunks of 1024 or 32 rows (`measure_gpu_tolerance` with `INFR_TOL_DEPTH` and `INFR_TOL_UBATCH`
//! can run the deep prompt at a small chunk height; that section has what it showed).
//!
//! Two tests. The first runs each case through three routes against one f64 host reference over the
//! same f16 inputs: the bound build and the pointer build of the rows-batched kernel, and the
//! per-row split-K pass (`attn_partial_bda`, or its row-major twin `attn_partial_bda_rx` under
//! `attn_split.rows_x`) that those row counts take at the default `min_rows`, so the errors of the
//! route being replaced and the route being added read side by side. Both tests run the per-row
//! pass with that setting pinned off and pinned on, whatever the device's own tuning says, so each
//! of the two kernels is held to the bound on every device. The first test's inputs are made sharp
//! on purpose: near-uniform softmax weights over thousands of keys make any one key's share tiny,
//! so a wrong mask would hide under any tolerance. Each row's own newest key (position `pos + i`,
//! the diagonal) is a dominant key whose K and V differ per kv head, so a mask, a scale or a q-head
//! to kv-head mapping that is wrong moves the output by far more than the bound. That was shown, by
//! perturbing the host reference, for a mask one position long, a scale 1% off and the mapping
//! `h % nkv`; a single wrong non-dominant key, or a dropped chunk of them, is not claimed.
//!
//! The second compares the rows-batched kernel with the per-row pass directly, on noisy inputs
//! with no planted key, under a much tighter bound and with a signed-bias check. Both routes share
//! `attn_combine.comp` and the inputs, so a bias they share cancels in their difference: the
//! asserted bias check is on that difference, and "the rows-batched kernel is no more biased than
//! the route it replaces" is exactly that mean being within noise of zero. Each route's own mean
//! error against the f64 reference is printed in absolute units with its standard error, and not
//! asserted: the GPU's `exp` may differ from f64 by up to 3 + 2|x| ULP, so a small bias against
//! f64 is legitimate.
#[cfg(test)]
pub mod tests {
    use crate::VulkanBackend;
    use crate::adapter::{ATTN_MROWS_CHUNK, ATTN_SPLIT};
    use crate::recorder::capture_test_grids;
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

    pub fn upload_f16(be: &VulkanBackend, usage: BufferUsage, v: &[f32]) -> Box<dyn Buffer> {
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
    pub fn inputs(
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

    /// The pass-1 kernel a case is run through.
    #[derive(Clone, Copy)]
    pub enum Route {
        /// `attn_partial_mrows_c256`, K/V bound.
        MrowsBound,
        /// `attn_partial_mrows_c256_bda`, K/V by device address: what the adapter dispatches.
        MrowsBda,
        /// `attn_partial_bda`, one row per workgroup, or its row-major twin `attn_partial_bda_rx`
        /// under `attn_split.rows_x`: the route below `attn_mrows.min_rows`.
        PerRowBda,
        /// `attn_partial_mrows_c256_sg16`: the 16-lane build (`attn_mrows.subgroup` 16), K/V bound.
        MrowsBoundSg16,
        /// `attn_partial_mrows_c256_bda_sg16`: the 16-lane build, K/V by device address.
        MrowsBdaSg16,
    }

    impl Route {
        /// The kernel the recorder picks for more than one query row with `attn_split.rows_x` =
        /// `rows_x`, which moves only the per-row pass.
        fn kernel(self, rows_x: bool) -> &'static str {
            match self {
                Self::MrowsBound => "attn_partial_mrows_c256",
                Self::MrowsBda => "attn_partial_mrows_c256_bda",
                Self::PerRowBda if rows_x => "attn_partial_bda_rx",
                Self::PerRowBda => "attn_partial_bda",
                Self::MrowsBoundSg16 => "attn_partial_mrows_c256_sg16",
                Self::MrowsBdaSg16 => "attn_partial_mrows_c256_bda_sg16",
            }
        }

        /// The chunk the adapter cuts `kv_len` keys into on this route: the rows-batched kernel's
        /// fixed one, and the per-row split-K pass's adaptive one.
        fn chunk(self, kv_len: usize) -> usize {
            match self {
                Self::PerRowBda => infr_core::tier::adaptive_chunk(kv_len, &ATTN_SPLIT),
                Self::MrowsBound | Self::MrowsBda | Self::MrowsBoundSg16 | Self::MrowsBdaSg16 => {
                    ATTN_MROWS_CHUNK
                }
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
    /// chunks (`n_chunks` terms), each `gamma_n = n u / (1 - n u)` with `u = 2^-24`, with
    /// `EXP_ULPS` more terms for the `exp` and the `1/l` division (the same slack as
    /// [`pair_bound`]); and the score itself, a dot product of `hd` terms, whose absolute error
    /// `gamma_hd * hd * qmax * kmax * scale` shifts the exponent and so the weight by the same
    /// relative amount.
    fn bound(route: Route, (q, k, v): (&[f32], &[f32], &[f32]), kv_len: usize, hd: usize) -> f64 {
        let max_abs = |x: &[f32]| x.iter().fold(0f64, |m, e| m.max(f64::from(e.abs())));
        let chunk = route.chunk(kv_len);
        let score_err = gamma(hd) * hd as f64 * max_abs(q) * max_abs(k) / (hd as f64).sqrt();
        2.0 * max_abs(v) * (gamma(chunk + kv_len.div_ceil(chunk) + EXP_ULPS) + score_err)
    }

    /// The route ran: the kernel `be`'s tuning picks for it, for more than one query row, is the
    /// only pass-1 kernel among the dispatches.
    pub fn assert_pass1(be: &VulkanBackend, route: Route, dispatched: &[&'static str]) {
        let pass1: Vec<_> = dispatched
            .iter()
            .filter(|n| n.starts_with("attn_partial"))
            .collect();
        assert_eq!(
            pass1,
            [&route.kernel(be.tuning().attn_split_rows_x)],
            "pass-1 kernels dispatched, of all {dispatched:?}"
        );
    }

    /// `attn_split.rows_x` both ways, each with the kernel the per-row pass must then dispatch
    /// for more than one row.
    const PER_ROW_KERNELS: [(bool, &str); 2] =
        [(false, "attn_partial_bda"), (true, "attn_partial_bda_rx")];

    /// One backend per entry of `PER_ROW_KERNELS`, with the setting pinned over the device's row.
    fn per_row_backends() -> [(VulkanBackend, &'static str); 2] {
        PER_ROW_KERNELS.map(|(rows_x, kernel)| {
            let mut cfg = crate::test_config();
            cfg.kernels
                .vulkan
                .tune
                .pin("attn_split.rows_x", if rows_x { "true" } else { "false" });
            let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
            assert_eq!(be.tuning().attn_split_rows_x, rows_x);
            (be, kernel)
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per input the case varies"
    )]
    pub fn run_route(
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
            if matches!(route, Route::MrowsBound | Route::MrowsBoundSg16) {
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
    /// pointer builds, against an f64 host reference over the same f16 inputs; the per-row split-K
    /// pass it displaces is run on the same cases with `attn_split.rows_x` off and on, each kernel
    /// held to its route's [`bound`] (derived from the summation depths of its chunk and combine,
    /// not fitted to the outputs). The measured errors, printed per case, are far below it.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_partial_mrows_small_rows_deep_matches_host_reference() {
        small_rows_deep_matches_host_reference(32);
    }

    /// [`attn_partial_mrows_small_rows_deep_matches_host_reference`] with the rows-batched routes on
    /// the 16-lane builds (`attn_mrows.subgroup` 16), held to the same bound: their summation order
    /// differs, so the bound, not bit equality, is the claim. Skipped, and said so, where the device
    /// cannot pin 16.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_partial_mrows_sg16_small_rows_deep_matches_host_reference() {
        small_rows_deep_matches_host_reference(16);
    }

    /// A backend with `attn_mrows.subgroup` = `subgroup`, or `None` (after saying why) where the
    /// device runs another width than asked for. `attn_mrows.gqa_heads` is pinned to 1: a device
    /// row or setting above it dispatches a `-DGQA_G` build, not the one [`Route`] names.
    fn subgroup_backend(subgroup: u32) -> Option<VulkanBackend> {
        if subgroup == 32 {
            let mut cfg = crate::test_config();
            cfg.kernels.vulkan.tune.pin("attn_mrows.subgroup", "32");
            cfg.kernels.vulkan.tune.pin("attn_mrows.gqa_heads", "1");
            return Some(VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap());
        }
        let sg = subgroup.to_string();
        let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
            ("attn_mrows.subgroup", &sg),
            ("attn_mrows.gqa_heads", "1"),
        ]);
        let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        if be.tuning().attn_mrows_subgroup != subgroup {
            infr_testkit::note_skip(&format_args!("this device cannot pin subgroup {subgroup}"));
            return None;
        }
        Some(be)
    }

    fn small_rows_deep_matches_host_reference(subgroup: u32) {
        let Some(be) = subgroup_backend(subgroup) else {
            return;
        };
        let (bound_route, bda_route) = if subgroup == 16 {
            (Route::MrowsBoundSg16, Route::MrowsBdaSg16)
        } else {
            (Route::MrowsBound, Route::MrowsBda)
        };
        let [(off, off_kernel), (on, on_kernel)] = &per_row_backends();
        // Each arm: the route, its backend, and the literal kernel name where one is pinned.
        let arms = [
            (bound_route, &be, None),
            (bda_route, &be, None),
            (Route::PerRowBda, off, Some(*off_kernel)),
            (Route::PerRowBda, on, Some(*on_kernel)),
        ];
        let mut worst = [0f64; 4];
        for &(nh, nkv, hd) in SHAPES {
            for &rows in ROWS {
                for &kv_len in KV_LENS {
                    let (q, k, v) = inputs(rows, kv_len, nh, nkv, hd);
                    let want = reference((&q, &k, &v), rows, kv_len, nh, nkv, hd).o;
                    for (a, &(route, be, pinned)) in arms.iter().enumerate() {
                        let (got, dispatched) =
                            run_route(be, route, (&q, &k, &v), rows, kv_len, nh, nkv, hd);
                        if let Some(name) = pinned {
                            assert!(dispatched.contains(&name), "no {name} in {dispatched:?}");
                        }
                        assert_pass1(be, route, &dispatched);
                        let kernel = route.kernel(be.tuning().attn_split_rows_x);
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
                            "{kernel} rows={rows} kv={kv_len} nh={nh}/{nkv} hd={hd}: \
                             max_err {err:e} (bound {tol:e})"
                        );
                        assert!(
                            err < tol,
                            "{kernel} rows={rows} kv={kv_len} nh={nh}/{nkv} hd={hd}: \
                             max_err {err:e} over the bound {tol:e}"
                        );
                        worst[a] = worst[a].max(err);
                    }
                }
            }
        }
        for ((route, be, _), w) in arms.into_iter().zip(worst) {
            let kernel = route.kernel(be.tuning().attn_split_rows_x);
            println!("worst over every case: {kernel} max_err {w:e}");
        }
    }

    // ── The two routes against each other, on noisy inputs ───────────────────────────────────

    /// Query rows of the pairwise check: 3 to 7, the rows a lowered `min_rows` moves on Qwen3.
    const PAIR_ROWS: &[usize] = &[3, 4, 5, 6, 7];
    /// 8269 is not a multiple of the 256-key chunk; 16449 is the deep gate's prompt length.
    const PAIR_KV_LENS: &[usize] = &[8192 + 77, 16384 + 65];
    pub const PAIR_SEEDS: &[u64] = &[1, 2, 3];
    /// The spread of the scores `scale * q.k` over the keys: wide enough that the softmax weights
    /// are far from uniform, as a trained model's are.
    const SCORE_STD: f64 = 2.5;
    /// V is `V_MEAN` plus unit noise, so the outputs do not cancel to near zero and a relative
    /// error in one shows against the bound.
    const V_MEAN: f64 = 1.0;
    /// How many standard deviations of the scores (`SCORE_STD`) below the chunk's maximum a score
    /// is still counted as weighing anything.
    const SCORE_RANGE_SIGMAS: f64 = 8.0;
    /// How far below the chunk's maximum a score can sit and still weigh anything, at
    /// `SCORE_RANGE_SIGMAS` deviations. The first test's planted scores stay inside it too: its
    /// dominant keys score at most about 8 over a noise of about 0.3.
    const EXP_SCORE_RANGE: usize = (SCORE_RANGE_SIGMAS * SCORE_STD) as usize;
    /// Ulps Vulkan allows a division, `x / y`, which is 2.5, rounded up.
    const DIV_ULPS: usize = 3;
    /// The constant part of `exp`'s allowance of `3 + 2 |x|` ULP.
    pub const EXP_BASE_ULPS: usize = 3;
    /// Ulps of slack, counted into the summation depth, for the elementary functions of a weight:
    /// `exp` is allowed `EXP_BASE_ULPS + 2 |x|` ULP, which at `|x| = EXP_SCORE_RANGE` is that value,
    /// and the `1.0 / l` in `attn_combine.comp` is one `DIV_ULPS`. The `1 / sqrt(hd)` score scale is
    /// not a per-weight error: it shifts the exponents, so it belongs with the score error. In the
    /// pair test it cancels, since both shaders compute the same `1.0 / sqrt(float(hd))`; in the
    /// first test `score_err` covers it, with nothing added for it explicitly. Next to a summation
    /// depth in the hundreds it moves the bound by a few to ten percent.
    pub const EXP_ULPS: usize = EXP_BASE_ULPS + 2 * EXP_SCORE_RANGE + DIV_ULPS;
    /// A bias is flagged when the mean of the per-(row, head) means is past this many standard
    /// errors of it.
    pub const BIAS_SIGMAS: f64 = 4.0;
    /// Outputs below this magnitude (a quarter of the V mean) are left out of the ulp distance,
    /// which is meaningless where a sum cancels.
    pub const ULP_FLOOR: f64 = V_MEAN / 4.0;

    /// A seeded stream of normal draws on top of `rngr`'s splitmix64 bits.
    struct Rng(rngr::SplitMix64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(rngr::SplitMix64::new(seed))
        }

        /// A standard normal draw (Box-Muller).
        fn normal(&mut self) -> f64 {
            let unit = |x: u64| ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let (a, b) = (unit(self.0.next_u64()), unit(self.0.next_u64()));
            (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        }
    }

    /// The seed of one case's input stream: `seed`, shape `(nh, nkv, hd)`, `rows`, and `kv_len`
    /// mixed together so distinct cases do not read shifted slices of one stream.
    pub fn case_seed(
        seed: u64,
        nh: usize,
        nkv: usize,
        hd: usize,
        rows: usize,
        kv_len: usize,
    ) -> u64 {
        [nh, nkv, hd, rows, kv_len]
            .into_iter()
            .fold(seed, |mixed, v| {
                rngr::SplitMix64::new(mixed ^ v as u64).next_u64()
            })
    }

    /// Noisy f16-exact Q, K and V with no planted key: Q and K normal with
    /// `std_q * std_k = SCORE_STD`, V normal around `V_MEAN`. Mixes `seed` with the case
    /// geometry via [`case_seed`] so each case draws an independent stream.
    pub fn noisy_inputs(
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut rng = Rng::new(case_seed(seed, nh, nkv, hd, rows, kv_len));
        let std_qk = SCORE_STD.sqrt();
        let mut draw = |n: usize, mean: f64, std: f64| -> Vec<f32> {
            (0..n)
                .map(|_| f16_round((mean + std * rng.normal()) as f32))
                .collect()
        };
        (
            draw(rows * nh * hd, 0.0, std_qk),
            draw(kv_len * nkv * hd, 0.0, std_qk),
            draw(kv_len * nkv * hd, V_MEAN, 1.0),
        )
    }

    /// The f64 reference and the data the per-element bound is built from, for every output
    /// element: the output `o`, `abs_sum = sum_j w_j |v_j|` and `score_sens = sum_j w_j |v_j - o|
    /// eps_j`, with `w_j` the softmax weights and `eps_j` the worst-case absolute error of key
    /// `j`'s f32 score (a dot product of `hd` terms: `gamma_hd * sum_x |q_x k_jx| * scale`).
    pub struct Reference {
        pub(crate) o: Vec<f64>,
        pub(crate) abs_sum: Vec<f64>,
        pub(crate) score_sens: Vec<f64>,
        /// `sum_j |v_j| / l`, with `l = sum_j exp(s_j - max s)`: what an error of one unit in the
        /// unnormalised weight `exp(s_j - max s)` of every key can move the output by at most.
        pub(crate) abs_v_per_l: Vec<f64>,
    }

    /// `gamma_n = n u / (1 - n u)` with `u = 2^-24`: the worst-case relative error of an f32 sum of
    /// `n` terms.
    pub fn gamma(n: usize) -> f64 {
        let u = f64::powi(2.0, -24);
        n as f64 * u / (1.0 - n as f64 * u)
    }

    /// Row `i` attends to keys `0..=pos + i`; q head `h` reads kv head `h / (nh / nkv)`.
    pub fn reference(
        (q, k, v): (&[f32], &[f32], &[f32]),
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
    ) -> Reference {
        let scale = 1.0 / (hd as f64).sqrt();
        let pos = kv_len - rows;
        let mut r = Reference {
            o: vec![0.0; rows * nh * hd],
            abs_sum: vec![0.0; rows * nh * hd],
            score_sens: vec![0.0; rows * nh * hd],
            abs_v_per_l: vec![0.0; rows * nh * hd],
        };
        for i in 0..rows {
            let n = pos + i + 1;
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let qb = (i * nh + h) * hd;
                let mut s = vec![0f64; n];
                let mut eps = vec![0f64; n];
                for j in 0..n {
                    let kb = (j * nkv + kvh) * hd;
                    let (mut dot, mut abs) = (0.0, 0.0);
                    for x in 0..hd {
                        let t = f64::from(q[qb + x]) * f64::from(k[kb + x]);
                        dot += t;
                        abs += t.abs();
                    }
                    s[j] = dot * scale;
                    eps[j] = gamma(hd) * abs * scale;
                }
                let mx = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let l: f64 = s.iter().map(|x| (x - mx).exp()).sum();
                let w: Vec<f64> = s.iter().map(|x| (x - mx).exp() / l).collect();
                for (j, wj) in w.iter().enumerate() {
                    let vb = (j * nkv + kvh) * hd;
                    for x in 0..hd {
                        r.o[qb + x] += wj * f64::from(v[vb + x]);
                        r.abs_sum[qb + x] += wj * f64::from(v[vb + x]).abs();
                        r.abs_v_per_l[qb + x] += f64::from(v[vb + x]).abs() / l;
                    }
                }
                for (j, (wj, ej)) in w.iter().zip(&eps).enumerate() {
                    let vb = (j * nkv + kvh) * hd;
                    for x in 0..hd {
                        r.score_sens[qb + x] +=
                            wj * (f64::from(v[vb + x]) - r.o[qb + x]).abs() * ej;
                    }
                }
            }
        }
        r
    }

    /// The most two routes can differ by on an element with `abs_sum` and `score_sens`:
    /// `2 A (gamma_a + gamma_b) + 2 S`.
    ///
    /// Each route's output is an f32 evaluation of `sum_j w_j v_j` whose relative weight error is
    /// at most `gamma_d`, `d` its summation depth: the chunk's own sums (the weight sum over
    /// `chunk` keys and the weighted V sum over `chunk / 2`, so `chunk` covers both), the combine
    /// over `n_chunks`, and `EXP_ULPS`. The numerator and the denominator each carry it, so the
    /// error is at most `2 gamma_d A`, `A = sum_j w_j |v_j|`. A score error `eps_j` moves a weight
    /// by `w_j eps_j` to first order, and the output by `w_j (v_j - o) eps_j`: `S` summed over
    /// the keys, once per route. The two routes' errors add. The depth is the route's own chunk
    /// and chunk count (`Route::chunk`).
    fn pair_bound((a, b): (Route, Route), kv_len: usize, abs_sum: f64, score_sens: f64) -> f64 {
        route_weight_err(a, kv_len, abs_sum)
            + route_weight_err(b, kv_len, abs_sum)
            + 2.0 * score_sens
    }

    /// `2 A gamma_d` for one route's summation depth `d` (see [`pair_bound`]).
    pub fn route_weight_err(r: Route, kv_len: usize, abs_sum: f64) -> f64 {
        let chunk = r.chunk(kv_len);
        2.0 * abs_sum * gamma(chunk + kv_len.div_ceil(chunk) + EXP_ULPS)
    }

    /// The distance in representable f32 values between `a` and `b`.
    pub fn ulp_distance(a: f32, b: f32) -> u64 {
        let ordered = |x: f32| {
            let bits = x.to_bits() as i64;
            if bits < 0x8000_0000 {
                bits
            } else {
                0x8000_0000 - bits
            }
        };
        ordered(a).abs_diff(ordered(b))
    }

    /// The mean of `d` over (row, head) groups of `group` elements, from the per-group means, and
    /// the standard error of that mean. The groups are the independent units: the elements of
    /// one group share their softmax weights.
    pub fn bias(d: &[f64], group: usize) -> (f64, f64) {
        let means: Vec<f64> = d
            .chunks(group)
            .map(|c| c.iter().sum::<f64>() / group as f64)
            .collect();
        let n = means.len() as f64;
        let mean = means.iter().sum::<f64>() / n;
        let var = means.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, (var / n).sqrt())
    }

    /// How many standard errors a [`bias`] is from zero; 0 when every group's mean is the same
    /// zero, infinite when they are the same and not zero.
    pub fn z_score((mean, se): (f64, f64)) -> f64 {
        if se == 0.0 {
            return if mean == 0.0 { 0.0 } else { f64::INFINITY };
        }
        mean / se
    }

    /// One case's name and its [`bias`].
    pub type Case = (String, (f64, f64));

    /// What the [`bias`] values handed to [`pool`] were measured against.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Against {
        /// The f64 host reference, which no f32 output equals in every group.
        Reference,
        /// The per-row pass, whose outputs a case may match bit for bit.
        PerRow,
    }

    /// The inverse-variance weighted mean of the cases' [`bias`] values and its standard error.
    ///
    /// A case with a zero mean and a zero standard error against [`Against::PerRow`] is exact
    /// agreement, as [`z_score`] reads it: it is printed and left out, since its weight would be
    /// infinite. Where every case agrees exactly, both figures are zero.
    ///
    /// # Errors
    ///
    /// Names `what` and each case that cannot be weighted: any other standard error that is not a
    /// positive finite number, or a mean that is not finite. Taking such a case as exact would let
    /// it decide the pooled mean whatever the others say. No cases at all is an error too.
    pub fn pool(what: &str, against: Against, cases: &[Case]) -> Result<(f64, f64), String> {
        if cases.is_empty() {
            return Err(format!("{what}: no case to pool"));
        }
        let (mut total, mut sum, mut refused) = (0.0, 0.0, Vec::new());
        for (case, (mean, se)) in cases {
            let (mean, se) = (*mean, *se);
            if against == Against::PerRow && mean == 0.0 && se == 0.0 {
                println!("{what}, {case}: agrees exactly, left out of the pooled figure");
            } else if mean.is_finite() && se.is_finite() && se > 0.0 {
                let w = 1.0 / (se * se);
                total += w;
                sum += mean * w;
            } else {
                refused.push(format!(
                    "{what}, {case}: cannot pool a mean of {mean:e} with a standard error of {se:e}"
                ));
            }
        }
        if !refused.is_empty() {
            return Err(refused.join("\n"));
        }
        if total == 0.0 {
            return Ok((0.0, 0.0));
        }
        Ok((sum / total, (1.0 / total).sqrt()))
    }

    fn cases(biases: &[(f64, f64)]) -> Vec<Case> {
        biases
            .iter()
            .enumerate()
            .map(|(i, &b)| (format!("case {i}"), b))
            .collect()
    }

    #[test]
    fn pooled_values_are_weighted_by_their_inverse_variance() {
        let (mean, se) = pool("x", Against::Reference, &cases(&[(1.0, 1.0), (4.0, 2.0)])).unwrap();
        assert!((mean - 1.6).abs() < 1e-12, "{mean}");
        assert!((se - 0.8f64.sqrt()).abs() < 1e-12, "{se}");
    }

    #[test]
    fn a_case_that_matches_the_per_row_pass_exactly_is_left_out_of_the_pool() {
        let exact_and_one = cases(&[(0.0, 0.0), (5.0, 1.0)]);
        assert_eq!(pool("x", Against::PerRow, &exact_and_one), Ok((5.0, 1.0)));
        assert_eq!(
            pool("x", Against::PerRow, &cases(&[(0.0, 0.0)])),
            Ok((0.0, 0.0))
        );
    }

    #[test]
    fn a_case_with_no_standard_error_is_refused_by_name() {
        for (against, bad) in [
            (Against::Reference, (0.0, 0.0)),
            (Against::Reference, (1.0, 0.0)),
            (Against::PerRow, (1.0, 0.0)),
            (Against::PerRow, (f64::NAN, f64::NAN)),
        ] {
            let e = pool("sg kv 512", against, &cases(&[(5.0, 1.0), bad])).unwrap_err();
            assert!(e.starts_with("sg kv 512, case 1: cannot pool"), "{e}");
        }
        assert!(pool("x", Against::PerRow, &[]).is_err());
    }

    #[test]
    fn noisy_inputs_uses_distinct_streams_for_distinct_case_geometries() {
        use std::collections::HashSet;

        let mut seeds = HashSet::new();
        let mut count = 0;
        for &(nh, nkv, hd) in SHAPES {
            for &rows in PAIR_ROWS {
                for &kv_len in PAIR_KV_LENS {
                    for &seed in PAIR_SEEDS {
                        seeds.insert(case_seed(seed, nh, nkv, hd, rows, kv_len));
                        count += 1;
                    }
                }
            }
        }
        assert_eq!(seeds.len(), count);
        assert_ne!(
            case_seed(1, 32, 8, 128, 2, 16),
            case_seed(1, 16, 8, 128, 4, 16)
        );
        assert_ne!(
            case_seed(1, 16, 8, 128, 3, 16),
            case_seed(1, 16, 8, 64, 3, 16)
        );

        let (q_r2, k_r2, v_r2) = noisy_inputs(2, 16, 16, 8, 4, 1);
        let (q_r3, k_r3, v_r3) = noisy_inputs(3, 16, 16, 8, 4, 1);
        assert_ne!(q_r2, q_r3[..q_r2.len()]);
        assert_ne!(k_r2, k_r3);
        assert_ne!(v_r2, v_r3);

        let (q_32_2, k_32_2, v_32_2) = noisy_inputs(2, 16, 32, 8, 4, 1);
        let (q_16_4, k_16_4, v_16_4) = noisy_inputs(4, 16, 16, 8, 4, 1);
        assert_eq!(q_32_2.len(), q_16_4.len());
        assert_ne!(q_32_2, q_16_4);
        assert_ne!(k_32_2, k_16_4);
        assert_ne!(v_32_2, v_16_4);
    }

    /// Rows-batched split-K attention against the per-row split-K pass, on noisy inputs with
    /// no planted key (3 to 7 rows, 8269 and 16449 keys, three seeds, hd 128 with GQA and hd 64),
    /// each pass-1 kernel dispatched through the pointer build. The per-row pass runs with
    /// `attn_split.rows_x` off and on, and each of the two is compared with the rows-batched kernel
    /// on its own: every check below is per setting, the cases of one never pooled with the
    /// other's, since both read the same inputs.
    ///
    /// Three checks, two of them asserted. Every element's difference is under [`pair_bound`];
    /// the largest difference over its bound is printed and must stay below 1. The signed mean of
    /// the difference over (row, head) groups is within `BIAS_SIGMAS` standard errors of zero in
    /// every case and, pooled over the cases (the sum of the cases' z-scores over the square root
    /// of their number, itself a z-score), overall: a shift of every output, which the elementwise
    /// bound allows, would show here. The same inputs and the shared `attn_combine.comp` make a
    /// bias the routes share cancel, so that mean test is the check that the rows-batched kernel
    /// is no more biased than the route it replaces. Each route's own signed mean error against
    /// the f64 reference is printed, in absolute units with its standard error, per case and
    /// pooled by inverse variance, and is not asserted. The largest ulp distance on outputs above
    /// `ULP_FLOOR` is printed.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_partial_mrows_matches_per_row_route_on_noisy_inputs() {
        matches_per_row_route_on_noisy_inputs(32);
    }

    /// [`attn_partial_mrows_matches_per_row_route_on_noisy_inputs`] with the rows-batched route on
    /// the 16-lane build (`attn_mrows.subgroup` 16): the same bounds and the same no-bias check.
    /// Skipped, and said so, where the device cannot pin 16.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_partial_mrows_sg16_matches_per_row_route_on_noisy_inputs() {
        matches_per_row_route_on_noisy_inputs(16);
    }

    fn matches_per_row_route_on_noisy_inputs(subgroup: u32) {
        let Some(be) = subgroup_backend(subgroup) else {
            return;
        };
        let m = if subgroup == 16 {
            Route::MrowsBdaSg16
        } else {
            Route::MrowsBda
        };
        let p = Route::PerRowBda;
        let per_row = per_row_backends();
        /// What the comparison with one per-row kernel adds up to over the cases.
        #[derive(Default)]
        struct Pair {
            max_ratio: f64,
            max_ulp: u64,
            z_d_worst: f64,
            z_d_sum: f64,
            errs_p: Vec<Case>,
        }
        let mut pairs: [Pair; 2] = Default::default();
        let mut errs_m = Vec::new();
        for &(nh, nkv, hd) in SHAPES {
            for &rows in PAIR_ROWS {
                for &kv_len in PAIR_KV_LENS {
                    for &seed in PAIR_SEEDS {
                        let tag =
                            format!("rows={rows} kv={kv_len} nh={nh}/{nkv} hd={hd} seed={seed}");
                        let (q, k, v) = noisy_inputs(rows, kv_len, nh, nkv, hd, seed);
                        let want = reference((&q, &k, &v), rows, kv_len, nh, nkv, hd);
                        let (got_m, dispatched) =
                            run_route(&be, m, (&q, &k, &v), rows, kv_len, nh, nkv, hd);
                        assert_pass1(&be, m, &dispatched);
                        let err = |got: &[f32]| -> Vec<f64> {
                            got.iter()
                                .zip(&want.o)
                                .map(|(a, b)| f64::from(*a) - b)
                                .collect()
                        };
                        let b_m = bias(&err(&got_m), hd);
                        errs_m.push((tag.clone(), b_m));
                        for ((be_p, name), pair) in per_row.iter().zip(&mut pairs) {
                            let (got_p, dispatched) =
                                run_route(be_p, p, (&q, &k, &v), rows, kv_len, nh, nkv, hd);
                            assert!(dispatched.contains(name), "no {name} in {dispatched:?}");
                            assert_pass1(be_p, p, &dispatched);
                            let mut ratio = 0f64;
                            for e in 0..got_m.len() {
                                let d = (f64::from(got_m[e]) - f64::from(got_p[e])).abs();
                                let bound =
                                    pair_bound((m, p), kv_len, want.abs_sum[e], want.score_sens[e]);
                                ratio =
                                    ratio.max(if d.is_nan() { f64::INFINITY } else { d / bound });
                                if want.o[e].abs() >= ULP_FLOOR {
                                    pair.max_ulp =
                                        pair.max_ulp.max(ulp_distance(got_m[e], got_p[e]));
                                }
                            }
                            let diff: Vec<f64> = got_m
                                .iter()
                                .zip(&got_p)
                                .map(|(a, b)| f64::from(*a) - f64::from(*b))
                                .collect();
                            let b_p = bias(&err(&got_p), hd);
                            let z_d = z_score(bias(&diff, hd));
                            println!(
                                "{name} {tag}: max |d|/bound {ratio:.3e}, z(mrows - per-row) \
                                 {z_d:+.2}; mean error against f64: mrows {:+.3e} +- {:.1e}, \
                                 per-row {:+.3e} +- {:.1e}",
                                b_m.0, b_m.1, b_p.0, b_p.1
                            );
                            assert!(ratio < 1.0, "{name} {tag}: |d| is {ratio} of its bound");
                            assert!(
                                z_d.abs() <= BIAS_SIGMAS,
                                "{name} {tag}: the mean of mrows - per-row is {z_d:+.2} standard \
                                 errors from zero"
                            );
                            pair.max_ratio = pair.max_ratio.max(ratio);
                            pair.z_d_worst = pair.z_d_worst.max(z_d.abs());
                            pair.z_d_sum += z_d;
                            pair.errs_p.push((tag.clone(), b_p));
                        }
                    }
                }
            }
        }
        let mut failures = Vec::new();
        for ((_, name), pair) in per_row.iter().zip(&pairs) {
            println!(
                "{name}, worst over every case: max |d|/bound {:.3e}, max ulp distance {} \
                 (outputs >= {ULP_FLOOR}), max |z(mrows - per-row)| {:.2}",
                pair.max_ratio, pair.max_ulp, pair.z_d_worst
            );
            let cases = errs_m.len();
            let z_d = pair.z_d_sum / (cases as f64).sqrt();
            println!("{name}, pooled over {cases} cases: z(mrows - per-row) {z_d:+.2}");
            if z_d.is_nan() || z_d.abs() > BIAS_SIGMAS {
                failures.push(format!(
                    "mrows differs from {name} by a bias: pooled z {z_d:+.2}"
                ));
            }
            for (route, errs) in [("mrows", &errs_m), ("per-row", &pair.errs_p)] {
                let what = format!("{name} sg{subgroup}, {route} against f64");
                match pool(&what, Against::Reference, errs) {
                    Ok((m, se)) => println!("{what}: mean error {m:+.3e} +- {se:.1e}"),
                    Err(e) => failures.push(e),
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
