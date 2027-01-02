//! Kernel-level parity for the K-quant prefill GEMMs that read int8 activations: the int8
//! cooperative-matrix one (`native_gemm_i8cm_kq.comp`,
//! [`crate::recorder::Recorder::matmul_i8cm_kq`]) and the packed-int8-dot one
//! (`native_gemm_dp4a_kq.comp`, [`crate::recorder::Recorder::matmul_dp4a_kq`]); and for the Q8_0
//! int8 cooperative-matrix GEMM (`native_gemm_i8cm_q8_0.comp`), whose decomposition is the same
//! with a zero min.
//!
//! Q4_0, Q8_0, Q4_K and Q6_K through the int8 coopmat GEMM's RDNA3 builds, and Q4_K and Q6_K
//! through the packed-int8-dot one, are held to their bound by `kernel_precision`'s int8 cases;
//! here those formats keep only what those cases do not check: the two tiles
//! agreeing bit for bit, and no store past the last real row. A device taking the RDNA4
//! (`_gfx12`) builds, which those cases skip, keeps the decomposition for every format.
//!
//! The reference is the kernels' own decomposition evaluated in f64 on the host, from the GPU's
//! downloaded int8 activation codes and their f16 scales: per 32-element block,
//! `dA · Σ qa·(w − min) + sA · min` (`sA` the scale times the stored code sum), with `w` from the
//! production host dequant and `min` the same dequant of the block with its quant bits zeroed. The
//! only freedom left is f32 association, so the tolerance is a small multiple of f32 epsilon over
//! the absolute term sum; a wrong nibble, scale, sign or row lands at the size of the terms
//! themselves. What int8 activations cost against f32 is bounded separately, in `seam_op_parity`'s
//! `kquant_linear_*` tests.
//!
//! On activations made only of small blocks, whose f16 scales are subnormal, the same
//! decomposition also holds the dense `mmq` GEMM and the `mmv_mw` decode GEMV, and `quant_q8`'s
//! stored scales are held to f16's rounding of `amax / 127`: what a driver that flushes f16
//! subnormals breaks.
//!
//! The same file holds the routed experts' outlier quantizer (`quant_q8.comp`'s `-DHI` build) to
//! its rule, and the batched expert GEMMs that read it (`-DACT_HI`) to their decomposition plus
//! each block's carried remainder.
// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its skip notices as test output.
#[cfg(test)]
mod tests {
    use crate::VulkanBackend;
    use crate::kernels::{DP4A_KQ_TILE, I8cmTile, LoForm};
    use crate::recorder::Recorder;
    use infr_core::DType;
    use infr_core::backend::{Backend, Buffer, BufferUsage};

    /// Tokens: two large tiles, the second partial, and a partial medium tile.
    const M: usize = 200;
    /// Two superblocks, so a weight row spans more than one superblock.
    const K: usize = 512;
    /// One large tile, two medium ones.
    const N: usize = 128;
    /// One superblock of other weights ahead of the tested rows: exercises `w_base`, and puts the
    /// Q6_K superblocks (210 bytes) on 2-byte boundaries.
    const W_BASE: usize = 256;
    /// Output rows: two extra rows of sentinel past M, where a store past the last real row shows.
    const MPAD: usize = M + 2;

    struct Rng(rngr::Lcg64);
    impl Rng {
        fn byte(&mut self) -> u8 {
            (self.0.next_u64() >> 33) as u8
        }
    }

    /// A valid bank of `n_elems` weights: random quant and scale bits with small f16 super-scales.
    fn synth_bank(dt: DType, n_elems: usize, seed: u64) -> Vec<u8> {
        synth_bank_with(dt, n_elems, seed, false)
    }

    /// [`synth_bank`]; with `real_mins` the min-carrying formats get a quantized model's mins:
    /// about half the block's range (`dmin` eight times `d` for Q4_K and Q5_K, so `dmin·mn` sits
    /// near half of `d·sc·15`; `m` minus half the code range times `d` for Q4_1 and Q5_1), where
    /// the plain synth's are a few times smaller.
    fn synth_bank_with(dt: DType, n_elems: usize, seed: u64, real_mins: bool) -> Vec<u8> {
        let (epb, bpb) = infr_gguf::block_layout(dt);
        let mut rng = Rng(rngr::Lcg64::new(seed));
        let mut out = Vec::with_capacity(n_elems / epb * bpb);
        for _ in 0..n_elems / epb {
            let mut b: Vec<u8> = (0..bpb).map(|_| rng.byte()).collect();
            let df = 0.004 + (rng.byte() as f32) * 1e-5;
            let d = half::f16::from_f32(df).to_le_bytes();
            let dminf = if real_mins {
                8.0 * df
            } else {
                0.002 + (rng.byte() as f32) * 1e-5
            };
            let dmin = half::f16::from_f32(dminf).to_le_bytes();
            match dt {
                DType::Q4K | DType::Q5K => {
                    b[0..2].copy_from_slice(&d);
                    b[2..4].copy_from_slice(&dmin);
                }
                DType::Q2K => {
                    b[80..82].copy_from_slice(&d);
                    b[82..84].copy_from_slice(&dmin);
                }
                DType::Q3K => b[108..110].copy_from_slice(&d),
                DType::Q6K => b[208..210].copy_from_slice(&d),
                DType::Q5_0
                | DType::Q8_0
                | DType::Q4_0
                | DType::Q2_0
                | DType::Pq2_0
                | DType::Iq4Nl
                | DType::Iq4Xs => b[0..2].copy_from_slice(&d),
                DType::Q4_1 | DType::Q5_1 => {
                    let half_range = if dt == DType::Q4_1 { 7.5 } else { 15.5 };
                    b[0..2].copy_from_slice(&d);
                    b[2..4].copy_from_slice(&half::f16::from_f32(-half_range * df).to_le_bytes());
                }
                DType::Mxfp4 => b[0] = 122 + (rng.byte() & 3),
                other => panic!("no synth for {other:?}"),
            }
            out.extend_from_slice(&b);
        }
        out
    }

    /// The per-block additive term of `bank` (`−dmin·mn` per 32 elements), or zeros for Q6_K, whose
    /// values are symmetric: the dequant of the same bank with every quant bit cleared.
    fn block_mins(dt: DType, bank: &[u8]) -> Vec<f32> {
        let (_, bpb) = infr_gguf::block_layout(dt);
        let quant_bytes = match dt {
            DType::Q4K => 16..144,
            DType::Q5K => 16..176,
            // Q6_K, Q3_K and IQ4_XS are symmetric; Q2_K's per-16-element mins multiply the exact
            // int8 half-sums computed from `qa` rather than `sact`, so its decomposition equals
            // `dA · Σ qa·w` directly.
            DType::Q6K | DType::Q3K | DType::Q2K | DType::Iq4Xs => {
                return vec![0.0; bank.len() / bpb * 8];
            }
            DType::Q2_0 => return vec![0.0; bank.len() / bpb * 2],
            DType::Pq2_0 => return vec![0.0; bank.len() / bpb * 4],
            DType::Q5_0 | DType::Q8_0 | DType::Q4_0 | DType::Iq4Nl | DType::Mxfp4 => {
                return vec![0.0; bank.len() / bpb];
            }
            DType::Q4_1 => 4..20,
            DType::Q5_1 => 4..24,
            other => panic!("no mins for {other:?}"),
        };
        let mut zeroed = bank.to_vec();
        for block in zeroed.chunks_mut(bpb) {
            block[quant_bytes.clone()].fill(0);
        }
        let w = infr_gguf::dequant::dequant_block(dt, &zeroed).unwrap();
        w.chunks(32).map(|c| c[0]).collect()
    }

    fn i16_at(bytes: &[u8], i: usize) -> f64 {
        f64::from(i16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
    }

    fn f16_at(bytes: &[u8], i: usize) -> f64 {
        half::f16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]).to_f64()
    }

    fn download_bytes(be: &VulkanBackend, b: &dyn Buffer) -> Vec<u8> {
        let mut v = vec![0u8; b.len_bytes()];
        be.download(b, &mut v).unwrap();
        v
    }

    /// The activations and their int8 quantization, shared by every GEMM run of a test.
    struct Fixture {
        be: VulkanBackend,
        xbuf: Box<dyn Buffer>,
        qa: Box<dyn Buffer>,
        dact: Box<dyn Buffer>,
        sact: Box<dyn Buffer>,
    }

    impl Fixture {
        fn new(be: VulkanBackend) -> Self {
            let x: Vec<f32> = (0..M * K)
                .map(|i| (i as f32 * 0.37).sin() * (1.0 + (i % 97) as f32 * 0.05))
                .collect();
            Self::with_x(be, &x)
        }

        /// The fixture on activations `x` (`M x K`).
        fn with_x(be: VulkanBackend, x: &[f32]) -> Self {
            assert_eq!(x.len(), M * K);
            let xbuf = be.alloc(M * K * 4, BufferUsage::Activations).unwrap();
            be.upload(xbuf.as_ref(), bytemuck::cast_slice(x)).unwrap();
            let nblk = K / 32;
            // Whole 64-row tiles, as the adapter sizes them: the dense `mmq` GEMM stages every row
            // of its last tile.
            let rows = M.div_ceil(64) * 64;
            let qa = be.alloc(rows * K, BufferUsage::Activations).unwrap();
            let dact = be.alloc(rows * nblk * 2, BufferUsage::Activations).unwrap();
            let sact = be.alloc(rows * nblk * 2, BufferUsage::Activations).unwrap();
            Self {
                be,
                xbuf,
                qa,
                dact,
                sact,
            }
        }

        /// A weight bank for `dt`: `W_BASE` elements of other weights, then the `N x K` tested
        /// rows. Returns the uploaded bank, the host dequant of the tested rows and their block
        /// mins.
        fn weights(&self, dt: DType) -> (Box<dyn Buffer>, Vec<f32>, Vec<f32>) {
            self.weights_with(dt, false)
        }

        /// [`Self::weights`], with a quantized model's mins when `real_mins` ([`synth_bank_with`]).
        fn weights_with(
            &self,
            dt: DType,
            real_mins: bool,
        ) -> (Box<dyn Buffer>, Vec<f32>, Vec<f32>) {
            let (epb, bpb) = infr_gguf::block_layout(dt);
            let mut bank = synth_bank_with(dt, W_BASE, 0xbad0 ^ dt as u64, real_mins);
            let rows = synth_bank_with(dt, N * K, 0x5eed ^ dt as u64, real_mins);
            bank.extend_from_slice(&rows);
            let w_host = infr_gguf::dequant::dequant_block(dt, &rows).unwrap();
            let mins = block_mins(dt, &rows);
            let wbuf = self.be.alloc(bank.len(), BufferUsage::Weights).unwrap();
            self.be.upload(wbuf.as_ref(), &bank).unwrap();
            assert_eq!(bank.len(), (W_BASE + N * K) / epb * bpb);
            (wbuf, w_host, mins)
        }

        /// Quantize the activations, record `gemm` into the same submission writing a
        /// sentinel-filled output, and return that `MPAD x N` output.
        fn run(&self, gemm: impl FnOnce(&Recorder<'_>, &dyn Buffer)) -> Vec<f32> {
            let be = &self.be;
            let out = be.alloc(MPAD * N * 4, BufferUsage::Activations).unwrap();
            let sentinel = vec![f32::NAN; MPAD * N];
            be.upload(out.as_ref(), bytemuck::cast_slice(&sentinel))
                .unwrap();
            let rec = be.recorder().unwrap();
            rec.quant_q8(
                self.xbuf.as_ref(),
                self.qa.as_ref(),
                self.dact.as_ref(),
                self.sact.as_ref(),
                M,
                K,
            );
            gemm(&rec, out.as_ref());
            rec.finish().unwrap();
            let mut got = vec![0f32; MPAD * N];
            be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            got
        }

        /// Hold `got` (an `MPAD x N` output) to the decomposition from the GPU's own int8 codes,
        /// and the rows past `M` to their sentinel.
        fn assert_matches_decomposition(
            &self,
            dt: DType,
            what: &str,
            got: &[f32],
            w_host: &[f32],
            mins: &[f32],
        ) {
            let host = self.host();
            let mut worst = 0f64;
            for r in 0..M {
                for o in 0..N {
                    let (want, mag) = decomposition(&host, r, o, w_host, mins);
                    let g = got[r * N + o] as f64;
                    let err = (g - want).abs();
                    worst = worst.max(err / mag);
                    assert!(
                        err <= 1e-5 * mag,
                        "{dt:?} {what}: row {r} col {o}: got {g} want {want} (term sum {mag})"
                    );
                }
            }
            eprintln!("{dt:?} {what}: worst error / term sum = {worst:e}");
            assert_rows_past_m_untouched(dt, what, got);
        }
    }

    /// The rows of `got` (an `MPAD x N` output) past `M` still hold their sentinel.
    fn assert_rows_past_m_untouched(dt: DType, what: &str, got: &[f32]) {
        assert!(
            got[M * N..].iter().all(|v| v.is_nan()),
            "{dt:?} {what}: wrote rows past m"
        );
    }

    /// The formats `kernel_precision`'s `int8_i8cm` cases hold the int8 coopmat K-quant GEMM to
    /// its bound on, in its RDNA3 builds only.
    const I8CM_KQ_HELD_BY_KERNEL_PRECISION: [DType; 4] =
        [DType::Q4_0, DType::Q8_0, DType::Q4K, DType::Q6K];

    /// The formats `kernel_precision`'s `int8_dp4a` cases hold the packed-int8-dot K-quant GEMM to
    /// its bound on.
    const DP4A_KQ_HELD_BY_KERNEL_PRECISION: [DType; 2] = [DType::Q4K, DType::Q6K];

    impl Fixture {
        /// The GPU's int8 codes, f16 scales and code sums, downloaded.
        fn host(&self) -> [Vec<u8>; 3] {
            [&self.qa, &self.dact, &self.sact].map(|b| download_bytes(&self.be, b.as_ref()))
        }
    }

    /// Output `(r, o)` from the GPU's own codes, scales and sums (`host`, as [`Fixture::host`]
    /// returns them), evaluated in f64, and the absolute term sum it is held to.
    fn decomposition(
        host: &[Vec<u8>; 3],
        r: usize,
        o: usize,
        w_host: &[f32],
        mins: &[f32],
    ) -> (f64, f64) {
        let [qa_h, da_h, sa_h] = host;
        let nblk = K / 32;
        let (mut want, mut mag) = (0f64, 0f64);
        for b in 0..nblk {
            let da = f16_at(da_h, r * nblk + b);
            let sa = da * i16_at(sa_h, r * nblk + b);
            let min = mins[o * nblk + b] as f64;
            let mut dot = 0f64;
            for i in b * 32..(b + 1) * 32 {
                let q = qa_h[r * K + i] as i8 as f64;
                let t = q * (w_host[o * K + i] as f64 - min);
                dot += t;
                mag += (t * da).abs();
            }
            want += da * dot + sa * min;
            mag += (sa * min).abs();
        }
        (want, mag)
    }

    /// Output `(r, o)` of the two-code activations from the GPU's two codes and scale (`host` the
    /// first code as [`Fixture::host`] returns it, `qlo` the second), in f64: per block
    /// `dA · Σ (q + qlo/D)·(w − min) + S · min`, where `S = dA · Σ (q + qlo/D)` is the block sum
    /// of the reconstructed elements, summed here rather than read back from `sact` and `slo`, so
    /// those are not taken on trust; and the absolute term sum.
    fn decomposition_two(
        host: &[Vec<u8>; 3],
        qlo: &[u8],
        r: usize,
        o: usize,
        w_host: &[f32],
        mins: &[f32],
    ) -> (f64, f64) {
        let [qa_h, da_h, _] = host;
        let step = 1.0 / crate::recorder::QUANT_Q8_LO_DIV as f64;
        let nblk = K / 32;
        let (mut want, mut mag) = (0f64, 0f64);
        for b in 0..nblk {
            let da = f16_at(da_h, r * nblk + b);
            let min = mins[o * nblk + b] as f64;
            let (mut dot, mut sum) = (0f64, 0f64);
            for i in b * 32..(b + 1) * 32 {
                let q = qa_h[r * K + i] as i8 as f64 + qlo[r * K + i] as i8 as f64 * step;
                let t = q * (w_host[o * K + i] as f64 - min);
                dot += t;
                sum += q;
                mag += (t * da).abs();
            }
            want += da * dot + da * sum * min;
            mag += (da * sum * min).abs();
        }
        (want, mag)
    }

    /// Run every K-quant at both tiles: both tiles bitwise equal (the k order is the same, so the
    /// tile choice can never move a result), rows past `M` untouched, and each output of a format
    /// `kernel_precision` does not hold checked against the decomposition.
    #[test]
    #[ignore = "requires a Vulkan GPU with int8 cooperative matrix"]
    fn i8cm_kq_matches_its_decomposition() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        if !be.i8cm_kq_ready() {
            infr_testkit::note_skip(
                &"i8cm_kq_matches_its_decomposition: int8 coopmat GEMM not armed here",
            );
            return;
        }
        let fx = Fixture::new(be);
        for dt in [
            DType::Q4K,
            DType::Q5K,
            DType::Q6K,
            DType::Q3K,
            DType::Q2K,
            DType::Q2_0,
            DType::Pq2_0,
            DType::Q8_0,
            DType::Q4_0,
            DType::Q4_1,
            DType::Iq4Nl,
            DType::Iq4Xs,
        ] {
            let (wbuf, w_host, mins) = fx.weights(dt);
            let w_addr = wbuf.device_addr().expect("weights carry a device address");
            let outs: Vec<Vec<f32>> = [I8cmTile::L, I8cmTile::M]
                .into_iter()
                .map(|tile| {
                    fx.run(|rec, out| {
                        rec.matmul_i8cm_kq(
                            dt,
                            tile,
                            fx.qa.as_ref(),
                            fx.dact.as_ref(),
                            fx.sact.as_ref(),
                            w_addr,
                            W_BASE,
                            out,
                            M,
                            K,
                            N,
                        )
                    })
                })
                .collect();
            for (out, tile) in outs.iter().zip(["large tile", "medium tile"]) {
                // `kernel_precision` expects the RDNA3 builds and skips the `_gfx12` ones, so a
                // device taking those keeps the decomposition here.
                if I8CM_KQ_HELD_BY_KERNEL_PRECISION.contains(&dt) && !fx.be.int8_coopmat_gfx12() {
                    assert_rows_past_m_untouched(dt, tile, out);
                } else {
                    fx.assert_matches_decomposition(dt, tile, out, &w_host, &mins);
                }
            }
            let ndiff = outs[0][..M * N]
                .iter()
                .zip(&outs[1][..M * N])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                ndiff, 0,
                "{dt:?}: the two tiles disagree in {ndiff} outputs"
            );
        }
    }

    /// The Q8_0 int8 coopmat GEMM (`native_gemm_i8cm_q8_0.comp`) in every build the recorder
    /// dispatches — the bound-weight one the adapter takes, its arena-addressed twin, and the
    /// whole-row activation scale (`-DROW_SCALE`) — against the decomposition from the GPU's own
    /// codes. Each runs in the build for the accumulator layout the init-time probe found, so the
    /// in-fragment descale and store are checked on whichever layout this device has. The first
    /// two share their arithmetic, so they must agree bit for bit.
    #[test]
    #[ignore = "requires a Vulkan GPU with int8 cooperative matrix"]
    fn i8cm_q8_0_matches_its_decomposition() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        if !be.i8_coopmat_ready() {
            infr_testkit::note_skip(
                &"i8cm_q8_0_matches_its_decomposition: int8 coopmat GEMM not armed here \
                 (gemm.i8_coopmat_q8 and a recognised layout)",
            );
            return;
        }
        eprintln!(
            "i8cm_q8_0_matches_its_decomposition: {:?} build",
            be.i8cm_layout().expect("armed")
        );
        let dt = DType::Q8_0;
        let fx = Fixture::new(be);
        let (wbuf, w_host, mins) = fx.weights(dt);
        let resident = fx.run(|rec, out| {
            rec.matmul_i8cm_q8_0(
                fx.qa.as_ref(),
                fx.dact.as_ref(),
                wbuf.as_ref(),
                W_BASE,
                out,
                M,
                K,
                N,
            )
        });
        fx.assert_matches_decomposition(dt, "bound weight", &resident, &w_host, &mins);
        let w_addr = wbuf.device_addr().expect("weights carry a device address");
        let streamed = fx.run(|rec, out| {
            rec.matmul_i8cm_q8_0_at(
                fx.qa.as_ref(),
                fx.dact.as_ref(),
                w_addr,
                W_BASE,
                out,
                M,
                K,
                N,
            )
        });
        fx.assert_matches_decomposition(dt, "arena weight", &streamed, &w_host, &mins);
        let ndiff = resident[..M * N]
            .iter()
            .zip(&streamed[..M * N])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(ndiff, 0, "the two weight reads disagree in {ndiff} outputs");

        // Whole-row activation scale: one f16 scale per row from `quant_q8_row`.
        let be = &fx.be;
        let dact_row = be.alloc(M * 2, BufferUsage::Activations).unwrap();
        let out = be.alloc(MPAD * N * 4, BufferUsage::Activations).unwrap();
        be.upload(
            out.as_ref(),
            bytemuck::cast_slice(&vec![f32::NAN; MPAD * N]),
        )
        .unwrap();
        let rec = be.recorder().unwrap();
        rec.quant_q8_row(fx.xbuf.as_ref(), fx.qa.as_ref(), dact_row.as_ref(), M, K);
        rec.matmul_i8cm_q8_0_rowscale(
            fx.qa.as_ref(),
            dact_row.as_ref(),
            wbuf.as_ref(),
            W_BASE,
            out.as_ref(),
            M,
            K,
            N,
        );
        rec.finish().unwrap();
        let mut got = vec![0f32; MPAD * N];
        be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let qa_h = download_bytes(be, fx.qa.as_ref());
        let dr_h = download_bytes(be, dact_row.as_ref());
        let mut worst = 0f64;
        for r in 0..M {
            let d = f16_at(&dr_h, r);
            for o in 0..N {
                let (mut want, mut mag) = (0f64, 0f64);
                for i in 0..K {
                    let t = d * qa_h[r * K + i] as i8 as f64 * w_host[o * K + i] as f64;
                    want += t;
                    mag += t.abs();
                }
                let g = got[r * N + o] as f64;
                let err = (g - want).abs();
                worst = worst.max(err / mag);
                assert!(
                    err <= 1e-5 * mag,
                    "Q8_0 row scale: row {r} col {o}: got {g} want {want} (term sum {mag})"
                );
            }
        }
        eprintln!("Q8_0 row scale: worst error / term sum = {worst:e}");
        assert!(
            got[M * N..].iter().all(|v| v.is_nan()),
            "Q8_0 row scale: wrote rows past m"
        );
    }

    /// The packed-int8-dot GEMM for every K-quant: rows past `M` untouched, and each format
    /// `kernel_precision` does not hold against the same decomposition. It needs only int8 dot, so
    /// it runs on any device that has that; the shape takes a partial last token tile and more than
    /// one weight-row tile.
    #[test]
    #[ignore = "requires a Vulkan GPU with int8 dot"]
    fn dp4a_kq_matches_its_decomposition() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        if !be.caps().i8_dot {
            infr_testkit::note_skip(&"dp4a_kq_matches_its_decomposition: no int8 dot here");
            return;
        }
        assert!(M > DP4A_KQ_TILE.tokens && !M.is_multiple_of(DP4A_KQ_TILE.tokens));
        assert!(N > DP4A_KQ_TILE.rows && N.is_multiple_of(DP4A_KQ_TILE.rows));
        let fx = Fixture::new(be);
        for dt in [DType::Q4K, DType::Q5K, DType::Q6K] {
            let (wbuf, w_host, mins) = fx.weights(dt);
            let w_addr = wbuf.device_addr().expect("weights carry a device address");
            let got = fx.run(|rec, out| {
                rec.matmul_dp4a_kq(
                    dt,
                    fx.qa.as_ref(),
                    fx.dact.as_ref(),
                    fx.sact.as_ref(),
                    w_addr,
                    W_BASE,
                    out,
                    M,
                    K,
                    N,
                )
            });
            if DP4A_KQ_HELD_BY_KERNEL_PRECISION.contains(&dt) {
                assert_rows_past_m_untouched(dt, "dp4a", &got);
            } else {
                fx.assert_matches_decomposition(dt, "dp4a", &got, &w_host, &mins);
            }
        }
    }

    /// How much closer to the exact dot the two-code GEMM must come than the one-code one.
    /// The second code's step is the first's over `QUANT_Q8_LO_DIV` (254), so each element's
    /// rounding error shrinks by that much; the worst output of each side is a different
    /// output with its own mix of signs and weight values, so the ratio of the two worsts
    /// scatters around it (145 to 346 over the formats here). The bound asks for 254 / 2.54:
    /// a defect that drops the second code, its sum or its scale measures a gain of 1 to 38.
    const LO_GAIN: f64 = 100.0;

    /// Whether the two-code error `two` fails to come [`LO_GAIN`] times closer to the exact dot
    /// than the one-code error `one`. A NaN error misses.
    fn two_codes_miss(one: f64, two: f64) -> bool {
        one.is_nan() || two.is_nan() || two * LO_GAIN > one
    }

    /// The largest of `errs`, NaN where any is.
    fn worst_of(errs: impl Iterator<Item = f64>) -> f64 {
        errs.fold(0f64, infr_testkit::nan_max64)
    }

    #[test]
    fn a_nan_error_is_the_worst_and_a_miss() {
        assert!(worst_of([0.5, f64::NAN, 0.25].into_iter()).is_nan());
        assert!(two_codes_miss(f64::NAN, 0.0));
        assert!(two_codes_miss(1.0, f64::NAN));
        assert!(!two_codes_miss(1.0, 1.0 / (2.0 * LO_GAIN)));
    }

    /// The two-code activations (`quant_q8.comp`'s `-DLO`, the tuning parameter `gemm.mmq_lo`)
    /// through the non-coopmat tier's GEMMs: the first code's scale is the plain quantizer's
    /// rounded up to a value f16 holds; each plain GEMM pass (the first code, then the second)
    /// matches the f64 decomposition from its own codes, and each `-DACT_LO` build that reads both
    /// codes in one dispatch (`matmul_mmq_lo_at`, `matmul_dp4a_kq_lo`) the decomposition of both,
    /// its min term taken on the block sum of the reconstructed elements; and every way the tier
    /// runs a format is held to the exact f64 dot of the f32 activations at least `LO_GAIN` times
    /// closer than the one-code GEMM over the whole output, for the dense `mmq` tile of each
    /// format gemma-3 and Qwen3 Q4_K_M files carry and the dp4a K-quant GEMM. `DEC_TOL` and
    /// `LO_GAIN` are fixed regression limits at this fixture's K = 512, not computed bounds;
    /// do not reuse them at a larger K without checking.
    #[test]
    #[ignore = "requires a Vulkan GPU with int8 dot"]
    fn two_code_gemms_match_the_exact_dot() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        if !be.caps().i8_dot {
            infr_testkit::note_skip(&"two_code_gemms_match_the_exact_dot: no int8 dot here");
            return;
        }
        /// How close each GEMM must come to its own f64 decomposition, over the term sum.
        const DEC_TOL: f64 = 1e-6;
        let x = two_code_rows();
        let fx = Fixture::with_x(be, &x);
        let be = &fx.be;
        let nblk = K / 32;
        let lo = Quantized::new(be, M.div_ceil(64) * 64, K);
        // `slo`, f32 per block.
        let slo = be
            .alloc(M.div_ceil(64) * 64 * nblk * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.quant_q8_lo(
            fx.xbuf.as_ref(),
            fx.qa.as_ref(),
            fx.dact.as_ref(),
            fx.sact.as_ref(),
            lo.qa.as_ref(),
            slo.as_ref(),
            M,
            K,
        );
        rec.finish().unwrap();
        let host = fx.host();
        let [qlo, _, _, _] = lo.host(be);
        // The stored sums, directly: each is the integer sum of its block's codes, exactly.
        {
            let slo_h = download_bytes(be, slo.as_ref());
            let sum = |codes: &[u8], at: usize| -> i32 {
                codes[at..at + 32].iter().map(|&c| i32::from(c as i8)).sum()
            };
            for r in 0..M {
                for b in 0..nblk {
                    let (i, at) = (r * nblk + b, r * K + b * 32);
                    let sl = f32::from_le_bytes(slo_h[4 * i..4 * i + 4].try_into().unwrap());
                    assert_eq!(
                        i16_at(&host[2], i),
                        f64::from(sum(&host[0], at)),
                        "row {r} block {b}: sact"
                    );
                    assert_eq!(sl, sum(&qlo, at) as f32, "row {r} block {b}: slo");
                }
            }
        }
        // The second pass reads the second code with the first code's scale; its term counts
        // 1/QUANT_Q8_LO_DIV of what the decomposition gives. Only the formats without a block-sum
        // term run it, so its sums are zero.
        let lo_host = [qlo, host[1].clone(), vec![0u8; M * nblk * 2]];
        let lo_step = 1.0 / crate::recorder::QUANT_Q8_LO_DIV as f64;
        // The first code's scale is the plain quantizer's rounded up to a value f16 holds (the
        // plain build rounds it to the nearest), at most one unit of the last place above it.
        let plain = Quantized::new(be, M, K);
        let rec = be.recorder().unwrap();
        rec.quant_q8(
            fx.xbuf.as_ref(),
            plain.qa.as_ref(),
            plain.dact.as_ref(),
            plain.sact.as_ref(),
            M,
            K,
        );
        rec.finish().unwrap();
        let [_, pda, _, _] = plain.host(be);
        for i in 0..M * nblk {
            let (lo_d, plain_d) = (f16_at(&host[1], i), f16_at(&pda, i));
            let bits = |b: &[u8]| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
            assert!(
                lo_d >= plain_d && bits(&host[1]) - bits(&pda) <= 1,
                "block {i}: scale {lo_d:e} is not the plain scale {plain_d:e} rounded up"
            );
        }
        let mt = M.div_ceil(64) * 64;
        let mut misses = Vec::new();
        for dt in [
            DType::Q4K,
            DType::Q5K,
            DType::Q6K,
            DType::Q5_0,
            DType::Q8_0,
            DType::Q4_0,
            DType::Iq4Xs,
            DType::Q4_1,
            DType::Q5_1,
        ] {
            let (wbuf, w_host, mins) = fx.weights_with(dt, true);
            let w_addr = wbuf.device_addr().expect("weights carry a device address");
            let mut two_pass_worst: Option<(f64, f64)> = None;
            let mut fused_worst: Option<(f64, f64)> = None;
            // Every way the tier runs the format: the plain tile once per code ("mmq", "dp4a"),
            // the adapter's two-pass arm ("mmq two-pass": plain tile on each code, then
            // `add_scaled`), and the `-DACT_LO` builds that read both codes ("... fused"), the
            // dense tile's in both `LoForm`s.
            // A format whose GEMM reads the block sum runs only fused: the plain GEMM cannot read
            // the second code's sum on the first code's scale.
            let kinds: &[&str] = match dt {
                DType::Q4K | DType::Q5K => &["mmq fused", "mmq joint fused", "dp4a fused"],
                DType::Q6K => &["mmq", "dp4a", "mmq fused", "mmq joint fused", "dp4a fused"],
                DType::Q5_0 | DType::Q8_0 => &["mmq", "mmq fused", "mmq joint fused"],
                DType::Q4_0 | DType::Iq4Xs => &["mmq", "mmq two-pass", "mmq fused"],
                DType::Q4_1 | DType::Q5_1 => &["mmq fused", "mmq joint fused"],
                _ => &["mmq"],
            };
            for &kind in kinds {
                let run = |q: &dyn Buffer, d: &dyn Buffer, s: &dyn Buffer| {
                    let out = be.alloc(mt * N * 4, BufferUsage::Activations).unwrap();
                    let rec = be.recorder().unwrap();
                    if kind == "mmq" {
                        rec.matmul_mmq_at(dt, q, d, s, w_addr, W_BASE, out.as_ref(), M, K, N);
                    } else {
                        rec.matmul_dp4a_kq(dt, q, d, s, w_addr, W_BASE, out.as_ref(), M, K, N);
                    }
                    rec.finish().unwrap();
                    let mut v = vec![0f32; mt * N];
                    be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut v))
                        .unwrap();
                    v
                };
                // The plain tile once per code, the two-pass arm's plain tile + `add_scaled`,
                // or the `-DACT_LO` tile once. `joined`: the result already holds both codes, and
                // `second` is all zero.
                let two_pass = kind == "mmq two-pass";
                let joined = kind.ends_with("fused") || two_pass;
                let (first, second) = if two_pass {
                    let out = be.alloc(mt * N * 4, BufferUsage::Activations).unwrap();
                    let tmp = be.alloc(mt * N * 4, BufferUsage::Activations).unwrap();
                    let rec = be.recorder().unwrap();
                    rec.matmul_mmq_at(
                        dt,
                        fx.qa.as_ref(),
                        fx.dact.as_ref(),
                        fx.sact.as_ref(),
                        w_addr,
                        W_BASE,
                        out.as_ref(),
                        M,
                        K,
                        N,
                    );
                    rec.matmul_mmq_at(
                        dt,
                        lo.qa.as_ref(),
                        fx.dact.as_ref(),
                        slo.as_ref(),
                        w_addr,
                        W_BASE,
                        tmp.as_ref(),
                        M,
                        K,
                        N,
                    );
                    rec.add_scaled(
                        tmp.as_ref(),
                        out.as_ref(),
                        1.0 / crate::recorder::QUANT_Q8_LO_DIV,
                        M * N,
                    );
                    rec.finish().unwrap();
                    let mut v = vec![0f32; mt * N];
                    be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut v))
                        .unwrap();
                    (v, vec![0f32; mt * N])
                } else if joined {
                    let out = be.alloc(mt * N * 4, BufferUsage::Activations).unwrap();
                    let rec = be.recorder().unwrap();
                    let codes = [fx.qa.as_ref(), fx.dact.as_ref(), fx.sact.as_ref()];
                    let second = [lo.qa.as_ref(), slo.as_ref()];
                    if kind == "dp4a fused" {
                        rec.matmul_dp4a_kq_lo(
                            dt,
                            codes,
                            second,
                            w_addr,
                            W_BASE,
                            out.as_ref(),
                            M,
                            K,
                            N,
                        );
                    } else {
                        let ([q, d, s], [ql, sl]) = (codes, second);
                        let form = if kind == "mmq joint fused" {
                            LoForm::Joint
                        } else {
                            LoForm::Split
                        };
                        rec.matmul_mmq_lo_at(
                            dt,
                            form,
                            [q, d, s, ql, sl],
                            w_addr,
                            W_BASE,
                            out.as_ref(),
                            M,
                            K,
                            N,
                        );
                    }
                    rec.finish().unwrap();
                    let mut v = vec![0f32; mt * N];
                    be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut v))
                        .unwrap();
                    (v, vec![0f32; mt * N])
                } else {
                    (
                        run(fx.qa.as_ref(), fx.dact.as_ref(), fx.sact.as_ref()),
                        run(lo.qa.as_ref(), fx.dact.as_ref(), slo.as_ref()),
                    )
                };
                let (mut err_one, mut err_two, mut worst_dec) = (0f64, 0f64, 0f64);
                for r in 0..M {
                    for o in 0..N {
                        let i = r * N + o;
                        let (w1, m1) = decomposition(&host, r, o, &w_host, &mins);
                        let (w2, m2) = decomposition(&lo_host, r, o, &w_host, &mins);
                        let checks = if joined {
                            let (w, m) =
                                decomposition_two(&host, &lo_host[0], r, o, &w_host, &mins);
                            vec![("both codes", first[i], w, m)]
                        } else {
                            vec![("first", first[i], w1, m1), ("second", second[i], w2, m2)]
                        };
                        for (pass, got, want, mag) in checks {
                            worst_dec =
                                infr_testkit::nan_max64(worst_dec, (got as f64 - want).abs() / mag);
                            assert!(
                                (got as f64 - want).abs() <= DEC_TOL * mag,
                                "{dt:?} {kind} {pass}: row {r} col {o}: got {got} want {want} (term sum {mag})"
                            );
                        }
                        let exact: f64 = (0..K)
                            .map(|k| x[r * K + k] as f64 * w_host[o * K + k] as f64)
                            .sum();
                        let scale: f64 = (0..K)
                            .map(|k| (x[r * K + k] as f64 * w_host[o * K + k] as f64).abs())
                            .sum();
                        err_one = infr_testkit::nan_max64(err_one, (w1 - exact).abs() / scale);
                        let two = first[i] as f64 + second[i] as f64 * lo_step;
                        err_two = infr_testkit::nan_max64(err_two, (two - exact).abs() / scale);
                    }
                }
                eprintln!(
                    "{dt:?} {kind}: worst error / |term| sum against the exact dot: one code {err_one:e}, two codes {err_two:e}, gain {:.0}; decomposition {worst_dec:e}",
                    err_one / err_two
                );
                if kind == "mmq two-pass" {
                    two_pass_worst = Some((err_two, worst_dec));
                }
                if kind == "mmq fused" {
                    fused_worst = Some((err_two, worst_dec));
                }
                if two_codes_miss(err_one, err_two) {
                    misses.push(format!(
                        "{dt:?} {kind}: two codes {err_two:e} not {LO_GAIN}x closer than one ({err_one:e})"
                    ));
                }
            }
            if let (Some((two_pass, two_pass_dec)), Some((fused, fused_dec))) =
                (two_pass_worst, fused_worst)
            {
                let ratio = fused / two_pass;
                let dec_ratio = fused_dec / two_pass_dec;
                let worse = if fused > two_pass {
                    format!(", fused worse by {:.1}%", (ratio - 1.0) * 100.0)
                } else {
                    String::new()
                };
                eprintln!(
                    "{dt:?} fused against two-pass on the same input: worst error / |term| sum fused {fused:e}, two-pass {two_pass:e}, ratio {ratio:.3}{worse}; decomposition fused {fused_dec:e}, two-pass {two_pass_dec:e}, ratio {dec_ratio:.3}"
                );
            }
        }
        assert!(misses.is_empty(), "{}", misses.join("\n"));
    }

    /// The two-code quantizer at the edges of f16's range, where rounding the scale up cannot
    /// hold: a block whose `amax / 127` lies between f16's largest finite value and the point f16
    /// rounds to inf gets the plain build's scale (65504, not inf), and a block holding an inf or
    /// a NaN gets a non-finite scale exactly where the plain build does. Through the Q8_0 GEMM
    /// each output is then finite exactly where the one-code output is, and the largest finite
    /// block's row comes at least 10 times closer to the exact dot than one code, which holds
    /// only when its first code is taken against the scale the GEMM reads. A block whose sum is
    /// past f16's range reads finite and close to the exact dot through the Q4_1 GEMM (which adds
    /// the block sum times the weight min), with one code and with two.
    #[test]
    #[ignore = "requires a Vulkan GPU with int8 dot"]
    fn two_code_quantizer_matches_the_plain_one_at_f16_range_edges() {
        /// What int8 activations (one code or two) may cost row 4 against the exact dot, relative
        /// to its term sum: the block that decides it is constant, so its codes are all 127 and
        /// one code's error is its f16 scale's, at most 2^-11.
        const ROW4_TOL: f64 = 1e-3;
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        if !be.caps().i8_dot {
            infr_testkit::note_skip(
                &"two_code_quantizer_matches_the_plain_one_at_f16_range_edges: no int8 dot here",
            );
            return;
        }
        let nblk = K / 32;
        // Row 0 block 0: amax / 127 = 65510, past 65504 and short of 65520. Row 1 block 1 holds an
        // inf, row 2 block 2 one NaN, and row 3 block 3 is all NaN with every payload bit set, so
        // its largest magnitude is NaN on any device. Row 4 block 4 is 32 elements of 3000: its
        // scale is finite and its sum, about 96000, is past f16's range. The rest are ordinary.
        let mut x: Vec<f32> = (0..M * K).map(|i| (i as f32 * 0.37).sin()).collect();
        x[0] = 127.0 * 65510.0;
        x[1..32].fill(0.0);
        x[K + 32 + 5] = f32::INFINITY;
        x[2 * K + 64 + 9] = f32::NAN;
        x[3 * K + 96..3 * K + 128].fill(f32::from_bits(0x7FFF_FFFF));
        x[4 * K + 128..4 * K + 160].fill(3000.0);
        let fx = Fixture::with_x(be, &x);
        let be = &fx.be;
        let rows = M.div_ceil(64) * 64;
        let lo = Quantized::new(be, rows, K);
        let qlo = be.alloc(rows * K, BufferUsage::Activations).unwrap();
        let slo = be.alloc(rows * nblk * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.quant_q8(
            fx.xbuf.as_ref(),
            fx.qa.as_ref(),
            fx.dact.as_ref(),
            fx.sact.as_ref(),
            M,
            K,
        );
        rec.quant_q8_lo(
            fx.xbuf.as_ref(),
            lo.qa.as_ref(),
            lo.dact.as_ref(),
            lo.sact.as_ref(),
            qlo.as_ref(),
            slo.as_ref(),
            M,
            K,
        );
        rec.finish().unwrap();
        let [_, pda, _] = fx.host();
        let [_, lda, _, _] = lo.host(be);
        let class = |v: f64| {
            if v.is_nan() {
                "nan"
            } else if v.is_infinite() {
                "inf"
            } else {
                "finite"
            }
        };
        assert_eq!(f16_at(&pda, 0), 65504.0, "the plain scale of block (0, 0)");
        assert_eq!(
            f16_at(&lda, 0),
            65504.0,
            "the two-code scale of block (0, 0)"
        );
        // An inf makes the block's largest magnitude inf, and an all-NaN block makes it NaN, on
        // every device; whether one NaN among finite values reaches it depends on the device's
        // subgroup max, so that block is held to the plain build alone.
        assert!(
            f16_at(&pda, 3 * nblk + 3).is_nan(),
            "block (3, 3): plain scale not NaN"
        );
        assert!(
            f16_at(&pda, nblk + 1).is_infinite(),
            "block (1, 1): plain scale not inf"
        );
        for (r, b) in [(1, 1), (2, 2), (3, 3)] {
            let (p, l) = (f16_at(&pda, r * nblk + b), f16_at(&lda, r * nblk + b));
            eprintln!("block ({r}, {b}): plain scale {p}, two-code scale {l}");
            assert_eq!(
                class(l),
                class(p),
                "block ({r}, {b}): two-code scale {l}, plain {p}"
            );
        }
        for form in [LoForm::Split, LoForm::Joint] {
            let (wbuf, w_host, _) = fx.weights(DType::Q8_0);
            let w_addr = wbuf.device_addr().expect("weights carry a device address");
            let read = |out: &dyn Buffer| {
                let mut v = vec![0f32; rows * N];
                be.download(out, bytemuck::cast_slice_mut(&mut v)).unwrap();
                v
            };
            let one = be.alloc(rows * N * 4, BufferUsage::Activations).unwrap();
            let two = be.alloc(rows * N * 4, BufferUsage::Activations).unwrap();
            let rec = be.recorder().unwrap();
            rec.matmul_mmq_at(
                DType::Q8_0,
                fx.qa.as_ref(),
                fx.dact.as_ref(),
                fx.sact.as_ref(),
                w_addr,
                W_BASE,
                one.as_ref(),
                M,
                K,
                N,
            );
            rec.matmul_mmq_lo_at(
                DType::Q8_0,
                form,
                [
                    lo.qa.as_ref(),
                    lo.dact.as_ref(),
                    lo.sact.as_ref(),
                    qlo.as_ref(),
                    slo.as_ref(),
                ],
                w_addr,
                W_BASE,
                two.as_ref(),
                M,
                K,
                N,
            );
            rec.finish().unwrap();
            let (one, two) = (read(one.as_ref()), read(two.as_ref()));
            for r in 0..4 {
                for o in 0..N {
                    let (a, b) = (one[r * N + o] as f64, two[r * N + o] as f64);
                    assert_eq!(
                        a.is_finite(),
                        b.is_finite(),
                        "{form:?} row {r} col {o}: one code {a}, two codes {b}"
                    );
                }
            }
            assert!(
                one[..N].iter().chain(&two[..N]).all(|v| v.is_finite()),
                "row 0, the largest finite block, must stay finite"
            );
            assert!(
                two[N..2 * N].iter().all(|v| !v.is_finite()),
                "row 1, an inf block, must not read finite"
            );
            // Row 0's large block is one element over zeros: its scale's last step decides the dot.
            // Two codes carry what the first leaves fully only when the first is taken against the
            // scale the GEMM reads (65504); against amax / 127 itself they come about 4 times closer
            // than one code, not 10.
            let worst = |got: &[f32], r: usize, w_host: &[f32]| {
                worst_of((0..N).map(|o| {
                    let (mut exact, mut mag) = (0f64, 0f64);
                    for k in 0..K {
                        let t = x[r * K + k] as f64 * w_host[o * K + k] as f64;
                        exact += t;
                        mag += t.abs();
                    }
                    (got[o] as f64 - exact).abs() / mag
                }))
            };
            let (e1, e2) = (worst(&one[..N], 0, &w_host), worst(&two[..N], 0, &w_host));
            eprintln!("{form:?} row 0: worst error / term sum, one code {e1:e}, two codes {e2:e}");
            assert!(
                e2 * 10.0 <= e1,
                "{form:?} row 0: two codes {e2:e} not 10x closer to the exact dot than one ({e1:e})"
            );
            // Row 4 through a format with a min term: its block sum is past f16's range and
            // stays finite now that `sact` is the code sum times the scale.
            let (wbuf, w_host, _) = fx.weights_with(DType::Q4_1, true);
            let w_addr = wbuf.device_addr().expect("weights carry a device address");
            let one = be.alloc(rows * N * 4, BufferUsage::Activations).unwrap();
            let two = be.alloc(rows * N * 4, BufferUsage::Activations).unwrap();
            let rec = be.recorder().unwrap();
            rec.matmul_mmq_at(
                DType::Q4_1,
                fx.qa.as_ref(),
                fx.dact.as_ref(),
                fx.sact.as_ref(),
                w_addr,
                W_BASE,
                one.as_ref(),
                M,
                K,
                N,
            );
            rec.matmul_mmq_lo_at(
                DType::Q4_1,
                form,
                [
                    lo.qa.as_ref(),
                    lo.dact.as_ref(),
                    lo.sact.as_ref(),
                    qlo.as_ref(),
                    slo.as_ref(),
                ],
                w_addr,
                W_BASE,
                two.as_ref(),
                M,
                K,
                N,
            );
            rec.finish().unwrap();
            let (one, two) = (read(one.as_ref()), read(two.as_ref()));
            let [e1, e2] = [&one, &two].map(|got| worst(&got[4 * N..5 * N], 4, &w_host));
            eprintln!("{form:?} row 4: worst error / term sum, one code {e1:e}, two codes {e2:e}");
            assert!(
                e1 <= ROW4_TOL && e2 * 10.0 <= e1,
                "{form:?} row 4: one code {e1:e}, two codes {e2:e}, not within {ROW4_TOL:e} and 10x closer"
            );
        }
    }

    /// `M x K` activations for the two-code test, by row: `r % 4 == 0` gemma-3-like (ordinary
    /// values, one block in five with an element 40 times the rest, five decades of row
    /// magnitude); `1` all positive with a block sum near the block's size times its mean, as the
    /// gated activations into an FFN down projection are, at three magnitudes; `2` the same at
    /// about 1e-3 and 1e-4 (blocks whose scale is an f16 subnormal, and whose second step an f16
    /// could not hold at all); `3` mixed signs at about 5e-3.
    fn two_code_rows() -> Vec<f32> {
        (0..M * K)
            .map(|i| {
                let (r, k) = (i / K, i % K);
                let s = (i as f32 * 0.37).sin();
                let ramp = 1.0 + (i % 97) as f32 * 0.05;
                match r % 4 {
                    0 => {
                        let spike = if k % 160 == 7 { 40.0 } else { 1.0 };
                        s * ramp * spike * 10f32.powi((r % 5) as i32 - 2)
                    }
                    1 => (0.2 + s.abs()) * ramp * 10f32.powi(((r / 4) % 3) as i32 - 1),
                    2 => (0.3 + s.abs()) * if r % 8 == 2 { 1e-3 } else { 1e-4 },
                    _ => s * 5e-3,
                }
            })
            .collect()
    }

    /// Block sizes of [`small_x`]: every one under `127 · 2^-14 ≈ 7.75e-3`, so every scale
    /// `quant_q8` writes for them is an f16 subnormal, down to one that rounds to f16's least
    /// subnormal value.
    const SMALL_AMAX: [f32; 8] = [7e-3, 3e-3, 1e-3, 3e-4, 1e-4, 5e-5, 2e-5, 1e-5];

    /// `M x K` activations made only of small blocks, as gemma-3 has many of: block `b` of row
    /// `r` reaches `SMALL_AMAX[(r + b) % 8]` at its lane 0 and stays within it elsewhere.
    fn small_x() -> Vec<f32> {
        (0..M * K)
            .map(|i| {
                let (r, k) = (i / K, i % K);
                let amax = SMALL_AMAX[(r + k / 32) % SMALL_AMAX.len()];
                match k % 32 {
                    0 => amax,
                    lane => amax * (lane as f32 * 0.61 + r as f32 * 1.7).cos(),
                }
            })
            .collect()
    }

    /// The int8 kernels keep a block whose scale is an f16 subnormal: `quant_q8` writes each such
    /// scale as f16 rounds `amax / 127` (to the nearest, within one unit of the last place for the
    /// device's own division), never zero, and the dense `mmq` GEMM (the non-coopmat tier's
    /// prefill GEMM), the dp4a K-quant GEMM and the decode GEMV (`mmv_mw`) each match the f64
    /// decomposition from those very codes and scales. A driver that flushes f16 subnormals to
    /// zero, which SPIR-V allows where no float-controls mode is declared, fails the first check
    /// where it stores the scale and the decompositions where it reads one: such a block then drops
    /// out of the dot, and every row here is made of such blocks. On a device that keeps them both
    /// pass; this is a check of the driver's f16 handling under the kernels as built.
    #[test]
    #[ignore = "requires a Vulkan GPU with int8 dot"]
    fn int8_kernels_keep_f16_subnormal_scales() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        if !be.caps().i8_dot {
            infr_testkit::note_skip(&"int8_kernels_keep_f16_subnormal_scales: no int8 dot here");
            return;
        }
        let x = small_x();
        let fx = Fixture::with_x(be, &x);
        let be = &fx.be;
        let nblk = K / 32;
        for dt in [DType::Q4K, DType::Q6K] {
            let (wbuf, w_host, mins) = fx.weights(dt);
            let w_addr = wbuf.device_addr().expect("weights carry a device address");
            let got = fx.run(|rec, out| {
                rec.matmul_dp4a_kq(
                    dt,
                    fx.qa.as_ref(),
                    fx.dact.as_ref(),
                    fx.sact.as_ref(),
                    w_addr,
                    W_BASE,
                    out,
                    M,
                    K,
                    N,
                )
            });
            // The scales as stored: f16's rounding of amax / 127, subnormal and not zero.
            let host = fx.host();
            for r in 0..M {
                for b in 0..nblk {
                    let blk = &x[r * K + b * 32..r * K + (b + 1) * 32];
                    let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let want = half::f16::from_f32(amax / 127.0);
                    assert!(
                        !want.is_normal() && want.to_bits() & 0x7fff != 0,
                        "row {r} block {b}: not a subnormal case"
                    );
                    let i = r * nblk + b;
                    let got = u16::from_le_bytes([host[1][2 * i], host[1][2 * i + 1]]);
                    assert!(
                        got & 0x7fff != 0 && got.abs_diff(want.to_bits()) <= 1,
                        "row {r} block {b}: scale stored as {:e} (bits {got:#06x}), \
                         f16 rounds amax / 127 to {:e} (bits {:#06x})",
                        half::f16::from_bits(got).to_f64(),
                        want.to_f64(),
                        want.to_bits()
                    );
                }
            }
            fx.assert_matches_decomposition(dt, "dp4a, small blocks", &got, &w_host, &mins);

            // The dense mmq GEMM writes whole 64-row tiles: an output of its own, rows past M
            // unchecked.
            let mt = M.div_ceil(64) * 64;
            let out = be.alloc(mt * N * 4, BufferUsage::Activations).unwrap();
            let rec = be.recorder().unwrap();
            rec.matmul_mmq_at(
                dt,
                fx.qa.as_ref(),
                fx.dact.as_ref(),
                fx.sact.as_ref(),
                w_addr,
                W_BASE,
                out.as_ref(),
                M,
                K,
                N,
            );
            rec.finish().unwrap();
            let mut mmq = vec![0f32; mt * N];
            be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut mmq))
                .unwrap();
            // The decode GEMV on row 0 (its activation is the first row of the fixture's).
            let y = be.alloc(N * 4, BufferUsage::Activations).unwrap();
            let rec = be.recorder().unwrap();
            rec.linear_mmv_mw(
                dt,
                4,
                wbuf.as_ref(),
                W_BASE,
                fx.qa.as_ref(),
                fx.dact.as_ref(),
                fx.sact.as_ref(),
                None,
                y.as_ref(),
                K,
                N,
            )
            .unwrap();
            rec.finish().unwrap();
            let mut gemv = vec![0f32; N];
            be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut gemv))
                .unwrap();
            for (what, rows, out) in [("mmq", M, &mmq), ("mmv_mw", 1, &gemv)] {
                let mut worst = 0f64;
                for r in 0..rows {
                    for o in 0..N {
                        let (want, mag) = decomposition(&host, r, o, &w_host, &mins);
                        let g = out[r * N + o] as f64;
                        let err = (g - want).abs();
                        worst = worst.max(err / mag);
                        assert!(
                            err <= 1e-5 * mag,
                            "{dt:?} {what}, small blocks: row {r} col {o}: got {g} want {want} \
                             (term sum {mag})"
                        );
                    }
                }
                eprintln!("{dt:?} {what}, small blocks: worst error / term sum = {worst:e}");
            }
        }
    }

    // ── The routed experts' outlier quantizer (`quant_q8.comp`'s `-DHI`) and the expert GEMMs
    // that read it (`-DACT_HI`), against their rule and an f64 reference. ──

    /// The outlier tests' depth: a multiple of the K-quant superblock, more than one of them, so
    /// a weight row spans superblocks.
    const K_HI: usize = 512;

    /// `rows` activation rows of `K_HI`, ordinary values (`|x| <= 0.15`) with the cases the
    /// outlier quantizer exists for or must leave alone, by row:
    /// - `r % 4 == 0`: one massive activation (±150) in block `r % 16`, at lane `(7r + 1) % 32`
    ///   (`≡ 1 mod 4`, the second byte of a packed word);
    /// - `r % 4 == 1`: nothing but ordinary values;
    /// - `r % 4 == 2`: massive activations in two blocks (80 in block 3, −60 in block 9);
    /// - `r % 4 == 3`: block 5's largest exactly `QUANT_Q8_HI_RATIO` times the next (does not
    ///   split), block 6's just over it (splits), block 7 all zero, block 8 a single non-zero
    ///   value, block 10 two equal largest values (does not split).
    fn hi_rows(rows: usize) -> Vec<f32> {
        let mut x: Vec<f32> = (0..rows * K_HI)
            .map(|i| ((i % K_HI) as f32 * 0.37 + (i / K_HI) as f32 * 1.3).sin() * 0.15)
            .collect();
        let ratio = crate::recorder::QUANT_Q8_HI_RATIO;
        for (r, row) in x.chunks_mut(K_HI).enumerate() {
            match r % 4 {
                0 => {
                    let sign = if r % 8 == 0 { 1.0 } else { -1.0 };
                    row[(r % 16) * 32 + (7 * r + 1) % 32] = 150.0 * sign;
                }
                2 => {
                    row[3 * 32 + 11] = 80.0;
                    row[9 * 32 + 30] = -60.0;
                }
                3 => {
                    // The largest magnitude of block `b` without lane `lane`.
                    let next = |row: &[f32], b: usize, lane: usize| {
                        (0..32)
                            .filter(|&i| i != lane)
                            .fold(0f32, |m, i| m.max(row[b * 32 + i].abs()))
                    };
                    row[5 * 32 + 9] = ratio * next(row, 5, 9);
                    row[6 * 32 + 2] = ratio * next(row, 6, 2) * 1.001;
                    row[7 * 32..8 * 32].fill(0.0);
                    row[8 * 32..9 * 32].fill(0.0);
                    row[8 * 32 + 4] = 0.7;
                    row[10 * 32 + 1] = 5.0;
                    row[10 * 32 + 20] = -5.0;
                }
                _ => {}
            }
        }
        x
    }

    /// The rule `quant_q8.comp`'s `-DHI` build applies to one block: the lowest lane holding the
    /// largest magnitude, and whether that magnitude stands more than `QUANT_Q8_HI_RATIO` times
    /// above every other one.
    fn hi_split(blk: &[f32]) -> (usize, bool) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let top = blk.iter().position(|v| v.abs() == amax).unwrap();
        let next = (0..blk.len())
            .filter(|&i| i != top)
            .fold(0f32, |m, i| m.max(blk[i].abs()));
        (top, amax > crate::recorder::QUANT_Q8_HI_RATIO * next)
    }

    fn vec2_at(bytes: &[u8], i: usize) -> (f32, f32) {
        let f = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        (f(8 * i), f(8 * i + 4))
    }

    /// The outlier quantizer's split block at the top of f16's range: the rest's scale
    /// `next / 127` lies between 65504 and 65520, where f16 rounds it down to 65504, so the scale
    /// stored and read is 65504, and the outlier's code times it plus the remainder is the outlier
    /// again: the remainder is taken against that scale, not against `next / 127`.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn quant_q8_hi_split_block_at_f16s_largest_scale() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        let nblk = K_HI / 32;
        let next = 127.0 * 65510.0f32;
        let mut x: Vec<f32> = (0..K_HI).map(|i| (i as f32 * 0.37).sin() * 0.15).collect();
        // Block 0: the outlier at lane 0, twenty times the rest's largest at lane 1.
        x[0] = 20.0 * next;
        x[1] = next;
        let xbuf = upload_f32(&be, &x);
        let hi = Quantized::new(&be, 1, K_HI);
        let rec = be.recorder().unwrap();
        rec.quant_q8_with(
            xbuf.as_ref(),
            hi.qa.as_ref(),
            hi.dact.as_ref(),
            hi.sact.as_ref(),
            Some(hi.hres.as_ref()),
            1,
            K_HI,
        );
        rec.finish().unwrap();
        let [qa, da, _, hres] = hi.host(&be);
        assert_eq!(nblk * 2, da.len(), "one row of scales");
        assert!(da[1] & 0x80 != 0, "block 0 must split");
        let d = f16_at(&da, 0).abs();
        assert_eq!(d, 65504.0, "block 0's scale");
        let q = qa[0] as i8 as f64;
        assert_eq!(q, 127.0, "the outlier's code");
        let (rem, lane) = vec2_at(&hres, 0);
        assert_eq!(lane, 0.0, "the outlier's lane");
        let back = q * d + rem as f64;
        let v = x[0] as f64;
        assert!(
            (back - v).abs() <= 1e-6 * v,
            "the outlier {v} comes back as {back} ({:e} off)",
            (back - v).abs() / v
        );
        let q1 = qa[1] as i8 as f64;
        assert!(
            (q1 * d - next as f64).abs() <= d * (0.5 + 1e-6),
            "lane 1: {next} quantized to {q1} x {d}"
        );
    }

    fn upload_f32(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
        let b = be.alloc(v.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    }

    fn upload_u32(be: &VulkanBackend, v: &[u32]) -> Box<dyn Buffer> {
        let b = be.alloc(v.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    }

    /// A remainder and lane no real block carries ([`Quantized::new`]).
    const HRES_STALE: [f32; 2] = [1000.0, 5.0];

    /// One quantization's outputs: codes, f16 scales, code sums, and (the `-DHI` builds) the
    /// carried remainders.
    struct Quantized {
        qa: Box<dyn Buffer>,
        dact: Box<dyn Buffer>,
        sact: Box<dyn Buffer>,
        hres: Box<dyn Buffer>,
    }

    impl Quantized {
        /// `hres` starts as [`HRES_STALE`] in every block, standing for what a pooled buffer
        /// holds from an earlier layer: the quantizer writes only the blocks that split, so a
        /// consumer that read an unmarked block would pick it up.
        fn new(be: &VulkanBackend, rows: usize, k: usize) -> Self {
            let nblk = k / 32;
            let a = |n: usize| be.alloc(n, BufferUsage::Activations).unwrap();
            Self {
                qa: a(rows * k),
                dact: a(rows * nblk * 2),
                sact: a(rows * nblk * 2),
                hres: upload_f32(be, &HRES_STALE.repeat(rows * nblk)),
            }
        }

        fn host(&self, be: &VulkanBackend) -> [Vec<u8>; 4] {
            [&self.qa, &self.dact, &self.sact, &self.hres].map(|b| download_bytes(be, b.as_ref()))
        }
    }

    /// The outlier quantizer against its rule, block by block: a block that does not split gets
    /// the plain build's bits, its scale's sign bit clear; one that splits has the sign bit of its
    /// scale set (the mark the GEMMs read `hres` on), takes the scale of the rest (each other
    /// element within half a step of it), keeps a ±127 code at its outlier, and the code times the
    /// f16 scale plus the remainder is the outlier again. The gather build gives the same bits as
    /// the plain one for the row each slot reads, and the same remainder for each split block.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn quant_q8_hi_follows_its_rule() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        let rows = 12;
        let nblk = K_HI / 32;
        let x = hi_rows(rows);
        let xbuf = upload_f32(&be, &x);
        // Slot j reads row perm[j]: reversed, so no slot reads its own row.
        let perm: Vec<u32> = (0..rows as u32).rev().collect();
        let pbuf = upload_u32(&be, &perm);
        let (plain, hi, gathered) = (
            Quantized::new(&be, rows, K_HI),
            Quantized::new(&be, rows, K_HI),
            Quantized::new(&be, rows, K_HI),
        );
        let rec = be.recorder().unwrap();
        let x_in = xbuf.as_ref();
        let (p, h, g) = (&plain, &hi, &gathered);
        rec.quant_q8(
            x_in,
            p.qa.as_ref(),
            p.dact.as_ref(),
            p.sact.as_ref(),
            rows,
            K_HI,
        );
        let hres = Some(h.hres.as_ref());
        rec.quant_q8_with(
            x_in,
            h.qa.as_ref(),
            h.dact.as_ref(),
            h.sact.as_ref(),
            hres,
            rows,
            K_HI,
        );
        rec.quant_q8_gather_with(
            x_in,
            pbuf.as_ref(),
            g.qa.as_ref(),
            g.dact.as_ref(),
            g.sact.as_ref(),
            Some(g.hres.as_ref()),
            rows,
            K_HI,
        );
        rec.finish().unwrap();
        assert!(be.built_kernel_names().contains(&"quant_q8_hi"));
        let [qa0, da0, sa0, _] = plain.host(&be);
        let [qa1, da1, sa1, h1] = hi.host(&be);
        let [qa2, da2, sa2, h2] = gathered.host(&be);
        let (mut split_blocks, mut whole_blocks) = (0, 0);
        for r in 0..rows {
            for b in 0..nblk {
                let i = r * nblk + b;
                let blk = &x[r * K_HI + b * 32..r * K_HI + (b + 1) * 32];
                let codes = |qa: &[u8]| qa[r * K_HI + b * 32..r * K_HI + (b + 1) * 32].to_vec();
                let (top, split) = hi_split(blk);
                let marked = da1[2 * i + 1] & 0x80 != 0;
                assert_eq!(marked, split, "row {r} block {b}: the split mark");
                if !split {
                    whole_blocks += 1;
                    assert_eq!(codes(&qa1), codes(&qa0), "row {r} block {b}: codes");
                    assert_eq!(
                        da1[2 * i..2 * i + 2],
                        da0[2 * i..2 * i + 2],
                        "row {r} block {b}"
                    );
                    assert_eq!(
                        sa1[2 * i..2 * i + 2],
                        sa0[2 * i..2 * i + 2],
                        "row {r} block {b}"
                    );
                    continue;
                }
                split_blocks += 1;
                let (rem, lane) = vec2_at(&h1, i);
                let next = (0..32)
                    .filter(|&l| l != top)
                    .fold(0f32, |m, l| m.max(blk[l].abs()));
                let d = f16_at(&da1, i).abs();
                let want_d = next as f64 / 127.0;
                assert!(
                    (d - want_d).abs() <= want_d * 2f64.powi(-10),
                    "row {r} block {b}: scale {d}, the rest's {want_d}"
                );
                assert_eq!(lane, top as f32, "row {r} block {b}: lane");
                let c = codes(&qa1);
                for (l, (&q, &v)) in c.iter().zip(blk).enumerate() {
                    let q = q as i8 as f64;
                    if l == top {
                        let want_q = if next > 0.0 {
                            127.0 * v.signum() as f64
                        } else {
                            0.0
                        };
                        assert_eq!(q, want_q, "row {r} block {b}: the outlier's code");
                        let back = q * d + rem as f64;
                        assert!(
                            (back - v as f64).abs() <= 1e-6 * (v as f64).abs(),
                            "row {r} block {b}: outlier {v} comes back as {back}"
                        );
                    } else {
                        // A split block's scale is f16-exact, so the codes round against the
                        // very scale read back: half a step, and a hair for `v · (1/d)`'s f32
                        // rounding at a tie.
                        assert!(
                            (q * d - v as f64).abs() <= d * (0.5 + 1e-6),
                            "row {r} block {b} lane {l}: {v} quantized to {q} x {d}"
                        );
                    }
                }
            }
        }
        // Every kind of block ran: the massive-activation rows and row 3's just-over block split;
        // the ordinary blocks, the exact-ratio, all-zero and tied blocks did not.
        assert_eq!(split_blocks, rows / 4 * (1 + 2 + 2));
        assert!(whole_blocks > 0);
        for (j, &src) in perm.iter().enumerate() {
            let s = src as usize;
            let row = |v: &[u8], w: usize| v[j * w..(j + 1) * w].to_vec();
            let src_row = |v: &[u8], w: usize| v[s * w..(s + 1) * w].to_vec();
            for (got, want, w) in [
                (&qa2, &qa1, K_HI),
                (&da2, &da1, nblk * 2),
                (&sa2, &sa1, nblk * 2),
            ] {
                assert_eq!(row(got, w), src_row(want, w), "gather slot {j} (row {s})");
            }
            // `hres` holds a value only where a block split (the mark checked above).
            for b in (0..nblk).filter(|&b| da1[2 * (s * nblk + b) + 1] & 0x80 != 0) {
                assert_eq!(
                    vec2_at(&h2, j * nblk + b),
                    vec2_at(&h1, s * nblk + b),
                    "gather slot {j} (row {s}) block {b}: remainder"
                );
            }
        }
        eprintln!("quant_q8_hi: {split_blocks} blocks split, {whole_blocks} whole");
    }

    /// The outlier-reading expert GEMMs (Q4_K, Q6_K, every resident tile) against the f64 sum of
    /// their decomposition from the GPU's own codes, scales, sums and remainders, plus the
    /// remainder times the weight at its lane. Then what it is for: on a row with a massive
    /// activation its output is held to the exact f64 dot of the f32 activation at least ten
    /// times closer than the plain GEMM's, and on a row without one it matches the plain GEMM's
    /// to within 1e-5 of the absolute term sum (the two builds may contract the epilogue
    /// differently). The carried lanes cover every byte position of a packed word.
    #[test]
    #[ignore = "requires a Vulkan GPU with int8 dot"]
    fn expert_gemm_hi_matches_its_decomposition() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        if !be.caps().i8_dot {
            infr_testkit::note_skip(&"expert_gemm_hi_matches_its_decomposition: no int8 dot here");
            return;
        }
        // (rows per expert, n, the tile `matmul_mmq_experts` picks for it at K_HI): an average
        // over the small-tile cutoff takes BM=64, under it BM=32; n % 128 == 0 takes BN=128.
        let big = [50u32, 40, 45, 35, 30];
        let small = [0u32, 0, 4, 3, 2];
        for dt in [DType::Q4K, DType::Q6K] {
            let tag = if dt == DType::Q4K { "q4k" } else { "q6k" };
            for (counts, n, tile) in [
                (&big, 192, "xp"),
                (&big, 256, "xp128"),
                (&small, 192, "xp32"),
                (&small, 256, "xp32w"),
            ] {
                expert_gemm_hi_case(
                    &be,
                    dt,
                    counts,
                    n,
                    &format!("native_gemm_mmq_{tag}_{tile}_hi"),
                );
            }
        }
    }

    fn expert_gemm_hi_case(
        be: &VulkanBackend,
        dt: DType,
        counts_host: &[u32],
        n: usize,
        kernel: &str,
    ) {
        let k = K_HI;
        let nblk = k / 32;
        let n_expert = counts_host.len();
        let stride = k * n;
        let banks: Vec<Vec<u8>> = (0..n_expert)
            .map(|e| synth_bank(dt, stride, 0x41c7 ^ ((e as u64) << 32) ^ n as u64))
            .collect();
        let w_host: Vec<Vec<f32>> = banks
            .iter()
            .map(|b| infr_gguf::dequant::dequant_block(dt, b).unwrap())
            .collect();
        let mins: Vec<Vec<f32>> = banks.iter().map(|b| block_mins(dt, b)).collect();
        let bank_bytes = banks.concat();
        let flat = crate::linear::pad_to_u32_align(&bank_bytes);
        let w = be.alloc(flat.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &flat).unwrap();
        let offsets_host: Vec<u32> = counts_host
            .iter()
            .scan(0u32, |acc, &c| {
                let o = *acc;
                *acc += c;
                Some(o)
            })
            .collect();
        let rows = counts_host.iter().sum::<u32>() as usize;
        // The GEMM's activation stage reads up to a tile past a segment's end.
        let npad = rows.div_ceil(64) * 64 + 64;
        let x = hi_rows(rows);
        let xbuf = upload_f32(be, &x);
        let (plain, hi) = (Quantized::new(be, npad, k), Quantized::new(be, npad, k));
        let out = || be.alloc(npad * n * 4, BufferUsage::Activations).unwrap();
        let (out_plain, out_hi) = (out(), out());
        let counts = upload_u32(be, counts_host);
        let offsets = upload_u32(be, &offsets_host);
        let with_sact = infr_core::tensor::moe_mmq_needs_sact(dt);
        let rec = be.recorder().unwrap();
        for (qz, hres, c) in [
            (&plain, None, &out_plain),
            (&hi, Some(hi.hres.as_ref()), &out_hi),
        ] {
            rec.quant_q8_with(
                xbuf.as_ref(),
                qz.qa.as_ref(),
                qz.dact.as_ref(),
                qz.sact.as_ref(),
                hres,
                rows,
                k,
            );
            rec.matmul_mmq_experts_with(
                dt,
                "expert_gateup",
                qz.qa.as_ref(),
                qz.dact.as_ref(),
                with_sact.then(|| qz.sact.as_ref()),
                hres,
                w.as_ref(),
                0,
                stride,
                counts.as_ref(),
                offsets.as_ref(),
                c.as_ref(),
                rows,
                k,
                n,
                n_expert,
                1,
            );
        }
        rec.finish().unwrap();
        assert!(
            be.built_kernel_names().contains(&kernel),
            "{dt:?}: {kernel} was not built"
        );
        let dl = |b: &dyn Buffer| {
            let mut v = vec![0f32; npad * n];
            be.download(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
            v
        };
        let (y_plain, y_hi) = (dl(out_plain.as_ref()), dl(out_hi.as_ref()));
        let [qa_h, da_h, sa_h, h_h] = hi.host(be);
        let (mut worst, mut outlier_rows, mut gain) = (0f64, 0, f64::INFINITY);
        // Byte positions (lane % 4) of the remainders the routed rows carried.
        let mut lanes_seen = [false; 4];
        for (e, (&off, &cnt)) in offsets_host.iter().zip(counts_host).enumerate() {
            for r in off as usize..(off + cnt) as usize {
                let has_split =
                    (0..nblk).any(|b| hi_split(&x[r * k + b * 32..r * k + (b + 1) * 32]).1);
                // The rows `hi_rows` gives a massive activation (rows 0 and 2 of every four).
                let massive = x[r * k..(r + 1) * k].iter().any(|v| v.abs() >= 50.0);
                let (mut err_hi, mut err_plain) = (0f64, 0f64);
                for o in 0..n {
                    let wr = &w_host[e][o * k..(o + 1) * k];
                    let (mut want, mut mag) = (0f64, 0f64);
                    for b in 0..nblk {
                        let i = r * nblk + b;
                        // A split block's scale carries the mark in its sign bit.
                        let d = f16_at(&da_h, i).abs();
                        let s = d * i16_at(&sa_h, i);
                        let min = mins[e][o * nblk + b] as f64;
                        let mut dot = 0f64;
                        for l in b * 32..(b + 1) * 32 {
                            let t = (qa_h[r * k + l] as i8 as f64) * (wr[l] as f64 - min);
                            dot += t;
                            mag += (t * d).abs();
                        }
                        // `hres` is written for split blocks only (the rule, not the mark).
                        let split = hi_split(&x[r * k + b * 32..r * k + (b + 1) * 32]).1;
                        let (rem, lane) = if split { vec2_at(&h_h, i) } else { (0.0, 0.0) };
                        if rem != 0.0 {
                            lanes_seen[lane as usize % 4] = true;
                        }
                        let carried = rem as f64 * wr[b * 32 + lane as usize] as f64;
                        want += d * dot + s * min + carried;
                        mag += (s * min).abs() + carried.abs();
                    }
                    let g = y_hi[r * n + o] as f64;
                    let err = (g - want).abs();
                    worst = worst.max(err / mag);
                    assert!(
                        err <= 1e-5 * mag,
                        "{kernel}: expert {e} row {r} col {o}: got {g} want {want} (terms {mag})"
                    );
                    let exact: f64 = wr
                        .iter()
                        .zip(&x[r * k..(r + 1) * k])
                        .map(|(&a, &b)| a as f64 * b as f64)
                        .sum();
                    err_hi += (y_hi[r * n + o] as f64 - exact).powi(2);
                    err_plain += (y_plain[r * n + o] as f64 - exact).powi(2);
                    if !has_split {
                        let p = y_plain[r * n + o] as f64;
                        assert!(
                            (g - p).abs() <= 1e-5 * mag,
                            "{kernel}: row {r} (no outlier) col {o}: {g} against plain {p}"
                        );
                    }
                }
                if has_split {
                    eprintln!(
                        "  {kernel} row {r}: error against the exact dot {:.3e}, plain {:.3e}",
                        err_hi.sqrt(),
                        err_plain.sqrt()
                    );
                }
                if massive {
                    outlier_rows += 1;
                    let g = (err_plain / err_hi).sqrt();
                    gain = gain.min(g);
                    assert!(
                        g >= 10.0,
                        "{kernel}: row {r}: error against the exact dot {:.3e}, plain {:.3e}",
                        err_hi.sqrt(),
                        err_plain.sqrt()
                    );
                }
            }
        }
        assert!(
            outlier_rows > 0,
            "{kernel}: no routed row carried an outlier"
        );
        assert_eq!(
            lanes_seen, [true; 4],
            "{kernel}: the carried lanes miss a byte position of the packed word"
        );
        eprintln!(
            "{kernel}: worst error / term sum {worst:e}; {outlier_rows} outlier rows, each at \
             least {gain:.0}x closer to the exact dot than the plain GEMM"
        );
    }

    /// The int8 activation quantizer at rounding ties: each block's amax is `127 * 2^e` with `e`
    /// cycling over the f16-safe range, so the host's correctly rounded `amax / 127` is exactly
    /// `2^e` and every other element is `(k + 0.5) * 2^e`, whose host `v * (1/d)` is exactly
    /// `k + 0.5` at every rounding position. The shader's scale and reciprocal are `exact_div`,
    /// correctly rounded like the host's, and `roundEven` is exact, so every code and every scale
    /// must equal the host's ties-to-even ones, bit for bit (what is left on the GPU is the
    /// product, which Vulkan allows one ULP off and the devices tested round as the host does).
    /// Ties come in two kinds, told apart by where the even code lies: toward zero (2.5 gives 2)
    /// or away from it (3.5 gives 4); half-away, half-toward-zero, half-up and truncation each get
    /// one kind wrong (rounding them all away from zero biased the block).
    /// The fixture must hold enough ties of each kind for equality to mean something.
    ///
    /// It drives the plain `rec.quant_q8` build only. The `-DHI`/`-DLO` variants (taken where
    /// `mmq_lo` is on) run the same `roundEven` and `exact_div` code but are not exercised at ties
    /// here (`quant_emulation_parity` covers them) — a recorded gap, not a silent one.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn quant_q8_matches_the_hosts_ties_to_even_exactly() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        // The fixture must hold at least this many ties of each kind.
        const MIN_TIES_PER_KIND: usize = 500;
        let nblk = K / 32;
        let mut x = vec![0f32; M * K];
        for (i, blk) in x.chunks_mut(32).enumerate() {
            let s = (2f32).powi((i % 23) as i32 - 7); // 2^-7 .. 2^15, exact
            blk[0] = 127.0 * s;
            for (j, v) in blk[1..].iter_mut().enumerate() {
                let k = ((j as i32 * 17) % 253) - 126; // spread over -126 ..= 126
                *v = (2 * k + 1) as f32 * 0.5 * s; // (k + 0.5) * 2^e, exact
            }
        }
        let fx = Fixture::with_x(be, &x);
        let rec = fx.be.recorder().unwrap();
        rec.quant_q8(
            fx.xbuf.as_ref(),
            fx.qa.as_ref(),
            fx.dact.as_ref(),
            fx.sact.as_ref(),
            M,
            K,
        );
        rec.finish().unwrap();
        let qa = download_bytes(&fx.be, fx.qa.as_ref());
        let dact = download_bytes(&fx.be, fx.dact.as_ref());
        let mut bad = Vec::new();
        // Per tie kind: [even code toward zero, even code away from zero].
        let mut ties = [0usize; 2];
        for r in 0..M {
            for b in 0..nblk {
                let blk = &x[r * K + b * 32..r * K + b * 32 + 32];
                let amax = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = 1.0 / d;
                let want_scale = half::f16::from_f32(d).to_bits();
                let at = 2 * (r * nblk + b);
                let got_scale = u16::from_le_bytes([dact[at], dact[at + 1]]);
                if got_scale != want_scale {
                    bad.push(format!(
                        "row {r} block {b}: scale {got_scale:#06x}, the host's {want_scale:#06x}"
                    ));
                }
                for (j, &v) in blk.iter().enumerate() {
                    let scaled = v * id;
                    let want = scaled.round_ties_even().clamp(-127.0, 127.0) as i8;
                    let got = qa[r * K + b * 32 + j] as i8;
                    if got != want {
                        bad.push(format!(
                            "row {r} block {b} element {j}: code {got}, the host's {want}"
                        ));
                    }
                    if scaled.fract().abs() == 0.5 {
                        ties[(scaled.round_ties_even().abs() > scaled.abs()) as usize] += 1;
                    }
                }
            }
        }
        let bad: Vec<_> = bad.into_iter().take(16).collect();
        assert!(
            bad.is_empty(),
            "quant_q8's codes or scales differ from the host's:\n{}",
            bad.join("\n")
        );
        assert!(
            ties.iter().all(|&t| t >= MIN_TIES_PER_KIND),
            "the fixture holds too few rounding ties (even code toward zero, away): {ties:?}"
        );
        eprintln!(
            "quant_q8: {} blocks; all {} codes and {} scales equal the host's, {} ties with the \
             even code toward zero and {} with it away among them",
            M * nblk,
            M * K,
            M * nblk,
            ties[0],
            ties[1]
        );
    }

    /// The same bit equality on blocks whose scale is not a power of two, so the scale and the
    /// reciprocal are inexact and every element sits within a few ULP of a rounding tie
    /// (`infr_testkit::near_tie_block`). A divide off the host's by a last bit moves such an
    /// element across the tie; the power-of-two fixture above cannot see that, as a driver's `/`
    /// is exact there.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn quant_q8_matches_the_host_on_blocks_a_last_bit_of_the_scale_decides() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        // The fixture must hold at least this many elements within 4 ULP of a tie.
        const MIN_NEAR_TIES: usize = 200;
        let nblk = K / 32;
        let mut x = Vec::with_capacity(M * K);
        for i in 0..M * nblk {
            x.extend(infr_testkit::near_tie_block(
                i as u32,
                infr_testkit::NearTie::Scale(127),
            ));
        }
        let near: usize = x
            .chunks(32)
            .map(|b| infr_testkit::near_ties(b, infr_testkit::NearTie::Scale(127)))
            .sum();
        assert!(
            near >= MIN_NEAR_TIES,
            "the fixture holds too few near-ties: {near}"
        );
        let fx = Fixture::with_x(be, &x);
        let rec = fx.be.recorder().unwrap();
        rec.quant_q8(
            fx.xbuf.as_ref(),
            fx.qa.as_ref(),
            fx.dact.as_ref(),
            fx.sact.as_ref(),
            M,
            K,
        );
        rec.finish().unwrap();
        let qa = download_bytes(&fx.be, fx.qa.as_ref());
        let dact = download_bytes(&fx.be, fx.dact.as_ref());
        let mut bad = Vec::new();
        for (i, blk) in x.chunks(32).enumerate() {
            let amax = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = 1.0 / d;
            let want_scale = half::f16::from_f32(d).to_bits();
            let got_scale = u16::from_le_bytes([dact[2 * i], dact[2 * i + 1]]);
            if got_scale != want_scale {
                bad.push(format!(
                    "block {i}: scale {got_scale:#06x}, the host's {want_scale:#06x}"
                ));
            }
            for (j, &v) in blk.iter().enumerate() {
                let want = (v * id).round_ties_even().clamp(-127.0, 127.0) as i8;
                let got = qa[i * 32 + j] as i8;
                if got != want {
                    bad.push(format!(
                        "block {i} element {j}: code {got}, the host's {want}"
                    ));
                }
            }
        }
        let bad: Vec<_> = bad.into_iter().take(16).collect();
        assert!(
            bad.is_empty(),
            "quant_q8's codes or scales differ from the host's:\n{}",
            bad.join("\n")
        );
        eprintln!(
            "quant_q8: {} blocks, {near} elements within 4 ULP of a tie; every code and scale \
             equals the host's",
            M * nblk
        );
    }

    /// The expert grid (`_xp` at BM=64 and `_xp32` at BM=32) with `nblk` not a multiple of 4, each
    /// output within `dec_tol` of the host decomposition.
    fn check_q5_0_and_q8_0_expert_grid(be: &VulkanBackend, dec_tol: f64) {
        let expert_cases: &[(usize, usize, &[u32])] = &[
            (96, 64, &[40, 30]),        // avg=35 -> BM=64 (_xp)
            (160, 64, &[10, 0, 18, 5]), // avg=8  -> BM=32 (_xp32)
        ];
        for &(k, n, counts_slice) in expert_cases {
            let n_expert = counts_slice.len();
            let nblk = k / 32;
            let total_rows: usize = counts_slice.iter().map(|&c| c as usize).sum();
            let npad = total_rows.div_ceil(64) * 64 + 64;
            let mut offsets_vec = Vec::with_capacity(n_expert);
            let mut cur = 0u32;
            for &c in counts_slice {
                offsets_vec.push(cur);
                cur += c;
            }
            let x: Vec<f32> = (0..total_rows * k)
                .map(|i| ((i as f32) * 0.23 - 0.4).cos())
                .collect();
            let xbuf = be
                .alloc(total_rows * k * 4, BufferUsage::Activations)
                .unwrap();
            be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
            let qa = be.alloc(npad * k, BufferUsage::Activations).unwrap();
            let dact = be.alloc(npad * nblk * 2, BufferUsage::Activations).unwrap();
            let sact = be.alloc(npad * nblk * 2, BufferUsage::Activations).unwrap();
            let counts_b = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
            let offsets_b = be.alloc(n_expert * 4, BufferUsage::Activations).unwrap();
            be.upload(counts_b.as_ref(), bytemuck::cast_slice(counts_slice))
                .unwrap();
            be.upload(offsets_b.as_ref(), bytemuck::cast_slice(&offsets_vec))
                .unwrap();
            let rec = be.recorder().unwrap();
            rec.quant_q8(
                xbuf.as_ref(),
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                total_rows,
                k,
            );
            rec.finish().unwrap();
            let qa_h = download_bytes(be, qa.as_ref());
            let dact_h = download_bytes(be, dact.as_ref());

            for dt in [DType::Q5_0, DType::Q8_0] {
                let stride = n * k;
                let bank = synth_bank(dt, n_expert * stride, 0x9abc ^ dt as u64 ^ (k as u64));
                let w_host = infr_gguf::dequant::dequant_block(dt, &bank).unwrap();
                let wbuf = be.alloc(bank.len(), BufferUsage::Weights).unwrap();
                be.upload(wbuf.as_ref(), &bank).unwrap();
                let out = be.alloc(npad * n * 4, BufferUsage::Activations).unwrap();
                let rec = be.recorder().unwrap();
                rec.matmul_mmq_experts(
                    dt,
                    "test_xp",
                    qa.as_ref(),
                    dact.as_ref(),
                    None,
                    wbuf.as_ref(),
                    0,
                    stride,
                    counts_b.as_ref(),
                    offsets_b.as_ref(),
                    out.as_ref(),
                    total_rows,
                    k,
                    n,
                    n_expert,
                    1,
                );
                rec.finish().unwrap();
                let mut got = vec![0f32; total_rows * n];
                be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut got))
                    .unwrap();
                let mut worst = 0f64;
                for ex in 0..n_expert {
                    let off = offsets_vec[ex] as usize;
                    let cnt = counts_slice[ex] as usize;
                    for r in off..off + cnt {
                        for o in 0..n {
                            let (mut want, mut mag) = (0f64, 0f64);
                            for b in 0..nblk {
                                let da = f16_at(&dact_h, r * nblk + b);
                                let mut dot = 0f64;
                                for j in b * 32..(b + 1) * 32 {
                                    let w = w_host[ex * stride + o * k + j] as f64;
                                    let q = qa_h[r * k + j] as i8 as f64;
                                    dot += q * w;
                                    mag += (q * w * da).abs();
                                }
                                want += da * dot;
                            }
                            let g = got[r * n + o] as f64;
                            let err = (g - want).abs() / mag;
                            worst = worst.max(err);
                            assert!(
                                err <= dec_tol,
                                "{dt:?} expert_grid (k={k},n={n},ex={ex}) row {r} col {o}: \
                                 got {g} want {want} (rel {err:e})"
                            );
                        }
                    }
                }
                eprintln!(
                    "{dt:?} expert_grid (k={k},n={n},n_expert={n_expert}): worst rel err={worst:e}"
                );
            }
        }
    }

    /// 4-block K-tiled Q5_0 and Q8_0 MMQ (`native_gemm_mmq_q5_0.comp`, `native_gemm_mmq_q8_0.comp`)
    /// across plain dense (`matmul_mmq_at`), fused two-code (`matmul_mmq_lo_at`, `-DACT_LO`), and
    /// batched expert grid (`matmul_mmq_experts` at both BM=64 `_xp` and BM=32 `_xp32`): covers
    /// `nblk` not a multiple of 4 (`k=96`/`nblk=3`, `k=160`/`nblk=5`) and gemma-3's width
    /// (`k=1152`/`nblk=36`), multiple output rows (`n=64, 128`) and both even and odd block
    /// offsets (`w_base=0, 32`) so both `bd % 4 == 0` and `bd % 4 == 2` block alignments are
    /// exercised. Every output is held to the exact host f64 decomposition of the GPU's quantized
    /// codes against the host dequant of the weight bytes.
    #[test]
    #[ignore = "requires a Vulkan GPU with int8 dot"]
    fn q5_0_and_q8_0_mmq_match_decomposition_across_k_tilings_and_alignments() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        if !be.caps().i8_dot {
            infr_testkit::note_skip(
                &"q5_0_and_q8_0_mmq_match_decomposition_across_k_tilings_and_alignments: \
                 no int8 dot here",
            );
            return;
        }
        const DEC_TOL: f64 = 1e-6;
        let lo_step = 1.0 / crate::recorder::QUANT_Q8_LO_DIV as f64;
        // (m, k, n, w_base)
        let shapes: &[(usize, usize, usize, usize)] = &[
            (70, 96, 128, 0),
            (70, 160, 128, 32),
            (64, 1152, 128, 0),
            (64, 1152, 64, 32),
        ];

        for &(m, k, n, w_base) in shapes {
            let nblk = k / 32;
            let mpad = m.div_ceil(64) * 64;
            let x: Vec<f32> = (0..m * k)
                .map(|i| {
                    let spike = if i % 97 == 5 { 15.0 } else { 1.0 };
                    ((i as f32) * 0.31 + 0.1).sin() * spike
                })
                .collect();
            let xbuf = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
            be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();

            let acts = quantize_both(&be, xbuf.as_ref(), m, k);
            let TwoCodeActs {
                qa,
                dact,
                sact,
                qa_lo,
                dact_lo,
                sact_lo,
                qlo,
                slo,
            } = &acts;
            let qa_h = download_bytes(&be, qa.as_ref());
            let dact_h = download_bytes(&be, dact.as_ref());
            let qa_lo_h = download_bytes(&be, qa_lo.as_ref());
            let dact_lo_h = download_bytes(&be, dact_lo.as_ref());
            let qlo_h = download_bytes(&be, qlo.as_ref());

            for dt in [DType::Q5_0, DType::Q8_0] {
                let mut bank = synth_bank(dt, w_base, 0x1234 ^ dt as u64 ^ (k as u64));
                let rows = synth_bank(dt, n * k, 0x5678 ^ dt as u64 ^ (k as u64));
                bank.extend_from_slice(&rows);
                let w_host = infr_gguf::dequant::dequant_block(dt, &rows).unwrap();
                let wbuf = be.alloc(bank.len(), BufferUsage::Weights).unwrap();
                be.upload(wbuf.as_ref(), &bank).unwrap();
                let w_addr = wbuf.device_addr().expect("weights carry a device address");

                for form in [LoForm::Split, LoForm::Joint] {
                    let out_plain = be.alloc(mpad * n * 4, BufferUsage::Activations).unwrap();
                    let out_lo = be.alloc(mpad * n * 4, BufferUsage::Activations).unwrap();
                    let rec = be.recorder().unwrap();
                    rec.matmul_mmq_at(
                        dt,
                        qa.as_ref(),
                        dact.as_ref(),
                        sact.as_ref(),
                        w_addr,
                        w_base,
                        out_plain.as_ref(),
                        m,
                        k,
                        n,
                    );
                    rec.matmul_mmq_lo_at(
                        dt,
                        form,
                        [
                            qa_lo.as_ref(),
                            dact_lo.as_ref(),
                            sact_lo.as_ref(),
                            qlo.as_ref(),
                            slo.as_ref(),
                        ],
                        w_addr,
                        w_base,
                        out_lo.as_ref(),
                        m,
                        k,
                        n,
                    );
                    rec.finish().unwrap();

                    let mut got_plain = vec![0f32; mpad * n];
                    let mut got_lo = vec![0f32; mpad * n];
                    be.download(out_plain.as_ref(), bytemuck::cast_slice_mut(&mut got_plain))
                        .unwrap();
                    be.download(out_lo.as_ref(), bytemuck::cast_slice_mut(&mut got_lo))
                        .unwrap();

                    let (mut worst_plain, mut worst_lo) = (0f64, 0f64);
                    for r in 0..m {
                        for o in 0..n {
                            let (mut want_p, mut mag_p) = (0f64, 0f64);
                            let (mut want_l, mut mag_l) = (0f64, 0f64);
                            for b in 0..nblk {
                                let da_p = f16_at(&dact_h, r * nblk + b);
                                let da_l = f16_at(&dact_lo_h, r * nblk + b);
                                let (mut dot_p, mut dot_l) = (0f64, 0f64);
                                for j in b * 32..(b + 1) * 32 {
                                    let w = w_host[o * k + j] as f64;
                                    let qp = qa_h[r * k + j] as i8 as f64;
                                    let ql = qa_lo_h[r * k + j] as i8 as f64
                                        + qlo_h[r * k + j] as i8 as f64 * lo_step;
                                    dot_p += qp * w;
                                    mag_p += (qp * w * da_p).abs();
                                    dot_l += ql * w;
                                    mag_l += (ql * w * da_l).abs();
                                }
                                want_p += da_p * dot_p;
                                want_l += da_l * dot_l;
                            }
                            let gp = got_plain[r * n + o] as f64;
                            let gl = got_lo[r * n + o] as f64;
                            let ep = (gp - want_p).abs() / mag_p;
                            let el = (gl - want_l).abs() / mag_l;
                            worst_plain = worst_plain.max(ep);
                            worst_lo = worst_lo.max(el);
                            assert!(
                                ep <= DEC_TOL,
                                "{dt:?} plain (m={m},k={k},n={n},w_base={w_base}) row {r} col {o}: \
                             got {gp} want {want_p} (rel {ep:e})"
                            );
                            assert!(
                                el <= DEC_TOL,
                                "{dt:?} act_lo {form:?} (m={m},k={k},n={n},w_base={w_base}) row {r} col {o}: \
                             got {gl} want {want_l} (rel {el:e})"
                            );
                        }
                    }
                    eprintln!(
                        "{dt:?} (m={m},k={k},n={n},w_base={w_base}): worst rel err plain={worst_plain:e}, act_lo {form:?}={worst_lo:e}"
                    );
                }
            }
        }

        check_q5_0_and_q8_0_expert_grid(&be, DEC_TOL);
    }

    /// The plain (one-code) and two-code (`-DLO`) int8 activations of one `x`, their rows padded
    /// to a multiple of 64 as the adapter pads them.
    struct TwoCodeActs {
        qa: Box<dyn infr_core::backend::Buffer>,
        dact: Box<dyn infr_core::backend::Buffer>,
        sact: Box<dyn infr_core::backend::Buffer>,
        qa_lo: Box<dyn infr_core::backend::Buffer>,
        dact_lo: Box<dyn infr_core::backend::Buffer>,
        sact_lo: Box<dyn infr_core::backend::Buffer>,
        qlo: Box<dyn infr_core::backend::Buffer>,
        slo: Box<dyn infr_core::backend::Buffer>,
    }

    /// Quantizes the `m` x `k` activations in `xbuf` both ways.
    fn quantize_both(
        be: &VulkanBackend,
        xbuf: &dyn infr_core::backend::Buffer,
        m: usize,
        k: usize,
    ) -> TwoCodeActs {
        let nblk = k / 32;
        let mpad = m.div_ceil(64) * 64;
        let qa = be.alloc(mpad * k, BufferUsage::Activations).unwrap();
        let dact = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();
        // Two-code (-DLO) quantization
        let qa_lo = be.alloc(mpad * k, BufferUsage::Activations).unwrap();
        let dact_lo = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();
        let sact_lo = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();
        let qlo = be.alloc(mpad * k, BufferUsage::Activations).unwrap();
        let slo = be.alloc(mpad * nblk * 4, BufferUsage::Activations).unwrap();

        let rec = be.recorder().unwrap();
        rec.quant_q8(xbuf, qa.as_ref(), dact.as_ref(), sact.as_ref(), m, k);
        rec.quant_q8_lo(
            xbuf,
            qa_lo.as_ref(),
            dact_lo.as_ref(),
            sact_lo.as_ref(),
            qlo.as_ref(),
            slo.as_ref(),
            m,
            k,
        );
        rec.finish().unwrap();
        TwoCodeActs {
            qa,
            dact,
            sact,
            qa_lo,
            dact_lo,
            sact_lo,
            qlo,
            slo,
        }
    }

    /// The 64x64 MMQ outputs `(plain, lo, has_fused_lo)` over `mpad` rows: the reference the wide
    /// builds are held to.
    fn mmq_64x64_reference(
        be: &VulkanBackend,
        dt: DType,
        form: LoForm,
        acts: &TwoCodeActs,
        w_addr: u64,
        w_base: usize,
        (m, k, n): (usize, usize, usize),
    ) -> (Vec<f32>, Vec<f32>, bool) {
        let TwoCodeActs {
            qa,
            dact,
            sact,
            qa_lo,
            dact_lo,
            sact_lo,
            qlo,
            slo,
        } = acts;
        let mpad = m.div_ceil(64) * 64;
        let ref_plain_b = be.alloc(mpad * n * 4, BufferUsage::Activations).unwrap();
        let ref_lo_b = be.alloc(mpad * n * 4, BufferUsage::Activations).unwrap();
        let has_mmq_lo = crate::kernels::native_gemm_mmq_lo_spv(dt, form).is_some();
        let mut ref_lo_tmp = None;
        let rec = be.recorder().unwrap();
        rec.matmul_mmq_at(
            dt,
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            w_addr,
            w_base,
            ref_plain_b.as_ref(),
            m,
            k,
            n,
        );
        if has_mmq_lo {
            rec.matmul_mmq_lo_at(
                dt,
                form,
                [
                    qa_lo.as_ref(),
                    dact_lo.as_ref(),
                    sact_lo.as_ref(),
                    qlo.as_ref(),
                    slo.as_ref(),
                ],
                w_addr,
                w_base,
                ref_lo_b.as_ref(),
                m,
                k,
                n,
            );
        } else {
            // Symmetric format without a fused 64x64 `-DACT_LO` build (Q2_0): mirror
            // the adapter's two-pass `matmul_mmq_at` + `add_scaled` reference.
            let tmp = be.alloc(mpad * n * 4, BufferUsage::Activations).unwrap();
            rec.matmul_mmq_at(
                dt,
                qa_lo.as_ref(),
                dact_lo.as_ref(),
                sact_lo.as_ref(),
                w_addr,
                w_base,
                ref_lo_b.as_ref(),
                m,
                k,
                n,
            );
            rec.matmul_mmq_at(
                dt,
                qlo.as_ref(),
                dact_lo.as_ref(),
                slo.as_ref(),
                w_addr,
                w_base,
                tmp.as_ref(),
                m,
                k,
                n,
            );
            rec.add_scaled(
                tmp.as_ref(),
                ref_lo_b.as_ref(),
                1.0 / crate::recorder::QUANT_Q8_LO_DIV,
                m * n,
            );
            ref_lo_tmp = Some(tmp);
        }
        rec.finish().unwrap();
        drop(ref_lo_tmp);
        let mut ref_plain = vec![0f32; mpad * n];
        let mut ref_lo = vec![0f32; mpad * n];
        be.download(
            ref_plain_b.as_ref(),
            bytemuck::cast_slice_mut(&mut ref_plain),
        )
        .unwrap();
        be.download(ref_lo_b.as_ref(), bytemuck::cast_slice_mut(&mut ref_lo))
            .unwrap();
        (ref_plain, ref_lo, has_mmq_lo)
    }

    /// What the wide tests fill an output with, to see that the padding rows stay untouched.
    const SENTINEL: f32 = -777.25;

    /// The wide build's `(plain, lo)` outputs over `mpad` rows, each prefilled with [`SENTINEL`].
    fn run_mmq_wide(
        be: &VulkanBackend,
        dt: DType,
        tile: crate::kernels::MmqWideTile,
        form: LoForm,
        acts: &TwoCodeActs,
        (w_addr, w_base): (u64, usize),
        (m, k, n): (usize, usize, usize),
    ) -> (Vec<f32>, Vec<f32>) {
        let TwoCodeActs {
            qa,
            dact,
            sact,
            qa_lo,
            dact_lo,
            sact_lo,
            qlo,
            slo,
        } = acts;
        let mpad = m.div_ceil(64) * 64;
        let sentinel_init = vec![SENTINEL; mpad * n];
        let out_plain_b = be.alloc(mpad * n * 4, BufferUsage::Activations).unwrap();
        let out_lo_b = be.alloc(mpad * n * 4, BufferUsage::Activations).unwrap();
        be.upload(out_plain_b.as_ref(), bytemuck::cast_slice(&sentinel_init))
            .unwrap();
        be.upload(out_lo_b.as_ref(), bytemuck::cast_slice(&sentinel_init))
            .unwrap();

        let rec = be.recorder().unwrap();
        rec.matmul_mmq_wide_at(
            dt,
            tile,
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            w_addr,
            w_base,
            out_plain_b.as_ref(),
            m,
            k,
            n,
        );
        rec.matmul_mmq_wide_lo_at(
            dt,
            tile,
            form,
            [
                qa_lo.as_ref(),
                dact_lo.as_ref(),
                sact_lo.as_ref(),
                qlo.as_ref(),
                slo.as_ref(),
            ],
            w_addr,
            w_base,
            out_lo_b.as_ref(),
            m,
            k,
            n,
        );
        rec.finish().unwrap();

        let mut got_plain = vec![0f32; mpad * n];
        let mut got_lo = vec![0f32; mpad * n];
        be.download(
            out_plain_b.as_ref(),
            bytemuck::cast_slice_mut(&mut got_plain),
        )
        .unwrap();
        be.download(out_lo_b.as_ref(), bytemuck::cast_slice_mut(&mut got_lo))
            .unwrap();
        (got_plain, got_lo)
    }

    /// The wide, low-register non-coopmat dp4a prefill MMQ GEMM SPIR-V
    /// (`native_gemm_mmq_wide.comp`) for Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, Q8_0, Q4_0, IQ4_NL,
    /// IQ4_XS, MXFP4, Q2_0 and PQ2_0 — both tiles (`128x64`, `128x128`) in plain and `-DACT_LO`
    /// form — verified against BOTH the
    /// existing 64×64 `matmul_mmq_at` / `matmul_mmq_lo_at` (two-pass `matmul_mmq_at` + `add_scaled`
    /// for Q2_0/PQ2_0, which have no 64×64 `-DACT_LO` build) AND the exact host f64 decomposition
    /// across `m = 70, 128, 192` (including `mpad < ceil(m/128)*128` at `m = 192`), `k = 64, 256,
    /// 512, 1152` (`k >= 128` for PQ2_0), `n = 128, 256`, and non-zero `w_base` (`256` for
    /// Q4_K/Q5_K/Q6_K — exercising Q6_K's odd 210 B block funnel; `128` and `256` for PQ2_0 —
    /// exercising odd and even 34 B block offsets; `64` and `128` for Q2_0 — exercising odd and
    /// even 18 B block offsets; and `32` for Q5_0/Q5_1/Q8_0 — exercising odd 2-byte block
    /// alignment on Q5_0/Q8_0 and 24-byte blocks on Q5_1). Wide against 64×64, and each of the two
    /// against f64, are held to the bounds. Also verifies bitwise identity against 64×64 MMQ plain
    /// (and fused `-DACT_LO` where one exists), except on AMD's proprietary driver, and that rows
    /// `m..mpad` in `c` stay untouched.
    #[test]
    #[ignore = "requires a Vulkan GPU with int8 dot"]
    fn mmq_wide_matches_mmq_and_decomposition_across_all_builds() {
        use crate::kernels::MmqWideTile::{Tile128x64, Tile128x128};
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return;
        };
        if !be.caps().i8_dot {
            infr_testkit::note_skip(
                &"mmq_wide_matches_mmq_and_decomposition_across_all_builds: \
                 no int8 dot here",
            );
            return;
        }
        const DEC_TOL: f64 = 1e-5;
        const MMQ_TOL: f64 = 1e-5;
        // Under AMD's proprietary driver the wide and 64x64 builds can differ in the last bits;
        // both still hold the bounds.
        let bit_exact = be.shared.driver_id != Some(ash::vk::DriverId::AMD_PROPRIETARY);
        let lo_step = 1.0 / crate::recorder::QUANT_Q8_LO_DIV as f64;
        // (m, k, n, w_base_blks): 0 -> zero offset, 1 -> 1 block (odd), 2 -> 2 blocks (even)
        let shapes: &[(usize, usize, usize, usize)] = &[
            (70, 64, 128, 0),
            (70, 256, 128, 1),
            (128, 512, 256, 0),
            (192, 1152, 128, 2),
        ];

        let mut compared = 0;
        for &(m, k, n, w_base_blks) in shapes {
            let nblk = k / 32;
            let mpad = m.div_ceil(64) * 64;
            let x: Vec<f32> = (0..m * k)
                .map(|i| {
                    let spike = if i % 97 == 5 { 15.0 } else { 1.0 };
                    ((i as f32) * 0.29 + 0.13).sin() * spike
                })
                .collect();
            let xbuf = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
            be.upload(xbuf.as_ref(), bytemuck::cast_slice(&x)).unwrap();

            let acts = quantize_both(&be, xbuf.as_ref(), m, k);
            let TwoCodeActs {
                qa,
                dact,
                sact,
                qa_lo,
                dact_lo,
                qlo,
                ..
            } = &acts;

            let qa_h = download_bytes(&be, qa.as_ref());
            let dact_h = download_bytes(&be, dact.as_ref());
            let sact_h = download_bytes(&be, sact.as_ref());
            let qa_lo_h = download_bytes(&be, qa_lo.as_ref());
            let dact_lo_h = download_bytes(&be, dact_lo.as_ref());
            let qlo_h = download_bytes(&be, qlo.as_ref());

            for dt in [
                DType::Q4K,
                DType::Q5K,
                DType::Q6K,
                DType::Q5_0,
                DType::Q5_1,
                DType::Q8_0,
                DType::Q4_0,
                DType::Iq4Nl,
                DType::Iq4Xs,
                DType::Mxfp4,
                DType::Q2_0,
                DType::Pq2_0,
            ] {
                if dt == DType::Pq2_0 && !k.is_multiple_of(128) {
                    continue;
                }
                if dt == DType::Iq4Xs && !k.is_multiple_of(256) {
                    continue;
                }
                let blk_align = match dt {
                    DType::Q4K | DType::Q5K | DType::Q6K | DType::Iq4Xs => 256,
                    DType::Pq2_0 => 128,
                    DType::Q2_0 => 64,
                    _ => 32,
                };
                let w_base = w_base_blks * blk_align;
                let mut bank = synth_bank(dt, w_base, 0x1357 ^ dt as u64 ^ (k as u64));
                let rows = synth_bank(dt, n * k, 0x2468 ^ dt as u64 ^ (k as u64));
                bank.extend_from_slice(&rows);
                let w_host = infr_gguf::dequant::dequant_block(dt, &rows).unwrap();
                let mins = block_mins(dt, &rows);
                let padded_bank = crate::linear::pad_to_u32_align(&bank);
                let wbuf = be.alloc(padded_bank.len(), BufferUsage::Weights).unwrap();
                be.upload(wbuf.as_ref(), &padded_bank).unwrap();
                let w_addr = wbuf.device_addr().expect("weights carry a device address");

                for form in [LoForm::Split, LoForm::Joint] {
                    let (ref_plain, ref_lo, has_mmq_lo) =
                        mmq_64x64_reference(&be, dt, form, &acts, w_addr, w_base, (m, k, n));

                    for tile in [Tile128x64, Tile128x128] {
                        if crate::kernels::native_gemm_mmq_wide_spv(dt, tile, Some(form)).is_none()
                        {
                            assert_eq!(
                                form,
                                LoForm::Joint,
                                "{dt:?} {tile:?} has no two-code build"
                            );
                            continue;
                        }
                        compared += usize::from(form == LoForm::Joint);
                        let (got_plain, got_lo) =
                            run_mmq_wide(&be, dt, tile, form, &acts, (w_addr, w_base), (m, k, n));

                        // Padding rows m..mpad must remain untouched.
                        for r in m..mpad {
                            for o in 0..n {
                                assert_eq!(
                                    got_plain[r * n + o].to_bits(),
                                    SENTINEL.to_bits(),
                                    "{dt:?} {tile:?} plain overwrote padding row {r} col {o}"
                                );
                                assert_eq!(
                                    got_lo[r * n + o].to_bits(),
                                    SENTINEL.to_bits(),
                                    "{dt:?} {tile:?} lo overwrote padding row {r} col {o}"
                                );
                            }
                        }

                        let (mut worst_dec_p, mut worst_dec_l) = (0f64, 0f64);
                        let (mut worst_mmq_p, mut worst_mmq_l) = (0f64, 0f64);
                        let (mut worst_ref_p, mut worst_ref_l) = (0f64, 0f64);
                        let (mut bits_p, mut bits_l) = (0usize, 0usize);
                        for r in 0..m {
                            for o in 0..n {
                                let (mut want_p, mut mag_p) = (0f64, 0f64);
                                let (mut want_l, mut mag_l) = (0f64, 0f64);
                                for b in 0..nblk {
                                    let da_p = f16_at(&dact_h, r * nblk + b);
                                    let sa_p = da_p * i16_at(&sact_h, r * nblk + b);
                                    let da_l = f16_at(&dact_lo_h, r * nblk + b);
                                    let min = mins[o * nblk + b] as f64;
                                    let (mut dot_p, mut dot_l, mut sum_l) = (0f64, 0f64, 0f64);
                                    for j in b * 32..(b + 1) * 32 {
                                        let w = w_host[o * k + j] as f64 - min;
                                        let qp = qa_h[r * k + j] as i8 as f64;
                                        let ql = qa_lo_h[r * k + j] as i8 as f64
                                            + qlo_h[r * k + j] as i8 as f64 * lo_step;
                                        dot_p += qp * w;
                                        mag_p += (qp * w * da_p).abs();
                                        dot_l += ql * w;
                                        sum_l += ql;
                                        mag_l += (ql * w * da_l).abs();
                                    }
                                    want_p += da_p * dot_p + sa_p * min;
                                    mag_p += (sa_p * min).abs();
                                    want_l += da_l * dot_l + da_l * sum_l * min;
                                    mag_l += (da_l * sum_l * min).abs();
                                }
                                let gp = got_plain[r * n + o] as f64;
                                let gl = got_lo[r * n + o] as f64;
                                let rp = ref_plain[r * n + o] as f64;
                                let rl = ref_lo[r * n + o] as f64;
                                let ep = (gp - want_p).abs() / mag_p;
                                let el = (gl - want_l).abs() / mag_l;
                                let mp = (gp - rp).abs() / mag_p;
                                let ml = (gl - rl).abs() / mag_l;
                                let xp = (rp - want_p).abs() / mag_p;
                                let xl = (rl - want_l).abs() / mag_l;
                                worst_ref_p = worst_ref_p.max(xp);
                                worst_ref_l = worst_ref_l.max(xl);
                                bits_p += usize::from(
                                    got_plain[r * n + o].to_bits()
                                        != ref_plain[r * n + o].to_bits(),
                                );
                                bits_l += usize::from(
                                    got_lo[r * n + o].to_bits() != ref_lo[r * n + o].to_bits(),
                                );
                                worst_dec_p = worst_dec_p.max(ep);
                                worst_dec_l = worst_dec_l.max(el);
                                worst_mmq_p = worst_mmq_p.max(mp);
                                worst_mmq_l = worst_mmq_l.max(ml);
                                assert!(
                                    ep <= DEC_TOL,
                                    "{dt:?} {tile:?} plain (m={m},k={k},n={n},w_base={w_base}) \
                                 row {r} col {o}: got {gp} want {want_p} (rel {ep:e})"
                                );
                                assert!(
                                    el <= DEC_TOL,
                                    "{dt:?} {tile:?} act_lo {form:?} (m={m},k={k},n={n},w_base={w_base}) \
                                 row {r} col {o}: got {gl} want {want_l} (rel {el:e})"
                                );
                                assert!(
                                    xp <= DEC_TOL,
                                    "{dt:?} {tile:?} 64x64 mmq plain (m={m},k={k},n={n},w_base={w_base}) \
                                 row {r} col {o}: got {rp} want {want_p} (rel {xp:e})"
                                );
                                assert!(
                                    xl <= DEC_TOL,
                                    "{dt:?} {tile:?} 64x64 mmq act_lo {form:?} (m={m},k={k},n={n},w_base={w_base}) \
                                 row {r} col {o}: got {rl} want {want_l} (rel {xl:e})"
                                );
                                assert!(
                                    mp <= MMQ_TOL,
                                    "{dt:?} {tile:?} plain vs 64x64 mmq (m={m},k={k},n={n},w_base={w_base}) \
                                 row {r} col {o}: wide {gp} ref {rp} (rel {mp:e})"
                                );
                                if bit_exact {
                                    assert_eq!(
                                        got_plain[r * n + o].to_bits(),
                                        ref_plain[r * n + o].to_bits(),
                                        "{dt:?} {tile:?} plain not bitwise identical to 64x64 mmq \
                                     (m={m},k={k},n={n},w_base={w_base}) row {r} col {o}: wide {gp} ref {rp}"
                                    );
                                }
                                assert!(
                                    ml <= MMQ_TOL,
                                    "{dt:?} {tile:?} act_lo {form:?} vs 64x64 mmq (m={m},k={k},n={n},w_base={w_base}) \
                                 row {r} col {o}: wide {gl} ref {rl} (rel {ml:e})"
                                );
                                if bit_exact && has_mmq_lo {
                                    assert_eq!(
                                        got_lo[r * n + o].to_bits(),
                                        ref_lo[r * n + o].to_bits(),
                                        "{dt:?} {tile:?} act_lo {form:?} not bitwise identical to 64x64 mmq_lo \
                                     (m={m},k={k},n={n},w_base={w_base}) row {r} col {o}: wide {gl} ref {rl}"
                                    );
                                }
                            }
                        }
                        eprintln!(
                            "{dt:?} {tile:?} {form:?} (m={m},k={k},n={n},w_base={w_base}): \
                         dec plain={worst_dec_p:e} lo={worst_dec_l:e} | \
                         vs64 plain={worst_mmq_p:e} lo={worst_mmq_l:e} | \
                         64 plain={worst_ref_p:e} lo={worst_ref_l:e} | \
                         bits differing plain={bits_p} lo={bits_l}"
                        );
                    }
                }
            }
        }
        assert_eq!(
            compared,
            6 * shapes.len(),
            "every joint build meets its 64x64 twin on every shape"
        );
    }
}
