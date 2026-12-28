//! The EXL3 kernels against the host (`infr_gguf::exl3`): `exl3_dequant` bit for bit, `exl3_mmv`
//! within the error a float32 sum of that many terms can make. GPU tests, run on the device
//! `INFR_DEV` names; none pins a stored digest.

// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its skip notices as test output.
#[cfg(test)]
mod tests {
    use crate::recorder::*;
    use half::f16;
    use infr_core::{Backend, backend::BufferUsage};
    use infr_gguf::exl3::{TILE, TILE_PERM, codebook_3inst, dequant_exl3_rotated};
    use std::collections::HashSet;

    /// xorshift64 from rngr, with the test's own draw helpers.
    struct Rng(rngr::XorShift64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(rngr::XorShift64::new(seed))
        }
        fn next(&mut self) -> u64 {
            self.0.next_u64()
        }
        fn u32(&mut self) -> u32 {
            (self.next() >> 16) as u32
        }
        /// A value in `[-1, 1)` scaled by a power of two in `0.25..=4`, so the activations'
        /// magnitudes spread over a few binades.
        fn unit(&mut self) -> f32 {
            let m = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
            (2.0 * m - 1.0) * [0.25, 1.0, 4.0][(self.next() >> 60) as usize % 3]
        }
    }

    fn backend() -> VulkanBackend {
        let be = VulkanBackend::new_with(std::sync::Arc::new(crate::test_config())).unwrap();
        eprintln!("exl3 tests on {}", be.capabilities().name);
        be
    }

    /// `words` as an uploaded BDA weight buffer (the trellis as the shaders read it via
    /// `native_weight_addr.glsl`: little-endian u32s).
    fn up_words(be: &VulkanBackend, words: &[u32]) -> Box<dyn Buffer> {
        let b = be.alloc(words.len() * 4, BufferUsage::Weights).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(words)).unwrap();
        b
    }

    /// A buffer of `bytes` bytes holding NaN as f32 and as f16 pairs, so a value the kernel leaves
    /// unwritten fails every comparison.
    fn nan_buffer(be: &VulkanBackend, bytes: usize) -> Box<dyn Buffer> {
        let b = be.alloc(bytes, BufferUsage::Activations).unwrap();
        let fill: Vec<u8> = 0x7FFF_7FFFu32
            .to_ne_bytes()
            .iter()
            .copied()
            .cycle()
            .take(bytes)
            .collect();
        be.upload(b.as_ref(), &fill).unwrap();
        b
    }

    fn download_words(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<u32> {
        let mut v = vec![0u8; n * 4];
        be.download(b, &mut v).unwrap();
        v.as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_ne_bytes(*c))
            .collect()
    }

    /// The trellis words as the little-endian bytes the host reads.
    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// The u32 words of a random trellis of `tiles` tiles at `bits` bits.
    fn random_trellis(rng: &mut Rng, tiles: usize, bits: usize) -> Vec<u32> {
        (0..tiles * 8 * bits).map(|_| rng.u32()).collect()
    }

    /// The device's dequantized weight (`[out][in]` fp16 bits) of `trellis`, at `tiles` tiles per
    /// workgroup.
    fn gpu_dequant(
        be: &VulkanBackend,
        trellis: &[u32],
        in_f: usize,
        out_f: usize,
        bits: usize,
        tiles: usize,
    ) -> Vec<u16> {
        let t = up_words(be, trellis);
        let words = in_f * out_f / 2;
        let dst = nan_buffer(be, words * 4);
        let rec = be.recorder().unwrap();
        rec.exl3_dequant_tiles(t.as_ref(), dst.as_ref(), in_f, out_f, bits, tiles)
            .unwrap();
        rec.finish().unwrap();
        download_words(be, dst.as_ref(), words)
            .into_iter()
            .flat_map(|w| [w as u16, (w >> 16) as u16])
            .collect()
    }

    /// The host's `W_hat` as `[out][in]` fp16 bits: `dequant_exl3_rotated` is `[in][out]`.
    fn host_w_hat_transposed(trellis: &[u32], in_f: usize, out_f: usize, bits: usize) -> Vec<u16> {
        let w = dequant_exl3_rotated(&words_to_bytes(trellis), in_f, out_f, bits).unwrap();
        (0..out_f)
            .flat_map(|o| (0..in_f).map(move |i| (i, o)))
            .map(|(i, o)| w[i * out_f + o].to_bits())
            .collect()
    }

    fn first_mismatch(got: &[u16], want: &[u16], in_f: usize) -> String {
        match got.iter().zip(want).position(|(g, w)| g != w) {
            None => String::new(),
            Some(at) => format!(
                "first difference at out {} in {}: device {:#06x}, host {:#06x}",
                at / in_f,
                at % in_f,
                got[at],
                want[at]
            ),
        }
    }

    /// The de Bruijn sequence B(256, 2): every ordered pair of bytes once, cyclically.
    fn de_bruijn_bytes() -> Vec<u8> {
        fn db(t: usize, p: usize, a: &mut [usize; 3], out: &mut Vec<u8>) {
            if t > 2 {
                if 2 % p == 0 {
                    out.extend(a[1..=p].iter().map(|&v| v as u8));
                }
            } else {
                a[t] = a[t - p];
                db(t + 1, p, a, out);
                for j in a[t - p] + 1..256 {
                    a[t] = j;
                    db(t + 1, t, a, out);
                }
            }
        }
        let mut out = Vec::with_capacity(1 << 16);
        db(1, 1, &mut [0; 3], &mut out);
        out
    }

    /// What the device decodes for every one of the 65536 codewords, bit for bit against the host's
    /// weight (`dequant_exl3_rotated`, which is `codebook_3inst` of each window). At 8 bits a
    /// tile's ring is 256 bytes and position `i`'s window is the byte pair `(b[i - 1], b[i])` of
    /// it, cyclically, so tiles cut from a de Bruijn sequence (each starting 255 bytes after the
    /// last, since a tile's own wrap pair is not a sequence pair) reach every window; the test
    /// asserts that the windows it builds are all 65536 values. So it proves the device's f32 sum,
    /// its integer rounding to nearest even and its window extraction equal the host's over the
    /// whole codebook, on this device. It says nothing about distinct codewords decoding to
    /// distinct values, which the format does not promise.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_codebook_decodes_every_index_like_the_host() {
        const BITS: usize = 8;
        // Tiles of 255 new pairs each that cover the sequence's 65536.
        const SEQ_TILES: usize = (1usize << 16).div_ceil(255);
        let seq = de_bruijn_bytes();
        assert_eq!(seq.len(), 1 << 16);
        let tile_bytes =
            |m: usize| -> Vec<u8> { (0..256).map(|i| seq[(255 * m + i) % seq.len()]).collect() };
        // A tile spans 16x16 weights: 18 x 15 tiles is more than the `SEQ_TILES` the sequence
        // needs, and the rest repeat the first.
        let (tk, tn) = (18usize, 15usize);
        assert!(tk * tn >= SEQ_TILES);
        let mut trellis = Vec::new();
        let mut reached = HashSet::new();
        let mut windows = Vec::new();
        for t in 0..tk * tn {
            let ring = tile_bytes(if t < SEQ_TILES { t } else { 0 });
            trellis.extend(
                ring.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_be_bytes(*b)),
            );
            let w: Vec<u16> = (0..256)
                .map(|i| u16::from(ring[(i + 255) % 256]) << 8 | u16::from(ring[i]))
                .collect();
            reached.extend(w.iter().copied());
            windows.push(w);
        }
        // The construction reaches every index: a check that ran fewer would still pass.
        assert_eq!(
            reached.len(),
            1 << 16,
            "the tiles do not reach every codeword"
        );

        let (in_f, out_f) = (tk * TILE, tn * TILE);
        let be = backend();
        let want = host_w_hat_transposed(&trellis, in_f, out_f, BITS);
        // The host's weight is `codebook_3inst` of the windows built above, placed by `TILE_PERM`,
        // so the windows the tiles hold are the ones the comparison below is made over.
        let rotated = dequant_exl3_rotated(&words_to_bytes(&trellis), in_f, out_f, BITS).unwrap();
        for (t, w) in windows.iter().enumerate() {
            let (kt, nt) = (t / tn, t % tn);
            for (i, &window) in w.iter().enumerate() {
                let (r, c) = (TILE_PERM[i] / TILE, TILE_PERM[i] % TILE);
                let at = (kt * TILE + r) * out_f + nt * TILE + c;
                assert_eq!(rotated[at].to_bits(), codebook_3inst(window).to_bits());
            }
        }
        for tiles in [2, 4, 8] {
            let got = gpu_dequant(&be, &trellis, in_f, out_f, BITS, tiles);
            assert!(
                got == want,
                "{} tiles per workgroup: {}",
                tiles,
                first_mismatch(&got, &want, in_f)
            );
        }
    }

    /// `exl3_dequant` against `dequant_exl3_rotated` bit for bit at every width, on a non-square
    /// weight (so the transpose and the tile placement are checked, not only the codebook), at
    /// every workgroup width, with random rings whose windows wrap past the end of every tile.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_dequant_matches_the_host_at_every_width() {
        let be = backend();
        let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);
        // 3 x 5 tiles: a count that is no multiple of any workgroup width, so the last workgroup is
        // ragged.
        let (in_f, out_f) = (3 * TILE, 5 * TILE);
        for bits in 1..=8 {
            let trellis = random_trellis(&mut rng, 15, bits);
            let want = host_w_hat_transposed(&trellis, in_f, out_f, bits);
            // The check can fail: the weight read in the other orientation is not this one.
            let untransposed: Vec<u16> = {
                let w = dequant_exl3_rotated(&words_to_bytes(&trellis), in_f, out_f, bits).unwrap();
                w.iter().map(|v| v.to_bits()).collect()
            };
            assert_ne!(
                want, untransposed,
                "{bits} bits: the transpose is not observable"
            );
            for tiles in [2, 4, 8] {
                let got = gpu_dequant(&be, &trellis, in_f, out_f, bits, tiles);
                assert!(
                    got == want,
                    "{bits} bits, {tiles} tiles per workgroup: {}",
                    first_mismatch(&got, &want, in_f)
                );
            }
        }
    }

    /// Run `f` with `dispatch_wide`'s split point lowered to `split` (`None`: the real one), and
    /// return its result, how many dispatches took the 2-D split, and every grid it recorded.
    fn with_split<R>(split: Option<u32>, f: impl FnOnce() -> R) -> (R, u32, TestGrids) {
        use crate::recorder::tests::{WIDE_SPLIT_AT, WIDE_SPLITS};
        WIDE_SPLIT_AT.with(|c| c.set(split));
        WIDE_SPLITS.with(|c| c.set(0));
        let (r, grids) = capture_test_grids(f);
        WIDE_SPLIT_AT.with(|c| c.set(None));
        (r, WIDE_SPLITS.with(std::cell::Cell::get), grids)
    }

    /// One `exl3_mmv` shape.
    #[derive(Clone, Copy)]
    struct Mmv {
        in_f: usize,
        out_f: usize,
        bits: usize,
        splits: usize,
    }

    /// Which build of the GEMV a run takes.
    #[derive(Clone, Copy)]
    enum Warps {
        /// `Recorder::exl3_mmv`, the build `exl3_mmv.warps` names.
        Default,
        /// `Recorder::exl3_mmv_warps` at this many.
        Explicit(usize),
    }

    /// What `run_mmv` made: the device's row, the host's `W_hat` (`[in][out]`) and the activation.
    struct MmvRun {
        got: Vec<f32>,
        w: Vec<f16>,
        x: Vec<f32>,
        wide_splits: u32,
        grids: TestGrids,
    }

    /// Run the GEMV on a random trellis and activation of shape `c`, with the split point at
    /// `split`.
    fn run_mmv(
        be: &VulkanBackend,
        rng: &mut Rng,
        c: Mmv,
        warps: Warps,
        split: Option<u32>,
    ) -> MmvRun {
        let Mmv {
            in_f,
            out_f,
            bits,
            splits,
        } = c;
        let tiles = (in_f / TILE) * (out_f / TILE);
        let trellis = random_trellis(rng, tiles, bits);
        let w = dequant_exl3_rotated(&words_to_bytes(&trellis), in_f, out_f, bits).unwrap();
        let x: Vec<f32> = (0..in_f).map(|_| rng.unit()).collect();
        let t = up_words(be, &trellis);
        let xb = be.alloc(in_f * 4, BufferUsage::Staging).unwrap();
        be.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
        let partials = nan_buffer(be, splits * out_f * 4);
        let y = nan_buffer(be, out_f * 4);
        let ((), wide_splits, grids) = with_split(split, || {
            let rec = be.recorder().unwrap();
            let (t, xb, p, y) = (t.as_ref(), xb.as_ref(), partials.as_ref(), y.as_ref());
            match warps {
                Warps::Default => rec.exl3_mmv(t, xb, p, y, in_f, out_f, bits, splits),
                Warps::Explicit(n) => rec.exl3_mmv_warps(t, xb, p, y, in_f, out_f, bits, splits, n),
            }
            .unwrap();
            rec.finish().unwrap();
        });
        let got = download_words(be, y.as_ref(), out_f)
            .into_iter()
            .map(f32::from_bits)
            .collect();
        MmvRun {
            got,
            w,
            x,
            wide_splits,
            grids,
        }
    }

    /// The bound every column of `run` meets (see
    /// [`exl3_mmv_matches_an_f64_dot_within_the_float_sum_bound`]), asserted,
    /// and the worst error as a share of it.
    /// A float sum of `n` products in any order has `|fl(sum) - sum| <= gamma_n * sum |w x|` with
    /// `gamma_n = n u / (1 - n u)` and `u = 2^-24` (Higham, Accuracy and Stability of Numerical
    /// Algorithms, 2nd ed., 4.2; the kernel's first product is an fma's rounding too). `W_hat` and
    /// `x` are exact inputs to both sides and the fp16 weight widens exactly. The reference is an
    /// f64 sum, which has the same bound at `u = 2^-53`: the two add, so the bound is
    /// `(gamma_n(2^-24) + gamma_n(2^-53)) * sum |w x|`.
    fn check_mmv(c: Mmv, run: &MmvRun) -> f64 {
        let Mmv {
            in_f,
            out_f,
            bits,
            splits,
        } = c;
        let gamma = |n: usize, u: f64| n as f64 * u / (1.0 - n as f64 * u);
        let bound_scale = gamma(in_f, 2f64.powi(-24)) + gamma(in_f, 2f64.powi(-53));
        let mut worst = 0f64;
        for (col, &g) in run.got.iter().enumerate() {
            let (mut dot, mut abs) = (0f64, 0f64);
            for (i, &xi) in run.x.iter().enumerate() {
                let p = f64::from(run.w[i * out_f + col].to_f32()) * f64::from(xi);
                dot += p;
                abs += p.abs();
            }
            let err = (f64::from(g) - dot).abs();
            let bound = bound_scale * abs;
            assert!(
                err <= bound,
                "in {in_f} out {out_f} bits {bits} splits {splits}, column {col}: device {g} host \
                 {dot}, error {err:e} over the bound {bound:e}"
            );
            // The bound is under the error of every weight being one fp16 half-ulp (2^-12 of its
            // own size) off in the direction of its activation, which is what it must catch.
            assert!(
                bound < abs * 2f64.powi(-12),
                "the bound is too loose to catch a weight error"
            );
            if abs > 0.0 {
                worst = worst.max(err / bound);
            }
        }
        worst
    }

    /// `exl3_mmv` against an f64 dot product over the host's `W_hat`, within the float-sum bound
    /// [`check_mmv`] derives, for shapes covering split-K and outputs the workgroup width does not
    /// divide.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_mmv_matches_an_f64_dot_within_the_float_sum_bound() {
        let be = backend();
        let mut rng = Rng::new(0xD1B5_4A32_D192_ED03);
        // (shape, warps per workgroup). Outputs of 5 strips on 4 warps, 3 on 2, and 1 on 4 leave a
        // last workgroup with warps past the output; 16 ranges is one tile each; 4 ranges over 6
        // tiles cut 2 + 2 + 2 + 0, so the last range is empty and must write a zero plane.
        let case = |in_f, out_f, bits, splits| Mmv {
            in_f,
            out_f,
            bits,
            splits,
        };
        let cases = [
            (case(16, 16, 1, 1), 1),
            (case(256, 80, 3, 1), 4),
            (case(256, 80, 3, 3), 4),
            (case(256, 48, 2, 1), 2),
            (case(256, 48, 4, 16), 2),
            (case(512, 16, 8, 5), 4),
            (case(128, 128, 5, 4), 1),
            (case(640, 112, 6, 2), 2),
            (case(96, 32, 7, 6), 4),
            (case(96, 48, 3, 4), 2),
        ];
        let mut worst = 0f64;
        for (c, warps) in cases {
            let run = run_mmv(&be, &mut rng, c, Warps::Explicit(warps), None);
            worst = worst.max(check_mmv(c, &run));
        }
        // The empty range is there: the last of the 4 ranges starts at or past the 6 tiles.
        let per = 6usize.div_ceil(4);
        assert!(
            per * 3 >= 6,
            "the shape no longer leaves an empty last range"
        );
        assert!(worst.is_finite());
        eprintln!("exl3_mmv: worst error as a share of its bound {worst:.3e}");
    }

    /// Both kernels with `dispatch_wide`'s split point lowered, so the grid takes the 2-D split and
    /// ends in padding workgroups, whose early return is the shaders' flat-index recovery: the same
    /// answers as the unsplit grid, and the split really taken.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_kernels_run_on_a_split_wide_grid() {
        let be = backend();
        let mut rng = Rng::new(0x2545_F491_4F6C_DD1D);
        // 15 tiles at 4 per workgroup is 4 workgroups, split at 3 into a 3 x 2 grid with 2 padding.
        let (in_f, out_f, bits) = (3 * TILE, 5 * TILE, 4);
        let trellis = random_trellis(&mut rng, 15, bits);
        let want = host_w_hat_transposed(&trellis, in_f, out_f, bits);
        let ((), wide, grids) = with_split(Some(3), || {
            let got = gpu_dequant(&be, &trellis, in_f, out_f, bits, 4);
            assert!(got == want, "{}", first_mismatch(&got, &want, in_f));
        });
        assert!(wide > 0, "the dequant grid was not split");
        assert!(
            grids
                .iter()
                .any(|(k, g)| *k == "exl3_dequant_t4" && *g == [3, 2, 1]),
            "{grids:?}"
        );
        // 5 strips on 1 warp over 3 ranges is 15 workgroups, split at 4 into 4 x 4 with 1 padding.
        let c = Mmv {
            in_f: 256,
            out_f: 80,
            bits: 3,
            splits: 3,
        };
        let run = run_mmv(&be, &mut rng, c, Warps::Explicit(1), Some(4));
        assert!(run.wide_splits > 0, "the GEMV grid was not split");
        assert!(
            run.grids
                .iter()
                .any(|(k, g)| *k == "exl3_mmv_w1" && *g == [4, 4, 1]),
            "{:?}",
            run.grids
        );
        check_mmv(c, &run);
    }

    /// The wrappers that read the tuning take the build each of their own parameters names, not the
    /// other's: with the two defaults different, the kernel recorded says which field was read. The
    /// GEMV runs at the default split count with its partials and reduce, end to end.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_default_wrappers_read_their_own_tuning() {
        let be = backend();
        let (tiles, warps) = (be.tuning().exl3_dequant_tiles, be.tuning().exl3_mmv_warps);
        assert_ne!(
            tiles, warps,
            "the two defaults are the same, so a swap is invisible"
        );
        let mut rng = Rng::new(0xC0FF_EE00_1234_5678);

        let (in_f, out_f, bits) = (3 * TILE, 5 * TILE, 3);
        let trellis = random_trellis(&mut rng, 15, bits);
        let want = host_w_hat_transposed(&trellis, in_f, out_f, bits);
        let t = up_words(&be, &trellis);
        let dst = nan_buffer(&be, in_f * out_f * 2);
        let ((), _, grids) = with_split(None, || {
            let rec = be.recorder().unwrap();
            rec.exl3_dequant(t.as_ref(), dst.as_ref(), in_f, out_f, bits)
                .unwrap();
            rec.finish().unwrap();
        });
        let want_grid = (
            format!("exl3_dequant_t{tiles}"),
            [15usize.div_ceil(tiles) as u32, 1, 1],
        );
        assert_eq!(grids.len(), 1, "{grids:?}");
        assert_eq!((grids[0].0.to_string(), grids[0].1), want_grid);
        let got: Vec<u16> = download_words(&be, dst.as_ref(), in_f * out_f / 2)
            .into_iter()
            .flat_map(|w| [w as u16, (w >> 16) as u16])
            .collect();
        assert!(got == want, "{}", first_mismatch(&got, &want, in_f));

        // 16 tiles of input: the default split count is `exl3_mmv.split_k`, clamped to them.
        let (in_f, out_f) = (256usize, 80usize);
        let splits = be.recorder().unwrap().exl3_mmv_splits(in_f);
        assert_eq!(splits, be.tuning().exl3_mmv_split_k.min(in_f / TILE));
        assert!(
            splits > 1,
            "the default does not split, so the reduce is not run"
        );
        let c = Mmv {
            in_f,
            out_f,
            bits: 5,
            splits,
        };
        let run = run_mmv(&be, &mut rng, c, Warps::Default, None);
        let strips = out_f / TILE;
        assert_eq!(
            (run.grids[0].0.to_string(), run.grids[0].1),
            (
                format!("exl3_mmv_w{warps}"),
                [(strips.div_ceil(warps) * splits) as u32, 1, 1]
            )
        );
        assert_eq!(run.grids[1].0, "splitk_reduce");
        check_mmv(c, &run);
    }

    /// The default k ranges follow `exl3_mmv.split_k` and never exceed the input's tiles.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_mmv_default_splits_follow_the_tuning() {
        let be = backend();
        let rec = be.recorder().unwrap();
        let cap = be.tuning().exl3_mmv_split_k;
        assert_eq!(
            rec.exl3_mmv_splits(TILE),
            1,
            "a one-tile input is one range"
        );
        assert_eq!(rec.exl3_mmv_splits(1 << 12), cap);
        assert_eq!(rec.exl3_mmv_splits(2 * TILE), cap.min(2));
        rec.finish().unwrap();
    }

    /// Geometry the kernels cannot decode, a non-BDA trellis buffer, and a buffer too small for
    /// what they read or write, are refused by name rather than dispatched.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_kernels_refuse_geometry_they_cannot_decode() {
        let be = backend();
        let big = be.alloc(1 << 16, BufferUsage::Activations).unwrap();
        let big_w = be.alloc(1 << 16, BufferUsage::Weights).unwrap();
        let rec = be.recorder().unwrap();
        let (b, bw) = (big.as_ref(), big_w.as_ref());
        // A non-BDA buffer (no BufferUsage::Weights) is refused as a trellis.
        assert!(rec.exl3_dequant_tiles(b, b, 32, 32, 3, 4).is_err());
        assert!(rec.exl3_mmv_warps(b, b, b, b, 32, 32, 3, 2, 2).is_err());
        assert!(rec.exl3_dequant_tiles(bw, b, 16, 16, 9, 4).is_err());
        assert!(rec.exl3_dequant_tiles(bw, b, 16, 24, 3, 4).is_err());
        assert!(rec.exl3_dequant_tiles(bw, b, 16, 16, 3, 3).is_err());
        assert!(rec.exl3_mmv_warps(bw, b, b, b, 16, 16, 3, 2, 2).is_err());
        assert!(rec.exl3_mmv_warps(bw, b, b, b, 16, 16, 3, 0, 2).is_err());
        assert!(rec.exl3_mmv_warps(bw, b, b, b, 16, 16, 3, 1, 3).is_err());
        // The same calls, shaped right, are accepted: the refusals above are the geometry's.
        rec.exl3_dequant_tiles(bw, b, 32, 32, 3, 4).unwrap();
        rec.exl3_mmv_warps(bw, b, b, b, 32, 32, 3, 2, 2).unwrap();

        // Each buffer one byte short of what its kernel needs, the others large enough. For a
        // 32 x 32 weight at 3 bits: 4 tiles of 24 words, 2 KiB of f16, 128 B of x, 128 B of y, and
        // 2 planes of 128 B of partials.
        let short = |bytes: usize| be.alloc(bytes - 1, BufferUsage::Activations).unwrap();
        let short_w = |bytes: usize| be.alloc(bytes - 1, BufferUsage::Weights).unwrap();
        let (trellis, dst, x, y, partials) = (
            short_w(384),
            short(2048),
            short(128),
            short(128),
            short(256),
        );
        assert!(
            rec.exl3_dequant_tiles(trellis.as_ref(), b, 32, 32, 3, 4)
                .is_err()
        );
        assert!(
            rec.exl3_dequant_tiles(bw, dst.as_ref(), 32, 32, 3, 4)
                .is_err()
        );
        assert!(
            rec.exl3_mmv_warps(trellis.as_ref(), b, b, b, 32, 32, 3, 2, 2)
                .is_err()
        );
        assert!(
            rec.exl3_mmv_warps(bw, x.as_ref(), b, b, 32, 32, 3, 2, 2)
                .is_err()
        );
        assert!(
            rec.exl3_mmv_warps(bw, b, b, y.as_ref(), 32, 32, 3, 2, 2)
                .is_err()
        );
        assert!(
            rec.exl3_mmv_warps(bw, b, partials.as_ref(), b, 32, 32, 3, 2, 2)
                .is_err()
        );
        // One range writes `y` directly and touches no partials, so a short one is no matter.
        rec.exl3_mmv_warps(bw, b, partials.as_ref(), b, 32, 32, 3, 1, 2)
            .unwrap();
        rec.finish().unwrap();
    }

    /// The f16 GEMM reads the dequantized scratch by address, which no binding names, so
    /// `read_by_address` is what orders them: a barrier between the write and the read, none for a
    /// second read, and one again before the scratch is written over (write after read).
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn the_dequant_scratch_is_ordered_by_its_declared_read() {
        let be = backend();
        let (in_f, out_f, bits) = (TILE, TILE, 2);
        let trellis = up_words(&be, &random_trellis(&mut Rng::new(7), 1, bits));
        let scratch = be
            .alloc(in_f * out_f * 2, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        let barriers = || *rec.barriers.borrow();
        rec.exl3_dequant(trellis.as_ref(), scratch.as_ref(), in_f, out_f, bits)
            .unwrap();
        let b0 = barriers();
        rec.read_by_address(scratch.as_ref());
        assert_eq!(
            barriers(),
            b0 + 1,
            "the read follows the dequantizer's write"
        );
        rec.read_by_address(scratch.as_ref());
        assert_eq!(barriers(), b0 + 1, "a second read needs no barrier");
        rec.exl3_dequant(trellis.as_ref(), scratch.as_ref(), in_f, out_f, bits)
            .unwrap();
        assert_eq!(
            barriers(),
            b0 + 2,
            "the next write follows the declared read"
        );
        rec.finish().unwrap();
    }

    /// `compile` provisions the `W_hat` scratch of a graph with a trellis linear past
    /// `EXL3_MROW_MAX` rows (so a failure to allocate it surfaces there), grows it for a bigger
    /// graph, and leaves a graph whose linears are within that, which dequantizes nothing,
    /// without one. `execute` only looks it up, so a lookup before any compile is an error and
    /// not an allocation.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn compile_provisions_the_dequant_scratch_and_execute_never_allocates_it() {
        use infr_core::{DType, Graph, Op, TensorDesc};
        let be = backend();
        let graph = |m: u32, out_f: u32| {
            let f32d = |n: u32| TensorDesc::new(vec![n as usize], DType::F32);
            let mut g = Graph::new();
            let (x, y) = (g.input(f32d(128 * m)), g.output(f32d(out_f * m)));
            let (xr, yr) = (g.internal(f32d(128 * m)), g.internal(f32d(out_f * m)));
            let (si, so) = (g.weight(f32d(128)), g.weight(f32d(out_f)));
            let w = g.weight(TensorDesc::new(vec![(128 * out_f) as usize], DType::Exl3));
            let had = |x, signs, dst, n, inverse| Op::Hadamard {
                x,
                signs,
                dst,
                rows: m,
                n,
                block: 128,
                inverse,
            };
            g.push(had(x, si, xr, 128, false));
            g.push(Op::Linear {
                x: xr,
                weight: w,
                dst: yr,
                m,
                in_f: 128,
                out_f,
                w_off: 0,
            });
            g.push(had(yr, so, y, out_f, true));
            g
        };
        let why = be
            .exl3_scratch(1)
            .err()
            .expect("a lookup before any compile")
            .to_string();
        assert!(why.contains("not provisioned"), "{why}");

        be.compile(&graph(1, 128)).unwrap();
        assert!(be.exl3_scratch(1).is_err(), "a single-row graph needs none");

        let max_mrow = EXL3_MROW_MAX as u32;
        be.compile(&graph(max_mrow / 2, 128)).unwrap();
        assert!(
            be.exl3_scratch(1).is_err(),
            "rows within EXL3_MROW_MAX use exl3_mmv_mrow and need no W_hat scratch"
        );

        be.compile(&graph(2 * max_mrow, 128)).unwrap();
        assert!(be.exl3_scratch(128 * 128 * 2).is_ok());
        assert!(
            be.exl3_scratch(128 * 256 * 2).is_err(),
            "a lookup does not grow it"
        );

        be.compile(&graph(2 * max_mrow, 256)).unwrap();
        assert!(be.exl3_scratch(128 * 256 * 2).is_ok(), "compile grew it");
    }

    /// Build the config for [`exl3_prefill_takes_the_fma_gemm_unless_coopmat_is_asked_for`]:
    /// pin `gemm.float_coopmat = true` across all three arms so device rows turning float coopmat
    /// off (RDNA3/RDNA4) neither block the explicit coopmat arm nor make `None` / `Some("false")`
    /// pass vacuously, leave `exl3.prefill_coopmat` at its default for `None`, and set it for
    /// `Some(v)`.
    fn exl3_prefill_coopmat_config(
        mut cfg: infr_core::config::Config,
        coopmat: Option<&str>,
    ) -> infr_core::config::Config {
        cfg.kernels.vulkan.tune.pin("gemm.float_coopmat", "true");
        if let Some(v) = coopmat {
            cfg.kernels
                .vulkan
                .tune
                .entries
                .push(infr_core::config::TuneEntry {
                    key: "exl3.prefill_coopmat".into(),
                    value: v.into(),
                    level: infr_core::config::TuneLevel::Cli,
                });
        }
        cfg
    }

    /// [`exl3_prefill_coopmat_config`] pins `gemm.float_coopmat = true` across all three arms and
    /// resolves `exl3.prefill_coopmat` as expected on RDNA3/RDNA4 fixtures whose device rows turn
    /// `gemm.float_coopmat` off.
    #[test]
    fn exl3_prefill_coopmat_config_pins_float_coopmat_on_rdna_fixtures() {
        for id in ["rx7900xtx-radv", "rx9060xt-radv", "rx9060xt-amdwin"] {
            let facts = crate::tuning::tests::fixture(id);
            let resolve = |coopmat| {
                let cfg =
                    exl3_prefill_coopmat_config(infr_core::config::Config::default(), coopmat);
                crate::tuning::resolve::resolve(&facts, &cfg)
                    .expect("resolves")
                    .tuning
            };
            let def = resolve(None);
            assert!(!def.exl3_prefill_coopmat, "{id}: default must be off");
            assert!(
                def.gemm_float_coopmat,
                "{id}: default arm must pin gemm.float_coopmat = true"
            );
            let off = resolve(Some("false"));
            assert!(
                !off.exl3_prefill_coopmat,
                "{id}: explicit false must be off"
            );
            assert!(
                off.gemm_float_coopmat,
                "{id}: explicit false arm must pin gemm.float_coopmat = true"
            );
            let on = resolve(Some("true"));
            assert!(on.exl3_prefill_coopmat, "{id}: explicit true must be on");
            assert!(
                on.gemm_float_coopmat,
                "{id}: explicit true arm must pin gemm.float_coopmat = true"
            );
        }
    }

    /// The native EXL3 prefill linear takes the f32-activation fma GEMM by default, even on a
    /// device with f16 cooperative matrices, and the coopmat GEMM (`native_gemm_f16`, or its
    /// split-K build, or their `_fa` twins) only with `exl3.prefill_coopmat` on. The route is
    /// asserted by the GEMM kernels each run's backend built (a fresh backend per run, so only that
    /// run's linear built one). Without f16 coopmat the default and `false` runs are still
    /// asserted; only the `true` arm is skipped.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_prefill_takes_the_fma_gemm_unless_coopmat_is_asked_for() {
        use infr_core::{DType, Graph, Op, TensorDesc};
        const ROWS: u32 = 64;
        // Within the multi-row range the linear would take the trellis GEMV and no GEMM.
        const _: () = assert!(ROWS as usize > EXL3_MROW_MAX);
        let (m, in_f, out_f, bits) = (ROWS, 128u32, 128u32, 3usize);
        let graph = || {
            let f32d = |n: u32| TensorDesc::new(vec![n as usize], DType::F32);
            let mut g = Graph::new();
            let (x, y) = (g.input(f32d(in_f * m)), g.output(f32d(out_f * m)));
            let (xr, yr) = (g.internal(f32d(in_f * m)), g.internal(f32d(out_f * m)));
            let (si, so) = (g.weight(f32d(in_f)), g.weight(f32d(out_f)));
            let w = g.weight(TensorDesc::new(vec![(in_f * out_f) as usize], DType::Exl3));
            let had = |x, signs, dst, n, inverse| Op::Hadamard {
                x,
                signs,
                dst,
                rows: m,
                n,
                block: 128,
                inverse,
            };
            g.push(had(x, si, xr, in_f, false));
            g.push(Op::Linear {
                x: xr,
                weight: w,
                dst: yr,
                m,
                in_f,
                out_f,
                w_off: 0,
            });
            g.push(had(yr, so, y, out_f, true));
            (g, [x, si, w, so], y)
        };
        let trellis = random_trellis(&mut Rng::new(11), (in_f * out_f) as usize / 256, bits);
        let run = |coopmat: Option<&str>| {
            let cfg = exl3_prefill_coopmat_config(crate::test_config(), coopmat);
            let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
            let (g, [x, si, w, so], y) = graph();
            let f32s = |n: u32, v: f32| infr_testkit::f32_bytes(&vec![v; n as usize]);
            let bound = [
                (x, f32s(in_f * m, 1.0)),
                (si, f32s(in_f, 1.0)),
                (w, words_to_bytes(&trellis)),
                (so, f32s(out_f, 1.0)),
            ];
            infr_testkit::run_graph(&be, &g, &bound, y, (out_f * m) as usize);
            (
                be.capabilities().f16_coopmat(),
                be.built_kernel_names()
                    .iter()
                    .map(|k| k.to_string())
                    .collect::<Vec<_>>(),
            )
        };
        let gemms = |kernels: &[String]| -> Vec<String> {
            kernels
                .iter()
                .filter(|k| k.starts_with("native_gemm"))
                .cloned()
                .collect()
        };
        let (coopmat, default) = run(None);
        let (_, off) = run(Some("false"));
        assert_eq!(gemms(&default), ["native_gemm_fma_f16"], "{default:?}");
        assert_eq!(gemms(&off), ["native_gemm_fma_f16"], "{off:?}");
        if !coopmat {
            infr_testkit::note_skip(&"the `true` arm: this device has no f16 cooperative matrices");
            return;
        }
        let (_, on) = run(Some("true"));
        let on = gemms(&on);
        assert!(
            on.len() == 1
                && matches!(
                    on[0].as_str(),
                    "native_gemm_f16"
                        | "native_gemm_f16_fa"
                        | "native_gemm_warp_f16_sk"
                        | "native_gemm_warp_f16_sk_fa"
                ),
            "{on:?}"
        );
    }

    /// `values` as an uploaded f32 buffer.
    fn up_f32(be: &VulkanBackend, values: &[f32]) -> Box<dyn Buffer> {
        let b = be.alloc(values.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(values)).unwrap();
        b
    }

    /// The decode projection `x · W` of a random trellis, both ways on this device: the four
    /// dispatches of the graph ops (`Hadamard`, `exl3_mmv` with its `splitk_reduce`, `Hadamard`)
    /// and the two of `exl3_mmv_rotated`. Returns the two outputs' bits and the kernels each ran.
    fn rotated_both_ways(
        be: &VulkanBackend,
        rng: &mut Rng,
        c: Mmv,
        warps: usize,
    ) -> (Vec<u32>, Vec<u32>, Vec<&'static str>, Vec<&'static str>) {
        let Mmv {
            in_f,
            out_f,
            bits,
            splits,
        } = c;
        let trellis = up_words(
            be,
            &random_trellis(rng, (in_f / TILE) * (out_f / TILE), bits),
        );
        let x = up_f32(be, &(0..in_f).map(|_| rng.unit()).collect::<Vec<_>>());
        // Random signs, not only +-1: a dropped or doubled multiply changes the bits either way.
        let suh = up_f32(be, &(0..in_f).map(|_| rng.unit()).collect::<Vec<_>>());
        let svh = up_f32(
            be,
            &(0..out_f).map(|_| rng.unit() / 128.0).collect::<Vec<_>>(),
        );
        let (xr, yr) = (nan_buffer(be, in_f * 4), nan_buffer(be, out_f * 4));
        let (partials, dst) = (
            nan_buffer(be, splits * out_f * 4),
            nan_buffer(be, out_f * 4),
        );
        let names = |g: &TestGrids| g.iter().map(|(n, _)| *n).collect::<Vec<_>>();

        let ((), _, unfused) = with_split(None, || {
            let rec = be.recorder().unwrap();
            rec.hadamard(
                x.as_ref(),
                suh.as_ref(),
                xr.as_ref(),
                1,
                in_f,
                128,
                false,
                None,
            )
            .unwrap();
            let (t, p, y) = (trellis.as_ref(), partials.as_ref(), yr.as_ref());
            rec.exl3_mmv_warps(t, xr.as_ref(), p, y, in_f, out_f, bits, splits, warps)
                .unwrap();
            rec.hadamard(y, svh.as_ref(), dst.as_ref(), 1, out_f, 128, true, None)
                .unwrap();
            rec.finish().unwrap();
        });
        let want = download_words(be, dst.as_ref(), out_f);

        // A fresh output, so a kernel that wrote nothing shows as NaN rather than the old result.
        let fused_dst = nan_buffer(be, out_f * 4);
        let fused_partials = nan_buffer(be, splits * out_f * 4);
        let ((), _, fused) = with_split(None, || {
            let rec = be.recorder().unwrap();
            rec.exl3_mmv_rotated_warps(
                trellis.as_ref(),
                x.as_ref(),
                suh.as_ref(),
                fused_partials.as_ref(),
                svh.as_ref(),
                fused_dst.as_ref(),
                in_f,
                out_f,
                bits,
                splits,
                warps,
            )
            .unwrap();
            rec.finish().unwrap();
        });
        let got = download_words(be, fused_dst.as_ref(), out_f);
        (got, want, names(&fused), names(&unfused))
    }

    /// The fused decode projection is the four unfused dispatches bit for bit, at one k range and
    /// several, over ranges that are and are not whole 128-blocks, at the real shapes of
    /// Qwen3-0.6B (hidden 1024, ffn 3072), on every GEMV build; and it takes the fused kernels.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn the_rotated_gemv_is_the_four_dispatches_bit_for_bit() {
        let be = backend();
        let mut rng = Rng::new(0x5EED_0123_4567_89AB);
        let shapes = [
            // One block each side, one range and a range per tile.
            (128, 128, 3, 1),
            (128, 128, 3, 8),
            // Ranges of 3, 5 and 7 tiles: none a whole block, the last one short.
            (256, 128, 4, 7),
            (384, 256, 2, 5),
            (384, 256, 5, 3),
            // Qwen3-0.6B's shapes: q/k/v/gate/up read the hidden size, o and down write it.
            (1024, 1024, 3, 1),
            (1024, 1024, 3, 4),
            (1024, 3072, 3, 4),
            (3072, 1024, 3, 4),
            (3072, 1024, 3, 1),
            // More ranges than whole blocks, so a block is split between ranges.
            (1024, 1024, 3, 64),
        ];
        for (in_f, out_f, bits, splits) in shapes {
            let c = Mmv {
                in_f,
                out_f,
                bits,
                splits,
            };
            for warps in [1, 2, 4] {
                let (got, want, fused, unfused) = rotated_both_ways(&be, &mut rng, c, warps);
                let at = format!("[{in_f}, {out_f}] {bits} bits, {splits} ranges, {warps} warps");
                assert_eq!(
                    fused,
                    [format!("exl3_mmv_had_w{warps}").as_str(), "exl3_reduce_had"],
                    "{at}"
                );
                let reduce = if splits > 1 {
                    vec!["splitk_reduce"]
                } else {
                    vec![]
                };
                let mut four = vec![
                    "hadamard_s128",
                    ["exl3_mmv_w1", "exl3_mmv_w2", "exl3_mmv_w4"][warps.trailing_zeros() as usize],
                ];
                four.extend(reduce);
                four.push("hadamard_s128");
                assert_eq!(unfused, four, "{at}");
                let bad = got.iter().zip(&want).position(|(g, w)| g != w);
                assert!(
                    bad.is_none(),
                    "{at}: first differing output {:?}: fused {:#010x}, unfused {:#010x}",
                    bad,
                    bad.map_or(0, |i| got[i]),
                    bad.map_or(0, |i| want[i])
                );
            }
        }
    }

    /// How `rotated_graph` differs from the plain one-row projection the adapter fuses.
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Shape {
        /// `Hadamard`, trellis `Linear`, `Hadamard`, one row: fused.
        Plain,
        /// An op after the projection reads the rotated input `x_hat`.
        XHatRead,
        /// An op after the projection reads the rotated output `y_hat`.
        YHatRead,
        /// `x_hat` is a graph input, not an internal tensor.
        XHatInput,
        /// `y_hat` is a graph input, not an internal tensor.
        YHatInput,
        /// A later op writes `x_hat` again and another reads that new value: still fused.
        XHatRewritten,
        /// The same for `y_hat`.
        YHatRewritten,
        /// Both, together: still fused.
        BothRewritten,
        /// The forward rotation reads the Linear's own output tensor.
        InputIsYHat,
        /// Two rows.
        TwoRows,
        /// A 256-wide rotation block.
        Block256,
    }

    /// The tensors of a `rotated_graph` the test binds: `x`, `suh`, the trellis, `svh`, and
    /// `x_hat` and `y_hat` where they are graph inputs.
    struct RotatedIds {
        x: infr_core::TensorId,
        suh: infr_core::TensorId,
        trellis: infr_core::TensorId,
        svh: infr_core::TensorId,
        x_hat: Option<infr_core::TensorId>,
        y_hat: Option<infr_core::TensorId>,
    }

    /// A projection graph of `shape`: `Hadamard`, trellis `Linear`, `Hadamard`. Returns it, its
    /// bound tensors and its output.
    fn rotated_graph(
        in_f: u32,
        out_f: u32,
        shape: Shape,
    ) -> (infr_core::Graph, RotatedIds, infr_core::TensorId) {
        use infr_core::{DType, Graph, Op, TensorDesc};
        let rows = if shape == Shape::TwoRows { 2 } else { 1 };
        let block = if shape == Shape::Block256 { 256 } else { 128 };
        let f32d = |n: u32| TensorDesc::new(vec![n as usize], DType::F32);
        let mut g = Graph::new();
        let (x, y) = (g.input(f32d(rows * in_f)), g.output(f32d(rows * out_f)));
        let xr = if shape == Shape::XHatInput {
            g.input(f32d(rows * in_f))
        } else {
            g.internal(f32d(rows * in_f))
        };
        let yr = if shape == Shape::YHatInput {
            g.input(f32d(rows * out_f))
        } else {
            g.internal(f32d(rows * out_f))
        };
        let (si, so) = (g.weight(f32d(in_f)), g.weight(f32d(out_f)));
        let w = g.weight(TensorDesc::new(vec![(in_f * out_f) as usize], DType::Exl3));
        let had = |x, signs, dst, n, inverse| Op::Hadamard {
            x,
            signs,
            dst,
            rows,
            n,
            block,
            inverse,
        };
        let fwd_src = if shape == Shape::InputIsYHat { yr } else { x };
        g.push(had(fwd_src, si, xr, in_f, false));
        g.push(Op::Linear {
            x: xr,
            weight: w,
            dst: yr,
            m: rows,
            in_f,
            out_f,
            w_off: 0,
        });
        g.push(had(yr, so, y, out_f, true));
        let reads = match shape {
            Shape::XHatRead => Some((xr, in_f)),
            Shape::YHatRead => Some((yr, out_f)),
            _ => None,
        };
        if let Some((t, n)) = reads {
            let spy = g.internal(f32d(n));
            g.push(Op::Scale {
                x: t,
                dst: spy,
                s: 1.0,
                n,
            });
        }
        // A rewrite: another tensor's value lands in the rotated one, and the next op reads it.
        let rewrites = [
            (Shape::XHatRewritten, x, xr, in_f),
            (Shape::YHatRewritten, y, yr, out_f),
        ];
        for (when, src, t, n) in rewrites {
            if shape == when || shape == Shape::BothRewritten {
                let spy = g.internal(f32d(n));
                g.push(Op::Scale {
                    x: src,
                    dst: t,
                    s: 1.0,
                    n,
                });
                g.push(Op::Scale {
                    x: t,
                    dst: spy,
                    s: 1.0,
                    n,
                });
            }
        }
        let x_hat = (shape == Shape::XHatInput).then_some(xr);
        let y_hat = (shape == Shape::YHatInput).then_some(yr);
        let ids = RotatedIds {
            x,
            suh: si,
            trellis: w,
            svh: so,
            x_hat,
            y_hat,
        };
        (g, ids, y)
    }

    /// Through the adapter, with `exl3_mmv.fuse_had=true`: a one-row projection graph runs the
    /// fused kernels and no `hadamard`, and every change to the graph that `fold_of` refuses (a
    /// later read of `x_hat` or of `y_hat`, either not internal, the forward input being the
    /// Linear's output, two rows, a block that is not 128) takes the four-dispatch kernels
    /// instead, with the same bits wherever the graph computes the same product.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn the_adapter_fuses_a_decode_projection_unless_fold_of_refuses_it() {
        let mut rng = Rng::new(0xFACE_FEED_0BAD_CAFE);
        for (in_f, out_f) in [(1024u32, 1024u32), (1024, 3072), (3072, 1024)] {
            let trellis =
                words_to_bytes(&random_trellis(&mut rng, (in_f * out_f) as usize / 256, 3));
            let f32s = |rng: &mut Rng, n: u32, scale: f32| {
                infr_testkit::f32_bytes(&(0..n).map(|_| rng.unit() * scale).collect::<Vec<_>>())
            };
            let x = f32s(&mut rng, 2 * in_f, 1.0);
            let suh = f32s(&mut rng, in_f, 1.0);
            let svh = f32s(&mut rng, out_f, 1.0 / 128.0);
            let run = |shape: Shape| {
                let mut cfg = crate::test_config();
                cfg.kernels
                    .vulkan
                    .tune
                    .entries
                    .push(infr_core::config::TuneEntry {
                        key: "exl3_mmv.fuse_had".into(),
                        value: "true".into(),
                        level: infr_core::config::TuneLevel::Cli,
                    });
                if shape == Shape::InputIsYHat {
                    // `ssa_split_internals` (active when `memory.act_arena` is on) splits a reused
                    // `Internal` tensor into a fresh ID before `fold_of` runs; disable it here so
                    // `x == y_hat` stays aliased and exercises `fold_of`'s aliasing guard.
                    cfg.kernels.vulkan.tune.pin("memory.act_arena", "false");
                }
                let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
                let (g, ids, y) = rotated_graph(in_f, out_f, shape);
                let rows = if shape == Shape::TwoRows { 2 } else { 1 };
                let mut bound = vec![
                    (ids.x, x[..(rows * in_f * 4) as usize].to_vec()),
                    (ids.suh, suh.clone()),
                    (ids.trellis, trellis.clone()),
                    (ids.svh, svh.clone()),
                ];
                bound.extend(ids.x_hat.map(|t| (t, vec![0u8; (in_f * 4) as usize])));
                bound.extend(ids.y_hat.map(|t| (t, vec![0u8; (out_f * 4) as usize])));
                let out = infr_testkit::run_graph(&be, &g, &bound, y, (rows * out_f) as usize);
                let kernels: Vec<String> = be
                    .built_kernel_names()
                    .iter()
                    .map(|k| k.to_string())
                    .collect();
                (out, kernels)
            };
            let has = |ks: &[String], stem: &str| ks.iter().any(|k| k.starts_with(stem));
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            let (fused, kernels) = run(Shape::Plain);
            assert!(has(&kernels, "exl3_mmv_had_w"), "{kernels:?}");
            assert!(has(&kernels, "exl3_reduce_had"), "{kernels:?}");
            assert!(!has(&kernels, "hadamard"), "{kernels:?}");
            // Written again before anything reads it: the scan stops at the write, so these fuse.
            for shape in [
                Shape::XHatRewritten,
                Shape::YHatRewritten,
                Shape::BothRewritten,
            ] {
                let (out, kernels) = run(shape);
                let at = format!("[{in_f}, {out_f}] {shape:?}: {kernels:?}");
                assert!(has(&kernels, "exl3_mmv_had_w"), "{at}");
                assert!(has(&kernels, "exl3_reduce_had"), "{at}");
                assert!(!has(&kernels, "hadamard"), "{at}");
                assert!(
                    bits(&out) == bits(&fused),
                    "{at}: differs from the plain graph"
                );
            }
            for shape in [
                Shape::XHatRead,
                Shape::YHatRead,
                Shape::XHatInput,
                Shape::YHatInput,
                Shape::InputIsYHat,
                Shape::TwoRows,
                Shape::Block256,
            ] {
                // The forward rotation reads the Linear's output, so the two widths are one.
                if shape == Shape::InputIsYHat && in_f != out_f {
                    continue;
                }
                let (out, kernels) = run(shape);
                let at = format!("[{in_f}, {out_f}] {shape:?}: {kernels:?}");
                assert!(!has(&kernels, "exl3_mmv_had_w"), "{at}");
                assert!(!has(&kernels, "exl3_reduce_had"), "{at}");
                assert!(has(&kernels, "hadamard"), "{at}");
                let route = if shape == Shape::TwoRows {
                    "exl3_mmv_mrow_w"
                } else {
                    "exl3_mmv_w"
                };
                assert!(has(&kernels, route), "{at}");
                if matches!(
                    shape,
                    Shape::XHatRead | Shape::YHatRead | Shape::XHatInput | Shape::YHatInput
                ) {
                    assert!(
                        bits(&out) == bits(&fused),
                        "{at}: differs from the fused graph"
                    );
                }
            }
        }
    }

    /// Through the adapter, `exl3_mmv.fuse_had` switches a plain one-row EXL3 projection between
    /// the two-dispatch fused path (`exl3_mmv_had_w*`, `exl3_reduce_had`) and the unfused path
    /// (`hadamard_s128`, `exl3_mmv_w*`, optional `splitk_reduce`, `hadamard_s128`), and both
    /// routes produce bit-identical output on the same input.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_mmv_fuse_had_routes_and_matches_bit_for_bit() {
        let mut rng = Rng::new(0xD00D_F00D_1234_5678);
        let (in_f, out_f) = (1024u32, 1024u32);
        let trellis = words_to_bytes(&random_trellis(&mut rng, (in_f * out_f) as usize / 256, 3));
        let f32s = |rng: &mut Rng, n: u32, scale: f32| {
            infr_testkit::f32_bytes(&(0..n).map(|_| rng.unit() * scale).collect::<Vec<_>>())
        };
        let x = f32s(&mut rng, in_f, 1.0);
        let suh = f32s(&mut rng, in_f, 1.0);
        let svh = f32s(&mut rng, out_f, 1.0 / 128.0);
        let run = |fuse_had: bool, split_k: usize| {
            let mut cfg = crate::test_config();
            cfg.kernels
                .vulkan
                .tune
                .entries
                .push(infr_core::config::TuneEntry {
                    key: "exl3_mmv.fuse_had".into(),
                    value: fuse_had.to_string(),
                    level: infr_core::config::TuneLevel::Cli,
                });
            cfg.kernels
                .vulkan
                .tune
                .entries
                .push(infr_core::config::TuneEntry {
                    key: "exl3_mmv.split_k".into(),
                    value: split_k.to_string(),
                    level: infr_core::config::TuneLevel::Cli,
                });
            let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
            let warps = be.tuning().exl3_mmv_warps;
            let (g, ids, y) = rotated_graph(in_f, out_f, Shape::Plain);
            let bound = [
                (ids.x, x.clone()),
                (ids.suh, suh.clone()),
                (ids.trellis, trellis.clone()),
                (ids.svh, svh.clone()),
            ];
            let (out, grids) =
                capture_test_grids(|| infr_testkit::run_graph(&be, &g, &bound, y, out_f as usize));
            let names: Vec<&'static str> = grids.iter().map(|(n, _)| *n).collect();
            (out, names, warps)
        };
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for split_k in [1usize, 4] {
            let (fused, fused_names, warps) = run(true, split_k);
            let (unfused, unfused_names, unfused_warps) = run(false, split_k);
            assert_eq!(warps, unfused_warps);
            let had_mmv = format!("exl3_mmv_had_w{warps}");
            let plain_mmv = format!("exl3_mmv_w{warps}");
            assert_eq!(
                fused_names,
                vec![had_mmv.as_str(), "exl3_reduce_had"],
                "split_k={split_k}: fused dispatches"
            );
            let mut want_unfused = vec!["hadamard_s128", plain_mmv.as_str()];
            if split_k > 1 {
                want_unfused.push("splitk_reduce");
            }
            want_unfused.push("hadamard_s128");
            assert_eq!(
                unfused_names, want_unfused,
                "split_k={split_k}: unfused dispatches"
            );
            assert_eq!(
                bits(&fused),
                bits(&unfused),
                "split_k={split_k}: fused vs unfused output bits"
            );
        }
    }

    /// `exl3_mmv_res` (`-DUSE_RES`, `splits == 1`) matches separate `exl3_mmv` + `add` bit for
    /// bit across all workgroup widths (`warps` 1, 2, 4), including in-place (`dst == res`) and
    /// outputs that are not a multiple of `warps` strips.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_mmv_res_matches_mmv_plus_add_bit_for_bit() {
        let be = backend();
        let mut rng = Rng::new(0xA11C_E001_5EED_BEEF);
        let shapes = [(128, 80, 3), (256, 48, 4), (512, 128, 2), (1024, 1024, 3)];
        for (in_f, out_f, bits) in shapes {
            let trellis = up_words(
                &be,
                &random_trellis(&mut rng, (in_f / TILE) * (out_f / TILE), bits),
            );
            let x = up_f32(&be, &(0..in_f).map(|_| rng.unit()).collect::<Vec<_>>());
            let res_vals: Vec<f32> = (0..out_f).map(|_| rng.unit()).collect();
            let res = up_f32(&be, &res_vals);
            for warps in [1, 2, 4] {
                let y_sep = nan_buffer(&be, out_f * 4);
                let out_sep = nan_buffer(&be, out_f * 4);
                let rec = be.recorder().unwrap();
                rec.exl3_mmv_warps(
                    trellis.as_ref(),
                    x.as_ref(),
                    y_sep.as_ref(),
                    y_sep.as_ref(),
                    in_f,
                    out_f,
                    bits,
                    1,
                    warps,
                )
                .unwrap();
                rec.add(y_sep.as_ref(), res.as_ref(), out_sep.as_ref(), out_f);
                rec.finish().unwrap();
                let want = download_words(&be, out_sep.as_ref(), out_f);

                // Out-of-place fused residual.
                let out_fused = nan_buffer(&be, out_f * 4);
                let ((), _, grids) = with_split(None, || {
                    let rec = be.recorder().unwrap();
                    rec.exl3_mmv_res_warps(
                        trellis.as_ref(),
                        x.as_ref(),
                        res.as_ref(),
                        out_fused.as_ref(),
                        in_f,
                        out_f,
                        bits,
                        warps,
                    )
                    .unwrap();
                    rec.finish().unwrap();
                });
                let names: Vec<&'static str> = grids.iter().map(|(n, _)| *n).collect();
                assert_eq!(names, [format!("exl3_mmv_w{warps}_res").as_str()]);
                let got = download_words(&be, out_fused.as_ref(), out_f);
                assert_eq!(
                    got, want,
                    "[{in_f}, {out_f}] {bits}b warps={warps} out-of-place"
                );

                // In-place fused residual (`y == res`).
                let inplace = up_f32(&be, &res_vals);
                let rec = be.recorder().unwrap();
                rec.exl3_mmv_res_warps(
                    trellis.as_ref(),
                    x.as_ref(),
                    inplace.as_ref(),
                    inplace.as_ref(),
                    in_f,
                    out_f,
                    bits,
                    warps,
                )
                .unwrap();
                rec.finish().unwrap();
                let got_inplace = download_words(&be, inplace.as_ref(), out_f);
                assert_eq!(
                    got_inplace, want,
                    "[{in_f}, {out_f}] {bits}b warps={warps} in-place"
                );
            }
        }
    }

    /// `exl3_mmv_rotated_res` (`exl3_mmv_had_w*` + `exl3_reduce_had_res`) matches separate
    /// `exl3_mmv_rotated` + `add` bit for bit across `splits == 1` and `splits > 1`, all `warps`,
    /// and in-place `dst == res`.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_mmv_rotated_res_matches_rotated_plus_add_bit_for_bit() {
        let be = backend();
        let mut rng = Rng::new(0xB0B0_2026_1234_ABCD);
        let shapes = [
            (128, 128, 3, 1),
            (256, 128, 4, 3),
            (1024, 1024, 3, 4),
            (3072, 1024, 3, 4),
        ];
        for (in_f, out_f, bits, splits) in shapes {
            let trellis = up_words(
                &be,
                &random_trellis(&mut rng, (in_f / TILE) * (out_f / TILE), bits),
            );
            let x = up_f32(&be, &(0..in_f).map(|_| rng.unit()).collect::<Vec<_>>());
            let suh = up_f32(&be, &(0..in_f).map(|_| rng.unit()).collect::<Vec<_>>());
            let svh = up_f32(
                &be,
                &(0..out_f).map(|_| rng.unit() / 128.0).collect::<Vec<_>>(),
            );
            let res_vals: Vec<f32> = (0..out_f).map(|_| rng.unit()).collect();
            let res = up_f32(&be, &res_vals);
            for warps in [1, 2, 4] {
                let p_sep = nan_buffer(&be, splits * out_f * 4);
                let y_sep = nan_buffer(&be, out_f * 4);
                let out_sep = nan_buffer(&be, out_f * 4);
                let rec = be.recorder().unwrap();
                rec.exl3_mmv_rotated_warps(
                    trellis.as_ref(),
                    x.as_ref(),
                    suh.as_ref(),
                    p_sep.as_ref(),
                    svh.as_ref(),
                    y_sep.as_ref(),
                    in_f,
                    out_f,
                    bits,
                    splits,
                    warps,
                )
                .unwrap();
                rec.add(y_sep.as_ref(), res.as_ref(), out_sep.as_ref(), out_f);
                rec.finish().unwrap();
                let want = download_words(&be, out_sep.as_ref(), out_f);

                // Out-of-place fused residual.
                let p_fused = nan_buffer(&be, splits * out_f * 4);
                let out_fused = nan_buffer(&be, out_f * 4);
                let ((), _, grids) = with_split(None, || {
                    let rec = be.recorder().unwrap();
                    rec.exl3_mmv_rotated_res_warps(
                        trellis.as_ref(),
                        x.as_ref(),
                        suh.as_ref(),
                        p_fused.as_ref(),
                        svh.as_ref(),
                        res.as_ref(),
                        out_fused.as_ref(),
                        in_f,
                        out_f,
                        bits,
                        splits,
                        warps,
                    )
                    .unwrap();
                    rec.finish().unwrap();
                });
                let names: Vec<&'static str> = grids.iter().map(|(n, _)| *n).collect();
                assert_eq!(
                    names,
                    [
                        format!("exl3_mmv_had_w{warps}").as_str(),
                        "exl3_reduce_had_res"
                    ]
                );
                let got = download_words(&be, out_fused.as_ref(), out_f);
                assert_eq!(
                    got, want,
                    "[{in_f}, {out_f}] {bits}b splits={splits} warps={warps} out-of-place"
                );

                // In-place fused residual (`dst == res`).
                let p_in = nan_buffer(&be, splits * out_f * 4);
                let inplace = up_f32(&be, &res_vals);
                let rec = be.recorder().unwrap();
                rec.exl3_mmv_rotated_res_warps(
                    trellis.as_ref(),
                    x.as_ref(),
                    suh.as_ref(),
                    p_in.as_ref(),
                    svh.as_ref(),
                    inplace.as_ref(),
                    inplace.as_ref(),
                    in_f,
                    out_f,
                    bits,
                    splits,
                    warps,
                )
                .unwrap();
                rec.finish().unwrap();
                let got_in = download_words(&be, inplace.as_ref(), out_f);
                assert_eq!(
                    got_in, want,
                    "[{in_f}, {out_f}] {bits}b splits={splits} warps={warps} in-place"
                );
            }
        }
    }

    /// Through the adapter, a decode EXL3 projection followed by a residual `Op::Add` fuses into
    /// `[exl3_mmv_had_w*, exl3_reduce_had_res]` (zero `add` dispatch) when both `exl3_mmv.fuse_had`
    /// and `fuse_add` are enabled, and matches `fuse_add=false` bit for bit.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn the_adapter_fuses_trailing_residual_add_into_exl3_reduce_had_res() {
        use infr_core::{DType, Graph, Op, TensorDesc};
        let mut rng = Rng::new(0xC0DE_4242_CAFE_BABE);
        let (in_f, out_f) = (1024u32, 1024u32);
        let trellis = words_to_bytes(&random_trellis(&mut rng, (in_f * out_f) as usize / 256, 3));
        let f32s = |rng: &mut Rng, n: u32, scale: f32| {
            infr_testkit::f32_bytes(&(0..n).map(|_| rng.unit() * scale).collect::<Vec<_>>())
        };
        let x = f32s(&mut rng, in_f, 1.0);
        let suh = f32s(&mut rng, in_f, 1.0);
        let svh = f32s(&mut rng, out_f, 1.0 / 128.0);
        let res = f32s(&mut rng, out_f, 1.0);
        let run = |fuse_add: bool| {
            let mut cfg = crate::test_config();
            cfg.kernels.vulkan.fuse_add = fuse_add;
            cfg.kernels
                .vulkan
                .tune
                .entries
                .push(infr_core::config::TuneEntry {
                    key: "exl3_mmv.fuse_had".into(),
                    value: "true".into(),
                    level: infr_core::config::TuneLevel::Cli,
                });
            let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
            let warps = be.tuning().exl3_mmv_warps;
            let f32d = |n: u32| TensorDesc::new(vec![n as usize], DType::F32);
            let mut g = Graph::new();
            let (tx, tres, tout) = (
                g.input(f32d(in_f)),
                g.input(f32d(out_f)),
                g.output(f32d(out_f)),
            );
            let (xr, yr, y) = (
                g.internal(f32d(in_f)),
                g.internal(f32d(out_f)),
                g.internal(f32d(out_f)),
            );
            let (tsi, tso) = (g.weight(f32d(in_f)), g.weight(f32d(out_f)));
            let tw = g.weight(TensorDesc::new(vec![(in_f * out_f) as usize], DType::Exl3));
            g.push(Op::Hadamard {
                x: tx,
                signs: tsi,
                dst: xr,
                rows: 1,
                n: in_f,
                block: 128,
                inverse: false,
            });
            g.push(Op::Linear {
                x: xr,
                weight: tw,
                dst: yr,
                m: 1,
                in_f,
                out_f,
                w_off: 0,
            });
            g.push(Op::Hadamard {
                x: yr,
                signs: tso,
                dst: y,
                rows: 1,
                n: out_f,
                block: 128,
                inverse: true,
            });
            g.push(Op::Add {
                a: tres,
                b: y,
                dst: tout,
                n: out_f,
            });
            let bound = [
                (tx, x.clone()),
                (tres, res.clone()),
                (tsi, suh.clone()),
                (tw, trellis.clone()),
                (tso, svh.clone()),
            ];
            let (out, grids) = capture_test_grids(|| {
                infr_testkit::run_graph(&be, &g, &bound, tout, out_f as usize)
            });
            let names: Vec<&'static str> = grids.iter().map(|(n, _)| *n).collect();
            (out, names, warps)
        };
        let (fused, fused_names, warps) = run(true);
        let (unfused, unfused_names, _) = run(false);
        let had_mmv = format!("exl3_mmv_had_w{warps}");
        assert_eq!(fused_names, [had_mmv.as_str(), "exl3_reduce_had_res"]);
        assert_eq!(unfused_names, [had_mmv.as_str(), "exl3_reduce_had", "add"]);
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&fused), bits(&unfused));
    }

    /// Through the adapter, a decode projection, its residual `Add` and the `RmsNorm` after it: the
    /// add runs once, with the norm and not in the projection as well, and `exl3_mmv.fuse_had` changes
    /// no bit of the sum or of the norm. The projection stays two dispatches, planes first: its
    /// `dst` may lie on the `x` that the first one reads.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn a_folded_projection_leaves_the_add_before_a_norm_to_add_rmsnorm() {
        use infr_core::{DType, Graph, Op, TensorDesc};
        let mut rng = Rng::new(0xADD0_4242_CAFE_0002);
        let n = 1024u32;
        let trellis = words_to_bytes(&random_trellis(&mut rng, (n * n) as usize / 256, 3));
        let mut f32s = |scale: f32| {
            infr_testkit::f32_bytes(&(0..n).map(|_| rng.unit() * scale).collect::<Vec<_>>())
        };
        let (x, suh, svh) = (f32s(1.0), f32s(1.0), f32s(1.0 / 128.0));
        let (seed, weight) = (f32s(1.0), f32s(1.0));
        let run = |fuse_had: bool, want_norm: bool| {
            let mut cfg = crate::test_config();
            let tune = &mut cfg.kernels.vulkan.tune;
            tune.pin("exl3_mmv.fuse_had", &fuse_had.to_string());
            let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
            let warps = be.tuning().exl3_mmv_warps;
            let row = || TensorDesc::new(vec![n as usize], DType::F32);
            let mut g = Graph::new();
            let (tx, tseed) = (g.input(row()), g.input(row()));
            let (xr, yr, sub) = (g.internal(row()), g.internal(row()), g.internal(row()));
            let (hidden, normed) = (g.internal(row()), g.internal(row()));
            let out = g.output(row());
            let [tsi, tso, tn] = [(); 3].map(|()| g.weight(row()));
            let tw = g.weight(TensorDesc::new(vec![(n * n) as usize], DType::Exl3));
            let copy = |src, dst| Op::Copy {
                src,
                src_off: 0,
                dst,
                dst_off: 0,
                n,
            };
            let turn = |x, signs, dst, inverse| Op::Hadamard {
                x,
                signs,
                dst,
                rows: 1,
                n,
                block: 128,
                inverse,
            };
            // Tensors that are gone before the projection, all live at once: what the arena gives
            // out after them holds their values, not the zeros it starts with.
            let gone = [(); 8].map(|()| g.internal(row()));
            for t in gone {
                g.push(copy(tseed, t));
            }
            g.push(copy(tseed, hidden));
            for t in gone {
                g.push(Op::Add {
                    a: hidden,
                    b: t,
                    dst: hidden,
                    n,
                });
            }
            g.push(turn(tx, tsi, xr, false));
            g.push(Op::Linear {
                x: xr,
                weight: tw,
                dst: yr,
                m: 1,
                in_f: n,
                out_f: n,
                w_off: 0,
            });
            g.push(turn(yr, tso, sub, true));
            g.push(Op::Add {
                a: hidden,
                b: sub,
                dst: hidden,
                n,
            });
            g.push(Op::RmsNorm {
                x: hidden,
                weight: tn,
                dst: normed,
                rows: 1,
                dim: n,
                eps: 1e-6,
            });
            g.push(copy(if want_norm { normed } else { hidden }, out));
            let bound = [
                (tx, x.clone()),
                (tseed, seed.clone()),
                (tsi, suh.clone()),
                (tw, trellis.clone()),
                (tso, svh.clone()),
                (tn, weight.clone()),
            ];
            let (got, grids) =
                capture_test_grids(|| infr_testkit::run_graph(&be, &g, &bound, out, n as usize));
            let names: Vec<&'static str> = grids.iter().map(|(name, _)| *name).collect();
            let bits: Vec<u32> = got.iter().map(|f| f.to_bits()).collect();
            (bits, names, warps)
        };
        // How many dispatches at the end are the add and the norm.
        let tail_of = |ran: &[&str]| match ran {
            [.., "add", norm] if norm.starts_with("rmsnorm") => 2,
            [.., norm] if norm.starts_with("add_rmsnorm") => 1,
            _ => panic!("no single add before the norm: {ran:?}"),
        };
        for want_norm in [true, false] {
            let (folded, names, warps) = run(true, want_norm);
            let (plain, plain_names, _) = run(false, want_norm);
            assert!(
                folded == plain,
                "norm={want_norm}: the bits differ; ran {names:?}"
            );
            let had_mmv = format!("exl3_mmv_had_w{warps}");
            let ran: Vec<&str> = names.into_iter().filter(|k| *k != "copy").collect();
            // The add runs once after the projection: in `add_rmsnorm`, or by itself where the arena
            // placed the pair so that it may not run fused.
            let [.., mmv, "exl3_reduce_had"] = ran[..ran.len() - tail_of(&ran)] else {
                panic!("the projection is not its two dispatches: {ran:?}");
            };
            assert_eq!(mmv, had_mmv, "{ran:?}");
            // The reference rotates in dispatches of its own. Its add and norm may run fused or not,
            // as the arena places them: the bits are the same.
            let turns = plain_names.iter().filter(|k| k.starts_with("hadamard"));
            assert_eq!(turns.count(), 2, "{plain_names:?}");
        }
    }

    /// `exl3_mmv_mrow` (`-DMROW`, `m = 2..=EXL3_MROW_MAX`) matches per-row `exl3_mmv` bit for bit
    /// across row counts up to that maximum, `bits = 2, 3, 4`, `splits = 1` and `splits > 1`, and
    /// all workgroup widths (`warps = 1, 2, 4`), including outputs that are not a multiple of
    /// `warps` strips.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_mmv_mrow_matches_single_row_bit_for_bit() {
        let be = backend();
        let mut rng = Rng::new(0xE130_B47C_0008_2026);
        let shapes = [
            // (in_f, out_f, bits, splits)
            (128, 80, 2, 1),
            (256, 48, 3, 4),
            (512, 128, 4, 3),
            (256, 112, 3, 1),
        ];
        for (in_f, out_f, bits, splits) in shapes {
            let trellis = up_words(
                &be,
                &random_trellis(&mut rng, (in_f / TILE) * (out_f / TILE), bits),
            );
            for rows in [2, 3, EXL3_MROW_MAX / 2, EXL3_MROW_MAX] {
                let x_vals: Vec<f32> = (0..rows * in_f).map(|_| rng.unit()).collect();
                let x_all = up_f32(&be, &x_vals);
                for warps in [1usize, 2, 4] {
                    // Reference: run single-row `exl3_mmv_warps` once per row.
                    let mut want = Vec::with_capacity(rows * out_f);
                    for r in 0..rows {
                        let xr = up_f32(&be, &x_vals[r * in_f..(r + 1) * in_f]);
                        let pr = nan_buffer(&be, splits * out_f * 4);
                        let yr = nan_buffer(&be, out_f * 4);
                        let rec = be.recorder().unwrap();
                        rec.exl3_mmv_warps(
                            trellis.as_ref(),
                            xr.as_ref(),
                            pr.as_ref(),
                            yr.as_ref(),
                            in_f,
                            out_f,
                            bits,
                            splits,
                            warps,
                        )
                        .unwrap();
                        rec.finish().unwrap();
                        want.extend(download_words(&be, yr.as_ref(), out_f));
                    }

                    // Multi-row dispatch.
                    let partials = nan_buffer(&be, splits * rows * out_f * 4);
                    let y = nan_buffer(&be, rows * out_f * 4);
                    let ((), _, grids) = with_split(None, || {
                        let rec = be.recorder().unwrap();
                        rec.exl3_mmv_mrow_warps(
                            trellis.as_ref(),
                            x_all.as_ref(),
                            None,
                            partials.as_ref(),
                            y.as_ref(),
                            rows,
                            in_f,
                            out_f,
                            bits,
                            splits,
                            warps,
                        )
                        .unwrap();
                        rec.finish().unwrap();
                    });
                    let names: Vec<&'static str> = grids.iter().map(|(n, _)| *n).collect();
                    let stem = format!("exl3_mmv_mrow_w{warps}");
                    let mut want_names = vec![stem.as_str()];
                    if splits > 1 {
                        want_names.push("splitk_reduce");
                    }
                    assert_eq!(
                        names, want_names,
                        "m={rows} [{in_f}, {out_f}] {bits}b splits={splits} warps={warps}"
                    );
                    let got = download_words(&be, y.as_ref(), rows * out_f);
                    assert_eq!(
                        got, want,
                        "m={rows} [{in_f}, {out_f}] {bits}b splits={splits} warps={warps}"
                    );
                }
            }
        }
    }

    /// Through the adapter, `m = 2..=EXL3_MROW_MAX` EXL3 projections route to
    /// `exl3_mmv_mrow_w*` (skipping `exl3_dequant` and `W_hat` scratch) and match per-row
    /// `m == 1` execution bit for bit.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_adapter_routes_mrow_and_matches_per_row_bit_for_bit() {
        use infr_core::{DType, Graph, Op, TensorDesc};
        let be = backend();
        let mut rng = Rng::new(0xD3AF_BEEF_4444_8888);
        let (in_f, out_f, bits) = (256u32, 128u32, 3usize);
        let trellis = words_to_bytes(&random_trellis(
            &mut rng,
            (in_f * out_f) as usize / 256,
            bits,
        ));
        let suh_vals: Vec<f32> = (0..in_f).map(|_| rng.unit()).collect();
        let svh_vals: Vec<f32> = (0..out_f).map(|_| rng.unit() / 128.0).collect();
        let suh = infr_testkit::f32_bytes(&suh_vals);
        let svh = infr_testkit::f32_bytes(&svh_vals);

        let build = |rows: u32| {
            let f32d = |n: u32| TensorDesc::new(vec![n as usize], DType::F32);
            let mut g = Graph::new();
            let (tx, ty) = (g.input(f32d(rows * in_f)), g.output(f32d(rows * out_f)));
            let (xr, yr) = (
                g.internal(f32d(rows * in_f)),
                g.internal(f32d(rows * out_f)),
            );
            let (tsi, tso) = (g.weight(f32d(in_f)), g.weight(f32d(out_f)));
            let tw = g.weight(TensorDesc::new(vec![(in_f * out_f) as usize], DType::Exl3));
            g.push(Op::Hadamard {
                x: tx,
                signs: tsi,
                dst: xr,
                rows,
                n: in_f,
                block: 128,
                inverse: false,
            });
            g.push(Op::Linear {
                x: xr,
                weight: tw,
                dst: yr,
                m: rows,
                in_f,
                out_f,
                w_off: 0,
            });
            g.push(Op::Hadamard {
                x: yr,
                signs: tso,
                dst: ty,
                rows,
                n: out_f,
                block: 128,
                inverse: true,
            });
            (g, tx, tsi, tw, tso, ty)
        };

        let max_mrow = EXL3_MROW_MAX as u32;
        for rows in [2, max_mrow / 2, max_mrow] {
            let x_vals: Vec<f32> = (0..rows * in_f).map(|_| rng.unit()).collect();
            let (g1, tx1, tsi1, tw1, tso1, ty1) = build(1);
            let mut want = Vec::with_capacity((rows * out_f) as usize);
            for r in 0..rows as usize {
                let xr =
                    infr_testkit::f32_bytes(&x_vals[r * in_f as usize..(r + 1) * in_f as usize]);
                let bound = [
                    (tx1, xr),
                    (tsi1, suh.clone()),
                    (tw1, trellis.clone()),
                    (tso1, svh.clone()),
                ];
                want.extend(infr_testkit::run_graph(
                    &be,
                    &g1,
                    &bound,
                    ty1,
                    out_f as usize,
                ));
            }

            let (gm, txm, tsim, twm, tsom, tym) = build(rows);
            let bound = [
                (txm, infr_testkit::f32_bytes(&x_vals)),
                (tsim, suh.clone()),
                (twm, trellis.clone()),
                (tsom, svh.clone()),
            ];
            let (got, grids) = capture_test_grids(|| {
                infr_testkit::run_graph(&be, &gm, &bound, tym, (rows * out_f) as usize)
            });
            let names: Vec<&'static str> = grids.iter().map(|(n, _)| *n).collect();
            assert!(
                names.iter().any(|n| n.starts_with("exl3_mmv_mrow_w")),
                "m={rows}: expected exl3_mmv_mrow_w*, got {names:?}"
            );
            assert!(
                !names.iter().any(|n| n.starts_with("exl3_dequant")),
                "m={rows}: unexpected exl3_dequant in {names:?}"
            );
            let bits_of = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits_of(&got), bits_of(&want), "m={rows}: output mismatch");
        }
    }
}
