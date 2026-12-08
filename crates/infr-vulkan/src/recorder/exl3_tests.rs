//! The EXL3 kernels against the host (`infr_gguf::exl3`): `exl3_dequant` bit for bit, `exl3_mmv`
//! within the error a float32 sum of that many terms can make. GPU tests, run on the device
//! `INFR_DEV` names; none pins a stored digest.

// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its skip notices as test output.
#[cfg(test)]
mod tests {
    use crate::recorder::*;
    use half::f16;
    use infr_core::{backend::BufferUsage, Backend};
    use infr_gguf::exl3::{codebook_3inst, dequant_exl3_rotated, TILE, TILE_PERM};
    use std::collections::HashSet;

    /// A deterministic xorshift64 stream, so no test depends on a random crate.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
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

    /// `words` as an uploaded buffer (the trellis as the shaders read it: little-endian u32s).
    fn up_words(be: &VulkanBackend, words: &[u32]) -> Box<dyn Buffer> {
        let b = be.alloc(words.len() * 4, BufferUsage::Staging).unwrap();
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
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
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
        use crate::recorder::tests::{WIDE_SPLITS, WIDE_SPLIT_AT};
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
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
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
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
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
        let mut rng = Rng(0xC0FF_EE00_1234_5678);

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

    /// Geometry the kernels cannot decode, and a buffer too small for what they read or write, are
    /// refused by name rather than dispatched.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_kernels_refuse_geometry_they_cannot_decode() {
        let be = backend();
        let big = be.alloc(1 << 16, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        let b = big.as_ref();
        assert!(rec.exl3_dequant_tiles(b, b, 16, 16, 9, 4).is_err());
        assert!(rec.exl3_dequant_tiles(b, b, 16, 24, 3, 4).is_err());
        assert!(rec.exl3_dequant_tiles(b, b, 16, 16, 3, 3).is_err());
        assert!(rec.exl3_mmv_warps(b, b, b, b, 16, 16, 3, 2, 2).is_err());
        assert!(rec.exl3_mmv_warps(b, b, b, b, 16, 16, 3, 0, 2).is_err());
        assert!(rec.exl3_mmv_warps(b, b, b, b, 16, 16, 3, 1, 3).is_err());
        // The same calls, shaped right, are accepted: the refusals above are the geometry's.
        rec.exl3_dequant_tiles(b, b, 32, 32, 3, 4).unwrap();
        rec.exl3_mmv_warps(b, b, b, b, 32, 32, 3, 2, 2).unwrap();

        // Each buffer one byte short of what its kernel needs, the others large enough. For a
        // 32 x 32 weight at 3 bits: 4 tiles of 24 words, 2 KiB of f16, 128 B of x, 128 B of y, and
        // 2 planes of 128 B of partials.
        let short = |bytes: usize| be.alloc(bytes - 1, BufferUsage::Activations).unwrap();
        let (trellis, dst, x, y, partials) =
            (short(384), short(2048), short(128), short(128), short(256));
        assert!(rec
            .exl3_dequant_tiles(trellis.as_ref(), b, 32, 32, 3, 4)
            .is_err());
        assert!(rec
            .exl3_dequant_tiles(b, dst.as_ref(), 32, 32, 3, 4)
            .is_err());
        assert!(rec
            .exl3_mmv_warps(trellis.as_ref(), b, b, b, 32, 32, 3, 2, 2)
            .is_err());
        assert!(rec
            .exl3_mmv_warps(b, x.as_ref(), b, b, 32, 32, 3, 2, 2)
            .is_err());
        assert!(rec
            .exl3_mmv_warps(b, b, b, y.as_ref(), 32, 32, 3, 2, 2)
            .is_err());
        assert!(rec
            .exl3_mmv_warps(b, b, partials.as_ref(), b, 32, 32, 3, 2, 2)
            .is_err());
        // One range writes `y` directly and touches no partials, so a short one is no matter.
        rec.exl3_mmv_warps(b, b, partials.as_ref(), b, 32, 32, 3, 1, 2)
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
        let trellis = up_words(&be, &random_trellis(&mut Rng(7), 1, bits));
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

    /// `compile` provisions the `W_hat` scratch of a graph with a multi-row trellis linear (so a
    /// failure to allocate it surfaces there), grows it for a bigger graph, and leaves a
    /// single-row graph, which dequantizes nothing, without one. `execute` only looks it up, so a
    /// lookup before any compile is an error and not an allocation.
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

        be.compile(&graph(4, 128)).unwrap();
        assert!(be.exl3_scratch(128 * 128 * 2).is_ok());
        assert!(
            be.exl3_scratch(128 * 256 * 2).is_err(),
            "a lookup does not grow it"
        );

        be.compile(&graph(4, 256)).unwrap();
        assert!(be.exl3_scratch(128 * 256 * 2).is_ok(), "compile grew it");
    }

    /// The native EXL3 prefill linear takes the f32-activation fma GEMM by default, even on a
    /// device with f16 cooperative matrices, and the coopmat GEMM (`gemm_proj`, or its split-K
    /// build) only with `exl3.prefill_coopmat` on. The route is asserted by the GEMM kernels each
    /// run's backend built (a fresh backend per run, so only that run's linear built one). Without
    /// f16 coopmat the default and `false` runs are still asserted; only the `true` arm is skipped.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exl3_prefill_takes_the_fma_gemm_unless_coopmat_is_asked_for() {
        use infr_core::{DType, Graph, Op, TensorDesc};
        let (m, in_f, out_f, bits) = (64u32, 128u32, 128u32, 3usize);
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
        let trellis = random_trellis(&mut Rng(11), (in_f * out_f) as usize / 256, bits);
        let run = |coopmat: Option<&str>| {
            let mut cfg = crate::test_config();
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
                .filter(|k| k.starts_with("native_gemm") || *k == "gemm_proj")
                .cloned()
                .collect()
        };
        let (coopmat, default) = run(None);
        let (_, off) = run(Some("false"));
        assert_eq!(gemms(&default), ["native_gemm_fma_f16"], "{default:?}");
        assert_eq!(gemms(&off), ["native_gemm_fma_f16"], "{off:?}");
        if !coopmat {
            eprintln!("skip the `true` arm: this device has no f16 cooperative matrices");
            return;
        }
        let (_, on) = run(Some("true"));
        let on = gemms(&on);
        assert!(
            on.len() == 1 && (on[0] == "gemm_proj" || on[0] == "native_gemm_warp_f16_sk"),
            "{on:?}"
        );
    }
}
