//! The GPU int8 activation quantizers against their host emulation (`infr_core::emulate`, plan
//! 23 S3a): `quant_q8` (plain, outlier `-DHI`, two-code `-DLO`) and `quant_q8_row`, on rows built
//! to reach every branch: ties at half a step, an all-zero block, an outlier past the ratio and
//! one exactly at it, two lanes tied for the largest, a lone nonzero element, a scale f16 stores
//! as a subnormal and one it flushes to zero, a split whose scale `f16_read_ceil` puts on the
//! subnormal grid, scales in the 65504–65520 window f16 rounds down from (plain, two-code and a
//! split), one past it, and seeded noise. Only the non-finite inputs the emulation leaves
//! unspecified, and `f16_ceil`'s NaN branch, are left to its host tests.
//!
//! Every divide that sets a scale or its reciprocal is `exact_div` in the shaders, correctly
//! rounded like the emulation's, and `roundEven` is exact, so the stored scales and the codes are
//! held to equality, in every build. What is left on the GPU is the multiplies and adds, which
//! Vulkan allows one ULP off but every device tested rounds as the emulation does; a device that
//! does not fails here, with the differing indices printed, and the bound it would need is not one
//! to assume.
//!
//! - **Codes and scales** (`qa`, `dact`, as stored) equal the emulation's, bit for bit.
//! - **The tie row** (`TIE_ROW`) is where a shader rounding half away from zero is told from
//!   `roundEven`: its scale is 1 (set by the first element, 127) and every element after it is a
//!   half-way product, of two kinds told apart by where the even code lies, toward zero (2.5 gives
//!   2) or away from it (3.5 gives 4). Half-away, half-toward-zero, half-up and truncation each
//!   get one kind wrong, so equality of the row's codes tells them from `roundEven`; the row must
//!   hold at least `MIN_TIES_PER_KIND` ties of each kind, so the check cannot pass by not running.
//! - **A block's sum** (`sact`) is a subgroup reduction on the GPU, in an order the emulation does
//!   not reproduce: where no code moved and the scale is the host's, a stored sum may differ by one
//!   f16 step only where the emulation's f32 sum lies within what reordering can move it of the
//!   midpoint between the two (`sums_close`; its moved-code and scale terms are zero here, as the
//!   codes and scales are equal).
//! - **The outlier's remainder** (`hres`) differs by f32 rounding of `v - q * d` only (the codes and
//!   scale are equal); its lane is a comparison, and equal.
//! - **The two-code build's second code** (`qlo`) equals the emulation's too; `slo`, with the sum
//!   it corrects, is held to the reordering bound.
//!
//! The rows after the tie row repeat a block whose scale is not a power of two and whose elements
//! are `(k + 0.5)` scales, so the host's product `v * (1 / d)` is within a few ULP of a tie: a
//! divide differing from the host's by a last bit changes a code there, which the power-of-two
//! tie row cannot show, as a driver's `/` is exact for it.
//!
//! The multiplies and adds that feed a compared value are `precise` in the shaders. Vulkan lets a
//! compiler fuse a multiply and an add into one fma (one rounding, not two) unless the result is
//! `NoContraction`, and the emulation rounds each separately, so a fused site would differ from it
//! by a last bit.
//!
//! Run: `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --test quant_emulation_parity -- --ignored`
use half::f16;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::emulate::{self, Quantized, BLOCK, LO_DIV};
use infr_core::precision::{Int8Block, Int8Quant, Int8Variant, QRound, ScaleType};
use infr_vulkan::VulkanBackend;

const PLAIN: Int8Quant = Int8Quant {
    block: Int8Block::B32,
    variant: Int8Variant::Plain,
    scale: ScaleType::F16,
    rounding: QRound::TiesEven,
};

/// Elements per row: several blocks, so a block's place in its row is exercised too.
const K: usize = 8 * BLOCK;

/// A seeded generator of values spread over several orders of magnitude.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = (self.0 >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
        let mag = 10f32.powf(u * 6.0 - 3.0);
        if self.0 & 1 == 0 {
            mag
        } else {
            -mag
        }
    }
}

/// Where [`rows`] puts its special blocks: the `i`th is the second block of row `i`.
fn special(i: usize) -> usize {
    i * (K / BLOCK) + 1
}

/// The special blocks [`rows`] builds, by their place in its list.
const FLUSHED: usize = 5;
const SUBNORMAL: usize = 6;
const SPLIT_SUBNORMAL: usize = 7;
const WINDOW: usize = 8;
const SPLIT_WINDOW: usize = 9;
const PAST: usize = 10;
const SPLIT_PAST: usize = 11;
const PAST_RATIO: usize = 1;
const AT_RATIO: usize = 2;
const TIED: usize = 3;
const LONE: usize = 4;

/// The row [`rows`] fills with the tie block alone, after the special rows: its amax is 127, so
/// its scale is 1 in every build (the plain and two-code builds' and the row build's) and every
/// product `v * id` is `v`, a rounding tie, on a driver whose divide is exact here.
const TIE_ROW: usize = 12;
/// The tie block: the amax 127 (so the scale is 1 and no element is a tie) and then `+-(m + 0.5)`
/// for `m` in `0..16`, every one a half-way product. Their even codes lie toward zero for even `m`
/// (2.5 gives 2) and away from it for odd `m` (3.5 gives 4): the two kinds of tie. A shader
/// rounding half away from zero gets the first kind wrong and the second right, one rounding
/// toward zero or truncating the reverse, so each kind is counted on its own.
fn tie_block() -> Vec<f32> {
    let mut b = vec![127.0];
    b.extend((0..BLOCK - 1).map(|i| {
        let m = (i / 2) as f32;
        if i % 2 == 0 {
            m + 0.5
        } else {
            -(m + 0.5)
        }
    }));
    b
}
/// Rows after the tie row that repeat one `infr_testkit::near_tie_block`: the scale is not a power
/// of two, so a divide off the host's by a last bit changes some code.
const NEAR_TIE_ROWS: usize = 4;
/// Each of them must hold at least this many elements within 4 ULP of a tie.
const MIN_NEAR_TIES_PER_ROW: usize = 40;
/// The tie row must hold at least this many ties of each kind.
const MIN_TIES_PER_KIND: usize = 20;

/// `x` is a nonzero f16 subnormal, negative when `negative`.
fn f16_subnormal(x: f32, negative: bool) -> bool {
    let h = f16::from_f32(x);
    h.to_f32() == x
        && h.classify() == std::num::FpCategory::Subnormal
        && h.is_sign_negative() == negative
}

/// The rows the quantizers are checked on, `K` elements each.
fn rows() -> Vec<Vec<f32>> {
    let block = |head: &[f32]| {
        let mut b = head.to_vec();
        b.resize(BLOCK, 0.0);
        b
    };
    // Each special block, with noise blocks around it so it is never the first or the only one.
    let special = [
        vec![0.0; BLOCK],
        // An outlier past the ratio, exactly at it, two lanes tied, a lone nonzero element.
        block(&[1.0, 1000.0, -0.75, 0.3]),
        block(&[1.0, emulate::HI_RATIO, -0.5]),
        block(&[0.0, 500.0, -500.0, 3.0]),
        block(&[0.0, 0.0, 7.0]),
        // A scale f16 flushes to zero, one it stores as a subnormal, and a split whose
        // `f16_read_ceil` scale lands on the subnormal grid.
        block(&[1e-6, -3e-7, 2e-7]),
        block(&[1e-3, -4e-4, 2e-4]),
        block(&[1.0, 1e-4, -5e-5]),
        // A scale of 65510, in the window f16 rounds down to 65504; a split with a scale in it;
        // one past it (inf when stored), unsplit and split.
        block(&[8_319_770.0, 1.0e6]),
        block(&[1.4e8, 8_319_770.0]),
        block(&[9.0e6, -1.0e6, 4.0e5]),
        block(&[2.0e8, 9.0e6]),
    ];
    let mut rng = Lcg(0x5EED);
    let mut noise = || (0..BLOCK).map(|_| rng.next()).collect::<Vec<f32>>();
    let mut out = Vec::new();
    assert_eq!(special.len(), TIE_ROW, "TIE_ROW follows the special rows");
    let tie_row: Vec<f32> = (0..K / BLOCK).flat_map(|_| tie_block()).collect();
    for s in &special {
        let mut row = Vec::with_capacity(K);
        row.extend(noise());
        row.extend(s);
        while row.len() < K {
            row.extend(noise());
        }
        out.push(row);
    }
    out.push(tie_row);
    // Rows of one block repeated, so the row's amax (the row build's) is the block's and every
    // element is within a few ULP of a tie for a scale that is not a power of two.
    for seed in 0..NEAR_TIE_ROWS as u32 {
        let block = infr_testkit::near_tie_block(seed, infr_testkit::NearTie::Scale(127));
        let near = (K / BLOCK) * infr_testkit::near_ties(&block, infr_testkit::NearTie::Scale(127));
        assert!(
            near >= MIN_NEAR_TIES_PER_ROW,
            "near-tie row {seed} holds too few near-ties: {near}"
        );
        out.push((0..K / BLOCK).flat_map(|_| block.clone()).collect());
    }
    for _ in 0..8 {
        out.push((0..K / BLOCK).flat_map(|_| noise()).collect());
    }
    out
}

fn upload(be: &VulkanBackend, bytes: &[u8]) -> Box<dyn Buffer> {
    let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
    be.upload(b.as_ref(), bytes).unwrap();
    b
}

fn download(be: &VulkanBackend, b: &dyn Buffer, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    be.download(b, &mut v).unwrap();
    v
}

/// `bytes` as f16 values, each converted to f32 exactly.
fn f16s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16::from_le_bytes(c).to_f32())
        .collect()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// f32's unit roundoff, 2^-24.
const U: f64 = f32::EPSILON as f64 / 2.0;

/// `γ(k) = k·u / (1 − k·u)`: an f32 sum of `k + 1` terms, added in any order, lies within
/// `γ(k)·Σ|term|` of the exact sum (Higham, *Accuracy and Stability of Numerical Algorithms*,
/// §4.2).
fn gamma(k: usize) -> f64 {
    let ku = k as f64 * U;
    ku / (1.0 - ku)
}

/// How far apart two f32 sums of block `b`'s `d·code` terms, each added in its own order, can
/// lie: each within `γ(n−1)·Σ|d·code|` of the exact sum, so twice that. `d` is bounded above from
/// the stored scale (within half an f16 step of it, or exactly it after `f16_read_ceil`).
fn reorder_bound(q: &Quantized, b: usize) -> f64 {
    let d = f64::from(q.dact[b].abs()) * (1.0 + 2f64.powi(-10)) + 2f64.powi(-24);
    let codes = &q.codes[b * BLOCK..(b + 1) * BLOCK];
    let mag: f64 = codes.iter().map(|&c| d * f64::from(c).abs()).sum();
    2.0 * gamma(BLOCK - 1) * mag
}

/// The GPU's stored block sums `got` against the emulation's `want`. The codes and scales are
/// equal, so each sum is equal, or one f16 step apart only where the emulation's f32 sum lies
/// within [`reorder_bound`] of the midpoint between the two, the one place a reordered sum can
/// round the other way. Returns how many differ.
fn sums_close(what: &str, got: &[f32], want: &Quantized) -> usize {
    let mut differ = 0;
    for (b, (&g, &w)) in got.iter().zip(&want.sact).enumerate() {
        if g.to_bits() == w.to_bits() {
            continue;
        }
        differ += 1;
        let (gb, wb) = (f16::from_f32(g).to_bits(), f16::from_f32(w).to_bits());
        // Between f16's largest value and inf the rounding boundary is 65520, not their mean.
        let mid = if g.is_infinite() || w.is_infinite() {
            65520f64.copysign(f64::from(g))
        } else {
            (f64::from(g) + f64::from(w)) / 2.0
        };
        let off = (f64::from(want.sum[b]) - mid).abs();
        let bound = reorder_bound(want, b);
        assert!(
            gb.abs_diff(wb) == 1 && (gb ^ wb) & 0x8000 == 0 && off <= bound,
            "{what} block {b}: GPU {g} against emulation {w} (f32 sum {}), {off:e} from their \
             midpoint, past the reordering bound {bound:e}",
            want.sum[b]
        );
    }
    differ
}

/// Every stored scale of `got` equal to `want`'s, bit for bit.
fn scales_equal(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let bad: Vec<_> = got
        .iter()
        .zip(want)
        .enumerate()
        .filter(|(_, (g, w))| g.to_bits() != w.to_bits())
        .map(|(i, (g, w))| (i, *g, *w))
        .take(8)
        .collect();
    assert!(
        bad.is_empty(),
        "{what} differs from the emulation (index, GPU, emulation): {bad:?}"
    );
}

/// Every code of `got` equal to `want`'s.
fn codes_equal(what: &str, got: &[i8], want: &[i8]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let bad: Vec<_> = got
        .iter()
        .zip(want)
        .enumerate()
        .filter(|(_, (g, w))| g != w)
        .map(|(i, (g, w))| (i, *g, *w))
        .take(8)
        .collect();
    assert!(
        bad.is_empty(),
        "{what} differs from the emulation (index, GPU, emulation): {bad:?}"
    );
}

/// The tie row of the uploaded input `x` (the `rows()` data): the emulation's codes there are the
/// ties-to-even codes, and the row holds ties of both kinds in numbers (the GPU's codes are held
/// equal to the emulation's by the caller's `codes_equal`).
fn tie_row_holds_both_kinds(what: &str, x: &[f32], want: &[i8]) {
    let row = TIE_ROW * K..(TIE_ROW + 1) * K;
    let x = &x[row.clone()];
    let expect: Vec<i8> = x.iter().map(|v| v.round_ties_even() as i8).collect();
    assert_eq!(&want[row], &expect[..], "{what}: the emulation's tie codes");
    // [even code toward zero, even code away from zero]
    let mut ties = [0usize; 2];
    for v in x.iter().filter(|v| v.fract().abs() == 0.5) {
        ties[(v.round_ties_even().abs() > v.abs()) as usize] += 1;
    }
    assert!(
        ties.iter().all(|&t| t >= MIN_TIES_PER_KIND),
        "{what}: the tie row holds too few ties (even code toward zero, away): {ties:?}"
    );
}

/// The emulation of every row, concatenated.
fn emulate_rows(q: Int8Quant, rows: &[Vec<f32>]) -> Quantized {
    let mut all: Option<Quantized> = None;
    for r in rows {
        let e = emulate::quantize(q, r).unwrap();
        match &mut all {
            None => all = Some(e),
            Some(a) => {
                a.codes.extend(e.codes);
                a.dact.extend(e.dact);
                a.sact.extend(e.sact);
                a.sum.extend(e.sum);
                a.hres.extend(e.hres);
                a.qlo.extend(e.qlo);
                a.slo.extend(e.slo);
            }
        }
    }
    all.expect("at least one row")
}

fn codes(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b as i8).collect()
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_gpu_quantizers_match_their_emulation() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    eprintln!("device: {}", be.capabilities().name);
    let rows = rows();
    let m = rows.len();
    let nblk = m * K / BLOCK;
    let x: Vec<f32> = rows.concat();
    let a = upload(&be, bytemuck::cast_slice(&x));
    let zeros = |n: usize| upload(&be, &vec![0u8; n]);

    // The plain and the outlier builds.
    for (name, q) in [
        ("plain", PLAIN),
        (
            "outlier",
            Int8Quant {
                variant: Int8Variant::Outlier,
                ..PLAIN
            },
        ),
    ] {
        let (qa, dact, sact, hres) = (
            zeros(m * K),
            zeros(nblk * 2),
            zeros(nblk * 2),
            zeros(nblk * 8),
        );
        let rec = be.recorder().unwrap();
        let outlier = q.variant == Int8Variant::Outlier;
        rec.quant_q8_with(
            a.as_ref(),
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            outlier.then_some(hres.as_ref()),
            m,
            K,
        );
        rec.finish().unwrap();
        let want = emulate_rows(q, &rows);
        // Each special block reaches the branch it was built for.
        let scale = |i: usize| want.dact[special(i)];
        assert_eq!(scale(FLUSHED).to_bits(), 0, "{name}: a flushed scale");
        assert_eq!(scale(WINDOW), 65504.0, "{name}: the window");
        assert_eq!(scale(PAST), f32::INFINITY, "{name}: past the window");
        if outlier {
            let hres = |i: usize| want.hres[special(i)];
            for i in [PAST_RATIO, LONE, SPLIT_SUBNORMAL, SPLIT_WINDOW, SPLIT_PAST] {
                assert!(hres(i).is_some(), "{name}: special block {i} must split");
            }
            for i in [AT_RATIO, TIED, SUBNORMAL, WINDOW, PAST] {
                assert!(
                    hres(i).is_none(),
                    "{name}: special block {i} must not split"
                );
            }
            assert_eq!(scale(LONE).to_bits(), (-0.0f32).to_bits(), "{name}: lone");
            assert!(
                f16_subnormal(scale(SPLIT_SUBNORMAL), true),
                "{name}: split subnormal"
            );
            assert_eq!(scale(SPLIT_WINDOW), -65504.0, "{name}: split window");
            assert_eq!(scale(SPLIT_PAST), f32::NEG_INFINITY, "{name}: split past");
        }
        assert!(
            f16_subnormal(scale(SUBNORMAL), false),
            "{name}: subnormal scale"
        );
        let got_codes = codes(&download(&be, qa.as_ref(), m * K));
        codes_equal(&format!("{name}: codes"), &got_codes, &want.codes);
        tie_row_holds_both_kinds(&format!("{name}: codes"), &x, &want.codes);
        let got_dact = f16s(&download(&be, dact.as_ref(), nblk * 2));
        scales_equal(&format!("{name}: dact"), &got_dact, &want.dact);
        let differ = sums_close(
            &format!("{name}: sact"),
            &f16s(&download(&be, sact.as_ref(), nblk * 2)),
            &want,
        );
        let mut split = 0;
        if outlier {
            let got = f32s(&download(&be, hres.as_ref(), nblk * 8));
            for (b, h) in want.hres.iter().enumerate() {
                if let Some((rem, lane)) = h {
                    split += 1;
                    assert_eq!(
                        got[2 * b + 1].to_bits(),
                        (*lane as f32).to_bits(),
                        "{name}: block {b}'s outlier lane"
                    );
                    // `rem = v - q * d` with `q` the clamped code (at most 127 in magnitude) and
                    // the codes and scale equal: the product's and the subtraction's f32
                    // rounding, `4u` of `127 * d` and of the result.
                    let d = f64::from(got_dact[b].abs());
                    let bound =
                        4.0 * U * 127.0 * d + 8.0 * U * f64::from(got[2 * b].abs() + rem.abs());
                    assert!(
                        (f64::from(got[2 * b]) - f64::from(*rem)).abs() <= bound
                            || got[2 * b].to_bits() == rem.to_bits(),
                        "{name}: block {b}'s remainder {} against {rem}, past {bound:e}",
                        got[2 * b]
                    );
                }
            }
            // Past the ratio, the lone element, the subnormal, window and overflowing scales.
            assert!(split >= 5, "the outlier rows split too few blocks: {split}");
        }
        eprintln!(
            "{name}: {nblk} blocks, {split} split, codes and scales equal the emulation's, \
             {differ} sums differ"
        );
    }

    // The two-code build.
    let q = Int8Quant {
        variant: Int8Variant::TwoCode,
        ..PLAIN
    };
    let (qa, dact, sact, qlo, slo) = (
        zeros(m * K),
        zeros(nblk * 2),
        zeros(nblk * 2),
        zeros(m * K),
        zeros(nblk * 4),
    );
    let rec = be.recorder().unwrap();
    rec.quant_q8_lo(
        a.as_ref(),
        qa.as_ref(),
        dact.as_ref(),
        sact.as_ref(),
        qlo.as_ref(),
        slo.as_ref(),
        m,
        K,
    );
    rec.finish().unwrap();
    let want = emulate_rows(q, &rows);
    assert_eq!(want.dact[special(WINDOW)], 65504.0, "two-code: the window");
    assert_eq!(
        want.dact[special(PAST)],
        f32::INFINITY,
        "two-code: past the window"
    );
    assert!(
        f16_subnormal(want.dact[special(SUBNORMAL)], false),
        "two-code: subnormal scale"
    );
    let got_codes = codes(&download(&be, qa.as_ref(), m * K));
    codes_equal("two-code: codes", &got_codes, &want.codes);
    tie_row_holds_both_kinds("two-code: codes", &x, &want.codes);
    let got_dact = f16s(&download(&be, dact.as_ref(), nblk * 2));
    scales_equal("two-code: dact", &got_dact, &want.dact);
    // The second codes equal the emulation's too: the remainder `v - q * d` is the same f32
    // arithmetic on equal codes and scale.
    let got_qlo = codes(&download(&be, qlo.as_ref(), m * K));
    codes_equal("two-code: second codes", &got_qlo, &want.qlo);
    let got_sact = f16s(&download(&be, sact.as_ref(), nblk * 2));
    let differ = sums_close("two-code: sact", &got_sact, &want);
    // `slo` is the second codes' sum (exact) plus `LO_DIV·(s − sact)/dread`: a reordered f32 sum
    // `s` moves it by `LO_DIV/dread` times the reordering bound, besides the f32 rounding of
    // that term and of the sum.
    let got_slo = f32s(&download(&be, slo.as_ref(), nblk * 4));
    let mut slo_differ = 0;
    for b in 0..nblk {
        let (g, w) = (f64::from(got_slo[b]), f64::from(want.slo[b]));
        if g.to_bits() == w.to_bits() {
            continue;
        }
        slo_differ += 1;
        let dread = f64::from(want.dact[b]);
        let bound_s = reorder_bound(&want, b);
        let rounding = 4.0 * U * (g.abs() + w.abs());
        let bound = LO_DIV as f64 * bound_s / dread + rounding;
        assert!(
            (g - w).abs() <= bound,
            "two-code: block {b}'s slo {g} against {w}, past the reordering bound {bound:e}"
        );
    }
    eprintln!(
        "two-code: codes and scales equal the emulation's, {differ} sums differ, {slo_differ} slo \
         values differ"
    );

    // The row build.
    let q = Int8Quant {
        block: Int8Block::Row,
        ..PLAIN
    };
    let (qa, dact) = (zeros(m * K), zeros(m * 2));
    let rec = be.recorder().unwrap();
    rec.quant_q8_row(a.as_ref(), qa.as_ref(), dact.as_ref(), m, K);
    rec.finish().unwrap();
    let want = emulate_rows(q, &rows);
    let got_codes = codes(&download(&be, qa.as_ref(), m * K));
    codes_equal("row: codes", &got_codes, &want.codes);
    tie_row_holds_both_kinds("row: codes", &x, &want.codes);
    scales_equal(
        "row: dact",
        &f16s(&download(&be, dact.as_ref(), m * 2)),
        &want.dact,
    );
    eprintln!("row: codes and scales equal the emulation's");
}
