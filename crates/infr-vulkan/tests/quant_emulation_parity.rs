//! The GPU int8 activation quantizers against their host emulation (`infr_core::emulate`, plan
//! 23 S3a): `quant_q8` (plain, outlier `-DHI`, two-code `-DLO`) and `quant_q8_row`, on rows built
//! to reach every branch: ties at half a step, an all-zero block, an outlier past the ratio and
//! one exactly at it, two lanes tied for the largest, a lone nonzero element, a scale f16 stores
//! as a subnormal and one it flushes to zero, a split whose scale `f16_read_ceil` puts on the
//! subnormal grid, scales in the 65504–65520 window f16 rounds down from (plain, two-code and a
//! split), one past it, and seeded noise. Only the non-finite inputs the emulation leaves
//! unspecified, and `f16_ceil`'s NaN branch, are left to its host tests.
//!
//! The codes, the scales (`dact`, as stored), the outlier's remainder and the second codes must
//! equal the emulation bit for bit. A block's sum (`sact`, and the `slo` taken against it) is a
//! subgroup reduction on the GPU, in an order the emulation does not reproduce: a stored sum may
//! differ by one f16 step only where the emulation's f32 sum lies within what reordering can move
//! it of the midpoint between the two, and `slo` only by what that reordering moves it.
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
const FLUSHED: usize = 6;
const SUBNORMAL: usize = 7;
const SPLIT_SUBNORMAL: usize = 8;
const WINDOW: usize = 9;
const SPLIT_WINDOW: usize = 10;
const PAST: usize = 11;
const SPLIT_PAST: usize = 12;
const PAST_RATIO: usize = 2;
const AT_RATIO: usize = 3;
const TIED: usize = 4;
const LONE: usize = 5;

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
        // amax 127: a scale of 1, and elements at half a step tie to even.
        block(&[127.0, 2.5, -2.5, 3.5, -3.5, 0.5, -0.5, 126.5]),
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
    for s in &special {
        let mut row = Vec::with_capacity(K);
        row.extend(noise());
        row.extend(s);
        while row.len() < K {
            row.extend(noise());
        }
        out.push(row);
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

/// `got` and `want` hold the same f32 bits at every index; `what` names them in the failure.
fn same_bits(what: &str, got: &[f32], want: &[f32]) {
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
        "{what} differs (index, GPU, emulation): {bad:?}"
    );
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

/// The GPU's stored block sums `got` against the emulation's `want`: each equal, or one f16 step
/// apart only where the emulation's f32 sum lies within [`reorder_bound`] of the midpoint between
/// the two, the one place a reordered sum can round the other way. Returns how many differ.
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
        assert_eq!(
            codes(&download(&be, qa.as_ref(), m * K)),
            want.codes,
            "{name}: codes"
        );
        same_bits(
            &format!("{name}: dact"),
            &f16s(&download(&be, dact.as_ref(), nblk * 2)),
            &want.dact,
        );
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
                    same_bits(
                        &format!("{name}: block {b}'s remainder and lane"),
                        &got[2 * b..2 * b + 2],
                        &[*rem, *lane as f32],
                    );
                }
            }
            // Past the ratio, the lone element, the subnormal, window and overflowing scales.
            assert!(split >= 5, "the outlier rows split too few blocks: {split}");
        }
        eprintln!("{name}: {nblk} blocks, {split} split, {differ} sums one f16 step apart");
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
    assert_eq!(
        codes(&download(&be, qa.as_ref(), m * K)),
        want.codes,
        "two-code: codes"
    );
    assert_eq!(
        codes(&download(&be, qlo.as_ref(), m * K)),
        want.qlo,
        "two-code: second codes"
    );
    same_bits(
        "two-code: dact",
        &f16s(&download(&be, dact.as_ref(), nblk * 2)),
        &want.dact,
    );
    let got_sact = f16s(&download(&be, sact.as_ref(), nblk * 2));
    let differ = sums_close("two-code: sact", &got_sact, &want);
    // `slo` is the second codes' sum (exact) plus `LO_DIV·(s − sact)/dread`: a reordered f32 sum
    // `s` moves it by `LO_DIV/dread` times the reordering bound, besides the f32 rounding of
    // that term and of the sum. Where `sact` itself differs, `slo` takes the step back, so the
    // pair is compared as the sum it stands for, `sact + slo·dread/LO_DIV`.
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
        if got_sact[b].to_bits() == want.sact[b].to_bits() {
            let bound = LO_DIV as f64 * bound_s / dread + rounding;
            assert!(
                (g - w).abs() <= bound,
                "two-code: block {b}'s slo {g} against {w}, past the reordering bound {bound:e}"
            );
        } else {
            let step = dread / LO_DIV as f64;
            let (cg, cw) = (
                f64::from(got_sact[b]) + g * step,
                f64::from(want.sact[b]) + w * step,
            );
            let bound = bound_s + rounding * step;
            assert!(
                (cg - cw).abs() <= bound,
                "two-code: block {b}'s sum {cg} against {cw}, past the reordering bound {bound:e}"
            );
        }
    }
    eprintln!("two-code: {differ} sums one f16 step apart, {slo_differ} slo values differ");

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
    assert_eq!(
        codes(&download(&be, qa.as_ref(), m * K)),
        want.codes,
        "row: codes"
    );
    same_bits(
        "row: dact",
        &f16s(&download(&be, dact.as_ref(), m * 2)),
        &want.dact,
    );
}
