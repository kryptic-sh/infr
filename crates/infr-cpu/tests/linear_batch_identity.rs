//! Prefill `Op::Linear` against decode `Op::Linear`, bit for bit, on every weight dtype.
//!
//! The CPU backend runs a one-row `Op::Linear` (decode) on per-row `vec_dot_*` kernels and a
//! several-row one (prefill) on batched kernels: per-row `*_batch` forms, the Q4_K 2- and 8-row
//! tiles, and on AVX-512 VNNI hosts the packed K-quant GEMM. A chunked prefill is only the same
//! computation as one-position-per-graph prefill (and as the decode steps after it) if every one
//! of those routes gives the one-row kernel's bits. This file pins that, through the public op:
//! one `execute` over `R` rows against `R` executes of one row each, on the same weight bytes.
//!
//! Each case also scores both against a from-definition f64 reference (the host decode of the
//! same bytes, then `Σ w·x` in f64) under an error bound derived from the arithmetic the kernels
//! do, so a mistake both routes share cannot pass as "identical".
//!
//! What the routes are not forced to here: the narrower kernel tiers. This file runs on whatever
//! tier the host has (on aarch64 with the dot-product extension, the NEON kernels for Q4_K, Q6_K
//! and Q8_0 and the scalar ones for the rest); `kernels::batch_tier_tests` checks each x86_64
//! one-row/batch tier pairing directly, and `kernels::tier_tests` holds every tier's one-row and
//! batch kernels, aarch64's included, to the scalar bits.
//!
//! Run: `cargo nextest run -p infr-cpu --test linear_batch_identity`

use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Plan};
use infr_core::blockio::{BlockDesc, BlockIo};
use infr_core::config::{Config, CpuCfg, KernelCfg};
use infr_core::decode_spec::{WEIGHT_QUANTS, block_spec};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_cpu::CpuBackend;
use infr_cpu::paged::{MIN_PAGED_BYTES, Pageable, PagedWeights, Reads, plan_pools};
use std::sync::Arc;

/// Prefill row counts: 2 to 5 (both sides of the packed K-quant GEMM's token tile and of Q6_K's
/// packed threshold), and each side of 8, 32, 64 and 128, so every way of tiling the rows meets
/// both a whole tile and a tail.
const ROWS: &[usize] = &[1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 64, 127, 129];

/// Output counts: one row, an odd count under the 8-row tile (2-row pair + odd tail), one 8-row
/// group plus a 7-row tail, and whole 8-row groups.
const OUT_F: &[usize] = &[1, 3, 15, 16];

/// The float weight dtypes, which take f32 activations at every row count.
const FLOATS: &[DType] = &[DType::F32, DType::F16, DType::Bf16];

/// How a dtype's `Op::Linear` quantizes its activations — mirrored from the dispatch in
/// `infr_cpu`'s `Op::Linear` arm. Only the error bound depends on it: the bitwise check holds
/// either way.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Acts {
    /// f32 activations: the only error is the f32 dot's rounding.
    F32,
    /// int8 activations, one scale per `n`-element block (`quantize_q8` at 256, `quantize_q8_32`
    /// at 32).
    Int8(usize),
}

fn acts(dt: DType, in_f: usize, reference: bool) -> Acts {
    if reference || FLOATS.contains(&dt) {
        return Acts::F32;
    }
    match dt {
        DType::Q8_0 if !in_f.is_multiple_of(256) => Acts::Int8(32),
        DType::Q4_0
        | DType::Q4_1
        | DType::Q5_0
        | DType::Q5_1
        | DType::Iq4Nl
        | DType::Mxfp4
        | DType::Nvfp4
        | DType::Q2_0
        | DType::Pq2_0
        | DType::Ptq1_0
        | DType::Q1_0
        | DType::Pq1_0 => Acts::Int8(32),
        _ => Acts::Int8(256),
    }
}

/// Weight widths for a dtype: a single block, an odd block count that is not a multiple of the
/// 256-element activation super-block (or, for the floats, of any SIMD width), and for the
/// 32-block formats a multiple of 256 too (Q8_0 switches activation form on it).
fn widths(dt: DType) -> &'static [usize] {
    if FLOATS.contains(&dt) {
        return &[7, 33, 273];
    }
    match block_spec(dt).block_elems {
        32 => &[32, 288, 512],
        64 => &[64, 320],
        128 => &[128, 384],
        256 => &[256, 768],
        n => panic!("{dt:?}: no widths for a {n}-element block"),
    }
}

/// A deterministic value in `[-1, 1)`.
fn uniform(seed: u64, i: usize) -> f32 {
    let mut z = seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

/// Activation row `r`: a cycle of ordinary and adversarial rows. Every pattern is finite: NaN and
/// infinity have no defined result on the int8 path (`quantize_q8` drops a NaN to code 0, and an
/// infinite block maximum zeroes the block's codes under an infinite scale, so the block gives
/// NaN), so they are not compared here.
fn act_row(r: usize, in_f: usize) -> Vec<f32> {
    let s = 0xac7 + r as u64;
    (0..in_f)
        .map(|i| match r % 8 {
            0 => uniform(s, i),
            1 => 0.0,
            // One large value: every other element of its block quantizes to zero.
            2 if i == (r * 7) % in_f => 1.0e4,
            2 => uniform(s, i) * 1e-2,
            3 => -(uniform(s, i).abs() + 1e-2),
            // Exactly halfway between two int8 codes. Each 32-element block holds `127·STEP`, so
            // its scale is `STEP` (a power of two: the division and its inverse are exact) at
            // both block sizes, and every other value lands on `k + 0.5` codes.
            4 if i % 32 == 0 => 127.0 * TIE_STEP,
            4 => (((i * 37 + r) % 253) as f32 - 126.5) * TIE_STEP,
            // Subnormals only: the block maximum's inverse overflows in the quantizer.
            5 => uniform(s, i) * 1e-39,
            // Ordinary values with subnormals and exact zeros mixed in.
            6 if i % 5 == 0 => uniform(s, i) * 1e-40,
            6 if i % 7 == 0 => 0.0,
            6 => uniform(s, i),
            // A wide dynamic range inside each block.
            _ => uniform(s, i) * 10f32.powi((i % 7) as i32 - 3),
        })
        .collect()
}

/// The tie rows' code step; see [`act_row`].
const TIE_STEP: f32 = 0.125;

/// Weight bytes for `out_f` rows of `in_f`.
fn weight(dt: DType, in_f: usize, out_f: usize, seed: u32) -> Vec<u8> {
    let n = in_f * out_f;
    let vals = || (0..n).map(|i| uniform(seed as u64, i) * 0.5);
    match dt {
        DType::F32 => vals().flat_map(f32::to_le_bytes).collect(),
        DType::F16 => vals()
            .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        DType::Bf16 => vals()
            .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
            .collect(),
        _ => infr_testkit::synth_weight(dt, n, seed),
    }
}

/// One `Op::Linear` over `m` rows, compiled once and run on as many activations as asked.
struct LinearRun<'a> {
    be: &'a CpuBackend,
    plan: Box<dyn Plan>,
    x: Box<dyn Buffer>,
    out: Box<dyn Buffer>,
    binds: (TensorId, TensorId),
    w: TensorId,
    m: usize,
    out_f: usize,
}

impl<'a> LinearRun<'a> {
    fn new(be: &'a CpuBackend, dt: DType, m: usize, in_f: usize, out_f: usize) -> Self {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let w = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
        let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst,
            m: m as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        Self {
            be,
            plan: be.compile(&g).expect("compile"),
            x: be
                .alloc(m * in_f * 4, BufferUsage::Activations)
                .expect("alloc x"),
            out: be
                .alloc(m * out_f * 4, BufferUsage::Readback)
                .expect("alloc out"),
            binds: (x, dst),
            w,
            m,
            out_f,
        }
    }

    fn run(&self, w: &dyn Buffer, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len() % self.m, 0);
        self.be
            .upload(self.x.as_ref(), bytemuck::cast_slice(x))
            .expect("upload x");
        let mut b = Bindings::new();
        b.bind(self.binds.0, self.x.as_ref());
        b.bind(self.w, w);
        b.bind(self.binds.1, self.out.as_ref());
        self.be.execute(self.plan.as_ref(), &b).expect("execute");
        let mut o = vec![0f32; self.m * self.out_f];
        self.be
            .download(self.out.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .expect("download");
        o
    }
}

/// `infr_cpu`'s `quant::HI_KEEP` and `quant::HI_RATIO`, mirrored: of a 256-element block's two
/// largest magnitudes, those above sixteen times the next largest move to the activation's sparse
/// part, and the block's dense codes take the scale of what is left.
const HI_KEEP: usize = 2;
const HI_RATIO: f32 = 16.0;

/// The elements of a 256-element activation block the production quantizer splits off — its
/// `quant::split_off`, mirrored.
fn split_off(blk: &[f32]) -> Vec<usize> {
    let mag = |v: f32| if v.is_nan() { 0.0 } else { v.abs() };
    let mut order: Vec<usize> = (0..blk.len()).collect();
    order.sort_by(|&a, &b| mag(blk[b]).total_cmp(&mag(blk[a])).then(a.cmp(&b)));
    let next = mag(blk[order[HI_KEEP]]);
    order.truncate(HI_KEEP);
    order.retain(|&i| mag(blk[i]) > HI_RATIO * next);
    order
}

/// The f64 reference for one output and the error bound the kernels' arithmetic allows there.
///
/// int8 activations: `quantize_q8*` sets a block's scale `d = max|x|/127` and its codes
/// `round(x/d)`, so each activation moves by at most `d/2`, and the dot by at most
/// `Σ|w|·d/2` over the block. A 256-element block that splits ([`split_off`]) carries its
/// outliers in sparse parts, and `d` is the scale of what is left instead. When `1/d` overflows (a subnormal block maximum) every nonzero
/// value takes the full code and moves by up to `max|x|`; the bound takes that. On top, the
/// kernels' f32 arithmetic: per-block products and partial sums (scale × integer dot, the K-quant
/// min term) rounded `O(blocks)` times, bounded by `in_f·ε` times the sum of the magnitudes those
/// terms carry. f32 activations: `in_f·ε·Σ|w·x|` (the textbook bound on an f32 dot), plus the
/// absolute loss of subnormal products.
fn reference(w: &[f32], x: &[f32], acts: Acts) -> (f64, f64) {
    let n = x.len();
    let eps = f32::EPSILON as f64;
    let exact: f64 = w.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum();
    let mag: f64 = w
        .iter()
        .zip(x)
        .map(|(&a, &b)| (a as f64 * b as f64).abs())
        .sum();
    let tiny = n as f64 * f32::from_bits(1) as f64;
    let bound = match acts {
        Acts::F32 => n as f64 * eps * mag + tiny,
        Acts::Int8(blk) => {
            let wmax = w.iter().fold(0f64, |m, &v| m.max(v.abs() as f64));
            let mut quant = 0f64;
            let mut carried = 0f64;
            for (wb, xb) in w.chunks(blk).zip(x.chunks(blk)) {
                let amax = xb.iter().fold(0f32, |m, &v| m.max(v.abs()));
                // The scale the block's dense codes take: its maximum, or after a split what
                // is left (the rest of the block, or a remainder of the split-off elements at
                // the f32 resolution of the maximum).
                let kept = if blk == 256 {
                    split_off(xb)
                } else {
                    Vec::new()
                };
                let dense_max = if kept.is_empty() {
                    amax
                } else {
                    let rest = (0..blk)
                        .filter(|i| !kept.contains(i))
                        .fold(0f32, |m, i| m.max(xb[i].abs()));
                    rest.max(amax * f32::EPSILON)
                };
                let d = dense_max / 127.0;
                let step = if d > 0.0 && (1.0 / d).is_finite() {
                    d as f64 / 2.0
                } else {
                    dense_max as f64
                };
                let wsum: f64 = wb.iter().map(|&v| v.abs() as f64).sum();
                quant += wsum * step;
                // The dequantized activations the integer dot stands for, against the weight
                // magnitudes and (for the K-quant mins) the row's largest weight.
                let xsum: f64 = xb.iter().map(|&v| v.abs() as f64 + step).sum();
                carried += (wsum + wmax * blk as f64) * (amax as f64 + step) + wmax * xsum;
            }
            // The quantizer's `1/d` and `x·(1/d)` are f32: a code can land a rounding past the
            // half step, which the small relative margin on `quant` covers.
            quant * (1.0 + 1e-3) + n as f64 * eps * carried + tiny
        }
    };
    (exact, bound)
}

/// What one dtype's sweep found: how many elements were compared, and the largest
/// `|got − reference| / bound` over them (≤ 1 passes).
struct Sweep {
    elems: usize,
    worst: f64,
}

/// Check one dtype at every width, output count and row count on `be`: each prefill row bit for
/// bit equal to the same row run alone, and every value inside the reference bound. Panics with
/// the first offender.
fn sweep(be: &CpuBackend, dt: DType, reference_mode: bool) -> Sweep {
    let max_m = *ROWS.iter().max().unwrap();
    let mut s = Sweep {
        elems: 0,
        worst: 0.0,
    };
    for (wi, &in_f) in widths(dt).iter().enumerate() {
        let a = acts(dt, in_f, reference_mode);
        let xs: Vec<Vec<f32>> = (0..max_m).map(|r| act_row(r, in_f)).collect();
        for &out_f in OUT_F {
            let wbytes = weight(dt, in_f, out_f, 0x11 + (wi * 31 + out_f) as u32);
            let wvals = infr_testkit::dequant_oracle(dt, &wbytes);
            let wbuf = be
                .alloc(wbytes.len(), BufferUsage::Weights)
                .expect("alloc w");
            be.upload(wbuf.as_ref(), &wbytes).expect("upload w");
            let one = LinearRun::new(be, dt, 1, in_f, out_f);
            let single: Vec<Vec<f32>> = xs.iter().map(|x| one.run(wbuf.as_ref(), x)).collect();
            // Score the one-row results against the reference once; the prefill ones then only
            // have to match them bit for bit.
            for (r, (x, got)) in xs.iter().zip(&single).enumerate() {
                for (o, &g) in got.iter().enumerate() {
                    let (want, bound) = reference(&wvals[o * in_f..(o + 1) * in_f], x, a);
                    let err = (g as f64 - want).abs();
                    assert!(
                        err <= bound,
                        "{dt:?} in_f={in_f} out_f={out_f} row {r} (pattern {}) o={o}: \
                         one-row {g:e} vs reference {want:e}: error {err:e} over bound {bound:e}",
                        r % 8
                    );
                    s.worst = s.worst.max(if bound > 0.0 { err / bound } else { 0.0 });
                    s.elems += 1;
                }
            }
            for &m in ROWS.iter().filter(|&&m| m > 1) {
                let x: Vec<f32> = xs[..m].concat();
                let got = LinearRun::new(be, dt, m, in_f, out_f).run(wbuf.as_ref(), &x);
                for (r, want) in single[..m].iter().enumerate() {
                    for (o, w) in want.iter().enumerate() {
                        let g = got[r * out_f + o];
                        assert_eq!(
                            g.to_bits(),
                            w.to_bits(),
                            "{dt:?} in_f={in_f} out_f={out_f} m={m} row {r} (pattern {}) o={o}: \
                             prefill {g:e} != one-row {w:e}",
                            r % 8
                        );
                    }
                }
                s.elems += m * out_f;
            }
        }
    }
    s
}

fn every_dtype() -> Vec<DType> {
    FLOATS.iter().chain(WEIGHT_QUANTS).copied().collect()
}

/// The production kernels: every weight dtype's prefill route gives its decode route's bits.
#[test]
fn prefill_linear_matches_one_row_linear_bitwise_for_every_dtype() {
    let be = CpuBackend::new_with(Arc::new(Config::default()));
    for dt in every_dtype() {
        let s = sweep(&be, dt, false);
        eprintln!(
            "{dt:?}: {} values, worst error {:.3} of the bound",
            s.elems, s.worst
        );
    }
}

/// Reference mode (`kernels.cpu.reference`): the f32-dequant dot at every row count.
#[test]
fn reference_prefill_linear_matches_one_row_linear_bitwise_for_every_dtype() {
    let cfg = Config {
        kernels: KernelCfg {
            cpu: CpuCfg {
                reference: true,
                ..CpuCfg::default()
            },
            ..KernelCfg::default()
        },
        ..Config::default()
    };
    let be = CpuBackend::new_with(Arc::new(cfg));
    for dt in every_dtype() {
        let s = sweep(&be, dt, true);
        eprintln!(
            "reference {dt:?}: {} values, worst error {:.3} of the bound",
            s.elems, s.worst
        );
    }
}

/// The first token's row: a few massive-activation dimensions (two in one 256-element block, one
/// in another, none in the last two) over ordinary values, the shape transformer LMs give position 0.
/// Unsplit, each spike sets its block's int8 scale and the rest of the block rounds to 0 or ±1;
/// the production quantizer splits the spikes off ([`split_off`]) and quantizes the rest on its
/// own scale. Every 256-block weight dtype, as row 0 of a prefill beside ordinary rows and alone:
/// each output's error must be what quantizing the REST of each block at its own scale gives — a
/// statistical bound, six standard deviations of `Σ w·δ` with `δ` uniform over half a step,
/// plus the f32 arithmetic's share. The unsplit quantizer misses it, which
/// [`reference`]'s worst-case bound cannot show: its f32 term scales with the spikes.
#[test]
fn first_token_spikes_keep_the_rest_of_their_block() {
    let (in_f, out_f) = (1024usize, 16usize);
    let spikes = [(13usize, 310.0f32), (200, -185.0), (300, 95.0)];
    let row0: Vec<f32> = (0..in_f)
        .map(|i| {
            spikes
                .iter()
                .find(|s| s.0 == i)
                .map_or_else(|| uniform(0x5eed, i) * 0.5, |s| s.1)
        })
        .collect();
    let rows: Vec<Vec<f32>> = std::iter::once(row0.clone())
        .chain((1..4).map(|r| (0..in_f).map(|i| uniform(0x77 + r, i) * 0.5).collect()))
        .collect();
    // Each element's quantization step on the split quantizer: the scale of its block's rest.
    let step: Vec<f64> = row0
        .chunks(256)
        .flat_map(|b| {
            let kept = split_off(b);
            let rest = (0..256)
                .filter(|i| !kept.contains(i))
                .fold(0f32, |m, i| m.max(b[i].abs()));
            std::iter::repeat_n(rest as f64 / 127.0, 256)
        })
        .collect();
    assert!(
        row0.chunks(256).take(2).all(|b| !split_off(b).is_empty()),
        "the spikes do not split their blocks"
    );
    let be = CpuBackend::new_with(Arc::new(Config::default()));
    let mut checked = 0;
    for &dt in WEIGHT_QUANTS {
        if acts(dt, in_f, false) != Acts::Int8(256) {
            continue;
        }
        let wbytes = weight(dt, in_f, out_f, 0x3d);
        let wvals = infr_testkit::dequant_oracle(dt, &wbytes);
        let wbuf = be
            .alloc(wbytes.len(), BufferUsage::Weights)
            .expect("alloc w");
        be.upload(wbuf.as_ref(), &wbytes).expect("upload w");
        let alone = LinearRun::new(&be, dt, 1, in_f, out_f).run(wbuf.as_ref(), &row0);
        let batch =
            LinearRun::new(&be, dt, rows.len(), in_f, out_f).run(wbuf.as_ref(), &rows.concat());
        for o in 0..out_f {
            let w = &wvals[o * in_f..(o + 1) * in_f];
            let exact: f64 = w
                .iter()
                .zip(&row0)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let mag: f64 = w
                .iter()
                .zip(&row0)
                .map(|(&a, &b)| (a as f64 * b as f64).abs())
                .sum();
            let sigma = w
                .iter()
                .zip(&step)
                .map(|(&a, &s)| (a as f64 * s).powi(2) / 12.0)
                .sum::<f64>()
                .sqrt();
            let bound = 6.0 * sigma + 64.0 * f32::EPSILON as f64 * mag;
            let got = batch[o];
            let err = (got as f64 - exact).abs();
            assert!(
                err <= bound,
                "{dt:?} o={o}: {got:e} vs exact {exact:e}: error {err:e} over {bound:e} (sigma {sigma:e})"
            );
            assert_eq!(
                got.to_bits(),
                alone[o].to_bits(),
                "{dt:?} o={o}: row 0 of the prefill {got:e} != alone {:e}",
                alone[o]
            );
        }
        checked += 1;
    }
    assert!(
        checked >= 10,
        "only {checked} dtypes take 256-element int8 activations"
    );
}

/// Same property as [`first_token_spikes_keep_the_rest_of_their_block`] for the 32-element
/// activation path (`quantize_q8_32` / `Q8x32`: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `MXFP4`,
/// `NVFP4`, `Q2_0`, `PQ2_0`, `Q1_0`, `PQ1_0`, `PTQ1_0`, and non-256-multiple `Q8_0`): a spiked
/// 32-element block splits cleanly so the rest of the block keeps its own precision (tighter than
/// unsplit quantization), and row 0 of a multi-row prefill matches 1-row decode bit-identically.
#[test]
fn first_token_spikes_keep_the_rest_of_their_32_block() {
    // 640 = 5 * 128: whole blocks for 32-, 64- and 128-element formats, and not a multiple of 256
    // so Q8_0 exercises the 32-element path too.
    let (in_f, out_f) = (640usize, 16usize);
    let spikes = [(3usize, 310.0f32), (25, -185.0), (41, 95.0), (130, -240.0)];
    let row0: Vec<f32> = (0..in_f)
        .map(|i| {
            spikes
                .iter()
                .find(|s| s.0 == i)
                .map_or_else(|| uniform(0x5eed, i) * 0.5, |s| s.1)
        })
        .collect();
    let rows: Vec<Vec<f32>> = std::iter::once(row0.clone())
        .chain((1..4).map(|r| (0..in_f).map(|i| uniform(0x77 + r, i) * 0.5).collect()))
        .collect();
    let step: Vec<f64> = row0
        .chunks(32)
        .flat_map(|b| {
            let kept = split_off(b);
            let rest = (0..32)
                .filter(|i| !kept.contains(i))
                .fold(0f32, |m, i| m.max(b[i].abs()));
            std::iter::repeat_n(rest as f64 / 127.0, 32)
        })
        .collect();
    assert!(
        !split_off(&row0[0..32]).is_empty()
            && !split_off(&row0[32..64]).is_empty()
            && !split_off(&row0[128..160]).is_empty(),
        "the spikes do not split their 32-element blocks"
    );
    // Unsplit 32-block quantization of row0, to confirm the split actually improves accuracy.
    let row0_unsplit: Vec<f32> = row0
        .chunks(32)
        .flat_map(|b| {
            let amax = b.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = 1.0 / d;
            b.iter()
                .map(move |&v| (v * id).round().clamp(-127.0, 127.0) * d)
        })
        .collect();
    let be = CpuBackend::new_with(Arc::new(Config::default()));
    let mut checked = 0;
    for &dt in WEIGHT_QUANTS {
        if acts(dt, in_f, false) != Acts::Int8(32) {
            continue;
        }
        let wbytes = weight(dt, in_f, out_f, 0x3d);
        let wvals = infr_testkit::dequant_oracle(dt, &wbytes);
        let wbuf = be
            .alloc(wbytes.len(), BufferUsage::Weights)
            .expect("alloc w");
        be.upload(wbuf.as_ref(), &wbytes).expect("upload w");
        let alone = LinearRun::new(&be, dt, 1, in_f, out_f).run(wbuf.as_ref(), &row0);
        let batch =
            LinearRun::new(&be, dt, rows.len(), in_f, out_f).run(wbuf.as_ref(), &rows.concat());
        let mut unsplit_worse = 0usize;
        for o in 0..out_f {
            let w = &wvals[o * in_f..(o + 1) * in_f];
            let exact: f64 = w
                .iter()
                .zip(&row0)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let unsplit_dot: f64 = w
                .iter()
                .zip(&row0_unsplit)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let mag: f64 = w
                .iter()
                .zip(&row0)
                .map(|(&a, &b)| (a as f64 * b as f64).abs())
                .sum();
            let sigma = w
                .iter()
                .zip(&step)
                .map(|(&a, &s)| (a as f64 * s).powi(2) / 12.0)
                .sum::<f64>()
                .sqrt();
            let bound = 6.0 * sigma + 64.0 * f32::EPSILON as f64 * mag;
            let got = batch[o];
            let err = (got as f64 - exact).abs();
            let unsplit_err = (unsplit_dot - exact).abs();
            if unsplit_err > bound {
                unsplit_worse += 1;
            }
            assert!(
                err <= bound,
                "{dt:?} o={o}: {got:e} vs exact {exact:e}: error {err:e} over {bound:e} (sigma {sigma:e})"
            );
            assert_eq!(
                got.to_bits(),
                alone[o].to_bits(),
                "{dt:?} o={o}: row 0 of the prefill {got:e} != alone {:e}",
                alone[o]
            );
        }
        assert!(
            unsplit_worse > 0,
            "{dt:?}: unsplit error never exceeded the split bound"
        );
        checked += 1;
    }
    assert!(
        checked >= 13,
        "only {checked} dtypes take 32-element int8 activations at width {in_f}"
    );
}

struct MemIo {
    bytes: Vec<u8>,
}

impl BlockIo for MemIo {
    fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> infr_core::error::Result<()> {
        let mut at = 0;
        for e in &desc.extents {
            let o = e.offset as usize;
            dst[at..at + e.len].copy_from_slice(&self.bytes[o..o + e.len]);
            at += e.len;
        }
        Ok(())
    }
}

/// Output feature count >= `MIN_PAGED_BYTES` with `out_f % 8 == 3` so both packed/tiled 8-row
/// groups and remainder/tail rows run.
fn paged_out_f(dt: DType, in_f: usize) -> usize {
    let row_bytes = infr_gguf::nbytes(dt, in_f);
    let min_rows = MIN_PAGED_BYTES.div_ceil(row_bytes).max(11);
    min_rows + ((11 - (min_rows % 8)) % 8)
}

/// Build and run a two-weight `Op::Linear` graph on `be` using either resident or paged weights,
/// returning `(y0, y1)` concatenated.
fn run_two_linears(
    be: &CpuBackend,
    dt: DType,
    dims: [usize; 3],
    pairs: [(&[f32], &dyn Buffer); 2],
) -> Vec<f32> {
    let [m, in_f, out_f] = dims;
    let [(x0, w0), (x1, w1)] = pairs;
    let mut g = Graph::new();
    let x0_id = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let x1_id = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let w0_id = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
    let w1_id = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
    let y0_id = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    let y1_id = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: x0_id,
        weight: w0_id,
        dst: y0_id,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: x1_id,
        weight: w1_id,
        dst: y1_id,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let plan = be.compile(&g).expect("compile");
    let bx0 = be
        .alloc(m * in_f * 4, BufferUsage::Activations)
        .expect("alloc x0");
    let bx1 = be
        .alloc(m * in_f * 4, BufferUsage::Activations)
        .expect("alloc x1");
    let by0 = be
        .alloc(m * out_f * 4, BufferUsage::Readback)
        .expect("alloc y0");
    let by1 = be
        .alloc(m * out_f * 4, BufferUsage::Readback)
        .expect("alloc y1");
    be.upload(bx0.as_ref(), bytemuck::cast_slice(x0))
        .expect("upload x0");
    be.upload(bx1.as_ref(), bytemuck::cast_slice(x1))
        .expect("upload x1");
    let mut binds = Bindings::new();
    binds.bind(x0_id, bx0.as_ref());
    binds.bind(x1_id, bx1.as_ref());
    binds.bind(w0_id, w0);
    binds.bind(w1_id, w1);
    binds.bind(y0_id, by0.as_ref());
    binds.bind(y1_id, by1.as_ref());
    be.execute(plan.as_ref(), &binds).expect("execute");
    let mut out = vec![0f32; 2 * m * out_f];
    be.download(
        by0.as_ref(),
        bytemuck::cast_slice_mut(&mut out[..m * out_f]),
    )
    .expect("download y0");
    be.download(
        by1.as_ref(),
        bytemuck::cast_slice_mut(&mut out[m * out_f..]),
    )
    .expect("download y1");
    out
}

/// `Op::Linear` on host-paged weights (`CpuBackend::paged_weight`, `PagedWeights`) matches
/// resident weights bit for bit (`to_bits()`) across representative dtypes (`F32`, `F16`, `Q4_0`,
/// `Q8_0` 256- and 32-block, `Q4_K`, `Q6_K`), single-row (`rows = 1`) and batched (`rows = 9`),
/// and thread counts (`1` vs `4`), with active pager eviction between the two weights.
#[test]
fn paged_linear_matches_resident_bitwise_across_dtypes_rows_and_threads() {
    let cases = [
        (DType::F32, 512usize),
        (DType::F16, 512),
        (DType::Q4_0, 512),
        (DType::Q8_0, 512),
        (DType::Q8_0, 288),
        (DType::Q4K, 512),
        (DType::Q6K, 512),
    ];
    for (ci, &(dt, in_f)) in cases.iter().enumerate() {
        let out_f = paged_out_f(dt, in_f);
        let w0_bytes = weight(dt, in_f, out_f, 0x41 + ci as u32 * 2);
        let w1_bytes = weight(dt, in_f, out_f, 0x42 + ci as u32 * 2);
        let slot_bytes = w0_bytes.len();
        assert_eq!(slot_bytes, w1_bytes.len());
        assert!(
            slot_bytes >= MIN_PAGED_BYTES,
            "{dt:?} in_f={in_f}: {slot_bytes} < MIN_PAGED_BYTES"
        );
        let mut file = Vec::with_capacity(2 * slot_bytes);
        file.extend_from_slice(&w0_bytes);
        file.extend_from_slice(&w1_bytes);
        let io = Arc::new(MemIo { bytes: file });
        let pageables = [
            Pageable {
                nbytes: slot_bytes,
                reads: Reads::Whole,
            },
            Pageable {
                nbytes: slot_bytes,
                reads: Reads::Whole,
            },
        ];
        // One slot for two weights forces eviction on every op transition.
        let plans = plan_pools(slot_bytes, &pageables);
        assert_eq!(plans.len(), 1, "{dt:?}: expected one pool");
        assert_eq!(plans[0].n_slots, 1, "{dt:?}: expected one slot");

        let res_be = CpuBackend::new_with(Arc::new(Config::default()));
        let w0_res = res_be
            .alloc(slot_bytes, BufferUsage::Weights)
            .expect("alloc res w0");
        let w1_res = res_be
            .alloc(slot_bytes, BufferUsage::Weights)
            .expect("alloc res w1");
        res_be
            .upload(w0_res.as_ref(), &w0_bytes)
            .expect("upload w0");
        res_be
            .upload(w1_res.as_ref(), &w1_bytes)
            .expect("upload w1");

        for m in [1usize, 9] {
            let x0: Vec<f32> = (0..m).flat_map(|r| act_row(r, in_f)).collect();
            let x1: Vec<f32> = (0..m).flat_map(|r| act_row(r + 3, in_f)).collect();
            let want = run_two_linears(
                &res_be,
                dt,
                [m, in_f, out_f],
                [(&x0, w0_res.as_ref()), (&x1, w1_res.as_ref())],
            );
            assert!(
                want.iter().any(|&v| v != 0.0) && want.iter().all(|v| v.is_finite()),
                "{dt:?} in_f={in_f} m={m}: unexpected resident output"
            );

            for threads in [1usize, 4] {
                let store =
                    Arc::new(PagedWeights::new(&plans, io.clone(), None).expect("paged store"));
                let id0 = store
                    .register(&[(0, slot_bytes)])
                    .expect("reg w0")
                    .expect("paged w0");
                let id1 = store
                    .register(&[(slot_bytes as u64, slot_bytes)])
                    .expect("reg w1")
                    .expect("paged w1");
                let be = CpuBackend::new_with(Arc::new(Config::default()));
                let w0_paged = be.paged_weight(store.clone(), id0, slot_bytes);
                let w1_paged = be.paged_weight(store.clone(), id1, slot_bytes);
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("rayon pool");
                pool.install(|| {
                    for pass in 0..2 {
                        let got = run_two_linears(
                            &be,
                            dt,
                            [m, in_f, out_f],
                            [(&x0, w0_paged.as_ref()), (&x1, w1_paged.as_ref())],
                        );
                        assert_eq!(
                            be.pool_threads(),
                            Some(threads),
                            "{dt:?} in_f={in_f} m={m} threads={threads}: pool size mismatch"
                        );
                        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
                            assert_eq!(
                                g.to_bits(),
                                w.to_bits(),
                                "{dt:?} in_f={in_f} m={m} threads={threads} pass={pass} idx={idx}: \
                                 paged {g:e} ({:#010x}) != resident {w:e} ({:#010x})",
                                g.to_bits(),
                                w.to_bits()
                            );
                        }
                    }
                });
                let evictions: u64 = store
                    .pool_stats()
                    .iter()
                    .map(|p| p.stats.pager.evictions)
                    .sum();
                assert!(
                    evictions > 0,
                    "{dt:?} in_f={in_f} m={m} threads={threads}: pager never evicted"
                );
            }
        }
    }
}
