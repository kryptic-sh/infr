//! Bit identity of the modelled int8 orders: every `native_mmv_mrow` build whose row states an
//! int8 order, and the block sums of `quant_q8` and `quant_q8_lo`.
//!
//! **The GEMVs.** Each build runs on what the real `quant_q8` makes of activations that are not
//! its fixed points, so the block terms and their sums round; a format with no block minimum runs
//! a second set too, with an outlier in each row ([`input_sets`]). The host value is computed from
//! the codes, scales and sums read back from that run, so the quantizer's own order is not judged
//! here, in the lanes and the form the dispatch filed ([`int8_dot_in_form`]). Every output must
//! equal it bit for bit, and on each input set by itself every other candidate must differ from
//! the GPU on some output: each other form of the block term ([`candidates`]; for a 2-bit format,
//! each but the one that is the filed computation written another way, [`others`]), each other
//! lane count and tree, and the filed order over a weight with one code shifted in its bytes. A
//! candidate that matches as well as the filed order means the inputs do not tell the two apart.
//!
//! **The quantizers.** `quant_q8` scales by an f32 `amax / 127`, so its products round and its
//! subgroup add's order shows in the f16 `sact`: the test holds it to the emulation's quantizer
//! summing in the tree a subgroup add combines in ([`adjacent_tree`]), not in the element order
//! [`emulate::quantize`] sums in, on blocks where the two store different f16 values, and, on a
//! device with a reading ([`int8_reading`]), in the order that reading declares. `quant_q8_lo`
//! scales by an f16 (but for a block whose scale is past f16's range, which `f16_read_ceil`
//! leaves unrounded), which makes every product and partial sum exact, so its `sact` and `slo`
//! are one value in every order and are held to the emulation.
//!
//! The tree of a subgroup add is the driver's, so what depends on it runs only on a device whose
//! tree is measured ([`measures_subgroup_tree`]). The form of a block's term is the driver's too:
//! on such a device with no reading of it ([`int8_reading`]) the GEMV test declares nothing,
//! scores the source's form and prints the candidates that match, without counting the build as
//! run. Where the GEMV test or the `quant_q8` test neither checks nor reads anything,
//! [`on_nothing_checked`] says whether that is a skip or a failure.

use super::direct::{down, down_f32, open_op, record, up, up_f32, zeros};
use super::elementwise::{backend, device_of, edited};
use super::int8::{candidates, exact_and_mag, halves, has_min, tensor_bytes, weight_bytes};
use super::moe::{Stored, block_scale, quant_bufs, stored};
use super::{Lcg, X_DECADES};
use crate::VulkanBackend;
use crate::precision::{
    Q8_PLAIN, RADV_RDNA2, int8_reading, measures_subgroup_tree, subgroup_tree_generation,
};
use crate::precision_table::{TABLE, check_tag, row_of};
use crate::recorder::{MmvO4, mmv_mrow_variant};
use crate::tuning::{DeviceFacts, driver_name};
use ash::vk;
use half::f16;
use infr_core::backend::BufferUsage;
use infr_core::emulate::order::{
    BlockSum, BlockTerm, Form, Int8Order, Lanes, ReduceOrder, WBlock, adjacent_tree, block_terms,
    decode, halving_tree, int8_dot_in_form,
};
use infr_core::emulate::{self, BLOCK, Quantized};
use infr_core::precision::{Int8Quant, Int8Variant, MinSum, Precision, Weight};
use infr_core::tensor::DType;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::LazyLock;

/// The weight formats whose `native_mmv_mrow` builds have a stated order.
const FORMATS: [DType; 7] = [
    DType::Q2_0,
    DType::Pq2_0,
    DType::Q4_0,
    DType::Q5_0,
    DType::Q8_0,
    DType::Q4K,
    DType::Q6K,
];

/// The input widths, whole super-blocks of every format. The shorter has more blocks than the
/// four-output build has lanes and fewer than the two-output build has, so some of the latter's
/// lanes sit idle; the longer has more than both, and a multiple of neither.
const WIDTHS: [usize; 2] = [1536, 6400];

/// Output columns: odd, so the last workgroup of either build has a tail.
const OUTS: usize = 129;

// ─── the builds ───────────────────────────────────────────────────────────────────────────────

/// One `native_mmv_mrow` build and how to dispatch it.
struct Build {
    dtype: DType,
    res: bool,
    all_widths: bool,
    packed_meta: bool,
    m1_decode: bool,
    /// The row counts that pick it.
    rows: BTreeSet<usize>,
}

/// Every build the recorder can pick for [`FORMATS`] that it declares an order for, by stem.
fn builds() -> BTreeMap<&'static str, Build> {
    let vk = infr_core::config::VulkanCfg::default();
    let mut out = BTreeMap::new();
    for dtype in FORMATS {
        for knobs in 0..8u32 {
            let (packed_meta, all_widths) = (knobs & 1 == 0, knobs & 2 != 0);
            let m1_decode = knobs & 4 != 0;
            for (rows, res) in (1..=16).flat_map(|r| [(r, false), (r, true)]) {
                let o4 = MmvO4 {
                    max_in_f: 0,
                    all_widths,
                    q4k_packed_meta: packed_meta,
                    m1_decode,
                };
                let Some((stem, ..)) = mmv_mrow_variant(&vk, dtype, rows, WIDTHS[0], res, o4)
                else {
                    continue;
                };
                out.entry(stem)
                    .or_insert_with(|| Build {
                        dtype,
                        res,
                        all_widths,
                        packed_meta,
                        m1_decode,
                        rows: BTreeSet::new(),
                    })
                    .rows
                    .insert(rows);
            }
        }
    }
    out
}

/// The fewest and the most rows that pick `b`.
fn row_counts(b: &Build) -> BTreeSet<usize> {
    b.rows
        .first()
        .into_iter()
        .chain(b.rows.last())
        .copied()
        .collect()
}

/// The order the table states for `stem`.
fn stated(stem: &str) -> Int8Order {
    let row = row_of(TABLE, stem).unwrap_or_else(|e| panic!("{e}"));
    let Some(order) = row.order_of(stem) else {
        panic!("`{stem}`'s row states no int8 order");
    };
    order
}

// ─── the inputs and the host values ───────────────────────────────────────────────────────────

/// One case's operands, the same for every build of a format at a shape.
struct Operands {
    x: Vec<f32>,
    w_bytes: Vec<u8>,
    w: Vec<WBlock>,
    /// `rows × OUTS`, one value per row and output.
    residual: Vec<f32>,
}

/// How many times the largest other magnitude of its block an outlier is.
const OUTLIER: f32 = 4000.0;

/// The input sets of `dtype`'s cases, by whether each activation row holds an outlier. A format
/// with a block minimum takes none: an outlier block's stored sum can be past f16's range, an
/// infinity, which the minimum term would read.
fn input_sets(dtype: DType) -> &'static [bool] {
    if has_min(dtype) {
        &[false]
    } else {
        &[false, true]
    }
}

/// Whether `dtype`'s weights are in the 2-bit codec of `Q2_0`.
fn two_bit(dtype: DType) -> bool {
    matches!(dtype, DType::Q2_0 | DType::Pq2_0)
}

/// One case's operands. With `outlier`, one element of one block of each activation row is
/// [`OUTLIER`] times the largest other magnitude of its block.
fn operands(dtype: DType, rows: usize, k: usize, outlier: bool) -> Operands {
    let seed = (rows * 131 + k * 7) as u64 ^ ((dtype as u64) << 32) ^ (u64::from(outlier) << 48);
    let mut rng = Lcg::new(seed);
    let mut x: Vec<f32> = (0..rows * k).map(|_| rng.value(false, X_DECADES)).collect();
    for row in x.chunks_mut(k) {
        for blk in row.chunks_mut(BLOCK).step_by(ALIGNED) {
            let a = rng.value(true, X_DECADES);
            blk.iter_mut()
                .for_each(|v| *v = a * (1.0 - 0.3 * (rng.bits() % 1024) as f32 / 1024.0));
        }
    }
    if outlier {
        for (r, row) in x.chunks_mut(k).enumerate() {
            let b = (r * 7 + 3) % (k / BLOCK);
            let lane = (r * 5 + 1) % BLOCK;
            let blk = &mut row[b * BLOCK..(b + 1) * BLOCK];
            blk[lane] = 0.0;
            let others = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            blk[lane] = OUTLIER * others * if r % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let residual = (0..rows * OUTS)
        .map(|_| rng.value(false, X_DECADES))
        .collect();
    let mut w_bytes = weight_bytes(dtype, OUTS * k, seed as u32 ^ 0x5eed);
    align_weight(dtype, &mut w_bytes, k);
    let w = decode(dtype, &w_bytes);
    if two_bit(dtype) {
        let codes: BTreeSet<i8> = w.iter().flat_map(|b| b.q).collect();
        assert_eq!(codes, BTreeSet::from([-1, 0, 1, 2]), "{dtype:?}: codes");
        let scales: BTreeSet<u32> = w.iter().map(|b| b.s[0].to_bits()).collect();
        assert!(scales.len() > 1, "{dtype:?}: one block scale");
    }
    Operands {
        x,
        w_bytes,
        w,
        residual,
    }
}

/// Every [`ALIGNED`]th block of a row has activations of one sign and near its largest
/// magnitude, and, in the formats of [`align_weight`], codes near the most negative.
const ALIGNED: usize = 5;

/// Give the aligned blocks of a Q4_0 or Q5_0 weight of rows of `k` their two most negative codes,
/// so that their integer dots are large: with their narrow codes a random block's dot is small
/// enough that its product with the activation scale is exact, and reassociating the scaled dot
/// then changes no output.
fn align_weight(dtype: DType, bytes: &mut [u8], k: usize) {
    // The bytes of a block ahead of its `qs`: the scale, and Q5_0's fifth-bit plane.
    let head = match dtype {
        DType::Q4_0 => 2,
        DType::Q5_0 => 6,
        _ => return,
    };
    let (_, bpb) = infr_gguf::block_layout(dtype);
    for row in bytes.chunks_mut(k / BLOCK * bpb) {
        for blk in row.chunks_mut(bpb).step_by(ALIGNED) {
            blk[2..head].fill(0);
            blk[head..].iter_mut().for_each(|b| *b &= 0x11);
        }
    }
}

/// A tree over lane partials.
pub(super) type Tree = fn(Vec<f32>) -> f32;

fn in_turn(v: Vec<f32>) -> f32 {
    v.into_iter().fold(0.0, |a, b| a + b)
}

pub(super) const TREES: [(&str, Tree); 3] = [
    ("adjacent tree", adjacent_tree),
    ("halving tree", halving_tree),
    ("lanes in turn", in_turn),
];

/// The lane counts a build could take.
const LANE_COUNTS: [usize; 3] = [16, 32, 64];

/// One other way a conforming driver or a wrong model could sum an output.
enum Other {
    /// The filed lanes and tree, the term in another form.
    Form(Form),
    /// The filed form over the lane count at this index of [`LANE_COUNTS`], or another tree.
    Lanes(usize, Tree),
    /// One accumulator over every block.
    Sequential,
}

/// Every candidate but `order` with its term in `form`, by name.
fn others(order: Int8Order, form: Form, dtype: DType) -> Vec<(String, Other)> {
    // `s` and `dA` are f16, so `s·dA` is exact (at most 22 significant bits), and a 2-bit block's
    // dot is under 2^13 in magnitude, so `dA·I` is exact too. `(s·dA)·I` and `s·(dA·I)` then
    // each round once, the same exact product: the two forms are one computation.
    let computed = |f: Form| match f {
        Form::MinAfterDotFirst if two_bit(dtype) => Form::MinAfter,
        f => f,
    };
    let mut out: Vec<(String, Other)> = candidates(order.term, has_min(dtype))
        .iter()
        .filter(|&&(_, other)| computed(other) != computed(form))
        .map(|&(name, other)| (name.to_string(), Other::Form(other)))
        .collect();
    for (at, n) in LANE_COUNTS.into_iter().enumerate() {
        for (i, (name, tree)) in TREES.into_iter().enumerate() {
            if !(order.lanes == Lanes::Strided(n) && i == 0) {
                out.push((format!("{n} lanes, {name}"), Other::Lanes(at, tree)));
            }
        }
    }
    out.push(("one accumulator".into(), Other::Sequential));
    out
}

/// Each lane's sum of `terms` in `form`, lane `l` of `n` adding blocks `l, l + n, ..`.
fn lane_sums(n: usize, form: Form, terms: &[BlockTerm]) -> Vec<f32> {
    (0..n)
        .map(|l| {
            let lane = terms.iter().skip(l).step_by(n);
            lane.fold(0.0, |acc, t| form.add(acc, t))
        })
        .collect()
}

/// `other`'s output, `sums` being the [`lane_sums`] of each of [`LANE_COUNTS`] in the filed form.
fn value(
    order: Int8Order,
    form: Form,
    other: &Other,
    terms: &[BlockTerm],
    sums: &[Vec<f32>],
) -> f32 {
    match *other {
        Other::Form(other) => int8_dot_in_form(order.lanes, other, terms),
        Other::Lanes(at, tree) => tree(sums[at].clone()),
        Other::Sequential => int8_dot_in_form(Lanes::Sequential, form, terms),
    }
}

/// The candidate that is the filed order over a weight with one code shifted.
const SHIFTED_CODE: &str = "one weight code shifted";

/// For each element of a format block, a weight bit, as `(byte, bit)`.
type CodeBits = Vec<(usize, u8)>;

/// [`code_bits`] of each of [`FORMATS`].
static CODE_BITS: LazyLock<Vec<(DType, CodeBits)>> =
    LazyLock::new(|| FORMATS.map(|dtype| (dtype, code_bits(dtype))).into());

/// For each element of a format block of `dtype`, the weight bit, as `(byte, bit)`, whose flip
/// shifts that element's code by one and no other code.
fn code_bits(dtype: DType) -> CodeBits {
    let (epb, bpb) = infr_gguf::block_layout(dtype);
    let zero = vec![0u8; bpb];
    let base = decode(dtype, &zero);
    let mut out = vec![None; epb];
    for (byte, bit) in (0..bpb).flat_map(|byte| (0..8).map(move |bit| (byte, bit))) {
        let mut flipped = zero.clone();
        flipped[byte] ^= 1 << bit;
        let moved: Vec<(usize, i32)> = decode(dtype, &flipped)
            .iter()
            .zip(&base)
            .flat_map(|(a, b)| (0..BLOCK).map(move |e| i32::from(a.q[e]) - i32::from(b.q[e])))
            .enumerate()
            .filter(|&(_, d)| d != 0)
            .collect();
        if let [(e, -1 | 1)] = moved[..] {
            out[e] = Some((byte, bit));
        }
    }
    out.into_iter()
        .map(|at| at.expect("every element has a bit that shifts its code by one"))
        .collect()
}

/// Of each 16-element half of the codes `codes`, the first element with the smallest nonzero
/// magnitude. A half shares one `s` and one `dA`, so no other element of it moves an output less.
fn least_codes(codes: &[i8]) -> Vec<usize> {
    codes
        .chunks(BLOCK / 2)
        .enumerate()
        .filter_map(|(h, half)| {
            (0..half.len())
                .filter(|&e| half[e] != 0)
                .min_by_key(|&e| half[e].unsigned_abs())
                .map(|e| h * BLOCK / 2 + e)
        })
        .collect()
}

/// `terms`, of the quantized row `q` against the weight row `w` of the format blocks `bytes`,
/// with one weight code shifted by one in the bytes ([`code_bits`]) and its block decoded again:
/// the code whose shift moves the output least, by a nonzero `s·dA·(activation code)`, out of
/// `least`, `q`'s [`least_codes`].
///
/// This control is thinnest on the outlier input set, on Q8_0's and Q6_K's builds, with a
/// residual or without: the outlier makes the sums so large that the smallest shift shows on few
/// outputs. A changed seed or width can leave a build none.
fn shift_code(
    dtype: DType,
    q: &Quantized,
    least: &[usize],
    (w, bytes): (&[WBlock], &[u8]),
    min: Option<MinSum>,
    terms: &[BlockTerm],
) -> Vec<BlockTerm> {
    let moves = |&e: &usize| {
        let (b, half) = (e / BLOCK, e % BLOCK / 16);
        (q.dact[b] * w[b].s[half] * f32::from(q.codes[e])).abs()
    };
    let e = least
        .iter()
        .copied()
        .filter(|e| moves(e) > 0.0)
        .min_by(|a, b| moves(a).total_cmp(&moves(b)))
        .expect("a nonzero product to shift a code of");
    let (epb, bpb) = infr_gguf::block_layout(dtype);
    let mut block = bytes[e / epb * bpb..][..bpb].to_vec();
    let (_, bits) = CODE_BITS
        .iter()
        .find(|(of, _)| *of == dtype)
        .expect("a format of this module");
    let (byte, bit) = bits[e % epb];
    block[byte] ^= 1 << bit;
    let shifted = decode(dtype, &block);
    // The format block's 32-element blocks, as a row of their own.
    let (first, n) = (e / epb * shifted.len(), shifted.len());
    let row = Quantized {
        codes: q.codes[first * BLOCK..][..n * BLOCK].to_vec(),
        dact: q.dact[first..][..n].to_vec(),
        sact: q.sact[first..][..n].to_vec(),
        sum: Vec::new(),
        hres: Vec::new(),
        qlo: Vec::new(),
        slo: Vec::new(),
    };
    let mut out = terms.to_vec();
    let planted = block_terms(&row, &shifted, min).unwrap_or_else(|e| panic!("{e}"));
    out[first..][..n].copy_from_slice(&planted);
    out
}

/// What the outputs of one stem's cases showed.
#[derive(Default)]
struct Tally {
    outputs: usize,
    /// Dot products whose f32 sum in the filed order is not the exact one.
    rounded: usize,
    /// Outputs that differ from the filed order, and the first of them.
    differ: usize,
    first: Option<String>,
    /// Per other candidate, the outputs that differ from it.
    others: BTreeMap<String, usize>,
}

impl Tally {
    /// Score `got` (`rows × OUTS`) against the quantized rows `q` and the weight `w`, decoded
    /// from `w_bytes`, in `order` and every other candidate, the filed term in `form`, `residual`
    /// added after the sum.
    #[expect(
        clippy::too_many_arguments,
        reason = "one run's order, operands and output, which only this scores"
    )]
    fn add(
        &mut self,
        order: Int8Order,
        form: Form,
        dtype: DType,
        min: Option<MinSum>,
        q: &[Quantized],
        w: &[WBlock],
        w_bytes: &[u8],
        residual: Option<&[f32]>,
        got: &[f32],
    ) {
        let others = others(order, form, dtype);
        let nb = w.len() / OUTS;
        assert_eq!(got.len(), q.len() * OUTS);
        for (r, q) in q.iter().enumerate() {
            let least = least_codes(&q.codes);
            let rows = w.chunks(nb).zip(w_bytes.chunks(w_bytes.len() / OUTS));
            for (o, (wr, row)) in rows.enumerate() {
                let terms = block_terms(q, wr, min).unwrap_or_else(|e| panic!("{e}"));
                let add = |v: f32| residual.map_or(v, |res| res[r * OUTS + o] + v);
                let sum = int8_dot_in_form(order.lanes, form, &terms);
                let (exact, _) = exact_and_mag(&terms, halves(dtype));
                let (host, gpu) = (add(sum), got[r * OUTS + o]);
                self.outputs += 1;
                self.rounded += usize::from(f64::from(sum) != exact);
                if host.to_bits() != gpu.to_bits() {
                    self.differ += 1;
                    self.first.get_or_insert_with(|| {
                        format!("row {r} output {o}: got {gpu:?}, the order gives {host:?}")
                    });
                }
                let planted = shift_code(dtype, q, &least, (wr, row), min, &terms);
                let shifted = add(int8_dot_in_form(order.lanes, form, &planted));
                *self.others.entry(SHIFTED_CODE.into()).or_default() +=
                    usize::from(shifted.to_bits() != gpu.to_bits());
                let sums = LANE_COUNTS.map(|n| lane_sums(n, form, &terms));
                for (name, other) in &others {
                    let v = add(value(order, form, other, &terms, &sums));
                    *self.others.entry(name.clone()).or_default() +=
                        usize::from(v.to_bits() != gpu.to_bits());
                }
            }
        }
    }

    /// The candidates that matched every output.
    fn indistinct(&self) -> Vec<&str> {
        self.others
            .iter()
            .filter(|&(_, &d)| d == 0)
            .map(|(name, _)| name.as_str())
            .collect()
    }

    fn verdict(&self) -> Result<(), String> {
        if let Some(first) = &self.first {
            return Err(format!(
                "{} of {} outputs differ from the filed order, first {first}; candidates matching \
                 every output: {:?}",
                self.differ,
                self.outputs,
                self.indistinct()
            ));
        }
        if self.rounded * 2 <= self.outputs {
            return Err(format!(
                "only {} of {} sums round, so the inputs say nothing of order",
                self.rounded, self.outputs
            ));
        }
        let indistinct = self.indistinct();
        if !indistinct.is_empty() {
            return Err(format!(
                "also matched on every output: {}",
                indistinct.join("; ")
            ));
        }
        Ok(())
    }
}

/// A quantizer run's rows as a kernel reads them: codes, f16 scales and f16 block sums.
fn as_read(s: &Stored, rows: usize, k: usize) -> Vec<Quantized> {
    let nblk = k / BLOCK;
    let wide = |v: &[u16]| v.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    (0..rows)
        .map(|r| Quantized {
            codes: s.codes[r * k..(r + 1) * k].to_vec(),
            dact: wide(&s.dact[r * nblk..(r + 1) * nblk]),
            sact: wide(&s.sact[r * nblk..(r + 1) * nblk]),
            sum: Vec::new(),
            hres: Vec::new(),
            qlo: Vec::new(),
            slo: Vec::new(),
        })
        .collect()
}

// ─── the GEMVs ────────────────────────────────────────────────────────────────────────────────

/// The width an unpinned compute pipeline of the GEMVs' 64 threads runs at on `be`'s driver:
/// `wave64_probe` widened to that workgroup, writing `gl_SubgroupSize`. A probe of the driver's
/// pick, not read from the GEMV's own pipeline.
fn unpinned_width(be: &VulkanBackend) -> u32 {
    let spv = edited(
        "wave64_probe",
        &[
            ("local_size_x = 32,", "local_size_x = 64,"),
            ("= subgroupAdd(1u);", "= gl_SubgroupSize;"),
        ],
    );
    let kernel = be.kernel("wave64_probe_width_planted", &spv, 1, 0);
    let out = be
        .run_kernel(kernel, &[], 64 * 3, &[], 1)
        .expect("run the width probe");
    out[1].to_bits()
}

/// What one build's cases showed.
struct Ran {
    /// One per input set ([`input_sets`]), by its name.
    tallies: Vec<(&'static str, Tally)>,
    /// Whether the dispatches declared an order, which the tallies then hold them to.
    declared: bool,
    device: String,
}

/// The `(k, rows)` of `b`'s cases.
fn shapes(b: &Build) -> impl Iterator<Item = (usize, usize)> + '_ {
    WIDTHS
        .into_iter()
        .flat_map(move |k| row_counts(b).into_iter().map(move |rows| (k, rows)))
}

/// The name of the input set with an outlier in each row, or of the one without.
fn set_name(outlier: bool) -> &'static str {
    if outlier { "outlier" } else { "rounding" }
}

/// Run `stem`'s cases on this device into a [`Tally`] per input set, or why they were skipped.
fn run_build(stem: &'static str, b: &Build) -> Result<Result<Ran, String>, String> {
    let flag = |on: bool| if on { "true" } else { "false" };
    let tune = [
        ("mmv_mrow.o4_all_widths", flag(b.all_widths)),
        ("mmv_mrow.o4_max_in_f", "0"),
        ("mmv_mrow.q4k_packed_meta", flag(b.packed_meta)),
        ("mmv_mrow.m1_decode", flag(b.m1_decode)),
    ];
    let Some(be) = backend(&tune) else {
        return Ok(Err("no Vulkan device".into()));
    };
    if !be.caps().i8_dot {
        return Ok(Err("no accelerated packed int8 dot".into()));
    }
    open_op(&be);
    let facts = &be.tuning_report().device;
    if !measures_subgroup_tree(facts) {
        return Ok(Err("the device's subgroup tree is not measured".into()));
    }
    let declared = int8_reading(facts).is_some();
    let mut tallies = Vec::new();
    for &outlier in input_sets(b.dtype) {
        let mut tally = Tally::default();
        for (k, rows) in shapes(b) {
            let op = operands(b.dtype, rows, k, outlier);
            let bx = up_f32(&be, &op.x, BufferUsage::Activations);
            let bw = up(&be, &tensor_bytes(&[], &op.w_bytes), BufferUsage::Weights);
            let addr = bw.device_addr().ok_or("the weight has no device address")?;
            let bufs = quant_bufs(&be, rows, k);
            let br = b
                .res
                .then(|| up_f32(&be, &op.residual, BufferUsage::Activations));
            let y = zeros(&be, rows * OUTS * 4);
            let (recorded, grids) = crate::recorder::capture_test_grids(|| {
                record(&be, |rec| {
                    let [qa, dact, sact, _] = bufs.each_ref().map(|q| q.as_ref());
                    rec.quant_q8(bx.as_ref(), qa, dact, sact, rows, k);
                    rec.linear_mmv_mrow_at(
                        b.dtype,
                        addr,
                        0,
                        qa,
                        dact,
                        sact,
                        br.as_deref(),
                        y.as_ref(),
                        rows,
                        k,
                        OUTS,
                    );
                    Ok(())
                })
            });
            recorded?;
            let ran: BTreeSet<&str> = grids.iter().map(|(kernel, _)| *kernel).collect();
            if ran != BTreeSet::from(["quant_q8", stem]) {
                return Err(format!("dispatched {ran:?}"));
            }
            let tags = be.precision_log().tags();
            let tag = tags
                .iter()
                .rfind(|t| t.kernel == stem)
                .ok_or("no tag was filed")?;
            check_tag(tag)?;
            let (order, form) = match tag.order {
                Some(ReduceOrder::Int8Lanes { order, form, .. }) if declared => (order, form),
                None if !declared => (stated(stem), stated(stem).term.form()),
                other => return Err(format!("the dispatch filed {other:?}")),
            };
            if order != stated(stem) {
                return Err(format!("the dispatch filed {order:?}, not the row's order"));
            }
            let Some(Precision::Linear {
                weight: Weight::Int8Codes { min },
                ..
            }) = tag.prec
            else {
                return Err(format!("the dispatch declared {:?}", tag.prec));
            };
            let q = as_read(&stored(&be, &bufs, rows, k, false), rows, k);
            tally.add(
                order,
                form,
                b.dtype,
                has_min(b.dtype).then_some(min),
                &q,
                &op.w,
                &op.w_bytes,
                b.res.then_some(op.residual.as_slice()),
                &down_f32(&be, y.as_ref(), rows * OUTS),
            );
        }
        tallies.push((set_name(outlier), tally));
    }
    let device = format!("{}, {} lanes", device_of(&be), unpinned_width(&be));
    Ok(Ok(Ran {
        tallies,
        declared,
        device,
    }))
}

/// A test of this module that can check or read nothing on a device.
#[derive(Clone, Copy, Debug)]
enum OrderTest {
    /// The GEMVs' orders: their builds take the packed int8 dot.
    Gemvs,
    /// `quant_q8`'s block sums: the int8 dot and int8 cooperative-matrix kernels read them.
    QuantQ8,
}

/// What [`on_nothing_checked`] reads of a device.
#[derive(Clone, Copy, Debug)]
struct Measurable<'a> {
    /// [`DeviceFacts::arch`].
    arch: &'a str,
    /// [`DeviceFacts::driver`].
    driver: Option<&'a str>,
    /// [`DeviceFacts::wave64`].
    wave64: bool,
    /// The accelerated packed int8 dot.
    int8_dot: bool,
    /// The int8 cooperative matrix.
    int8_coopmat: bool,
}

/// [`Measurable`] of the device `be` runs on.
fn measurable(be: &VulkanBackend) -> Measurable<'_> {
    let facts = &be.tuning_report().device;
    Measurable {
        arch: facts.arch,
        driver: facts.driver.as_deref(),
        wave64: facts.wave64,
        int8_dot: be.caps().i8_dot,
        int8_coopmat: be.caps().i8_coopmat(),
    }
}

/// What `test` comes to when it neither checked nor read anything on `device` (`None`: no Vulkan
/// device): `Ok` with why it is skipped, or `Err` with why it fails, so that a run that measured
/// nothing where there was something to measure does not read as a pass.
fn on_nothing_checked(
    test: OrderTest,
    device: Option<Measurable>,
) -> Result<&'static str, &'static str> {
    let Some(device) = device else {
        return Ok("no Vulkan device");
    };
    let consumed = match test {
        OrderTest::Gemvs => device.int8_dot,
        OrderTest::QuantQ8 => device.int8_dot || device.int8_coopmat,
    };
    if !consumed {
        return Ok("nothing on the device consumes the output");
    }
    if device.wave64 {
        return Ok("the wave64 path's subgroup tree is not modelled");
    }
    if device.driver == Some(driver_name(vk::DriverId::MESA_RADV).as_str()) {
        if subgroup_tree_generation(device.arch) {
            return Err("the device's generation is measured, yet nothing was checked or read");
        }
        if device.arch.starts_with("Amd") && device.int8_dot {
            return Err(
                "an AMD generation under RADV that `measures_subgroup_tree` does not list: \
                 nothing was checked or read",
            );
        }
    }
    Ok("the device's subgroup tree is not modelled")
}

#[test]
fn nothing_checked_fails_only_where_there_was_something_to_measure() {
    use crate::tuning::tests::fixture;
    use OrderTest::{Gemvs, QuantQ8};
    let of = |facts: &DeviceFacts, int8_coopmat: bool| {
        let facts = facts.clone();
        move |test| {
            on_nothing_checked(
                test,
                Some(Measurable {
                    arch: facts.arch,
                    driver: facts.driver.as_deref(),
                    wave64: facts.wave64,
                    int8_dot: facts.dot_accelerated,
                    int8_coopmat,
                }),
            )
        }
    };
    let skipped = |got: Result<&str, &str>, why: &str| {
        assert!(got.is_ok_and(|s| s.contains(why)), "{why}: {got:?}");
    };
    let failed = |got: Result<&str, &str>, why: &str| {
        assert!(got.is_err_and(|s| s.contains(why)), "{why}: {got:?}");
    };
    let xtx = fixture("rx7900xtx-radv");
    for test in [Gemvs, QuantQ8] {
        skipped(on_nothing_checked(test, None), "no Vulkan device");
        // A GCN card: no accelerated dot, no int8 cooperative matrix.
        skipped(of(&fixture("rx580-gcn-radv"), false)(test), "consumes");
        let wave64 = DeviceFacts {
            wave64: true,
            ..xtx.clone()
        };
        skipped(of(&wave64, true)(test), "wave64");
        failed(of(&xtx, true)(test), "generation is measured");
        let unlisted = DeviceFacts {
            arch: "AmdRdna1",
            ..xtx.clone()
        };
        failed(of(&unlisted, false)(test), "`measures_subgroup_tree`");
        for id in ["intel-arc-a770-anv", "mx550-nvidia", "rx9060xt-amdwin"] {
            let facts = DeviceFacts {
                dot_accelerated: true,
                ..fixture(id)
            };
            skipped(of(&facts, false)(test), "tree is not modelled");
        }
    }
    // Without the dot, the int8 cooperative matrix still reads the quantizer's sums, and nothing
    // reads the GEMVs'.
    let no_dot = DeviceFacts {
        dot_accelerated: false,
        ..xtx.clone()
    };
    skipped(of(&no_dot, true)(Gemvs), "consumes");
    failed(of(&no_dot, true)(QuantQ8), "generation is measured");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_mmv_reproduces_its_order_bit_for_bit() {
    let builds = builds();
    let (mut ran, mut read, mut failures) = (0, 0, Vec::new());
    let mut skipped = BTreeSet::new();
    for (&stem, b) in &builds {
        match run_build(stem, b) {
            Ok(Ok(Ran {
                tallies,
                declared: false,
                device,
            })) => {
                read += 1;
                for (set, tally) in tallies {
                    let mut matching = tally.indistinct();
                    if tally.differ == 0 {
                        matching.push("the source's form");
                    }
                    say!(
                        "UNMEASURED int8 order `{stem}` [{set}] on {device}: no reading for this \
                         generation; candidates matching all {} outputs: {matching:?}",
                        tally.outputs
                    );
                }
            }
            Ok(Ok(Ran {
                tallies, device, ..
            })) => {
                ran += 1;
                for (set, tally) in tallies {
                    let verdict = tally.verdict();
                    let fewest = tally.others.values().min().copied().unwrap_or(0);
                    say!(
                        "int8 order `{stem}` [{set}] on {device}: {}; {} of {} outputs differ \
                         from the filed order, {} sums round, every other candidate differs on at \
                         least {fewest}",
                        if verdict.is_ok() { "PASS" } else { "FAIL" },
                        tally.differ,
                        tally.outputs,
                        tally.rounded
                    );
                    if let Err(why) = verdict {
                        failures.push(format!("`{stem}` [{set}]: {why}"));
                    }
                }
            }
            Ok(Err(why)) => {
                say!("SKIPPED int8 order `{stem}`: {why}");
                skipped.insert(why);
            }
            Err(why) => failures.push(format!("`{stem}`: {why}")),
        }
    }
    say!("RAN {ran} of {} int8 GEMV builds", builds.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    if ran + read == 0 {
        let be = backend(&[]);
        match on_nothing_checked(OrderTest::Gemvs, be.as_ref().map(measurable)) {
            Ok(why) => say!("SKIPPED the int8 GEMVs' orders: {why}"),
            Err(why) => panic!("{why}; the builds skipped for {skipped:?}"),
        }
    }
    assert!(
        ran == 0 || ran == builds.len(),
        "only {ran} of {} builds ran",
        builds.len()
    );
}

// ─── the quantizers ───────────────────────────────────────────────────────────────────────────

/// A block's `sact` as f16 bits in each order its sum could take: element order,
/// [`adjacent_tree`] (both the emulation's quantizer, [`emulate::quantize_summing`]) and
/// [`halving_tree`], over the products of the f32 scale.
fn plain_sums(blk: &[f32]) -> [u16; 3] {
    let [elements, adjacent] =
        [BlockSum::Elements, BlockSum::SubgroupTree].map(|sum| sact_in(sum, blk));
    let q = emulate::quantize(Q8_PLAIN, blk).expect("the plain quantizer");
    let d = block_scale(blk, false);
    let halving = halving_tree(q.codes.iter().map(|&c| d * f32::from(c)).collect());
    [elements, adjacent, f16::from_f32(halving).to_bits()]
}

/// The f16 bits of a block's `sact` as the emulation's quantizer stores it, summed in `sum`.
fn sact_in(sum: BlockSum, blk: &[f32]) -> u16 {
    let q = emulate::quantize_summing(Q8_PLAIN, blk, sum).expect("the plain quantizer");
    f16::from_f32(q.sact[0]).to_bits()
}

const SUM_NAMES: [&str; 3] = ["element order", "adjacent tree", "halving tree"];

/// The blocks of each kind [`telling_blocks`] looks for.
const TELLING: usize = 32;

/// The width of the quantizer cases' rows.
const SUM_K: usize = 1024;

/// Whole rows of [`SUM_K`]: at least [`TELLING`] blocks whose f16 sum tells the adjacent tree
/// from element order, as many that tell it from the halving tree, and zero blocks to fill the
/// last row.
fn telling_blocks() -> Vec<f32> {
    let mut rng = Lcg::new(0x5ac7);
    let mut out = Vec::new();
    let mut found = [0usize; 2];
    for _ in 0..4_000_000 {
        let blk: [f32; BLOCK] = std::array::from_fn(|_| rng.value(false, X_DECADES));
        let [elements, adjacent, halving] = plain_sums(&blk);
        let tells = [elements != adjacent, halving != adjacent];
        if (0..2).any(|i| tells[i] && found[i] < TELLING) {
            for i in 0..2 {
                found[i] += usize::from(tells[i]);
            }
            out.extend_from_slice(&blk);
        }
        if found.iter().all(|&n| n >= TELLING) {
            out.resize(out.len().next_multiple_of(SUM_K), 0.0);
            return out;
        }
    }
    panic!("only {found:?} blocks tell the orders apart");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn quant_q8_block_sums_are_the_subgroup_adds_tree() {
    let be = backend(&[]);
    let facts = be.as_ref().map(|be| &be.tuning_report().device);
    if !facts.is_some_and(measures_subgroup_tree) {
        match on_nothing_checked(OrderTest::QuantQ8, be.as_ref().map(measurable)) {
            Ok(why) => say!("SKIPPED quant_q8's block sums: {why}"),
            Err(why) => panic!("quant_q8's block sums: {why}"),
        }
        return;
    }
    let be = be.expect("a measured tree is a device's");
    let device = &be.tuning_report().device;
    // A device with no reading still has its sums measured against every order.
    let reading = int8_reading(device);
    let x = telling_blocks();
    let rows = x.len() / SUM_K;
    let bx = up_f32(&be, &x, BufferUsage::Activations);
    let bufs = quant_bufs(&be, rows, SUM_K);
    record(&be, |rec| {
        let [qa, dact, sact, _] = bufs.each_ref().map(|q| q.as_ref());
        rec.quant_q8(bx.as_ref(), qa, dact, sact, rows, SUM_K);
        Ok(())
    })
    .unwrap();
    let got = stored(&be, &bufs, rows, SUM_K, false);
    let mut differ = [0usize; 3];
    // Blocks whose stored sum is not the emulation's in the order the device declares.
    let mut declared = 0;
    for (b, blk) in x.chunks(BLOCK).enumerate() {
        if let Some(reading) = reading {
            declared += usize::from(got.sact[b] != sact_in(reading.block_sum, blk));
        }
        for (d, want) in differ.iter_mut().zip(plain_sums(blk)) {
            *d += usize::from(got.sact[b] != want);
        }
    }
    let note: Vec<String> = SUM_NAMES
        .iter()
        .zip(differ)
        .map(|(name, d)| format!("{name} {d}"))
        .collect();
    say!(
        "quant_q8 sact on {}, pinned to 32 lanes: blocks that differ, of {}: {}",
        device_of(&be),
        x.len() / BLOCK,
        note.join(", ")
    );
    let [elements, adjacent, halving] = differ;
    assert_eq!(declared, 0, "sact is not the declared order's: {note:?}");
    assert_eq!(adjacent, 0, "sact is not the adjacent tree's: {note:?}");
    assert!(
        elements > 0 && halving > 0,
        "another order matched every block: {note:?}"
    );
}

/// The two-code quantizer's descriptor.
fn two_code() -> Int8Quant {
    Int8Quant {
        variant: Int8Variant::TwoCode,
        ..Q8_PLAIN
    }
}

/// The two-code quantizer's inputs: [`telling_blocks`], the blocks whose plain sum depends on the
/// order.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn quant_q8_lo_block_sums_equal_the_emulation() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED quant_q8_lo's block sums: no Vulkan device");
        return;
    };
    let x = telling_blocks();
    let (rows, nblk) = (x.len() / SUM_K, SUM_K / BLOCK);
    let bx = up_f32(&be, &x, BufferUsage::Activations);
    let bufs = quant_bufs(&be, rows, SUM_K);
    let qlo = zeros(&be, rows * SUM_K);
    let slo = zeros(&be, rows * nblk * 4);
    record(&be, |rec| {
        let [qa, dact, sact, _] = bufs.each_ref().map(|q| q.as_ref());
        rec.quant_q8_lo(
            bx.as_ref(),
            qa,
            dact,
            sact,
            qlo.as_ref(),
            slo.as_ref(),
            rows,
            SUM_K,
        );
        Ok(())
    })
    .unwrap();
    let got = stored(&be, &bufs, rows, SUM_K, false);
    let got_qlo = down(&be, qlo.as_ref(), rows * SUM_K);
    let got_slo = down_f32(&be, slo.as_ref(), rows * nblk);
    let quant = two_code();
    for (r, row) in x.chunks(SUM_K).enumerate() {
        let want = emulate::quantize(quant, row).expect("the two-code quantizer");
        for b in 0..nblk {
            let at = r * nblk + b;
            assert_eq!(
                got.sact[at],
                f16::from_f32(want.sact[b]).to_bits(),
                "row {r} block {b}: sact"
            );
            assert_eq!(
                got_slo[at].to_bits(),
                want.slo[b].to_bits(),
                "row {r} block {b}: slo {} against {}",
                got_slo[at],
                want.slo[b]
            );
        }
        let at = r * SUM_K..(r + 1) * SUM_K;
        assert_eq!(&got.codes[at.clone()], want.codes, "row {r}: codes");
        let lo: Vec<i8> = got_qlo[at].iter().map(|&b| b as i8).collect();
        assert_eq!(lo, want.qlo, "row {r}: second codes");
    }
    say!(
        "quant_q8_lo sact and slo on {}, pinned to 32 lanes: {} blocks equal the emulation",
        device_of(&be),
        rows * nblk
    );
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// The bit-identity test runs exactly the stems the table states an int8 order for.
#[test]
fn every_stated_int8_gemv_order_has_a_bit_identity_build() {
    let stated: BTreeSet<&str> = TABLE
        .iter()
        .flat_map(|row| row.orders.iter().flat_map(|(_, stems)| stems.iter()))
        .copied()
        .filter(|stem| stem.starts_with("native_mmv_mrow_"))
        .collect();
    assert_eq!(builds().keys().copied().collect::<BTreeSet<_>>(), stated);
}

/// On the host, with the emulated quantizer standing for the GPU's and the stated order for its
/// output, the GEMV cases' inputs make most sums round and tell every other candidate apart, for
/// each format, lane count and residual arm the builds have, with the term in the source's form
/// and in each measured reading's.
#[test]
fn the_bit_identity_inputs_tell_every_candidate_apart() {
    let mut seen = Vec::new();
    // Builds and forms share their operands, and the quantized rows with them.
    let mut cases = HashMap::new();
    for (stem, b) in builds() {
        let order = stated(stem);
        let kind = (b.dtype, order.lanes, b.res);
        if seen.contains(&kind) {
            continue;
        }
        seen.push(kind);
        let min = has_min(b.dtype).then_some(MinSum::Stored);
        let Some(ReduceOrder::Int8Lanes { form: read, .. }) =
            RADV_RDNA2.declare(order, min.is_some())
        else {
            panic!("`{stem}`: the reading has no form for {order:?}");
        };
        assert!(
            candidates(order.term, min.is_some())
                .iter()
                .any(|&(_, f)| f == read),
            "`{stem}`: {read:?} is no enumerated form of {:?}",
            order.term
        );
        for form in [order.term.form(), read] {
            for &outlier in input_sets(b.dtype) {
                let mut tally = Tally::default();
                for (k, rows) in shapes(&b) {
                    let (op, q) = cases.entry((b.dtype, rows, k, outlier)).or_insert_with(|| {
                        let op = operands(b.dtype, rows, k, outlier);
                        let q: Vec<Quantized> =
                            op.x.chunks(k)
                                .map(|row| {
                                    emulate::quantize(Q8_PLAIN, row).expect("the plain quantizer")
                                })
                                .collect();
                        (op, q)
                    });
                    let residual = b.res.then_some(op.residual.as_slice());
                    let got: Vec<f32> = q
                        .iter()
                        .enumerate()
                        .flat_map(|(r, q)| {
                            op.w.chunks(k / BLOCK).enumerate().map(move |(o, wr)| {
                                let terms = block_terms(q, wr, min).unwrap();
                                let v = int8_dot_in_form(order.lanes, form, &terms);
                                residual.map_or(v, |res| res[r * OUTS + o] + v)
                            })
                        })
                        .collect();
                    tally.add(
                        order,
                        form,
                        b.dtype,
                        min,
                        q,
                        &op.w,
                        &op.w_bytes,
                        residual,
                        &got,
                    );
                }
                let set = set_name(outlier);
                tally
                    .verdict()
                    .unwrap_or_else(|e| panic!("`{stem}` {form:?} [{set}]: {e}"));
            }
        }
    }
    assert!(seen.len() >= FORMATS.len() * 2, "{seen:?}");
}

/// The quantizer cases' blocks tell `quant_q8`'s sum orders apart in the stored f16, and on the
/// same blocks every order gives `quant_q8_lo` the emulation's `sact` and `slo`: its scale is an
/// f16, within f16's range on these inputs.
#[test]
fn the_plain_block_sum_depends_on_the_order_and_the_two_code_one_does_not() {
    let x = telling_blocks();
    let mut tell = [0usize; 2];
    let (mut remainders, mut fixes) = (0, 0);
    for blk in x.chunks(BLOCK) {
        let [elements, adjacent, halving] = plain_sums(blk);
        tell[0] += usize::from(elements != adjacent);
        tell[1] += usize::from(halving != adjacent);
        let q = emulate::quantize(two_code(), blk).expect("the two-code quantizer");
        let d = q.dact[0];
        let products: Vec<f32> = q.codes.iter().map(|&c| d * f32::from(c)).collect();
        let seconds: Vec<f32> = q.qlo.iter().map(|&c| f32::from(c)).collect();
        for sum in [in_turn, adjacent_tree, halving_tree] {
            let s = sum(products.clone());
            let stored = f16::from_f32(s).to_f32();
            let fix = if d > 0.0 {
                emulate::LO_DIV * (s - stored) / d
            } else {
                0.0
            };
            assert_eq!(stored.to_bits(), q.sact[0].to_bits());
            assert_eq!((sum(seconds.clone()) + fix).to_bits(), q.slo[0].to_bits());
            fixes += usize::from(fix != 0.0);
        }
        remainders += usize::from(seconds.iter().any(|&v| v != 0.0));
    }
    assert!(tell.iter().all(|&n| n >= TELLING), "{tell:?}");
    assert!(
        remainders > 0 && fixes > 0,
        "slo was never taken: {remainders} blocks with second codes, {fixes} remainders"
    );
}
