//! The K-quant GEMVs over Q4_K and Q6_K weights: the fp32 fma and 1-warp builds, the experimental
//! int8-activation warp builds (`gemv.kq_warp_act = exp_int8`), each with its multi-row twin. The
//! cases drive the recorder's dispatchers, so no adapter route stands between a case and the build
//! it names; the pins pick the rows a workgroup takes. The int8 builds read what `quant_q8` makes
//! of activations it leaves as they are ([`activations`]), so their activations are exact too.
//!
//! **The reference** is the f64 sum of the activations times the weights as their blocks define
//! them, `d·sc·q − dmin·mn` (Q4_K) and `d·sc·q` (Q6_K, `q` signed), plus the residual.
//!
//! **The bound** is [`bound::score`]'s `2·γ(k)` over the leaves the kernels add, not over the
//! products of the decoded weights, and the leaves differ with the activations:
//!
//! - **f32 activations:** a Q4_K shader takes the scaled code and the minimum apart, so the
//!   leaves are `|d·sc·q·x|` and `|dmin·mn·x|`, and a Q6_K shader takes the raw code's dot and 32
//!   times the activations' sum apart, so they are `|d·sc·(q + 32)·x|` and `|d·sc·32·x|`. A leaf
//!   passes through fewer than `k` roundings on its way to the output, whichever build.
//! - **int8 activations:** `exp_native_gemv_kq_warp_i8.glsl` sums each group of four codes a lane
//!   holds in integers, Q6_K's rebias by 32 included, so nothing rounds per element. A leaf is
//!   `|d·sc·dA·Σq·a|`, and for Q4_K also `|dmin·mn·dA·Σa|`, over one group. At most
//!   [`INT8_LEAF_MULTIPLIES`](super::int8::INT8_LEAF_MULTIPLIES) multiplies of a leaf round
//!   (`(sc·dA)·dot`, `d·s` or `mn·ms` and `dmin·pm`; the other products are exact), and the adds
//!   may come in any order, which is [`bound_k`]'s count.
//!
//! **The floor** is the RMS of the shader's own f32 arithmetic on the host ([`host_model`]): the
//! superblocks each lane takes, the order it forms and adds their terms in, the lanes summed
//! within a subgroup by an adjacent tree and then one subgroup after another. The order inside a
//! subgroup add is the driver's, so each shape also holds the other trees ([`TREES`]) to
//! `RMS_MULTIPLE` times the floor ([`conforming_floors`]). No outlier activation: none of these
//! kernels treats a large value apart, and one term far past the rest leaves the RMS to the order
//! of a few adds.
//!
//! **Planted faults** drop a superblock from the activations, and clear a superblock's minimum
//! from the weight, in each kernel family.

use super::direct::{DirectCase, Judged, down_f32, record, run_direct_family, up, up_f32, zeros};
use super::elementwise::backend;
use super::int8::{activations, bound_k, has_min, tensor_bytes, weight_bytes};
use super::int8_order::TREES;
use super::moe::{Floors, conforming_floors, differ};
use super::{Lcg, X_DECADES, zero_block};
use crate::VulkanBackend;
use crate::precision::{F32_LINEAR, Q8_PLAIN};
use crate::recorder::{capture_test_grids, note_test_grid};
use infr_core::backend::BufferUsage;
use infr_core::emulate;
use infr_core::emulate::order::{WBlock, decode, f16_at};
use infr_core::tensor::DType;
use infr_testkit::bound::{self, Score};

/// The case ids of this family, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 1] = ["kq_gemv"];

/// Output rows of every case: short of a whole number of workgroups at every rows-per-workgroup.
const OUT_F: usize = 131;

/// Floats allocated past the outputs, holding [`SENTINEL`] so a store out of range shows.
const GUARD: usize = 64;

/// A value no case computes.
const SENTINEL: f32 = -7.5e30;

/// The elements of a K-quant superblock.
const SUPERBLOCK: usize = 256;

/// The 32-element sub-blocks of a superblock.
const SUBS: usize = SUPERBLOCK / 32;

/// The kernel family of a build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    /// `native_gemv_kq_fma*`.
    Fma,
    /// `native_gemv_kq_warp*` on f32 activations.
    Warp,
    /// `exp_native_gemv_kq_warp*` on int8 activations.
    WarpI8,
}

/// The builds of one family, format and rows-per-workgroup, by the names they must dispatch, and
/// the pin that selects them.
struct Width {
    kernel: Kernel,
    dtype: DType,
    /// Output rows per workgroup.
    nr: usize,
    tune: &'static [(&'static str, &'static str)],
    plain: &'static str,
    res: &'static str,
    mrow: &'static str,
}

/// Every build the cases expect: [`the_kq_gemv_cases_run_every_stem_of_their_rows`] holds the
/// names to the built stems of the table's rows.
const WIDTHS: [Width; 12] = [
    Width {
        kernel: Kernel::Fma,
        dtype: DType::Q4K,
        nr: 8,
        tune: &[("gemv_kq_fma.rows", "8")],
        plain: "native_gemv_kq_fma_q4k",
        res: "native_gemv_kq_fma_q4k_res",
        mrow: "native_gemv_kq_fma_mrow_q4k",
    },
    Width {
        kernel: Kernel::Fma,
        dtype: DType::Q6K,
        nr: 8,
        tune: &[("gemv_kq_fma.rows", "8")],
        plain: "native_gemv_kq_fma_q6k",
        res: "native_gemv_kq_fma_q6k_res",
        mrow: "native_gemv_kq_fma_mrow_q6k",
    },
    Width {
        kernel: Kernel::Fma,
        dtype: DType::Q4K,
        nr: 4,
        tune: &[("gemv_kq_fma.rows", "4")],
        plain: "native_gemv_kq_fma_q4k_nr4",
        res: "native_gemv_kq_fma_q4k_res_nr4",
        mrow: "native_gemv_kq_fma_mrow_q4k_nr4",
    },
    Width {
        kernel: Kernel::Fma,
        dtype: DType::Q6K,
        nr: 4,
        tune: &[("gemv_kq_fma.rows", "4")],
        plain: "native_gemv_kq_fma_q6k_nr4",
        res: "native_gemv_kq_fma_q6k_res_nr4",
        mrow: "native_gemv_kq_fma_mrow_q6k_nr4",
    },
    Width {
        kernel: Kernel::Warp,
        dtype: DType::Q4K,
        nr: 2,
        tune: &[("gemv.kq_warp_rows", "2")],
        plain: "native_gemv_kq_warp_q4k",
        res: "native_gemv_kq_warp_q4k_res",
        mrow: "native_gemv_kq_warp_mrow_q4k",
    },
    Width {
        kernel: Kernel::Warp,
        dtype: DType::Q6K,
        nr: 2,
        tune: &[("gemv.kq_warp_rows", "2")],
        plain: "native_gemv_kq_warp_q6k",
        res: "native_gemv_kq_warp_q6k_res",
        mrow: "native_gemv_kq_warp_mrow_q6k",
    },
    Width {
        kernel: Kernel::Warp,
        dtype: DType::Q4K,
        nr: 4,
        tune: &[("gemv.kq_warp_rows", "4")],
        plain: "native_gemv_kq_warp_q4k_nr4",
        res: "native_gemv_kq_warp_q4k_res_nr4",
        mrow: "native_gemv_kq_warp_mrow_q4k_nr4",
    },
    Width {
        kernel: Kernel::Warp,
        dtype: DType::Q6K,
        nr: 4,
        tune: &[("gemv.kq_warp_rows", "4")],
        plain: "native_gemv_kq_warp_q6k_nr4",
        res: "native_gemv_kq_warp_q6k_res_nr4",
        mrow: "native_gemv_kq_warp_mrow_q6k_nr4",
    },
    Width {
        kernel: Kernel::WarpI8,
        dtype: DType::Q4K,
        nr: 2,
        tune: &[("gemv.kq_warp_rows", "2")],
        plain: "exp_native_gemv_kq_warp_i8_q4k",
        res: "exp_native_gemv_kq_warp_i8_q4k_res",
        mrow: "exp_native_gemv_kq_warp_mrow_i8_q4k",
    },
    Width {
        kernel: Kernel::WarpI8,
        dtype: DType::Q6K,
        nr: 2,
        tune: &[("gemv.kq_warp_rows", "2")],
        plain: "exp_native_gemv_kq_warp_i8_q6k",
        res: "exp_native_gemv_kq_warp_i8_q6k_res",
        mrow: "exp_native_gemv_kq_warp_mrow_i8_q6k",
    },
    Width {
        kernel: Kernel::WarpI8,
        dtype: DType::Q4K,
        nr: 4,
        tune: &[("gemv.kq_warp_rows", "4")],
        plain: "exp_native_gemv_kq_warp_i8_q4k_nr4",
        res: "exp_native_gemv_kq_warp_i8_q4k_res_nr4",
        mrow: "exp_native_gemv_kq_warp_mrow_i8_q4k_nr4",
    },
    Width {
        kernel: Kernel::WarpI8,
        dtype: DType::Q6K,
        nr: 4,
        tune: &[("gemv.kq_warp_rows", "4")],
        plain: "exp_native_gemv_kq_warp_i8_q6k_nr4",
        res: "exp_native_gemv_kq_warp_i8_q6k_res_nr4",
        mrow: "exp_native_gemv_kq_warp_mrow_i8_q6k_nr4",
    },
];

/// One build: what it is and the stem it must dispatch.
#[derive(Clone, Copy, Debug)]
struct Build {
    kernel: Kernel,
    mrow: bool,
    dtype: DType,
    res: bool,
    nr: usize,
    tune: &'static [(&'static str, &'static str)],
    stem: &'static str,
}

/// The builds of [`WIDTHS`], one by one.
fn builds() -> Vec<Build> {
    WIDTHS
        .iter()
        .flat_map(|w| {
            [
                (false, false, w.plain),
                (false, true, w.res),
                (true, false, w.mrow),
            ]
            .map(|(mrow, res, stem)| Build {
                kernel: w.kernel,
                mrow,
                dtype: w.dtype,
                res,
                nr: w.nr,
                tune: w.tune,
                stem,
            })
        })
        .collect()
}

/// `(rows, in_f, w_off)` of the one-row builds: one superblock, which leaves half of a warp with
/// none, two, an odd number, and a weight that starts one superblock into its tensor, which puts
/// Q6_K's blocks on a 2-mod-4 byte boundary.
const DECODE_SHAPES: [Shape; 5] = [
    (1, 256, 0),
    (1, 512, 0),
    (1, 768, 256),
    (1, 1536, 256),
    (1, 2048, 0),
];

/// `(rows, in_f, w_off)` of the multi-row builds: one row, a partial group of four, one group, a
/// group and three rows, two groups, and more than two.
const MROW_SHAPES: [Shape; 6] = [
    (1, 512, 0),
    (2, 768, 256),
    (4, 1536, 256),
    (7, 2048, 0),
    (8, 1536, 256),
    (13, 256, 256),
];

/// `(rows, in_f, w_off)`.
type Shape = (usize, usize, usize);

impl Build {
    fn stems(&self) -> Vec<&'static str> {
        match self.kernel {
            Kernel::WarpI8 => vec!["quant_q8", self.stem],
            Kernel::Fma | Kernel::Warp => vec![self.stem],
        }
    }

    fn shapes(&self) -> &'static [Shape] {
        if self.mrow {
            &MROW_SHAPES
        } else {
            &DECODE_SHAPES
        }
    }

    fn at(self, (rows, in_f, w_off): Shape) -> KqCase {
        KqCase {
            build: self,
            rows,
            in_f,
            w_off,
        }
    }
}

/// One build at one shape.
#[derive(Clone, Copy, Debug)]
struct KqCase {
    build: Build,
    rows: usize,
    in_f: usize,
    w_off: usize,
}

/// A case's operands: the activations, the weight tensor's bytes, the case's weight rows decoded
/// with each superblock's `(d, dmin)`, and the residual.
struct Operands {
    x: Vec<f32>,
    w_bytes: Vec<u8>,
    blocks: Vec<WBlock>,
    scales: Vec<(f32, f32)>,
    residual: Vec<f32>,
}

impl KqCase {
    fn label(&self) -> String {
        format!("rows={} k={} off={}", self.rows, self.in_f, self.w_off)
    }

    fn operands(&self) -> Operands {
        self.operands_with(&|_| {})
    }

    /// The case's operands, `alter` applied to the bytes of its weight rows. Seeded by the format
    /// and the shape, so the f32 builds of a shape read the same ones; the int8 builds take
    /// activations the quantizer leaves as they are.
    fn operands_with(&self, alter: &dyn Fn(&mut [u8])) -> Operands {
        let Self {
            build,
            rows,
            in_f,
            w_off,
        } = *self;
        let seed =
            0x6b71_u64 ^ (rows * 131 + in_f * 7 + w_off) as u64 ^ ((build.dtype as u64) << 32);
        let x = if build.kernel == Kernel::WarpI8 {
            activations(rows, in_f, seed)
        } else {
            let mut rng = Lcg::new(seed);
            let mut x: Vec<f32> = (0..rows * in_f)
                .map(|_| rng.value(false, X_DECADES))
                .collect();
            zero_block(&mut x, rows, in_f);
            x
        };
        let prefix = weight_bytes(build.dtype, w_off, seed as u32 ^ 0xbad0);
        let mut bytes = weight_bytes(build.dtype, OUT_F * in_f, seed as u32 ^ 0x5eed);
        alter(&mut bytes);
        let (_, block_bytes) = infr_gguf::block_layout(build.dtype);
        let scales = bytes
            .chunks(block_bytes)
            .map(|blk| match build.dtype {
                DType::Q4K => (f16_at(blk, 0), f16_at(blk, 2)),
                DType::Q6K => (f16_at(blk, 208), 0.0),
                other => panic!("no K-quant GEMV over {other:?} weights"),
            })
            .collect();
        let mut rng = Lcg::new(seed ^ 0x0e5);
        Operands {
            x,
            w_bytes: tensor_bytes(&prefix, &bytes),
            blocks: decode(build.dtype, &bytes),
            scales,
            residual: (0..OUT_F).map(|_| rng.value(false, X_DECADES)).collect(),
        }
    }

    /// Run the build and return its `rows × OUT_F` outputs, after checking that nothing past them
    /// was written.
    fn run(&self, be: &VulkanBackend, ops: &Operands) -> Result<Vec<f32>, String> {
        let Self {
            build,
            rows,
            in_f,
            w_off,
        } = *self;
        let n = rows * OUT_F;
        let w = up(be, &ops.w_bytes, BufferUsage::Weights);
        let addr = w.device_addr().ok_or("the weight has no device address")?;
        let xb = up_f32(be, &ops.x, BufferUsage::Activations);
        let rb = up_f32(be, &ops.residual, BufferUsage::Activations);
        let res = build.res.then_some(rb.as_ref());
        let y = up_f32(be, &vec![SENTINEL; n + GUARD], BufferUsage::Activations);
        let qa = zeros(be, rows * in_f);
        let dact = zeros(be, rows * in_f / 32 * 2);
        let sact = zeros(be, rows * in_f / 32 * 2);
        record(be, |rec| {
            let (dtype, x, y) = (build.dtype, xb.as_ref(), y.as_ref());
            if build.kernel == Kernel::WarpI8 {
                rec.quant_q8(x, qa.as_ref(), dact.as_ref(), sact.as_ref(), rows, in_f);
            }
            let (qa, dact) = (qa.as_ref(), dact.as_ref());
            match (build.kernel, build.mrow) {
                (Kernel::Fma, false) => {
                    rec.linear_kq_fma_at(dtype, addr, w_off, x, res, y, in_f, OUT_F);
                }
                (Kernel::Fma, true) => {
                    rec.linear_kq_fma_mrow_at(dtype, addr, w_off, x, y, rows, in_f, OUT_F);
                }
                (Kernel::Warp, false) => {
                    rec.linear_kq_warp_at(dtype, addr, w_off, x, res, y, in_f, OUT_F);
                }
                (Kernel::Warp, true) => {
                    rec.linear_kq_warp_mrow_at(dtype, addr, w_off, x, y, rows, in_f, OUT_F);
                }
                (Kernel::WarpI8, false) => {
                    rec.linear_exp_kq_warp_i8_at(dtype, addr, w_off, qa, dact, res, y, in_f, OUT_F);
                }
                (Kernel::WarpI8, true) => {
                    rec.linear_exp_kq_warp_mrow_i8_at(
                        dtype, addr, w_off, qa, dact, y, rows, in_f, OUT_F,
                    );
                }
            }
            Ok(())
        })?;
        let mut got = down_f32(be, y.as_ref(), n + GUARD);
        if let Some(at) = got[n..]
            .iter()
            .position(|v| v.to_bits() != SENTINEL.to_bits())
        {
            return Err(format!("wrote output {}, past {n}", n + at));
        }
        got.truncate(n);
        Ok(got)
    }

    /// The exact value of each output, the magnitudes of its leaves summed (the module doc says
    /// which they are) and the bound's `k`.
    fn reference(&self, ops: &Operands) -> Result<(Vec<f64>, Vec<f64>, usize), String> {
        let n = self.rows * OUT_F;
        let (mut want, mut mag) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let int8 = self.build.kernel == Kernel::WarpI8;
        for row in ops.x.chunks(self.in_f) {
            let quantized = if int8 {
                Some(emulate::quantize(Q8_PLAIN, row).map_err(|e| e.to_string())?)
            } else {
                None
            };
            for o in 0..OUT_F {
                let weight = &ops.blocks[o * self.in_f / 32..(o + 1) * self.in_f / 32];
                let (mut sum, mut abs) = (0f64, 0f64);
                match &quantized {
                    // One leaf for each group of four codes, and one for its minimum.
                    Some(a) => {
                        for (g, codes) in a.codes.chunks(4).enumerate() {
                            let (b, e) = (&weight[g / 8], g % 8 * 4);
                            let da = f64::from(a.dact[g / 8]);
                            let dot: i32 = (0..4)
                                .map(|i| i32::from(b.q[e + i]) * i32::from(codes[i]))
                                .sum();
                            let codes: i32 = codes.iter().map(|&c| i32::from(c)).sum();
                            let scaled = f64::from(b.s[e / 16]) * da * f64::from(dot);
                            let min = f64::from(b.m) * da * f64::from(codes);
                            sum += scaled - min;
                            abs += scaled.abs() + min.abs();
                        }
                    }
                    None => {
                        for (e, &v) in row.iter().enumerate() {
                            let b = &weight[e / 32];
                            let s = f64::from(b.s[e % 32 / 16]);
                            let (q, m) = (f64::from(b.q[e % 32]), f64::from(b.m));
                            let v = f64::from(v);
                            sum += (s * q - m) * v;
                            abs += v.abs()
                                * match self.build.dtype {
                                    // The raw code and the 32 taken off it, each a leaf.
                                    DType::Q6K => s.abs() * (q + 64.0),
                                    _ => (s * q).abs() + m.abs(),
                                };
                        }
                    }
                }
                if self.build.res {
                    let r = f64::from(ops.residual[o]);
                    sum += r;
                    abs += r.abs();
                }
                want.push(sum);
                mag.push(abs);
            }
        }
        let k = if int8 {
            let per_group = 1 + usize::from(has_min(self.build.dtype));
            bound_k(self.in_f / 4 * per_group + usize::from(self.build.res))
        } else {
            self.in_f
        };
        Ok((want, mag, k))
    }

    /// `got` against the reference, with the floor's RMS, and the host's outputs in every tree,
    /// the floor's first.
    fn score(&self, got: &[f32], ops: &Operands, width: usize) -> Result<Scored, String> {
        let (want, mag, k) = self.reference(ops)?;
        let floors = host_model(self, ops, width)?;
        let rms = |host: &[f32]| bound::score(host, &want, &mag, k, &|_| 0.0).rms_ratio;
        let score = bound::score(got, &want, &mag, k, &|_| 0.0).with_floor(rms(&floors[0].1));
        let (others, fail) = conforming_floors(&floors, floors[0].0, &rms);
        Ok(Scored {
            score,
            floors,
            others,
            fail,
        })
    }
}

/// What one shape measured: the score against the floor, the host's outputs in every tree, and the
/// other trees' RMS over the floor's, with a failure where one is past its multiple.
struct Scored {
    score: Score,
    floors: Floors,
    others: String,
    fail: Option<String>,
}

/// The subgroup width the builds run at on `be`: `device.sg_pref`, 16 or 32, which under
/// `wave64.glsl` is the emulated subgroup's. A 64-lane build at 16 is four subgroups.
fn subgroup_width(be: &VulkanBackend) -> usize {
    be.caps().sg_pref as usize
}

/// `dot4b` of the fma shader: the products added in byte order, nothing contracted.
fn dot4b(q: [f32; 4], x: &[f32]) -> f32 {
    q[0] * x[0] + q[1] * x[1] + q[2] * x[2] + q[3] * x[3]
}

/// `dot4b` of the warp shaders: an fma chain from the last byte.
fn dot4b_fused(q: [f32; 4], x: &[f32]) -> f32 {
    q[0].mul_add(x[0], q[1].mul_add(x[1], q[2].mul_add(x[2], q[3] * x[3])))
}

/// `hsum` of the shaders over a vec4.
fn hsum(v: &[f32]) -> f32 {
    (v[0] + v[1]) + (v[2] + v[3])
}

/// The four codes of `blk` from element `at`, offset by `bias`.
fn codes(blk: &WBlock, at: usize, bias: f32) -> [f32; 4] {
    std::array::from_fn(|i| f32::from(blk.q[at + i]) + bias)
}

/// A Q4_K sub-block's 6-bit scale and minimum, or a Q6_K half's signed scale, recovered from the
/// decoded products, which are exact.
fn field(product: f32, d: f32) -> f32 {
    // A cleared scale (a planted fault) takes its field's terms to zero whatever the field was.
    if d == 0.0 { 0.0 } else { product / d }
}

/// A superblock of one output row and its `(d, dmin)`.
#[derive(Clone, Copy)]
struct Superblock<'a> {
    subs: &'a [WBlock],
    d: f32,
    dmin: f32,
}

impl Superblock<'_> {
    fn sc(&self, sub: usize, half: usize) -> f32 {
        field(self.subs[sub].s[half], self.d)
    }

    fn mn(&self, sub: usize) -> f32 {
        field(self.subs[sub].m, self.dmin)
    }
}

/// `item` of `native_gemv_kq_fma*.comp`: what lane `l8` of an 8-lane slot adds for one superblock
/// whose activations are `x`.
fn fma_item(dtype: DType, w: Superblock<'_>, x: &[f32], l8: usize) -> f32 {
    match dtype {
        DType::Q4K => {
            let (g, h) = (l8 >> 1, l8 & 1);
            let lo = 64 * g + 16 * h;
            let sum = |at: usize| {
                hsum(&std::array::from_fn::<f32, 4, _>(|c| {
                    x[at + c] + x[at + 4 + c] + x[at + 8 + c] + x[at + 12 + c]
                }))
            };
            let (sxa, sxc) = (sum(lo), sum(lo + 32));
            let (mut slo, mut shi) = (0f32, 0f32);
            for word in 0..4 {
                let (e, at) = (16 * h + 4 * word, lo + 4 * word);
                slo += dot4b(codes(&w.subs[2 * g], e, 0.0), &x[at..at + 4]);
                shi += dot4b(codes(&w.subs[2 * g + 1], e, 0.0), &x[at + 32..at + 36]);
            }
            w.d * (w.sc(2 * g, 0) * slo + w.sc(2 * g + 1, 0) * shi)
                - w.dmin * (w.mn(2 * g) * sxa + w.mn(2 * g + 1) * sxc)
        }
        DType::Q6K => {
            let (hf, j) = (l8 >> 2, l8 & 3);
            let mut acc = 0f32;
            for og in 0..4 {
                let sub = 4 * hf + og;
                let at = 32 * sub + 8 * j;
                let mut s = 0f32;
                for word in 0..2 {
                    let at = at + 4 * word;
                    let q = codes(&w.subs[sub], 8 * j + 4 * word, 32.0);
                    s += dot4b(q, &x[at..at + 4]);
                }
                let sx = hsum(&std::array::from_fn::<f32, 4, _>(|c| {
                    x[at + c] + x[at + 4 + c]
                }));
                acc += w.sc(sub, j >> 1) * (s - 32.0 * sx);
            }
            w.d * acc
        }
        other => panic!("no K-quant GEMV over {other:?} weights"),
    }
}

/// What lane `itid` of a warp adds to `acc` for one superblock of `native_gemv_kq_warp*.comp` on
/// f32 activations `x`.
fn warp_step(dtype: DType, w: Superblock<'_>, x: &[f32], itid: usize, acc: f32) -> f32 {
    match dtype {
        DType::Q4K => {
            let (il, ir) = (itid >> 2, itid & 3);
            let (v_im, v_in) = (il >> 1, il & 1);
            let l0 = 4 * (2 * ir + v_in);
            let subs = [2 * v_im, 2 * v_im + 1, 4 + 2 * v_im, 5 + 2 * v_im];
            let at = subs.map(|sub| 32 * sub + l0);
            let [s0, s1, s2, s3] = at.map(|a| hsum(&x[a..a + 4]));
            let [d0, d1, d2, d3] = std::array::from_fn(|i| {
                dot4b_fused(codes(&w.subs[subs[i]], l0, 0.0), &x[at[i]..at[i] + 4])
            });
            let [c0, c1, c2, c3] = subs.map(|sub| w.sc(sub, 0));
            let [m0, m1, m2, m3] = subs.map(|sub| w.mn(sub));
            let ps = c0.mul_add(d0, c1.mul_add(d1, c2.mul_add(d2, c3 * d3)));
            let pm = m0.mul_add(s0, m1.mul_add(s1, m2.mul_add(s2, m3 * s3)));
            acc + w.d.mul_add(ps, -(w.dmin * pm))
        }
        DType::Q6K => {
            let (v_im, v_in) = (itid >> 3, itid & 7);
            let (l0, half) = (4 * v_in, v_in >> 2);
            let [s0, s1, s2, s3] = std::array::from_fn(|p| {
                let sub = 4 * v_im + p;
                let v = &x[32 * sub + l0..32 * sub + l0 + 4];
                (-32.0f32).mul_add(hsum(v), dot4b_fused(codes(&w.subs[sub], l0, 32.0), v))
            });
            let [c0, c1, c2, c3] = std::array::from_fn(|p| w.sc(4 * v_im + p, half));
            let s = c0.mul_add(s0, c1.mul_add(s1, c2.mul_add(s2, c3 * s3)));
            w.d.mul_add(s, acc)
        }
        other => panic!("no K-quant GEMV over {other:?} weights"),
    }
}

/// [`warp_step`] for the int8 builds (`exp_native_gemv_kq_warp_i8.glsl`), over the superblock's
/// `codes` and per-sub-block scales `dact`: the integer dots are exact, the products and the
/// chain round as written.
fn warp_i8_step(
    dtype: DType,
    w: Superblock<'_>,
    (a, dact): (&[i8], &[f32]),
    itid: usize,
    acc: f32,
) -> f32 {
    // The integer dot of four weight codes with the activation codes from element `at`, and the
    // sum of those codes.
    let dots = |sub: usize, e: usize, bias: i32, at: usize| -> (i32, i32) {
        (0..4).fold((0, 0), |(dot, sum), i| {
            let code = i32::from(a[at + i]);
            (
                dot + (i32::from(w.subs[sub].q[e + i]) + bias) * code,
                sum + code,
            )
        })
    };
    match dtype {
        DType::Q4K => {
            let (il, ir) = (itid >> 2, itid & 3);
            let (v_im, v_in) = (il >> 1, il & 1);
            let l0 = 4 * (2 * ir + v_in);
            let subs = [2 * v_im, 2 * v_im + 1, 4 + 2 * v_im, 5 + 2 * v_im];
            let both = subs.map(|sub| dots(sub, l0, 0, 32 * sub + l0));
            let da = subs.map(|sub| dact[sub]);
            let [d0, d1, d2, d3] = both.map(|(dot, _)| dot as f32);
            let [m0, m1, m2, m3] = std::array::from_fn(|i| da[i] * both[i].1 as f32);
            let [c0, c1, c2, c3] = std::array::from_fn(|i| w.sc(subs[i], 0) * da[i]);
            let [n0, n1, n2, n3] = subs.map(|sub| w.mn(sub));
            let ps = c0.mul_add(d0, c1.mul_add(d1, c2.mul_add(d2, c3 * d3)));
            let pm = n0.mul_add(m0, n1.mul_add(m1, n2.mul_add(m2, n3 * m3)));
            acc + w.d.mul_add(ps, -(w.dmin * pm))
        }
        DType::Q6K => {
            let (v_im, v_in) = (itid >> 3, itid & 7);
            let (l0, half) = (4 * v_in, v_in >> 2);
            let [s0, s1, s2, s3] = std::array::from_fn(|p| {
                let sub = 4 * v_im + p;
                let (dot, sum) = dots(sub, l0, 32, 32 * sub + l0);
                (dot - 32 * sum) as f32
            });
            let [c0, c1, c2, c3] = std::array::from_fn(|p| {
                let sub = 4 * v_im + p;
                w.sc(sub, half) * dact[sub]
            });
            let s = c0.mul_add(s0, c1.mul_add(s1, c2.mul_add(s2, c3 * s3)));
            w.d.mul_add(s, acc)
        }
        other => panic!("no K-quant GEMV over {other:?} weights"),
    }
}

/// The case's outputs in the shader's own f32 arithmetic, with subgroups of `width` lanes added in
/// each of [`TREES`], the floor's first. A multi-row build forms a row as the one-row build does.
fn host_model(case: &KqCase, ops: &Operands, width: usize) -> Result<Floors, String> {
    let KqCase {
        build, rows, in_f, ..
    } = *case;
    let nsb = in_f / SUPERBLOCK;
    let mut floors: Floors = TREES
        .iter()
        .map(|&(name, _)| (name, Vec::with_capacity(rows * OUT_F)))
        .collect();
    for row in ops.x.chunks(in_f) {
        let quantized = match build.kernel {
            Kernel::WarpI8 => Some(emulate::quantize(Q8_PLAIN, row).map_err(|e| e.to_string())?),
            Kernel::Fma | Kernel::Warp => None,
        };
        for o in 0..OUT_F {
            let superblock = |sb: usize| {
                let at = o * nsb + sb;
                let (d, dmin) = ops.scales[at];
                Superblock {
                    subs: &ops.blocks[at * SUBS..(at + 1) * SUBS],
                    d,
                    dmin,
                }
            };
            let of = |sb: usize| sb * SUPERBLOCK..(sb + 1) * SUPERBLOCK;
            let lanes: Vec<f32> = match build.kernel {
                // Slot `s` of the workgroup's 8 takes every 8th superblock of the concatenated
                // streams of its groups of four output rows.
                Kernel::Fma => {
                    let group = o % build.nr / 4;
                    (0..64)
                        .map(|lane| {
                            let (slot, l8) = (lane >> 3, lane & 7);
                            (0..nsb).filter(|sb| (group * nsb + sb) % 8 == slot).fold(
                                0f32,
                                |acc, sb| {
                                    acc + fma_item(build.dtype, superblock(sb), &row[of(sb)], l8)
                                },
                            )
                        })
                        .collect()
                }
                // Each half of the warp takes every other superblock.
                Kernel::Warp | Kernel::WarpI8 => (0..32)
                    .map(|lane| {
                        let (ix, itid) = (lane >> 4, lane & 15);
                        (ix..nsb).step_by(2).fold(0f32, |acc, sb| {
                            let w = superblock(sb);
                            match &quantized {
                                Some(q) => warp_i8_step(
                                    build.dtype,
                                    w,
                                    (&q.codes[of(sb)], &q.dact[sb * SUBS..(sb + 1) * SUBS]),
                                    itid,
                                    acc,
                                ),
                                None => warp_step(build.dtype, w, &row[of(sb)], itid, acc),
                            }
                        })
                    })
                    .collect(),
            };
            for ((_, out), (_, tree)) in floors.iter_mut().zip(TREES) {
                let mut groups = lanes.chunks(width).map(|g| tree(g.to_vec()));
                let first = groups.next().ok_or("a workgroup has lanes")?;
                let sum = groups.fold(first, |a, g| a + g);
                out.push(if build.res {
                    sum + ops.residual[o]
                } else {
                    sum
                });
            }
        }
    }
    Ok(floors)
}

/// Every shape of `shapes` on `build`, one backend for all of them. Each shape is held on its own
/// to its grid, its bound, its floor and the other trees, and prints its line; the case's score
/// carries the worst of them.
fn direct_case(build: Build, shapes: &'static [Shape]) -> DirectCase {
    DirectCase {
        family: "kq_gemv",
        label: match shapes {
            &[shape] => build.at(shape).label(),
            _ => format!("{} shapes", shapes.len()),
        },
        stems: build.stems(),
        judged: build.stem,
        tune: build.tune,
        prec: Some(match build.kernel {
            Kernel::WarpI8 => crate::precision::int8(Q8_PLAIN),
            Kernel::Fma | Kernel::Warp => F32_LINEAR,
        }),
        run: Box::new(move |be| {
            let mut failures = Vec::new();
            let mut order: Vec<(&'static str, usize, usize)> =
                TREES.iter().map(|&(name, _)| (name, 0, 0)).collect();
            let mut outputs = 0;
            // The shape with the output furthest into its bound, and the one whose RMS is
            // furthest over its floor, each with its label.
            let mut worst: Option<(String, Score)> = None;
            let mut nearest: Option<(String, Score)> = None;
            for &shape in shapes {
                let case = build.at(shape);
                let label = case.label();
                let ops = case.operands();
                let (got, grids) = capture_test_grids(|| case.run(be, &ops));
                // The runner reads the case's stems off its own capture, which this displaced.
                for &(kernel, grid) in &grids {
                    note_test_grid(kernel, grid);
                }
                let got = match got {
                    Ok(got) => got,
                    Err(why) => {
                        failures.push(format!("{label}: {why}"));
                        continue;
                    }
                };
                let groups = OUT_F.div_ceil(build.nr) * case.rows.div_ceil(4);
                let ran: Vec<&str> = grids.iter().map(|g| g.0).collect();
                if ran != build.stems() || grids.last().map(|g| g.1) != Some([groups as u32, 1, 1])
                {
                    failures.push(format!("{label}: launched {grids:?}, {groups} workgroups"));
                }
                let scored = match case.score(&got, &ops, subgroup_width(be)) {
                    Ok(scored) => scored,
                    Err(why) => {
                        failures.push(format!("{label}: {why}"));
                        continue;
                    }
                };
                say!(
                    "kq_gemv   {:<42} {label}: {}; {}",
                    build.stem,
                    scored.score,
                    scored.others
                );
                if let Err(why) = scored.score.verdict() {
                    failures.push(format!("{label}: {why}"));
                }
                if let Some(why) = scored.fail {
                    failures.push(format!("{label}: {why}"));
                }
                for (total, (_, host)) in order.iter_mut().zip(&scored.floors) {
                    let (d, n) = differ(&got, host);
                    total.1 += d;
                    total.2 += n;
                }
                let score = scored.score;
                outputs += score.n;
                if worst
                    .as_ref()
                    .is_none_or(|(_, s)| score.worst_ratio > s.worst_ratio)
                {
                    worst = Some((label.clone(), score.clone()));
                }
                if nearest
                    .as_ref()
                    .is_none_or(|(_, s)| score.rms_over_floor() > s.rms_over_floor())
                {
                    nearest = Some((label, score));
                }
            }
            let (score, note) = match worst.zip(nearest) {
                Some(((ratio_at, worst), (rms_at, nearest))) => (
                    Some(Score {
                        worst_ratio: worst.worst_ratio,
                        worst_index: worst.worst_index,
                        n: outputs,
                        ..nearest
                    }),
                    format!("the worst ratio is of {ratio_at}, the worst RMS of {rms_at}"),
                ),
                None => (None, "no shape was scored".into()),
            };
            Ok(Judged {
                score,
                rms: true,
                fail: (!failures.is_empty()).then(|| failures.join("; ")),
                note,
                order,
            })
        }),
    }
}

/// The builds the device can run: the int8 ones need an accelerated int8 dot.
fn runnable_builds() -> Vec<Build> {
    let Some(be) = backend(&[]) else {
        return Vec::new();
    };
    let i8_dot = be.caps().i8_dot;
    if !i8_dot {
        infr_testkit::note_skip(&"the exp_ int8 builds: no accelerated int8 dot");
    }
    builds()
        .into_iter()
        .filter(|b| i8_dot || b.kernel != Kernel::WarpI8)
        .collect()
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_gemv_matches_its_emulation() {
    let cases: Vec<DirectCase> = runnable_builds()
        .into_iter()
        .map(|b| direct_case(b, b.shapes()))
        .collect();
    if cases.is_empty() {
        infr_testkit::note_skip(&"kq_gemv: no Vulkan device");
        return;
    }
    run_direct_family("kq_gemv", cases);
}

/// The measurement of [`super::measure_reduction_orders`] for this family: one shape of the
/// one-row build of each kernel family and format.
pub(super) fn measure_kq_gemv_orders() {
    let cases = runnable_builds()
        .into_iter()
        .filter(|b| !b.mrow && !b.res && b.nr == if b.kernel == Kernel::Fma { 8 } else { 2 })
        .map(|b| direct_case(b, &DECODE_SHAPES[3..4]))
        .collect();
    super::direct::measure_direct_orders("kq_gemv", cases);
}

/// Run the build `stem` on `altered`'s operands, a fault in what the kernel reads: past the bound
/// of the reference of the unaltered operands, inside that of the altered ones.
fn planted_fault(what: &str, stem: &str, altered: impl Fn(&KqCase) -> Operands) {
    let build = builds()
        .into_iter()
        .find(|b| b.stem == stem)
        .expect("a build of the planted stem");
    let case = build.at(build.shapes()[2]);
    let Some(be) = backend(build.tune) else {
        infr_testkit::note_skip(&format_args!(
            "the planted {what} of `{stem}`: no Vulkan device"
        ));
        return;
    };
    if build.kernel == Kernel::WarpI8 && !be.caps().i8_dot {
        infr_testkit::note_skip(&format_args!(
            "the planted {what} of `{stem}`: no accelerated int8 dot"
        ));
        return;
    }
    let ops = case.operands();
    let altered = altered(&case);
    let got = case.run(&be, &altered).expect("the planted run");
    assert!(
        be.built_kernel_names().contains(&build.stem),
        "the run did not build `{stem}`"
    );
    let width = subgroup_width(&be);
    let caught = case.score(&got, &ops, width).unwrap().score;
    let err = caught
        .verdict()
        .expect_err("the planted fault must fail its case");
    assert!(
        err.contains("its bound"),
        "caught by the bound itself: {err}"
    );
    say!("planted {what} of `{stem}`, caught: {err}");
    case.score(&got, &altered, width)
        .unwrap()
        .score
        .verdict()
        .expect("the same output is right for the operands it ran on");
}

/// The last superblock of each activation row zeroed: what a kernel that skips it computes.
fn dropped_superblock(case: &KqCase) -> Operands {
    let mut ops = case.operands();
    for row in ops.x.chunks_mut(case.in_f) {
        row[case.in_f - SUPERBLOCK..].fill(0.0);
    }
    ops
}

/// The minimum scale of each output row's first Q4_K superblock cleared: what a kernel that leaves
/// out that block's minimum term computes.
fn cleared_minimum(case: &KqCase) -> Operands {
    let (elements, block_bytes) = infr_gguf::block_layout(case.build.dtype);
    let row_bytes = case.in_f / elements * block_bytes;
    case.operands_with(&|bytes| {
        for row in bytes.chunks_mut(row_bytes) {
            row[2..4].fill(0);
        }
    })
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_superblock_exceeds_the_kq_gemv_bound() {
    for stem in [
        "native_gemv_kq_fma_mrow_q4k",
        "native_gemv_kq_warp_q6k",
        "exp_native_gemv_kq_warp_i8_q4k",
    ] {
        planted_fault("dropped superblock", stem, dropped_superblock);
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_cleared_minimum_exceeds_the_kq_gemv_bound() {
    for stem in [
        "native_gemv_kq_fma_q4k",
        "native_gemv_kq_warp_mrow_q4k",
        "exp_native_gemv_kq_warp_i8_q4k_res",
    ] {
        planted_fault("cleared minimum", stem, cleared_minimum);
    }
}

#[test]
fn the_kq_gemv_cases_run_every_stem_of_their_rows() {
    use crate::precision_table::{BUILT_STEMS, TABLE, row_of};
    let expected: std::collections::BTreeSet<&str> = builds().iter().map(|b| b.stem).collect();
    let rows: std::collections::BTreeSet<&str> = BUILT_STEMS
        .iter()
        .copied()
        .filter(|s| row_of(TABLE, s).unwrap().case == Some("kq_gemv"))
        .collect();
    assert_eq!(expected, rows);
    assert_eq!(expected.len(), builds().len(), "a build is listed twice");
}

/// The host model is the kernels' arithmetic, so it has to lie inside the bound they are held to,
/// in every tree, and every tree within the floor's multiple: a model that read the wrong weights
/// or activations would not. One residual build of each kernel family and format, and of each
/// rows-per-workgroup where that decides which lane takes a superblock (the fma ones).
#[test]
fn the_kq_gemv_host_model_is_inside_the_bound() {
    for build in builds() {
        if !build.res || (build.kernel != Kernel::Fma && build.nr != 2) {
            continue;
        }
        for &shape in build.shapes() {
            let case = build.at(shape);
            let ops = case.operands();
            let (want, mag, k) = case.reference(&ops).unwrap();
            for width in [16, 32] {
                let floors = host_model(&case, &ops, width).unwrap();
                let at = format!("`{}` {} width {width}", build.stem, case.label());
                let rms = |host: &[f32]| bound::score(host, &want, &mag, k, &|_| 0.0).rms_ratio;
                let (_, fail) = conforming_floors(&floors, floors[0].0, &rms);
                assert_eq!(fail, None, "{at}");
                for (tree, host) in &floors {
                    let score = bound::score(host, &want, &mag, k, &|_| 0.0);
                    assert!(score.worst_ratio <= 1.0, "{at}, {tree}: {score}");
                }
            }
        }
    }
}
