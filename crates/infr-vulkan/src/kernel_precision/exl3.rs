//! The EXL3 trellis families of the per-kernel GPU harness (plan 23 S5h). EXL3 multiplies in the
//! rotated basis: `Hadamard(forward, suh)`, the `Linear` on the rotated weight `W_hat`, then
//! `Hadamard(inverse, svh / 128)`. One row runs the trellis GEMV (`exl3_mmv_*`), more rows
//! dequantize `W_hat` once (`exl3_dequant_*`) and take the f16-weight GEMM the weight would take as
//! an F16 one (`native_gemm_fma_f16`, or with `exl3.prefill_coopmat` on the cooperative-matrix
//! tile): that GEMM is S5d's `float_gemm_fma` and `float_gemm_coopmat` case, so only its inputs
//! are EXL3's.
//!
//! **The dequant is exact.** Each element of `W_hat` is a 16-bit window of the tile's bit ring
//! (integer shifts), hashed through the 3inst codebook (integer multiply, add, mask and xor), and
//! the sum of the two f16 halves of the result rounded to f16 once: integer arithmetic and one
//! correctly rounded operation. So every build (`_t2`, `_t4`, `_t8`, the tiles per workgroup) is
//! held to `infr_gguf::exl3::dequant_exl3_rotated`, bit for bit, at several bit widths. That is
//! the spec's exactness, not a model of an order.
//!
//! **Plan 23 S10** ([`measure_exl3_prefill_coopmat`]): `exl3.prefill_coopmat` (off by default
//! since `18d0cdb9`) keeps EXL3's prefill off the f16-operand coopmat GEMM, which rounds the
//! activations to f16 where the fma GEMM keeps them f32: a change of declared data type. The
//! measurement runs both GEMMs on what EXL3 hands them, `W_hat` from the host decoder and rotated
//! activations with an outlier, each against S5d's bound for the kernel that ran (the floor
//! `Order::CoopmatRdna3` on the RX 7900 XTX), and, since that bound is taken over the operands as
//! the kernel's descriptor rounds them and so cannot see the f16 rounding, each leg's offset from
//! one reference: the f64 product over the f32 activations.
//!
//! **The trellis GEMV** (`exl3_mmv_w*`, and `exl3_mmv_had_w*` with the forward rotation folded in)
//! writes one plane of `out_f` per k range, each judged on its own against the f64 dot over the
//! range: `BOUND_FACTOR·γ(n)·Σ|w·x|` for its `n` products ([`Bounded::sum`]), plus, after the
//! folded rotation, each activation's own error through `suh` and the butterflies. The floor is the
//! shader's order (four lanes per column each `fma`-ing their rows tile by tile, then
//! `((l0 + l1) + l2) + l3`) with the `fma` kept fused, [`MMV_FLOOR`]; the other candidates of
//! [`MMV_ORDERS`] (each accumulator's `fma` fused or not, and the lane sum reassociated two ways)
//! are checked to stay within the RMS multiple of it.
//!
//! **The Hadamard kernels** (`hadamard_s128`, `hadamard`, and `exl3_reduce_had`, which sums the
//! GEMV's planes, rotates each 128-block back and multiplies by `svh`) are adds, subtracts and one
//! multiply each, every one rounded once: the bound is that chain's. `exl3_reduce_had` is held
//! against the planes the GPU wrote, so its case sees its own rounding only. None has a product
//! that feeds an add in one expression, and each butterfly is one add or subtract, so the
//! transforms' floor is the one conforming order. So is `exl3_reduce_had`'s at one or two planes;
//! past two, its reassociated plane sums ([`PLANE_SUMS`]) are checked to stay within the RMS
//! multiple of the in-order floor.
//!
//! **Planted faults**: the dequant decoded at the wrong bit width disagrees with the GPU; copies of
//! `exl3_mmv_w1` and of the folded `exl3_mmv_had_w1` that accumulate in f16 exceed the bound (the
//! precision-class plants); a forward Hadamard scored as the inverse exceeds the bound.

use super::direct::{
    down, down_f32, measure_direct_orders, record, run_direct_family, up, up_f32, zeros,
    DirectCase, Judged,
};
use super::elementwise::Bounded;
use super::moe::{
    bounded_score, conforming_floors, order_figures, Floors, FUSED, ORDINARY_MAX, OUTLIER,
    OUTLIER_SWEEP, WRITTEN,
};
use super::{expected_stem, run, score_run, Case, Inputs, Lcg};
use crate::precision::F32_LINEAR;
use half::f16;
use infr_core::backend::BufferUsage;
use infr_core::tensor::DType;

/// The case ids of these families, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 4] = ["exl3_dequant", "exl3_mmv", "exl3_reduce_had", "hadamard"];

/// A trellis of `in_f × out_f` weights at `bits` bits each: any bits are a valid trellis.
fn trellis(in_f: usize, out_f: usize, bits: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg::new(seed);
    (0..in_f * out_f * bits / 8)
        .map(|_| rng.bits() as u8)
        .collect()
}

/// Run the dequant build of `tiles` tiles per workgroup: `W_hat`'s f16 bits.
fn run_dequant(
    be: &crate::VulkanBackend,
    t: &[u8],
    (in_f, out_f, bits, tiles): (usize, usize, usize, usize),
) -> Result<Vec<u16>, String> {
    let bt = up(be, t, BufferUsage::Activations);
    let dst = zeros(be, in_f * out_f * 2);
    record(be, |rec| {
        rec.exl3_dequant_tiles(bt.as_ref(), dst.as_ref(), in_f, out_f, bits, tiles)
            .map_err(|e| e.to_string())
    })?;
    Ok(bytemuck::cast_slice(&down(be, dst.as_ref(), in_f * out_f * 2)).to_vec())
}

/// The host decoder's `W_hat` bits at `bits` bits, in the GPU's layout: `exl3_dequant` stores
/// `[out][in]` (the f16 GEMM's weight), `dequant_exl3_rotated` returns `[in][out]`.
fn host_what(t: &[u8], in_f: usize, out_f: usize, bits: usize) -> Vec<u16> {
    let w = infr_gguf::exl3::dequant_exl3_rotated(t, in_f, out_f, bits).expect("a whole trellis");
    (0..in_f * out_f)
        .map(|i| w[(i % in_f) * out_f + i / in_f].to_bits())
        .collect()
}

/// `got` against `want`, bit for bit.
fn judge_exact(got: &[u16], want: &[u16]) -> Judged {
    let bad = got.iter().zip(want).filter(|(a, b)| a != b).count();
    Judged {
        score: None,
        rms: false,
        fail: (bad > 0).then(|| format!("{bad} of {} elements differ from the host", want.len())),
        note: format!("{} elements bit for bit", want.len()),
        order: Vec::new(),
    }
}

const DEQUANT_IN: usize = 256;
const DEQUANT_OUT: usize = 128;

fn dequant_case(bits: usize, tiles: usize) -> DirectCase {
    let stem = match tiles {
        2 => "exl3_dequant_t2",
        4 => "exl3_dequant_t4",
        _ => "exl3_dequant_t8",
    };
    DirectCase {
        family: "exl3_dequant",
        label: format!("bits={bits} in={DEQUANT_IN} out={DEQUANT_OUT}"),
        stems: vec![stem],
        judged: stem,
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let t = trellis(
                DEQUANT_IN,
                DEQUANT_OUT,
                bits,
                bits as u64 * 97 + tiles as u64,
            );
            let got = run_dequant(be, &t, (DEQUANT_IN, DEQUANT_OUT, bits, tiles))?;
            Ok(judge_exact(
                &got,
                &host_what(&t, DEQUANT_IN, DEQUANT_OUT, bits),
            ))
        }),
    }
}

fn cases() -> Vec<DirectCase> {
    let mut out = Vec::new();
    for tiles in [2, 4, 8] {
        for bits in [1, 2, 3, 4, 5, 8] {
            out.push(dequant_case(bits, tiles));
        }
    }
    out.extend(mmvs().into_iter().map(mmv_case));
    out.extend(mmvs().into_iter().filter(|c| c.rotated).map(reduce_case));
    for (rows, n, block) in HADS {
        for inverse in [false, true] {
            out.push(had_case(Had {
                rows,
                n,
                block,
                inverse,
            }));
        }
    }
    out
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn exl3_dequant_matches_its_emulation() {
    run_direct_family("exl3_dequant", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn exl3_mmv_matches_its_emulation() {
    run_direct_family("exl3_mmv", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn exl3_reduce_had_matches_its_emulation() {
    run_direct_family("exl3_reduce_had", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn hadamard_matches_its_emulation() {
    run_direct_family("hadamard", cases());
}

/// MEASUREMENT: the order figures of the GEMV and the Hadamard kernels (the dequant is exact and
/// has none).
pub(super) fn measure_exl3_orders() {
    let ordered = cases()
        .into_iter()
        .filter(|c| c.family != "exl3_dequant")
        .collect();
    measure_direct_orders("exl3", ordered);
}

/// `exl3_mmv.comp`'s accumulates, and the planted copy's, whose running sums clear their low 13
/// mantissa bits (keeping f16's ten) after every `fma`. Integer bitmask truncation keeps the copy
/// free of the f16 extensions, prevents drivers from eliding an `unpackHalf2x16(packHalf2x16(…))`
/// round-trip back to f32, and avoids driver-dependent `packHalf2x16` rounding modes.
const MMV_ACC_LINES: [(&str, &str); 2] = [
    (
        "acc0 = fma(w, xr[j & 3u], acc0);",
        "acc0 = uintBitsToFloat(floatBitsToUint(fma(w, xr[j & 3u], acc0)) & 0xFFFFE000u);",
    ),
    (
        "acc1 = fma(w, xr[j & 3u], acc1);",
        "acc1 = uintBitsToFloat(floatBitsToUint(fma(w, xr[j & 3u], acc1)) & 0xFFFFE000u);",
    ),
];

/// The precision-class plant: copies of `exl3_mmv_w1` and of the folded `exl3_mmv_had_w1` that
/// accumulate in f16, compiled by `glslc` from each build's own arguments, and the unedited
/// sources compiled the same way, all run on the same operands. The unedited kernels pass; the
/// copies fail the bound. The activations are ordinary, so the f16 sums stay finite.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_f16_trellis_accumulate_exceeds_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted f16 trellis accumulate: no Vulkan device");
        return;
    };
    for (rotated, stem, planted_name) in [
        (false, "exl3_mmv_w1", "exl3_mmv_w1_f16_acc_planted"),
        (true, "exl3_mmv_had_w1", "exl3_mmv_had_w1_f16_acc_planted"),
    ] {
        let c = Mmv {
            in_f: 512,
            out_f: MMV_OUT,
            bits: 4,
            splits: 1,
            warps: 1,
            rotated,
            magnitude: ORDINARY_MAX,
        };
        assert_eq!(c.gemv_stem(), stem);
        let inp = c.inputs();
        let words: Vec<u32> = inp
            .trellis
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        let mut push = [0u8; 16];
        for (i, v) in [c.in_f, c.out_f, c.bits, c.splits].into_iter().enumerate() {
            push[i * 4..i * 4 + 4].copy_from_slice(&(v as u32).to_ne_bytes());
        }
        // The folded build reads `suh` before its output; at one split its one plane is the
        // GEMV's output either way.
        let mut inputs: Vec<&[f32]> = vec![bytemuck::cast_slice(&words), &inp.x];
        if rotated {
            inputs.push(&inp.suh);
        }
        let groups = (c.out_f / infr_gguf::exl3::TILE) as u32;
        let run = |name: &'static str, spv: &[u32]| {
            let kern = be.kernel(name, spv, inputs.len() + 1, 16);
            be.run_kernel(kern, &inputs, c.out_f, &push, groups)
                .expect("run the trellis GEMV")
        };
        let built = run(stem, &super::elementwise::edited(stem, &[]));
        c.judge_planes(&inp, &built)
            .verdict()
            .unwrap_or_else(|why| panic!("the unedited {stem} passes: {why}"));
        let planted = super::elementwise::edited(stem, &MMV_ACC_LINES);
        let got = run(planted_name, &planted);
        assert!(got.iter().all(|v| v.is_finite()), "the f16 sum overflowed");
        let err = c
            .judge_planes(&inp, &got)
            .verdict()
            .expect_err("an f16 accumulator must exceed the bound");
        say!("planted f16 trellis accumulate in {stem}, caught by the bound: {err}");
    }
}

/// A Hadamard transform run in the wrong direction: the GPU's forward transform scored against
/// the inverse one of the same operands (signs after the butterflies instead of before).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_rotation_direction_exceeds_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted rotation direction: no Vulkan device");
        return;
    };
    let h = Had {
        rows: 3,
        n: 384,
        block: BLOCK,
        inverse: false,
    };
    let (x, signs) = h.inputs();
    let got = h.run(&be, &x, &signs).unwrap();
    judge_one_order(&got, &h.want(&x, &signs, false))
        .verdict()
        .expect("the right direction passes");
    let err = judge_one_order(&got, &h.want(&x, &signs, true))
        .verdict()
        .expect_err("the other direction must exceed the bound");
    say!("planted wrong rotation direction, caught by the bound: {err}");
}

/// The dequant decoded at the wrong bit width: the GPU's 4-bit `W_hat` against the host's decode
/// of the same bytes at 2 bits (the geometry holds: twice the elements).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_trellis_width_disagrees_with_the_gpu() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted trellis width: no Vulkan device");
        return;
    };
    let t = trellis(DEQUANT_IN, DEQUANT_OUT, 4, 5);
    let got = run_dequant(&be, &t, (DEQUANT_IN, DEQUANT_OUT, 4, 4)).unwrap();
    judge_exact(&got, &host_what(&t, DEQUANT_IN, DEQUANT_OUT, 4))
        .verdict()
        .expect("the right width matches");
    let wrong = host_what(&t, 2 * DEQUANT_IN, DEQUANT_OUT, 2);
    let err = judge_exact(&got, &wrong[..got.len()])
        .verdict()
        .expect_err("a wrong width must disagree");
    say!("planted wrong trellis width, caught: {err}");
}

// ─── the Hadamard transforms ──────────────────────────────────────────────────────────────────

/// The rotation block of EXL3 (`infr_gguf::exl3::HADAMARD_BLOCK`), which `exl3_mmv_had_w*` and
/// `exl3_reduce_had` hard-code.
const BLOCK: usize = infr_gguf::exl3::HADAMARD_BLOCK;

/// The unnormalized Walsh-Hadamard butterflies over `blk` (`hadamard.glsl`'s `HAD_STAGES`):
/// stride 1, 2, … up to half the block, each pair `(a, b)` replaced by `f(a, b)`. The pairs of
/// one stage are disjoint, so the order within a stage does not matter.
fn butterflies<T: Copy>(blk: &mut [T], f: impl Fn(T, T) -> (T, T)) {
    let mut len = 1;
    while len < blk.len() {
        for i in (0..blk.len()).filter(|i| i % (2 * len) < len) {
            (blk[i], blk[i + len]) = f(blk[i], blk[i + len]);
        }
        len *= 2;
    }
}

/// One rotation block in all three forms the cases need: the bound (each `±` a rounded add),
/// the host's f32 evaluation in the kernel's one order, and each output's magnitude (the sum of
/// its inputs' magnitudes).
fn rotate_block(b: &mut [Bounded], f: &mut [f32], m: &mut [f64]) {
    butterflies(b, |a, c| (a.add(c), a.sub(c)));
    butterflies(f, |a, c| (a + c, a - c));
    butterflies(m, |a, c| (a + c, a + c));
}

/// What a case's outputs are held to: each output's bound and magnitude, and the host's
/// evaluation in the kernel's order (the floor).
struct Want {
    bounded: Vec<Bounded>,
    mag: Vec<f64>,
    host: Vec<f32>,
}

/// `x` as it is, exact.
fn as_is(x: &[f32]) -> Want {
    Want {
        bounded: x.iter().map(|&v| Bounded::exact(v)).collect(),
        mag: x.iter().map(|&v| f64::from(v).abs()).collect(),
        host: x.to_vec(),
    }
}

/// `x` times `scale` elementwise (each product rounded once), as a [`Want`].
fn scaled(x: &[f32], scale: impl Fn(usize) -> f32) -> Want {
    Want {
        bounded: (0..x.len())
            .map(|i| Bounded::exact(x[i]).mul(Bounded::exact(scale(i))))
            .collect(),
        mag: (0..x.len())
            .map(|i| f64::from(x[i]).abs() * f64::from(scale(i)).abs())
            .collect(),
        host: (0..x.len()).map(|i| x[i] * scale(i)).collect(),
    }
}

/// `w` through the butterflies of every `block`-wide block.
fn rotate(mut w: Want, block: usize) -> Want {
    for ((b, f), m) in w
        .bounded
        .chunks_mut(block)
        .zip(w.host.chunks_mut(block))
        .zip(w.mag.chunks_mut(block))
    {
        rotate_block(b, f, m);
    }
    w
}

/// `got` against `w` with its floor, and the order figure of the kernel's one order. The
/// Hadamard kernels have no product that feeds an add in one expression (each multiply is stored
/// before the butterflies read it, or is the last step), so no contraction is open to a driver,
/// and each butterfly is one add or subtract: the floor is the only conforming order. So is
/// `exl3_reduce_had`'s at one or two planes ([`Mmv::judge_reduce`]).
fn judge_one_order(got: &[f32], w: &Want) -> Judged {
    Judged {
        score: Some(bounded_score(
            got,
            &w.bounded,
            &w.mag,
            &|_| 0.0,
            Some(&w.host),
        )),
        rms: true,
        fail: None,
        note: "one conforming order".into(),
        order: order_figures(got, &[(WRITTEN, w.host.clone())]),
    }
}

/// One standalone Hadamard transform: `rows` rows of `n`, in `block`-wide blocks, the signs
/// applied before the butterflies (forward) or after them (inverse).
#[derive(Clone, Copy)]
struct Had {
    rows: usize,
    n: usize,
    block: usize,
    inverse: bool,
}

impl Had {
    /// The build `Recorder::hadamard` takes for the block.
    fn stem(self) -> &'static str {
        if self.block <= BLOCK {
            "hadamard_s128"
        } else {
            "hadamard"
        }
    }

    fn inputs(self) -> (Vec<f32>, Vec<f32>) {
        let mut rng = Lcg::new((self.rows * self.n + self.block) as u64 + u64::from(self.inverse));
        let x = (0..self.rows * self.n)
            .map(|_| rng.value(false, 3.0))
            .collect();
        let signs = (0..self.n).map(|_| rng.value(false, 1.0)).collect();
        (x, signs)
    }

    /// The transform of `x`, forward or inverse as `inverse` says (the plant asks for the
    /// direction the GPU did not run).
    fn want(self, x: &[f32], signs: &[f32], inverse: bool) -> Want {
        let sign = |i: usize| signs[i % self.n];
        if inverse {
            let mut w = rotate(as_is(x), self.block);
            for (i, ((b, f), m)) in w
                .bounded
                .iter_mut()
                .zip(&mut w.host)
                .zip(&mut w.mag)
                .enumerate()
            {
                *b = b.mul(Bounded::exact(sign(i)));
                *f *= sign(i);
                *m *= f64::from(sign(i)).abs();
            }
            w
        } else {
            rotate(scaled(x, sign), self.block)
        }
    }

    fn run(self, be: &crate::VulkanBackend, x: &[f32], signs: &[f32]) -> Result<Vec<f32>, String> {
        let bx = up_f32(be, x, BufferUsage::Activations);
        let bs = up_f32(be, signs, BufferUsage::Activations);
        let y = zeros(be, x.len() * 4);
        record(be, |rec| {
            rec.hadamard(
                bx.as_ref(),
                bs.as_ref(),
                y.as_ref(),
                self.rows,
                self.n,
                self.block,
                self.inverse,
            )
            .map_err(|e| e.to_string())
        })?;
        Ok(down_f32(be, y.as_ref(), x.len()))
    }
}

/// The narrow build at blocks below, at and (by rows) across its 128-element chunk, the last
/// chunk partial; the wide build up to its largest block.
const HADS: [(usize, usize, usize); 6] = [
    (5, 96, 32),
    (3, 384, 64),
    (3, 384, BLOCK),
    (2, 512, 256),
    (3, 1024, 512),
    (1, 4096, 4096),
];

fn had_case(h: Had) -> DirectCase {
    DirectCase {
        family: "hadamard",
        label: format!(
            "{} rows={} n={} block={}",
            if h.inverse { "inverse" } else { "forward" },
            h.rows,
            h.n,
            h.block
        ),
        stems: vec![h.stem()],
        judged: h.stem(),
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let (x, signs) = h.inputs();
            let got = h.run(be, &x, &signs)?;
            Ok(judge_one_order(&got, &h.want(&x, &signs, h.inverse)))
        }),
    }
}

// ─── the trellis GEMV ─────────────────────────────────────────────────────────────────────────

/// The order the GEMV's floor takes, measured on RADV (RX 7900 XTX and the Raphael iGPU): the
/// shader's `fma` kept fused and its lanes added as written. The other candidates are in
/// [`MMV_ORDERS`].
const MMV_FLOOR: &str = FUSED;

/// How a column's four lane sums are added at the end.
#[derive(Clone, Copy)]
enum LaneSum {
    /// `((l0 + l1) + l2) + l3`, as the shader writes it.
    Chain,
    /// `(l0 + l1) + (l2 + l3)`.
    Paired,
    /// `((l3 + l2) + l1) + l0`.
    Reversed,
}

/// One candidate order of the GEMV: its name, whether each accumulator (`acc0`, columns 0 to 7
/// of a strip; `acc1`, columns 8 to 15) keeps its `fma` fused, and the lane sum.
struct MmvOrder {
    name: &'static str,
    fused: [bool; 2],
    lanes: LaneSum,
}

/// The candidates each GEMV case evaluates, [`MMV_FLOOR`] first: GLSL lets a driver round a
/// non-`precise` `fma`'s product apart, per instruction, so each accumulator fused or not; and the
/// lane sum reassociated two ways.
const MMV_ORDERS: [MmvOrder; 6] = [
    MmvOrder {
        name: MMV_FLOOR,
        fused: [true, true],
        lanes: LaneSum::Chain,
    },
    MmvOrder {
        name: WRITTEN,
        fused: [false, false],
        lanes: LaneSum::Chain,
    },
    MmvOrder {
        name: "acc0 fused, acc1 written",
        fused: [true, false],
        lanes: LaneSum::Chain,
    },
    MmvOrder {
        name: "acc0 written, acc1 fused",
        fused: [false, true],
        lanes: LaneSum::Chain,
    },
    MmvOrder {
        name: "fma-contracted, lanes paired",
        fused: [true, true],
        lanes: LaneSum::Paired,
    },
    MmvOrder {
        name: "fma-contracted, lanes reversed",
        fused: [true, true],
        lanes: LaneSum::Reversed,
    },
];

/// How `exl3_reduce_had` may add a column's planes: in order as written (`0 + p0 + p1 + …`), and
/// two reassociations, which differ from it only past two planes.
#[derive(Clone, Copy)]
enum PlaneSum {
    InOrder,
    Reversed,
    Paired,
}

/// The plane sums' names, [`PlaneSum::InOrder`] (the floor) first.
const PLANE_SUMS: [(&str, PlaneSum); 3] = [
    (WRITTEN, PlaneSum::InOrder),
    ("planes reversed", PlaneSum::Reversed),
    ("planes paired", PlaneSum::Paired),
];

impl PlaneSum {
    fn add(self, p: &[f32]) -> f32 {
        match self {
            PlaneSum::InOrder => p.iter().fold(0f32, |acc, &v| acc + v),
            PlaneSum::Reversed => p.iter().rev().fold(0f32, |acc, &v| acc + v),
            PlaneSum::Paired => {
                let mut v = p.to_vec();
                while v.len() > 1 {
                    v = v.chunks(2).map(|c| c.iter().sum()).collect();
                }
                v[0]
            }
        }
    }
}

/// One trellis GEMV case: the geometry, the build, and the activation at [`OUTLIER_COLUMN`].
/// `rotated` runs `exl3_mmv_rotated` (`exl3_mmv_had_w*` and `exl3_reduce_had`) on un-rotated
/// activations; otherwise `exl3_mmv_w*`, with `splitk_reduce` where `splits > 1`, on activations
/// already rotated.
#[derive(Clone, Copy)]
struct Mmv {
    in_f: usize,
    out_f: usize,
    bits: usize,
    splits: usize,
    warps: usize,
    rotated: bool,
    magnitude: f32,
}

/// The operands of one [`Mmv`] run.
struct MmvInputs {
    trellis: Vec<u8>,
    x: Vec<f32>,
    suh: Vec<f32>,
    svh: Vec<f32>,
}

impl Mmv {
    fn label(self) -> String {
        format!(
            "{}bits={} in={} out={} splits={} x[{OUTLIER_COLUMN}]={}",
            if self.rotated { "rotated " } else { "" },
            self.bits,
            self.in_f,
            self.out_f,
            self.splits,
            self.magnitude
        )
    }

    fn gemv_stem(self) -> &'static str {
        match (self.rotated, self.warps) {
            (false, 1) => "exl3_mmv_w1",
            (false, 2) => "exl3_mmv_w2",
            (false, _) => "exl3_mmv_w4",
            (true, 1) => "exl3_mmv_had_w1",
            (true, 2) => "exl3_mmv_had_w2",
            (true, _) => "exl3_mmv_had_w4",
        }
    }

    fn stems(self) -> Vec<&'static str> {
        match (self.rotated, self.splits) {
            (true, _) => vec![self.gemv_stem(), "exl3_reduce_had"],
            (false, 1) => vec![self.gemv_stem()],
            (false, _) => vec![self.gemv_stem(), "splitk_reduce"],
        }
    }

    fn inputs(self) -> MmvInputs {
        let seed = (self.in_f * 31 + self.bits * 7 + self.splits) as u64 + u64::from(self.rotated);
        let mut rng = Lcg::new(seed);
        let x = if self.rotated {
            let mut x: Vec<f32> = (0..self.in_f).map(|_| rng.value(false, 3.0)).collect();
            x[OUTLIER_COLUMN] = self.magnitude;
            x
        } else {
            rotated(1, self.in_f, seed, self.magnitude)
        };
        let suh = (0..self.in_f).map(|_| rng.value(false, 1.0)).collect();
        // The `1 / 128` both unnormalized rotations owe is folded into `svh`, as the loader does.
        let svh = (0..self.out_f)
            .map(|_| rng.value(false, 1.0) / BLOCK as f32)
            .collect();
        MmvInputs {
            trellis: trellis(self.in_f, self.out_f, self.bits, seed),
            x,
            suh,
            svh,
        }
    }

    /// The input tiles split `s` of `splits` reads, as `exl3_mmv.comp` cuts them.
    fn split_tiles(self, s: usize) -> std::ops::Range<usize> {
        let tk = self.in_f / infr_gguf::exl3::TILE;
        let per = tk.div_ceil(self.splits);
        let kt0 = (s * per).min(tk);
        kt0..(kt0 + per).min(tk)
    }

    /// The activation the GEMV multiplies: `x` itself, or `x` through the forward rotation
    /// (`suh` applied, then the butterflies of each 128-block).
    fn x_hat(self, inp: &MmvInputs) -> Want {
        if self.rotated {
            rotate(scaled(&inp.x, |i| inp.suh[i]), BLOCK)
        } else {
            as_is(&inp.x)
        }
    }

    /// The GEMV's planes (`splits` of `out_f`) against `w_hat` (`[in][out]`) and the activation
    /// `xh`: each output's bound, its magnitude, and the host's evaluation in each candidate
    /// order of [`MMV_ORDERS`]. Per output column, four lanes each take rows `2t`, `2t + 1`,
    /// `2t + 8`, `2t + 9` of every 16-row tile in the split's range, tile by tile, into one
    /// accumulator; the column is then `((l0 + l1) + l2) + l3`.
    fn planes(self, w_hat: &[f32], xh: &Want) -> (Vec<Bounded>, Vec<f64>, Floors) {
        let tile = infr_gguf::exl3::TILE;
        let (n, out_f) = (self.splits * self.out_f, self.out_f);
        let (mut want, mut mag) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut floors: Floors = MMV_ORDERS.iter().map(|o| (o.name, Vec::new())).collect();
        for s in 0..self.splits {
            let tiles = self.split_tiles(s);
            for col in 0..out_f {
                let rows = |t: usize| {
                    tiles
                        .clone()
                        .flat_map(move |kt| [0, 1, 8, 9].map(|d| kt * tile + 2 * t + d))
                };
                let terms = (0..4).flat_map(rows).map(|r| {
                    let w = f64::from(w_hat[r * out_f + col]);
                    let b = xh.bounded[r];
                    Bounded {
                        v: w * b.v,
                        e: w.abs() * b.e,
                    }
                });
                want.push(Bounded::sum(terms.clone()));
                mag.push(terms.map(|t| t.v.abs()).sum());
                for (o, (_, host)) in MMV_ORDERS.iter().zip(&mut floors) {
                    let fused = o.fused[(col % tile) / 8];
                    let lane = |t| {
                        rows(t).fold(0f32, |acc, r| {
                            let (w, x) = (w_hat[r * out_f + col], xh.host[r]);
                            if fused {
                                w.mul_add(x, acc)
                            } else {
                                acc + w * x
                            }
                        })
                    };
                    let l = [lane(0), lane(1), lane(2), lane(3)];
                    host.push(match o.lanes {
                        LaneSum::Chain => ((l[0] + l[1]) + l[2]) + l[3],
                        LaneSum::Paired => (l[0] + l[1]) + (l[2] + l[3]),
                        LaneSum::Reversed => ((l[3] + l[2]) + l[1]) + l[0],
                    });
                }
            }
        }
        (want, mag, floors)
    }

    fn run(self, be: &crate::VulkanBackend, inp: &MmvInputs) -> Result<MmvOut, String> {
        let (in_f, out_f, bits, splits) = (self.in_f, self.out_f, self.bits, self.splits);
        let t = up(be, &inp.trellis, BufferUsage::Activations);
        let x = up_f32(be, &inp.x, BufferUsage::Activations);
        let suh = up_f32(be, &inp.suh, BufferUsage::Activations);
        let svh = up_f32(be, &inp.svh, BufferUsage::Activations);
        let partials = zeros(be, splits * out_f * 4);
        let y = zeros(be, out_f * 4);
        record(be, |rec| {
            let (t, x, p, y) = (t.as_ref(), x.as_ref(), partials.as_ref(), y.as_ref());
            if self.rotated {
                rec.exl3_mmv_rotated_warps(
                    t,
                    x,
                    suh.as_ref(),
                    p,
                    svh.as_ref(),
                    y,
                    in_f,
                    out_f,
                    bits,
                    splits,
                    self.warps,
                )
            } else {
                rec.exl3_mmv_warps(t, x, p, y, in_f, out_f, bits, splits, self.warps)
            }
            .map_err(|e| e.to_string())
        })?;
        // The unrotated build writes `y` itself at one split; every other run leaves the planes
        // in `partials`.
        let planes = if !self.rotated && splits == 1 {
            down_f32(be, y.as_ref(), out_f)
        } else {
            down_f32(be, partials.as_ref(), splits * out_f)
        };
        Ok(MmvOut {
            planes,
            dst: down_f32(be, y.as_ref(), out_f),
        })
    }

    /// The GEMV's planes against the bound, the floor in [`MMV_FLOOR`] and the conforming check.
    fn judge_planes(self, inp: &MmvInputs, got: &[f32]) -> Judged {
        let w_hat = w_hat_f32(&inp.trellis, self.in_f, self.out_f, self.bits);
        let (want, mag, floors) = self.planes(&w_hat, &self.x_hat(inp));
        let (others, fail) = conforming_floors(&floors, MMV_FLOOR, &|h| {
            bounded_score(h, &want, &mag, &|_| 0.0, None).rms_ratio
        });
        Judged {
            score: Some(bounded_score(
                got,
                &want,
                &mag,
                &|_| 0.0,
                Some(
                    &floors
                        .iter()
                        .find(|(name, _)| *name == MMV_FLOOR)
                        .expect("the floor is a candidate")
                        .1,
                ),
            )),
            rms: true,
            fail,
            note: others,
            order: order_figures(got, &floors),
        }
    }

    /// `exl3_reduce_had`'s output against the planes the GPU wrote: their sum (the host's in
    /// `sum`'s order, or the one plane as read), the butterflies of each 128-block, then `svh`.
    fn reduce_want(self, planes: &[f32], svh: &[f32], sum: PlaneSum) -> Want {
        let out_f = self.out_f;
        let plane = |c: usize| (0..self.splits).map(move |s| planes[s * out_f + c]);
        let sums = Want {
            bounded: (0..out_f)
                .map(|c| match self.splits {
                    1 => Bounded::exact(planes[c]),
                    _ => Bounded::sum(plane(c).map(Bounded::exact)),
                })
                .collect(),
            mag: (0..out_f)
                .map(|c| plane(c).map(|p| f64::from(p).abs()).sum())
                .collect(),
            host: (0..out_f)
                .map(|c| match self.splits {
                    1 => planes[c],
                    _ => sum.add(&plane(c).collect::<Vec<_>>()),
                })
                .collect(),
        };
        let mut w = rotate(sums, BLOCK);
        for (c, ((b, f), m)) in w
            .bounded
            .iter_mut()
            .zip(&mut w.host)
            .zip(&mut w.mag)
            .enumerate()
        {
            *b = b.mul(Bounded::exact(svh[c]));
            *f *= svh[c];
            *m *= f64::from(svh[c]).abs();
        }
        w
    }

    /// `exl3_reduce_had`'s output against the planes the GPU wrote. At one or two planes its
    /// order is the only conforming one (`0 + p0 + p1` cannot be reassociated); past two the
    /// reassociated plane sums of [`PLANE_SUMS`] are checked to stay within the RMS multiple of
    /// the in-order floor.
    fn judge_reduce(self, got: &[f32], planes: &[f32], svh: &[f32]) -> Judged {
        let want = self.reduce_want(planes, svh, PlaneSum::InOrder);
        if self.splits <= 2 {
            return judge_one_order(got, &want);
        }
        let floors: Floors = PLANE_SUMS
            .iter()
            .map(|&(name, sum)| (name, self.reduce_want(planes, svh, sum).host))
            .collect();
        let (others, fail) = conforming_floors(&floors, WRITTEN, &|h| {
            bounded_score(h, &want.bounded, &want.mag, &|_| 0.0, None).rms_ratio
        });
        Judged {
            score: Some(bounded_score(
                got,
                &want.bounded,
                &want.mag,
                &|_| 0.0,
                Some(&want.host),
            )),
            rms: true,
            fail,
            note: others,
            order: order_figures(got, &floors),
        }
    }
}

/// What one [`Mmv`] run wrote: the GEMV's planes and the projection's output.
struct MmvOut {
    planes: Vec<f32>,
    dst: Vec<f32>,
}

/// `W_hat` (`[in][out]`) as the f32 values the GEMV multiplies.
fn w_hat_f32(t: &[u8], in_f: usize, out_f: usize, bits: usize) -> Vec<f32> {
    infr_gguf::exl3::dequant_exl3_rotated(t, in_f, out_f, bits)
        .expect("a whole trellis")
        .iter()
        .map(|h| h.to_f32())
        .collect()
}

/// The output width of every GEMV case: two rotation blocks, sixteen strips.
const MMV_OUT: usize = 256;

/// Every build both ways, at one split and at a split count whose ranges cut the rotation
/// blocks; a long input over many splits with the outlier; and the widest trellis.
fn mmvs() -> Vec<Mmv> {
    let mut out = Vec::new();
    for rotated in [false, true] {
        let c = |in_f, bits, splits, warps, magnitude| Mmv {
            in_f,
            out_f: MMV_OUT,
            bits,
            splits,
            warps,
            rotated,
            magnitude,
        };
        for warps in [1, 2, 4] {
            out.push(c(512, 4, 1, warps, ORDINARY_MAX));
            out.push(c(1024, 2, 5, warps, ORDINARY_MAX));
        }
        out.push(c(512, 8, 2, 2, ORDINARY_MAX));
        out.push(c(super::LONG_K, 3, 8, 4, OUTLIER));
    }
    out
}

fn mmv_case(c: Mmv) -> DirectCase {
    DirectCase {
        family: "exl3_mmv",
        label: c.label(),
        stems: c.stems(),
        judged: c.gemv_stem(),
        tune: &[],
        prec: Some(F32_LINEAR),
        run: Box::new(move |be| {
            let inp = c.inputs();
            let out = c.run(be, &inp)?;
            Ok(c.judge_planes(&inp, &out.planes))
        }),
    }
}

fn reduce_case(c: Mmv) -> DirectCase {
    DirectCase {
        family: "exl3_reduce_had",
        label: c.label(),
        stems: c.stems(),
        judged: "exl3_reduce_had",
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let inp = c.inputs();
            let out = c.run(be, &inp)?;
            Ok(c.judge_reduce(&out.dst, &out.planes, &inp.svh))
        }),
    }
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// `host` within `want`'s bound everywhere, or a panic naming `what`.
fn host_within(what: &str, host: &[f32], want: &[Bounded], mag: &[f64]) {
    let s = bounded_score(host, want, mag, &|_| 0.0, None);
    assert!(
        s.worst_ratio <= 1.0,
        "{what}: the host is outside the bound: {s}"
    );
}

/// Every candidate order's host evaluation sits inside the bound its case derives: the GEMV's
/// planes in each of [`MMV_ORDERS`] for every case of [`mmvs`], `exl3_reduce_had` on those planes
/// in each of [`PLANE_SUMS`], and every [`HADS`] transform both ways. A bound too tight for a
/// conforming order would fail here first.
#[test]
fn every_candidate_order_sits_inside_its_bound() {
    for c in mmvs() {
        let inp = c.inputs();
        let w_hat = w_hat_f32(&inp.trellis, c.in_f, c.out_f, c.bits);
        let (want, mag, floors) = c.planes(&w_hat, &c.x_hat(&inp));
        assert_eq!(floors.len(), MMV_ORDERS.len());
        for (name, host) in &floors {
            host_within(&format!("{} {name}", c.label()), host, &want, &mag);
        }
        if c.rotated {
            for (name, sum) in PLANE_SUMS {
                let w = c.reduce_want(&floors[0].1, &inp.svh, sum);
                let what = format!("{} reduce {name}", c.label());
                host_within(&what, &w.host, &w.bounded, &w.mag);
            }
        }
    }
    for (rows, n, block) in HADS {
        for inverse in [false, true] {
            let h = Had {
                rows,
                n,
                block,
                inverse,
            };
            let (x, signs) = h.inputs();
            let w = h.want(&x, &signs, inverse);
            let what = format!("hadamard rows={rows} n={n} block={block} inverse={inverse}");
            host_within(&what, &w.host, &w.bounded, &w.mag);
        }
    }
}

/// The butterflies are the Walsh-Hadamard matrix: applied twice they give `block` times the
/// input (`H·H = block·I`), checked on small integers, whose f64 sums are exact, at every block
/// [`HADS`] runs.
#[test]
fn the_butterflies_applied_twice_scale_by_the_block() {
    for (_, _, block) in HADS {
        let x: Vec<f32> = (0..2 * block).map(|i| (i % 7) as f32 - 3.0).collect();
        let twice = rotate(rotate(as_is(&x), block), block);
        for (i, b) in twice.bounded.iter().enumerate() {
            assert_eq!(
                b.v,
                block as f64 * f64::from(x[i]),
                "block={block} element {i}"
            );
        }
    }
}

// ─── plan 23 S10 ──────────────────────────────────────────────────────────────────────────────

/// The column of row 0 that carries the planted outlier, before the rotation spreads it over its
/// block.
const OUTLIER_COLUMN: usize = 5;

/// The prefill rows the measurement runs.
const PREFILL_ROWS: usize = 64;

/// `m` rows of `k` activations rotated as EXL3's forward Hadamard leaves them: values over three
/// decades with signs, row 0 carrying one activation of `magnitude` (an invented first-token
/// outlier, as [`super::moe::OUTLIER`] is), each row times random signs and through the normalized
/// 128-block Walsh-Hadamard transform, in f64 then rounded once.
fn rotated(m: usize, k: usize, seed: u64, magnitude: f32) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    let mut x: Vec<f64> = (0..m * k)
        .map(|_| f64::from(rng.value(false, 3.0)) * if rng.bits() & 1 == 0 { 1.0 } else { -1.0 })
        .collect();
    x[OUTLIER_COLUMN] = f64::from(magnitude);
    for blk in x.chunks_mut(BLOCK) {
        butterflies(blk, |a, b| (a + b, a - b));
    }
    x.iter()
        .map(|v| (v / (BLOCK as f64).sqrt()) as f32)
        .collect()
}

/// MEASUREMENT for plan 23 S10, `exl3.prefill_coopmat`: the f16-weight GEMM EXL3's prefill takes,
/// on `W_hat` from the host decoder (2 and 4 bits) and rotated activations with an outlier at each
/// magnitude of [`OUTLIER_SWEEP`], on the cooperative-matrix tile (what the workaround avoids) and
/// on the fma tile (what it takes). Each leg is held to S5d's bound for the kernel that ran (the
/// worst fraction of the bound and the RMS over its own order's floor, `Order::CoopmatRdna3` on an
/// RDNA3 device), and both report their offset from one reference, the f64 product over the f32
/// activations, over all rows and over the outlier's row: the only figure that sees the coopmat
/// leg's f16 activations. A device without cooperative matrices prints the coopmat leg as
/// skipped. Gates only that every run passes its own bound.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn measure_exl3_prefill_coopmat() {
    for magnitude in OUTLIER_SWEEP {
        for bits in [2usize, 4] {
            for k in [512usize, super::LONG_K] {
                if !prefill_legs(magnitude, bits, k) {
                    return;
                }
            }
        }
    }
}

/// Both legs of [`measure_exl3_prefill_coopmat`] at one shape; `false` where no device opens.
fn prefill_legs(magnitude: f32, bits: usize, k: usize) -> bool {
    let n = super::N;
    let t = trellis(k, n, bits, (bits * k) as u64);
    let what = infr_gguf::exl3::dequant_exl3_rotated(&t, k, n, bits).unwrap();
    // The Linear's weight is `[n, k]`: W_hat transposed.
    let wt: Vec<f16> = (0..n * k).map(|i| what[(i % k) * n + i / k]).collect();
    let inp = Inputs {
        x: rotated(PREFILL_ROWS, k, k as u64 + bits as u64, magnitude),
        w: wt.iter().map(|h| h.to_f32()).collect(),
        w_bytes: wt.iter().flat_map(|h| h.to_le_bytes()).collect(),
    };
    let reference: Vec<f64> = (0..PREFILL_ROWS * n)
        .map(|i| {
            let (row, col) = (i / n, i % n);
            inp.x[row * k..][..k]
                .iter()
                .zip(&inp.w[col * k..][..k])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        })
        .collect();
    let offset = |got: &[f32], rows: usize| {
        let (mut e2, mut r2) = (0f64, 0f64);
        for (&g, &w) in got.iter().zip(&reference).take(rows * n) {
            e2 += (f64::from(g) - w).powi(2);
            r2 += w * w;
        }
        (e2 / r2).sqrt()
    };
    for no_coopmat in [false, true] {
        let case = Case {
            no_coopmat,
            ..Case::new(DType::F16, PREFILL_ROWS, k)
        };
        let Some(r) = run(&case, &inp.x, &inp.w_bytes) else {
            say!("SKIPPED exl3.prefill_coopmat: no Vulkan device");
            return false;
        };
        if !no_coopmat && !r.coopmat {
            say!(
                "SKIPPED exl3.prefill_coopmat's coopmat leg on {}: no cooperative matrices",
                r.device
            );
            continue;
        }
        let expect = expected_stem(&case, r.coopmat);
        let (s, order) = score_run(&case, &r, &r.got, &inp, expect).unwrap();
        say!(
            "exl3.prefill_coopmat outlier {magnitude} bits={bits} k={k} {expect:<26} on {}: \
             worst {:.4} of its bound, RMS {:.3}x its floor ({order:?}); offset from the f32 \
             activations' product {:.3e} over all rows, {:.3e} over the outlier's row",
            r.device,
            s.worst_ratio,
            s.rms_over_floor(),
            offset(&r.got, PREFILL_ROWS),
            offset(&r.got, 1),
        );
        s.verdict()
            .unwrap_or_else(|why| panic!("bits={bits} k={k} {expect}: {why}"));
    }
    true
}
