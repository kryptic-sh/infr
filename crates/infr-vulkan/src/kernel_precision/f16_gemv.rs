//! The F16 builds of `native_gemv_bf16.comp` (`native_f16*`, `native_mrow_f16*`). Each case drives
//! the recorder directly ([`super::direct`]), at every width of `gemv.f16_rows`, covering shapes
//! and weight offsets beyond what a single graph `Op::Linear` tests.
//!
//! **The reference and the bound** are the float GEMV's: the exact sum of the f32 activations
//! times the f16 weights (plus the residual on the `_res` builds), [`bound::score`]'s `2·γ(k)`,
//! and the RMS against a host f32 sum in the order of the shader loop the case takes
//! ([`f16_order`]): the one-row and the multi-row loop differ over an even weight offset where a
//! lane has a second chunk, and are held to one order otherwise.
//!
//! **Beside the score** each case checks the grid it launched (one workgroup per `gemv.f16_rows`
//! output rows, rounded up, per activation row for the one-row builds), that nothing past
//! `[m, out_f]` was written, and one output row whose weights are all f16 subnormals, which a
//! driver flushing them would zero.
//!
//! The shapes keep `in_f` a whole number of the shader's 32-element steps, which the recorder
//! asserts, take a row long enough to unroll with a tail, and take `out_f` short of a whole number
//! of output rows per workgroup, so a last workgroup stores fewer than it owns. The weight offsets
//! take both of the shader's load paths, the 4-byte-aligned one and the odd one.

use super::direct::{DirectCase, Judged, down_f32, record, run_direct_family, up, up_f32};
use super::elementwise::{backend, device_of};
use super::{
    Lcg, SAMPLED_ROWS, W_DECADES, X_DECADES, assert_most_round, exact_and_host, exact_inputs,
    pack_weight, reference_n, rounded_of,
};
use crate::VulkanBackend;
use crate::precision::F32_LINEAR;
use crate::recorder::{GEMV_MROW_ROWS, capture_test_grids, note_test_grid};
use infr_core::backend::BufferUsage;
use infr_core::emulate::order::{DOT8_CHUNK, DOT8_LANES, Order, dot_in_order};
use infr_core::tensor::DType;
use infr_testkit::bound;

/// The case ids of this family, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 1] = ["f16_gemv"];

/// One `gemv.f16_rows` value: the output rows per workgroup, the tuning pin that selects them,
/// and the stems it builds (one-row, fused residual, multi-row).
#[derive(Clone, Copy)]
struct Width {
    per_wg: u32,
    tune: &'static [(&'static str, &'static str)],
    plain: &'static str,
    res: &'static str,
    mrow: &'static str,
}

const WIDTHS: [Width; 3] = [
    Width {
        per_wg: 1,
        tune: &[("gemv.f16_rows", "1")],
        plain: "native_f16",
        res: "native_f16_res",
        mrow: "native_mrow_f16",
    },
    Width {
        per_wg: 2,
        tune: &[("gemv.f16_rows", "2")],
        plain: "native_f16_rm2",
        res: "native_f16_rm2_res",
        mrow: "native_mrow_f16_rm2",
    },
    Width {
        per_wg: 4,
        tune: &[("gemv.f16_rows", "4")],
        plain: "native_f16_rm4",
        res: "native_f16_rm4_res",
        mrow: "native_mrow_f16_rm4",
    },
];

#[derive(Clone, Copy, Debug)]
struct F16Gemv {
    res: bool,
    /// Whether the multi-row build takes the `m` activation rows, or a one-row build.
    mrow: bool,
    m: usize,
    in_f: usize,
    out_f: usize,
    /// Elements of the weight tensor ahead of the weight.
    w_off: usize,
}

impl F16Gemv {
    fn stem(&self, w: &Width) -> &'static str {
        match (self.res, self.mrow) {
            (true, _) => w.res,
            (false, false) => w.plain,
            (false, true) if self.m > GEMV_MROW_ROWS => "native_mrow_f16_m16",
            (false, true) => w.mrow,
        }
    }

    /// The `w_base` the shader is pushed: the residual builds take the offset in the address.
    fn w_base(&self) -> usize {
        if self.res { 0 } else { self.w_off }
    }

    /// The workgroups the case launches at `per_wg` output rows each.
    fn groups(&self, per_wg: u32) -> u32 {
        if self.mrow && self.m > GEMV_MROW_ROWS {
            return self.out_f as u32;
        }
        let groups = (self.out_f as u32).div_ceil(per_wg);
        if self.mrow {
            groups
        } else {
            self.m as u32 * groups
        }
    }
}

/// The elements every lane's first chunk covers between them: a longer row gives lane 0 a second
/// chunk, which the shader pairs with its first in one step.
const ONE_CHUNK_PER_LANE: usize = DOT8_LANES * DOT8_CHUNK;

/// The order of the loop `native_gemv_bf16.comp` takes, multi-row (`mrow`) or one-row, over a row
/// of `in_f` at the pushed weight offset `w_base`.
///
/// A multi-row loop over a row no longer than [`ONE_CHUNK_PER_LANE`] never sums across chunks: it
/// is the loop `native_mrow_bf16` runs there, and takes the class that one is held to,
/// [`Order::Dot8`]. This follows the shader's loop structure, not any driver's result.
fn f16_order(mrow: bool, w_base: usize, in_f: usize) -> Order {
    match (w_base % 2, mrow) {
        (0, true) if in_f > ONE_CHUNK_PER_LANE => Order::Dot8Rows,
        (0, _) => Order::Dot8,
        _ => Order::Dot8Odd,
    }
}

const fn one_row(res: bool, m: usize, in_f: usize, out_f: usize, w_off: usize) -> F16Gemv {
    F16Gemv {
        res,
        mrow: false,
        m,
        in_f,
        out_f,
        w_off,
    }
}

const fn multi_row(m: usize, in_f: usize, out_f: usize, w_off: usize) -> F16Gemv {
    F16Gemv {
        res: false,
        mrow: true,
        m,
        in_f,
        out_f,
        w_off,
    }
}

const SHAPES: [F16Gemv; 22] = [
    one_row(false, 1, 512, 131, 0),
    one_row(false, 1, 1536, 67, 2),
    one_row(false, 1, 1536, 67, 3),
    one_row(false, 1, 4096, 129, 513),
    // Shorter than one lane's stride over the row, so most lanes load nothing.
    one_row(false, 1, 32, 5, 1),
    // Several activation rows through a one-row build, whose workgroups then cycle the output
    // rows once per activation row.
    one_row(false, 3, 512, 67, 0),
    // The residual builds take no weight offset; theirs moves the weight's address instead, by an
    // even number of elements, as the aligned load path needs.
    one_row(true, 1, 512, 131, 0),
    one_row(true, 1, 1536, 67, 2),
    one_row(true, 1, 4096, 129, 0),
    one_row(true, 3, 512, 67, 0),
    multi_row(2, 1536, 67, 0),
    multi_row(3, 512, 131, 3),
    multi_row(4, 1536, 67, 2),
    multi_row(5, 4096, 65, 1),
    multi_row(5, 512, 131, 1),
    multi_row(6, 4096, 65, 0),
    multi_row(7, 1536, 67, 513),
    multi_row(8, 512, 131, 0),
    // Wide MR=16 band (`native_mrow_f16_m16`, 1 output row per workgroup).
    multi_row(9, 1536, 67, 0),
    multi_row(12, 512, 131, 3),
    multi_row(12, 1536, 67, 2),
    multi_row(16, 4096, 65, 0),
];

/// Floats allocated past `[m, out_f]`, holding [`SENTINEL`] so a store out of range shows.
const GUARD: usize = 64;

/// A value no case computes.
const SENTINEL: f32 = -7.5e30;

/// Record the case's one dispatch and read `[m, out_f]` back, with the first float past it that
/// the dispatch overwrote, where it did.
fn run_case(
    be: &VulkanBackend,
    c: F16Gemv,
    x: &[f32],
    w_bytes: &[u8],
    residual: &[f32],
) -> Result<(Vec<f32>, Option<usize>), String> {
    let w = up(be, w_bytes, BufferUsage::Weights);
    let addr = w.device_addr().ok_or("the weight has no device address")?;
    let xb = up_f32(be, x, BufferUsage::Activations);
    let rb = c
        .res
        .then(|| up_f32(be, residual, BufferUsage::Activations));
    let n_out = c.m * c.out_f;
    let y = up_f32(be, &vec![SENTINEL; n_out + GUARD], BufferUsage::Activations);
    record(be, |rec| {
        let (m, k, n) = (c.m, c.in_f, c.out_f);
        match &rb {
            Some(r) => rec.linear_add_native_at(
                DType::F16,
                addr + 2 * c.w_off as u64,
                xb.as_ref(),
                r.as_ref(),
                y.as_ref(),
                m,
                k,
                n,
            ),
            None if c.mrow => rec.linear_native_mrow_at(
                DType::F16,
                addr,
                c.w_off,
                xb.as_ref(),
                None,
                y.as_ref(),
                m,
                k,
                n,
            ),
            None => {
                rec.linear_native_at(DType::F16, addr, c.w_off, xb.as_ref(), y.as_ref(), m, k, n)
            }
        }
        Ok(())
    })?;
    let mut got = down_f32(be, y.as_ref(), n_out + GUARD);
    let spilled = got[n_out..]
        .iter()
        .position(|v| v.to_bits() != SENTINEL.to_bits())
        .map(|i| n_out + i);
    got.truncate(n_out);
    Ok((got, spilled))
}

/// The output row of every case whose weights are f16 subnormals.
const SUBNORMAL_ROW: usize = 1;

fn f16_case(c: F16Gemv, width: Width) -> DirectCase {
    let stem = c.stem(&width);
    DirectCase {
        family: "f16_gemv",
        label: format!(
            "m={} {}x{} w_off={}{}{}",
            c.m,
            c.in_f,
            c.out_f,
            c.w_off,
            if c.res { " res" } else { "" },
            if c.mrow { " mrow" } else { "" }
        ),
        stems: vec![stem],
        judged: stem,
        tune: width.tune,
        prec: Some(F32_LINEAR),
        run: Box::new(move |be| {
            let (m, k, n) = (c.m, c.in_f, c.out_f);
            let mut rng = Lcg::new(0xf16 ^ (m * 131 + k * 7 + n) as u64);
            let x: Vec<f32> = (0..m * k).map(|_| rng.value(false, X_DECADES)).collect();
            let mut w: Vec<f32> = (0..c.w_off + n * k)
                .map(|_| rng.value(false, W_DECADES))
                .collect();
            for v in &mut w[c.w_off + SUBNORMAL_ROW * k..][..k] {
                // 1 to 1023 steps of 2^-24, f16's subnormals, of either sign.
                let steps = (rng.bits() % 1023 + 1) as f32 * 2f32.powi(-24);
                *v = if rng.bits() & 1 == 0 { steps } else { -steps };
            }
            let (w, w_bytes) = pack_weight(DType::F16, &w);
            let residual: Vec<f32> = (0..m * n).map(|_| rng.value(false, X_DECADES)).collect();
            let (ran, grids) = capture_test_grids(|| run_case(be, c, &x, &w_bytes, &residual));
            // The runner reads the case's stems off its own capture, which this one displaced.
            for &(kernel, grid) in &grids {
                note_test_grid(kernel, grid);
            }
            let (got, spilled) = ran?;
            let want_grids = vec![(stem, [c.groups(width.per_wg), 1, 1])];
            let fail = if grids != want_grids {
                Some(format!("launched {grids:?}, expected {want_grids:?}"))
            } else {
                spilled.map(|at| format!("wrote output {at}, past the {} outputs", m * n))
            };

            let w = &w[c.w_off..];
            let (mut want, mut mag) = reference_n(&F32_LINEAR, &x, w, (m, k, n))?;
            let order = f16_order(c.mrow, c.w_base(), k);
            let mut host: Vec<f32> = (0..m * n)
                .map(|i| {
                    let (r, o) = (i / n, i % n);
                    dot_in_order(order, &x[r * k..(r + 1) * k], &w[o * k..(o + 1) * k])
                })
                .collect();
            if c.res {
                for (i, &r) in residual.iter().enumerate() {
                    want[i] += f64::from(r);
                    mag[i] += f64::from(r.abs());
                    host[i] += r;
                }
            }
            let floor = bound::score(&host, &want, &mag, k, &|_| 0.0).rms_ratio;
            Ok(Judged {
                score: Some(bound::score(&got, &want, &mag, k, &|_| 0.0).with_floor(floor)),
                rms: true,
                fail,
                note: format!("floor order {order:?}"),
                order: Vec::new(),
            })
        }),
    }
}

fn cases() -> Vec<DirectCase> {
    WIDTHS
        .into_iter()
        .flat_map(|width| SHAPES.map(|c| f16_case(c, width)))
        .collect()
}

/// `(in_f, w_off, mrow, m)` of every shape [`measure_f16_orders`] runs: the one-row and the
/// multi-row loop over an even and an odd weight offset at two row lengths.
fn measured_shapes() -> impl Iterator<Item = (usize, usize, bool, usize)> {
    [512, super::LONG_K].into_iter().flat_map(|k| {
        [0, 1].into_iter().flat_map(move |w_off| {
            [(false, 1), (true, 8)]
                .into_iter()
                .map(move |(mrow, m)| (k, w_off, mrow, m))
        })
    })
}

/// The inputs of every shape the F16 builds' orders are measured on make most sums of its first
/// [`SAMPLED_ROWS`] rows round in the order its loop is held to.
#[test]
fn the_inputs_of_every_measured_f16_gemv_order_make_most_sums_round() {
    for (k, w_off, mrow, m) in measured_shapes() {
        let inp = exact_inputs(DType::F16, m, k);
        let order = f16_order(mrow, w_off, k);
        let rows = m.min(SAMPLED_ROWS);
        assert_most_round(
            rounded_of(exact_and_host(&inp, rows, k, order)),
            rows * super::N,
            &format!("m={m} k={k} w_off={w_off} mrow={mrow}, {order:?}"),
        );
    }
}

/// MEASUREMENT, for `measure_reduction_orders`: every width's loops over [`measured_shapes`], on
/// [`exact_inputs`], compared bit for bit with the host sum in each of the shader's order classes.
/// It asserts that the inputs made most sums round in the class the case is held to, not that the
/// class matches.
pub(super) fn measure_f16_orders() {
    for width in WIDTHS {
        let Some(be) = backend(width.tune) else {
            infr_testkit::note_skip(&"order f16_gemv: no Vulkan device");
            return;
        };
        let device = device_of(&be);
        for (k, w_off, mrow, m) in measured_shapes() {
            let shape = if mrow {
                multi_row(m, k, super::N, w_off)
            } else {
                one_row(false, m, k, super::N, w_off)
            };
            let stem = shape.stem(&width);
            let inp = exact_inputs(DType::F16, m, k);
            let mut bytes = infr_testkit::f16_bytes(&vec![0.0; w_off]);
            bytes.extend_from_slice(&inp.w_bytes);
            let (ran, grids) = capture_test_grids(|| run_case(&be, shape, &inp.x, &bytes, &[]));
            let (got, _) = ran.unwrap_or_else(|why| panic!("{stem}: {why}"));
            let kernels: Vec<&str> = grids.iter().map(|g| g.0).collect();
            assert_eq!(kernels, [stem]);
            let held = f16_order(mrow, w_off, k);
            for order in [Order::Dot8, Order::Dot8Rows, Order::Dot8Odd] {
                let sums: Vec<(f64, f32)> = exact_and_host(&inp, m, k, order).collect();
                assert_eq!(got.len(), sums.len());
                let differ = sums
                    .iter()
                    .zip(&got)
                    .filter(|((_, host), g)| host.to_bits() != g.to_bits())
                    .count();
                let rounded = rounded_of(sums);
                let n = got.len();
                say!(
                    "order f16_gemv `{stem}` m={m} k={k} w_off={w_off} on {device}, \
                     {order:?}{}: {differ} of {n} outputs differ; {rounded} of {n} sums round",
                    if order == held { " (held to)" } else { "" }
                );
                if order == held {
                    assert_most_round(rounded, n, &format!("`{stem}` k={k} w_off={w_off}"));
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn f16_gemv_matches_its_emulation() {
    run_direct_family("f16_gemv", cases());
}

/// The cases judge every F16 build the build script compiles, each stem is the one the recorder's
/// loader returns for the case's `gemv.f16_rows` pin, and each is in a row of this family.
#[test]
fn every_f16_gemv_build_has_a_case_and_a_row() {
    use crate::precision_table::{BUILT_STEMS, TABLE, row_of};
    let mut judged = std::collections::BTreeSet::new();
    for width in WIDTHS {
        let per_wg: u32 = width.tune[0].1.parse().expect("a width");
        assert_eq!(per_wg, width.per_wg);
        for c in SHAPES {
            let loaded = if c.mrow && c.m > GEMV_MROW_ROWS {
                crate::kernels::native_mrow_f16_m16_spv().0
            } else if c.mrow {
                crate::kernels::native_mrow_f16_spv(per_wg).0
            } else {
                crate::kernels::native_f16_build_spv(per_wg, c.res).0
            };
            assert_eq!(c.stem(&width), loaded, "{c:?}");
            judged.insert(loaded);
        }
    }
    let built: std::collections::BTreeSet<&str> = BUILT_STEMS
        .iter()
        .copied()
        .filter(|s| s.starts_with("native_f16") || s.starts_with("native_mrow_f16"))
        .filter(|s| !s.contains("coopvec"))
        .collect();
    assert_eq!(judged, built);
    for stem in built {
        assert_eq!(
            row_of(TABLE, stem).unwrap().case,
            Some("f16_gemv"),
            "{stem}"
        );
    }
}

#[test]
fn each_f16_gemv_loop_is_held_to_its_own_order() {
    assert_eq!(f16_order(false, 0, 4096), Order::Dot8);
    // Multi-row: one chunk per lane up to 512, a second from the next 32-element step.
    assert_eq!(f16_order(true, 2, 512), Order::Dot8);
    assert_eq!(f16_order(true, 2, 544), Order::Dot8Rows);
    assert_eq!(f16_order(false, 3, 4096), Order::Dot8Odd);
    assert_eq!(f16_order(true, 513, 512), Order::Dot8Odd);
}
