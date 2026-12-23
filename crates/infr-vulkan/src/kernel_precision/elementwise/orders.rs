//! The reduction orders, measured.

use super::norms::norm_forms;
use super::norms::square_sum;
use super::norms::NormForm;
use super::norms::NormKind;
use super::planted::run_norm_spv;
use super::planted::run_softmax_spv;
use super::planted::RSQRT_LINE;
use super::planted::SOFTMAX_SUM_LINE;
use super::softmax::SOFTMAX_THREADS;
use super::*;

// ─── the reduction orders, measured ───────────────────────────────────────────────────────────

/// `softmax.comp`'s reciprocal and output lines.
pub(super) const SOFTMAX_INV_LINE: &str = "float inv = 1.0 / tot;";
pub(super) const SOFTMAX_OUT_LINE: &str = "y[base + i] = exp(x[base + i] * scale - m0) * inv;";

/// Rows each order class is measured on.
const ORDER_ROWS: usize = 64;

/// Values whose squares are exact in f32 (at most 12 significant bits) over sixteen binades with
/// random signs, so a sum of them or of their squares rounds on most rows and only the order of
/// the adds decides its bits. Each row starts with 1, the element the measured copies write their
/// row's sum through unchanged.
fn order_inputs(rows: usize, dim: usize) -> Vec<f32> {
    let mut rng = Lcg::new(0x03d3 ^ dim as u64);
    let mut x: Vec<f32> = (0..rows * dim)
        .map(|_| {
            let m = (rng.bits() % 4095 + 1) as f32;
            let e = (rng.bits() % 17) as i32 - 8;
            let sign = if rng.bits().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            sign * m * 2f32.powi(e - 12)
        })
        .collect();
    for row in x.chunks_mut(dim) {
        row[0] = 1.0;
    }
    x
}

/// One row-sum class [`measure_elementwise_orders`] measures: its name, the edited kernel's name
/// and SPIR-V, its threads per row, the norm's forms whose sums of squares it compares (the
/// adopted one first, [`norm_forms`]) or `None` where the terms are the elements, and the widths
/// it runs at.
struct OrderClass<'a> {
    class: &'static str,
    pub(super) name: &'static str,
    spv: &'a [u32],
    threads: usize,
    pub(super) squares: Option<&'static [(&'static str, NormForm)]>,
    dims: &'static [usize],
}

/// MEASUREMENT, not a gate (called by `measure_reduction_orders`): whether the norms' and the
/// softmax's row sums add in the order their floors model ([`workgroup_sum`]: strided threads,
/// [`adjacent_tree`] over 32-lane subgroups, the subgroups' partials in order), bit for bit, on
/// this device, and which of a norm's enumerated forms ([`norm_forms`]) its sum equals. Edited
/// copies of the kernels write the row's sum where the output was: `rmsnorm` and `rmsnorm_wide`
/// with the scale replaced by the sum of squares (observed at element 0, whose `x` and `w` are
/// 1), the softmax with its terms replaced by the raw logits and every output by the row sum. The
/// inputs keep every term exact ([`order_inputs`]), so only the adds round: a form that differs
/// from another only in what it fuses gives the same sum (an fma of an exact square rounds as an
/// add of it), so the forms a sum matches say in what order the device adds the squares
/// (`rmsnorm_wide`'s `dot(v, v)`), not whether it contracts. What it asserts: most sums round, so
/// a match says something.
pub(crate) fn measure_elementwise_orders() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED the elementwise orders: no Vulkan device");
        return;
    };
    let device = device_of(&be);
    let tot_scale = "float scale = tot;";
    let norm = edited("rmsnorm", &[(RSQRT_LINE, tot_scale)]);
    let wide = edited("rmsnorm_wide", &[(RSQRT_LINE, tot_scale)]);
    let softmax = edited(
        "softmax",
        &[
            (SOFTMAX_SUM_LINE, "sum += x[base + i];"),
            (SOFTMAX_INV_LINE, "float inv = tot;"),
            (SOFTMAX_OUT_LINE, "y[base + i] = inv;"),
        ],
    );
    let class = |class, name, spv, threads, squares, dims| OrderClass {
        class,
        name,
        spv,
        threads,
        squares,
        dims,
    };
    let classes = [
        class(
            "norm",
            "rmsnorm_order",
            &norm,
            256,
            Some(norm_forms(NormKind::Rms)),
            &[300, 4096],
        ),
        class(
            "norm, wide",
            "rmsnorm_wide_order",
            &wide,
            1024,
            Some(norm_forms(NormKind::RmsWide)),
            &[4096],
        ),
        class(
            "softmax",
            "softmax_order",
            &softmax,
            SOFTMAX_THREADS,
            None,
            &[1000, 32_768],
        ),
    ];
    for OrderClass {
        class,
        name,
        spv,
        threads,
        squares,
        dims,
    } in classes
    {
        for &dim in dims {
            let x = order_inputs(ORDER_ROWS, dim);
            let got = match squares {
                Some(_) => run_norm_spv(&be, name, spv, &x, &vec![1.0; dim], ORDER_ROWS, 0.0),
                None => run_softmax_spv(&be, name, spv, &x, dim, 1.0),
            };
            let sums: Vec<f32> = got.chunks(dim).map(|out| out[0]).collect();
            // Each form's row sums, the adopted one first.
            let floors: Floors = match squares {
                Some(forms) => forms
                    .iter()
                    .map(|&(form, f)| {
                        let host = x
                            .chunks(dim)
                            .map(|row| square_sum(row, threads, f.squares))
                            .collect();
                        (form, host)
                    })
                    .collect(),
                None => vec![(
                    WRITTEN,
                    x.chunks(dim)
                        .map(|row| workgroup_sum(row, threads))
                        .collect(),
                )],
            };
            let rounded = x
                .chunks(dim)
                .zip(&floors[0].1)
                .filter(|(row, &host)| {
                    let exact: f64 = row
                        .iter()
                        .map(|&t| f64::from(if squares.is_some() { t * t } else { t }))
                        .sum();
                    f64::from(host) != exact
                })
                .count();
            let figures = order_figures(&sums, &floors);
            let differ = figures[0].1;
            let verdict = if differ == 0 {
                "matches bit for bit".to_string()
            } else {
                format!("{differ} of {ORDER_ROWS} row sums differ")
            };
            let forms_note = if squares.is_none() {
                String::new()
            } else {
                format!("; {}", forms_note(&figures))
            };
            say!(
                "order {class} (`{name}` dim={dim}) on {device}: {verdict}{forms_note}; {rounded} \
                 of {ORDER_ROWS} sums round"
            );
            assert!(
                rounded > ORDER_ROWS / 2,
                "`{name}` dim={dim}: only {rounded} of {ORDER_ROWS} sums round, so the inputs say \
                 nothing of order"
            );
        }
    }
}
