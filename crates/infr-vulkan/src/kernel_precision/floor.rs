//! The noise floor: the coopmat unit of a device, the reduction order of each kernel and the host
//! f32 sum taken in it.

use super::*;

/// The cooperative-matrix unit of the device that ran a case, which decides the floor of a coopmat
/// tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoopmatUnit {
    /// RDNA3's WMMA (the device's architecture bucket is `AmdRdna3`): its accumulate is
    /// [`coopmat_rdna3_dot`]. Fitted on the RX 7900 XTX under RADV only. Keyed on the
    /// architecture, not the driver, on the assumption that the rounding is the WMMA
    /// instruction's and any driver issues it; that is untested off RADV
    /// (docs/backlog/rdna3-coopmat-accumulate-untested.md).
    Rdna3,
    /// RDNA4's WMMA (the architecture bucket is `AmdRdna4`): its accumulate is
    /// [`coopmat_rdna4_dot`]. Fitted on the RX 9060 XT under RADV only, and keyed on the
    /// architecture as [`CoopmatUnit::Rdna3`] is (docs/backlog/rdna4-coopmat-accumulate.md).
    Rdna4,
    /// The matrix unit of Intel's Xe1 (the architecture bucket is `IntelXe1`): its accumulate is
    /// [`coopmat_xe1_dot`]. Fitted on one card, the Arc A750 (DG2) under Mesa ANV, on f16 and bf16
    /// operands of 8x8x16 GEMMs; the bucket covers more devices than that. Only the `_cm8` float
    /// GEMMs take it as their floor ([`order_of`]): no other tile was measured on this unit, so
    /// those stay on the sequential placeholder.
    Xe1,
    /// Any other unit, or no unit: unmodelled, so a coopmat tile's floor is the sequential
    /// placeholder.
    Unmodelled,
}

impl CoopmatUnit {
    /// The unit of a device whose architecture bucket is named `arch` (`DeviceFacts::arch`).
    pub(crate) fn of(arch: &str) -> Self {
        if arch == crate::tuning::arch_name(crate::caps::DeviceArch::AmdRdna3) {
            Self::Rdna3
        } else if arch == crate::tuning::arch_name(crate::caps::DeviceArch::AmdRdna4) {
            Self::Rdna4
        } else if arch == crate::tuning::arch_name(crate::caps::DeviceArch::IntelXe1) {
            Self::Xe1
        } else {
            Self::Unmodelled
        }
    }
}

/// The order of the kernel `stem`, from its shader, on a device with the coopmat unit `unit`;
/// `splits` is the split-K count the device takes for the case (`split_k_splits` for
/// `native_gemm_warp_f16_sk` and `native_gemm_warp_{q2_0,pq2_0}_sk_ag`, or [`KqFmaCase::splits`]
/// for `native_gemm_kq_fma_*`), read only by the split-K tiles. A stem with no entry panics, so a
/// case for a new kernel cannot run with a guessed class. `native_f16` and `native_mrow_f16` take
/// `Order::Dot8` here for `float_linear`'s zero-offset, single-chunk (`k = 512` at `m = 4`) cases;
/// [`f16_gemv`] picks its own order per `w_off`, `in_f`, `_rm*`, and `_res` case.
pub(super) fn order_of(stem: &str, unit: CoopmatUnit, splits: usize) -> Order {
    let lane_tree = |lanes, vec, split2| Order::LaneTree { lanes, vec, split2 };
    // A fresh-accumulator twin is its plain tile with each k-tile accumulated from zero
    // (`gemm.coopmat_fresh_acc`): the plain tile's order, in runs of the tile's BK.
    let (stem, fresh) = match stem.strip_suffix(FRESH_ACC_SUFFIX) {
        Some(plain) => (plain, true),
        None => (stem, false),
    };
    let fresh_bk = fresh.then(|| fresh_acc_bk(stem));
    let coopmat = |splits| match unit {
        CoopmatUnit::Rdna3 => Order::CoopmatRdna3 { splits, fresh_bk },
        CoopmatUnit::Rdna4 => Order::CoopmatRdna4 { splits, fresh_bk },
        CoopmatUnit::Xe1 | CoopmatUnit::Unmodelled => Order::Sequential,
    };
    match stem {
        "native_gemm_fma_f32" | "native_gemm_fma_f16" | "native_gemm_fma_bf16" => Order::Sequential,
        s if s.starts_with("native_gemm_fma_wide_") => Order::SequentialFma { splits },
        s if s.starts_with("native_gemm_kq_fma_") => Order::BlockedFma { splits },
        "native_gemm_f16" | "native_gemm_warp_bf16_n128" => coopmat(1),
        "native_gemm_q2_0" | "native_gemm_pq2_0" => coopmat(1),
        s if s.starts_with("native_gemm_warp_q2_0_")
            || s.starts_with("native_gemm_warp_pq2_0_") =>
        {
            coopmat(if s.contains("_sk") { splits } else { 1 })
        }
        "native_gemm_warp_f16_sk" => coopmat(splits),
        "native_gemm_warp_f16_cm8_sg8"
        | "native_gemm_warp_f16_cm8_sg8_wr"
        | "native_gemm_warp_bf16_cm8_sg8"
        | "native_gemm_warp_bf16_cm8_sg8_wr" => match unit {
            CoopmatUnit::Xe1 => Order::CoopmatXe1 {
                splits: 1,
                fresh_bk,
            },
            // The WMMA models are of other tiles.
            CoopmatUnit::Rdna3 | CoopmatUnit::Rdna4 | CoopmatUnit::Unmodelled => Order::Sequential,
        },
        "native_gemv_f16_anyk" => lane_tree(64, 1, false),
        "native_gemv_f32_v4" | "native_gemv_f32_mrow4_v4" | "native_gemv_f32_mrow8_v4" => {
            lane_tree(64, 4, false)
        }
        // 2^6 threads per output for rows of 512 and more (`gemv_f32.mo_tpo_log2`).
        "native_gemv_f32_mo" => lane_tree(64, 4, true),
        "native_gemv_bf16_anyk"
        | "native_bf16"
        | "native_mrow_bf16"
        | "native_f16"
        | "native_mrow_f16" => Order::Dot8,
        other => panic!("no reduction order for `{other}`: read its shader and add it"),
    }
}

/// The suffix of a kernel's fresh-accumulator twin (`gemm.coopmat_fresh_acc`).
pub(super) const FRESH_ACC_SUFFIX: &str = "_fa";

/// The K one fresh accumulator run covers in each coopmat tile that has a case: the tile's `BK`,
/// which [`the_fresh_accumulator_runs_are_the_built_kernels_bk`] reads back from the preprocessed
/// source of each twin.
pub(super) const FRESH_ACC_BK: &[(&str, usize)] = &[
    ("native_gemm_f16", 32),
    ("native_gemm_warp_bf16_n128", 64),
    ("native_gemm_warp_f16_sk", SPLIT_K_TILE_BK),
    ("native_gemm_warp_q2_0_ag", 32),
    ("native_gemm_warp_q2_0_n128_ag", 64),
    ("native_gemm_warp_q2_0_sk_ag", SPLIT_K_TILE_BK),
    ("native_gemm_warp_pq2_0_ag", 32),
    ("native_gemm_warp_pq2_0_n128_ag", 64),
    ("native_gemm_warp_pq2_0_sk_ag", SPLIT_K_TILE_BK),
];

/// The K of one fresh-accumulator run of the plain tile `stem`; a tile with no entry panics, so a
/// case for another twin cannot run with a guessed run length.
fn fresh_acc_bk(stem: &str) -> usize {
    FRESH_ACC_BK
        .iter()
        .find(|(s, _)| *s == stem)
        .unwrap_or_else(|| {
            panic!("no fresh-accumulator run length for `{stem}`: read its BK and add it")
        })
        .1
}

/// The case's noise floor for an `n`-column output: the RMS ratio, against `want` and `mag`, of a
/// host f32 sum in `order` over the operands `prec` rounds ([`dot_in_order`]: each product rounded
/// to f32 before it is added, the f32 FMA slice sum, or the coopmat unit's own accumulate). The
/// kernel's rounding is another draw from the same distribution, so the check allows it a multiple
/// of it ([`bound::RMS_MULTIPLE`]).
pub(super) fn host_floor_n(
    order: Order,
    prec: &Precision,
    x: &[f32],
    w: &[f32],
    (m, k, n): (usize, usize, usize),
    want: &[f64],
    mag: &[f64],
) -> Result<f64, String> {
    let (x, w) = round_operands(prec, x, w, k)?;
    let mut got = Vec::with_capacity(m * n);
    for r in 0..m {
        for o in 0..n {
            got.push(dot_in_order(
                order,
                &x[r * k..(r + 1) * k],
                &w[o * k..(o + 1) * k],
            ));
        }
    }
    Ok(bound::score(&got, want, mag, k, &|_| 0.0).rms_ratio)
}

/// [`host_floor_n`] for the default width [`N`].
pub(super) fn host_floor(
    order: Order,
    prec: &Precision,
    x: &[f32],
    w: &[f32],
    (m, k): (usize, usize),
    want: &[f64],
    mag: &[f64],
) -> Result<f64, String> {
    host_floor_n(order, prec, x, w, (m, k, N), want, mag)
}
