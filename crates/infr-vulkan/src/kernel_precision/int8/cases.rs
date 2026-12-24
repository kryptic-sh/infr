//! The int8 cases: what each pins, its shapes and the kernel it must dispatch.

use super::*;

/// Pinned for the GEMV family: the int8 tier for every format and weight size, the four-output
/// build below [`MMV_O4_MAX_IN_F`] inputs and the two-output one from there on every device (the
/// integrated default takes the four-output build at every width), Q4_K's packed-header twin, the
/// separate quantizer and no fp32 K-quant GEMV ahead of the int8 tier.
pub const MMV_TUNE: &[(&str, &str)] = &[
    ("mmv_mw.decode_int8", "true"),
    ("mmv_mrow.prefill_int8", "true"),
    ("mmv_mw.min_elems", "0"),
    ("mmv_mrow.min_elems", "0"),
    ("mmv_mrow.min_m", "3"),
    ("mmv_mrow.o4_max_in_f", "2048"),
    ("mmv_mrow.o4_all_widths", "false"),
    ("mmv_mrow.q4k_packed_meta", "true"),
    ("mmv_mw.fuse_quant", "false"),
    ("gemv.kq_fma", "false"),
    ("gemv.kq_warp", "false"),
];

/// The input width from which [`MMV_TUNE`] takes the two-output build: its pinned
/// `mmv_mrow.o4_max_in_f`, which [`the_pinned_gemv_width_is_the_one_the_stems_assume`] holds to it.
pub(super) const MMV_O4_MAX_IN_F: usize = 2048;

/// Output columns of the GEMV cases: odd, so the last workgroup of either build has a tail.
pub const MMV_N: usize = 129;

/// Pinned for the dense `mmq` family: the 64×64 tile for every row count, one code per activation.
pub(super) const MMQ_TUNE: &[(&str, &str)] = &[
    ("gemm.dp4a_kq", "false"),
    ("gemm.mmq_lo", "false"),
    ("gemm.mmq_wide", "off"),
    ("gemm.kq_fma", "false"),
];

/// Pinned for the dp4a K-quant family: that GEMM past 64 rows, one code per activation.
pub(super) const DP4A_TUNE: &[(&str, &str)] = &[
    ("gemm.dp4a_kq", "true"),
    ("gemm.dp4a_kq_min_rows", "64"),
    ("gemm.mmq_lo", "false"),
    ("gemm.kq_fma", "false"),
];

/// Pinned for the int8 coopmat family: the K-quant int8 coopmat GEMM on (the Q8_0 measurement
/// kernel off, so Q8_0 takes it too), at the tile the device's fill rule picks.
pub(super) const I8CM_TUNE: &[(&str, &str)] = &[
    ("gemm_i8cm_kq.enabled", "true"),
    ("gemm.i8_coopmat_q8", "false"),
];

/// [`I8CM_TUNE`] with the large tile taken at any fill.
const I8CM_L_TUNE: &[(&str, &str)] = &[
    ("gemm_i8cm_kq.enabled", "true"),
    ("gemm.i8_coopmat_q8", "false"),
    ("gemm_i8cm_kq.l_fill_per_cu", "0"),
];

/// One int8 Linear and the kernel it must dispatch.
#[derive(Clone, Copy, Debug)]
pub(super) struct Int8Case {
    pub(super) family: &'static str,
    pub(super) dtype: DType,
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) no_coopmat: bool,
    pub(super) tune: &'static [(&'static str, &'static str)],
    pub(super) stem: &'static str,
}

impl Int8Case {
    /// The case's weight starts one block of its format into the tensor, so its blocks sit where a
    /// slice of a larger weight puts them: a Q4_0 or Q8_0 block, and a Q6_K superblock, on a
    /// 2-mod-4 byte boundary.
    pub(super) fn w_off(&self) -> usize {
        infr_gguf::block_layout(self.dtype).0
    }

    pub(super) fn linear(&self) -> LinearRun {
        LinearRun {
            dtype: self.dtype,
            m: self.m,
            k: self.k,
            n: self.n,
            w_off: self.w_off(),
            no_coopmat: self.no_coopmat,
            tune: self.tune,
        }
    }

    pub(super) fn label(&self) -> String {
        format!("{:?} m={} k={} n={}", self.dtype, self.m, self.k, self.n)
    }

    /// The case's inputs: the activations, the weight tensor's bytes and the case's weight rows
    /// decoded.
    pub(super) fn inputs(&self) -> (Vec<f32>, Vec<u8>, Vec<WBlock>) {
        let seed = (self.m * 131 + self.k * 7 + self.n) as u64 ^ ((self.dtype as u64) << 32);
        let x = activations(self.m, self.k, seed);
        let prefix = weight_bytes(self.dtype, self.w_off(), seed as u32 ^ 0xbad0);
        let rows = weight_bytes(self.dtype, self.n * self.k, seed as u32 ^ 0x5eed);
        (x, tensor_bytes(&prefix, &rows), decode(self.dtype, &rows))
    }
}

/// The GEMV stem a case of `dtype` over `k` inputs and `m` rows dispatches under [`MMV_TUNE`]:
/// the four-output build below [`MMV_O4_MAX_IN_F`], the row-capped `_m4` build up to 4 rows.
pub fn mmv_stem(dtype: DType, k: usize, m: usize) -> &'static str {
    match (dtype, k < MMV_O4_MAX_IN_F, m <= 4) {
        (DType::Q4_0, true, true) => "native_mmv_mrow_q4_0_o4_m4",
        (DType::Q4_0, true, false) => "native_mmv_mrow_q4_0_o4",
        (DType::Q4_0, false, true) => "native_mmv_mrow_q4_0_m4",
        (DType::Q4_0, false, false) => "native_mmv_mrow_q4_0",
        (DType::Q8_0, true, true) => "native_mmv_mrow_q8_0_o4_m4",
        (DType::Q8_0, true, false) => "native_mmv_mrow_q8_0_o4",
        (DType::Q8_0, false, true) => "native_mmv_mrow_q8_0_m4",
        (DType::Q8_0, false, false) => "native_mmv_mrow_q8_0",
        (DType::Q4K, true, true) => "native_mmv_mrow_q4k_o4_m4_packed_meta",
        (DType::Q4K, true, false) => "native_mmv_mrow_q4k_o4_packed_meta",
        (DType::Q4K, false, true) => "native_mmv_mrow_q4k_m4_packed_meta",
        (DType::Q4K, false, false) => "native_mmv_mrow_q4k_packed_meta",
        (DType::Q6K, true, true) => "native_mmv_mrow_q6k_o4_m4",
        (DType::Q6K, true, false) => "native_mmv_mrow_q6k_o4",
        (DType::Q6K, false, true) => "native_mmv_mrow_q6k_m4",
        (DType::Q6K, false, false) => "native_mmv_mrow_q6k",
        (other, ..) => panic!("no int8 GEMV case over {other:?} weights"),
    }
}

/// Every case of the family `id`. The tiled GEMMs' cases take a partial last token tile and more
/// than one weight-row tile, which the asserts below hold the shapes to.
pub(super) fn cases_of(id: &'static str) -> Vec<Int8Case> {
    let case = |dtype, (m, k), n, no_coopmat, tune, stem| Int8Case {
        family: id,
        dtype,
        m,
        k,
        n,
        no_coopmat,
        tune,
        stem,
    };
    let mut out = Vec::new();
    match id {
        "int8_mmv" => {
            // The decode row, the narrow and the eight-row multi-row bands, at both builds; the
            // four-output build at a width where each lane loops over several blocks, and the
            // two-output one at the first width that takes it.
            let shapes = [
                (1, 512),
                (3, 1536),
                (4, 512),
                (8, 512),
                (1, MMV_O4_MAX_IN_F),
                (1, LONG_K),
                (8, LONG_K),
            ];
            for dtype in FORMATS {
                for (m, k) in shapes {
                    let stem = mmv_stem(dtype, k, m);
                    out.push(case(dtype, (m, k), MMV_N, false, MMV_TUNE, stem));
                }
            }
        }
        "int8_mmq" => {
            // A whole row tile, a ragged one, and the long dot product.
            for dtype in FORMATS {
                let stem = match dtype {
                    DType::Q4_0 => "native_gemm_mmq_q4_0",
                    DType::Q8_0 => "native_gemm_mmq_q8_0",
                    DType::Q4K => "native_gemm_mmq_q4k_streamed",
                    _ => "native_gemm_mmq_q6k_streamed",
                };
                for shape in [(64, 512), (130, 512), (64, LONG_K)] {
                    out.push(case(dtype, shape, N, true, MMQ_TUNE, stem));
                }
            }
        }
        "int8_dp4a" => {
            // Past one token tile, ragged, and the long dot product.
            let tile = crate::kernels::DP4A_KQ_TILE;
            assert!(N > tile.rows && N.is_multiple_of(tile.rows));
            for (dtype, stem) in [
                (DType::Q4K, "native_gemm_dp4a_q4k"),
                (DType::Q6K, "native_gemm_dp4a_q6k"),
            ] {
                for shape in [(130, 512), (200, 512), (130, LONG_K)] {
                    assert!(shape.0 > tile.tokens && !shape.0.is_multiple_of(tile.tokens));
                    out.push(case(dtype, shape, N, true, DP4A_TUNE, stem));
                }
            }
        }
        "int8_i8cm" => {
            use crate::kernels::I8cmTile;
            // The large tile's case takes two of its weight-row tiles.
            let l_n = 2 * I8cmTile::L.rows();
            assert!(N > I8cmTile::M.rows() && N.is_multiple_of(I8cmTile::M.rows()));
            let ragged =
                |m: usize, tile: I8cmTile| m > tile.tokens() && !m.is_multiple_of(tile.tokens());
            for dtype in FORMATS {
                let (m_tile, l_tile) = match dtype {
                    DType::Q4_0 => ("native_gemm_i8cm_q4_0_m", "native_gemm_i8cm_q4_0_l"),
                    DType::Q8_0 => ("native_gemm_i8cm_q8_0_m", "native_gemm_i8cm_q8_0_l"),
                    DType::Q4K => ("native_gemm_i8cm_q4k_m", "native_gemm_i8cm_q4k_l"),
                    _ => ("native_gemm_i8cm_q6k_m", "native_gemm_i8cm_q6k_l"),
                };
                for shape in [(64, 512), (130, 512), (64, LONG_K)] {
                    out.push(case(dtype, shape, N, false, I8CM_TUNE, m_tile));
                }
                assert!(ragged(130, I8cmTile::M) && ragged(130, I8cmTile::L));
                out.push(case(dtype, (130, 512), l_n, false, I8CM_L_TUNE, l_tile));
            }
        }
        other => panic!("{other} is not an int8 case id"),
    }
    out
}

/// Why the device that ran `probe` (a run of the family `id`'s first case) cannot reach the
/// family's tier, or `None` where it can.
pub(super) fn unreachable_reason(id: &str, probe: &Run) -> Option<&'static str> {
    match id {
        "int8_i8cm" if !probe.coopmat => {
            Some("no f16 cooperative matrices, so no coopmat GEMM tier to take it")
        }
        "int8_i8cm" if !probe.i8cm_kq => Some(
            "the int8 coopmat GEMM is not armed (no int8 cooperative matrix, or an accumulator \
             layout the probe did not recognise)",
        ),
        "int8_i8cm" if probe.tags.iter().any(|t| t.kernel.ends_with("_gfx12")) => Some(
            "the device takes the RDNA4 (`_gfx12`) builds, which have no case yet (docs/backlog/per-kernel-int8-cases.md)",
        ),
        "int8_i8cm" => None,
        _ if !probe.i8_dot => Some("no accelerated packed int8 dot"),
        _ => None,
    }
}
