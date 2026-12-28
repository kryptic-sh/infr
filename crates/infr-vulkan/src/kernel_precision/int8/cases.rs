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
    ("mmv_mrow.m1_decode", "false"),
    ("mmv_mw.fuse_quant", "false"),
    ("gemv.kq_fma", "false"),
    ("gemv.kq_warp", "false"),
];

/// [`MMV_TUNE`] with the sixteen-row builds pinned to `width` lanes.
const fn m16_tune(width: &'static str) -> [(&'static str, &'static str); MMV_TUNE.len() + 1] {
    let mut tune = [(M16_WIDTH_KEY, width); MMV_TUNE.len() + 1];
    let mut i = 0;
    while i < MMV_TUNE.len() {
        tune[i] = MMV_TUNE[i];
        i += 1;
    }
    tune
}

/// The parameter a sixteen-row case pins its lanes with.
pub(super) const M16_WIDTH_KEY: &str = "mmv_mrow.m16_width";

/// [`m16_tune`] for each width the parameter takes.
const M16_TUNES: [(u32, &[(&str, &str)]); 5] = [
    (4, &m16_tune("4")),
    (8, &m16_tune("8")),
    (16, &m16_tune("16")),
    (32, &m16_tune("32")),
    (64, &m16_tune("64")),
];

/// The `int8_mmv` cases past eight rows with `mmv_mrow.m16_width` at `lanes`.
pub(super) fn mmv_m16_cases(lanes: u32) -> Vec<Int8Case> {
    let (_, tune) = M16_TUNES
        .into_iter()
        .find(|(width, _)| *width == lanes)
        .unwrap_or_else(|| panic!("`{M16_WIDTH_KEY}` takes no {lanes} lanes"));
    let mut cases = cases_of("int8_mmv");
    cases.retain(|c| c.m > 8);
    for case in &mut cases {
        case.tune = tune;
    }
    cases
}

/// [`MMV_TUNE`] with the one-row builds on, Q4_K's packed-header twin as `packed_meta` says, and the
/// four-output build at every width (the default of an integrated GPU) as `all_widths` says. The
/// last pin of a key wins.
const fn one_row_tune(
    packed_meta: &'static str,
    all_widths: &'static str,
) -> [(&'static str, &'static str); MMV_TUNE.len() + 3] {
    let mut tune = [("mmv_mrow.m1_decode", "true"); MMV_TUNE.len() + 3];
    let mut i = 0;
    while i < MMV_TUNE.len() {
        tune[i] = MMV_TUNE[i];
        i += 1;
    }
    tune[i] = ("mmv_mrow.q4k_packed_meta", packed_meta);
    tune[i + 1] = ("mmv_mrow.o4_all_widths", all_widths);
    tune
}

const ONE_ROW_TUNE: &[(&str, &str)] = &one_row_tune("true", "false");
const ONE_ROW_WIDE_O4_TUNE: &[(&str, &str)] = &one_row_tune("true", "true");
const ONE_ROW_BYTE_META_TUNE: &[(&str, &str)] = &one_row_tune("false", "false");
const ONE_ROW_BYTE_META_WIDE_O4_TUNE: &[(&str, &str)] = &one_row_tune("false", "true");

/// The one-row GEMV builds (`mmv_mrow.m1_decode`) of one weight format and one set of pins.
struct OneRowBuilds {
    dtype: DType,
    tune: &'static [(&'static str, &'static str)],
    /// The same pins with the four-output build at every width.
    wide_o4_tune: &'static [(&'static str, &'static str)],
    /// The stems of the four-output and of the two-output build, each without and with the residual.
    stems: [[&'static str; 2]; 2],
}

const ONE_ROW_BUILDS: [OneRowBuilds; 3] = [
    OneRowBuilds {
        dtype: DType::Q4K,
        tune: ONE_ROW_TUNE,
        wide_o4_tune: ONE_ROW_WIDE_O4_TUNE,
        stems: [
            [
                "native_mmv_mrow_q4k_o4_m1_packed_meta",
                "native_mmv_mrow_q4k_o4_m1_res_packed_meta",
            ],
            [
                "native_mmv_mrow_q4k_m1_packed_meta",
                "native_mmv_mrow_q4k_m1_res_packed_meta",
            ],
        ],
    },
    OneRowBuilds {
        dtype: DType::Q4K,
        tune: ONE_ROW_BYTE_META_TUNE,
        wide_o4_tune: ONE_ROW_BYTE_META_WIDE_O4_TUNE,
        stems: [
            ["native_mmv_mrow_q4k_o4_m1", "native_mmv_mrow_q4k_o4_m1_res"],
            ["native_mmv_mrow_q4k_m1", "native_mmv_mrow_q4k_m1_res"],
        ],
    },
    OneRowBuilds {
        dtype: DType::Q6K,
        tune: ONE_ROW_TUNE,
        wide_o4_tune: ONE_ROW_WIDE_O4_TUNE,
        stems: [
            ["native_mmv_mrow_q6k_o4_m1", "native_mmv_mrow_q6k_o4_m1_res"],
            ["native_mmv_mrow_q6k_m1", "native_mmv_mrow_q6k_m1_res"],
        ],
    },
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
    /// Whether an `Op::Add` of [`Int8Case::residual`] follows the Linear, for its kernel to fuse.
    pub(super) res: bool,
}

impl Int8Case {
    /// The case's weight starts one block of its format into the tensor, so its blocks sit where a
    /// slice of a larger weight puts them: a Q4_0 or Q8_0 block, and a Q6_K superblock, on a
    /// 2-mod-4 byte boundary. With a residual it starts at the tensor's first element: a Linear at an
    /// offset keeps its `Add` apart.
    pub(super) fn w_off(&self) -> usize {
        if self.res {
            0
        } else {
            infr_gguf::block_layout(self.dtype).0
        }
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
        let res = if self.res { " +res" } else { "" };
        format!(
            "{:?} m={} k={} n={}{res}",
            self.dtype, self.m, self.k, self.n
        )
    }

    /// The residual the case adds, one value per output over [`X_DECADES`] decades, if it adds one.
    pub(super) fn residual(&self) -> Option<Vec<f32>> {
        let mut rng = Lcg::new((self.k * 31 + self.n) as u64 ^ 0x4e5);
        self.res.then(|| {
            (0..self.m * self.n)
                .map(|_| rng.value(false, X_DECADES))
                .collect()
        })
    }

    /// Run the case on `x`, the weight tensor's bytes and `residual`, or `None` where no device
    /// opens.
    pub(super) fn run(&self, x: &[f32], w_bytes: &[u8], residual: Option<&[f32]>) -> Option<Run> {
        match residual {
            Some(r) => run_linear_add(&self.linear(), x, w_bytes, r),
            None => run_linear(&self.linear(), x, w_bytes),
        }
    }

    /// The case's reference, floors and bound over `x` and the weight `w`, its residual included.
    pub(super) fn evaluate(
        &self,
        prec: &Precision,
        x: &[f32],
        w: &[WBlock],
    ) -> Result<Evaluated, String> {
        let shape = (self.m, self.k, self.n);
        let mut e = evaluate(prec, int8_order_of(self.stem), self.dtype, x, w, shape)?;
        if let Some(r) = self.residual() {
            e.add_residual(&r);
        }
        Ok(e)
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
/// the four-output build below [`MMV_O4_MAX_IN_F`], the row-capped `_m4` build up to 4 rows, and
/// past eight rows the two-output `_m16` one at every width.
pub fn mmv_stem(dtype: DType, k: usize, m: usize) -> &'static str {
    if m > 8 {
        return match dtype {
            DType::Q4_0 => "native_mmv_mrow_q4_0_m16",
            DType::Q8_0 => "native_mmv_mrow_q8_0_m16",
            DType::Q4K => "native_mmv_mrow_q4k_m16_packed_meta",
            DType::Q6K => "native_mmv_mrow_q6k_m16",
            other => panic!("no int8 GEMV case over {other:?} weights"),
        };
    }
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
        res: false,
    };
    let mut out = Vec::new();
    match id {
        "int8_mmv" => {
            // The decode row, the narrow, eight-row and sixteen-row multi-row bands, at both builds;
            // the four-output build at a width where each lane loops over several blocks, and the
            // two-output one at the first width that takes it.
            let shapes = [
                (1, 512),
                (3, 1536),
                (4, 512),
                (8, 512),
                (1, MMV_O4_MAX_IN_F),
                (1, LONG_K),
                (8, LONG_K),
                (9, 512),
                (16, LONG_K),
            ];
            for dtype in FORMATS {
                for (m, k) in shapes {
                    let stem = mmv_stem(dtype, k, m);
                    out.push(case(dtype, (m, k), MMV_N, false, MMV_TUNE, stem));
                }
            }
            // Each one-row build at the width that gives each lane one block, and at one where
            // each lane loops. The four-output ones run twice more, at widths that take them only
            // where `mmv_mrow.o4_all_widths` is on.
            for builds in ONE_ROW_BUILDS {
                let dtype = builds.dtype;
                let [o4, o2] = builds.stems;
                for (tune, stems, ks) in [
                    (builds.tune, o4, [512, 1536]),
                    (builds.wide_o4_tune, o4, [MMV_O4_MAX_IN_F, 6400]),
                    (builds.tune, o2, [MMV_O4_MAX_IN_F, LONG_K + 512]),
                ] {
                    for (res, stem) in [false, true].into_iter().zip(stems) {
                        out.extend(ks.map(|k| Int8Case {
                            res,
                            ..case(dtype, (1, k), MMV_N, false, tune, stem)
                        }));
                    }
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
