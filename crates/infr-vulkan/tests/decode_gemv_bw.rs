#![cfg(not(target_os = "macos"))]
//! Cold-weight decode GEMV bandwidth at the real Qwen3-8B decode shapes. Rotates through DISTINCT
//! weight buffers so the aggregate working set exceeds the 96 MiB Infinity Cache — the reported
//! GB/s is TRUE DRAM bandwidth (the in-model INFR_PROF_OPS numbers for small tensors are cache-
//! contaminated).
//!
//! One column per one-row GEMV kernel family the recorder can route a weight to (see [`Col`]):
//! the RM=1 tree grid, the multi-output-row RM=2/4 grid, the subgroup SG NR=2/4/8 kernel, each
//! `gemv.variant` build, and the int8 path (`quant_q8` + `linear_mmv_mrow` at rows=1) a model's
//! decode takes on a device with the int8 dot. Each column asserts the kernel its first dispatch
//! built, so a column whose routing quietly lands on another kernel fails instead of reporting
//! that kernel under its own label; a column with no build for a shape's dtype prints `-`.
//!
//! Every correctness run writes over a NaN-filled output and must leave every value finite. RM is
//! compared with the tree kernel bit for bit (per-row math is unchanged); the reassociated
//! columns within a bound scaled to the output's magnitude ([`F32_REORDER_TOL`]), the int8 column
//! against the tree kernel on its own int8 activation ([`INT8_TOL`]) and, loosely, against the
//! f32 tree output ([`INT8_F32_TOL`]). Their `maxrel` and that scaled error (`err`, against the
//! tight reference) are printed beside the bandwidth; `maxrel` is not asserted, since an output
//! near zero makes it large for a correct kernel.
//!
//! GB/s counts the weight bytes only, for every column. The int8 column's time includes one
//! `quant_q8` of the activation per GEMV, as the fused-residual decode Linear pays it; a plain
//! decode Linear that reads the same activation as the one before it skips that dispatch.
//!
//! Runs on the device `INFR_DEV` names and prints it, an integrated GPU included (the reps go
//! through `infr_vulkan::bench::run`, which cuts them into segments inside its watchdog); skips a
//! non-Vulkan `INFR_DEV`. The bandwidth is the host window, per op; every check runs without it,
//! and it is taken only under `INFR_MEASURE=1`. Run:
//!   INFR_MEASURE=1 INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --test decode_gemv_bw -- --ignored --nocapture
use infr_core::DType;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_testkit::nan_max;
use infr_vulkan::{Recorder, VulkanBackend};
use std::fmt::Write as _;

/// Bytes per block, from the shared decode spec (`infr_core::decode_spec` via
/// `infr_gguf::block_layout`) — not a hand-kept local table.
fn blk_bytes(dt: DType) -> usize {
    infr_gguf::block_layout(dt).1
}

/// Largest `|got - tree| / max|tree|` a column that reorders the f32 sum may reach.
const F32_REORDER_TOL: f32 = 1e-4;
/// The same bound for the int8 column against its own reference: the tree kernel run on the
/// activation `quant_q8` produced, dequantized on the host (`qa · dact`). What is left is f32
/// association.
const INT8_TOL: f32 = 3e-4;
/// The int8 column's bound against the f32 tree kernel's output: the activation's per-32-block
/// int8 rounding sets it.
const INT8_F32_TOL: f32 = 2e-2;
/// Weight bytes each column rotates through per shape, at least: past the 96 MiB Infinity Cache,
/// so every GEMV reads its weight from DRAM.
const WORKING_SET: usize = 200 << 20;
/// The output's fill before every correctness run, so a row a kernel never writes cannot pass.
const SENTINEL: f32 = f32::NAN;

/// `got` against `reference`: the max relative error per output (`maxrel`), and the max error
/// over `max|reference|` (`err`). Either is NaN where an input holds one.
fn deviation(reference: &[f32], got: &[f32]) -> (f32, f32) {
    let scale = reference.iter().fold(0f32, |m, a| nan_max(m, a.abs()));
    reference
        .iter()
        .zip(got)
        .fold((0f32, 0f32), |(mr, err), (a, b)| {
            (
                nan_max(mr, (a - b).abs() / (a.abs().max(b.abs()) + 1e-6)),
                nan_max(err, (a - b).abs() / scale),
            )
        })
}

/// The layout suffixes of the one-row int8 GEMV builds without a residual, every format's.
const INT8_LAYOUTS: [&str; 6] = ["", "_m1", "_m4", "_o4", "_o4_m1", "_o4_m4"];
/// The suffixes of Q4_K's builds that load the block metadata at once
/// (`mmv_mrow.q4k_packed_meta`).
const INT8_Q4K_PACKED_LAYOUTS: [&str; 6] = [
    "_packed_meta",
    "_m1_packed_meta",
    "_m4_packed_meta",
    "_o4_packed_meta",
    "_o4_m1_packed_meta",
    "_o4_m4_packed_meta",
];

/// A one-row GEMV kernel family, each its own column.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Col {
    /// The RM=1 tree kernel (`Recorder::linear_native_at`).
    Tree,
    /// The multi-output-row grid at this many rows (`gemv_rm.rows`).
    Rm(u32),
    /// The subgroup kernel at this NR (`gemv_sg.rows`).
    Sg(u32),
    /// A `gemv.variant` build (`kernels::GEMV_RM_V2_VARIANTS`).
    Variant(&'static str),
    /// `quant_q8` + `linear_mmv_mrow` at rows=1, on the tree column's backend and weights.
    Int8,
}

impl Col {
    fn label(self) -> String {
        match self {
            Self::Tree => "tree".into(),
            Self::Rm(r) => format!("RM{r}"),
            Self::Sg(n) => format!("SG{n}"),
            Self::Variant(v) => format!("v.{v}"),
            Self::Int8 => "i8".into(),
        }
    }

    /// The kernel name this column claims to run on `dt`, or `None` where the library has no
    /// such build for `dt`. Read with [`Col::runs`].
    fn stem(self, dt: DType) -> Option<String> {
        let f = match dt {
            DType::Q4K => "q4k",
            DType::Q6K => "q6k",
            DType::Iq4Xs => "iq4xs",
            _ => return None,
        };
        match (self, dt) {
            (Self::Tree, _) => Some(format!("native_{f}")),
            (Self::Rm(r), DType::Q4K | DType::Q6K) => Some(format!("native_{f}_rm{r}")),
            (Self::Sg(_), DType::Q6K) => Some(format!("native_{f}_sg")),
            (Self::Variant(v), DType::Q4K) | (Self::Variant(v @ "sg"), DType::Q6K) => {
                Some(format!("native_{f}_rm2_{v}"))
            }
            (Self::Int8, _) => Some(format!("native_mmv_mrow_{f}")),
            _ => None,
        }
    }

    /// Whether `built`, the kernels this column's first dispatch built, are the ones [`Col::stem`]
    /// claims. The int8 build carries a layout suffix the `mmv_*` knobs choose, so it is one of
    /// [`INT8_LAYOUTS`] on the stem, or for Q4_K one of [`INT8_Q4K_PACKED_LAYOUTS`]; the rest match
    /// exactly. One SG build serves every rows and width by specialization, so its name shows
    /// neither: that the pinned `gemv_sg.rows` reaches the pipeline is what the library's `sg_gemv`
    /// cases check.
    fn runs(self, stem: &str, built: &[&str]) -> bool {
        let gemv: Vec<&str> = match self {
            Self::Int8 => {
                if !built.contains(&"quant_q8") {
                    return false;
                }
                built.iter().copied().filter(|n| *n != "quant_q8").collect()
            }
            _ => built.to_vec(),
        };
        let [name] = gemv[..] else {
            return false;
        };
        match self {
            Self::Int8 => name.strip_prefix(stem).is_some_and(|layout| {
                INT8_LAYOUTS.contains(&layout)
                    || (stem.ends_with("_q4k") && INT8_Q4K_PACKED_LAYOUTS.contains(&layout))
            }),
            _ => name == stem,
        }
    }

    /// The tuning pins that send a one-row `linear_native` to this column's kernel: every
    /// routing group is pinned, so no default decides a column (the recorder tries SG, then the
    /// `gemv.variant` build, then RM, then the tree kernel).
    fn tune(self) -> Vec<(&'static str, String)> {
        let mut t = vec![
            ("gemv_rm.min_out", "0".to_string()),
            ("gemv_rm.max_out", "999999".to_string()),
            ("gemv_sg.min_out", "0".to_string()),
            ("gemv_sg.max_out", "999999".to_string()),
        ];
        let (rm, sg, variant) = match self {
            Self::Rm(r) => (Some(r), None, "none"),
            Self::Sg(n) => (None, Some(n), "none"),
            Self::Variant(v) => (None, None, v),
            Self::Tree | Self::Int8 => (None, None, "none"),
        };
        t.push(("gemv_rm.enabled", rm.is_some().to_string()));
        t.push(("gemv_sg.enabled", sg.is_some().to_string()));
        if let Some(r) = rm {
            t.push(("gemv_rm.rows", r.to_string()));
        }
        if let Some(n) = sg {
            t.push(("gemv_sg.rows", n.to_string()));
        }
        t.push(("gemv.variant", variant.to_string()));
        t
    }
}

#[test]
fn the_int8_column_takes_only_its_own_builds() {
    let runs = |dt, name: &'static str| {
        let stem = Col::Int8.stem(dt).unwrap();
        Col::Int8.runs(&stem, &["quant_q8", name])
    };
    assert!(runs(DType::Iq4Xs, "native_mmv_mrow_iq4xs"));
    assert!(runs(DType::Iq4Xs, "native_mmv_mrow_iq4xs_o4_m4"));
    assert!(!runs(
        DType::Iq4Xs,
        "native_mmv_mrow_iq4xs_o4_m4_packed_meta"
    ));
    assert!(!runs(DType::Iq4Xs, "native_mmv_mrow_iq4xs_m4_res"));
    assert!(!runs(DType::Iq4Xs, "native_mmv_mrow_iq4xs_other"));
    assert!(runs(DType::Q4K, "native_mmv_mrow_q4k_m4"));
    assert!(runs(DType::Q4K, "native_mmv_mrow_q4k_o4_m1_packed_meta"));
    assert!(runs(DType::Q6K, "native_mmv_mrow_q6k_m1"));
    assert!(!runs(DType::Q6K, "native_mmv_mrow_q6k_m1_res"));
    assert!(runs(DType::Q4K, "native_mmv_mrow_q4k_m4_packed_meta"));
    assert!(runs(DType::Q4K, "native_mmv_mrow_q4k_o4_packed_meta"));
    assert!(runs(DType::Q4K, "native_mmv_mrow_q4k_o4_m4_packed_meta"));
    assert!(!runs(
        DType::Q4K,
        "native_mmv_mrow_q4k_o4_m4_res_packed_meta"
    ));
    let stem = Col::Int8.stem(DType::Iq4Xs).unwrap();
    assert!(!Col::Int8.runs(&stem, &["native_mmv_mrow_iq4xs"]));
}

const COLS: [Col; 11] = [
    Col::Tree,
    Col::Rm(2),
    Col::Rm(4),
    Col::Sg(2),
    Col::Sg(4),
    Col::Sg(8),
    Col::Variant("reg"),
    Col::Variant("sg"),
    Col::Variant("dbuf"),
    Col::Variant("wg128"),
    Col::Int8,
];

/// (label, in_f, out_f, dtype) — the Qwen3-8B decode GEMV shapes.
const SHAPES: [(&str, usize, usize, DType); 18] = [
    ("q      ", 4096usize, 4096usize, DType::Q4K),
    ("k/v    ", 4096, 1024, DType::Q4K),
    ("qkv-fus", 4096, 6144, DType::Q4K),
    ("o      ", 4096, 4096, DType::Q4K),
    ("gate+up", 4096, 24576, DType::Q4K),
    ("down-q4", 12288, 4096, DType::Q4K),
    ("down-q6", 12288, 4096, DType::Q6K),
    ("v-q6   ", 4096, 1024, DType::Q6K),
    ("v2k-q6 ", 2816, 2048, DType::Q6K),
    ("o2k-q6 ", 4096, 2048, DType::Q6K),
    ("o-q6   ", 4096, 4096, DType::Q6K),
    ("lm_head", 4096, 151936, DType::Q6K),
    // IQ4_XS: same shapes as the Q4_K rows above — codebook-decode ALU-bound-ness (fewer
    // bytes/weight than Q4_K, yet slower) must hold at TRUE (>96 MiB, cache-busting) DRAM
    // bandwidth too, not just in the small-model INFR_PROF_OPS numbers (which are cache-warm).
    ("q -iq4x", 4096, 4096, DType::Iq4Xs),
    ("k/v-iq4", 4096, 1024, DType::Iq4Xs),
    ("qkv-iq4", 4096, 6144, DType::Iq4Xs),
    ("o  -iq4", 4096, 4096, DType::Iq4Xs),
    ("g+u-iq4", 4096, 24576, DType::Iq4Xs),
    ("dn -iq4", 12288, 4096, DType::Iq4Xs),
];

fn backend_for(col: Col) -> VulkanBackend {
    let mut cfg = infr_testkit::env_device_config();
    for (key, value) in col.tune() {
        cfg.kernels.vulkan.tune.pin(key, &value);
    }
    VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap()
}

/// `n_w` weight banks of `wbytes` pseudo-random bytes, each block's scales set small.
fn synth_weights(dt: DType, wbytes: usize, n_w: usize) -> Vec<Vec<u8>> {
    (0..n_w)
        .map(|s| {
            let mut src: Vec<u8> = (0..wbytes)
                .map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(s as u32) >> 24) as u8)
                .collect();
            for blk in src.chunks_exact_mut(blk_bytes(dt)) {
                match dt {
                    DType::Q4K => {
                        blk[0..2].copy_from_slice(&[0x00, 0x1C]);
                        blk[2..4].copy_from_slice(&[0x00, 0x1C]);
                    }
                    DType::Q6K => blk[208..210].copy_from_slice(&[0x00, 0x1C]),
                    DType::Iq4Xs => blk[0..2].copy_from_slice(&[0x00, 0x1C]),
                    _ => unreachable!(),
                }
            }
            src
        })
        .collect()
}

/// Each column on one shape of [`SHAPES`]: its kernel and output checked, then, under `measure`,
/// its cold bandwidth printed. Without it only the first weight bank is made, the one the checks
/// read.
///
/// The `gemv*` tuning parameters are resolved at backend construction — the routing knobs are
/// a VALUE, not process env — so each column is its own backend and they all stay live together
/// (the interleaved best-of-3 below needs that). The int8 column dispatches its kernels by
/// name, so it shares the tree column's backend and weights.
///
/// The backends are built here and dropped with the call, and only for the columns
/// a shape's dtype has builds for: each holds that shape's cache-busting weight set (at least
/// `WORKING_SET`), and holding them across every shape trips the VRAM guard on a 24 GiB part.
/// Per-shape backends bound the peak to one shape's sets.
fn bench_shape((label, in_f, out_f, dt): (&str, usize, usize, DType), i8_dot: bool, measure: bool) {
    let xmax = 12288;
    let xs: Vec<f32> = (0..xmax).map(|i| ((i % 61) as f32 - 30.0) * 0.01).collect();

    // (column, its kernel stem). Tree is first, and is the reference every other column is
    // compared with.
    let cols: Vec<(Col, String)> = COLS
        .iter()
        .filter(|&&c| c != Col::Int8 || i8_dot)
        .filter_map(|&c| Some((c, c.stem(dt)?)))
        .collect();
    assert!(cols[0].0 == Col::Tree);
    // Backend index per column: the int8 column rides the tree column's backend.
    let mut bes: Vec<VulkanBackend> = Vec::new();
    let be_ix: Vec<usize> = cols
        .iter()
        .map(|&(c, _)| {
            if c == Col::Int8 {
                0
            } else {
                bes.push(backend_for(c));
                bes.len() - 1
            }
        })
        .collect();
    let x: Vec<_> = bes
        .iter()
        .map(|be| {
            let b = be.alloc(xmax * 4, BufferUsage::Activations).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
            b
        })
        .collect();
    let wbytes = in_f * out_f / 256 * blk_bytes(dt);
    let n_w = if measure {
        WORKING_SET.div_ceil(wbytes).clamp(3, 24)
    } else {
        1
    };
    // The same synthetic weight bytes, uploaded once per backend (a buffer belongs to the
    // device that allocated it) — so every column's compare is against the SAME weights, and
    // the working set per column is the same.
    let src = synth_weights(dt, wbytes, n_w);
    let per_be: Vec<(Vec<_>, _)> = bes
        .iter()
        .map(|be| {
            let ws: Vec<_> = src
                .iter()
                .map(|s| {
                    let w = be.alloc(wbytes, BufferUsage::Weights).unwrap();
                    be.upload(w.as_ref(), s).unwrap();
                    w
                })
                .collect();
            let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
            (ws, y)
        })
        .collect();
    // The int8 column's quantized activation (`qa`) and its per-32-block scales, on the tree
    // backend.
    let nblk = in_f / 32;
    let q8 = [in_f, nblk * 2, nblk * 2]
        .map(|bytes| bes[0].alloc(bytes, BufferUsage::Activations).unwrap());
    let reps = (n_w * 4).max(40);

    // One GEMV of column `ci` on weight `w`, recorded into `rec`.
    let record = |ci: usize, rec: &Recorder<'_>, w: &dyn Buffer| {
        let b = be_ix[ci];
        let (x, y) = (x[b].as_ref(), per_be[b].1.as_ref());
        if cols[ci].0 == Col::Int8 {
            let [qa, dact, sact] = q8.each_ref().map(|q| q.as_ref());
            rec.quant_q8(x, qa, dact, sact, 1, in_f);
            rec.linear_mmv_mrow(dt, w, 0, qa, dact, sact, None, y, 1, in_f, out_f);
        } else {
            rec.linear_native(dt, w, 0, x, y, 1, in_f, out_f);
        }
    };
    // The output of `rec_fn` on backend `b`, recorded over a `SENTINEL`-filled `y`, and the
    // kernels that run built.
    let run_on = |b: usize, rec_fn: &dyn Fn(&Recorder<'_>)| -> (Vec<f32>, Vec<&'static str>) {
        let be = &bes[b];
        let y = per_be[b].1.as_ref();
        be.upload(y, bytemuck::cast_slice(&vec![SENTINEL; out_f]))
            .unwrap();
        let before = be.built_kernel_names();
        let rec = be.recorder().unwrap();
        rec_fn(&rec);
        rec.finish().unwrap();
        let built = be
            .built_kernel_names()
            .into_iter()
            .filter(|n| !before.contains(n))
            .collect();
        let mut out = vec![0u8; out_f * 4];
        be.download(y, &mut out).unwrap();
        (bytemuck::cast_slice::<u8, f32>(&out).to_vec(), built)
    };
    // Column `ci`'s output on the first weight.
    let run_once = |ci: usize| {
        let b = be_ix[ci];
        run_on(b, &|rec| record(ci, rec, per_be[b].0[0].as_ref()))
    };
    // The int8 column's reference: the tree kernel on the activation its `quant_q8` left in
    // `q8`, dequantized on the host (`qa · dact`).
    let int8_ref = || -> Vec<f32> {
        let mut qa = vec![0u8; in_f];
        bes[0].download(q8[0].as_ref(), &mut qa).unwrap();
        let mut dact = vec![0u8; nblk * 2];
        bes[0].download(q8[1].as_ref(), &mut dact).unwrap();
        let dact: Vec<f32> = dact
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&h| half::f16::from_le_bytes(h).to_f32())
            .collect();
        let xq: Vec<f32> = (0..in_f)
            .map(|i| f32::from(qa[i] as i8) * dact[i / 32])
            .collect();
        let xq_buf = bes[0].alloc(in_f * 4, BufferUsage::Activations).unwrap();
        bes[0]
            .upload(xq_buf.as_ref(), bytemuck::cast_slice(&xq))
            .unwrap();
        let (w, y) = (per_be[0].0[0].as_ref(), per_be[0].1.as_ref());
        run_on(0, &|rec| {
            rec.linear_native(dt, w, 0, xq_buf.as_ref(), y, 1, in_f, out_f)
        })
        .0
    };
    // Correctness, and that each column ran the kernel its label names. The int8 column
    // runs after tree, on its backend, so it builds only its own kernels.
    let mut base = Vec::new();
    let mut maxrel = vec![None; cols.len()];
    for (ci, (col, stem)) in cols.iter().enumerate() {
        let (got, built) = run_once(ci);
        assert!(
            col.runs(stem, &built),
            "{label} {}: built {built:?}, not the `{stem}` kernel the column names",
            col.label()
        );
        let unwritten = got.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(
            unwritten,
            0,
            "{label} {}: {unwritten} outputs are not finite (unwritten, or NaN/inf)",
            col.label()
        );
        if ci == 0 {
            base = got;
            continue;
        }
        if let Col::Rm(_) = col {
            // RM stays BIT-identical to the tree kernel.
            let mism = base
                .iter()
                .zip(&got)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                mism,
                0,
                "{label} {}: {mism} bits differ from tree",
                col.label()
            );
            continue;
        }
        // Reassociated (not bit-identical): how close it stays to its reference.
        let (reference, tol) = if *col == Col::Int8 {
            (int8_ref(), INT8_TOL)
        } else {
            (base.clone(), F32_REORDER_TOL)
        };
        let (mr, err) = deviation(&reference, &got);
        assert!(
            err <= tol,
            "{label} {}: max |got - ref| is {err:.1e} of max|ref|, past {tol:.0e}",
            col.label()
        );
        if *col == Col::Int8 {
            // Its reference reads the same `quant_q8` output, so only this end-to-end bound
            // against the f32 tree sees a quantizer fault.
            let (_, e2e) = deviation(&base, &got);
            assert!(
                e2e <= INT8_F32_TOL,
                "{label} i8: max |got - tree| is {e2e:.1e} of max|tree|, past {INT8_F32_TOL:.0e}"
            );
        }
        maxrel[ci] = Some((mr, err));
    }
    if !measure {
        return;
    }

    // Bandwidth (cold, rotated), in the host window (recording and submission included, as
    // the device pages were recorded with). The runner cuts the reps into segments by
    // measured GPU time, so a large shape stays inside an integrated GPU's watchdog; one
    // untimed run first keeps pipeline creation and first touch out of its probe.
    let bench = |ci: usize| -> f64 {
        let b = be_ix[ci];
        let run = || {
            infr_vulkan::bench::run(&bes[b], reps, |rec, r| {
                record(ci, rec, per_be[b].0[r % n_w].as_ref());
                Ok(())
            })
            .unwrap()
        };
        run();
        infr_testkit::bench::gbps(wbytes, run().host_per_op())
    };
    // Best-of-3, interleaved, to fight the ~25% thermal swing.
    let mut best = vec![0f64; cols.len()];
    for _ in 0..3 {
        for (ci, b) in best.iter_mut().enumerate() {
            *b = b.max(bench(ci));
        }
    }
    let mut line = format!(
        "  {label} in{in_f} out{out_f} {dt:?} [{} MiB] GB/s:",
        wbytes >> 20
    );
    for c in COLS {
        let gbs = cols.iter().position(|(cc, _)| *cc == c).map(|ci| best[ci]);
        match gbs {
            Some(g) => _ = write!(line, " {} {g:4.0}", c.label()),
            None => _ = write!(line, " {} -", c.label()),
        }
    }
    let top = (1..cols.len())
        .max_by(|&a, &b| best[a].total_cmp(&best[b]))
        .unwrap_or(0);
    let _ = write!(
        line,
        "  (best {} vs tree {:+.0}%)  maxrel/err:",
        cols[top].0.label(),
        (best[top] / best[0] - 1.0) * 100.0
    );
    for (ci, m) in maxrel.iter().enumerate() {
        if let Some((mr, err)) = m {
            let _ = write!(line, " {} {mr:.1e}/{err:.1e}", cols[ci].0.label());
        }
    }
    println!("{line}");
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn decode_gemv_bw() {
    // The device the environment names (`INFR_DEV`; unset keeps the backend's default). A name
    // that is not a Vulkan device (`cpu`, `metal`) would open the default Vulkan device instead.
    let dev = infr_testkit::env_device_config().device.dev;
    if let Some(name) = dev
        .as_deref()
        .filter(|d| !d.trim().is_empty() && infr_core::config::vulkan_dev_spec(Some(d)).is_none())
    {
        infr_testkit::note_skip(&format_args!(
            "INFR_DEV={name:?} is not a Vulkan device; this bench measures one"
        ));
        return;
    }
    let i8_dot = {
        let caps = backend_for(Col::Tree).capabilities();
        println!("device={dev:?} name={}", caps.name);
        if !caps.i8_dot {
            eprintln!(
                "note: {} has no int8 dot; the i8 column (quant_q8 + linear_mmv_mrow) is left out",
                caps.name
            );
        }
        caps.i8_dot
    };
    let measure = infr_testkit::measure_requested();
    for shape in SHAPES {
        bench_shape(shape, i8_dot, measure);
    }
}
