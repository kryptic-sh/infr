//! The int8 coopmat GEMM on `Q2_0` and `PQ2_0` at the shapes of an 8B model's projections, where
//! `i8cm_kq_matches_its_decomposition` runs one small shape.
//!
//! Each `Linear` goes through the adapter, so the tile is the route's own pick, and is held to the
//! parent module's decomposition and bound over the int8 codes and scales `quant_q8` stores (the
//! route records the same shader on the same input, so the codes read back here are its own).
//!
//! The outputs checked are a sample, chosen to reach every workgroup tile (`I8cmTile::L`, every
//! pair of a token tile and a weight-row tile) at an offset that varies from tile to tile: one row
//! of each token tile, the first and last rows and every row of a ragged tail, each against one
//! column of each weight-row tile and the first and last columns; and besides those the first and
//! last rows whole and the first and last columns whole. Every output sums every k block, so each
//! checked one covers the first and last.

use super::{download_bytes, f16_at, synth_bank};
use crate::gemm::I8cmTile;
use crate::VulkanBackend;
use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::TensorDesc;
use infr_core::DType;
use std::collections::BTreeSet;

/// The parent module's bound, on an output's error over its absolute term sum.
const BOUND: f64 = 1e-5;

/// One row or column of each `tile`-wide tile of `0..len`, at an offset that varies with the tile,
/// and the first and last of `0..len`.
fn one_per_tile(len: usize, tile: usize) -> BTreeSet<usize> {
    (0..len.div_ceil(tile))
        .map(|t| {
            let start = t * tile;
            start + (t * 37 + 5) % tile.min(len - start)
        })
        .chain([0, len - 1])
        .collect()
}

/// What the checked outputs of one `Linear` showed.
#[derive(Default)]
struct Errors {
    outputs: usize,
    /// The largest error over `BOUND` times the term sum, and the output it is at.
    worst: f64,
    at: (usize, usize),
    /// Sums of `(got − want) / term sum`, and of the same signed by `want`'s sign, which is
    /// negative where the outputs are short of their magnitude.
    signed: f64,
    outward: f64,
}

/// Run one `[m, in_f] x [out_f, in_f]ᵀ` `Linear` of format `dt` through the adapter and score the
/// sampled outputs.
fn linear_errors(be: &VulkanBackend, dt: DType, (m, in_f, out_f): (usize, usize, usize)) -> Errors {
    let (epb, bpb) = infr_gguf::block_layout(dt);
    let bank = synth_bank(dt, out_f * in_f, 0x5eed ^ dt as u64);
    let x: Vec<f32> = (0..m * in_f)
        .map(|i| (i as f32 * 0.37).sin() * (1.0 + (i % 97) as f32 * 0.05))
        .collect();
    let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let wb = be.alloc(bank.len(), BufferUsage::Weights).unwrap();
    be.upload(wb.as_ref(), &bank).unwrap();
    let yb = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();

    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
    let yi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let plan = be.compile(&g).expect("compile");
    let mut binds = Bindings::new();
    binds.bind(xi, xb.as_ref());
    binds.bind(wi, wb.as_ref());
    binds.bind(yi, yb.as_ref());
    let ((), grids) = crate::recorder::capture_test_grids(|| {
        be.execute(plan.as_ref(), &binds).expect("execute");
    });
    let stem = match dt {
        DType::Q2_0 => "native_gemm_i8cm_q2_0_l",
        DType::Pq2_0 => "native_gemm_i8cm_pq2_0_l",
        other => panic!("no stem for {other:?}"),
    };
    let kernel = if be.int8_coopmat_gfx12() {
        format!("{stem}_gfx12")
    } else {
        stem.to_string()
    };
    let gemms: Vec<_> = grids
        .iter()
        .filter(|(k, _)| k.starts_with("native_gemm_"))
        .collect();
    let want_grid = [
        (m.div_ceil(I8cmTile::L.tokens()) * (out_f / I8cmTile::L.rows())) as u32,
        1,
        1,
    ];
    assert!(
        matches!(gemms[..], [&(k, grid)] if k == kernel && grid == want_grid),
        "{dt:?} {m}x{in_f}x{out_f}: expected {kernel} {want_grid:?}, dispatched {grids:?}"
    );
    let mut got = vec![0f32; m * out_f];
    be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();

    // The codes and scales the GEMM read.
    let nblk = in_f / 32;
    let rows = m.div_ceil(64) * 64;
    let qa = be.alloc(rows * in_f, BufferUsage::Activations).unwrap();
    let dact = be.alloc(rows * nblk * 2, BufferUsage::Activations).unwrap();
    let sact = be.alloc(rows * nblk * 2, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.quant_q8(
        xb.as_ref(),
        qa.as_ref(),
        dact.as_ref(),
        sact.as_ref(),
        m,
        in_f,
    );
    rec.finish().unwrap();
    let qa = download_bytes(be, qa.as_ref());
    let dact = download_bytes(be, dact.as_ref());

    let tile_rows = I8cmTile::L.tokens();
    let mut some_rows = one_per_tile(m, tile_rows);
    some_rows.extend(m - m % tile_rows..m);
    let some_cols = one_per_tile(out_f, I8cmTile::L.rows());
    let row_bytes = in_f / epb * bpb;
    let mut e = Errors::default();
    for o in 0..out_f {
        // `Q2_0` and `PQ2_0` carry no min, so the term is `dA · Σ qa·w` alone.
        let w = infr_gguf::dequant::dequant_block(dt, &bank[o * row_bytes..(o + 1) * row_bytes])
            .unwrap();
        for r in 0..m {
            let whole = r == 0 || r == m - 1 || o == 0 || o == out_f - 1;
            if !whole && !(some_rows.contains(&r) && some_cols.contains(&o)) {
                continue;
            }
            let (mut want, mut mag) = (0f64, 0f64);
            for (b, (q, w)) in qa[r * in_f..(r + 1) * in_f]
                .as_chunks::<32>()
                .0
                .iter()
                .zip(w.as_chunks::<32>().0)
                .enumerate()
            {
                let da = f16_at(&dact, r * nblk + b);
                let (mut dot, mut abs) = (0f64, 0f64);
                for (&q, &w) in q.iter().zip(w) {
                    let t = (q as i8) as f64 * w as f64;
                    dot += t;
                    abs += t.abs();
                }
                want += da * dot;
                mag += da.abs() * abs;
            }
            let err = got[r * out_f + o] as f64 - want;
            e.outputs += 1;
            e.signed += err / mag;
            e.outward += err * want.signum() / mag;
            let ratio = err.abs() / (BOUND * mag);
            // A NaN output counts as the worst there is.
            if ratio > e.worst || ratio.is_nan() {
                (e.worst, e.at) = (ratio, (r, o));
            }
        }
    }
    e
}

#[test]
#[ignore = "requires a Vulkan GPU with int8 cooperative matrix"]
fn i8cm_ternary_matches_its_decomposition_at_8b_shapes() {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.tune.pin("gemm_i8cm_kq.enabled", "true");
    let Some(be) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return;
    };
    if !be.i8cm_kq_ready() {
        eprintln!(
            "i8cm_ternary_matches_its_decomposition_at_8b_shapes: int8 coopmat GEMM not armed — \
             skipped"
        );
        return;
    }
    let mut failed = Vec::new();
    for dt in [DType::Q2_0, DType::Pq2_0] {
        for (in_f, out_f) in [(4096, 24576), (12288, 4096), (4096, 6144), (4096, 4096)] {
            for m in [512, 530] {
                let e = linear_errors(&be, dt, (m, in_f, out_f));
                assert!(!e.worst.is_nan(), "{dt:?}: a NaN output at {:?}", e.at);
                let n = e.outputs as f64;
                let line = format!(
                    "{dt:?} m={m} {in_f}x{out_f}: {} outputs, worst error / bound = {:.4} at \
                     {:?}, mean (got-want)/term sum = {:+.3e}, signed by want = {:+.3e}",
                    e.outputs,
                    e.worst,
                    e.at,
                    e.signed / n,
                    e.outward / n
                );
                eprintln!("{line}");
                if e.worst > 1.0 {
                    failed.push(line);
                }
            }
        }
    }
    assert!(failed.is_empty(), "past the bound:\n{}", failed.join("\n"));
}
