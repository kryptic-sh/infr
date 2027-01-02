//! Argmax, sampling and the embed gather.

use super::quant_synth::{quantize_q8_0, synth_iq4xs, synth_q4k, synth_q5_0, synth_q6k};
use super::*;
use infr_testkit::synth_weight;

// ============================================================================
// GPU-resident decode path: Op::Argmax / Op::Sample / Op::EmbedGather.
//
// These ops move the last decode step onto the GPU so decode only reads back
// the 4-byte token id (Argmax/Sample) or the gathered embedding rows
// (EmbedGather), not the [vocab] logits or a host-dequantized embed table. The
// kernels (argmax_f32 / sample_f32 in elementwise_norms.metal, embed_gather_*
// in embed_gather.metal) were added without a Metal device in the loop, so
// until now only the kernel-name tripwire covered them — nothing checked their
// NUMBERS. Each test runs the SAME graph op on the CPU interpreter (the trusted
// reference for these arms) and on Metal and asserts the result matches.
// ============================================================================

// A token id is a u32 bit-pattern stored in the f32 dst slot; compare raw bits
// (a wrong token is a different id, an exact match is bit-equal — no tolerance,
// and NaN-safe unlike a float subtract).
fn assert_id_parity(g: &Graph, bound: &[(TensorId, Vec<u8>)], dst: TensorId, rows: usize) {
    let cpu = run(&CpuBackend::new(), g, bound, dst, rows);
    let mtl = run(
        &MetalBackend::new().expect("metal backend"),
        g,
        bound,
        dst,
        rows,
    );
    for r in 0..rows {
        assert_eq!(
            cpu[r].to_bits(),
            mtl[r].to_bits(),
            "token id row {r}: cpu={} metal={}",
            cpu[r].to_bits(),
            mtl[r].to_bits(),
        );
    }
}

// argmax_f32: greedy token = highest logit (lowest index on ties). With
// distinct logits — the real decode case, since vocab-scale logit sums are
// ~never bit-equal — Metal must land on the same id as the host argmax. An
// injected unique peak anchors a known answer; the surrounding random spread
// exercises the strided-scan + tree reduce over a vocab-scale buffer.
#[test]
#[ignore = "requires a Metal GPU"]
fn argmax_f32_matches_cpu() {
    for (n, seed, peak) in [
        (151936usize, 7u64, 90210usize),
        (8192, 8, 4001),
        (4099, 9, 0),
    ] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1], DType::F32));
        g.push(Op::Argmax {
            x,
            dst,
            n: n as u32,
            rows: 1,
        });
        let mut xs: Vec<f32> = rand_f32(n, seed).iter().map(|v| v * 10.0).collect();
        xs[peak] = 1000.0; // unique max
        assert_id_parity(&g, &[(x, f32_bytes(&xs))], dst, 1);
        // Known answer too, not just CPU==Metal agreement.
        let got = run(
            &MetalBackend::new().unwrap(),
            &g,
            &[(x, f32_bytes(&xs))],
            dst,
            1,
        );
        assert_eq!(got[0].to_bits() as usize, peak, "argmax n={n}");
    }

    let n = 151_936usize;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![n], DType::F32));
    let dst = g.output(TensorDesc::new(vec![1], DType::F32));
    g.push(Op::Argmax {
        x,
        dst,
        n: n as u32,
        rows: 1,
    });
    let mut xs = vec![-1.0f32; n];
    xs[17] = 10.0;
    xs[90_210] = 10.0;
    let got = run(
        &MetalBackend::new().unwrap(),
        &g,
        &[(x, f32_bytes(&xs))],
        dst,
        1,
    );
    assert_eq!(got[0].to_bits(), 17, "argmax must keep the lowest tie");

    // The same tie on the single-threadgroup kernel (n within one 256-lane scan): index 256 lands
    // on lane 0 and index 1 on lane 1, so a reduce that breaks ties by lane rather than by index
    // returns 256.
    let small = 4099usize;
    let mut gs = Graph::new();
    let xs_id = gs.input(TensorDesc::new(vec![small], DType::F32));
    let dst_s = gs.output(TensorDesc::new(vec![1], DType::F32));
    gs.push(Op::Argmax {
        x: xs_id,
        dst: dst_s,
        n: small as u32,
        rows: 1,
    });
    let mut tied = vec![-1.0f32; small];
    tied[256] = 10.0;
    tied[1] = 10.0;
    let got = run(
        &MetalBackend::new().unwrap(),
        &gs,
        &[(xs_id, f32_bytes(&tied))],
        dst_s,
        1,
    );
    assert_eq!(
        got[0].to_bits(),
        1,
        "argmax_f32 must keep the lowest tied index"
    );

    xs.fill(f32::NEG_INFINITY);
    xs[90_210] = -1e35;
    let got = run(
        &MetalBackend::new().unwrap(),
        &g,
        &[(x, f32_bytes(&xs))],
        dst,
        1,
    );
    assert_eq!(
        got[0].to_bits() as usize,
        90_210,
        "argmax must cover the full finite f32 range",
    );
}

// sample_f32: temperature + top-k + top-p stochastic pick, with the uniform
// draw factored out into the `u` input so the op is a pure function. It must
// mirror the host `sample_logits` order of operations exactly, so the same `u`
// picks the same token. Distinct logits; sweep `u` and the (top_k, temp, top_p)
// knobs. top_k stays <= 64 (the kernel's SAMPLE_KMAX cap, which the caller
// respects — a larger top_k would diverge from the uncapped host reference).
#[test]
#[ignore = "requires a Metal GPU"]
fn sample_f32_matches_cpu() {
    let n = 8192usize;
    let xs: Vec<f32> = rand_f32(n, 21).iter().map(|v| v * 8.0).collect();
    for (top_k, temp, top_p) in [
        (40u32, 0.8f32, 0.95f32),
        (64, 1.0, 1.0),
        (20, 0.7, 0.90),
        (8, 1.2, 0.98),
    ] {
        for &uu in &[0.03f32, 0.29, 0.51, 0.74, 0.97] {
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![n], DType::F32));
            let u = g.input(TensorDesc::new(vec![1], DType::F32));
            let dst = g.output(TensorDesc::new(vec![1], DType::F32));
            g.push(Op::Sample {
                x,
                u,
                dst,
                n: n as u32,
                top_k,
                temp,
                top_p,
                min_p: 0.0,
            });
            assert_id_parity(&g, &[(x, f32_bytes(&xs)), (u, f32_bytes(&[uu]))], dst, 1);
        }
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn sample_f32_vocab_split_matches_cpu() {
    let n = 151_936usize;
    let xs: Vec<f32> = rand_f32(n, 121).iter().map(|v| v * 8.0).collect();
    for (top_k, temp, top_p, uu) in [
        (20u32, 0.7f32, 0.95f32, 0.03f32),
        (20, 0.7, 0.95, 0.51),
        (20, 0.7, 0.95, 0.97),
        (64, 1.0, 1.0, 0.74),
    ] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let u = g.input(TensorDesc::new(vec![1], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1], DType::F32));
        g.push(Op::Sample {
            x,
            u,
            dst,
            n: n as u32,
            top_k,
            temp,
            top_p,
            min_p: 0.0,
        });
        assert_id_parity(&g, &[(x, f32_bytes(&xs)), (u, f32_bytes(&[uu]))], dst, 1);
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn sample_f32_cuts_top_p_before_temperature() {
    let xs = [2.0f32, 0.0, 0.0];
    for uu in [0.5f32, 0.95, 0.98] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![3], DType::F32));
        let u = g.input(TensorDesc::new(vec![1], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1], DType::F32));
        g.push(Op::Sample {
            x,
            u,
            dst,
            n: 3,
            top_k: 3,
            temp: 0.6,
            top_p: 0.9,
            min_p: 0.0,
        });
        assert_id_parity(&g, &[(x, f32_bytes(&xs)), (u, f32_bytes(&[uu]))], dst, 1);
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn sample_f32_applies_min_p() {
    let xs = [5.0f32, 4.0, 2.0, -1.0];
    for &(min_p, uu) in &[(0.2f32, 0.5f32), (0.2, 0.99), (1.0, 0.99), (2.0, 0.99)] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![4], DType::F32));
        let u = g.input(TensorDesc::new(vec![1], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1], DType::F32));
        g.push(Op::Sample {
            x,
            u,
            dst,
            n: 4,
            top_k: 4,
            temp: 1.0,
            top_p: 1.0,
            min_p,
        });
        assert_id_parity(&g, &[(x, f32_bytes(&xs)), (u, f32_bytes(&[uu]))], dst, 1);
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn sample_f32_vocab_split_clamps_large_top_k() {
    let n = 151_936usize;
    let xs: Vec<f32> = rand_f32(n, 126).iter().map(|v| v * 8.0).collect();
    let sample = |top_k| {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let u = g.input(TensorDesc::new(vec![1], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1], DType::F32));
        g.push(Op::Sample {
            x,
            u,
            dst,
            n: n as u32,
            top_k,
            temp: 1.0,
            top_p: 1.0,
            min_p: 0.0,
        });
        (g, x, u, dst)
    };
    let (mtl_g, mtl_x, mtl_u, mtl_dst) = sample(100);
    let (cpu_g, cpu_x, cpu_u, cpu_dst) = sample(64);
    let mtl = run(
        &MetalBackend::new().expect("metal backend"),
        &mtl_g,
        &[(mtl_x, f32_bytes(&xs)), (mtl_u, f32_bytes(&[0.999]))],
        mtl_dst,
        1,
    );
    let cpu = run(
        &CpuBackend::new(),
        &cpu_g,
        &[(cpu_x, f32_bytes(&xs)), (cpu_u, f32_bytes(&[0.999]))],
        cpu_dst,
        1,
    );
    assert_eq!(
        mtl[0].to_bits(),
        cpu[0].to_bits(),
        "top_k=100 must match the effective top_k=64 CPU reference"
    );
}

// embed_gather_*: dst[r, :] = dequant(table[ids[r], :]) * scale, gathering the
// resident quantized token_embd row on-device (the SAME DEC16_* decode the
// linear kernels use) instead of a host dequant + upload. Covers both kernel
// families — the DEC16 quant macro (the K-quants, Q5_0, Q8_0, IQ4_XS) and the
// plain-widen f16/bf16 kernels — plus multi-row gather and a non-unit embed
// scale (Gemma's sqrt(n_embd)).
#[test]
#[ignore = "requires a Metal GPU"]
fn embed_gather_matches_cpu() {
    // Whole K-quant blocks, and wide enough that each lane of the kernel's block loop takes more
    // than one step: a wrong step or output offset would pass at one.
    let (vocab, ne) = (8usize, 1024usize);
    let ids: Vec<i32> = vec![5, 0, 7, 3]; // gather these rows (out of order, repeats none)
    let rows = ids.len();
    let check = |dt: DType, bytes: Vec<u8>, scale: f32, tol: f32, tag: &str| {
        let mut g = Graph::new();
        let id = g.input(TensorDesc::new(vec![rows], DType::I32));
        let table = g.weight(TensorDesc::new(vec![vocab, ne], dt));
        let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::EmbedGather {
            ids: id,
            table,
            dst,
            rows: rows as u32,
            ne: ne as u32,
            scale,
        });
        let bound = vec![(id, i32_bytes(&ids)), (table, bytes)];
        let cpu = run(&CpuBackend::new(), &g, &bound, dst, rows * ne);
        let mtl = run(
            &MetalBackend::new().expect("metal backend"),
            &g,
            &bound,
            dst,
            rows * ne,
        );
        assert_close(&cpu, &mtl, tol, &format!("embed_gather {tag}"));
    };
    let rf = rand_f32(vocab * ne, 31);
    // f16/bf16 are a lossless widen → bit-exact; the quant decodes match the
    // linear path's dequant to ULP (tol like the linear quant tests).
    check(DType::F16, f16_bytes(&rf), 1.0, 0.0, "f16");
    check(DType::Bf16, bf16_bytes(&rf), 22.627417, 0.0, "bf16 scaled");
    check(DType::Q8_0, quantize_q8_0(&rf), 1.0, 1e-3, "q8_0");
    check(DType::Q5_0, synth_q5_0(vocab * ne, 32), 1.0, 1e-3, "q5_0");
    check(
        DType::Q4K,
        synth_q4k(vocab * ne, 33),
        1.5,
        1e-3,
        "q4k scaled",
    );
    check(DType::Q6K, synth_q6k(vocab * ne, 34), 1.0, 1e-3, "q6k");
    for (dt, tag) in [
        (DType::Q2K, "q2k"),
        (DType::Q3K, "q3k"),
        (DType::Q5K, "q5k"),
    ] {
        check(dt, synth_weight(dt, vocab * ne, 36), 1.0, 1e-3, tag);
    }
    check(
        DType::Iq4Xs,
        synth_iq4xs(vocab * ne, 35),
        1.0,
        1e-3,
        "iq4xs",
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn embed_gather_grid_iquant_matches_cpu() {
    let (vocab, ne) = (8usize, 512usize);
    // Out-of-order ids, all inside the table: the CPU backend refuses an index past it, so the
    // Metal kernel's zero-fill for one is checked on its own at the end of each case.
    let ids: Vec<i32> = vec![6, 1, 3];
    let rows = ids.len();
    let cases = [
        (DType::Iq1S, "embed_gather_iq1s", 41u32),
        (DType::Iq1M, "embed_gather_iq1m", 42),
        (DType::Iq2Xxs, "embed_gather_iq2xxs", 43),
        (DType::Iq2Xs, "embed_gather_iq2xs", 44),
        (DType::Iq2S, "embed_gather_iq2s", 45),
        (DType::Iq3Xxs, "embed_gather_iq3xxs", 46),
        (DType::Iq3S, "embed_gather_iq3s", 47),
    ];
    for (dt, expect_kern, seed) in cases {
        let mut g = Graph::new();
        let id = g.input(TensorDesc::new(vec![rows], DType::I32));
        let table = g.weight(TensorDesc::new(vec![vocab, ne], dt));
        let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::EmbedGather {
            ids: id,
            table,
            dst,
            rows: rows as u32,
            ne: ne as u32,
            scale: 1.25,
        });
        let weight = synth_weight(dt, vocab * ne, seed);
        let bound = vec![(id, i32_bytes(&ids)), (table, weight.clone())];
        let cpu = run(&CpuBackend::new(), &g, &bound, dst, rows * ne);
        let be = MetalBackend::new().expect("metal backend");
        be.observe_dispatches(true);
        let mtl = run(&be, &g, &bound, dst, rows * ne);
        let names = be.dispatched_kernel_names();
        assert!(
            names.contains(&expect_kern),
            "{dt:?}: expected `{expect_kern}` to dispatch; saw {names:?}"
        );
        assert_close(&cpu, &mtl, 1e-4, &format!("embed_gather {dt:?}"));

        // An id past the table zeroes its row and leaves the in-range rows as they were.
        let oob_ids: Vec<i32> = vec![6, 1, 8, 3];
        let oob_rows = oob_ids.len();
        let mut g = Graph::new();
        let id = g.input(TensorDesc::new(vec![oob_rows], DType::I32));
        let table = g.weight(TensorDesc::new(vec![vocab, ne], dt));
        let dst = g.output(TensorDesc::new(vec![oob_rows, ne], DType::F32));
        g.push(Op::EmbedGather {
            ids: id,
            table,
            dst,
            rows: oob_rows as u32,
            ne: ne as u32,
            scale: 1.25,
        });
        let bound = vec![(id, i32_bytes(&oob_ids)), (table, weight)];
        let oob = run(&be, &g, &bound, dst, oob_rows * ne);
        assert!(
            oob[2 * ne..3 * ne].iter().all(|&v| v == 0.0),
            "{dt:?}: out-of-range id row is not zeroed"
        );
        for (oob_row, in_row) in [(0usize, 0usize), (1, 1), (3, 2)] {
            assert_eq!(
                &oob[oob_row * ne..(oob_row + 1) * ne],
                &mtl[in_row * ne..(in_row + 1) * ne],
                "{dt:?}: row {oob_row} differs from the in-range run"
            );
        }
    }
}

/// `Z` allowance matching `eb_sample_parity`'s: absolute `1e-4` or `1e-3` relative, since the
/// one-read kernel's chunked f32 sum and the host's serial f32 sum round differently at large
/// vocab.
fn assert_close_z(cpu: &[f32], mtl: &[f32], what: &str) {
    assert_eq!(cpu.len(), mtl.len(), "{what}: length");
    for (i, (&want, &got)) in cpu.iter().zip(mtl).enumerate() {
        let err = (got - want).abs();
        assert!(
            err < 1e-4 || err < 1e-3 * want.abs(),
            "{what} elem {i}: cpu={want} metal={got} err={err}"
        );
    }
}

// `Op::EbSample` on Metal dispatches `dg_eb_sample` on GPU (with host fallback only if the
// device cannot fit a 256-thread threadgroup of 32-lane simdgroups): argmax and sampled token ids
// match CPU bit-for-bit (including lowest-index tie-breaking), entropy matches within 1e-4, and
// the optional row `max` and `Z` statistics (`dst_max`/`dst_z`) match the CPU's: `max`
// bit-for-bit, `Z` within `assert_close_z`'s allowance (the one-read kernel sums `exp(z - max)`
// over 256 rescaled chunks where the host sums it serially in index order, so the two round
// differently). The graph runs once with both statistics declared and once with neither (the
// launch then writes scratch the caller never reads).
#[test]
#[ignore = "requires a Metal GPU"]
fn eb_sample_matches_cpu() {
    const TEST: &str = "eb_sample_matches_cpu";
    let (rows, n) = (3usize, 4099usize);
    let mut logits: Vec<f32> = rand_f32(rows * n, 11).iter().map(|v| v * 8.0).collect();
    // Row 1: tied maxima in three different chunks (17, 145, 273; `n = 4099` gives chunk size 17,
    // so chunks 1, 8 and 16) — lowest index must win in the combine over chunks. A tie inside one
    // chunk's per-simdgroup reduction is pinned by
    // `dg_eb_sample_holds_near_ties_and_chunk_boundaries` row 2.
    logits[n + 17] = 20.0;
    logits[n + 145] = 20.0;
    logits[n + 273] = 20.0;
    let draws_data = f32_bytes(&[0.125, 0.5, 0.875, 1.3]);
    let metal = MetalBackend::new().expect("metal backend");
    for stats in [true, false] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, n], DType::F32));
        let draws = g.input(TensorDesc::new(vec![rows + 1], DType::F32));
        let [argmax, entropy, sampled] =
            [(); 3].map(|()| g.output(TensorDesc::new(vec![rows], DType::F32)));
        let (max, z) = if stats {
            (
                Some(g.output(TensorDesc::new(vec![rows], DType::F32))),
                Some(g.output(TensorDesc::new(vec![rows], DType::F32))),
            )
        } else {
            (None, None)
        };
        g.push(Op::EbSample {
            x,
            draws,
            dst_argmax: argmax,
            dst_entropy: entropy,
            dst_sampled: sampled,
            dst_max: max,
            dst_z: z,
            rows: rows as u32,
            n: n as u32,
        });
        let bound = [(x, f32_bytes(&logits)), (draws, draws_data.clone())];
        let mut reads = vec![(argmax, rows), (entropy, rows), (sampled, rows)];
        reads.extend(max.map(|id| (id, rows)));
        reads.extend(z.map(|id| (id, rows)));
        let cpu = run_multi(&CpuBackend::new(), &g, &bound, &reads);
        metal.observe_dispatches(true);
        let mtl = run_multi(&metal, &g, &bound, &reads);
        // 256 threads per threadgroup: below that cap the executor takes its host fallback, which
        // matches the CPU too, so the run is reported rather than counted as kernel coverage.
        match metal.kernel_fits("dg_eb_sample", 256) {
            Ok(()) => metal.assert_kernel_dispatched("dg_eb_sample"),
            Err(why) => infr_testkit::not_exercised(TEST, &why),
        }
        let bits = |vals: &[f32]| -> Vec<u32> { vals.iter().map(|v| v.to_bits()).collect() };
        assert_eq!(bits(&mtl[0]), bits(&cpu[0]), "eb_sample argmax");
        assert_eq!(mtl[0][1].to_bits(), 17, "eb_sample lowest tied argmax");
        assert_close(&cpu[1], &mtl[1], 1e-4, "eb_sample entropy");
        assert_eq!(bits(&mtl[2]), bits(&cpu[2]), "eb_sample sampled");
        if stats {
            assert_eq!(bits(&mtl[3]), bits(&cpu[3]), "eb_sample row max");
            assert_close_z(&cpu[4], &mtl[4], "eb_sample Z");
        }
    }
}

// The one-read kernel's chunk order, lowest-index tie-break and drawn-chunk rescan, ported from
// the Vulkan `dg_eb_sample_holds_near_ties_and_chunk_boundaries` case: `vocab = 2048` is split
// into the kernel's 256 contiguous chunks of 8 logits. Tied maxima inside one chunk and across
// the chunk 0/1 seam keep the lowest index, and draws landing exactly on a chunk boundary pick
// the chunk's last element — both against the CPU's serial CDF walk, bit-exact on the ids.
#[test]
#[ignore = "requires a Metal GPU"]
fn dg_eb_sample_holds_near_ties_and_chunk_boundaries() {
    const TEST: &str = "dg_eb_sample_holds_near_ties_and_chunk_boundaries";
    let vocab = 2048usize;
    let chunk = vocab / 256;
    let mut logits = vec![-1000.0f32; 7 * vocab];
    // Row 0: equal maxima in two different chunks -> lowest index wins; u = 0.25 lands on 5.
    logits[5] = 5.0;
    logits[1500] = 5.0;
    // Row 1: a near tie across chunks (two ULPs below 5.0): argmax is 7, and u = 0.75 reaches 1500.
    logits[vocab + 7] = 5.0;
    logits[vocab + 1500] = 5.0 - f32::EPSILON * 8.0;
    // Row 2: tied maxima within one chunk (indices 10, 11) -> argmax 10, draw past the first hits 11.
    logits[2 * vocab + 10] = 5.0;
    logits[2 * vocab + 11] = 5.0;
    // Row 3: tied maxima straddling the chunk 0/1 seam (indices 7, 8) -> argmax 7; draw 0.75 -> 8.
    logits[3 * vocab + chunk - 1] = 5.0;
    logits[3 * vocab + chunk] = 5.0;
    // Rows 4-6: flat rows with draws exactly on chunk boundaries (landing on the last element of
    // the chunk before the boundary).
    for r in 4..7 {
        for v in 0..vocab {
            logits[r * vocab + v] = 0.25;
        }
    }
    let u = vec![
        0.25,                                // row 0 -> 5
        0.75,                                // row 1 -> 1500
        0.6,                                 // row 2 -> 11
        0.75,                                // row 3 -> 8
        (3 * chunk) as f32 / vocab as f32,   // row 4: target 24 -> index 23
        (100 * chunk) as f32 / vocab as f32, // row 5: target 800 -> index 799
        (7 * chunk) as f32 / vocab as f32,   // row 6: target 56 -> index 55 (chunk 6 last)
    ];
    let want_sampled = [5u32, 1500, 11, 8, 23, 799, 55];
    let rows = u.len();
    let mut draws = u;
    draws.push(1.0f32);
    let f32d = |n| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, vocab], DType::F32));
    let draws_id = g.input(f32d(rows + 1));
    let [argmax, entropy, sampled, max, z] = [(); 5].map(|()| g.output(f32d(rows)));
    g.push(Op::EbSample {
        x,
        draws: draws_id,
        dst_argmax: argmax,
        dst_entropy: entropy,
        dst_sampled: sampled,
        dst_max: Some(max),
        dst_z: Some(z),
        rows: rows as u32,
        n: vocab as u32,
    });
    let bound = [(x, f32_bytes(&logits)), (draws_id, f32_bytes(&draws))];
    let reads = [
        (argmax, rows),
        (entropy, rows),
        (sampled, rows),
        (max, rows),
        (z, rows),
    ];
    let cpu = run_multi(&CpuBackend::new(), &g, &bound, &reads);
    let metal = MetalBackend::new().expect("metal backend");
    metal.observe_dispatches(true);
    let mtl = run_multi(&metal, &g, &bound, &reads);
    match metal.kernel_fits("dg_eb_sample", 256) {
        Ok(()) => metal.assert_kernel_dispatched("dg_eb_sample"),
        Err(why) => infr_testkit::not_exercised(TEST, &why),
    }
    let bits = |vals: &[f32]| -> Vec<u32> { vals.iter().map(|v| v.to_bits()).collect() };
    assert_eq!(bits(&mtl[0]), bits(&cpu[0]), "near-tie argmax");
    assert_eq!(
        bits(&mtl[0]),
        vec![5u32, 7, 10, 7, 0, 0, 0],
        "near-tie lowest-index argmax"
    );
    assert_eq!(bits(&mtl[2]), bits(&cpu[2]), "near-tie sampled vs CPU");
    assert_eq!(
        bits(&mtl[2]),
        want_sampled.to_vec(),
        "near-tie and chunk-boundary sampled ids"
    );
    assert_close(&cpu[1], &mtl[1], 1e-4, "near-tie entropy");
    assert_eq!(bits(&mtl[3]), bits(&cpu[3]), "near-tie row max");
    assert_close_z(&cpu[4], &mtl[4], "near-tie Z");
}

/// Multi-row `Op::Argmax` (`rows > 1`, MTP verify accept) matches CPU on both the single-stage
/// (`n <= 8192`) and two-stage (`n > 8192`) paths, including ties and `-inf` rows.
#[test]
#[ignore = "requires a Metal GPU"]
fn argmax_multirow_matches_cpu() {
    let cpu_be = CpuBackend::new();
    let mtl_be = MetalBackend::new().expect("metal backend");
    for (rows, n, seed, expect_kern) in [
        (5usize, 4099usize, 21u64, "argmax_f32"),
        (4, 151_936, 22, "argmax_f32_stage2"),
    ] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, n], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows], DType::F32));
        g.push(Op::Argmax {
            x,
            dst,
            n: n as u32,
            rows: rows as u32,
        });
        let mut xs: Vec<f32> = rand_f32(rows * n, seed)
            .into_iter()
            .map(|v| v * 8.0)
            .collect();
        // Row 0: tie broken to lowest index across lanes/groups.
        xs[19] = 50.0;
        xs[n - 13] = 50.0;
        // Row 1: unique peak near the end.
        xs[n + (n - 3)] = 100.0;
        // Row 2: all -inf except one negative finite value.
        for v in &mut xs[2 * n..3 * n] {
            *v = f32::NEG_INFINITY;
        }
        xs[2 * n + 777] = -1e30;

        let bound = vec![(x, f32_bytes(&xs))];
        let cpu = run(&cpu_be, &g, &bound, dst, rows);
        mtl_be.observe_dispatches(true);
        let mtl = run(&mtl_be, &g, &bound, dst, rows);
        let names = mtl_be.dispatched_kernel_names();
        assert!(
            names.contains(&expect_kern),
            "rows={rows} n={n}: expected `{expect_kern}` to dispatch; saw {names:?}"
        );
        for r in 0..rows {
            assert_eq!(
                cpu[r].to_bits(),
                mtl[r].to_bits(),
                "multirow argmax n={n} row={r}: cpu={} metal={}",
                cpu[r].to_bits(),
                mtl[r].to_bits()
            );
        }
    }
}

/// Fused `Op::ArgmaxProb` (MTP draft-loop accept) matches CPU for both `dst_id` (bit-exact,
/// lowest tied index) and `dst_prob` (softmax top-1 probability within `1e-5`) on both single-stage
/// (`n <= 8192`) and two-stage (`n > 8192`) vocab widths.
#[test]
#[ignore = "requires a Metal GPU"]
fn argmax_prob_matches_cpu() {
    let cpu_be = CpuBackend::new();
    let mtl_be = MetalBackend::new().expect("metal backend");
    for (n, seed, peak, expect_kern) in [
        (127usize, 31u64, 42usize, "argmax_prob_f32"),
        (4099, 32, 3001, "argmax_prob_f32"),
        (151_936, 33, 90_210, "argmax_prob_f32_stage2"),
    ] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let dst_id = g.output(TensorDesc::new(vec![1], DType::F32));
        let dst_prob = g.output(TensorDesc::new(vec![1], DType::F32));
        g.push(Op::ArgmaxProb {
            x,
            dst_id,
            dst_prob,
            n: n as u32,
        });
        let mut xs: Vec<f32> = rand_f32(n, seed).into_iter().map(|v| v * 4.0).collect();
        xs[peak] = 12.0;
        let bound = vec![(x, f32_bytes(&xs))];
        let reads = [(dst_id, 1), (dst_prob, 1)];
        let cpu = run_multi(&cpu_be, &g, &bound, &reads);
        mtl_be.observe_dispatches(true);
        let mtl = run_multi(&mtl_be, &g, &bound, &reads);
        let names = mtl_be.dispatched_kernel_names();
        assert!(
            names.contains(&expect_kern),
            "n={n}: expected `{expect_kern}` to dispatch; saw {names:?}"
        );
        assert_eq!(
            cpu[0][0].to_bits(),
            mtl[0][0].to_bits(),
            "argmax_prob n={n} id: cpu={} metal={}",
            cpu[0][0].to_bits(),
            mtl[0][0].to_bits()
        );
        assert_eq!(mtl[0][0].to_bits() as usize, peak);
        assert_close(&cpu[1], &mtl[1], 1e-5, &format!("argmax_prob n={n} prob"));
    }

    // Tied top-1 logits: lowest index wins and probability reflects both tied maxima.
    let n = 16_384usize;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![n], DType::F32));
    let dst_id = g.output(TensorDesc::new(vec![1], DType::F32));
    let dst_prob = g.output(TensorDesc::new(vec![1], DType::F32));
    g.push(Op::ArgmaxProb {
        x,
        dst_id,
        dst_prob,
        n: n as u32,
    });
    let mut xs = vec![-100.0f32; n];
    xs[13] = 5.0;
    xs[10_000] = 5.0;
    let bound = vec![(x, f32_bytes(&xs))];
    let reads = [(dst_id, 1), (dst_prob, 1)];
    let cpu = run_multi(&cpu_be, &g, &bound, &reads);
    let mtl = run_multi(&mtl_be, &g, &bound, &reads);
    assert_eq!(mtl[0][0].to_bits(), 13);
    assert_eq!(cpu[0][0].to_bits(), 13);
    assert_close(&cpu[1], &mtl[1], 1e-5, "argmax_prob tied prob");
}
