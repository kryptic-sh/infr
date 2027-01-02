//! `Backend::build_sc_embt` on the card against the CPU backend's host transpose.

use super::*;
use infr_core::tensor::EMBED_GATHER_DTYPES;
use infr_testkit::synth_weight;

/// Transpose the `[vocab, ne]` table `bytes` on `be` and return the `[ne, vocab]` f16 bits.
fn transpose(be: &dyn Backend, dt: DType, bytes: &[u8], ne: usize, vocab: usize) -> Vec<u16> {
    let table = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
    be.upload(table.as_ref(), bytes).unwrap();
    let dst = be.alloc(ne * vocab * 2, BufferUsage::Weights).unwrap();
    be.build_sc_embt(table.as_ref(), dt, dst.as_ref(), ne, vocab)
        .unwrap();
    let mut out = vec![0u8; ne * vocab * 2];
    be.download(dst.as_ref(), &mut out).unwrap();
    out.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

/// `F16`, `BF16` and `F32` tables hold the values to convert, and the conversion to half rounds to
/// nearest even on both sides, so the card's table is the host's bit for bit.
#[test]
#[ignore = "requires a Metal GPU"]
fn embed_transpose_of_a_float_table_matches_the_host_bit_for_bit() {
    // A prime vocabulary, and an odd number of 32-element blocks a row.
    let (vocab, ne) = (1031usize, 96usize);
    // Kept out of the half subnormals, which the exactness claimed here does not rest on.
    let values: Vec<f32> = rand_f32(vocab * ne, 51)
        .into_iter()
        .map(|v| if v.abs() < 2f32.powi(-13) { 0.5 } else { v })
        .collect();
    // Exact midpoints between two halves (even and odd below) among plain values: a truncating
    // cast differs on them.
    let midpoints: Vec<f32> = values
        .iter()
        .enumerate()
        .map(|(i, &v)| match i % 3 {
            0 => 1.0 + 2f32.powi(-11) + 2f32.powi(-10) * (i % 4) as f32,
            1 => -(2.0 + 2f32.powi(-10) + 2f32.powi(-9) * (i % 5) as f32),
            _ => v,
        })
        .collect();
    let mtl = MetalBackend::new().expect("metal backend");
    mtl.observe_dispatches(true);
    for (dt, bytes, kern) in [
        (DType::F16, f16_bytes(&values), "embed_transpose_f16"),
        (DType::Bf16, bf16_bytes(&values), "embed_transpose_bf16"),
        (DType::F32, f32_bytes(&midpoints), "embed_transpose_f32"),
    ] {
        assert!(mtl.embed_transpose(dt, ne, vocab), "{dt:?}");
        let got = transpose(&mtl, dt, &bytes, ne, vocab);
        let want = transpose(&CpuBackend::new(), dt, &bytes, ne, vocab);
        assert_eq!(got, want, "{dt:?}");
        assert!(mtl.dispatched_kernel_names().contains(&kern), "{dt:?}");
    }
}

/// Half the spacing of the f16 grid at `x`: how far rounding to nearest can move it.
fn f16_half_step(x: f32) -> f32 {
    let exponent = ((x.abs().to_bits() >> 23) as i32 - 127).clamp(-14, 15);
    2f32.powi(exponent - 11)
}

/// A quantized table is decoded in f32 before it is rounded. Each entry must lie within the f16
/// rounding of the host's f32 decode, plus the decode's own slack: Metal may round an f32
/// operation either way (MSL "Rounding Mode"), so sixteen units in the last place of the table's
/// largest value.
#[test]
#[ignore = "requires a Metal GPU"]
fn embed_transpose_of_a_quantized_table_is_the_host_decode_rounded_to_f16() {
    // Whole blocks of every format (256 elements at most), a prime vocabulary.
    let (vocab, ne) = (131usize, 512usize);
    let mtl = MetalBackend::new().expect("metal backend");
    mtl.observe_dispatches(true);
    let quants = EMBED_GATHER_DTYPES
        .iter()
        .filter(|dt| !matches!(dt, DType::F16 | DType::Bf16));
    for (seed, &dt) in (60u32..).zip(quants) {
        let bytes = synth_weight(dt, vocab * ne, seed);
        // The host's f32 decode: every row gathered on the CPU.
        let mut g = Graph::new();
        let ids = g.input(TensorDesc::new(vec![vocab], DType::I32));
        let table = g.weight(TensorDesc::new(vec![vocab, ne], dt));
        let dst = g.output(TensorDesc::new(vec![vocab, ne], DType::F32));
        g.push(Op::EmbedGather {
            ids,
            table,
            dst,
            rows: vocab as u32,
            ne: ne as u32,
            scale: 1.0,
        });
        let all: Vec<i32> = (0..vocab as i32).collect();
        let bound = [(ids, i32_bytes(&all)), (table, bytes.clone())];
        let host = run(&CpuBackend::new(), &g, &bound, dst, vocab * ne);

        assert!(mtl.embed_transpose(dt, ne, vocab), "{dt:?}");
        let got = transpose(&mtl, dt, &bytes, ne, vocab);
        let largest = host.iter().fold(0f32, |m, x| m.max(x.abs()));
        let slack = 16.0 * f32::EPSILON * largest;
        for e in 0..ne {
            for v in 0..vocab {
                let want = host[v * ne + e];
                let have = half::f16::from_bits(got[e * vocab + v]).to_f32();
                let bound = f16_half_step(want) + slack;
                assert!(
                    (have - want).abs() <= bound,
                    "{dt:?} dst[{e}, {v}]: card {have} against host {want}, bound {bound}"
                );
            }
        }
        let kern = format!("embed_transpose_{}", format!("{dt:?}").to_lowercase());
        let names = mtl.dispatched_kernel_names();
        assert!(
            names.contains(&kern.as_str()),
            "{dt:?}: expected `{kern}` to dispatch; saw {names:?}"
        );
    }
}

/// A table the kernel cannot take is answered `false`, which keeps the host session start, and
/// the build refuses it rather than writing part of a weight.
#[test]
#[ignore = "requires a Metal GPU"]
fn embed_transpose_refuses_what_it_cannot_write() {
    let mtl = MetalBackend::new().expect("metal backend");
    assert!(!mtl.embed_transpose(DType::I32, 64, 8));
    assert!(!mtl.embed_transpose(DType::F16, 48, 8));
    assert!(!mtl.embed_transpose(DType::F16, 64, 1 << 30));
    let table = mtl.alloc(64 * 8 * 2, BufferUsage::Weights).unwrap();
    // One row short of `[64, 8]`.
    let short = mtl.alloc(64 * 7 * 2, BufferUsage::Weights).unwrap();
    let err = mtl
        .build_sc_embt(table.as_ref(), DType::F16, short.as_ref(), 64, 8)
        .expect_err("a short destination must be refused")
        .to_string();
    assert!(err.contains("dst holds"), "{err}");
}
