//! Numeric-parity tests: run the SAME graph op on `infr-cpu` (the trusted reference interpreter)
//! and on `infr-metal`, assert the outputs match. This is the contract a backend must satisfy.
//!
//! macOS-only (the backend is), and each test is `#[ignore]`d — it needs a real Metal device, like
//! the Vulkan GPU tests. Run them with `cargo test -p infr-metal -- --include-ignored`.
#![cfg(target_os = "macos")]

use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::config::Config;
use infr_core::graph::{AttnMask, Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_cpu::CpuBackend;
use infr_metal::MetalBackend;
use infr_testkit::lcg_bytes;
use std::sync::Arc;

mod attention;
mod attention_c256;
mod attention_decode_split;
mod attention_gqa;
mod attention_kv;
mod compress_pool;
mod decode_tape;
mod decode_tape_dyn;
mod elementwise;
mod embed_transpose;
mod empty_tensors;
mod gated;
mod hyper_connect;
mod indexer;
mod linear;
mod linear_iquant;
mod mla;
mod moe;
mod norm_rope;
mod quant_synth;
mod recurrent;
mod resident_decode;
mod smm;
mod split_k;
mod swa_ring;

// ---- deterministic test data (`rngr::Lcg64`) ----
fn rand_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = rngr::Lcg64::new(seed);
    (0..n)
        .map(|_| ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
        .collect()
}
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}
fn i32_bytes(v: &[i32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

/// Bind raw byte buffers to graph handles, run one graph on `be`, and read back `out` as f32.
fn run(
    be: &dyn Backend,
    g: &Graph,
    bound: &[(TensorId, Vec<u8>)],
    out: TensorId,
    out_n: usize,
) -> Vec<f32> {
    let mut bufs: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for (id, bytes) in bound {
        let b = be
            .alloc(bytes.len().max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        bufs.push((*id, b));
    }
    let ob = be.alloc(out_n * 4, BufferUsage::Activations).unwrap();
    bufs.push((out, ob));

    let mut binds = Bindings::new();
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    let plan = be.compile(g).unwrap();
    be.execute(plan.as_ref(), &binds).unwrap();
    be.sync().unwrap();

    let ob = &bufs.iter().find(|(i, _)| *i == out).unwrap().1;
    let mut bytes = vec![0u8; out_n * 4];
    be.download(ob.as_ref(), &mut bytes).unwrap();
    bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
}

/// Run one graph on `be`, then download raw bytes of the bound tensor `readback` (used for
/// stateful ops like WriteKv that mutate a bound buffer instead of producing an Output).
fn run_readback(
    be: &dyn Backend,
    g: &Graph,
    bound: &[(TensorId, Vec<u8>)],
    readback: TensorId,
    byte_len: usize,
) -> Vec<u8> {
    let mut bufs: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for (id, bytes) in bound {
        let b = be
            .alloc(bytes.len().max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        bufs.push((*id, b));
    }
    let mut binds = Bindings::new();
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    let plan = be.compile(g).unwrap();
    be.execute(plan.as_ref(), &binds).unwrap();
    be.sync().unwrap();
    let rb = &bufs.iter().find(|(i, _)| *i == readback).unwrap().1;
    let mut bytes = vec![0u8; byte_len];
    be.download(rb.as_ref(), &mut bytes).unwrap();
    bytes
}

/// Run one graph on `be` and read back several tensors as f32 (Outputs, or mutated f32 Inputs like
/// recurrent state). Any `read` id not present in `bound` is allocated zeroed and bound.
fn run_multi(
    be: &dyn Backend,
    g: &Graph,
    bound: &[(TensorId, Vec<u8>)],
    reads: &[(TensorId, usize)],
) -> Vec<Vec<f32>> {
    let mut bufs: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for (id, bytes) in bound {
        let b = be
            .alloc(bytes.len().max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        bufs.push((*id, b));
    }
    for (id, n) in reads {
        if !bound.iter().any(|(bid, _)| bid == id) {
            let b = be.alloc(n * 4, BufferUsage::Activations).unwrap();
            bufs.push((*id, b));
        }
    }
    let mut binds = Bindings::new();
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    let plan = be.compile(g).unwrap();
    be.execute(plan.as_ref(), &binds).unwrap();
    be.sync().unwrap();
    reads
        .iter()
        .map(|(id, n)| {
            let b = &bufs.iter().find(|(i, _)| i == id).unwrap().1;
            let mut bytes = vec![0u8; n * 4];
            be.download(b.as_ref(), &mut bytes).unwrap();
            bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
        })
        .collect()
}

/// Run `g`, whose output `out` holds one f32 per element, and assert that `be` refuses it with
/// an error containing `want`.
fn refused(be: &dyn Backend, g: &Graph, bound: &[(TensorId, Vec<u8>)], out: TensorId, want: &str) {
    let mut bufs: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for (id, bytes) in bound {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        bufs.push((*id, b));
    }
    let ob = be
        .alloc(g.desc(out).numel() * 4, BufferUsage::Activations)
        .unwrap();
    bufs.push((out, ob));
    let mut binds = Bindings::new();
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    let plan = be.compile(g).unwrap();
    let err = be
        .execute(plan.as_ref(), &binds)
        .expect_err("the graph must be refused")
        .to_string();
    assert!(err.contains(want), "{err}");
}

fn assert_close(cpu: &[f32], mtl: &[f32], tol: f32, what: &str) {
    assert_eq!(cpu.len(), mtl.len(), "{what}: length");
    for (i, (c, m)) in cpu.iter().zip(mtl.iter()).enumerate() {
        let err = (c - m).abs() / c.abs().max(1.0);
        assert!(
            err <= tol,
            "{what} elem {i}: cpu={c} metal={m} err={err} > {tol}"
        );
    }
}

/// Run on both backends and assert close.
fn assert_parity(g: &Graph, bound: &[(TensorId, Vec<u8>)], out: TensorId, out_n: usize, tol: f32) {
    assert_parity_against(&CpuBackend::new(), g, bound, out, out_n, tol);
}

/// [`assert_parity`] against a given CPU backend: `CpuBackend::reference()` where the production
/// CPU quantizes activations to int8 and the Metal path under test does not.
fn assert_parity_against(
    cpu_be: &CpuBackend,
    g: &Graph,
    bound: &[(TensorId, Vec<u8>)],
    out: TensorId,
    out_n: usize,
    tol: f32,
) {
    let cpu = run(cpu_be, g, bound, out, out_n);
    let mtl = run(
        &MetalBackend::new().expect("metal backend"),
        g,
        bound,
        out,
        out_n,
    );
    assert_eq!(cpu.len(), mtl.len());
    for (i, (c, m)) in cpu.iter().zip(mtl.iter()).enumerate() {
        let err = (c - m).abs() / c.abs().max(1.0);
        assert!(
            err <= tol,
            "elem {i}: cpu={c} metal={m} rel_err={err} > tol={tol}"
        );
    }
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect()
}

// bf16 store: the top 16 bits of the f32 (truncation) — the CPU and Metal
// dequant both widen this same u16 back with a lossless << 16, so a bf16 embed
// row round-trips bit-exactly.
fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}
