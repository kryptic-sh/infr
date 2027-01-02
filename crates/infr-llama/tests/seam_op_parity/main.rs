//! Per-op parity probe: run a one-op agnostic Graph on the CPU reference backend and on Vulkan,
//! compare outputs. Isolates which qwen35-specific op diverges on the Vulkan seam (the whole-model
//! seam garbles; this pinpoints the culprit). Run with:
//!   cargo test -p infr-llama --release --test seam_op_parity -- --include-ignored --nocapture
use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::graph::{Activation, AttnMask, CompSegment, Graph, MoeGating, Op, check_attention};
use infr_core::tensor::TensorDesc;
use infr_core::{DType, TensorId};
use infr_testkit::{nan_max, nan_max64};

fn f32d(n: usize) -> TensorDesc {
    TensorDesc::new(vec![n], DType::F32)
}

/// Run `build` (returns the graph + the ordered (handle, data) inputs + the output handle+len) on
/// `be`, returning the downloaded output.
fn run(
    be: &dyn Backend,
    g: &Graph,
    inputs: &[(TensorId, &[f32])],
    weights: &[(TensorId, &[f32])],
    out: TensorId,
    out_len: usize,
) -> Vec<f32> {
    run_and_read(be, g, inputs, weights, out, out_len, &[]).0
}

/// [`run`], also downloading the inputs named in `read` after the execute — the recurrent ops'
/// state, which they rewrite in place.
fn run_and_read(
    be: &dyn Backend,
    g: &Graph,
    inputs: &[(TensorId, &[f32])],
    weights: &[(TensorId, &[f32])],
    out: TensorId,
    out_len: usize,
    read: &[TensorId],
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let plan = be.compile(g).expect("compile");
    // Alloc + upload all inputs/weights first (owned), then bind from the Vec so the bound refs
    // outlive `execute`.
    let mut keep: Vec<(TensorId, Box<dyn infr_core::backend::Buffer>)> = Vec::new();
    for (id, data) in inputs {
        let buf = be
            .alloc(data.len() * 4, BufferUsage::Activations)
            .expect("alloc in");
        be.upload(buf.as_ref(), bytemuck::cast_slice(data)).unwrap();
        keep.push((*id, buf));
    }
    for (id, data) in weights {
        let buf = be
            .alloc(data.len() * 4, BufferUsage::Weights)
            .expect("alloc w");
        be.upload(buf.as_ref(), bytemuck::cast_slice(data)).unwrap();
        keep.push((*id, buf));
    }
    let obuf = be
        .alloc(out_len * 4, BufferUsage::Readback)
        .expect("alloc out");
    let mut b = Bindings::new();
    for (id, buf) in &keep {
        b.bind(*id, buf.as_ref());
    }
    b.bind(out, obuf.as_ref());
    be.execute(plan.as_ref(), &b).expect("execute");
    let mut o = vec![0f32; out_len];
    be.download(obuf.as_ref(), bytemuck::cast_slice_mut(&mut o))
        .unwrap();
    let read = read
        .iter()
        .map(|id| {
            let (_, buf) = keep.iter().find(|(k, _)| k == id).expect("read an input");
            let mut v = vec![0f32; buf.len_bytes() / 4];
            be.download(buf.as_ref(), bytemuck::cast_slice_mut(&mut v))
                .unwrap();
            v
        })
        .collect();
    (o, read)
}

#[cfg(vulkan_backend)]
fn gpu() -> Option<infr_vulkan::VulkanBackend> {
    infr_testkit::gpu_or_skip(infr_vulkan::VulkanBackend::new())
}

#[cfg(not(vulkan_backend))]
fn gpu() -> Option<infr_cpu::CpuBackend> {
    None
}

/// Max |a - b|, NaN if any difference is NaN.
fn maxerr(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, nan_max)
}

/// The comparison helpers must fail a NaN output, not score it as exact.
#[test]
fn maxerr_helpers_propagate_nan() {
    assert!(maxerr(&[1.0, 2.0], &[f32::NAN, f32::NAN]).is_nan());
    assert!(maxerr(&[1.0, 2.0], &[f32::NAN, 2.0]).is_nan());
    assert!(maxerr64(&[f32::NAN, 2.0], &[1.0, 2.0]).is_nan());
    assert!(maxdiff64(&[1.0, 2.0], &[1.0, f64::NAN]).is_nan());
    assert!(nan_max64(nan_max64(0.0, f64::NAN), 1.0).is_nan());
    assert_eq!(maxerr(&[1.0, 2.0], &[1.5, 2.0]), 0.5);
}

fn synth(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
        .collect()
}

/// Hand-written reference for one `Op::LightningIndexer` dispatch, derived from the FORMULA in
/// `docs/models/deepseek.md` § "The lightning indexer" (equivalently llama.cpp `deepseek32.cpp`'s
/// non-fused `// lightning indexer` block) — deliberately NOT transcribed from the CPU interpreter
/// arm, which is the thing under test:
///
/// ```text
/// score[t, j] = Σ_h (w[t, h] * scale) * ReLU( q[t, h] · k[j] )   for j <= pos + t
/// dst[t, :]   = the top_k key positions by (score DESC, index ASC)
/// ```
///
/// Two things it does differently from every backend on purpose. It accumulates in **f64**, so it
/// is an accuracy oracle and not a re-run of the same f32 rounding (which is why
/// `assert_scores_separated` exists: the two precisions may only be asked to agree about scores
/// that are either exactly equal or comfortably apart); and it takes `keys[j]` as the key for
/// position `j` from a list the caller builds, never touching the cache layout the backends read.
/// The ordering is expressed as a STABLE sort over the ascending index list, which is what makes
/// "ties break toward the lower index" fall out of the spec rather than out of a hand-written
/// comparison.
///
/// Returns the selected indices AND the f64 scores, so callers can check their case is well posed
/// (see `assert_scores_separated`).
#[expect(
    clippy::too_many_arguments,
    reason = "a host reference takes the op's inputs and shape one by one"
)]
fn lightning_indexer_ref(
    q: &[f32],
    keys: &[Vec<f32>],
    w: &[f32],
    rows: usize,
    n_head: usize,
    head_dim: usize,
    kv_len: usize,
    top_k: usize,
    scale: f32,
    pos: usize,
    block_ratio: usize,
) -> (Vec<u32>, Vec<Vec<f64>>) {
    let mut idx_out = Vec::with_capacity(rows * top_k);
    let mut score_out = Vec::with_capacity(rows);
    for t in 0..rows {
        // Causal: a key is eligible once the query has completed its block of `block_ratio`
        // positions (with one position per key: not past the query's own); the cache only holds
        // `kv_len` keys.
        let hi = ((pos + t + 1) / block_ratio).min(kv_len);
        let mut sc = vec![0f64; kv_len];
        for (j, s) in sc.iter_mut().enumerate().take(hi) {
            let mut acc = 0f64;
            for h in 0..n_head {
                let qo = (t * n_head + h) * head_dim;
                let dot: f64 = (0..head_dim)
                    .map(|i| q[qo + i] as f64 * keys[j][i] as f64)
                    .sum();
                // ReLU INSIDE the head-weighted sum, and `scale` on the WEIGHT.
                acc += (w[t * n_head + h] as f64 * scale as f64) * dot.max(0.0);
            }
            *s = acc;
        }
        let mut order: Vec<usize> = (0..kv_len).collect();
        order.sort_by(|&a, &b| {
            let (ea, eb) = (a < hi, b < hi);
            // Eligible (true) before ineligible, then score descending among the eligible. The
            // sort is STABLE and `order` starts ascending, so every tie — and the whole
            // ineligible tail — keeps ascending index order, which IS the op's tie-break.
            eb.cmp(&ea).then_with(|| {
                if ea {
                    sc[b].partial_cmp(&sc[a]).expect("scores are never NaN")
                } else {
                    std::cmp::Ordering::Equal
                }
            })
        });
        idx_out.extend(order[..top_k].iter().map(|&j| j as u32));
        score_out.push(sc);
    }
    (idx_out, score_out)
}

/// A top-k over f32 scores only has ONE right answer when the eligible scores are either exactly
/// equal (a deliberate tie, which every precision reproduces) or far enough apart that f32 and the
/// f64 reference cannot disagree about their order. Assert that here rather than discover it as a
/// flake: `hi` is the case's causal bound for this row.
fn assert_scores_separated(sc: &[f64], hi: usize, what: &str) {
    for a in 0..hi {
        for b in (a + 1)..hi {
            let (x, y) = (sc[a], sc[b]);
            if x == y {
                continue; // an exact tie: decided by index at every precision
            }
            let rel = (x - y).abs() / x.abs().max(y.abs()).max(1e-12);
            assert!(
                rel > 1e-4,
                "{what}: keys {a}/{b} score {x} vs {y} (rel {rel:e}) — too close for f32 and the \
                 f64 reference to be guaranteed to agree on the order; the case is not well posed"
            );
        }
    }
}

/// Test data for `lightning_indexer_parity`. Values are 1/16ths so the f16 KV cache round-trip is
/// EXACT — the tolerance then measures the kernel, not the cast — and keys 2 and 5 are deliberately
/// IDENTICAL, so their scores tie exactly at every precision and the selection has to fall through
/// to the index tie-break.
fn lidx_key_at(j: usize, head_dim: usize) -> Vec<f32> {
    let src = if j == 5 { 2 } else { j }; // exact-tie pair
    (0..head_dim)
        .map(|d| (((src * 11 + d * 5) % 17) as f32 - 8.0) / 16.0)
        .collect()
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect()
}

/// Upload each binding's bytes with its usage, execute `g` and download `n` f32 from `out`.
fn exec_bytes(
    be: &dyn Backend,
    g: &Graph,
    binds: &[(TensorId, Vec<u8>, BufferUsage)],
    out: TensorId,
    n: usize,
) -> Vec<f32> {
    let plan = be.compile(g).expect("compile");
    let keep: Vec<_> = binds
        .iter()
        .map(|(id, bytes, usage)| {
            let b = be.alloc(bytes.len(), *usage).expect("alloc");
            be.upload(b.as_ref(), bytes).unwrap();
            (*id, b)
        })
        .collect();
    let ob = be.alloc(n * 4, BufferUsage::Readback).unwrap();
    let mut b = Bindings::new();
    for (id, buf) in &keep {
        b.bind(*id, buf.as_ref());
    }
    b.bind(out, ob.as_ref());
    be.execute(plan.as_ref(), &b).expect("execute");
    let mut o = vec![0f32; n];
    be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
        .unwrap();
    o
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Execute `g` with every declared input and weight bound to a zeroed buffer of its own size, and
/// return the refusal: the CPU backend refuses by panicking (its message is the error), every GPU
/// backend by returning `Err`. `Ok(())` when the op ran.
fn exec_zeroed(be: &dyn Backend, g: &Graph, out: TensorId) -> Result<(), String> {
    let run = || -> Result<(), String> {
        let plan = be.compile(g).map_err(|e| e.to_string())?;
        let bytes = |id: TensorId| {
            let d = g.desc(id);
            d.dtype.dense_bytes(d.numel()).unwrap().max(4)
        };
        let bufs: Vec<_> = g
            .inputs
            .iter()
            .chain(&g.weights)
            .chain([&out])
            .map(|&id| {
                let usage = if id == out {
                    BufferUsage::Readback
                } else {
                    BufferUsage::Activations
                };
                let b = be.alloc(bytes(id), usage).unwrap();
                be.upload(b.as_ref(), &vec![0u8; bytes(id)]).unwrap();
                (id, b)
            })
            .collect();
        let mut b = Bindings::new();
        for (id, buf) in &bufs {
            b.bind(*id, buf.as_ref());
        }
        be.execute(plan.as_ref(), &b).map_err(|e| e.to_string())
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(r) => r,
        Err(p) => Err(p
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()),
    }
}

/// [`maxerr`] against an f64 reference, with the same NaN propagation.
fn maxerr64(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "reference/backend length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - y).abs())
        .fold(0.0, nan_max64)
}

fn maxdiff64(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, nan_max64)
}

/// Hand-written f64 reference for one clamped gated-FFN element, written from the DEFINITION in
/// `llm_graph_context::build_ffn` / `build_moe_ffn` (llama.cpp `src/llama-graph.cpp`, the
/// `LLM_FFN_SILU` arms' `arch == LLM_ARCH_DEEPSEEK4` branch), NOT transcribed from infr's CPU arm:
///
/// ```text
/// up   = ggml_clamp(up,   -limit, +limit);          // symmetric
/// gate = ggml_clamp(gate, -INFINITY, limit);        // one-sided, UPPER bound only
/// out  = silu(gate) * up;                            // clamp is BEFORE the activation
/// ```
///
/// Every other arch llama.cpp clamps runs `silu` first and clamps the RESULT; V4 does not.
fn swiglu_clamp_ref(gate: f64, up: f64, limit: Option<f64>) -> f64 {
    let silu = |z: f64| z / (1.0 + (-z).exp());
    match limit {
        None => silu(gate) * up,
        Some(l) => {
            let u = up.clamp(-l, l);
            let g = gate.min(l); // ggml_clamp(gate, -INFINITY, limit)
            silu(g) * u
        }
    }
}

/// Hand-written f64 reference for post-activation clamped SwiGLU (`step35`'s `LLM_FFN_SILU`
/// clamp): `min(silu(gate), limit) * clamp(up, -limit, limit)`.
fn swiglu_clamp_post_ref(gate: f64, up: f64, limit: Option<f64>) -> f64 {
    let silu = |z: f64| z / (1.0 + (-z).exp());
    match limit {
        None => silu(gate) * up,
        Some(l) => silu(gate).min(l) * up.clamp(-l, l),
    }
}

mod attention;
#[cfg(vulkan_backend)]
mod attention_canvas;
mod compress_pool;
mod eb_sample;
mod elementwise;
mod exp_sparse_sc;
mod hadamard;
mod hyper_connect;
mod index_pool;
mod indexer;
mod linear;
mod mla;
mod moe;
mod moe_large_acts;
#[cfg(vulkan_backend)]
mod moe_swiglu_oai;
mod norm_rope;
#[cfg(vulkan_backend)]
mod paged_moe;
#[cfg(vulkan_backend)]
mod recurrent;
