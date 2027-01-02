//! Op-level output hashes: one checked-in value per case, the same at every SIMD tier and every
//! thread count, on every system.
//!
//! Each case is a small graph around one op (every `Op` variant has at least one, and
//! [`every_op_variant_has_a_case`] fails when a new variant arrives without one), built from
//! integer-generated inputs: weights from `infr_testkit::synth_weight`'s LCG payloads, activations
//! from integer formulas scaled by powers of two, so every input is the same bit pattern on any
//! machine. The case runs on a fresh CPU backend at each tier this CPU has (`kernels.cpu.max_tier`)
//! inside a pool of each of [`THREADS`] (plus this machine's parallelism), and the bits of every
//! tensor it writes — its outputs and the state it updates in place — are hashed (FNV-1a over the
//! little-endian bytes, every f32 NaN folded to `0x7fc00000` first) against ONE checked-in value.
//!
//! So a case passes only if its result does not depend on the SIMD tier, the thread count or the
//! way the pool chunks the work, and is the value Windows and Linux computed when it was blessed;
//! CI runs it on Linux, Windows and macOS (aarch64: the scalar tier and the NEON `dotprod` one),
//! which makes the macOS run the architecture check. Print fresh values with
//! `INFR_OP_HASH_BLESS=1 cargo test -p infr-cpu --test op_hashes -- --nocapture`, and bless them
//! only when every system prints the same ones.
//!
//! The ceiling is process-wide, so the cases run one after another in one test.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::Arc;

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::config::Config;
use infr_core::graph::{
    Activation, AttnMask, CompSegment, Graph, HyperGates, MoeGating, Op, TensorKind,
};
use infr_core::simd::{self, SimdTier};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_cpu::CpuBackend;

/// Pool sizes every case runs at: one thread, two, three, a prime, and more threads than any
/// case has rows or heads. This machine's parallelism is added to them.
const THREADS: [usize; 5] = [1, 2, 3, 7, 33];

// ─── inputs ────────────────────────────────────────────────────────────────────────────────────

/// Element `i` of input stream `seed`: a multiple of 2^-9 in about [-2, 2), from integers only.
fn val(seed: u64, i: usize) -> f32 {
    let h = (i as u64 + 1)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(seed.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    let h = (h ^ (h >> 29)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((h >> 40) % 2048) as f32 / 512.0 - 2.0
}

fn vals(seed: u64, n: usize) -> Vec<f32> {
    (0..n).map(|i| val(seed, i)).collect()
}

/// [`val`] made inexact in every reduced-precision format: scaled by `1 + 2^-10 + 2^-20` and
/// offset by a second stream's `val / 4096`, so most elements need all 24 bits of an f32 and a
/// conversion to f16 or bf16 must round (a `val` alone, a multiple of 2^-9 in [-2, 2), fits f16
/// exactly and hides how the KV write rounds). Plain binary32 arithmetic on integer-generated
/// values: the same bits on every machine.
fn inexact_vals(seed: u64, n: usize) -> Vec<f32> {
    const SCALE: f32 = 1.0 + 1.0 / 1024.0 + 1.0 / 1_048_576.0;
    (0..n)
        .map(|i| val(seed, i) * SCALE + val(seed + 1000, i) / 4096.0)
        .collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// One case's graph, the bytes bound to its inputs and weights, and the tensors whose bits are
/// hashed after it ran (outputs, and inputs an op updates in place).
struct Case {
    name: String,
    g: Graph,
    bound: Vec<(TensorId, Vec<u8>)>,
    shared_binds: Vec<(TensorId, TensorId)>,
    hashed: Vec<TensorId>,
    reference: bool,
}

impl Case {
    fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            g: Graph::new(),
            bound: Vec::new(),
            shared_binds: Vec::new(),
            hashed: Vec::new(),
            reference: false,
        }
    }

    fn input_shared(&mut self, shape: Vec<usize>, dt: DType, target: TensorId) -> TensorId {
        let id = self.g.input(TensorDesc::new(shape, dt));
        self.shared_binds.push((id, target));
        id
    }

    fn input(&mut self, shape: Vec<usize>, dt: DType, bytes: Vec<u8>) -> TensorId {
        let id = self.g.input(TensorDesc::new(shape, dt));
        self.bound.push((id, bytes));
        id
    }

    fn input_f32(&mut self, shape: Vec<usize>, seed: u64) -> TensorId {
        let n = shape.iter().product();
        self.input(shape, DType::F32, f32_bytes(&vals(seed, n)))
    }

    fn input_i32(&mut self, v: &[i32]) -> TensorId {
        self.input(vec![v.len()], DType::I32, i32_bytes(v))
    }

    /// An input an op updates in place: bound, and hashed after the run.
    fn state(&mut self, shape: Vec<usize>, dt: DType, bytes: Vec<u8>) -> TensorId {
        let id = self.input(shape, dt, bytes);
        self.hashed.push(id);
        id
    }

    fn weight(&mut self, shape: Vec<usize>, dt: DType, bytes: Vec<u8>) -> TensorId {
        let id = self.g.weight(TensorDesc::new(shape, dt));
        self.bound.push((id, bytes));
        id
    }

    fn weight_f32(&mut self, shape: Vec<usize>, seed: u64) -> TensorId {
        let n = shape.iter().product();
        self.weight(shape, DType::F32, f32_bytes(&vals(seed, n)))
    }

    /// A `[rows, cols]` weight in `dt` (`synth_weight`'s payloads for a quantized format).
    fn weight_q(&mut self, dt: DType, rows: usize, cols: usize, seed: u32) -> TensorId {
        let bytes = match dt {
            DType::F32 => f32_bytes(&vals(seed as u64, rows * cols)),
            DType::F16 => f16_bytes(&vals(seed as u64, rows * cols)),
            DType::Bf16 => vals(seed as u64, rows * cols)
                .iter()
                .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            _ => infr_testkit::synth_weight(dt, rows * cols, seed),
        };
        self.weight(vec![rows, cols], dt, bytes)
    }

    fn internal(&mut self, shape: Vec<usize>, dt: DType) -> TensorId {
        self.g.internal(TensorDesc::new(shape, dt))
    }

    fn output(&mut self, shape: Vec<usize>, dt: DType) -> TensorId {
        let id = self.g.output(TensorDesc::new(shape, dt));
        self.hashed.push(id);
        id
    }

    fn push(mut self, op: Op) -> Self {
        self.g.push(op);
        self
    }
}

// ─── running a case ────────────────────────────────────────────────────────────────────────────

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Run `case` on a fresh backend capped at `tier`, inside a pool of `threads`; return the hash
/// of every hashed tensor's bits, whether any of them held a non-zero value, and whether the
/// run built the backend's thread pool.
fn run(case: &Case, tier: SimdTier, threads: usize) -> (u64, bool, bool) {
    let mut cfg = Config::default();
    cfg.kernels.cpu.max_tier = Some(tier);
    cfg.kernels.cpu.reference = case.reference;
    let be = CpuBackend::new_with(Arc::new(cfg));
    assert_eq!(
        simd::active(),
        tier,
        "{}: the ceiling did not apply",
        case.name
    );
    let plan = be.compile(&case.g).expect("compile");
    let mut binds = Bindings::new();
    let mut bufs = Vec::new();
    for (id, bytes) in &case.bound {
        let usage = match case.g.tensors[id.0 as usize].kind {
            TensorKind::Weight => BufferUsage::Weights,
            _ => BufferUsage::Activations,
        };
        let b = be.alloc(bytes.len().max(4), usage).expect("alloc");
        be.upload(b.as_ref(), bytes).expect("upload");
        bufs.push((*id, b));
    }
    for &id in &case.hashed {
        if !bufs.iter().any(|(b, _)| *b == id) {
            let d = case.g.desc(id);
            let bytes = infr_gguf::nbytes(d.dtype, d.numel());
            bufs.push((
                id,
                be.alloc(bytes.max(4), BufferUsage::Readback)
                    .expect("alloc"),
            ));
        }
    }
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    for &(id, target) in &case.shared_binds {
        let (_, b) = bufs.iter().find(|(b, _)| *b == target).unwrap();
        binds.bind(id, b.as_ref());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("rayon pool");
    pool.install(|| be.execute(plan.as_ref(), &binds).expect("execute"));
    let pooled = be.pool_threads().is_some();
    if let Some(n) = be.pool_threads() {
        assert_eq!(
            n, threads,
            "{}: the backend's pool has another size",
            case.name
        );
    }
    let mut h = FNV_OFFSET;
    let mut nonzero = false;
    for &id in &case.hashed {
        let desc = case.g.desc(id);
        let (_, b) = bufs.iter().find(|(b, _)| *b == id).unwrap();
        let mut bytes = vec![0u8; infr_gguf::nbytes(desc.dtype, desc.numel())];
        be.download(b.as_ref(), &mut bytes).expect("download");
        if desc.dtype == DType::F32 {
            for c in bytes.as_chunks_mut::<4>().0 {
                if f32::from_le_bytes(*c).is_nan() {
                    c.copy_from_slice(&0x7fc0_0000u32.to_le_bytes());
                }
            }
        }
        nonzero |= bytes.iter().any(|&b| b != 0);
        h = fnv1a(h, &bytes);
    }
    (h, nonzero, pooled)
}

// ─── the cases ─────────────────────────────────────────────────────────────────────────────────

fn linear(dt: DType, m: usize, in_f: usize, out_f: usize, reference: bool) -> Case {
    let mode = if reference { " reference" } else { "" };
    let mut c = Case::new(format!("Linear {dt:?} m{m} {in_f}x{out_f}{mode}"));
    c.reference = reference;
    let x = c.input_f32(vec![m, in_f], 11);
    let w = c.weight_q(dt, out_f, in_f, 0x5eed ^ in_f as u32);
    let dst = c.output(vec![m, out_f], DType::F32);
    c.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    })
}

/// Row `r` of an activation whose 256-element blocks carry outliers, for the production
/// quantizer's split (`quant::quantize_q8`: of a block's two largest magnitudes, those above 16
/// times the next largest move to a sparse part). The rest of each block is `val / 2`, in
/// [-1, 1); block `b` of row `r` takes pattern `(r + b) % 9`: no spike; one spike; two of
/// opposite signs; three (the two-element cap: nothing splits); a spike exactly 16 times the
/// next largest (no split) and one just over it (a split); two spikes of equal magnitude; a
/// spike over an all-zero rest; and two spikes far apart, whose second needs a second part.
/// Every value is an integer or a short binary fraction: the same bits on every machine.
///
/// These rows catch a split ratio one below the committed one at one tier only, a tier-dependent
/// sparse dot, and a changed sparse sum in either prefill route or in the MoE expert GEMM. Other
/// tests catch some of the same: a tier-dependent sparse dot,
/// `the_sparse_activation_part_gives_the_scalar_bits_at_every_tier` (each format's sparse part
/// against the scalar tier's bits); a changed sparse sum in either prefill route,
/// `prefill_linear_matches_one_row_linear_bitwise_for_every_dtype` and
/// `first_token_spikes_keep_the_rest_of_their_block` (a prefill row against the same row alone); a
/// changed MoE sparse add, `expert_gemm_range_matches_the_single_token_kernels_bitwise`. The index
/// tie-break cannot change a result, so no case is owed for it: equal magnitudes are either both
/// kept or neither exceeds the ratio over the other, and the kept indices are used only as a set.
fn spiky_row(r: usize, in_f: usize) -> Vec<f32> {
    let mut x: Vec<f32> = (0..in_f).map(|i| val(130 + r as u64, i) / 2.0).collect();
    for (b, blk) in x.chunks_mut(256).enumerate() {
        let p = (r * 37 + b * 11) % 190;
        match (r + b) % 9 {
            0 => {}
            1 => blk[p] = 48.0,
            2 => {
                blk[p] = 48.0;
                blk[p + 17] = -40.0;
            }
            3 => {
                blk[p] = 48.0;
                blk[p + 17] = 44.0;
                blk[p + 40] = -40.0;
            }
            4 => {
                blk[p] = 24.0;
                blk[p + 40] = 1.5;
                blk[p + 60] = -1.5;
            }
            5 => {
                blk[p] = 24.0 + 1.0 / 64.0;
                blk[p + 40] = 1.5;
                blk[p + 60] = -1.5;
            }
            6 => {
                blk[p] = 32.0;
                blk[p + 17] = -32.0;
            }
            7 => {
                blk.fill(0.0);
                blk[p] = 37.0;
            }
            _ => {
                blk[p] = 3000.0;
                blk[p + 17] = 941.0625;
            }
        }
    }
    x
}

/// [`linear`] on [`spiky_row`] activations, 2048 wide (eight blocks a row).
fn linear_spiky(dt: DType, m: usize) -> Case {
    let (in_f, out_f) = (2048usize, 20usize);
    let mut c = Case::new(format!("Linear spiky {dt:?} m{m} {in_f}x{out_f}"));
    let xs: Vec<f32> = (0..m).flat_map(|r| spiky_row(r, in_f)).collect();
    let x = c.input(vec![m, in_f], DType::F32, f32_bytes(&xs));
    let w = c.weight_q(dt, out_f, in_f, 0x5eed ^ in_f as u32);
    let dst = c.output(vec![m, out_f], DType::F32);
    c.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    })
}

/// The formats whose activations take the 256-element quantizer at width 2048.
const SPLIT_FORMATS: [DType; 16] = [
    DType::Q8_0,
    DType::Q2K,
    DType::Q3K,
    DType::Q4K,
    DType::Q5K,
    DType::Q6K,
    DType::Iq1S,
    DType::Iq1M,
    DType::Iq2Xxs,
    DType::Iq2Xs,
    DType::Iq2S,
    DType::Iq3Xxs,
    DType::Iq3S,
    DType::Iq4Xs,
    DType::Tq1_0,
    DType::Tq2_0,
];

/// Outlier rows through every route that dots a `Q8` (one row, a small batch, and 19 rows: the
/// tiles and, at AVX-512 VNNI, the packed GEMM) and the 32-element quantizer (`Q4_0`, `Q5_0`),
/// which splits its 32-element blocks by the same rule.
fn spiky_linear_cases() -> Vec<Case> {
    let mut v = Vec::new();
    for dt in SPLIT_FORMATS {
        for m in [1usize, 5, 19] {
            v.push(linear_spiky(dt, m));
        }
    }
    for dt in [DType::Q4_0, DType::Q5_0] {
        v.push(linear_spiky(dt, 5));
    }
    v
}

fn linear_cases() -> Vec<Case> {
    let mut v = Vec::new();
    let mut dts = vec![DType::F32, DType::F16, DType::Bf16];
    dts.extend(
        infr_core::decode_spec::WEIGHT_QUANTS
            .iter()
            .copied()
            .filter(|d| !matches!(d, DType::Turbo2 | DType::Turbo3 | DType::Turbo4)),
    );
    for dt in dts {
        // Production F16/Bf16 dots (AVX-512F) and x86_64 cross-block vector-accumulated Bonsai
        // Q8x32 kernels (`Q2_0`, `Pq2_0`, `Ptq1_0`, `Q1_0`, `Pq1_0`) intentionally differ in float
        // summation order from scalar; pin their op-hash cases in reference mode so cross-tier and
        // cross-OS bit-identity remains verified.
        for m in [1usize, 5, 19] {
            let mut c = linear(dt, m, 512, 20, false);
            if matches!(
                dt,
                DType::F16
                    | DType::Bf16
                    | DType::Q2_0
                    | DType::Pq2_0
                    | DType::Ptq1_0
                    | DType::Q1_0
                    | DType::Pq1_0
            ) {
                c.reference = true;
            }
            v.push(c);
        }
    }
    // The native-32-block Q8_0 path (a width that is not a whole super-block).
    for m in [1usize, 19] {
        v.push(linear(DType::Q8_0, m, 96, 20, false));
    }
    // Reference mode: f32 dots over the decoded weight.
    for dt in [DType::Q4K, DType::Q8_0] {
        v.push(linear(dt, 5, 512, 20, true));
    }
    v
}

fn norm_cases() -> Vec<Case> {
    let (rows, dim) = (5usize, 67usize);
    let mut v = Vec::new();

    let mut c = Case::new("ActQuant");
    let x = c.input_f32(vec![rows, dim], 1);
    let dst = c.output(vec![rows, dim], DType::F32);
    v.push(c.push(Op::ActQuant {
        x,
        dst,
        rows: rows as u32,
        dim: dim as u32,
    }));

    let mut c = Case::new("RmsNorm");
    let x = c.input_f32(vec![rows, dim], 1);
    let w = c.weight_f32(vec![dim], 2);
    let dst = c.output(vec![rows, dim], DType::F32);
    v.push(c.push(Op::RmsNorm {
        x,
        weight: w,
        dst,
        rows: rows as u32,
        dim: dim as u32,
        eps: 1e-6,
    }));

    let mut c = Case::new("RmsNormAdd");
    let x = c.input_f32(vec![rows, dim], 3);
    let x2 = c.input_f32(vec![rows, dim], 4);
    let w = c.weight_f32(vec![dim], 5);
    let dst = c.output(vec![rows, dim], DType::F32);
    let c = c.push(Op::RmsNorm {
        x,
        weight: w,
        dst,
        rows: rows as u32,
        dim: dim as u32,
        eps: 1e-6,
    });
    v.push(c.push(Op::RmsNormAdd {
        x: x2,
        weight: w,
        dst,
        rows: rows as u32,
        dim: dim as u32,
        eps: 1e-5,
        scale: 1.0,
    }));

    let mut c = Case::new("LayerNorm");
    let x = c.input_f32(vec![rows, dim], 6);
    let w = c.weight_f32(vec![dim], 7);
    let b = c.weight_f32(vec![dim], 8);
    let dst = c.output(vec![rows, dim], DType::F32);
    v.push(c.push(Op::LayerNorm {
        x,
        weight: w,
        bias: b,
        dst,
        rows: rows as u32,
        dim: dim as u32,
        eps: 1e-5,
    }));

    for (name, sb) in [("Softmax", false), ("Softmax scale_buf", true)] {
        let mut c = Case::new(name);
        let x = c.input_f32(vec![3, 131], 9);
        let scale_buf = sb.then(|| c.input(vec![1], DType::F32, f32_bytes(&[0.375])));
        let dst = c.output(vec![3, 131], DType::F32);
        v.push(c.push(Op::Softmax {
            x,
            dst,
            rows: 3,
            dim: 131,
            scale: 0.75,
            scale_buf,
        }));
    }

    for (name, weighted) in [("QkNorm", true), ("QkNorm weightless", false)] {
        let mut c = Case::new(name);
        let x = c.input_f32(vec![3, 4 * 32], 10);
        let weight = weighted.then(|| c.weight_f32(vec![32], 11));
        let dst = c.output(vec![3, 4 * 32], DType::F32);
        v.push(c.push(Op::QkNorm {
            x,
            weight,
            dst,
            rows: 3,
            n_head: 4,
            head_dim: 32,
            eps: 1e-6,
            x_stride: 0,
        }));
    }

    let mut c = Case::new("GatedRmsNorm");
    let x = c.input_f32(vec![3, 4 * 32], 12);
    let gate = c.input_f32(vec![3, 4 * 32], 13);
    let w = c.weight_f32(vec![32], 14);
    let dst = c.output(vec![3, 4 * 32], DType::F32);
    v.push(c.push(Op::GatedRmsNorm {
        x,
        weight: w,
        gate,
        dst,
        rows: 3,
        n_head: 4,
        head_dim: 32,
        eps: 1e-6,
    }));
    v
}

fn rope_cases() -> Vec<Case> {
    let (rows, nh, hd) = (4usize, 3usize, 32usize);
    let positions = [0i32, 7, 300, 40961];
    let mut v = Vec::new();
    for (name, neox, backward, ff, rope_dim) in [
        ("Rope norm", false, false, false, hd),
        ("Rope neox partial", true, false, false, 24),
        ("Rope freq_factors backward", false, true, true, hd),
    ] {
        let mut c = Case::new(name);
        let x = c.input_f32(vec![rows, nh * hd], 20);
        let p = c.input_i32(&positions);
        let freq_factors = ff.then(|| {
            let f: Vec<f32> = (0..rope_dim / 2).map(|i| 1.0 + i as f32 / 4.0).collect();
            c.input(vec![rope_dim / 2], DType::F32, f32_bytes(&f))
        });
        let dst = c.output(vec![rows, nh * hd], DType::F32);
        v.push(c.push(Op::Rope {
            x,
            positions: p,
            dst,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: rope_dim as u32,
            theta: 1_000_000.0,
            freq_factors,
            x_stride: 0,
            neox,
            backward,
            x_off: 0,
            bias: None,
        }));
    }
    let mut c = Case::new("QkNormRope");
    let x = c.input_f32(vec![rows, nh * hd], 21);
    let w = c.weight_f32(vec![hd], 22);
    let p = c.input_i32(&positions);
    let dst = c.output(vec![rows, nh * hd], DType::F32);
    v.push(c.push(Op::QkNormRope {
        x,
        weight: w,
        positions: p,
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: 24,
        theta: 10_000.0,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    }));
    v
}

/// A KV cache of `cap` rows of `width` at `dt`, the first `filled` rows holding values.
fn kv_bytes(dt: DType, cap: usize, width: usize, filled: usize, seed: u64) -> Vec<u8> {
    let mut v = vals(seed, cap * width);
    v[filled * width..].fill(0.0);
    match dt {
        DType::F32 => f32_bytes(&v),
        DType::F16 => f16_bytes(&v),
        _ => {
            let mut out = vec![0u8; infr_gguf::nbytes(dt, cap * width)];
            infr_cpu::kvquant::quantize_row(dt, &v, &mut out);
            out
        }
    }
}

/// Bytes of a KV cache of `n` elements at `dt`.
fn kv_cache_len(dt: DType, n: usize) -> usize {
    match dt {
        DType::Turbo2 | DType::Turbo3 | DType::Turbo4 => {
            n / infr_cpu::turbo::QK * infr_cpu::turbo::block_bytes(dt)
        }
        _ => infr_gguf::nbytes(dt, n),
    }
}

/// Every KV format the CPU backend writes and reads: a prompt's K and V rows written into an
/// empty cache (`Op::WriteKv`, which quantizes them), then attended (`Op::Attention`, which
/// dequantizes the prefix). Row 0 of each source is zeros of both signs, row 1 one value
/// throughout (a block whose least and greatest values tie), so the quantizers' `min`/`max` meet
/// equal values; the cache bytes are hashed with the output.
fn kv_format_cases() -> Vec<Case> {
    let (rows, nh, nkv, hd, cap) = (5usize, 4usize, 2usize, 64usize, 8usize);
    let width = nkv * hd;
    // The float formats get values they cannot hold exactly, so the write's rounding shows; the
    // quantized ones round every value anyway.
    let src = |seed: u64, dt: DType| -> Vec<f32> {
        let body = if matches!(dt, DType::F16 | DType::Bf16) {
            inexact_vals(seed, rows * width)
        } else {
            vals(seed, rows * width)
        };
        (0..rows * width)
            .map(|i| match i / width {
                0 => {
                    if i % 3 == 0 {
                        -0.0
                    } else {
                        0.0
                    }
                }
                1 => 0.75,
                _ => body[i],
            })
            .collect()
    };
    let mut v = Vec::new();
    for dt in [
        DType::F32,
        DType::F16,
        DType::Bf16,
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Iq4Nl,
        DType::Turbo2,
        DType::Turbo3,
        DType::Turbo4,
    ] {
        let mut c = Case::new(format!("KV {dt:?} write and attend"));
        let ks = c.input(vec![rows, width], DType::F32, f32_bytes(&src(130, dt)));
        let vs = c.input(vec![rows, width], DType::F32, f32_bytes(&src(131, dt)));
        let bytes = vec![0u8; kv_cache_len(dt, cap * width)];
        let kc = c.state(vec![cap * width], dt, bytes.clone());
        let vc = c.state(vec![cap * width], dt, bytes);
        let q = c.input_f32(vec![rows, nh * hd], 132);
        let dst = c.output(vec![rows, nh * hd], DType::F32);
        let w = width as u32;
        let c = c
            .push(Op::WriteKv {
                src: ks,
                cache: kc,
                rows: rows as u32,
                row_stride: w,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            })
            .push(Op::WriteKv {
                src: vs,
                cache: vc,
                rows: rows as u32,
                row_stride: w,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
        v.push(c.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: rows as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 0.125,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        }));
    }
    v
}

/// Shapes past the pool's size thresholds, where the work splits differently with the thread
/// count: a decode `Op::Linear` whose rows per task range over `DECODE_ROWS_MIN..=MAX`, a decode
/// attention over a deep f16 prefix read in place, and lightning indexers
/// with several score tasks (`SCORE_TASK_MACS_MIN`), one of them sized by the thread count.
fn threshold_cases() -> Vec<Case> {
    let mut v = vec![linear(DType::Q4K, 1, 512, 1024, false)];
    let (nkv, hd, kv_len, nh) = (2usize, 128usize, 160usize, 4usize);
    let mut c = Case::new("Attention decode f16, deep prefix");
    let q = c.input_f32(vec![1, nh * hd], 140);
    let k = c.input(
        vec![kv_len * nkv * hd],
        DType::F16,
        kv_bytes(DType::F16, kv_len, nkv * hd, kv_len, 141),
    );
    let vv = c.input(
        vec![kv_len * nkv * hd],
        DType::F16,
        kv_bytes(DType::F16, kv_len, nkv * hd, kv_len, 142),
    );
    let dst = c.output(vec![1, nh * hd], DType::F32);
    v.push(c.push(Op::Attention {
        q,
        k_cache: k,
        v_cache: vv,
        dst,
        rows: 1,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 0.0884,
        mask: AttnMask::Causal,
        pos: (kv_len - 1) as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    }));
    // Two distinct f16 KV tensors sharing one owned buffer force `kv_in_place` to widen the
    // prefix (longer than `attn_kv::KV_WIDEN_CHUNK`) via `kv_prefix_f32` across pool chunks.
    let mut c = Case::new("Attention decode f16, widened deep prefix");
    let q = c.input_f32(vec![1, nh * hd], 149);
    let k = c.input(
        vec![kv_len * nkv * hd],
        DType::F16,
        kv_bytes(DType::F16, kv_len, nkv * hd, kv_len, 150),
    );
    let vv = c.input_shared(vec![kv_len * nkv * hd], DType::F16, k);
    let dst = c.output(vec![1, nh * hd], DType::F32);
    v.push(c.push(Op::Attention {
        q,
        k_cache: k,
        v_cache: vv,
        dst,
        rows: 1,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 0.0884,
        mask: AttnMask::Causal,
        pos: (kv_len - 1) as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    }));
    let (rows, kv_len, nh, hd, top_k, pos) = (8usize, 256usize, 4usize, 64usize, 16usize, 248usize);
    let mut c = Case::new("LightningIndexer, several score tasks");
    let q = c.input_f32(vec![rows, nh * hd], 143);
    let k = c.input_f32(vec![kv_len, hd], 144);
    let w = c.input_f32(vec![rows, nh], 145);
    let idx = c.output(vec![rows, top_k], DType::I32);
    v.push(c.push(Op::LightningIndexer {
        q,
        k_cache: k,
        weights: w,
        dst: idx,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        top_k: top_k as u32,
        scale: 1.0 / ((hd * nh) as f32).sqrt(),
        pos: pos as u32,
        block_ratio: 1,
    }));
    // Enough keys that a thread's share, not the floor, sets the task size at small thread
    // counts, so the split moves with the pool.
    let (kv_len, pos) = (1024usize, 1016usize);
    let mut c = Case::new("LightningIndexer, score tasks sized by the thread count");
    let q = c.input_f32(vec![rows, nh * hd], 146);
    let k = c.input_f32(vec![kv_len, hd], 147);
    let w = c.input_f32(vec![rows, nh], 148);
    let idx = c.output(vec![rows, top_k], DType::I32);
    v.push(c.push(Op::LightningIndexer {
        q,
        k_cache: k,
        weights: w,
        dst: idx,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        top_k: top_k as u32,
        scale: 1.0 / ((hd * nh) as f32).sqrt(),
        pos: pos as u32,
        block_ratio: 1,
    }));
    v
}

fn attention_cases() -> Vec<Case> {
    let mut v = Vec::new();
    let (nh, nkv, hd, cap) = (4usize, 2usize, 32usize, 64usize);
    for (name, dt, rows, pos, mask, extras) in [
        (
            "Attention causal f16",
            DType::F16,
            37usize,
            5usize,
            AttnMask::Causal,
            false,
        ),
        (
            "Attention decode f32",
            DType::F32,
            1,
            41,
            AttnMask::Causal,
            false,
        ),
        (
            "Attention window q4_0 kv",
            DType::Q4_0,
            9,
            20,
            AttnMask::SlidingWindow(6),
            false,
        ),
        (
            "Attention sinks key_bias",
            DType::F16,
            6,
            3,
            AttnMask::Causal,
            true,
        ),
        (
            "Attention symmetric window f16",
            DType::F16,
            10,
            0,
            AttnMask::BidirectionalSwa(4),
            false,
        ),
        (
            "Attention bidirectional alibi f16",
            DType::F16,
            10,
            0,
            AttnMask::BidirectionalAlibi {
                max_bias_bits: 8.0f32.to_bits(),
            },
            false,
        ),
    ] {
        let kv_len = pos + rows;
        let mut c = Case::new(name);
        let q = c.input_f32(vec![rows, nh * hd], 30);
        let k = c.input(
            vec![cap * nkv * hd],
            dt,
            kv_bytes(dt, cap, nkv * hd, kv_len, 31),
        );
        let vv = c.input(
            vec![cap * nkv * hd],
            dt,
            kv_bytes(dt, cap, nkv * hd, kv_len, 32),
        );
        let sinks = extras.then(|| c.input_f32(vec![nh], 33));
        let key_bias = extras.then(|| {
            let b: Vec<f32> = (0..rows * kv_len)
                .map(|i| {
                    if i % 5 == 2 {
                        f32::NEG_INFINITY
                    } else {
                        val(34, i)
                    }
                })
                .collect();
            c.input(vec![rows, kv_len], DType::F32, f32_bytes(&b))
        });
        let dst = c.output(vec![rows, nh * hd], DType::F32);
        v.push(c.push(Op::Attention {
            q,
            k_cache: k,
            v_cache: vv,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask,
            pos: pos as u32,
            sinks,
            key_bias,
            comp: None,
        }));
    }

    // DeepSeek V4's compressed segment after the raw keys.
    let (rows, pos, ratio, blocks) = (6usize, 10usize, 4usize, 4usize);
    let kv_len = pos + rows;
    let mut c = Case::new("Attention comp segment");
    let q = c.input_f32(vec![rows, nh * hd], 35);
    let k = c.input(
        vec![cap * hd],
        DType::F16,
        kv_bytes(DType::F16, cap, hd, kv_len, 36),
    );
    let comp_cache = c.input(
        vec![blocks * hd],
        DType::F16,
        kv_bytes(DType::F16, blocks, hd, blocks, 37),
    );
    let dst = c.output(vec![rows, nh * hd], DType::F32);
    v.push(c.push(Op::Attention {
        q,
        k_cache: k,
        v_cache: k,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: 1,
        head_dim: hd as u32,
        scale: 0.125,
        mask: AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: Some(CompSegment {
            cache: comp_cache,
            len: blocks as u32,
            ratio: ratio as u32,
            bias: None,
        }),
    }));

    // F16 on inexact values, at a width of 64 and at 61, where the 8-wide narrowing leaves a
    // tail in every row.
    for (dt, w, name) in [
        (DType::F16, 64usize, "WriteKv F16"),
        (DType::F16, 61, "WriteKv F16 width 61"),
        (DType::Q4_0, 64, "WriteKv Q4_0"),
    ] {
        let (rows, cap, pos) = (3usize, 16usize, 5usize);
        let mut c = Case::new(name);
        let x = if dt == DType::F16 {
            inexact_vals(38, rows * w)
        } else {
            vals(38, rows * w)
        };
        let src = c.input(vec![rows, w], DType::F32, f32_bytes(&x));
        let cache = c.state(vec![cap * w], dt, kv_bytes(dt, cap, w, pos, 39));
        v.push(c.push(Op::WriteKv {
            src,
            cache,
            rows: rows as u32,
            row_stride: w as u32,
            pos: pos as u32,
            src_off: 0,
            src_stride: 0,
            bias: None,
        }));
    }

    // Multi-head latent attention.
    let (rows, kv_len, nh, kvr, nope, rope, vhd) =
        (3usize, 8usize, 2usize, 16usize, 8usize, 4usize, 8usize);
    let qhd = nope + rope;
    let mut c = Case::new("Mla");
    let q = c.input_f32(vec![rows, nh * qhd], 40);
    let k = c.input(
        vec![16 * (kvr + rope)],
        DType::F16,
        kv_bytes(DType::F16, 16, kvr + rope, kv_len, 41),
    );
    let wk = c.weight_f32(vec![nh, kvr, nope], 42);
    let wv = c.weight_f32(vec![nh, kvr, vhd], 43);
    let dst = c.output(vec![rows, nh * vhd], DType::F32);
    v.push(c.push(Op::Mla {
        q,
        k_cache: k,
        wk_b: wk,
        wv_b: wv,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        q_head_dim: qhd as u32,
        kv_lora_rank: kvr as u32,
        qk_nope_dim: nope as u32,
        qk_rope_dim: rope as u32,
        v_head_dim: vhd as u32,
        scale: 0.25,
        mask: AttnMask::Causal,
        pos: (kv_len - rows) as u32,
        theta: 10_000.0,
        freq_factors: None,
        key_bias: None,
        sinks: None,
    }));

    let mut c = Case::new("Mla with sinks");
    let q = c.input_f32(vec![rows, nh * qhd], 40);
    let k = c.input(
        vec![16 * (kvr + rope)],
        DType::F16,
        kv_bytes(DType::F16, 16, kvr + rope, kv_len, 41),
    );
    let wk = c.weight_f32(vec![nh, kvr, nope], 42);
    let wv = c.weight_f32(vec![nh, kvr, vhd], 43);
    let sinks = c.weight_f32(vec![nh], 143);
    let dst = c.output(vec![rows, nh * vhd], DType::F32);
    v.push(c.push(Op::Mla {
        q,
        k_cache: k,
        wk_b: wk,
        wv_b: wv,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        q_head_dim: qhd as u32,
        kv_lora_rank: kvr as u32,
        qk_nope_dim: nope as u32,
        qk_rope_dim: rope as u32,
        v_head_dim: vhd as u32,
        scale: 0.25,
        mask: AttnMask::Causal,
        pos: (kv_len - rows) as u32,
        theta: 10_000.0,
        freq_factors: None,
        key_bias: None,
        sinks: Some(sinks),
    }));

    // The lightning indexer, then its top-k expanded into a mask.
    let (rows, kv_len, nh, hd, top_k, pos) = (4usize, 10usize, 3usize, 8usize, 4usize, 6usize);
    let mut c = Case::new("LightningIndexer TopkMask");
    let q = c.input_f32(vec![rows, nh * hd], 44);
    let k = c.input_f32(vec![kv_len, hd], 45);
    let w = c.input_f32(vec![rows, nh], 46);
    let idx = c.output(vec![rows, top_k], DType::I32);
    let mask = c.output(vec![rows, kv_len], DType::F32);
    let c = c.push(Op::LightningIndexer {
        q,
        k_cache: k,
        weights: w,
        dst: idx,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        top_k: top_k as u32,
        scale: 1.0 / ((hd * nh) as f32).sqrt(),
        pos: pos as u32,
        block_ratio: 1,
    });
    v.push(c.push(Op::TopkMask {
        idx,
        dst: mask,
        rows: rows as u32,
        kv_len: kv_len as u32,
        top_k: top_k as u32,
        block_ratio: 1,
        pos: pos as u32,
        select_tail: false,
    }));

    // Candidate-block source and consumer indexer stages (ratio 2, block_size 3).
    let (rows, kv_len, nh, hd, top_k, bs, cand_k, pos) = (
        3usize, 14usize, 3usize, 8usize, 4usize, 3usize, 2usize, 26usize,
    );
    let mut c = Case::new("LightningIndexerCand source consumer");
    let q_src = c.input_f32(vec![rows, nh * hd], 244);
    let k_src = c.input_f32(vec![kv_len, hd], 245);
    let w_src = c.input_f32(vec![rows, nh], 246);
    let idx_src = c.output(vec![rows, top_k], DType::I32);
    let cand = c.output(vec![rows, cand_k], DType::I32);
    let q_dst = c.input_f32(vec![rows, nh * hd], 247);
    let k_dst = c.input_f32(vec![kv_len, hd], 248);
    let w_dst = c.input_f32(vec![rows, nh], 249);
    let idx_dst = c.output(vec![rows, top_k], DType::I32);
    let c = c.push(Op::LightningIndexerCand {
        q: q_src,
        k_cache: k_src,
        weights: w_src,
        dst: idx_src,
        cand_src: None,
        cand_dst: Some(cand),
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        top_k: top_k as u32,
        cand_block_size: bs as u32,
        cand_top_k: cand_k as u32,
        scale: 1.0 / ((hd * nh) as f32).sqrt(),
        pos: pos as u32,
        block_ratio: 2,
    });
    v.push(c.push(Op::LightningIndexerCand {
        q: q_dst,
        k_cache: k_dst,
        weights: w_dst,
        dst: idx_dst,
        cand_src: Some(cand),
        cand_dst: None,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        top_k: top_k as u32,
        cand_block_size: bs as u32,
        cand_top_k: cand_k as u32,
        scale: 1.0 / ((hd * nh) as f32).sqrt(),
        pos: pos as u32,
        block_ratio: 2,
    }));
    v
}

fn hyper_cases() -> Vec<Case> {
    let (rows, hc, ne) = (3usize, 4usize, 24usize);
    let mut v = Vec::new();
    for gated in [true, false] {
        let mut c = Case::new(if gated {
            "HyperConnectMix"
        } else {
            "HyperConnectMix head"
        });
        let width = if gated { (2 + hc) * hc } else { hc };
        let mixes = c.input_f32(vec![rows, width], 50);
        let scale = c.input_f32(vec![if gated { 3 } else { 1 }], 51);
        let base = c.input_f32(vec![width], 52);
        let pre = c.output(vec![rows, hc], DType::F32);
        let gates = gated.then(|| HyperGates {
            post: c.output(vec![rows, hc], DType::F32),
            comb: c.output(vec![rows, hc, hc], DType::F32),
        });
        v.push(c.push(Op::HyperConnectMix {
            mixes,
            scale,
            base,
            pre,
            gates,
            rows: rows as u32,
            hc: hc as u32,
            eps: 1e-6,
            n_iter: 20,
        }));
    }
    let mut c = Case::new("HyperConnectPre");
    let x = c.input_f32(vec![rows, hc, ne], 53);
    let w = c.input_f32(vec![rows, hc], 54);
    let dst = c.output(vec![rows, ne], DType::F32);
    v.push(c.push(Op::HyperConnectPre {
        x,
        weights: w,
        dst,
        rows: rows as u32,
        hc: hc as u32,
        n_embd: ne as u32,
    }));

    let mut c = Case::new("HyperConnectPost");
    let x = c.input_f32(vec![rows, ne], 55);
    let residual = c.input_f32(vec![rows, hc, ne], 56);
    let post = c.input_f32(vec![rows, hc], 57);
    let comb = c.input_f32(vec![rows, hc, hc], 58);
    let dst = c.output(vec![rows, hc, ne], DType::F32);
    v.push(c.push(Op::HyperConnectPost {
        x,
        residual,
        post,
        comb,
        dst,
        rows: rows as u32,
        hc: hc as u32,
        n_embd: ne as u32,
    }));

    let mut c = Case::new("HyperConnectPreGated");
    let x = c.input_f32(vec![rows, hc, ne], 150);
    let gate = c.input_f32(vec![rows, hc, ne], 151);
    let dst = c.output(vec![rows, ne], DType::F32);
    v.push(c.push(Op::HyperConnectPreGated {
        x,
        gate,
        dst,
        rows: rows as u32,
        hc: hc as u32,
        n_embd: ne as u32,
    }));

    let mut c = Case::new("HyperConnectPostGated");
    let x = c.input_f32(vec![rows, ne], 152);
    let residual = c.input_f32(vec![rows, hc, ne], 153);
    let inject = c.input_f32(vec![rows, hc], 154);
    let dst = c.output(vec![rows, hc, ne], DType::F32);
    v.push(c.push(Op::HyperConnectPostGated {
        x,
        residual,
        inject,
        dst,
        rows: rows as u32,
        hc: hc as u32,
        n_embd: ne as u32,
    }));

    let mut c = Case::new("HyperConnectMixIndep");
    let mixes = c.input_f32(vec![rows, 2 * hc], 160);
    let scale = c.input_f32(vec![2], 161);
    let base = c.input_f32(vec![2 * hc], 162);
    let pre = c.output(vec![rows, hc], DType::F32);
    let post = c.output(vec![rows, hc], DType::F32);
    v.push(c.push(Op::HyperConnectMixIndep {
        mixes,
        scale,
        base,
        pre,
        post,
        rows: rows as u32,
        hc: hc as u32,
        eps: 1e-6,
        magnitude: 2.5,
    }));

    let mut c = Case::new("HyperConnectPostIndep");
    let x = c.input_f32(vec![rows, ne], 163);
    let residual = c.input_f32(vec![rows, hc, ne], 164);
    let post = c.input_f32(vec![rows, hc], 165);
    let dst = c.output(vec![rows, hc, ne], DType::F32);
    v.push(c.push(Op::HyperConnectPostIndep {
        x,
        residual,
        post,
        dst,
        rows: rows as u32,
        hc: hc as u32,
        n_embd: ne as u32,
    }));

    let mut c = Case::new("Silu");
    let x = c.input_f32(vec![rows, ne], 155);
    let dst = c.output(vec![rows, ne], DType::F32);
    v.push(c.push(Op::Silu {
        x,
        dst,
        n: (rows * ne) as u32,
    }));

    let mut c = Case::new("Gelu");
    let x = c.input_f32(vec![rows, ne], 169);
    let dst = c.output(vec![rows, ne], DType::F32);
    v.push(c.push(Op::Gelu {
        x,
        dst,
        n: (rows * ne) as u32,
    }));

    let mut c = Case::new("GeluErf");
    let x = c.input_f32(vec![rows, ne], 170);
    let dst = c.output(vec![rows, ne], DType::F32);
    v.push(c.push(Op::GeluErf {
        x,
        dst,
        n: (rows * ne) as u32,
    }));

    let mut c = Case::new("ReluSquared");
    let x = c.input_f32(vec![rows, ne], 159);
    let dst = c.output(vec![rows, ne], DType::F32);
    v.push(c.push(Op::ReluSquared {
        x,
        dst,
        n: (rows * ne) as u32,
    }));

    let mut c = Case::new("Xielu");
    let x = c.input_f32(vec![rows, ne], 160);
    let dst = c.output(vec![rows, ne], DType::F32);
    v.push(c.push(Op::Xielu {
        x,
        dst,
        n: (rows * ne) as u32,
        alpha_n: 0.35,
        alpha_p: -0.2,
        beta: 0.5,
        eps: -1e-6,
    }));

    let mut c = Case::new("AttnRes");
    let n_ckpt = 2usize;
    let bank = c.input_f32(vec![n_ckpt, rows, ne], 166);
    let cur = c.input_f32(vec![rows, ne], 167);
    let score_w = c.weight_f32(vec![ne], 168);
    let dst = c.output(vec![rows, ne], DType::F32);
    v.push(c.push(Op::AttnRes {
        bank,
        cur,
        score_w,
        dst,
        rows: rows as u32,
        n_ckpt: n_ckpt as u32,
        n_embd: ne as u32,
        eps: 1e-5,
    }));

    for (name, copysign) in [("PleGate", false), ("PleGate copysign", true)] {
        let mut c = Case::new(name);
        let mut k_vals = vals(156, rows * hc * ne);
        // Zero one stream so s == 0 is exercised alongside positive and negative dot products.
        k_vals[ne..2 * ne].fill(0.0);
        let key = c.input(vec![rows, hc, ne], DType::F32, f32_bytes(&k_vals));
        let query = c.input_f32(vec![rows, hc, ne], 157);
        let value = c.input_f32(vec![rows, ne], 158);
        let dst = c.output(vec![rows, hc, ne], DType::F32);
        v.push(c.push(Op::PleGate {
            key,
            query,
            value,
            hc_scale: None,
            valid: None,
            dst,
            rows: rows as u32,
            hc: hc as u32,
            n_embd: ne as u32,
            copysign,
        }));
    }

    let mut c = Case::new("PleGate hc_scale valid");
    let mut k_vals = vals(159, rows * hc * ne);
    k_vals[ne..2 * ne].fill(0.0);
    let key = c.input(vec![rows, hc, ne], DType::F32, f32_bytes(&k_vals));
    let query = c.input_f32(vec![rows, hc, ne], 160);
    let value = c.input_f32(vec![rows, ne], 161);
    let hc_scale = c.weight_f32(vec![hc, ne], 162);
    let mut vmask = vec![1.0f32; rows];
    vmask[rows - 1] = 0.0;
    let valid = c.input(vec![rows], DType::F32, f32_bytes(&vmask));
    let dst = c.output(vec![rows, hc, ne], DType::F32);
    v.push(c.push(Op::PleGate {
        key,
        query,
        value,
        hc_scale: Some(hc_scale),
        valid: Some(valid),
        dst,
        rows: rows as u32,
        hc: hc as u32,
        n_embd: ne as u32,
        copysign: true,
    }));

    let mut c = Case::new("IndexPool and Select");
    let (n_pool, kpool, pool_ne, idx_heads) = (3usize, 2usize, 8usize, 2usize);
    let k_cache = c.input(
        vec![6, 2 * pool_ne],
        DType::F16,
        f16_bytes(&vals(163, 6 * 2 * pool_ne)),
    );
    let pool_idxs = c.input(
        vec![n_pool, kpool],
        DType::I32,
        i32_bytes(&[0, 1, 2, 3, 4, 5]),
    );
    let ape = c.weight_f32(vec![kpool, pool_ne], 164);
    let pooled = c.output(vec![n_pool, pool_ne], DType::F32);
    let q = c.input_f32(vec![2, idx_heads, pool_ne], 165);
    let weights = c.input_f32(vec![2, idx_heads], 166);
    let pm = [
        0.0f32,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        0.0,
        0.0,
        f32::NEG_INFINITY,
    ];
    let pool_mask = c.input(vec![2, n_pool], DType::F32, f32_bytes(&pm));
    let tail_idxs = c.input(vec![2, kpool], DType::I32, i32_bytes(&[4, 4, 4, 5]));
    let sel = c.output(vec![2, 6], DType::F32);
    let c = c.push(Op::IndexPool {
        k_cache,
        pool_idxs,
        ape,
        dst: pooled,
        n_pool: n_pool as u32,
        kpool: kpool as u32,
        n_embd: pool_ne as u32,
    });
    v.push(c.push(Op::IndexPoolSelect {
        q,
        k_pooled: pooled,
        weights,
        pool_mask,
        pool_idxs,
        tail_idxs: Some(tail_idxs),
        dst: sel,
        rows: 2,
        kv_len: 6,
        n_pool: n_pool as u32,
        kpool: kpool as u32,
        n_head: idx_heads as u32,
        head_dim: pool_ne as u32,
        n_top_pool: 1,
        scale: 0.25,
        pos: 4,
    }));

    let (blocks, window, ne) = (3usize, 4usize, 8usize);
    let mut c = Case::new("CompressPool");
    let values = c.input_f32(vec![blocks, window, ne], 59);
    let s: Vec<f32> = (0..blocks * window * ne)
        .map(|i| match i % 11 {
            3 => f32::NEG_INFINITY,
            _ if i < ne * window && i % ne == 1 => f32::NEG_INFINITY,
            _ => val(60, i),
        })
        .collect();
    let scores = c.input(vec![blocks, window, ne], DType::F32, f32_bytes(&s));
    let dst = c.output(vec![blocks, ne], DType::F32);
    v.push(c.push(Op::CompressPool {
        values,
        scores,
        dst,
        blocks: blocks as u32,
        window: window as u32,
        n_embd: ne as u32,
    }));

    let mut c = Case::new("GatherRows");
    let src = c.input_f32(vec![6, 2 * ne], 61);
    let idx = c.input_i32(&[3, -1, 0, 5, 2, -1]);
    let dst = c.output(vec![6, ne], DType::F32);
    let c = c.push(Op::GatherRows {
        src,
        idx,
        dst,
        rows: 3,
        idx_off: 0,
        src_stride: 2 * ne as u32,
        src_col: 0,
        n: ne as u32,
        group: 3,
        dst_group_stride: 6,
        dst_row_off: 0,
        fill: 0.0,
    });
    v.push(c.push(Op::GatherRows {
        src,
        idx,
        dst,
        rows: 3,
        idx_off: 3,
        src_stride: 2 * ne as u32,
        src_col: ne as u32,
        n: ne as u32,
        group: 3,
        dst_group_stride: 6,
        dst_row_off: 3,
        fill: f32::NEG_INFINITY,
    }));
    v
}

fn elementwise_cases() -> Vec<Case> {
    let (rows, n) = (3usize, 70usize);
    let mut v = Vec::new();
    for (act, clamp) in [
        (Activation::Silu, None),
        (Activation::Gelu, None),
        (Activation::GeluErf, None),
        (Activation::Sigmoid, None),
        (Activation::ReluSquared, None),
        (
            Activation::Situ {
                beta: 20.0,
                linear_beta: 30.0,
            },
            None,
        ),
        (
            Activation::Situ {
                beta: 20.0,
                linear_beta: 0.0,
            },
            None,
        ),
        (Activation::Silu, Some(1.5f32)),
    ] {
        let mut c = Case::new(format!("GatedAct {act:?} clamp {clamp:?}"));
        let gate = c.input_f32(vec![rows, n], 70);
        let up = c.input_f32(vec![rows, n], 71);
        let dst = c.output(vec![rows, n], DType::F32);
        v.push(c.push(Op::GatedAct {
            gate,
            up,
            dst,
            rows: rows as u32,
            nff: n as u32,
            act,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: clamp.map(infr_core::graph::SwigluClamp::PreAct),
        }));
        let mut c = Case::new(format!("GatedActFused {act:?} clamp {clamp:?}"));
        let gu = c.input_f32(vec![rows, 2 * n], 72);
        let dst = c.output(vec![rows, n], DType::F32);
        v.push(c.push(Op::GatedActFused {
            gu,
            dst,
            rows: rows as u32,
            nff: n as u32,
            act,
            swiglu_clamp: clamp.map(infr_core::graph::SwigluClamp::PreAct),
        }));
    }
    let mut c = Case::new("Add AddBias Scale MulVec Softcap");
    let a = c.input_f32(vec![rows, n], 73);
    let b = c.input_f32(vec![rows, n], 74);
    let bias = c.weight_f32(vec![n], 75);
    let mv = c.weight_f32(vec![n], 76);
    let t0 = c.internal(vec![rows, n], DType::F32);
    let t1 = c.internal(vec![rows, n], DType::F32);
    let t2 = c.internal(vec![rows, n], DType::F32);
    let t3 = c.internal(vec![rows, n], DType::F32);
    let dst = c.output(vec![rows, n], DType::F32);
    let nn = (rows * n) as u32;
    let c = c
        .push(Op::Add {
            a,
            b,
            dst: t0,
            n: nn,
        })
        .push(Op::AddBias {
            x: t0,
            bias,
            dst: t1,
            rows: rows as u32,
            n: n as u32,
        })
        .push(Op::Scale {
            x: t1,
            dst: t2,
            s: 0.3,
            n: nn,
        })
        .push(Op::MulVec {
            x: t2,
            vec: mv,
            dst: t3,
            rows: rows as u32,
            n: n as u32,
        });
    v.push(c.push(Op::Softcap {
        x: t3,
        dst,
        cap: 1.25,
        n: nn,
    }));

    let mut c = Case::new("GaussianTopk MatchMagnitude AltupPredict");
    let gx = c.input_f32(vec![rows, 64], 150);
    let gt = c.internal(vec![rows, 64], DType::F32);
    let mt = c.input_f32(vec![rows, 64], 151);
    let mm = c.internal(vec![rows, 64], DType::F32);
    let ax = c.input_f32(vec![rows, 4, 16], 152);
    let ac = c.input_f32(vec![rows, 16], 153);
    let g_out = c.output(vec![rows, 64], DType::F32);
    let a_out = c.output(vec![rows, 4, 16], DType::F32);
    v.push(
        c.push(Op::GaussianTopk {
            x: gx,
            dst: gt,
            rows: rows as u32,
            dim: 64,
            std_mul: 1.644_853_4,
        })
        .push(Op::MatchMagnitude {
            x: gt,
            target: mt,
            dst: mm,
            rows: rows as u32,
            dim: 64,
        })
        .push(Op::Copy {
            src: mm,
            src_off: 0,
            dst: g_out,
            dst_off: 0,
            n: (rows * 64) as u32,
        })
        .push(Op::AltupPredict {
            x: ax,
            coefs: ac,
            dst: a_out,
            rows: rows as u32,
            n_altup: 4,
            n_embd: 16,
        }),
    );

    // Prism's block transform: forward, an inverse in place, and a forward into the output, over
    // rows of four blocks.
    let mut c = Case::new("Hadamard");
    let (hn, block) = (64usize, 16u32);
    let x = c.input_f32(vec![rows, hn], 146);
    let signs = c.weight_f32(vec![hn], 147);
    let t = c.internal(vec![rows, hn], DType::F32);
    let dst = c.output(vec![rows, hn], DType::F32);
    let op = |x, dst, inverse| Op::Hadamard {
        x,
        signs,
        dst,
        rows: rows as u32,
        n: hn as u32,
        block,
        inverse,
    };
    v.push(
        c.push(op(x, t, false))
            .push(op(t, t, true))
            .push(op(t, dst, false)),
    );

    // The permuted transform (`Op::HadamardPerm`): destination head `k * rep + r` reads source
    // head `r * nk + k`, over three rows of four heads of 4 elements.
    let mut c = Case::new("HadamardPerm");
    let (hn, block, hd, nk, rep) = (32usize, 8u32, 4u32, 2u32, 4u32);
    let x = c.input_f32(vec![rows, hn], 148);
    let signs = c.weight_f32(vec![hn], 149);
    let dst = c.output(vec![rows, hn], DType::F32);
    v.push(c.push(Op::HadamardPerm {
        x,
        signs,
        dst,
        rows: rows as u32,
        n: hn as u32,
        block,
        inverse: false,
        hd,
        nk,
        rep,
    }));

    let mut c = Case::new("HeadGate MoeSharedExpertAdd");
    let x = c.input_f32(vec![rows, 4 * 16], 77);
    let gate = c.input_f32(vec![rows, 4], 78);
    let moe = c.input_f32(vec![rows, 64], 79);
    let sgate = c.input_f32(vec![rows], 80);
    let t = c.internal(vec![rows, 64], DType::F32);
    let dst = c.output(vec![rows, 64], DType::F32);
    let c = c.push(Op::HeadGate {
        x,
        gate,
        dst: t,
        rows: rows as u32,
        n_head: 4,
        head_dim: 16,
    });
    v.push(c.push(Op::MoeSharedExpertAdd {
        moe,
        shexp: t,
        gate: Some(sgate),
        dst,
        rows: rows as u32,
        n: 64,
    }));

    // The rows sit at positions 5, 6 and 7, which with offset 1 straddle `floor_scale`: two
    // factors of exactly 1 and one that is not are hashed.
    let mut c = Case::new("AttnTemp");
    let x = c.input_f32(vec![rows, 64], 99);
    let dst = c.output(vec![rows, 64], DType::F32);
    v.push(c.push(Op::AttnTemp {
        x,
        dst,
        rows: rows as u32,
        n: 64,
        pos: 5,
        floor_scale: 8,
        scale: 0.1,
        offset: 1,
    }));

    let mut c = Case::new("Ssmax");
    let x = c.input_f32(vec![rows, 4 * 16], 103);
    let s = c.weight(vec![4], DType::F32, f32_bytes(&[0.5, -0.75, 0.0, 1.25]));
    let b = c.weight(vec![4], DType::F32, f32_bytes(&[1.0, 0.25, 1.0, -0.5]));
    let dst = c.output(vec![rows, 4 * 16], DType::F32);
    v.push(c.push(Op::Ssmax {
        x,
        s,
        b,
        dst,
        rows: rows as u32,
        n_head: 4,
        head_dim: 16,
        pos: 2,
    }));

    let mut c = Case::new("MsaIndexer MsaAttention");
    let iq = c.input_f32(vec![3, 2 * 8], 107);
    let ik = c.input_f32(vec![6, 8], 108);
    let bidx = c.output(vec![3, 2 * 2], DType::I32);
    let mq = c.input_f32(vec![3, 4 * 8], 109);
    let mk = c.input_f32(vec![6, 2 * 8], 110);
    let mv = c.input_f32(vec![6, 2 * 8], 111);
    let mdst = c.output(vec![3, 4 * 8], DType::F32);
    let c = c.push(Op::MsaIndexer {
        q: iq,
        k_cache: ik,
        dst: bidx,
        rows: 3,
        kv_len: 6,
        n_head: 2,
        head_dim: 8,
        block_size: 2,
        top_k: 2,
        local_blocks: 1,
        pos: 3,
    });
    v.push(c.push(Op::MsaAttention {
        q: mq,
        k_cache: mk,
        v_cache: mv,
        block_idx: bidx,
        dst: mdst,
        rows: 3,
        kv_len: 6,
        n_head: 4,
        n_kv: 2,
        head_dim: 8,
        scale: 1.0 / (8.0f32).sqrt(),
        block_size: 2,
        top_k: 2,
        pos: 3,
    }));

    let vocab = 1000usize;
    let mut c = Case::new("Argmax ArgmaxProb Sample");
    let x = c.input_f32(vec![3, vocab], 81);
    let u = c.input(vec![1], DType::F32, f32_bytes(&[0.6875]));
    let am = c.output(vec![3], DType::F32);
    let id = c.output(vec![1], DType::F32);
    let prob = c.output(vec![1], DType::F32);
    let s = c.output(vec![1], DType::F32);
    let c = c
        .push(Op::Argmax {
            x,
            dst: am,
            n: vocab as u32,
            rows: 3,
        })
        .push(Op::ArgmaxProb {
            x,
            dst_id: id,
            dst_prob: prob,
            n: vocab as u32,
        });
    v.push(c.push(Op::Sample {
        x,
        u,
        dst: s,
        n: vocab as u32,
        top_k: 40,
        temp: 0.8,
        top_p: 0.9,
        min_p: 0.0,
    }));

    let mut c = Case::new("Penalties");
    let x = c.input_f32(vec![vocab], 81);
    let hist = c.input(
        vec![8],
        DType::U32,
        [2u32, 5, 2, 7, 5, 5, u32::MAX, 9]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    let state = c.input(vec![vocab], DType::U32, vec![0u8; vocab * 4]);
    let out = c.output(vec![vocab], DType::F32);
    v.push(
        c.push(Op::Penalties {
            x,
            hist,
            state,
            n: vocab as u32,
            prompt_len: 4,
            seed_len: 3,
            last_n: 4,
            repeat: 1.25,
            presence: 0.4,
            frequency: 0.15,
            pos: 7,
        })
        .push(Op::Copy {
            src: x,
            src_off: 0,
            dst: out,
            dst_off: 0,
            n: vocab as u32,
        }),
    );

    let (rows, n) = (3usize, 1000usize);
    let mut c = Case::new("EbSample");
    let x = c.input_f32(vec![rows, n], 82);
    let draws = c.input(
        vec![rows + 1],
        DType::F32,
        f32_bytes(&[0.125, 0.5, 0.875, 1.5]),
    );
    let dst_argmax = c.output(vec![rows], DType::F32);
    let dst_entropy = c.output(vec![rows], DType::F32);
    let dst_sampled = c.output(vec![rows], DType::F32);
    v.push(c.push(Op::EbSample {
        x,
        draws,
        dst_argmax,
        dst_entropy,
        dst_sampled,
        dst_max: None,
        dst_z: None,
        rows: rows as u32,
        n: n as u32,
    }));

    // Experimental sparse self-conditioning soft-embed: rows of canvas logits, a row-major f16
    // embedding table, the kept top-k and the dropped mass.
    let (rows, vocab, ne, k) = (3usize, 64usize, 16usize, 8usize);
    let mut c = Case::new("ExpSparseSoft");
    let x = c.input_f32(vec![rows, vocab], 83);
    let table = c.weight_q(DType::F16, vocab, ne, 84);
    let dst = c.output(vec![rows, ne], DType::F32);
    let dst_dropped = c.output(vec![rows], DType::F32);
    v.push(c.push(Op::ExpSparseSoft {
        x,
        table,
        dst,
        dst_dropped: Some(dst_dropped),
        scale: 1.0,
        scale_buf: None,
        rows: rows as u32,
        vocab: vocab as u32,
        ne: ne as u32,
        k: k as u32,
    }));

    // Fused self-conditioning softmax + projection (`Op::SoftmaxLinear`): the row statistics
    // normalise `exp(x * scale - max) / z` before the f16 embedding projection.
    let (rows, vocab, ne) = (3usize, 64usize, 16usize);
    let mut c = Case::new("SoftmaxLinear");
    let x = c.input_f32(vec![rows, vocab], 85);
    let weight = c.weight_q(DType::F16, ne, vocab, 86);
    let max = c.input(vec![rows], DType::F32, f32_bytes(&[0.25, 0.5, 0.75]));
    let z = c.input(vec![rows], DType::F32, f32_bytes(&[2.0, 3.0, 4.0]));
    let dst = c.output(vec![rows, ne], DType::F32);
    v.push(c.push(Op::SoftmaxLinear {
        x,
        weight,
        max,
        z,
        dst,
        scale: 1.5,
        scale_buf: None,
        rows: rows as u32,
        vocab: vocab as u32,
        ne: ne as u32,
    }));

    for dt in [DType::F32, DType::Q4K, DType::Q8_0] {
        let ne = 256usize;
        let mut c = Case::new(format!("EmbedGather {dt:?}"));
        let ids = c.input_i32(&[5, 0, 9, 5]);
        let table = c.weight_q(dt, 10, ne, 90);
        let dst = c.output(vec![4, ne], DType::F32);
        v.push(c.push(Op::EmbedGather {
            ids,
            table,
            dst,
            rows: 4,
            ne: ne as u32,
            scale: 16.0,
        }));
    }

    let mut c = Case::new("GatherI32 Copy CopyStrided");
    let ids = c.input_i32(&[2, 0, 3]);
    let table: Vec<i32> = (0..4 * 6).map(|i| i * 7 - 50).collect();
    let table = c.weight(vec![4, 6], DType::I32, i32_bytes(&table));
    let gi = c.output(vec![3, 6], DType::I32);
    let src = c.input_f32(vec![5, 12], 91);
    let cp = c.output(vec![20], DType::F32);
    let cs = c.output(vec![5, 4], DType::F32);
    let c = c
        .push(Op::GatherI32 {
            ids,
            table,
            dst: gi,
            rows: 3,
            ne: 6,
        })
        .push(Op::Copy {
            src,
            src_off: 7,
            dst: cp,
            dst_off: 2,
            n: 15,
        });
    v.push(c.push(Op::CopyStrided {
        src,
        src_off: 3,
        src_stride: 12,
        dst: cs,
        dst_off: 0,
        dst_stride: 4,
        rows: 5,
        n: 4,
    }));
    v
}

fn recurrent_cases() -> Vec<Case> {
    let mut v = Vec::new();
    let (rows, ch, k) = (5usize, 48usize, 4usize);
    let mut c = Case::new("Conv1dSilu");
    let x = c.input_f32(vec![rows, ch], 100);
    let w = c.weight_f32(vec![ch, k], 101);
    let st = c.state(
        vec![k - 1, ch],
        DType::F32,
        f32_bytes(&vals(102, (k - 1) * ch)),
    );
    let dst = c.output(vec![rows, ch], DType::F32);
    v.push(c.push(Op::Conv1dSilu {
        x,
        weight: w,
        bias: None,
        state: st,
        dst,
        rows: rows as u32,
        channels: ch as u32,
        kernel: k as u32,
    }));

    let mut c = Case::new("Conv1dSilu bias");
    let x = c.input_f32(vec![rows, ch], 100);
    let w = c.weight_f32(vec![ch, k], 101);
    let b = c.weight_f32(vec![ch], 113);
    let st = c.state(
        vec![k - 1, ch],
        DType::F32,
        f32_bytes(&vals(102, (k - 1) * ch)),
    );
    let dst = c.output(vec![rows, ch], DType::F32);
    v.push(c.push(Op::Conv1dSilu {
        x,
        weight: w,
        bias: Some(b),
        state: st,
        dst,
        rows: rows as u32,
        channels: ch as u32,
        kernel: k as u32,
    }));

    let mut c = Case::new("ShortConv");
    let bcx = c.input_f32(vec![rows, 3 * ch], 103);
    let w = c.weight_f32(vec![ch, k], 104);
    let st = c.state(
        vec![k - 1, ch],
        DType::F32,
        f32_bytes(&vals(105, (k - 1) * ch)),
    );
    let dst = c.output(vec![rows, ch], DType::F32);
    v.push(c.push(Op::ShortConv {
        bcx,
        weight: w,
        state: st,
        dst,
        rows: rows as u32,
        channels: ch as u32,
        kernel: k as u32,
    }));

    let (rows, nvh, nkh, hk, hv) = (4usize, 4usize, 2usize, 16usize, 8usize);
    let mut c = Case::new("DeltaNet");
    let q = c.input_f32(vec![rows, nkh * hk], 106);
    let kk = c.input_f32(vec![rows, nkh * hk], 107);
    let vv = c.input_f32(vec![rows, nvh * hv], 108);
    let b = c.input_f32(vec![rows, nvh], 109);
    let a = c.input_f32(vec![rows, nvh], 110);
    let a_coef = c.weight(
        vec![nvh],
        DType::F32,
        f32_bytes(&[-0.5, -1.25, -0.0625, -2.0]),
    );
    let dt_bias = c.weight_f32(vec![nvh], 111);
    let st = c.state(
        vec![nvh * hk * hv],
        DType::F32,
        f32_bytes(&vals(112, nvh * hk * hv)),
    );
    let dst = c.output(vec![rows, nvh * hv], DType::F32);
    v.push(c.push(Op::DeltaNet {
        q,
        k: kk,
        v: vv,
        b,
        a,
        a_coef,
        dt_bias,
        state: st,
        dst,
        rows: rows as u32,
        n_vhead: nvh as u32,
        n_khead: nkh as u32,
        head_k: hk as u32,
        head_v: hv as u32,
        eps: 1e-6,
        grouped_heads: false,
        src_stride: 0,
    }));

    let (rows, nh, hd, ds, ng) = (4usize, 8usize, 8usize, 16usize, 2usize);
    let mut c = Case::new("Mamba2");
    let x = c.input_f32(vec![rows, nh * hd], 114);
    let mb = c.input_f32(vec![rows, ng * ds], 115);
    let mc = c.input_f32(vec![rows, ng * ds], 116);
    let mdt = c.input_f32(vec![rows, nh], 117);
    let ma = c.weight(
        vec![nh],
        DType::F32,
        f32_bytes(&[-0.5, -1.0, -0.25, -1.5, -0.75, -2.0, -0.125, -0.5]),
    );
    let md = c.weight_f32(vec![nh], 118);
    let mdtb = c.weight_f32(vec![nh], 119);
    let mst = c.state(
        vec![nh * hd * ds],
        DType::F32,
        f32_bytes(&vals(126, nh * hd * ds)),
    );
    let mdst = c.output(vec![rows, nh * hd], DType::F32);
    v.push(c.push(Op::Mamba2 {
        x,
        b: mb,
        c: mc,
        dt: mdt,
        a: ma,
        d: md,
        dt_bias: mdtb,
        state: mst,
        dst: mdst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        d_state: ds as u32,
        n_group: ng as u32,
    }));

    let (rows, nvh, nkh, kd) = (4usize, 4usize, 4usize, 8usize);
    let mut c = Case::new("Kda");
    let q = c.input_f32(vec![rows, nkh * kd], 113);
    let kk = c.input_f32(vec![rows, nkh * kd], 114);
    let vv = c.input_f32(vec![rows, nvh * kd], 115);
    let b = c.input_f32(vec![rows, nvh], 116);
    let a = c.input_f32(vec![rows, nvh * kd], 117);
    let a_coef = c.weight(
        vec![nvh],
        DType::F32,
        f32_bytes(&[-0.5, -1.25, -0.0625, -2.0]),
    );
    let dt_bias = c.weight_f32(vec![nvh * kd], 118);
    let st = c.state(
        vec![nvh * kd * kd],
        DType::F32,
        f32_bytes(&vals(119, nvh * kd * kd)),
    );
    let dst = c.output(vec![rows, nvh * kd], DType::F32);
    v.push(c.push(Op::Kda {
        q,
        k: kk,
        v: vv,
        b,
        a,
        a_coef,
        dt_bias,
        state: st,
        dst,
        rows: rows as u32,
        n_vhead: nvh as u32,
        n_khead: nkh as u32,
        head_k: kd as u32,
        head_v: kd as u32,
        eps: 1e-5,
        gate_lower_bound: None,
        src_stride: 0,
    }));

    let mut c = Case::new("Kda lower bound");
    let q = c.input_f32(vec![rows, nkh * kd], 120);
    let kk = c.input_f32(vec![rows, nkh * kd], 121);
    let vv = c.input_f32(vec![rows, nvh * kd], 122);
    let b = c.input_f32(vec![rows, nvh], 123);
    let a = c.input_f32(vec![rows, nvh * kd], 124);
    let a_coef = c.weight(
        vec![nvh],
        DType::F32,
        f32_bytes(&[-0.5, -1.25, -0.0625, -2.0]),
    );
    let dt_bias = c.weight_f32(vec![nvh * kd], 125);
    let st = c.state(
        vec![nvh * kd * kd],
        DType::F32,
        f32_bytes(&vals(126, nvh * kd * kd)),
    );
    let dst = c.output(vec![rows, nvh * kd], DType::F32);
    v.push(c.push(Op::Kda {
        q,
        k: kk,
        v: vv,
        b,
        a,
        a_coef,
        dt_bias,
        state: st,
        dst,
        rows: rows as u32,
        n_vhead: nvh as u32,
        n_khead: nkh as u32,
        head_k: kd as u32,
        head_v: kd as u32,
        eps: 1e-5,
        gate_lower_bound: Some(-5.0),
        src_stride: 0,
    }));
    v
}

/// A MoE layer of `rows` tokens over `n_expert` experts of `dt`.
fn moe(name: &str, dt: DType, rows: usize, gating: MoeGating, variant: u8) -> Case {
    let (ne, n_expert, n_used, nff) = (256usize, 8usize, 3usize, 256usize);
    let mut c = Case::new(format!("MoeFfn {name} {dt:?} rows {rows}"));
    c.reference = matches!(dt, DType::F16 | DType::Bf16);
    let x = c.input_f32(vec![rows, ne], 120);
    let router = c.weight_f32(vec![n_expert, ne], 121);
    let gate = c.weight_q(dt, n_expert * nff, ne, 122);
    let up = c.weight_q(dt, n_expert * nff, ne, 123);
    let down = c.weight_q(dt, n_expert * ne, nff, 124);
    let exp_probs_b = (variant == 1).then(|| c.weight_f32(vec![n_expert], 125));
    let expert_ids = (variant == 2).then(|| {
        let ids: Vec<i32> = (0..rows * n_used)
            .map(|i| ((i * 5 + 1) % n_expert) as i32)
            .collect();
        c.input(vec![rows, n_used], DType::I32, i32_bytes(&ids))
    });
    let dst = c.output(vec![rows, ne], DType::F32);
    c.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: if variant == 3 { 1 } else { n_used as u32 },
        n_ff_exp: nff as u32,
        scale: 1.5,
        act: Activation::Silu,
        swiglu_clamp: None,
        gating,
        norm_w: variant != 3,
        weight_before: variant == 3,
        ep_band: None,
        exp_probs_b,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: if variant == 1 { 4 } else { 0 },
        n_expert_groups_used: if variant == 1 { 2 } else { 0 },
        expert_ids,
    })
}

/// The router's selection alone, for `rows` tokens over `n_expert` experts: the ids, and with
/// `biased` the selection bias, group-limited routing and the scores the experts were ranked by.
fn moe_route(name: &str, rows: usize, gating: MoeGating, biased: bool) -> Case {
    let (ne, n_expert, n_used) = (256usize, 8usize, 3usize);
    let mut c = Case::new(format!("MoeRoute {name} rows {rows}"));
    let x = c.input_f32(vec![rows, ne], 120);
    let router = c.weight_f32(vec![n_expert, ne], 121);
    let exp_probs_b = biased.then(|| c.weight_f32(vec![n_expert], 125));
    let dst_ids = c.output(vec![rows, n_used], DType::F32);
    let dst_scores = biased.then(|| c.output(vec![rows, n_expert], DType::F32));
    c.push(Op::MoeRoute {
        router_x: x,
        router,
        exp_probs_b,
        router_b: None,
        dst_ids,
        dst_scores,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        gating,
        n_expert_groups: if biased { 4 } else { 0 },
        n_expert_groups_used: if biased { 2 } else { 0 },
    })
}

/// [`moe`] on [`spiky_row`] activations (one block a row, row `r` taking pattern `r + 1`, so the
/// one-row case has a spike), through the expert banks' `Q8` route.
fn moe_spiky(dt: DType, rows: usize) -> Case {
    let mut c = moe("spiky", dt, rows, MoeGating::Softmax, 0);
    let xs: Vec<f32> = (0..rows).flat_map(|r| spiky_row(r + 1, 256)).collect();
    // The layer's input is the case's first bound tensor (`moe` binds it first).
    c.bound[0].1 = f32_bytes(&xs);
    c
}

fn moe_cases() -> Vec<Case> {
    let mut v = Vec::new();
    for dt in [DType::Q4K, DType::Q6K, DType::Q8_0, DType::Q5_0, DType::F16] {
        for rows in [1usize, 9] {
            v.push(moe("softmax", dt, rows, MoeGating::Softmax, 0));
        }
    }
    v.push(moe("grouped biased", DType::Q4K, 5, MoeGating::Sigmoid, 1));
    v.push(moe(
        "hash routed",
        DType::Q4K,
        5,
        MoeGating::SqrtSoftplus,
        2,
    ));
    v.push(moe("weight before", DType::Q4K, 5, MoeGating::Sigmoid, 3));
    let mut c = Case::new("MoeFfn ungated latent Q8_0 rows 5");
    let (rows, ne, r_ne, n_expert, n_used, nff) =
        (5usize, 256usize, 512usize, 8usize, 3usize, 256usize);
    let x = c.input_f32(vec![rows, ne], 130);
    let rx = c.input_f32(vec![rows, r_ne], 131);
    let router = c.weight_f32(vec![n_expert, r_ne], 132);
    let up = c.weight_q(DType::Q8_0, n_expert * nff, ne, 133);
    let down = c.weight_q(DType::Q8_0, n_expert * ne, nff, 134);
    let exp_probs_b = c.weight_f32(vec![n_expert], 135);
    let dst = c.output(vec![rows, ne], DType::F32);
    v.push(c.push(Op::MoeFfn {
        x,
        router_x: rx,
        router,
        gate_exps: up,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: true,
        router_ne: r_ne as u32,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.5,
        act: Activation::ReluSquared,
        swiglu_clamp: None,
        gating: MoeGating::Sigmoid,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: Some(exp_probs_b),
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        expert_ids: None,
    }));
    v.push(moe_route("softmax", 9, MoeGating::Softmax, false));
    v.push(moe_route("grouped biased", 5, MoeGating::Sigmoid, true));
    v.push(moe_spiky(DType::Q4K, 1));
    v.push(moe_spiky(DType::Q4K, 9));
    v.push(moe_spiky(DType::Q6K, 9));
    v.push(moe_spiky(DType::Q5K, 9));
    v.push(moe_spiky(DType::Q8_0, 9));
    v
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    v.extend(linear_cases());
    v.extend(spiky_linear_cases());
    v.extend(norm_cases());
    v.extend(rope_cases());
    v.extend(attention_cases());
    v.extend(kv_format_cases());
    v.extend(threshold_cases());
    v.extend(hyper_cases());
    v.extend(elementwise_cases());
    v.extend(recurrent_cases());
    v.extend(moe_cases());
    v
}

/// Every `Op` variant's name. The match is exhaustive, so a new variant does not compile until
/// it is named here, and [`every_op_variant_has_a_case`] then fails until a case runs it.
fn op_name(op: &Op) -> &'static str {
    match op {
        Op::ActQuant { .. } => "ActQuant",
        Op::RmsNorm { .. } => "RmsNorm",
        Op::RmsNormAdd { .. } => "RmsNormAdd",
        Op::LayerNorm { .. } => "LayerNorm",
        Op::Linear { .. } => "Linear",
        Op::Softmax { .. } => "Softmax",
        Op::QkNorm { .. } => "QkNorm",
        Op::GatedRmsNorm { .. } => "GatedRmsNorm",
        Op::Rope { .. } => "Rope",
        Op::QkNormRope { .. } => "QkNormRope",
        Op::WriteKv { .. } => "WriteKv",
        Op::Attention { .. } => "Attention",
        Op::MsaIndexer { .. } => "MsaIndexer",
        Op::MsaAttention { .. } => "MsaAttention",
        Op::Mla { .. } => "Mla",
        Op::TopkMask { .. } => "TopkMask",
        Op::HyperConnectMix { .. } => "HyperConnectMix",
        Op::HyperConnectPre { .. } => "HyperConnectPre",
        Op::HyperConnectPost { .. } => "HyperConnectPost",
        Op::HyperConnectPreGated { .. } => "HyperConnectPreGated",
        Op::HyperConnectPostGated { .. } => "HyperConnectPostGated",
        Op::HyperConnectMixIndep { .. } => "HyperConnectMixIndep",
        Op::HyperConnectPostIndep { .. } => "HyperConnectPostIndep",
        Op::Silu { .. } => "Silu",
        Op::Gelu { .. } => "Gelu",
        Op::GeluErf { .. } => "GeluErf",
        Op::AttnRes { .. } => "AttnRes",
        Op::ReluSquared { .. } => "ReluSquared",
        Op::Xielu { .. } => "Xielu",
        Op::GaussianTopk { .. } => "GaussianTopk",
        Op::MatchMagnitude { .. } => "MatchMagnitude",
        Op::AltupPredict { .. } => "AltupPredict",
        Op::PleGate { .. } => "PleGate",
        Op::IndexPool { .. } => "IndexPool",
        Op::IndexPoolSelect { .. } => "IndexPoolSelect",
        Op::CompressPool { .. } => "CompressPool",
        Op::LightningIndexer { .. } => "LightningIndexer",
        Op::LightningIndexerCand { .. } => "LightningIndexerCand",
        Op::GatedAct { .. } => "GatedAct",
        Op::GatedActFused { .. } => "GatedActFused",
        Op::Add { .. } => "Add",
        Op::AddBias { .. } => "AddBias",
        Op::Scale { .. } => "Scale",
        Op::MulVec { .. } => "MulVec",
        Op::Hadamard { .. } => "Hadamard",
        Op::HadamardPerm { .. } => "HadamardPerm",
        Op::AttnTemp { .. } => "AttnTemp",
        Op::Ssmax { .. } => "Ssmax",
        Op::Softcap { .. } => "Softcap",
        Op::Argmax { .. } => "Argmax",
        Op::ArgmaxProb { .. } => "ArgmaxProb",
        Op::Penalties { .. } => "Penalties",
        Op::Sample { .. } => "Sample",
        Op::EbSample { .. } => "EbSample",
        Op::ExpSparseSoft { .. } => "ExpSparseSoft",
        Op::SoftmaxLinear { .. } => "SoftmaxLinear",
        Op::EmbedGather { .. } => "EmbedGather",
        Op::GatherI32 { .. } => "GatherI32",
        Op::GatherRows { .. } => "GatherRows",
        Op::Copy { .. } => "Copy",
        Op::CopyStrided { .. } => "CopyStrided",
        Op::MoeFfn { .. } => "MoeFfn",
        Op::MoeRoute { .. } => "MoeRoute",
        Op::Conv1dSilu { .. } => "Conv1dSilu",
        Op::ShortConv { .. } => "ShortConv",
        Op::HeadGate { .. } => "HeadGate",
        Op::DeltaNet { .. } => "DeltaNet",
        Op::Kda { .. } => "Kda",
        Op::Mamba2 { .. } => "Mamba2",
        Op::MoeSharedExpertAdd { .. } => "MoeSharedExpertAdd",
    }
}

/// The number of `Op` variants [`op_name`] names (keep in step with it: a variant named there
/// but not counted here fails [`every_op_variant_has_a_case`]).
const OP_VARIANTS: usize = 70;

#[test]
fn every_op_variant_has_a_case() {
    let covered: BTreeSet<&str> = cases()
        .iter()
        .flat_map(|c| c.g.ops.iter().map(op_name).collect::<Vec<_>>())
        .collect();
    assert_eq!(
        covered.len(),
        OP_VARIANTS,
        "ops with a case: {covered:?}; every Op variant needs one"
    );
}

// ─── the expected values ───────────────────────────────────────────────────────────────────────

/// One hash per case, the same on every system (see the module doc for how to bless).
const EXPECTED: &[(&str, u64)] = &[
    ("Linear F32 m1 512x20", 0x9bc620ce57a46553),
    ("Linear F32 m5 512x20", 0xf1b6e36149436862),
    ("Linear F32 m19 512x20", 0x9b04ff36b51e4db3),
    ("Linear F16 m1 512x20", 0x9bc620ce57a46553),
    ("Linear F16 m5 512x20", 0xf1b6e36149436862),
    ("Linear F16 m19 512x20", 0x9b04ff36b51e4db3),
    ("Linear Bf16 m1 512x20", 0xa8bf39953ab73edc),
    ("Linear Bf16 m5 512x20", 0xe4f54f8117bc677f),
    ("Linear Bf16 m19 512x20", 0xcaca98e08bc93da8),
    ("Linear Q4_0 m1 512x20", 0xaa9f0a7d10821c9f),
    ("Linear Q4_0 m5 512x20", 0xa3c847d48987e746),
    ("Linear Q4_0 m19 512x20", 0x3fd2d25993b6dc59),
    ("Linear Q4_1 m1 512x20", 0x5e836b3f81dfa063),
    ("Linear Q4_1 m5 512x20", 0x5dc50dc116f70ea2),
    ("Linear Q4_1 m19 512x20", 0xf9367a4f0b44a639),
    ("Linear Q5_0 m1 512x20", 0x1d17eae010dbd8ef),
    ("Linear Q5_0 m5 512x20", 0x61963be281a50e90),
    ("Linear Q5_0 m19 512x20", 0xa450c643bc4dc7cf),
    ("Linear Q5_1 m1 512x20", 0x1312972c947eab02),
    ("Linear Q5_1 m5 512x20", 0x2e110ea6f98042cd),
    ("Linear Q5_1 m19 512x20", 0x66ea04da73e73eaf),
    ("Linear Q8_0 m1 512x20", 0x5852cad945b1f7be),
    ("Linear Q8_0 m5 512x20", 0xa97911fb71e0fec7),
    ("Linear Q8_0 m19 512x20", 0xf90cfcadfec6d8fb),
    ("Linear Q2K m1 512x20", 0x95f353407d1da31d),
    ("Linear Q2K m5 512x20", 0xf3c06cb571b53190),
    ("Linear Q2K m19 512x20", 0xd5e96513490969a9),
    ("Linear Q3K m1 512x20", 0xc7fcb54c71979266),
    ("Linear Q3K m5 512x20", 0xb0ec286e62073852),
    ("Linear Q3K m19 512x20", 0xcf439f7b63762188),
    ("Linear Q4K m1 512x20", 0xf18c010a28093ef5),
    ("Linear Q4K m5 512x20", 0x04b15bc606080d59),
    ("Linear Q4K m19 512x20", 0xbbf5ce68650ba354),
    ("Linear Q5K m1 512x20", 0x6f645eb5eefbb5e2),
    ("Linear Q5K m5 512x20", 0x425f81db401559bc),
    ("Linear Q5K m19 512x20", 0xf73288e2011a180a),
    ("Linear Q6K m1 512x20", 0x01060ffbc70a307c),
    ("Linear Q6K m5 512x20", 0xfc80821f5a47d6a6),
    ("Linear Q6K m19 512x20", 0x9cff473aa5b8c2c9),
    ("Linear Iq1S m1 512x20", 0x37cfa83bd91943d7),
    ("Linear Iq1S m5 512x20", 0xa1c31f3a735f8a3c),
    ("Linear Iq1S m19 512x20", 0x50f021f3aa7b2fb7),
    ("Linear Iq1M m1 512x20", 0xd201886b8658ef23),
    ("Linear Iq1M m5 512x20", 0x72b8777fcefb8e4f),
    ("Linear Iq1M m19 512x20", 0x6c73a1edb8b6edd0),
    ("Linear Iq2Xxs m1 512x20", 0x574451d3a3484add),
    ("Linear Iq2Xxs m5 512x20", 0x1c5037c8f20ed514),
    ("Linear Iq2Xxs m19 512x20", 0xa69a781a823c27db),
    ("Linear Iq2Xs m1 512x20", 0x8a9b174d7196c67f),
    ("Linear Iq2Xs m5 512x20", 0x742edbc64c18ed84),
    ("Linear Iq2Xs m19 512x20", 0x961a868748a1508f),
    ("Linear Iq2S m1 512x20", 0x0d18f7eaaf5bfe74),
    ("Linear Iq2S m5 512x20", 0x53378e603f96e54b),
    ("Linear Iq2S m19 512x20", 0x6df993dcf2030c53),
    ("Linear Iq3Xxs m1 512x20", 0xb76e5837282c39f7),
    ("Linear Iq3Xxs m5 512x20", 0x6ebbd89675dbf8ec),
    ("Linear Iq3Xxs m19 512x20", 0xa0c8ea53a427415b),
    ("Linear Iq3S m1 512x20", 0x0d437a9d8e25e57d),
    ("Linear Iq3S m5 512x20", 0x5b7f1131a5600cdc),
    ("Linear Iq3S m19 512x20", 0x9347d8f38b62107c),
    ("Linear Iq4Nl m1 512x20", 0xcb80e89281791958),
    ("Linear Iq4Nl m5 512x20", 0x4886cf06352cf5ce),
    ("Linear Iq4Nl m19 512x20", 0x301b59661990184c),
    ("Linear Iq4Xs m1 512x20", 0xadd7b5a51147745d),
    ("Linear Iq4Xs m5 512x20", 0xa534bcd0904a9890),
    ("Linear Iq4Xs m19 512x20", 0xd653f47cebfba801),
    ("Linear Tq1_0 m1 512x20", 0x00a608b358a4e8e5),
    ("Linear Tq1_0 m5 512x20", 0x8bc465f51234ed32),
    ("Linear Tq1_0 m19 512x20", 0x94008c290a176cf1),
    ("Linear Tq2_0 m1 512x20", 0x93e548e9678e9779),
    ("Linear Tq2_0 m5 512x20", 0xf4ee3e6ae1636620),
    ("Linear Tq2_0 m19 512x20", 0x6545134e48179edd),
    ("Linear Q2_0 m1 512x20", 0x66f5485e80bb28fe),
    ("Linear Q2_0 m5 512x20", 0x7e503aef301d3428),
    ("Linear Q2_0 m19 512x20", 0x45062cc4ba51d9bb),
    ("Linear Pq2_0 m1 512x20", 0xccf0527289ef297b),
    ("Linear Pq2_0 m5 512x20", 0x6b02629f86fbf76e),
    ("Linear Pq2_0 m19 512x20", 0x3c170fde8439c1c9),
    ("Linear Ptq1_0 m1 512x20", 0x01968d70614baa42),
    ("Linear Ptq1_0 m5 512x20", 0xf5fc5bf6a52a416a),
    ("Linear Ptq1_0 m19 512x20", 0xbf24e15720f1d47b),
    ("Linear Q1_0 m1 512x20", 0xbdaf24e7a13112f2),
    ("Linear Q1_0 m5 512x20", 0xf70729c964698bcc),
    ("Linear Q1_0 m19 512x20", 0xa15c5d9d075c510f),
    ("Linear Pq1_0 m1 512x20", 0x5d06f1a386071a78),
    ("Linear Pq1_0 m5 512x20", 0x8197ede159a28771),
    ("Linear Pq1_0 m19 512x20", 0x1e9e9ccca694063b),
    ("Linear Mxfp4 m1 512x20", 0x9873f84287a3a8da),
    ("Linear Mxfp4 m5 512x20", 0x8d1c47e5ba21b683),
    ("Linear Mxfp4 m19 512x20", 0x72dffb5f3abf5dd1),
    ("Linear Nvfp4 m1 512x20", 0x6115a1b7df8013a2),
    ("Linear Nvfp4 m5 512x20", 0x235bdd8141f9659b),
    ("Linear Nvfp4 m19 512x20", 0x484aa5514624f005),
    ("Linear Q8_0 m1 96x20", 0xe0899134ede65230),
    ("Linear Q8_0 m19 96x20", 0xdd970b1827d0ea00),
    ("Linear Q4K m5 512x20 reference", 0x9b5f3f511bad7f45),
    ("Linear Q8_0 m5 512x20 reference", 0x5d2958f17c07a5f1),
    ("ActQuant", 0x0c4050558f44d6f6),
    ("RmsNorm", 0x27121e3fae28e214),
    ("RmsNormAdd", 0x9bca04ac6e03aa27),
    ("LayerNorm", 0xefe36c726570d899),
    ("Softmax", 0xea3fd54682dce4c2),
    ("Softmax scale_buf", 0xaa76483c15872190),
    ("QkNorm", 0xd257c6a2316b8ea6),
    ("QkNorm weightless", 0x4aefce10428cf55d),
    ("GatedRmsNorm", 0xee6286db5a123b76),
    ("Rope norm", 0x2f416992ea273de9),
    ("Rope neox partial", 0xdbe59d464b5c63cb),
    ("Rope freq_factors backward", 0x7535a997b2dbaaa8),
    ("QkNormRope", 0x40608ad480df62e1),
    ("Attention causal f16", 0x2ddf4eac99b6bdf8),
    ("Attention decode f32", 0xd8e66c5574bc0e1d),
    ("Attention window q4_0 kv", 0x573a8ad55fac6f70),
    ("Attention sinks key_bias", 0x99db266e7d4a5969),
    ("Attention symmetric window f16", 0x2006df1a93d0e3f7),
    ("Attention bidirectional alibi f16", 0x427adee105183070),
    ("Attention comp segment", 0xd06093c9b9126d06),
    ("WriteKv F16", 0x9251f37837f52d3f),
    ("WriteKv F16 width 61", 0xdc0f7d67cec92a2d),
    ("WriteKv Q4_0", 0x4f536590c43efedc),
    ("Mla", 0x555b78feb583f984),
    ("Mla with sinks", 0x8a649d531d4d1565),
    ("LightningIndexer TopkMask", 0x0ec80ae09928fb74),
    ("LightningIndexerCand source consumer", 0x077b466a44ed1132),
    ("KV F32 write and attend", 0x094d8912d2db3f8d),
    ("KV F16 write and attend", 0xea88366b6189a0a9),
    ("KV Bf16 write and attend", 0x880d37e4101d5a1b),
    ("KV Q8_0 write and attend", 0x93ad98142cd777ee),
    ("KV Q4_0 write and attend", 0xc65665a1b22b10fa),
    ("KV Q4_1 write and attend", 0x3af6531a77ec0857),
    ("KV Q5_0 write and attend", 0x74825214e6d58771),
    ("KV Q5_1 write and attend", 0x20053a0dd59b5f6c),
    ("KV Iq4Nl write and attend", 0x358daa018bdbe1c5),
    ("KV Turbo2 write and attend", 0xacec32ac5e7e7c93),
    ("KV Turbo3 write and attend", 0xc3c637601e8e40d1),
    ("KV Turbo4 write and attend", 0xd50dc492f7158232),
    ("Linear Q4K m1 512x1024", 0x6574d4b7dcc95f0a),
    ("Attention decode f16, deep prefix", 0x86f55bcb60383105),
    (
        "Attention decode f16, widened deep prefix",
        0xec81141f8d5312f9,
    ),
    ("LightningIndexer, several score tasks", 0x187bcf7e94afe7b1),
    (
        "LightningIndexer, score tasks sized by the thread count",
        0x330843f98d8ad3dc,
    ),
    ("HyperConnectMix", 0xffbe691ade250168),
    ("HyperConnectMix head", 0xebc31bdf6121f4a3),
    ("HyperConnectPre", 0x408fe1ed03183ef2),
    ("HyperConnectPost", 0x80b00d97e9ab8a99),
    ("HyperConnectPreGated", 0x4bd2eed2366360ba),
    ("HyperConnectPostGated", 0xc76345fe2fa03e04),
    ("HyperConnectMixIndep", 0xa5ea265cee2743c9),
    ("HyperConnectPostIndep", 0xd0b34d3e4532343f),
    ("Silu", 0x0316bcb0a8d52f1a),
    ("Gelu", 0xe43699e28aad7cea),
    ("GeluErf", 0x11f2a822ee386075),
    ("ReluSquared", 0x388bf93c00686d5b),
    ("Xielu", 0x020ba56f5da5201b),
    ("AttnRes", 0x3320f28892fdece1),
    ("PleGate", 0xf9db39d1015d06fa),
    ("PleGate copysign", 0xc0851e69141aa383),
    ("PleGate hc_scale valid", 0xef3b73dadf4eb00e),
    ("IndexPool and Select", 0x28208ebddd1a8714),
    ("CompressPool", 0x02de0a1248a5cb3b),
    ("GatherRows", 0xd292f25f2bdda8ee),
    ("GatedAct Silu clamp None", 0x67bb2a472166fa61),
    ("GatedActFused Silu clamp None", 0x8d679af4a925e4f1),
    ("GatedAct Gelu clamp None", 0xbd3f026033bd8826),
    ("GatedActFused Gelu clamp None", 0x537a5b2f6d653d31),
    ("GatedAct GeluErf clamp None", 0x6fd53a3275f2d516),
    ("GatedActFused GeluErf clamp None", 0x5602c9165e377ca8),
    ("GatedAct Sigmoid clamp None", 0xa752fbcd42b5ece6),
    ("GatedActFused Sigmoid clamp None", 0x69a6198ddd0fea5a),
    ("GatedAct ReluSquared clamp None", 0x2e7d5acb5eaa6c21),
    ("GatedActFused ReluSquared clamp None", 0xd7fde7a36512dee7),
    (
        "GatedAct Situ { beta: 20.0, linear_beta: 30.0 } clamp None",
        0x584402542d62463f,
    ),
    (
        "GatedActFused Situ { beta: 20.0, linear_beta: 30.0 } clamp None",
        0xec6585817635caae,
    ),
    (
        "GatedAct Situ { beta: 20.0, linear_beta: 0.0 } clamp None",
        0x3ab1222e59a53574,
    ),
    (
        "GatedActFused Situ { beta: 20.0, linear_beta: 0.0 } clamp None",
        0x9f539c66dc32ad09,
    ),
    ("GatedAct Silu clamp Some(1.5)", 0xef63310dc5ea2c83),
    ("GatedActFused Silu clamp Some(1.5)", 0x50676ff33695f14a),
    ("Add AddBias Scale MulVec Softcap", 0xdf94bc9ec1d50176),
    (
        "GaussianTopk MatchMagnitude AltupPredict",
        0x90af48e0d3530957,
    ),
    ("Hadamard", 0x01df3643d8cd9a5c),
    ("HadamardPerm", 0x94237cbdb73a229d),
    ("HeadGate MoeSharedExpertAdd", 0xe7739c400283a04b),
    ("AttnTemp", 0x0f5b92be7fb74f97),
    ("Ssmax", 0xb78c16b2dfc0d44c),
    ("MsaIndexer MsaAttention", 0xeabc9ed35abcd496),
    ("Argmax ArgmaxProb Sample", 0xd1d986129922ec54),
    ("Penalties", 0x47e3f7e6e5f95284),
    ("EbSample", 0x52be3df08df96efd),
    ("ExpSparseSoft", 0x803ebce5e26729c6),
    ("SoftmaxLinear", 0x48b873188367defe),
    ("EmbedGather F32", 0x19fc8dbe6d6a31f0),
    ("EmbedGather Q4K", 0x92c4163a7ea78169),
    ("EmbedGather Q8_0", 0xa84e5c4eb092a6b9),
    ("GatherI32 Copy CopyStrided", 0xd1399384859a0a91),
    ("Conv1dSilu", 0x0352fc2a7484d21a),
    ("Conv1dSilu bias", 0xe0a38dab14e749e4),
    ("ShortConv", 0x67a6bd345ba46fa4),
    ("DeltaNet", 0x2f0a40475d4b4085),
    ("Kda", 0x3b9cfa2fac71b305),
    ("Kda lower bound", 0xc4dcdc82735c1f58),
    ("Mamba2", 0xa9517ce0eb380e3c),
    ("MoeFfn softmax Q4K rows 1", 0x1d2a2edb4078ed10),
    ("MoeFfn softmax Q4K rows 9", 0x7dbc267c9f2ef97c),
    ("MoeFfn softmax Q6K rows 1", 0xfd869ffe8d226e93),
    ("MoeFfn softmax Q6K rows 9", 0x0804efa239fe3838),
    ("MoeFfn softmax Q8_0 rows 1", 0xa2ea513858997419),
    ("MoeFfn softmax Q8_0 rows 9", 0xf18bdb7f12b96ab3),
    ("MoeFfn softmax Q5_0 rows 1", 0xa6222d3ef4e12f54),
    ("MoeFfn softmax Q5_0 rows 9", 0xf274033123784d70),
    ("MoeFfn softmax F16 rows 1", 0x7ada78c4c40cc59d),
    ("MoeFfn softmax F16 rows 9", 0x975c267fd160643e),
    ("MoeFfn grouped biased Q4K rows 5", 0x10423bc2d8e420c5),
    ("MoeFfn hash routed Q4K rows 5", 0x187b3a67fc5c9f74),
    ("MoeFfn weight before Q4K rows 5", 0x900aebc15c5f130a),
    ("MoeFfn ungated latent Q8_0 rows 5", 0xb305abd485723f13),
    ("MoeRoute softmax rows 9", 0xf53a2f7458baa5a4),
    ("MoeRoute grouped biased rows 5", 0x5cdbb9b7690ae42f),
    ("Linear spiky Q8_0 m1 2048x20", 0x40f8b4137666ffa0),
    ("Linear spiky Q8_0 m5 2048x20", 0x2cd687dc906069cd),
    ("Linear spiky Q8_0 m19 2048x20", 0x7bd1efa8a4761e11),
    ("Linear spiky Q2K m1 2048x20", 0xf6a57637771b38fd),
    ("Linear spiky Q2K m5 2048x20", 0xe1aba5d8f30dfa02),
    ("Linear spiky Q2K m19 2048x20", 0x029bcd428eee348d),
    ("Linear spiky Q3K m1 2048x20", 0xfd4ea2d127dba5e1),
    ("Linear spiky Q3K m5 2048x20", 0xa19b7e08a0105a61),
    ("Linear spiky Q3K m19 2048x20", 0x4c01e6beb4501263),
    ("Linear spiky Q4K m1 2048x20", 0xf70c14002b9cb703),
    ("Linear spiky Q4K m5 2048x20", 0x43ed01d564835580),
    ("Linear spiky Q4K m19 2048x20", 0xc2bec0e54bcb7017),
    ("Linear spiky Q5K m1 2048x20", 0x7e1a7ef2e5a582df),
    ("Linear spiky Q5K m5 2048x20", 0x2f0491aad9181277),
    ("Linear spiky Q5K m19 2048x20", 0xb22b4e8b02a2ae6a),
    ("Linear spiky Q6K m1 2048x20", 0x417e374fdaa356f6),
    ("Linear spiky Q6K m5 2048x20", 0x1c07fb95f87f85a1),
    ("Linear spiky Q6K m19 2048x20", 0xfcac95ccc0a55536),
    ("Linear spiky Iq1S m1 2048x20", 0xe5bbd9ca8de1bf3f),
    ("Linear spiky Iq1S m5 2048x20", 0x304c03d16cb34269),
    ("Linear spiky Iq1S m19 2048x20", 0xec4da9138e935cde),
    ("Linear spiky Iq1M m1 2048x20", 0x5821199a71e8fcb0),
    ("Linear spiky Iq1M m5 2048x20", 0x58ea59c623ec61e8),
    ("Linear spiky Iq1M m19 2048x20", 0x941c47e9bc2df9a1),
    ("Linear spiky Iq2Xxs m1 2048x20", 0x8d168bedc22f9a30),
    ("Linear spiky Iq2Xxs m5 2048x20", 0xbfb0a7f3c796773c),
    ("Linear spiky Iq2Xxs m19 2048x20", 0x90ce408837e1396e),
    ("Linear spiky Iq2Xs m1 2048x20", 0x8ca9c6bb8a1edbba),
    ("Linear spiky Iq2Xs m5 2048x20", 0xc4d777fa3f234846),
    ("Linear spiky Iq2Xs m19 2048x20", 0x8feb44204f4d0c19),
    ("Linear spiky Iq2S m1 2048x20", 0x17fd468283b0fcbc),
    ("Linear spiky Iq2S m5 2048x20", 0xa8f89a402432f477),
    ("Linear spiky Iq2S m19 2048x20", 0xb296454308c0c894),
    ("Linear spiky Iq3Xxs m1 2048x20", 0x85558358df003261),
    ("Linear spiky Iq3Xxs m5 2048x20", 0xc54d2656b8ec3b1a),
    ("Linear spiky Iq3Xxs m19 2048x20", 0x7a0ab86fbdcaa96e),
    ("Linear spiky Iq3S m1 2048x20", 0x932f4a6fcbebb571),
    ("Linear spiky Iq3S m5 2048x20", 0x0b48f2ddc5802f5a),
    ("Linear spiky Iq3S m19 2048x20", 0x3d6644a122ac789d),
    ("Linear spiky Iq4Xs m1 2048x20", 0xaaf4758a5ee8edf1),
    ("Linear spiky Iq4Xs m5 2048x20", 0x35409e9c3dfaa5dc),
    ("Linear spiky Iq4Xs m19 2048x20", 0xa8ef0a52333b3848),
    ("Linear spiky Tq1_0 m1 2048x20", 0x042c500c0185e8e6),
    ("Linear spiky Tq1_0 m5 2048x20", 0x1873b7fec8495ff0),
    ("Linear spiky Tq1_0 m19 2048x20", 0xe032ca3b24e2cccb),
    ("Linear spiky Tq2_0 m1 2048x20", 0x4e80f8113381b3e2),
    ("Linear spiky Tq2_0 m5 2048x20", 0xcf6b12c6b8bff7e4),
    ("Linear spiky Tq2_0 m19 2048x20", 0x852341c157b979ff),
    ("Linear spiky Q4_0 m5 2048x20", 0xf181a6b0696a2c5b),
    ("Linear spiky Q5_0 m5 2048x20", 0x819334608ef82ad6),
    ("MoeFfn spiky Q4K rows 1", 0x4af77004ed01ec62),
    ("MoeFfn spiky Q4K rows 9", 0x3ebab35b901e370a),
    ("MoeFfn spiky Q6K rows 9", 0x1cc32f28e1efc6e5),
    ("MoeFfn spiky Q5K rows 9", 0x5c65cc5affb55a8d),
    ("MoeFfn spiky Q8_0 rows 9", 0xfe1f98233dede073),
];

/// Every case gives its one checked-in hash at every tier this CPU has and at every thread
/// count. Turns red when a tier, a thread count or the pool's chunking changes a bit, or when
/// a case's value moved.
#[test]
fn every_op_gives_its_one_hash_at_every_tier_and_thread_count() {
    let _guard = simd::SimdTierGuard::new();
    let bless = infr_testkit::switch("INFR_OP_HASH_BLESS", std::env::var_os("INFR_OP_HASH_BLESS"))
        == Some(true);
    let tiers: Vec<SimdTier> = SimdTier::ALL
        .into_iter()
        .filter(|t| t.supported())
        .collect();
    let lacking: Vec<&str> = SimdTier::ALL
        .into_iter()
        .filter(|t| !t.supported())
        .map(|t| t.name())
        .collect();
    let mut threads = THREADS.to_vec();
    let par = std::thread::available_parallelism().map_or(1, |n| n.get());
    if !threads.contains(&par) {
        threads.push(par);
    }
    let cases = cases();
    let mut names = BTreeSet::new();
    let mut failures = Vec::new();
    let mut table = String::new();
    let mut pooled_cases = 0;
    for case in &cases {
        assert!(
            names.insert(case.name.clone()),
            "two cases named {}",
            case.name
        );
        let mut seen: Option<u64> = None;
        let mut pooled = false;
        for &t in &tiers {
            for &n in &threads {
                let (h, nonzero, p) = run(case, t, n);
                pooled |= p;
                assert!(
                    nonzero,
                    "{}: every hashed output is zero, the case is vacuous",
                    case.name
                );
                match seen {
                    None => seen = Some(h),
                    Some(s) if s != h => failures.push(format!(
                        "{}: {:#018x} at {} with {n} threads, {s:#018x} at the first run",
                        case.name,
                        h,
                        t.name()
                    )),
                    Some(_) => {}
                }
            }
        }
        pooled_cases += pooled as usize;
        let h = seen.unwrap();
        writeln!(table, "    ({:?}, {h:#018x}),", case.name).expect("String write");
        if !bless {
            match EXPECTED.iter().find(|(n, _)| *n == case.name) {
                Some(&(_, want)) if want == h => {}
                Some(&(_, want)) => {
                    failures.push(format!("{}: {h:#018x}, expected {want:#018x}", case.name))
                }
                None => failures.push(format!("{}: {h:#018x}, no expected value", case.name)),
            }
        }
    }
    // The thread counts reached the ops: most cases ran on a pool of the requested size.
    assert!(
        pooled_cases * 2 > cases.len(),
        "only {pooled_cases} cases built a pool"
    );
    if bless {
        println!("tiers {tiers:?}, threads {threads:?}; lacking {lacking:?}\n{table}");
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(
        EXPECTED.iter().all(|(n, _)| names.contains(*n)),
        "an expected value names no case"
    );
}
