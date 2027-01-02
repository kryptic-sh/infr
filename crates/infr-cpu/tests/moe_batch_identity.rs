//! Prefill `Op::MoeFfn` against decode `Op::MoeFfn`, bit for bit, on every expert bank format.
//!
//! The CPU backend feeds a quantized expert bank (Q4_K, Q5_K, Q6_K and Q8_0 at a 256-multiple
//! width; Q8_0 and Q5_0 at a 32-multiple one) int8 activations at every row count: each row
//! quantized on its own, then the bank's expert kernels over the bucket of rows routed to each
//! expert: per-row kernels, the Q4_K and 32-block 8-row tiles, on AVX-512 VNNI hosts the packed
//! Q5_K/Q6_K GEMM above its token threshold and, for a fused Q4_K gate/up bank, the cached packed
//! groups. A chunked prefill is the same computation as one position per graph (and as the decode
//! steps after it) only if every one of those routes gives a row the bits it gets alone. This
//! file pins that through the public op: one `execute` over `R` rows against `R` executes of one
//! row each, on the same bytes, at every SIMD tier the host has (`kernels.cpu.max_tier`) and
//! uncapped, and in reference mode (f32 activations at every row count). The production batch
//! also runs with its expert GEMMs cache blocked (`kernels.cpu.moe_blocking`) at forced sizes
//! small enough that every route holding rows splits its buckets into token blocks, and its tasks
//! claimed largest bucket first, against the same one-row runs; each bank whose format has such a
//! route at some tier of the host must have run blocked (`CpuBackend::moe_blocked_tasks`).
//!
//! It also checks that one row really takes the int8 path: on a quantized bank the one-row
//! production output differs from the one-row reference output, and on a bank with no int8
//! kernel (Q2_K, F16) it equals it.
//!
//! The ceiling is process-wide, so each bank's test holds a lock while it runs (one test per
//! bank, so nextest runs the banks in parallel processes).
//!
//! What it cannot see: a wrong sparse-part add (`Q8::hi`, `kernels::vec_dot_hi`) in the expert
//! GEMM. The one-row runs and the unblocked batch take the same `moe::expert_gemm_range` add,
//! and the blocked batch adds it after its blocked dense part the same way, so a fault there
//! moves every side alike.
//! `moe::gemm::tests::expert_gemm_range_matches_the_single_token_kernels_bitwise` catches it (its
//! rows split, and it holds the GEMM to the one-row kernel plus `vec_dot_hi`), and `op_hashes`'
//! spiky `MoeFfn` cases pin the value across tiers, thread counts and systems.
//!
//! Run: `cargo nextest run -p infr-cpu --test moe_batch_identity`

use std::sync::Arc;

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::config::Config;
use infr_core::graph::{Activation, Graph, MoeGating, Op};
use infr_core::simd::{self, SimdTier};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_cpu::CpuBackend;

/// Experts, experts per row, and the row counts a batch runs at: a pair, a few rows (every
/// bucket under the packed Q6_K threshold or near it), and enough that buckets pass each packed
/// threshold and the 4-token GEMM tile with tails.
const N_EXPERT: usize = 8;
const N_USED: usize = 3;
const ROWS: [usize; 3] = [2, 5, 29];

/// One bank configuration.
struct Bank {
    name: &'static str,
    dt: DType,
    router: DType,
    fused: bool,
    ne: usize,
    nff: usize,
    /// Whether production quantizes this bank's activations to int8.
    int8: bool,
}

fn banks() -> Vec<Bank> {
    let b = |name, dt, router, fused, ne, nff, int8| Bank {
        name,
        dt,
        router,
        fused,
        ne,
        nff,
        int8,
    };
    vec![
        b("Q4_K", DType::Q4K, DType::F32, false, 256, 256, true),
        b(
            "Q4_K fused gate/up",
            DType::Q4K,
            DType::F32,
            true,
            256,
            256,
            true,
        ),
        b("Q5_K", DType::Q5K, DType::F32, false, 256, 512, true),
        b("Q6_K", DType::Q6K, DType::F32, false, 512, 256, true),
        b("Q8_0", DType::Q8_0, DType::F32, false, 256, 256, true),
        b(
            "Q8_0 32-block",
            DType::Q8_0,
            DType::F32,
            false,
            288,
            96,
            true,
        ),
        b("Q5_0", DType::Q5_0, DType::F32, false, 256, 288, true),
        b(
            "Q4_K, Q8_0 router",
            DType::Q4K,
            DType::Q8_0,
            false,
            256,
            256,
            true,
        ),
        b("Q2_K", DType::Q2K, DType::F32, false, 256, 256, false),
        b("F16", DType::F16, DType::F32, false, 64, 96, false),
    ]
}

/// Element `i` of stream `seed`: a multiple of 2^-9 in about [-2, 2), from integers only.
fn val(seed: u64, i: usize) -> f32 {
    let h = (i as u64 + 1)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(seed.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    let h = (h ^ (h >> 29)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((h >> 40) % 2048) as f32 / 512.0 - 2.0
}

fn weight_bytes(dt: DType, n: usize, seed: u32) -> Vec<u8> {
    match dt {
        DType::F32 => (0..n)
            .flat_map(|i| (val(seed as u64, i) / 16.0).to_le_bytes())
            .collect(),
        DType::F16 => (0..n)
            .flat_map(|i| half::f16::from_f32(val(seed as u64, i) / 16.0).to_le_bytes())
            .collect(),
        _ => infr_testkit::synth_weight(dt, n, seed),
    }
}

/// The op over `rows` rows of `x` (row-major, `ne` wide), on `be`.
fn run(be: &CpuBackend, bank: &Bank, x: &[f32], rows: usize) -> Vec<f32> {
    let (ne, nff) = (bank.ne, bank.nff);
    let mut g = Graph::new();
    let xin = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![N_EXPERT, ne], bank.router));
    let gu_rows = if bank.fused { 2 * nff } else { nff };
    let gate = g.weight(TensorDesc::new(vec![N_EXPERT, gu_rows, ne], bank.dt));
    let up = g.weight(TensorDesc::new(vec![N_EXPERT, nff, ne], bank.dt));
    let down = g.weight(TensorDesc::new(vec![N_EXPERT, ne, nff], bank.dt));
    let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x: xin,
        router_x: xin,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: bank.fused,
        ungated: false,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: Activation::Silu,
        swiglu_clamp: None,
        gating: MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        expert_ids: None,
    });
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bound = [
        (xin, x_bytes, BufferUsage::Activations),
        (
            router,
            weight_bytes(bank.router, N_EXPERT * ne, 31),
            BufferUsage::Weights,
        ),
        (
            gate,
            weight_bytes(bank.dt, N_EXPERT * gu_rows * ne, 32),
            BufferUsage::Weights,
        ),
        (
            up,
            weight_bytes(bank.dt, N_EXPERT * nff * ne, 33),
            BufferUsage::Weights,
        ),
        (
            down,
            weight_bytes(bank.dt, N_EXPERT * ne * nff, 34),
            BufferUsage::Weights,
        ),
    ];
    let plan = be.compile(&g).expect("compile");
    let mut bufs = Vec::new();
    for (id, bytes, usage) in bound {
        let b = be.alloc(bytes.len(), usage).expect("alloc");
        be.upload(b.as_ref(), &bytes).expect("upload");
        bufs.push((id, b));
    }
    let out = be
        .alloc(rows * ne * 4, BufferUsage::Readback)
        .expect("alloc out");
    let mut binds = Bindings::new();
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    binds.bind(dst, out.as_ref());
    be.execute(plan.as_ref(), &binds).expect("execute");
    let mut o = vec![0u8; rows * ne * 4];
    be.download(out.as_ref(), &mut o).expect("download");
    o.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Whether the forced blocking must run blocked on `bank` at some tier this host has: where its
/// format has a route that holds rows (the packed GEMM at AVX-512 VNNI, the decode-once kernels
/// at AVX2), which the 32-element Q8_0 bank, the float bank and the bank with no int8 kernel do
/// not have, and nowhere off x86-64.
fn blocks_somewhere(bank: &Bank) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        match bank.name {
            "Q5_K" => SimdTier::Avx512Vnni.supported(),
            "Q8_0 32-block" | "Q2_K" | "F16" => false,
            _ => SimdTier::Avx2.supported(),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = bank;
        false
    }
}

/// The forced expert GEMM blocking the production batch also runs at (with its tasks claimed
/// largest bucket first): rows a task holds, and tokens a block, both below the buckets the
/// larger row counts give.
const BLOCKED: (usize, usize) = (16, 3);

/// A backend at `tier` (`None`: no ceiling, the uncapped interpreter), in reference mode or not,
/// with the [`BLOCKED`] expert blocking forced or not.
fn backend(tier: Option<SimdTier>, reference: bool, blocked: bool) -> CpuBackend {
    let mut cfg = Config::default();
    cfg.kernels.cpu.max_tier = tier;
    cfg.kernels.cpu.reference = reference;
    if blocked {
        cfg.kernels.cpu.prefill_rows = Some(BLOCKED.0);
        cfg.kernels.cpu.prefill_tokens = Some(BLOCKED.1);
        cfg.kernels.cpu.moe_blocking = true;
        cfg.kernels.cpu.moe_largest_first = true;
    }
    let be = CpuBackend::new_with(Arc::new(cfg));
    assert_eq!(simd::active(), tier.unwrap_or_else(SimdTier::best));
    be
}

/// Each row of an `R`-row `Op::MoeFfn` equals that row run alone, bit for bit, on the bank named
/// `name` ([`banks`]; one test each below), at every tier the host has and uncapped, in
/// production (unblocked and with the [`BLOCKED`] expert blocking) and in reference mode; and one
/// row takes int8 activations exactly where a batch does. Turns red if a row's activations are
/// quantized with anything but their own scale, if an expert kernel's per-row result depends on
/// its bucket's size, tile or token block, or if one row and several take different activation
/// paths.
fn prefill_moe_matches_one_row_moe_bitwise(name: &str) {
    let _guard = simd::SimdTierGuard::new();
    let bank = banks()
        .into_iter()
        .find(|b| b.name == name)
        .unwrap_or_else(|| panic!("no bank {name}"));
    let mut tiers: Vec<Option<SimdTier>> = SimdTier::ALL
        .into_iter()
        .filter(|t| t.supported())
        .map(Some)
        .collect();
    tiers.push(None);
    let mut checked = 0usize;
    let mut failures = Vec::new();
    let rmax = *ROWS.iter().max().unwrap();
    let x: Vec<f32> = (0..rmax * bank.ne).map(|i| val(7, i)).collect();
    let mut blocked_tasks = 0usize;
    for &tier in &tiers {
        let tname = tier.map_or("uncapped", |t| t.name());
        let mut alone = [Vec::new(), Vec::new()];
        for (k, reference, blocked) in [(0, false, false), (0, false, true), (1, true, false)] {
            let be = backend(tier, reference, blocked);
            if !blocked {
                alone[k] = (0..rmax)
                    .map(|r| run(&be, &bank, &x[r * bank.ne..(r + 1) * bank.ne], 1))
                    .collect::<Vec<_>>();
            }
            for &rows in &ROWS {
                let batch = run(&be, &bank, &x[..rows * bank.ne], rows);
                for (r, one) in alone[k][..rows].iter().enumerate() {
                    let got = &batch[r * bank.ne..(r + 1) * bank.ne];
                    let diff = got
                        .iter()
                        .zip(one)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    if let Some(i) = diff {
                        failures.push(format!(
                            "{} at {tname}{}: row {r} of {rows}, element {i}: {:e} in the \
                             batch, {:e} alone",
                            bank.name,
                            match (reference, blocked) {
                                (true, _) => " (reference)",
                                (false, true) => " (blocked)",
                                (false, false) => "",
                            },
                            got[i],
                            one[i]
                        ));
                    }
                    checked += 1;
                }
            }
            if blocked {
                blocked_tasks += be.moe_blocked_tasks();
            }
        }
        // One row is on the int8 path exactly where the format has one, and on x86_64 AVX-512+
        // production F16/Bf16 dots use 16-wide AVX-512F reductions rather than the
        // 8-lane reference order: production and reference differ there and match elsewhere.
        let same = alone[0] == alone[1];
        assert!(
            alone[0].iter().flatten().any(|v| *v != 0.0),
            "{}: the op wrote only zeros",
            bank.name
        );
        #[cfg(target_arch = "x86_64")]
        let avx512_float = matches!(bank.dt, DType::F16 | DType::Bf16)
            && tier.unwrap_or_else(SimdTier::best) >= SimdTier::Avx512;
        #[cfg(not(target_arch = "x86_64"))]
        let avx512_float = false;
        assert_eq!(
            !same,
            bank.int8 || avx512_float,
            "{} at {tname}: one-row production {} one-row reference",
            bank.name,
            if same { "equals" } else { "differs from" }
        );
    }
    assert_eq!(
        blocked_tasks > 0,
        blocks_somewhere(&bank),
        "{}: the forced blocking ran {blocked_tasks} tasks blocked",
        bank.name
    );
    assert!(
        failures.is_empty(),
        "{} rows differ from their one-row run:\n{}",
        failures.len(),
        failures.join("\n")
    );
    let per: usize = ROWS.iter().sum();
    assert_eq!(checked, tiers.len() * 3 * per);
}

/// One test per bank, so the banks run in parallel; [`BANK_TESTS`] lists the banks they cover.
macro_rules! bank_tests {
    ($($test:ident => $name:literal,)*) => {
        $(
            #[doc = concat!("[`prefill_moe_matches_one_row_moe_bitwise`] on the ", $name, " bank.")]
            #[test]
            fn $test() {
                prefill_moe_matches_one_row_moe_bitwise($name);
            }
        )*
        const BANK_TESTS: &[&str] = &[$($name),*];
    };
}

bank_tests! {
    prefill_moe_matches_one_row_moe_bitwise_q4_k => "Q4_K",
    prefill_moe_matches_one_row_moe_bitwise_q4_k_fused_gate_up => "Q4_K fused gate/up",
    prefill_moe_matches_one_row_moe_bitwise_q5_k => "Q5_K",
    prefill_moe_matches_one_row_moe_bitwise_q6_k => "Q6_K",
    prefill_moe_matches_one_row_moe_bitwise_q8_0 => "Q8_0",
    prefill_moe_matches_one_row_moe_bitwise_q8_0_32_block => "Q8_0 32-block",
    prefill_moe_matches_one_row_moe_bitwise_q5_0 => "Q5_0",
    prefill_moe_matches_one_row_moe_bitwise_q4_k_q8_0_router => "Q4_K, Q8_0 router",
    prefill_moe_matches_one_row_moe_bitwise_q2_k => "Q2_K",
    prefill_moe_matches_one_row_moe_bitwise_f16 => "F16",
}

/// Every bank in [`banks`] has exactly one test above, so a bank added to the list cannot go
/// unchecked.
#[test]
fn every_bank_has_one_test() {
    let names: Vec<&str> = banks().iter().map(|b| b.name).collect();
    assert_eq!(BANK_TESTS, names);
}

#[derive(Clone, Copy)]
enum SharedExpertMode {
    None,
    Ungated,
    Gated,
}

impl SharedExpertMode {
    const ALL: [Self; 3] = [Self::None, Self::Ungated, Self::Gated];

    fn label(self) -> &'static str {
        match self {
            Self::None => "gated MoeFfn",
            Self::Ungated => "gated MoeFfn + MoeSharedExpertAdd (ungated)",
            Self::Gated => "gated MoeFfn + MoeSharedExpertAdd (gated)",
        }
    }
}

/// Build and run `Op::MoeFfn` (optionally followed by a shared-expert `Op::Linear` and
/// `Op::MoeSharedExpertAdd` with or without a sigmoid gate) over `rows` rows on `be`.
fn run_moe_and_shared(
    be: &CpuBackend,
    bank: &Bank,
    mode: SharedExpertMode,
    x: &[f32],
    rows: usize,
) -> Vec<f32> {
    let (ne, nff) = (bank.ne, bank.nff);
    let mut g = Graph::new();
    let xin = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![N_EXPERT, ne], bank.router));
    let gu_rows = if bank.fused { 2 * nff } else { nff };
    let gate = g.weight(TensorDesc::new(vec![N_EXPERT, gu_rows, ne], bank.dt));
    let up = g.weight(TensorDesc::new(vec![N_EXPERT, nff, ne], bank.dt));
    let down = g.weight(TensorDesc::new(vec![N_EXPERT, ne, nff], bank.dt));
    let moe_dst = match mode {
        SharedExpertMode::None => g.output(TensorDesc::new(vec![rows, ne], DType::F32)),
        SharedExpertMode::Ungated | SharedExpertMode::Gated => {
            g.internal(TensorDesc::new(vec![rows, ne], DType::F32))
        }
    };
    g.push(Op::MoeFfn {
        x: xin,
        router_x: xin,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: bank.fused,
        ungated: false,
        router_ne: 0,
        dst: moe_dst,
        ne: ne as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: Activation::Silu,
        swiglu_clamp: None,
        gating: MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        expert_ids: None,
    });
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut bound: Vec<(TensorId, Vec<u8>, BufferUsage)> = vec![
        (xin, x_bytes, BufferUsage::Activations),
        (
            router,
            weight_bytes(bank.router, N_EXPERT * ne, 31),
            BufferUsage::Weights,
        ),
        (
            gate,
            weight_bytes(bank.dt, N_EXPERT * gu_rows * ne, 32),
            BufferUsage::Weights,
        ),
        (
            up,
            weight_bytes(bank.dt, N_EXPERT * nff * ne, 33),
            BufferUsage::Weights,
        ),
        (
            down,
            weight_bytes(bank.dt, N_EXPERT * ne * nff, 34),
            BufferUsage::Weights,
        ),
    ];

    let final_dst = match mode {
        SharedExpertMode::None => moe_dst,
        SharedExpertMode::Ungated | SharedExpertMode::Gated => {
            let sh_w = g.weight(TensorDesc::new(vec![ne, ne], bank.dt));
            let sh_out = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
            g.push(Op::Linear {
                x: xin,
                weight: sh_w,
                dst: sh_out,
                m: rows as u32,
                in_f: ne as u32,
                out_f: ne as u32,
                w_off: 0,
            });
            bound.push((
                sh_w,
                weight_bytes(bank.dt, ne * ne, 35),
                BufferUsage::Weights,
            ));

            let gate_out = if matches!(mode, SharedExpertMode::Gated) {
                let gw = g.weight(TensorDesc::new(vec![1, ne], DType::F32));
                let g_id = g.internal(TensorDesc::new(vec![rows, 1], DType::F32));
                g.push(Op::Linear {
                    x: xin,
                    weight: gw,
                    dst: g_id,
                    m: rows as u32,
                    in_f: ne as u32,
                    out_f: 1,
                    w_off: 0,
                });
                bound.push((gw, weight_bytes(DType::F32, ne, 36), BufferUsage::Weights));
                Some(g_id)
            } else {
                None
            };

            let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
            g.push(Op::MoeSharedExpertAdd {
                moe: moe_dst,
                shexp: sh_out,
                gate: gate_out,
                dst,
                rows: rows as u32,
                n: ne as u32,
            });
            dst
        }
    };

    let plan = be.compile(&g).expect("compile");
    let mut bufs = Vec::new();
    for (id, bytes, usage) in bound {
        let b = be.alloc(bytes.len(), usage).expect("alloc");
        be.upload(b.as_ref(), &bytes).expect("upload");
        bufs.push((id, b));
    }
    let out = be
        .alloc(rows * ne * 4, BufferUsage::Readback)
        .expect("alloc out");
    let mut binds = Bindings::new();
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    binds.bind(final_dst, out.as_ref());
    be.execute(plan.as_ref(), &binds).expect("execute");
    let mut o = vec![0u8; rows * ne * 4];
    be.download(out.as_ref(), &mut o).expect("download");
    o.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// `Op::MoeFfn` at `rows = 1, 4, 9` produces the exact same bits per row as running one row at
/// a time across quantized expert banks (`Q4_0`, `Q8_0` 256- and 32-block, `Q4_K` split and fused
/// gate/up, `Q6_K`) and thread counts (`1` vs `7`), covering both gated `Op::MoeFfn` and
/// shared-expert (`Op::MoeSharedExpertAdd`, gated and ungated) paths.
#[test]
fn moe_ffn_rows_match_one_row_across_dtypes_threads_and_shared_expert() {
    let _guard = simd::SimdTierGuard::new();
    let cases = [
        Bank {
            name: "Q4_0",
            dt: DType::Q4_0,
            router: DType::F32,
            fused: false,
            ne: 256,
            nff: 256,
            int8: false,
        },
        Bank {
            name: "Q8_0",
            dt: DType::Q8_0,
            router: DType::F32,
            fused: false,
            ne: 256,
            nff: 256,
            int8: true,
        },
        Bank {
            name: "Q8_0 32-block",
            dt: DType::Q8_0,
            router: DType::F32,
            fused: false,
            ne: 288,
            nff: 96,
            int8: true,
        },
        Bank {
            name: "Q4_K",
            dt: DType::Q4K,
            router: DType::F32,
            fused: false,
            ne: 256,
            nff: 256,
            int8: true,
        },
        Bank {
            name: "Q4_K fused gate/up",
            dt: DType::Q4K,
            router: DType::F32,
            fused: true,
            ne: 256,
            nff: 256,
            int8: true,
        },
        Bank {
            name: "Q6_K",
            dt: DType::Q6K,
            router: DType::F32,
            fused: false,
            ne: 256,
            nff: 256,
            int8: true,
        },
    ];
    let row_counts = [1usize, 4, 9];
    let rmax = *row_counts.iter().max().unwrap();

    for bank in &cases {
        let x: Vec<f32> = (0..rmax * bank.ne).map(|i| val(13, i)).collect();
        for mode in SharedExpertMode::ALL {
            let single_pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("1-thread pool");
            let single_be = CpuBackend::new_with(Arc::new(Config::default()));
            let alone: Vec<Vec<f32>> = single_pool.install(|| {
                (0..rmax)
                    .map(|r| {
                        run_moe_and_shared(
                            &single_be,
                            bank,
                            mode,
                            &x[r * bank.ne..(r + 1) * bank.ne],
                            1,
                        )
                    })
                    .collect()
            });
            assert!(
                alone.iter().flatten().any(|&v| v != 0.0)
                    && alone.iter().flatten().all(|v| v.is_finite()),
                "{} ({}): unexpected baseline output",
                bank.name,
                mode.label()
            );

            for threads in [1usize, 7] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("rayon pool");
                let be = CpuBackend::new_with(Arc::new(Config::default()));
                pool.install(|| {
                    for &rows in &row_counts {
                        let got = run_moe_and_shared(&be, bank, mode, &x[..rows * bank.ne], rows);
                        assert_eq!(
                            be.pool_threads(),
                            Some(threads),
                            "{} ({}) rows={rows} threads={threads}: pool size mismatch",
                            bank.name,
                            mode.label()
                        );
                        for (r, want) in alone[..rows].iter().enumerate() {
                            let row_got = &got[r * bank.ne..(r + 1) * bank.ne];
                            for (c, (&g, &w)) in row_got.iter().zip(want).enumerate() {
                                assert_eq!(
                                    g.to_bits(),
                                    w.to_bits(),
                                    "{} ({}) rows={rows} threads={threads} row={r} col={c}: \
                                     got {g:e} ({:#010x}) != alone {w:e} ({:#010x})",
                                    bank.name,
                                    mode.label(),
                                    g.to_bits(),
                                    w.to_bits()
                                );
                            }
                        }
                    }
                });
            }
        }
    }
}
