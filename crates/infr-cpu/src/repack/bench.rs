//! The packed VNNI GEMM's time per super-block per token as a group's reduction grows: an
//! `#[ignore]`d test that prints a table, run by hand on an AVX-512 VNNI host:
//!
//! ```text
//! cargo test --release -p infr-cpu --lib repack::bench -- --ignored --nocapture
//! ```
//!
//! One thread runs [`q4k_gemm_group_out`] and [`q6k_gemm_group_out`] over one 8-row group of
//! `nb` super-blocks and [`TOKENS`] tokens. Each tile of [`TILE_TOKENS`] tokens reads the whole
//! group again, so once the group and a tile's activations outgrow L1d the group comes from L2
//! every tile: the rise in time per super-block per token as `nb` grows is what splitting the
//! reduction to an L1-sized chunk could win back (plan 21, S4). The same loop with 6- and
//! 8-token tiles ([`q4k_tiled`], [`q6k_tiled`]) shows what a wider tile, which reads the group
//! fewer times, buys instead; [`tile_size_does_not_change_the_bits`] shows it gives the same
//! bits.
//!
//! The rounds interleave every case so drift lands on all of them, a first round is discarded
//! as warm-up, and the table reports each case's median. Every output line starts with
//! [`PREFIX`]. The test asserts nothing about speed.

// Test-only (`repack.rs` declares it under `cfg(test)`); the attribute also tells
// `infr-core/tests/no_bare_print.rs`, which scans a file down to its first one.
#[cfg(test)]
use super::*;
use crate::quant::{quantize_q8, Q8};
use std::hint::black_box;
use std::time::{Duration, Instant};

/// The start of every line this bench prints.
const PREFIX: &str = "gbench:";

/// Tokens per call: a multiple of every timed tile size, so no tile size runs a remainder of
/// one-token passes (each of which reads the whole group for a single token) and the per-token
/// figures compare like with like. The production loop handles a remainder; this bench does
/// not time one.
const TOKENS: usize = 96;

/// Super-blocks in the group's reduction (`in_f / 256`).
const NBS: [usize; 7] = [4, 8, 12, 16, 24, 32, 48];

/// Timed rounds after the warm-up round; the table reports the median.
const ROUNDS: usize = 15;

/// The least time one sample takes: calls repeat until a production-tile call reaches it.
const SAMPLE: Duration = Duration::from_millis(20);

/// The tile sizes timed: the production [`TILE_TOKENS`] first, then the wider candidates.
const TILES: [usize; 3] = [TILE_TOKENS, 6, 8];

/// [`q4k_gemm_group_out`]'s loop with `T`-token tiles in place of [`TILE_TOKENS`].
///
/// # Safety
/// As [`q4k_gemm_group_out`].
#[target_feature(enable = "avx512bw,avx512vnni")]
unsafe fn q4k_tiled<const T: usize>(
    pg: &Q4kPackGroup,
    nb: usize,
    q8s: &[Q8],
    out: GemmOut<'_>,
    o0: usize,
) {
    let mut r = 0;
    while r + T <= q8s.len() {
        let sums = q4k_gemm_tile::<T>(pg, nb, std::array::from_fn(|t| &q8s[r + t]));
        for (t, s) in sums.into_iter().enumerate() {
            out.store8(o0, r + t, s);
        }
        r += T;
    }
    for (rr, q8) in q8s.iter().enumerate().skip(r) {
        let [s] = q4k_gemm_tile::<1>(pg, nb, [q8]);
        out.store8(o0, rr, s);
    }
}

/// [`q6k_gemm_group_out`]'s loop with `T`-token tiles in place of [`TILE_TOKENS`].
///
/// # Safety
/// As [`q6k_gemm_group_out`].
#[target_feature(enable = "avx512bw,avx512vnni")]
unsafe fn q6k_tiled<const T: usize>(
    pg: &Q6kPackGroup,
    nb: usize,
    q8s: &[Q8],
    out: GemmOut<'_>,
    o0: usize,
) {
    let mut r = 0;
    while r + T <= q8s.len() {
        let sums = q6k_gemm_tile::<T>(pg, nb, std::array::from_fn(|t| &q8s[r + t]));
        for (t, s) in sums.into_iter().enumerate() {
            out.store8(o0, r + t, s);
        }
        r += T;
    }
    for (rr, q8) in q8s.iter().enumerate().skip(r) {
        let [s] = q6k_gemm_tile::<1>(pg, nb, [q8]);
        out.store8(o0, rr, s);
    }
}

/// One packed group of `nb` super-blocks and its activations.
struct Case {
    q6: bool,
    nb: usize,
    q4k: Q4kPackGroup,
    q6k: Q6kPackGroup,
    q8s: Vec<Q8>,
}

impl Case {
    fn new(q6: bool, nb: usize, tokens: usize) -> Self {
        let in_f = nb * 256;
        let dt = if q6 { DType::Q6K } else { DType::Q4K };
        let w = crate::test_util::synth_weights(dt, 8, in_f, 0x5e4b, &[(1.0, 1.0), (0.5, 2.0)]);
        let bpr = w.len() / 8;
        let rows = std::array::from_fn(|i| &w[i * bpr..(i + 1) * bpr]);
        let mut q4k = Q4kPackGroup::default();
        let mut q6k = Q6kPackGroup::default();
        // SAFETY: callers check AVX-512 VNNI, which implies AVX2.
        unsafe {
            if q6 {
                q6k_pack_group_into(&mut q6k, rows, nb);
            } else {
                q4k_pack_group_into(&mut q4k, dt, rows, nb);
            }
        }
        let q8s = (0..tokens)
            .map(|r| {
                let x: Vec<f32> = (0..in_f)
                    .map(|i| ((i * 29 + r * 7) % 97) as f32 / 13.0 - 3.6875)
                    .collect();
                quantize_q8(&x)
            })
            .collect();
        Case {
            q6,
            nb,
            q4k,
            q6k,
            q8s,
        }
    }

    /// One call over every token with `tile`-token tiles; [`TILE_TOKENS`] is the production kernel
    /// itself.
    fn run(&self, tile: usize, out: &mut [f32]) {
        let o = GemmOut::o_major(out, self.q8s.len());
        let (nb, q8s) = (self.nb, &self.q8s[..]);
        // SAFETY: callers check AVX-512BW and VNNI; `out` holds the group's `[8, tokens]` block.
        unsafe {
            match (self.q6, tile) {
                (false, TILE_TOKENS) => q4k_gemm_group_out(&self.q4k, nb, q8s, o, 0),
                (false, 6) => q4k_tiled::<6>(&self.q4k, nb, q8s, o, 0),
                (false, 8) => q4k_tiled::<8>(&self.q4k, nb, q8s, o, 0),
                (true, TILE_TOKENS) => q6k_gemm_group_out(&self.q6k, nb, q8s, o, 0),
                (true, 6) => q6k_tiled::<6>(&self.q6k, nb, q8s, o, 0),
                (true, 8) => q6k_tiled::<8>(&self.q6k, nb, q8s, o, 0),
                _ => unreachable!("no {tile}-token tile"),
            }
        }
    }

    /// The activation bytes one token holds per super-block, read off its [`Q8`]: `qs`, `d`,
    /// `bsums` and `bsums16`, the arrays the packed GEMM reads.
    fn q8_bytes_per_sb(&self) -> usize {
        let q = &self.q8s[0];
        let bytes = q.qs.len() + 4 * (q.d.len() + q.bsums.len() + q.bsums16.len());
        bytes / self.nb
    }

    /// The group's packed bytes.
    fn group_bytes(&self) -> usize {
        let dt = if self.q6 { DType::Q6K } else { DType::Q4K };
        packed_group_bytes(dt, self.nb)
    }
}

fn has_vnni() -> bool {
    is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni")
}

/// The 6- and 8-token tiles give every token the same bits as the production kernel's 4-token
/// tiles: a token's sums never depend on which other tokens share its tile, nor on whether it
/// falls in the remainder that runs one token at a time.
#[test]
fn tile_size_does_not_change_the_bits() {
    if !has_vnni() {
        eprintln!("SKIP tile_size_does_not_change_the_bits: no AVX-512 VNNI");
        return;
    }
    // A token count no timed tile size divides, so every one runs a remainder too.
    const N: usize = 23;
    for q6 in [false, true] {
        let case = Case::new(q6, 3, N);
        let mut want = vec![0f32; 8 * N];
        case.run(TILE_TOKENS, &mut want);
        for tile in TILES.into_iter().skip(1) {
            let mut got = vec![f32::NAN; 8 * N];
            case.run(tile, &mut got);
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "q6 {q6}, tile {tile}: row {}, token {}",
                    k / N,
                    k % N
                );
            }
        }
    }
}

#[test]
#[ignore = "a benchmark: run in release, by hand"]
fn packed_gemm_time_by_reduction_length() {
    if !has_vnni() {
        eprintln!("SKIP packed_gemm_time_by_reduction_length: no AVX-512 VNNI");
        return;
    }
    let cases: Vec<Case> = [false, true]
        .into_iter()
        .flat_map(|q6| NBS.map(|nb| Case::new(q6, nb, TOKENS)))
        .collect();
    let mut out = vec![0f32; 8 * TOKENS];
    // Calls per sample, per case: enough for a production-tile call to take `SAMPLE`.
    let reps: Vec<u32> = cases
        .iter()
        .map(|c| {
            let t0 = Instant::now();
            let mut n = 0u32;
            while t0.elapsed() < SAMPLE {
                c.run(TILE_TOKENS, &mut out);
                n += 1;
            }
            n
        })
        .collect();
    let mut samples: Vec<[Vec<f64>; TILES.len()]> = cases
        .iter()
        .map(|_| std::array::from_fn(|_| Vec::with_capacity(ROUNDS)))
        .collect();
    for round in 0..=ROUNDS {
        for (c, case) in cases.iter().enumerate() {
            for (k, &tile) in TILES.iter().enumerate() {
                let t0 = Instant::now();
                for _ in 0..reps[c] {
                    case.run(tile, &mut out);
                    black_box(&mut out);
                }
                let ns = t0.elapsed().as_secs_f64() * 1e9 / reps[c] as f64;
                // Round 0 is the warm-up.
                if round > 0 {
                    samples[c][k].push(ns / (TOKENS * case.nb) as f64);
                }
            }
        }
    }
    // libtest prints `test <name> ... ` without a newline when output is not captured: end
    // that line first, so the header starts one of its own and `grep '^gbench:'` finds it.
    println!();
    println!(
        "{PREFIX} one thread, one 8-row group, {TOKENS} tokens, median of {ROUNDS} interleaved \
         rounds after one warm-up; ns per super-block per token"
    );
    // One time column per tile size, then each wider tile's time over the production tile's.
    let mut head = format!(
        "{:<4} {:>3} {:>9} {:>9}",
        "fmt", "nb", "group KiB", "+tile KiB"
    );
    for t in TILES {
        head += &format!(" {:>8}", format!("tile {t}"));
    }
    for t in &TILES[1..] {
        head += &format!(" {:>7}", format!("{t}/{TILE_TOKENS}"));
    }
    println!("{PREFIX} {head}");
    for (c, case) in cases.iter().enumerate() {
        let med: Vec<f64> = samples[c]
            .iter_mut()
            .map(|s| {
                s.sort_by(f64::total_cmp);
                s[s.len() / 2]
            })
            .collect();
        let group = case.group_bytes();
        let with_tile = group + TILE_TOKENS * case.nb * case.q8_bytes_per_sb();
        let mut line = format!(
            "{:<4} {:>3} {:>9.1} {:>9.1}",
            if case.q6 { "q6k" } else { "q4k" },
            case.nb,
            group as f64 / 1024.0,
            with_tile as f64 / 1024.0,
        );
        for m in &med {
            line += &format!(" {m:>8.3}");
        }
        for m in &med[1..] {
            line += &format!(" {:>7.3}", m / med[0]);
        }
        println!("{PREFIX} {line}");
    }
}
