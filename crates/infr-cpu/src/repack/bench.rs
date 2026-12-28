//! The packed VNNI GEMM's time per super-block per token as a group's reduction grows: an
//! `#[ignore]`d test that prints a table, run by hand on an AVX-512 VNNI host:
//!
//! ```text
//! cargo test --release -p infr-cpu --lib repack::bench -- --ignored --nocapture
//! ```
//!
//! One thread runs [`q4k_gemm_group_out`] and [`q6k_gemm_group_out`] over one 8-row group of
//! `nb` super-blocks and [`TOKENS`] tokens, at every [`PackedTile`] width. Each tile reads the
//! whole group again, so once the group and a tile's activations outgrow L1d the group comes
//! from L2 every tile: the rise in time per super-block per token as `nb` grows is what splitting
//! the reduction to an L1-sized chunk could win back, and the widths' ratios show
//! what each format and `nb` gains from a wider tile ([`DEFAULT_PACKED_TILE`]).
//! [`every_tile_width_gives_the_single_token_bits`] shows every width gives the same bits.
//!
//! The rounds interleave every case so drift lands on all of them, a first round is discarded
//! as warm-up, and the table reports each case's median. Every output line starts with
//! [`PREFIX`]. The test asserts nothing about speed.

// Test-only (`repack.rs` declares it under `cfg(test)`); the attribute also tells
// `infr-core/tests/no_bare_print.rs`, which scans a file down to its first one.
#[cfg(test)]
use super::*;
use crate::quant::{Q8, quantize_q8};
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::{Duration, Instant};

/// The start of every line this bench prints.
const PREFIX: &str = "gbench:";

/// Tokens per call: a multiple of every timed tile width, so no width runs a remainder pass
/// and the per-token figures compare like with like.
const TOKENS: usize = 96;

/// Super-blocks in the group's reduction (`in_f / 256`): from a small MoE expert's `ffn_down`
/// past a 32B dense model's `ffn_down`, through the projections of the models between.
const NBS: [usize; 14] = [3, 4, 8, 10, 12, 16, 24, 32, 40, 48, 56, 64, 80, 100];

/// Timed rounds after the warm-up round; the table reports the median.
const ROUNDS: usize = 15;

/// The least time one sample takes: calls repeat until a narrowest-width call reaches it.
const SAMPLE: Duration = Duration::from_millis(20);

/// The widths timed, the narrowest first: every ratio is taken against it.
const TILES: [PackedTile; 3] = PackedTile::ALL;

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
        let w = crate::synth::synth_weights(dt, 8, in_f, 0x5e4b, &[(1.0, 1.0), (0.5, 2.0)]);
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
        Self {
            q6,
            nb,
            q4k,
            q6k,
            q8s,
        }
    }

    /// One production call over every token, `tile` tokens a pass.
    fn run(&self, tile: PackedTile, out: &mut [f32]) {
        let o = GemmOut::o_major(out, self.q8s.len());
        let (nb, q8s) = (self.nb, &self.q8s[..]);
        // SAFETY: callers check AVX-512BW and VNNI; `out` holds the group's `[8, tokens]` block.
        unsafe {
            if self.q6 {
                q6k_gemm_group_out(&self.q6k, nb, q8s, o, 0, tile)
            } else {
                q4k_gemm_group_out(&self.q4k, nb, q8s, o, 0, tile)
            }
        }
    }

    /// Each token's eight sums from a one-token pass of its own, stored as [`Case::run`] stores.
    fn one_token_each(&self) -> Vec<f32> {
        let n = self.q8s.len();
        let mut out = vec![0f32; 8 * n];
        let o = GemmOut::o_major(&mut out, n);
        for (r, q8) in self.q8s.iter().enumerate() {
            // SAFETY: callers check AVX-512BW and VNNI; one thread writes `out`, which holds the
            // group's `[8, n]` block.
            unsafe {
                let [s] = if self.q6 {
                    q6k_gemm_tile::<1>(&self.q6k, self.nb, [q8])
                } else {
                    q4k_gemm_tile::<1>(&self.q4k, self.nb, [q8])
                };
                o.store8(0, r, s);
            }
        }
        out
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

/// Every tile width gives every token the bits of a one-token pass of its own, at every token
/// count up to past two of the widest tiles, so every width runs whole tiles and every remainder
/// width: a token's sums never depend on which other tokens share its pass.
#[test]
fn every_tile_width_gives_the_single_token_bits() {
    if !has_vnni() {
        infr_testkit::note_skip(&"every_tile_width_gives_the_single_token_bits: no AVX-512 VNNI");
        return;
    }
    for q6 in [false, true] {
        for n in 1..=2 * MAX_TILE_TOKENS + 1 {
            let case = Case::new(q6, 3, n);
            let want = case.one_token_each();
            for tile in TILES {
                let mut got = vec![f32::NAN; 8 * n];
                case.run(tile, &mut got);
                for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "q6 {q6}, tile {tile}, {n} tokens: row {}, token {}",
                        k / n,
                        k % n
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "a benchmark: run in release, by hand"]
fn packed_gemm_time_by_reduction_length() {
    if !has_vnni() {
        infr_testkit::note_skip(&"packed_gemm_time_by_reduction_length: no AVX-512 VNNI");
        return;
    }
    let cases: Vec<Case> = [false, true]
        .into_iter()
        .flat_map(|q6| NBS.map(|nb| Case::new(q6, nb, TOKENS)))
        .collect();
    let mut out = vec![0f32; 8 * TOKENS];
    // Calls per sample, per case: enough for a narrowest-width call to take `SAMPLE`.
    let reps: Vec<u32> = cases
        .iter()
        .map(|c| {
            let t0 = Instant::now();
            let mut n = 0u32;
            while t0.elapsed() < SAMPLE {
                c.run(TILES[0], &mut out);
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
    // One time column per width, then each wider width's time over the narrowest's.
    let mut head = format!(
        "{:<4} {:>3} {:>9} {:>9}",
        "fmt", "nb", "group KiB", "+tile KiB"
    );
    for t in TILES {
        write!(head, " {:>8}", format!("tile {t}")).expect("String write");
    }
    for t in &TILES[1..] {
        write!(head, " {:>7}", format!("{t}/{}", TILES[0])).expect("String write");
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
        let with_tile = group + TILES[0].tokens() * case.nb * case.q8_bytes_per_sb();
        let mut line = format!(
            "{:<4} {:>3} {:>9.1} {:>9.1}",
            if case.q6 { "q6k" } else { "q4k" },
            case.nb,
            group as f64 / 1024.0,
            with_tile as f64 / 1024.0,
        );
        for m in &med {
            write!(line, " {m:>8.3}").expect("String write");
        }
        for m in &med[1..] {
            write!(line, " {:>7.3}", m / med[0]).expect("String write");
        }
        println!("{PREFIX} {line}");
    }
}
