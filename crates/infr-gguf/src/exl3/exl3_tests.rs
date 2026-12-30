//! The EXL3 dequant against an independent pack, hand-built tiles, known codebook values and a
//! dense reference, then against tensors dumped from ExLlamaV3 (`scripts/exl3_dump_tensors.py`).

use super::*;
use crate::Gguf;
use serde_json::Value;
use std::path::PathBuf;

/// xorshift64 from rngr, with the test's own draw helpers.
struct Rng(rngr::XorShift64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(rngr::XorShift64::new(seed))
    }
    fn u16(&mut self) -> u16 {
        (self.0.next_u64() >> 24) as u16
    }
    /// A uniform value in `[-1, 1)` with a few bits of exponent spread, as scale vectors have.
    fn unit(&mut self) -> f32 {
        let m = self.0.next_f32();
        (2.0 * m - 1.0) * [0.25, 1.0, 4.0][(self.0.next_u64() >> 60) as usize % 3]
    }
}

fn random_tile(rng: &mut Rng, bits: usize) -> Vec<u16> {
    (0..tile_words(bits)).map(|_| rng.u16()).collect()
}

/// `pack` of trellis.py, bit by bit: window `i` contributes its low `bits` bits at ring positions
/// `[i * bits, (i + 1) * bits)`, MSB first, and the ring is cut into 32-bit words (ring bit 0 the
/// MSB of word 0) stored as two `u16`s, low half first. Deliberately not the shifts and word
/// reads `unpack_tile` uses.
fn pack_tile(windows: &[u16; TILE_ELEMS], bits: usize) -> Vec<u16> {
    let mut ring = vec![0u8; TILE_ELEMS * bits];
    for (i, &w) in windows.iter().enumerate() {
        for b in 0..bits {
            ring[i * bits + b] = ((w >> (bits - 1 - b)) & 1) as u8;
        }
    }
    let mut out = Vec::new();
    for word in ring.chunks(32) {
        let v = word.iter().fold(0u32, |acc, &b| acc << 1 | u32::from(b));
        out.push(v as u16);
        out.push((v >> 16) as u16);
    }
    out
}

fn le_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect()
}

#[test]
fn the_tile_order_is_a_permutation_with_known_entries() {
    let mut seen = [false; TILE_ELEMS];
    for &e in &TILE_PERM {
        assert!(!std::mem::replace(&mut seen[e], true), "{e} appears twice");
    }
    // Position i = 8 t + j: t picks the column and row pair, j the offsets of 1, 8 and 8 more.
    for (i, want) in [
        (0, 0),
        (1, 16),
        (2, 8 * 16),
        (4, 8),
        (8, 2 * 16),
        (32, 1),
        (255, 255),
    ] {
        assert_eq!(TILE_PERM[i], want, "position {i}");
    }
}

#[test]
fn a_hand_built_k1_tile_shows_the_wrap_at_position_zero() {
    // One ring bit set, ring bit 0 (the MSB of word 0, so the u16 pair (0, 0x8000)). Position i's
    // window ends at ring bit i + 1 and is 16 bits wide, so for i < 16 it reaches back past the
    // start of the ring and bit 0 lands at window bit i (counted from the LSB). Position 0's
    // window is ring bits 241..=255 and 0: bit 0 is its LSB.
    let mut tile = vec![0u16; tile_words(1)];
    tile[1] = 0x8000;
    let got = unpack_tile(&tile, 1);
    for (i, &w) in got.iter().enumerate() {
        let want = if i < 16 { 1u16 << i } else { 0 };
        assert_eq!(w, want, "position {i}");
    }
}

#[test]
fn a_hand_built_k3_tile_shows_the_wrap_at_both_ends_of_the_ring() {
    // The last ring bit (767) set: the LSB of word 23, the u16 pair (1, 0) at 46 and 47. The
    // window of position i is ring bits [3 i - 13, 3 i + 3) mod 768, MSB first, so the bit sits
    // at window position 12 - 3 i from the MSB for i = 0..=4 (wrapping past the end), and in the
    // last window (i = 255, bits 752..=767) as its LSB.
    let mut tile = vec![0u16; tile_words(3)];
    tile[46] = 1;
    let got = unpack_tile(&tile, 3);
    let mut want = [0u16; TILE_ELEMS];
    for (i, w) in [(0, 8), (1, 64), (2, 512), (3, 4096), (4, 32768), (255, 1)] {
        want[i] = w;
    }
    assert_eq!(got, want);
}

#[test]
fn unpack_inverts_an_independent_pack_for_every_bit_width() {
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);
    for bits in BITS {
        for _ in 0..8 {
            // Every bit pattern is a valid tile, and its windows are tail-biting by
            // construction, so packing them again must give the stored words back.
            let tile = random_tile(&mut rng, bits);
            let windows = unpack_tile(&tile, bits);
            assert_eq!(pack_tile(&windows, bits), tile, "K={bits}");
            // The other direction, from arbitrary words: only each window's low `bits` bits are
            // the position's own, and those must survive.
            let mut words = [0u16; TILE_ELEMS];
            words.iter_mut().for_each(|w| *w = rng.u16());
            let back = unpack_tile(&pack_tile(&words, bits), bits);
            let mask = (1u16 << bits) - 1;
            for (i, (&b, &w)) in back.iter().zip(&words).enumerate() {
                assert_eq!(b & mask, w & mask, "K={bits} position {i}");
            }
        }
    }
}

#[test]
fn a_size_that_overflows_is_refused_not_wrapped() {
    let big = 1usize << (usize::BITS / 2 + 3);
    let e = dequant_exl3_rotated(&[], big, big, 3)
        .unwrap_err()
        .to_string();
    assert!(e.contains("overflows"), "{e}");
    let e = dequant_exl3(&[], &[], &[], big, big, 3)
        .unwrap_err()
        .to_string();
    assert!(e.contains("overflows"), "{e}");
}

#[test]
fn invalid_bits_dimensions_or_lengths_are_refused() {
    for bits in [0, 9] {
        let e = dequant_exl3_rotated(&[], 16, 16, bits)
            .unwrap_err()
            .to_string();
        assert!(e.contains("1..=8"), "{e}");
        let e = dequant_exl3(&[], &[], &[], 128, 128, bits)
            .unwrap_err()
            .to_string();
        assert!(e.contains("1..=8"), "{e}");
    }
    for (inf, outf) in [(0, 16), (16, 0), (17, 16)] {
        let e = dequant_exl3_rotated(&[], inf, outf, 3)
            .unwrap_err()
            .to_string();
        assert!(e.contains("multiple of 16"), "{e}");
    }
    for (inf, outf) in [(0, 128), (128, 0), (16, 128)] {
        let e = dequant_exl3(&[], &[], &[], inf, outf, 3)
            .unwrap_err()
            .to_string();
        assert!(e.contains("multiple of 128"), "{e}");
    }
    let e = dequant_exl3_rotated(&[0; 10], 16, 16, 3)
        .unwrap_err()
        .to_string();
    assert!(e.contains("96 bytes, got 10"), "{e}");

    let trellis = vec![0u8; (128 / 16) * (128 / 16) * tile_words(3) * 2];
    let ok = vec![0u8; 128 * 2];
    let bad = vec![0u8; 128 * 2 - 2];
    let e = dequant_exl3(&trellis, &bad, &ok, 128, 128, 3)
        .unwrap_err()
        .to_string();
    assert!(e.contains("EXL3 suh must hold 128 fp16 values"), "{e}");
    let e = dequant_exl3(&trellis, &ok, &bad, 128, 128, 3)
        .unwrap_err()
        .to_string();
    assert!(e.contains("EXL3 svh must hold 128 fp16 values"), "{e}");
}

#[test]
fn the_3inst_codebook_matches_the_reference_values() {
    // fp16 bit patterns of `decode(idx, "3inst")` in trellis.py, run on ExLlamaV3 v1.7.1's
    // checkout.
    for (idx, bits) in [
        (0x0000u16, 0x3a25u16),
        (0x0001, 0xbb5b),
        (0x0002, 0x3b74),
        (0x1234, 0xc066),
        (0x8000, 0xb7f8),
        (0xabcd, 0xb98e),
        (0xffff, 0xb110),
    ] {
        assert_eq!(codebook_3inst(idx).to_bits(), bits, "index {idx:#06x}");
    }
}

#[test]
fn the_butterfly_is_the_sylvester_hadamard() {
    // Column j of H± is e_j transformed; entry (i, j) is -1 where i & j has an odd bit count.
    for n in [2usize, 16, HADAMARD_BLOCK] {
        for j in 0..n {
            let mut col = vec![0f32; n];
            col[j] = 1.0;
            hadamard_block(&mut col);
            for (i, &v) in col.iter().enumerate() {
                let want = if (i & j).count_ones() % 2 == 1 {
                    -1.0
                } else {
                    1.0
                };
                assert_eq!(v, want, "n={n} entry ({i}, {j})");
            }
        }
    }
}

/// A random packed trellis of `tiles` tiles: the stored little-endian bytes.
fn random_trellis(rng: &mut Rng, tiles: usize, bits: usize) -> Vec<u8> {
    (0..tiles)
        .flat_map(|_| le_bytes(&random_tile(rng, bits)))
        .collect()
}

#[test]
fn the_rotated_weight_places_each_window_at_its_tile_element() {
    let mut rng = Rng::new(0xD1B5_4A32_D192_ED03);
    let (tk, tn, bits) = (2, 3, 5);
    let trellis = random_trellis(&mut rng, tk * tn, bits);
    let got = dequant_exl3_rotated(&trellis, tk * TILE, tn * TILE, bits).unwrap();
    for kt in 0..tk {
        for nt in 0..tn {
            let tile: Vec<u16> = trellis[(kt * tn + nt) * tile_words(bits) * 2..]
                [..tile_words(bits) * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect();
            let windows = unpack_tile(&tile, bits);
            for r in 0..TILE {
                for c in 0..TILE {
                    // The ring position holding row-major element r * 16 + c, found by search
                    // rather than by inverting the table the code indexes.
                    let i = TILE_PERM.iter().position(|&e| e == r * TILE + c).unwrap();
                    let want = codebook_3inst(windows[i]);
                    let at = (kt * TILE + r) * tn * TILE + nt * TILE + c;
                    assert_eq!(
                        got[at].to_bits(),
                        want.to_bits(),
                        "tile ({kt}, {nt}) ({r}, {c})"
                    );
                }
            }
        }
    }
}

// ─── the bound on the full weight ─────────────────────────────────────────────

/// fp16 unit roundoff, `2^-11`.
const U16: f64 = 1.0 / 2048.0;
/// f32 unit roundoff, `2^-24`.
const U32: f64 = 1.0 / 16_777_216.0;
/// The largest absolute error of rounding to fp16, which the relative bound misses below the
/// normal range: half the smallest subnormal, `2^-25`.
const ETA16: f64 = 1.0 / 33_554_432.0;

/// Higham's `γ_n = n u / (1 - n u)`: the relative error of any order of summing `n` terms.
fn gamma(n: usize, u: f64) -> f64 {
    let nu = n as f64 * u;
    nu / (1.0 - nu)
}

/// `|H|` applied to the rows of a matrix: every entry of the normalized Hadamard has magnitude
/// `1/sqrt(128)`, so each output is that times the sum of its block of 128 rows in the column.
fn abs_left(x: &[f64], out_features: usize) -> Vec<f64> {
    let c = 1.0 / (HADAMARD_BLOCK as f64).sqrt();
    let mut y = vec![0.0; x.len()];
    for (xb, yb) in x
        .chunks_exact(HADAMARD_BLOCK * out_features)
        .zip(y.chunks_exact_mut(HADAMARD_BLOCK * out_features))
    {
        for col in 0..out_features {
            let s: f64 = (0..HADAMARD_BLOCK)
                .map(|r| xb[r * out_features + col])
                .sum();
            for r in 0..HADAMARD_BLOCK {
                yb[r * out_features + col] = c * s;
            }
        }
    }
    y
}

/// `|H|` applied to the columns: the same, over each block of 128 columns of a row.
fn abs_right(x: &[f64], out_features: usize) -> Vec<f64> {
    let c = 1.0 / (HADAMARD_BLOCK as f64).sqrt();
    let mut y = vec![0.0; x.len()];
    for (xr, yr) in x
        .chunks_exact(out_features)
        .zip(y.chunks_exact_mut(out_features))
    {
        for (xb, yb) in xr
            .as_chunks::<HADAMARD_BLOCK>()
            .0
            .iter()
            .zip(yr.as_chunks_mut::<HADAMARD_BLOCK>().0.iter_mut())
        {
            yb.fill(c * xb.iter().sum::<f64>());
        }
    }
    y
}

fn abs_rows(x: &[f64], scale: &[f32], out_features: usize) -> Vec<f64> {
    x.chunks_exact(out_features)
        .zip(scale)
        .flat_map(|(r, &s)| r.iter().map(move |&v| v * f64::from(s).abs()))
        .collect()
}

fn abs_cols(x: &[f64], scale: &[f32], out_features: usize) -> Vec<f64> {
    x.chunks_exact(out_features)
        .flat_map(|r| r.iter().zip(scale).map(|(&v, &s)| v * f64::from(s).abs()))
        .collect()
}

/// An elementwise bound on `|W_ours - W_ref|` for the full weight `W`, derived from what each
/// side computes, for the rotated weight `a0` (fp16 values, identical on both sides, so the
/// codes contribute no error) and the fp16 scale vectors `suh` and `svh`.
///
/// Write `ρ = u16 (1 + γ) + γ` for one reference step: it rounds an f32 result to fp16, which is
/// at most `u16` relative (plus the absolute `η` below the normal range, ETA16), after an f32
/// evaluation whose error is `γ` times the sum of the absolute terms. ExLlamaV3's
/// `get_weight_tensor` runs four such steps on a half tensor, each stored back as fp16:
///
/// ```text
/// a1 = fp16(H a0)            128-term f32 matmul per entry, `γ = γ_(128+1)`
/// a2 = fp16(suh ⊙ a1)        one product, `γ = γ_1` (exact in f32 for two fp16 operands)
/// a3 = fp16(a2 H)            as a1
/// a4 = fp16(a3 ⊙ svh)        as a2
/// ```
///
/// The `+1` in the Hadamard `γ` is the f32 rounding of the entry `1/sqrt(128)`. Each step is
/// `y = L x` with `L` a matrix of the steps above; with `X` bounding `|x|` and `E` bounding the
/// reference's distance from the exact value, `|ŷ - L x| <= |L| E + ρ |L| X + η`, and
/// `|ŷ| <= (1 + ρ) |L| X + η`, starting from `X = |a0|` and `E = 0`. That sum is the reference's
/// distance from the exact `W`.
///
/// The bound is loose by design: the reference term is of the order of `2 u16 · 128 · |a| ·
/// |suh| · |svh|`, as if no sum cancelled, so an error well below that level passes. It guards
/// the rotation and scale structure (which axis, which block, which scale, the normalization).
/// The codes themselves are guarded by the bit-exact check of the rotated weight, which this one
/// does not replace.
///
/// Ours is f32 without the fp16 rounding: two unnormalized butterflies of 7 stages each, whose
/// entries `±1` are exact (`γ_7` each), then the exact power-of-two normalization and two
/// scale products, `γ_2` more. Its distance from the exact `W` is at most `γ_16` times
/// `|suh| ⊗ |svh| ⊙ |H| |a0| |H|`, the exact magnitude bound. The two distances add.
fn full_weight_bound(a0: &[f32], suh: &[f32], svh: &[f32], out_features: usize) -> Vec<f64> {
    let mag0: Vec<f64> = a0.iter().map(|&v| f64::from(v).abs()).collect();
    let g_had = gamma(HADAMARD_BLOCK + 1, U32);
    let g_scale = gamma(1, U32);
    let rho = |g: f64| U16 * (1.0 + g) + g;
    let mut x = mag0.clone();
    let mut e = vec![0.0; x.len()];
    // The step `y = L x`, with `abs_l` the matrix `|L|` applied to a magnitude matrix.
    let mut step = |abs_l: &dyn Fn(&[f64]) -> Vec<f64>, g: f64| {
        let (ae, ax) = (abs_l(&e), abs_l(&x));
        let r = rho(g);
        e = ae
            .iter()
            .zip(&ax)
            .map(|(&ae, &ax)| ae + r * ax + ETA16)
            .collect();
        x = ax.iter().map(|&ax| (1.0 + r) * ax + ETA16).collect();
    };
    step(&|m| abs_left(m, out_features), g_had);
    step(&|m| abs_rows(m, suh, out_features), g_scale);
    step(&|m| abs_right(m, out_features), g_had);
    step(&|m| abs_cols(m, svh, out_features), g_scale);
    // The exact magnitude `|suh| ⊗ |svh| ⊙ |H| |a0| |H|`.
    let exact = abs_cols(
        &abs_rows(
            &abs_right(&abs_left(&mag0, out_features), out_features),
            suh,
            out_features,
        ),
        svh,
        out_features,
    );
    let g_ours = gamma(2 * 7 + 2, U32);
    e.iter()
        .zip(&exact)
        .map(|(&e, &m)| e + g_ours * m)
        .collect()
}

/// The largest `|got - want| / bound` and the number of entries past their bound.
fn against_bound(got: &[f32], want: &[f32], bound: &[f64]) -> (f64, usize) {
    assert_eq!((got.len(), want.len()), (bound.len(), bound.len()));
    let mut worst = 0.0f64;
    let mut over = 0;
    for ((&g, &w), &b) in got.iter().zip(want).zip(bound) {
        let err = (f64::from(g) - f64::from(w)).abs();
        // An exact match is no share of its bound, even of a bound of zero.
        let share = if err == 0.0 { 0.0 } else { err / b };
        worst = infr_testkit::nan_max64(worst, share);
        over += usize::from(err.is_nan() || err > b);
    }
    (worst, over)
}

#[test]
fn a_nan_entry_is_past_its_bound() {
    let want = [1.0f32, 2.0, 3.0];
    let bound = [0.5f64; 3];
    assert_eq!(against_bound(&want, &want, &bound), (0.0, 0));
    for (got, nans) in infr_testkit::nan_plants(&want).iter().zip([1, 1, 1, 3]) {
        let (worst, over) = against_bound(got, &want, &bound);
        assert!(worst.is_nan(), "{got:?}: worst {worst}");
        assert_eq!(over, nans, "{got:?}");
    }
}

#[test]
fn the_full_weight_matches_a_dense_f64_reference_within_the_bound() {
    // Unequal widths, so a transposed or swapped scale vector cannot fit.
    let mut rng = Rng::new(0xA076_1D64_78BD_642F);
    let (inf, outf, bits) = (2 * HADAMARD_BLOCK, HADAMARD_BLOCK, 2);
    let trellis = random_trellis(&mut rng, (inf / TILE) * (outf / TILE), bits);
    let suh: Vec<f32> = (0..inf)
        .map(|_| f16::from_f32(rng.unit()).to_f32())
        .collect();
    let svh: Vec<f32> = (0..outf)
        .map(|_| f16::from_f32(rng.unit()).to_f32())
        .collect();
    let got = dequant_exl3(
        &trellis,
        &f16_bytes(&suh),
        &f16_bytes(&svh),
        inf,
        outf,
        bits,
    )
    .unwrap();
    let a0 = dequant_exl3_rotated(&trellis, inf, outf, bits).unwrap();

    // trellis.py's `dequant`: explicit H matrices, f64, scales last.
    let h = |i: usize, j: usize| {
        let s = if (i & j).count_ones() % 2 == 1 {
            -1.0
        } else {
            1.0
        };
        s / (HADAMARD_BLOCK as f64).sqrt()
    };
    let w: Vec<f64> = a0.iter().map(|v| v.to_f64()).collect();
    let mut left = vec![0.0f64; w.len()];
    for r in 0..inf {
        for c in 0..outf {
            let b = r / HADAMARD_BLOCK * HADAMARD_BLOCK;
            left[r * outf + c] = (0..HADAMARD_BLOCK)
                .map(|j| h(r - b, j) * w[(b + j) * outf + c])
                .sum();
        }
    }
    let mut want = vec![0.0f32; w.len()];
    for r in 0..inf {
        for c in 0..outf {
            let b = c / HADAMARD_BLOCK * HADAMARD_BLOCK;
            let v: f64 = (0..HADAMARD_BLOCK)
                .map(|j| left[r * outf + b + j] * h(j, c - b))
                .sum();
            want[r * outf + c] = (v * f64::from(suh[r]) * f64::from(svh[c])) as f32;
        }
    }

    // Only our side's error is in play: the f64 reference is exact for this purpose, and the
    // f32 cast of it is one more rounding of `u32`.
    let mag0: Vec<f64> = a0.iter().map(|v| f64::from(v.to_f32()).abs()).collect();
    let exact = abs_cols(
        &abs_rows(&abs_right(&abs_left(&mag0, outf), outf), &suh, outf),
        &svh,
        outf,
    );
    let bound: Vec<f64> = exact
        .iter()
        .map(|&m| (gamma(2 * 7 + 2, U32) + U32) * m)
        .collect();
    let (worst, over) = against_bound(&got, &want, &bound);
    assert_eq!(
        over, 0,
        "{over} entries past the bound, worst {worst} of it"
    );
    assert!(worst > 0.0, "an exact match means this compared nothing");
}

// ─── ExLlamaV3's own tensors ──────────────────────────────────────────────────

/// Read a little-endian fp16 dump as f32.
fn read_f16(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f16::from_le_bytes(b).to_f32())
        .collect()
}

/// The tiles of the given blocks of 128 output columns of a trellis (`[in / 16, out / 16, words]`),
/// as a trellis of its own, `[in / 16, 8 * blocks, words]`.
fn slice_blocks(
    trellis: &[u8],
    in_features: usize,
    out_features: usize,
    bits: usize,
    blocks: &[usize],
) -> Vec<u8> {
    let tile_bytes = tile_words(bits) * 2;
    let per_block = HADAMARD_BLOCK / TILE;
    let tn = out_features / TILE;
    let mut out = Vec::new();
    for kt in 0..in_features / TILE {
        for &b in blocks {
            let from = (kt * tn + b * per_block) * tile_bytes;
            out.extend_from_slice(&trellis[from..from + per_block * tile_bytes]);
        }
    }
    out
}

/// The dumps and the model they were taken from, or `None` (with the skip message) when either is
/// not set; a panic instead where `INFR_TEST_REQUIRE_MODELS` requires models.
fn oracle() -> Option<(PathBuf, PathBuf)> {
    let required = infr_testkit::RequireModels::from_env().fails_missing_required();
    let dir = |var: &str| {
        std::env::var_os(var)
            .map(PathBuf::from)
            .filter(|d| d.is_dir())
    };
    match (dir("INFR_EXL3_TENSOR_DUMP"), dir("INFR_EXL3_DUMP_MODEL")) {
        (Some(d), Some(m)) => Some((d, m)),
        _ => {
            assert!(
                !required,
                "INFR_EXL3_TENSOR_DUMP and INFR_EXL3_DUMP_MODEL do not both name a directory, \
                 and INFR_TEST_REQUIRE_MODELS requires them"
            );
            infr_testkit::note_skip(
                &"INFR_EXL3_TENSOR_DUMP (the output of scripts/exl3_dump_tensors.py) and \
                 INFR_EXL3_DUMP_MODEL (the Qwen3-0.6B EXL3 3.0bpw directory) must both be set",
            );
            None
        }
    }
}

/// One dumped tensor, dequantized by this module, against both ExLlamaV3 oracles.
fn check_dumped(dump: &std::path::Path, g: &Gguf, e: &Value) {
    let label = e["label"].as_str().unwrap();
    let weight = e["weight"].as_str().unwrap();
    let w = &g.exl3_weights()[weight];
    let n = |k: &str| e[k].as_u64().unwrap() as usize;
    assert_eq!(
        (n("in_features"), n("out_features"), n("bits")),
        (w.in_features, w.out_features, usize::from(w.bits)),
        "{label}: the dump and the model disagree on the weight"
    );
    assert!(
        e["rotated_cuda_equals_ref"].as_bool().unwrap(),
        "{label}: the dump's own two rotated oracles disagree"
    );
    let blocks: Vec<usize> = e["col_blocks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_u64().unwrap() as usize)
        .collect();
    let (inf, bits) = (w.in_features, usize::from(w.bits));
    let trellis = g.tensor_bytes_arc(weight).unwrap();
    let suh = g.tensor_bytes_arc(&w.suh).unwrap();
    let svh_all = g.tensor_bytes_arc(&w.svh).unwrap();
    let outf = blocks.len() * HADAMARD_BLOCK;
    let trellis = slice_blocks(&trellis, inf, w.out_features, bits, &blocks);
    let svh: Vec<u8> = blocks
        .iter()
        .flat_map(|&b| svh_all[b * HADAMARD_BLOCK * 2..(b + 1) * HADAMARD_BLOCK * 2].to_vec())
        .collect();

    // The rotated weight is bit-exact with both ExLlamaV3 oracles.
    let rotated = dequant_exl3_rotated(&trellis, inf, outf, bits).unwrap();
    for which in ["cuda", "ref"] {
        let want = std::fs::read(dump.join(format!("{label}.rotated_{which}.f16.bin"))).unwrap();
        let got: Vec<u8> = rotated.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(got.len(), want.len(), "{label}: rotated_{which} size");
        let bad = got
            .as_chunks::<2>()
            .0
            .iter()
            .zip(want.as_chunks::<2>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            bad, 0,
            "{label}: {bad} rotated elements differ from {which}"
        );
    }

    // The full weight, within the bound derived from the operations.
    let full = dequant_exl3(&trellis, &suh, &svh, inf, outf, bits).unwrap();
    let want = read_f16(&dump.join(format!("{label}.full.f16.bin")));
    let half = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect()
    };
    let a0: Vec<f32> = rotated.iter().map(|v| v.to_f32()).collect();
    let bound = full_weight_bound(&a0, &half(&suh), &half(&svh), outf);
    let (worst, over) = against_bound(&full, &want, &bound);
    let max_abs = full
        .iter()
        .zip(&want)
        .map(|(&g, &w)| (f64::from(g) - f64::from(w)).abs())
        .fold(0.0, infr_testkit::nan_max64);
    // print-ok: the measured error against its bound, read from a `--no-capture` run.
    eprintln!(
        "{label}: max |error| {max_abs:e}, worst error is {worst:e} of its bound, {over} entries past it"
    );
    assert_eq!(over, 0, "{label}: {over} entries past the bound");
}

#[test]
fn dumped_exllamav3_tensors_dequantize_bit_exact_and_within_the_bound() {
    let Some((dump, model)) = oracle() else {
        return;
    };
    let meta: Value =
        serde_json::from_slice(&std::fs::read(dump.join("tensors.json")).unwrap()).unwrap();
    // The bound assumes the reference's Hadamard matmuls ran in true f32.
    assert_eq!(
        meta["matmul_allow_tf32"],
        Value::Bool(false),
        "the dump ran with TF32 matmuls (or does not record the setting): regenerate it with \
         scripts/exl3_dump_tensors.py, which turns TF32 off"
    );
    let g = Gguf::open(&model).unwrap();
    let tensors = meta["tensors"].as_array().unwrap();
    let bits: std::collections::BTreeSet<u64> = tensors
        .iter()
        .map(|e| e["bits"].as_u64().unwrap())
        .collect();
    assert_eq!(
        bits.into_iter().collect::<Vec<_>>(),
        [3, 6],
        "K=3 and K=6 both"
    );
    for e in tensors {
        check_dumped(&dump, &g, e);
    }
}
