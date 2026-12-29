//! Ternary and 1/2-bit dot kernels: TQ1_0, TQ2_0, PTQ1_0, Q1_0, PQ1_0, Q2_0 and PQ2_0.

use super::*;

// Compile-time invariants that justify every fixed-width load and block offset below.
const _: () = assert!(TQ1_0_QK == 256 && TQ1_0_BYTES == 54 && TQ1_0_D == 52);
const _: () = assert!(TQ2_0_QK == 256 && TQ2_0_BYTES == 66 && TQ2_0_D == 64);
const _: () = assert!(PTQ1_0_QK == 128 && PTQ1_0_BYTES == 28);
const _: () = assert!(Q1_0_QK == 128 && Q1_0_BYTES == 18);
const _: () = assert!(PQ1_0_QK == 64 && PQ1_0_BYTES == 10);

/// TQ1_0's digit multipliers: digit `n` of a byte `b` is `((b·TQ1_POW3[n]) as u16 · 3) >> 8`.
pub(super) const TQ1_POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];

/// The `qs` and `qh` byte counts of one `QK`-element block of the TQ1_0 codec.
const fn tq1_0_split(qk: usize) -> (usize, usize) {
    ((qk - 4 * qk / 64) / 5, qk / 64)
}

/// Bytes of one `QK`-element block of the TQ1_0 codec: its `qs` and `qh` bytes and an f16 `d`.
pub(super) const fn tq1_0_block_bytes(qk: usize) -> usize {
    let (n_qs, n_qh) = tq1_0_split(qk);
    n_qs + n_qh + 2
}

const _: () = assert!(
    tq1_0_block_bytes(TQ1_0_QK) == TQ1_0_BYTES && tq1_0_block_bytes(PTQ1_0_QK) == PTQ1_0_BYTES
);

/// Bytes of one `QK`-weight block of the Q1_0 codec: an f16 `d` and `QK / 8` bytes of signs.
pub(super) const fn q1_0_block_bytes(qk: usize) -> usize {
    2 + qk / 8
}

/// Bounds-checks `row`, `out`, and every `Q8` activation (`qs`, `d`, `bsums`) before `unsafe`
/// SIMD loops execute unchecked wide loads.
#[cfg(target_arch = "x86_64")]
#[inline]
fn assert_q8_row_batch_bounds(
    op: &str,
    row: &[u8],
    need_row: usize,
    q8s: &[Q8],
    nb: usize,
    out: &[f32],
) {
    assert!(
        row.len() >= need_row,
        "{op}: weight row has {} bytes, need {need_row}",
        row.len()
    );
    assert!(
        out.len() >= q8s.len(),
        "{op}: out has {} slots, need {}",
        out.len(),
        q8s.len()
    );
    for (r, q8) in q8s.iter().enumerate() {
        assert!(
            q8.qs.len() >= nb.saturating_mul(256)
                && q8.d.len() >= nb
                && q8.bsums.len() >= nb.saturating_mul(8),
            "{op}: activation row {r} too short for {nb} super-blocks"
        );
    }
}

// ── Shared x86_64 integer-dot helpers ────────────────────────────────────────────────────────

/// `Σ_{i=0..255} w_u8[i] * a_i8[i]` via AVX2 `maddubs` (`w_u8 <= 3` so 8 pair sums fit in `i16`).
///
/// # Safety
/// `q8b` must hold at least 256 bytes and the CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_u8_256_avx2(w: &[__m256i; 8], q8b: &[i8], ones16: __m256i) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: Caller guarantees `q8b.len() >= 256` and AVX2.
    unsafe {
        let s01 = _mm256_add_epi16(
            _mm256_maddubs_epi16(w[0], load256(q8b, 0)),
            _mm256_maddubs_epi16(w[1], load256(q8b, 32)),
        );
        let s23 = _mm256_add_epi16(
            _mm256_maddubs_epi16(w[2], load256(q8b, 64)),
            _mm256_maddubs_epi16(w[3], load256(q8b, 96)),
        );
        let s45 = _mm256_add_epi16(
            _mm256_maddubs_epi16(w[4], load256(q8b, 128)),
            _mm256_maddubs_epi16(w[5], load256(q8b, 160)),
        );
        let s67 = _mm256_add_epi16(
            _mm256_maddubs_epi16(w[6], load256(q8b, 192)),
            _mm256_maddubs_epi16(w[7], load256(q8b, 224)),
        );
        let sum16 = _mm256_add_epi16(_mm256_add_epi16(s01, s23), _mm256_add_epi16(s45, s67));
        hadd_i32_ymm(_mm256_madd_epi16(sum16, ones16))
    }
}

/// `Σ_{i=0..255} w_u8[i] * a_i8[i]` via 256-bit AVX-VNNI (`_mm256_dpbusd_avx_epi32`).
///
/// # Safety
/// `q8b` must hold at least 256 bytes and the CPU must support AVX2 and AVX-VNNI.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
unsafe fn dot_u8_256_avxvnni(w: &[__m256i; 8], q8b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: Caller guarantees `q8b.len() >= 256`, AVX2, and AVX-VNNI.
    unsafe {
        let mut acc = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w[0], load256(q8b, 0));
        for (i, &wi) in w.iter().enumerate().skip(1) {
            acc = _mm256_dpbusd_avx_epi32(acc, wi, load256(q8b, i * 32));
        }
        hadd_i32_ymm(acc)
    }
}

/// `Σ_{i=0..255} w_u8[i] * a_i8[i]` via AVX-512BW `maddubs` (`w_u8 <= 3`).
///
/// # Safety
/// `q8b` must hold at least 256 bytes and the CPU must support AVX-512BW and AVX-512F.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f")]
#[inline]
unsafe fn dot_u8_256_avx512bw(w: &[__m512i; 4], q8b: &[i8], ones16: __m512i) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: Caller guarantees `q8b.len() >= 256` and AVX-512BW.
    unsafe {
        let s01 = _mm512_add_epi16(
            _mm512_maddubs_epi16(w[0], load512(q8b, 0)),
            _mm512_maddubs_epi16(w[1], load512(q8b, 64)),
        );
        let s23 = _mm512_add_epi16(
            _mm512_maddubs_epi16(w[2], load512(q8b, 128)),
            _mm512_maddubs_epi16(w[3], load512(q8b, 192)),
        );
        _mm512_reduce_add_epi32(_mm512_madd_epi16(_mm512_add_epi16(s01, s23), ones16))
    }
}

/// `Σ_{i=0..255} w_u8[i] * a_i8[i]` via AVX-512 VNNI (`_mm512_dpbusd_epi32`).
///
/// # Safety
/// `q8b` must hold at least 256 bytes and the CPU must support AVX-512BW, AVX-512 VNNI, and
/// AVX-512VL.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[inline]
unsafe fn dot_u8_256_vnni(w: &[__m512i; 4], q8b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: Caller guarantees `q8b.len() >= 256` and AVX-512 VNNI.
    unsafe {
        let mut acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w[0], load512(q8b, 0));
        for (i, &wi) in w.iter().enumerate().skip(1) {
            acc = _mm512_dpbusd_epi32(acc, wi, load512(q8b, i * 64));
        }
        _mm512_reduce_add_epi32(acc)
    }
}

/// Shared 256-element block loop for `TQ2_0` and `TQ1_0` across every x86_64 SIMD tier.
#[cfg(target_arch = "x86_64")]
macro_rules! q8_256_batch_body {
    ($op:expr, $bpr:expr, $d_off:expr, $row:expr, $q8s:expr, $in_f:expr, $out:expr, $unpack:expr, $dot:expr) => {{
        let nb = $in_f / 256;
        assert_q8_row_batch_bounds($op, $row, nb.saturating_mul($bpr), $q8s, nb, $out);
        if $q8s.is_empty() {
            return;
        }
        if let [q8] = $q8s {
            let mut sumf = 0f32;
            // SAFETY: `assert_q8_row_batch_bounds` bounds `row`, `q8.qs`, `q8.d`, and `q8.bsums`;
            // the enclosing fn enables the required target features.
            unsafe {
                for b in 0..nb {
                    let blk = &$row[b * $bpr..b * $bpr + $bpr];
                    let d = rdf16(&blk[$d_off..$d_off + 2]);
                    let w = $unpack(blk);
                    let iprod_u = $dot(&w, &q8.qs[b * 256..b * 256 + 256]);
                    let bsum = hadd_i32_ymm(load256(&q8.bsums, b * 8));
                    sumf += d * q8.d[b] * (iprod_u - bsum) as f32;
                }
            }
            $out[0] = sumf;
            return;
        }
        $out[..$q8s.len()].fill(0.0);
        // SAFETY: as above.
        unsafe {
            for b in 0..nb {
                let blk = &$row[b * $bpr..b * $bpr + $bpr];
                let d = rdf16(&blk[$d_off..$d_off + 2]);
                let w = $unpack(blk);
                for (q8, o) in $q8s.iter().zip($out.iter_mut()) {
                    let iprod_u = $dot(&w, &q8.qs[b * 256..b * 256 + 256]);
                    let bsum = hadd_i32_ymm(load256(&q8.bsums, b * 8));
                    *o += d * q8.d[b] * (iprod_u - bsum) as f32;
                }
            }
        }
    }};
}

/// Shared `Q8x32` block loop for `PTQ1_0`, `Q1_0`, and `PQ1_0` across every x86_64 SIMD tier.
#[cfg(target_arch = "x86_64")]
macro_rules! q8x32_batch_body {
    (
        avx2_like: $op:expr, $qk:expr, $bpr:expr, $d_off:expr, $scale2:expr,
        $row:expr, $q8s:expr, $in_f:expr, $out:expr, $unpack:expr, $dot32:expr
    ) => {{
        let nb = $in_f / $qk;
        let subs = $qk / 32;
        assert_q8x32_batch_bounds(
            $op,
            $row,
            nb.saturating_mul($bpr),
            $q8s,
            nb.saturating_mul($qk),
            true,
            $out,
        );
        if $q8s.is_empty() {
            return;
        }
        if let [q8] = $q8s {
            let mut sumf = 0f32;
            // SAFETY: `assert_q8x32_batch_bounds` bounds `row`, `q8.qs`, `q8.d`, and `q8.bsum`;
            // the enclosing fn enables the required target features.
            unsafe {
                for b in 0..nb {
                    let blk = &$row[b * $bpr..b * $bpr + $bpr];
                    let d = rdf16(&blk[$d_off..$d_off + 2]);
                    let w = $unpack(blk);
                    let mut sumi = 0f32;
                    for sub in 0..subs {
                        let s = subs * b + sub;
                        let ip_u = $dot32(w[sub], load256(&q8.qs, s * 32));
                        let iprod = if $scale2 {
                            2 * ip_u - q8.bsum[s]
                        } else {
                            ip_u - q8.bsum[s]
                        };
                        sumi += q8.d[s] * iprod as f32;
                    }
                    sumf += d * sumi;
                }
            }
            $out[0] = sumf;
            return;
        }
        $out[..$q8s.len()].fill(0.0);
        // SAFETY: as above.
        unsafe {
            for b in 0..nb {
                let blk = &$row[b * $bpr..b * $bpr + $bpr];
                let d = rdf16(&blk[$d_off..$d_off + 2]);
                let w = $unpack(blk);
                for (q8, o) in $q8s.iter().zip($out.iter_mut()) {
                    let mut sumi = 0f32;
                    for sub in 0..subs {
                        let s = subs * b + sub;
                        let ip_u = $dot32(w[sub], load256(&q8.qs, s * 32));
                        let iprod = if $scale2 {
                            2 * ip_u - q8.bsum[s]
                        } else {
                            ip_u - q8.bsum[s]
                        };
                        sumi += q8.d[s] * iprod as f32;
                    }
                    *o += d * sumi;
                }
            }
        }
    }};
    (
        avx512_like: $op:expr, $qk:expr, $bpr:expr, $d_off:expr, $scale2:expr,
        $row:expr, $q8s:expr, $in_f:expr, $out:expr, $unpack:expr, $dot64:expr
    ) => {{
        let nb = $in_f / $qk;
        let subs = $qk / 32;
        let pairs = $qk / 64;
        assert_q8x32_batch_bounds(
            $op,
            $row,
            nb.saturating_mul($bpr),
            $q8s,
            nb.saturating_mul($qk),
            true,
            $out,
        );
        if $q8s.is_empty() {
            return;
        }
        if let [q8] = $q8s {
            let mut sumf = 0f32;
            // SAFETY: `assert_q8x32_batch_bounds` bounds `row`, `q8.qs`, `q8.d`, and `q8.bsum`;
            // the enclosing fn enables the required target features.
            unsafe {
                for b in 0..nb {
                    let blk = &$row[b * $bpr..b * $bpr + $bpr];
                    let d = rdf16(&blk[$d_off..$d_off + 2]);
                    let w = $unpack(blk);
                    let mut sumi = 0f32;
                    for pair in 0..pairs {
                        let s0 = subs * b + 2 * pair;
                        let s1 = s0 + 1;
                        let (ip_u0, ip_u1) = $dot64(w[pair], load512(&q8.qs, s0 * 32));
                        let (ip0, ip1) = if $scale2 {
                            (2 * ip_u0 - q8.bsum[s0], 2 * ip_u1 - q8.bsum[s1])
                        } else {
                            (ip_u0 - q8.bsum[s0], ip_u1 - q8.bsum[s1])
                        };
                        sumi += q8.d[s0] * ip0 as f32;
                        sumi += q8.d[s1] * ip1 as f32;
                    }
                    sumf += d * sumi;
                }
            }
            $out[0] = sumf;
            return;
        }
        $out[..$q8s.len()].fill(0.0);
        // SAFETY: as above.
        unsafe {
            for b in 0..nb {
                let blk = &$row[b * $bpr..b * $bpr + $bpr];
                let d = rdf16(&blk[$d_off..$d_off + 2]);
                let w = $unpack(blk);
                for (q8, o) in $q8s.iter().zip($out.iter_mut()) {
                    let mut sumi = 0f32;
                    for pair in 0..pairs {
                        let s0 = subs * b + 2 * pair;
                        let s1 = s0 + 1;
                        let (ip_u0, ip_u1) = $dot64(w[pair], load512(&q8.qs, s0 * 32));
                        let (ip0, ip1) = if $scale2 {
                            (2 * ip_u0 - q8.bsum[s0], 2 * ip_u1 - q8.bsum[s1])
                        } else {
                            (ip_u0 - q8.bsum[s0], ip_u1 - q8.bsum[s1])
                        };
                        sumi += q8.d[s0] * ip0 as f32;
                        sumi += q8.d[s1] * ip1 as f32;
                    }
                    *o += d * sumi;
                }
            }
        }
    }};
}

// ── x86_64 SIMD submodules ──────────────────────────────────────────────────────────────────
// Placed after the macros above so child modules can invoke `q8_256_batch_body!` and
// `q8x32_batch_body!`.

#[cfg(target_arch = "x86_64")]
mod base3;
#[cfg(target_arch = "x86_64")]
mod onebit;
#[cfg(target_arch = "x86_64")]
mod tq2_0;

#[cfg(all(test, target_arch = "x86_64"))]
pub(super) use base3::*;
#[cfg(all(test, target_arch = "x86_64"))]
pub(super) use onebit::*;
#[cfg(all(test, target_arch = "x86_64"))]
pub(super) use tq2_0::*;

// ── TQ2_0 ───────────────────────────────────────────────────────────────────────────────────

/// `Σ weight·x` for one TQ2_0 row (66 bytes / 256 elems per block) against the Q8 activation.
/// Dispatches to `vec_dot_tq2_0_batch` on a 1-element slice so single-token and batched paths share
/// one implementation and stay bit-identical across every SIMD tier. `in_f` must be a multiple of
/// 256.
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_tq2_0<const CAPPED: bool>(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % TQ2_0_QK,
        0,
        "vec_dot_tq2_0: in_f must be a multiple of 256"
    );
    let mut out = 0.0f32;
    vec_dot_tq2_0_batch::<CAPPED>(
        row,
        std::slice::from_ref(q8),
        in_f,
        std::slice::from_mut(&mut out),
    );
    out
}

/// Batched `Σ weight·x` for one TQ2_0 row against `m` Q8 activations (`out[r]`). Unpacks 2-bit
/// codes in registers (`q ∈ 0..3`, subtracting `q8.bsums` for the `−1` offset) with zero heap
/// allocation and bit-identical per-block f32 summation across every SIMD tier. `in_f` must be
/// a multiple of 256.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_tq2_0_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % TQ2_0_QK,
        0,
        "vec_dot_tq2_0_batch: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW, AVX-512 VNNI and AVX-512VL; the kernel checks
            // `row`, every activation, and `out` before loading.
            return unsafe { tq2_0::vec_dot_tq2_0_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512F, AVX-512BW, and AVX2; bounds checked inside.
            return unsafe { tq2_0::vec_dot_tq2_0_batch_avx512bw(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; bounds checked inside.
            return unsafe { tq2_0::vec_dot_tq2_0_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; bounds checked inside.
            return unsafe { tq2_0::vec_dot_tq2_0_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_tq2_0_batch(row, q8s, in_f, out) };
    }
    vec_dot_tq2_0_batch_scalar(row, q8s, in_f, out);
}

/// Scalar oracle for `vec_dot_tq2_0_batch` (also the non-x86 path).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_tq2_0_batch_scalar(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let nb = in_f / TQ2_0_QK;
    out[..q8s.len()].fill(0.0);
    if q8s.is_empty() {
        return;
    }
    for b in 0..nb {
        let blk = &row[b * TQ2_0_BYTES..b * TQ2_0_BYTES + TQ2_0_BYTES];
        let qs = &blk[0..TQ2_0_D];
        let d = rdf16(&blk[TQ2_0_D..TQ2_0_D + 2]);
        let mut w = [0i8; TQ2_0_QK];
        let mut outoff = 0usize;
        for chunk in 0..2usize {
            let j = chunk * 32;
            for l in 0..4usize {
                for m in 0..32usize {
                    let q = ((qs[j + m] >> (l * 2)) & 3) as i8;
                    w[outoff] = q - 1;
                    outoff += 1;
                }
            }
        }
        for (q8, o) in q8s.iter().zip(out.iter_mut()) {
            let a = &q8.qs[b * TQ2_0_QK..b * TQ2_0_QK + TQ2_0_QK];
            let mut iprod = 0i32;
            for i in 0..TQ2_0_QK {
                iprod += w[i] as i32 * a[i] as i32;
            }
            *o += d * q8.d[b] * iprod as f32;
        }
    }
}

// ── TQ1_0 & PTQ1_0 ──────────────────────────────────────────────────────────────────────────

/// Decode one `QK`-element block of the TQ1_0 codec (`QK = 256` or `128`) into `w` (`{-1, 0, +1}`)
/// and return its f16 `d` scale.
#[inline]
fn tq1_0_decode_block<const QK: usize>(blk: &[u8], w: &mut [i8; QK]) -> f32 {
    let (n_qs, n_qh) = tq1_0_split(QK);
    let (qs, qh) = (&blk[..n_qs], &blk[n_qs..n_qs + n_qh]);
    let d = rdf16(&blk[n_qs + n_qh..n_qs + n_qh + 2]);
    let digit = |b: u8, n: usize| ((((b.wrapping_mul(TQ1_POW3[n])) as u16) * 3) >> 8) as i8;
    let (mut y, mut j) = (0usize, 0usize);
    for c in [32usize, 16, 8] {
        while j + c <= n_qs {
            for n in 0..5 {
                for m in 0..c {
                    w[y + n * c + m] = digit(qs[j + m], n) - 1;
                }
            }
            y += 5 * c;
            j += c;
        }
    }
    for n in 0..4 {
        for (h, &q) in qh.iter().enumerate() {
            w[y + n * n_qh + h] = digit(q, n) - 1;
        }
    }
    d
}

/// `Σ weight·x` for one TQ1_0 row (54 bytes / 256 elems per block) against the Q8 activation.
/// Dispatches to `vec_dot_tq1_0_batch` on a 1-element slice so single-token and batched paths share
/// one implementation and stay bit-identical across every SIMD tier. `in_f` must be a multiple of
/// 256.
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_tq1_0<const CAPPED: bool>(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % TQ1_0_QK,
        0,
        "vec_dot_tq1_0: in_f must be a multiple of 256"
    );
    let mut out = 0.0f32;
    vec_dot_tq1_0_batch::<CAPPED>(
        row,
        std::slice::from_ref(q8),
        in_f,
        std::slice::from_mut(&mut out),
    );
    out
}

/// Batched `Σ weight·x` for one TQ1_0 row against `m` Q8 activations (`out[r]`). Unpacks base-3
/// digits in registers (`digit ∈ 0..2`, subtracting `q8.bsums` for the `−1` offset) with zero
/// heap allocation and bit-identical per-block f32 summation across every SIMD tier. `in_f` must
/// be a multiple of 256.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_tq1_0_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % TQ1_0_QK,
        0,
        "vec_dot_tq1_0_batch: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW, AVX-512 VNNI and AVX-512VL; bounds checked
            // inside before any load.
            return unsafe { base3::vec_dot_tq1_0_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512F, AVX-512BW, and AVX2; bounds checked inside.
            return unsafe { base3::vec_dot_tq1_0_batch_avx512bw(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; bounds checked inside.
            return unsafe { base3::vec_dot_tq1_0_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; bounds checked inside.
            return unsafe { base3::vec_dot_tq1_0_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_tq1_0_batch(row, q8s, in_f, out) };
    }
    vec_dot_tq1_0_batch_scalar(row, q8s, in_f, out);
}

/// Scalar oracle for `vec_dot_tq1_0_batch` (also the non-x86 path).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_tq1_0_batch_scalar(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let nb = in_f / TQ1_0_QK;
    out[..q8s.len()].fill(0.0);
    if q8s.is_empty() {
        return;
    }
    for b in 0..nb {
        let blk = &row[b * TQ1_0_BYTES..b * TQ1_0_BYTES + TQ1_0_BYTES];
        let mut w = [0i8; TQ1_0_QK];
        let d = tq1_0_decode_block::<TQ1_0_QK>(blk, &mut w);
        for (q8, o) in q8s.iter().zip(out.iter_mut()) {
            let a = &q8.qs[b * TQ1_0_QK..b * TQ1_0_QK + TQ1_0_QK];
            let mut iprod = 0i32;
            for i in 0..TQ1_0_QK {
                iprod += w[i] as i32 * a[i] as i32;
            }
            *o += d * q8.d[b] * iprod as f32;
        }
    }
}

/// Scalar `Q8x32` per-block dot for one decoded `QK`-element block (`Q1_0`, `PQ1_0`, `PTQ1_0`).
#[inline]
fn dot_i8_block_q8x32<const QK: usize>(w: &[i8; QK], d: f32, b: usize, q8: &Q8x32) -> f32 {
    let subs = QK / 32;
    let mut sumi = 0f32;
    for sub in 0..subs {
        let s = subs * b + sub;
        let wb = &w[sub * 32..sub * 32 + 32];
        let ab = &q8.qs[s * 32..s * 32 + 32];
        let iprod: i32 = wb
            .iter()
            .zip(ab)
            .map(|(&wi, &ai)| wi as i32 * ai as i32)
            .sum();
        sumi += q8.d[s] * iprod as f32;
    }
    d * sumi
}

/// Batched `Σ weight·x` for one Prism ML `PTQ1_0` row (the TQ1_0 codec on 128-element blocks)
/// against `m` [`Q8x32`] activations, as the fork's `ggml_vec_dot_ptq1_0_q8_0` pairs it with Q8_0.
/// Unpacks base-3 digits in registers with zero heap allocation and bit-identical per-block f32
/// summation across every SIMD tier. `in_f` must be a multiple of 128.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_ptq1_0_batch<const CAPPED: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % PTQ1_0_QK,
        0,
        "vec_dot_ptq1_0_batch: in_f must be a multiple of 128"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW, AVX-512 VNNI and AVX-512VL; bounds checked
            // inside before any load.
            return unsafe { base3::vec_dot_ptq1_0_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512F, AVX-512BW, and AVX2; bounds checked inside.
            return unsafe { base3::vec_dot_ptq1_0_batch_avx512bw(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; bounds checked inside.
            return unsafe { base3::vec_dot_ptq1_0_batch_avxvnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; bounds checked inside.
            return unsafe { base3::vec_dot_ptq1_0_batch_avx2(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_ptq1_0_batch(row, q8s, in_f, out) };
    }
    vec_dot_ptq1_0_batch_scalar(row, q8s, in_f, out);
}

/// Scalar oracle for `vec_dot_ptq1_0_batch` (also the non-x86 path).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_ptq1_0_batch_scalar(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / PTQ1_0_QK;
    out[..q8s.len()].fill(0.0);
    if q8s.is_empty() {
        return;
    }
    for b in 0..nb {
        let blk = &row[b * PTQ1_0_BYTES..b * PTQ1_0_BYTES + PTQ1_0_BYTES];
        let mut w = [0i8; PTQ1_0_QK];
        let d = tq1_0_decode_block::<PTQ1_0_QK>(blk, &mut w);
        for (q8, o) in q8s.iter().zip(out.iter_mut()) {
            *o += dot_i8_block_q8x32::<PTQ1_0_QK>(&w, d, b, q8);
        }
    }
}

// ── Q1_0 & PQ1_0 ────────────────────────────────────────────────────────────────────────────

/// Batched `Σ weight·x` for one row of the Q1_0 codec on `QK`-element blocks (`Q1_0` at 128,
/// Prism ML's `PQ1_0` at 64) against `m` [`Q8x32`] activations, as the fork's
/// `ggml_vec_dot_q1_0_q8_0` pairs it with Q8_0. Unpacks 1-bit sign masks in registers (`w01 ∈
/// {0, 1}`, computing `2·iprod_01 − bsum` per sub-block) with zero heap allocation and
/// bit-identical per-block f32 summation across every SIMD tier. `in_f` must be a multiple of `QK`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q1_0_batch<const CAPPED: bool, const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    const {
        assert!(
            QK == Q1_0_QK && q1_0_block_bytes(QK) == Q1_0_BYTES
                || QK == PQ1_0_QK && q1_0_block_bytes(QK) == PQ1_0_BYTES,
            "the Q1_0 codec ships at 64 and 128 only"
        )
    };
    debug_assert_eq!(
        in_f % QK,
        0,
        "vec_dot_q1_0_batch: in_f must be a multiple of the block size"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW, AVX-512 VNNI and AVX-512VL; bounds checked
            // inside before any load.
            return unsafe { onebit::vec_dot_q1_0_batch_vnni::<QK>(row, q8s, in_f, out) };
        }
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512F, AVX-512BW, and AVX2; bounds checked inside.
            return unsafe { onebit::vec_dot_q1_0_batch_avx512bw::<QK>(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; bounds checked inside.
            return unsafe { onebit::vec_dot_q1_0_batch_avxvnni::<QK>(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; bounds checked inside.
            return unsafe { onebit::vec_dot_q1_0_batch_avx2::<QK>(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q1_0_batch::<QK>(row, q8s, in_f, out) };
    }
    vec_dot_q1_0_batch_scalar::<QK>(row, q8s, in_f, out);
}

/// Scalar oracle for `vec_dot_q1_0_batch` (also the non-x86 path).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q1_0_batch_scalar<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / QK;
    let bpr = q1_0_block_bytes(QK);
    out[..q8s.len()].fill(0.0);
    if q8s.is_empty() {
        return;
    }
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        let d = rdf16(blk);
        let mut w = [0i8; QK];
        for (j, wj) in w.iter_mut().enumerate() {
            *wj = if (blk[2 + j / 8] >> (j % 8)) & 1 != 0 {
                1
            } else {
                -1
            };
        }
        for (q8, o) in q8s.iter().zip(out.iter_mut()) {
            *o += dot_i8_block_q8x32::<QK>(&w, d, b, q8);
        }
    }
}

// ── Q2_0 & PQ2_0 ────────────────────────────────────────────────────────────────────────────

/// Batched dot for the Q2_0 codec ("Bonsai ternary", a simple LINEAR-offset quant like Q4_0, 2-bit
/// codes with offset −1: `y = d·(q−1)`, `q ∈ 0..3`) on `QK`-weight blocks: `Q2_0` is `QK = 64`,
/// Prism ML's `PQ2_0` is `QK = 128`, and every tier below is the same code at either size. The
/// `Q8x32` activation is 32-element, so each block `b` maps to `QK / 32` consecutive activation
/// sub-blocks `s = b·QK/32 + sub`, each carrying its own `d`/`bsum`. Per block
/// `Σ_{i} d·(q_i−1)·a_i = Σ_s q8.d[s]·d·(iprod_s − bsum[s])`, where `iprod_s` is the
/// unsigned·signed dot of the 2-bit codes with that sub-block's int8 activation. `in_f` must be a
/// multiple of `QK`: `Op::Linear` takes this kernel through `blk32_batch` only when it is. Block
/// stride is `2 + QK / 4` bytes (`[f16 d][u8 qs[QK / 4]]`); code `j` is
/// `(qs[j/4] >> ((j%4)*2)) & 3`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q2_0_batch<const CAPPED: bool, const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    const {
        assert!(
            QK == Q2_0_QK && q2_0_block_bytes(QK) == Q2_0_BYTES
                || QK == PQ2_0_QK && q2_0_block_bytes(QK) == PQ2_0_BYTES,
            "the Q2_0 codec ships at 64 and 128 only"
        )
    };
    debug_assert_eq!(
        in_f % QK,
        0,
        "vec_dot_q2_0_batch: in_f must be a multiple of the block size"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses the VNNI tier (AVX-512BW, AVX-512 VNNI and AVX-512VL). The
            // kernel runs `assert_q8x32_batch_bounds` before its first load, so the row, every
            // activation and `out` are long enough; the loads step through `QK / 32` sub-blocks of
            // 32 bytes in each block, so by that division none passes its block (no layout
            // assertion is involved).
            return unsafe { vec_dot_q2_0_batch_vnni::<QK>(row, q8s, in_f, out) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI; lengths as on the first arm.
            return unsafe { vec_dot_q2_0_batch_avxvnni::<QK>(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; lengths as on the first arm.
            return unsafe { vec_dot_q2_0_batch_avx2::<QK>(row, q8s, in_f, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q2_0_batch::<QK>(row, q8s, in_f, out) };
    }
    vec_dot_q2_0_batch_scalar::<QK>(row, q8s, in_f, out);
}

/// Bytes of one `QK`-weight block of the Q2_0 codec: an f16 `d` and `QK / 4` bytes of codes.
pub(super) const fn q2_0_block_bytes(qk: usize) -> usize {
    2 + qk / 4
}

/// Unpack 16 packed `Q2_0`/`PQ2_0` bytes (64 2-bit unsigned codes, 4 per byte LSB-first) into two
/// AVX2 registers whose 128-bit lanes hold the four 16-weight quarters in interleaved order:
/// `lo = [b0..b3, b8..b11]` and `hi = [b4..b7, b12..b15]`.
///
/// The caller finishes the cross-lane fixup for its register width:
/// [`q2_0_unpack_64_avx2`] permutes into two contiguous 32-byte sub-blocks;
/// [`q2_0_unpack_64_zmm`] joins and shuffles into one contiguous 64-byte `zmm`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn q2_0_unpack_64_halves_avx2(raw16: __m128i) -> (__m256i, __m256i) {
    use std::arch::x86_64::*;
    let hi64 = _mm_unpackhi_epi64(raw16, raw16);
    let v = _mm256_set_m128i(hi64, raw16);
    let mask = _mm256_set1_epi8(0x03);
    let c0 = _mm256_and_si256(v, mask);
    let c1 = _mm256_and_si256(_mm256_srli_epi16::<2>(v), mask);
    let c2 = _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask);
    let c3 = _mm256_and_si256(_mm256_srli_epi16::<6>(v), mask);
    let p01 = _mm256_unpacklo_epi8(c0, c1);
    let p23 = _mm256_unpacklo_epi8(c2, c3);
    (
        _mm256_unpacklo_epi16(p01, p23),
        _mm256_unpackhi_epi16(p01, p23),
    )
}

/// Unpack 16 packed `Q2_0`/`PQ2_0` bytes into two contiguous 32-byte sub-blocks (`0..32`, `32..64`)
/// of unsigned 2-bit codes (`0..=3`) in registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn q2_0_unpack_64_avx2(raw16: __m128i) -> (__m256i, __m256i) {
    use std::arch::x86_64::*;
    let (lo, hi) = q2_0_unpack_64_halves_avx2(raw16);
    (
        _mm256_permute2x128_si256::<0x20>(lo, hi),
        _mm256_permute2x128_si256::<0x31>(lo, hi),
    )
}

/// Unpack 16 packed `Q2_0`/`PQ2_0` bytes into one contiguous 64-byte `zmm` (`0..64`) of unsigned
/// 2-bit codes (`0..=3`) in registers using AVX-512F only (no VBMI).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[inline]
fn q2_0_unpack_64_zmm(raw16: __m128i) -> __m512i {
    use std::arch::x86_64::*;
    let (lo, hi) = q2_0_unpack_64_halves_avx2(raw16);
    let z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
    _mm512_shuffle_i64x2::<0xD8>(z, z)
}

/// AVX2 kernel for `vec_dot_q2_0_batch`: unpacks each 16-byte / 64-weight group in registers
/// ([`q2_0_unpack_64_avx2`]) with zero heap allocation, then runs `maddubs(code_u8, q8_s8)` per
/// 32-element sub-block — codes ≤3 × |q8| ≤127 cannot saturate the i16 pair sums. For `m > 1`,
/// each unpacked 64-weight pair is reused across all activations in the batch; for `m == 1`, the
/// accumulator stays in a register. Bit-identical to the scalar oracle (integer dot exact; the
/// per-sub-block f32 adds stay separate and in scalar order).
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: `assert_q8x32_batch_bounds` runs before
/// the first load and bounds `row`, every activation in `q8s`, and `out`. Within each block of
/// `2 + QK / 4` bytes (`QK ∈ {64, 128}`), `pair < QK / 64` keeps `load128(blk, 2 + pair * 16)`
/// inside `blk`, and `s1 < nb * (QK / 32)` keeps both `load256(&q8.qs, s * 32)` inside `q8.qs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q2_0_batch_avx2<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const {
        assert!(QK == Q2_0_QK || QK == PQ2_0_QK);
    };
    let nb = in_f / QK;
    let subs = QK / 32;
    let bpr = q2_0_block_bytes(QK);
    assert_q8x32_batch_bounds(
        "vec_dot_q2_0_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(QK),
        true,
        out,
    );
    if q8s.is_empty() {
        return;
    }
    let ones = _mm256_set1_epi16(1i16);
    if let [q8] = q8s {
        let mut sumf = 0f32;
        // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and this fn
        // has the CPU features of the functions it calls.
        unsafe {
            for b in 0..nb {
                let blk = &row[b * bpr..b * bpr + bpr];
                let d = rdf16(&blk[0..2]);
                for pair in 0..subs / 2 {
                    let (code0, code1) = q2_0_unpack_64_avx2(load128(blk, 2 + pair * 16));
                    let s0 = subs * b + 2 * pair;
                    let s1 = s0 + 1;
                    let q8v0 = load256(&q8.qs, s0 * 32);
                    let iprod0 =
                        hadd_i32_ymm(_mm256_madd_epi16(_mm256_maddubs_epi16(code0, q8v0), ones));
                    sumf += d * q8.d[s0] * (iprod0 as f32 - q8.bsum[s0] as f32);
                    let q8v1 = load256(&q8.qs, s1 * 32);
                    let iprod1 =
                        hadd_i32_ymm(_mm256_madd_epi16(_mm256_maddubs_epi16(code1, q8v1), ones));
                    sumf += d * q8.d[s1] * (iprod1 as f32 - q8.bsum[s1] as f32);
                }
            }
        }
        out[0] = sumf;
        return;
    }
    out[..q8s.len()].fill(0.0);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and this fn has
    // the CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let d = rdf16(&blk[0..2]);
            for pair in 0..subs / 2 {
                let (code0, code1) = q2_0_unpack_64_avx2(load128(blk, 2 + pair * 16));
                let s0 = subs * b + 2 * pair;
                let s1 = s0 + 1;
                for (q8, o) in q8s.iter().zip(out.iter_mut()) {
                    let q8v0 = load256(&q8.qs, s0 * 32);
                    let iprod0 =
                        hadd_i32_ymm(_mm256_madd_epi16(_mm256_maddubs_epi16(code0, q8v0), ones));
                    *o += d * q8.d[s0] * (iprod0 as f32 - q8.bsum[s0] as f32);
                    let q8v1 = load256(&q8.qs, s1 * 32);
                    let iprod1 =
                        hadd_i32_ymm(_mm256_madd_epi16(_mm256_maddubs_epi16(code1, q8v1), ones));
                    *o += d * q8.d[s1] * (iprod1 as f32 - q8.bsum[s1] as f32);
                }
            }
        }
    }
}

/// 256-bit AVX-VNNI kernel for `vec_dot_q2_0_batch`: same in-register 64-weight unpack as
/// [`vec_dot_q2_0_batch_avx2`], replacing `maddubs`+`madd` with `_mm256_dpbusd_avx_epi32`.
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: `assert_q8x32_batch_bounds`
/// runs before the first load and bounds `row`, every activation in `q8s`, and `out`. Within each
/// block of `2 + QK / 4` bytes (`QK ∈ {64, 128}`), `pair < QK / 64` keeps
/// `load128(blk, 2 + pair * 16)` inside `blk`, and `s1 < nb * (QK / 32)` keeps both
/// `load256(&q8.qs, s * 32)` inside `q8.qs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q2_0_batch_avxvnni<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const {
        assert!(QK == Q2_0_QK || QK == PQ2_0_QK);
    };
    let nb = in_f / QK;
    let subs = QK / 32;
    let bpr = q2_0_block_bytes(QK);
    assert_q8x32_batch_bounds(
        "vec_dot_q2_0_batch_avxvnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(QK),
        true,
        out,
    );
    if q8s.is_empty() {
        return;
    }
    let zero = _mm256_setzero_si256();
    if let [q8] = q8s {
        let mut sumf = 0f32;
        // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and this fn
        // has the CPU features of the functions it calls.
        unsafe {
            for b in 0..nb {
                let blk = &row[b * bpr..b * bpr + bpr];
                let d = rdf16(&blk[0..2]);
                for pair in 0..subs / 2 {
                    let (code0, code1) = q2_0_unpack_64_avx2(load128(blk, 2 + pair * 16));
                    let s0 = subs * b + 2 * pair;
                    let s1 = s0 + 1;
                    let q8v0 = load256(&q8.qs, s0 * 32);
                    let iprod0 = hadd_i32_ymm(_mm256_dpbusd_avx_epi32(zero, code0, q8v0));
                    sumf += d * q8.d[s0] * (iprod0 as f32 - q8.bsum[s0] as f32);
                    let q8v1 = load256(&q8.qs, s1 * 32);
                    let iprod1 = hadd_i32_ymm(_mm256_dpbusd_avx_epi32(zero, code1, q8v1));
                    sumf += d * q8.d[s1] * (iprod1 as f32 - q8.bsum[s1] as f32);
                }
            }
        }
        out[0] = sumf;
        return;
    }
    out[..q8s.len()].fill(0.0);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and this fn has
    // the CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let d = rdf16(&blk[0..2]);
            for pair in 0..subs / 2 {
                let (code0, code1) = q2_0_unpack_64_avx2(load128(blk, 2 + pair * 16));
                let s0 = subs * b + 2 * pair;
                let s1 = s0 + 1;
                for (q8, o) in q8s.iter().zip(out.iter_mut()) {
                    let q8v0 = load256(&q8.qs, s0 * 32);
                    let iprod0 = hadd_i32_ymm(_mm256_dpbusd_avx_epi32(zero, code0, q8v0));
                    *o += d * q8.d[s0] * (iprod0 as f32 - q8.bsum[s0] as f32);
                    let q8v1 = load256(&q8.qs, s1 * 32);
                    let iprod1 = hadd_i32_ymm(_mm256_dpbusd_avx_epi32(zero, code1, q8v1));
                    *o += d * q8.d[s1] * (iprod1 as f32 - q8.bsum[s1] as f32);
                }
            }
        }
    }
}

/// AVX512-VNNI kernel for `vec_dot_q2_0_batch`: unpacks each 16-byte / 64-weight group in
/// registers into one `zmm` ([`q2_0_unpack_64_zmm`], two 32-element sub-blocks fill the 64 bytes
/// exactly) with zero heap allocation, then runs `dpbusd` in place of the maddubs+madd pair — the
/// low 8 i32 lanes are the first sub-block, the high 8 the second. See the AVX2 variant's
/// bit-identity note; the per-sub-block f32 adds stay separate and in scalar order.
///
/// # Safety
/// The CPU must have AVX-512BW, AVX-512 VNNI and AVX-512VL. No length is the caller's duty:
/// `assert_q8x32_batch_bounds` runs before the first load and bounds `row`, every activation in
/// `q8s`, and `out`. Within each block of `2 + QK / 4` bytes (`QK ∈ {64, 128}`), `pair < QK / 64`
/// keeps `load128(blk, 2 + pair * 16)` inside `blk`, and `s0 + 2 <= nb * (QK / 32)` keeps
/// `load512(&q8.qs, s0 * 32)` inside `q8.qs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q2_0_batch_vnni<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const {
        assert!(QK == Q2_0_QK || QK == PQ2_0_QK);
    };
    let nb = in_f / QK;
    let subs = QK / 32;
    let bpr = q2_0_block_bytes(QK);
    assert_q8x32_batch_bounds(
        "vec_dot_q2_0_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(QK),
        true,
        out,
    );
    if q8s.is_empty() {
        return;
    }
    let zero = _mm512_setzero_si512();
    if let [q8] = q8s {
        let mut sumf = 0f32;
        // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and this fn
        // has the CPU features of the functions it calls.
        unsafe {
            for b in 0..nb {
                let blk = &row[b * bpr..b * bpr + bpr];
                let d = rdf16(&blk[0..2]);
                for pair in 0..subs / 2 {
                    let s0 = subs * b + 2 * pair;
                    let s1 = s0 + 1;
                    let code_z = q2_0_unpack_64_zmm(load128(blk, 2 + pair * 16));
                    let qx_z = load512(&q8.qs, s0 * 32);
                    let sum32_z = _mm512_dpbusd_epi32(zero, code_z, qx_z);
                    let iprod0 = hadd_i32_ymm(_mm512_castsi512_si256(sum32_z));
                    let iprod1 = hadd_i32_ymm(_mm512_extracti64x4_epi64::<1>(sum32_z));
                    sumf += d * q8.d[s0] * (iprod0 as f32 - q8.bsum[s0] as f32);
                    sumf += d * q8.d[s1] * (iprod1 as f32 - q8.bsum[s1] as f32);
                }
            }
        }
        out[0] = sumf;
        return;
    }
    out[..q8s.len()].fill(0.0);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and this fn has
    // the CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let d = rdf16(&blk[0..2]);
            for pair in 0..subs / 2 {
                let s0 = subs * b + 2 * pair;
                let s1 = s0 + 1;
                let code_z = q2_0_unpack_64_zmm(load128(blk, 2 + pair * 16));
                for (q8, o) in q8s.iter().zip(out.iter_mut()) {
                    let qx_z = load512(&q8.qs, s0 * 32);
                    let sum32_z = _mm512_dpbusd_epi32(zero, code_z, qx_z);
                    let iprod0 = hadd_i32_ymm(_mm512_castsi512_si256(sum32_z));
                    let iprod1 = hadd_i32_ymm(_mm512_extracti64x4_epi64::<1>(sum32_z));
                    *o += d * q8.d[s0] * (iprod0 as f32 - q8.bsum[s0] as f32);
                    *o += d * q8.d[s1] * (iprod1 as f32 - q8.bsum[s1] as f32);
                }
            }
        }
    }
}

/// Scalar oracle for `vec_dot_q2_0_batch` (also the non-x86 path). Per `QK`-weight block: `QK / 32`
/// 32-element sub-blocks, each `d · q8.d[s] · (iprod_s − bsum[s])` with `iprod_s = Σ code·qa`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q2_0_batch_scalar<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / QK;
    let subs = QK / 32;
    let bpr = q2_0_block_bytes(QK);
    out[..q8s.len()].fill(0.0);
    if q8s.is_empty() {
        return;
    }
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        let d = rdf16(&blk[0..2]);
        let qs = &blk[2..bpr];
        for (q8, o) in q8s.iter().zip(out.iter_mut()) {
            for sub in 0..subs {
                let s = subs * b + sub;
                let q8b = &q8.qs[s * 32..s * 32 + 32];
                let mut iprod = 0i32;
                for (p, &qa) in q8b.iter().enumerate() {
                    let j = sub * 32 + p;
                    let code = ((qs[j / 4] >> ((j % 4) * 2)) & 3) as i32;
                    iprod += code * qa as i32;
                }
                *o += d * q8.d[s] * (iprod as f32 - q8.bsum[s] as f32);
            }
        }
    }
}
