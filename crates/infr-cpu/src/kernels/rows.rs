//! The per-row batch kernels split in two: decoding a weight row, and the per-token dots over
//! the decoded row. A prefill task decodes its rows once per span and runs every token block over
//! them (`prefill::for_decoded_rows_mut`), where a batch kernel call decodes its row each time.
//!
//! **Bit identity.** At these tiers each format's batch kernel (`vec_dot_*_batch`) is this
//! module's [`RowDots::batch`]: its decode followed by its dot, with the tier chosen here and
//! nowhere else. The dot's per-token result does not depend on which other tokens share the call,
//! so a row run over its tokens in any number of blocks gives the batch kernel's bits, which are
//! the single-token kernel's.
//!
//! **Where.** x86-64 (this module is compiled nowhere else) at AVX2 and up, for Q8_0 (on the
//! 256-element activation), Q4_K, Q6_K and Q5_0 (on the 32-element one). Each kernel's `new`
//! returns `None` below AVX2, and the caller keeps the batch kernels there and on every other
//! architecture and format.

use super::*;
use crate::simd;

/// A per-row kernel split into its decode and its per-token dots (see the module doc).
pub trait RowDots: Sync {
    /// The activation one token's dot reads.
    type Act: Sync;
    /// One decoded weight row. Each row a task holds has one of its own.
    type Dec: Default + Send;
    /// The bytes one decoded row holds: what a task keeps in cache per row.
    fn dec_bytes(&self) -> usize;
    /// The bytes a dot streams from one token's activation.
    fn act_bytes(a: &Self::Act) -> usize;
    /// Decode one weight row (one row's raw bytes) into `dec`.
    fn decode(&self, row: &[u8], dec: &mut Self::Dec);
    /// `out[r]` = the row `dec` holds dotted with `acts[r]`, for every `r`: the batch kernel's
    /// bits for those tokens.
    fn dot(&self, dec: &Self::Dec, acts: &[Self::Act], out: &mut [f32]);
    /// The batch kernel: decode `row` and run its dots over every token of `acts`.
    fn batch(&self, row: &[u8], acts: &[Self::Act], out: &mut [f32]) {
        let mut dec = Self::Dec::default();
        self.decode(row, &mut dec);
        self.dot(&dec, acts, out);
    }
}

/// A Q8_0 row decoded by `q8_0_decode`: each 32-block's scale (`dw`) and its i8 codes as bytes,
/// contiguous (`qw`).
#[derive(Default)]
pub struct Q8_0Dec {
    pub(super) dw: Vec<f32>,
    pub(super) qw: Vec<u8>,
}

impl Q8_0Dec {
    /// Its super-blocks. Panics unless the buffers hold whole super-blocks, which is what makes
    /// the dots' unchecked loads in bounds.
    pub(super) fn nb(&self) -> usize {
        let nb = self.qw.len() / 256;
        assert!(
            self.qw.len() == nb * 256 && self.dw.len() == nb * 8,
            "Q8_0Dec: not a decoded row"
        );
        nb
    }
}

/// A Q4_K row decoded by `q4k_decode_row`: per super-block `d`, `dmin`, the eight sub-block
/// scales and mins, and the nibbles expanded to a byte each (`q4`, 256 a super-block).
#[derive(Default)]
pub struct Q4kDec {
    pub(super) d: Vec<f32>,
    pub(super) dmin: Vec<f32>,
    pub(super) sc: Vec<[u32; 8]>,
    pub(super) m: Vec<[u32; 8]>,
    pub(super) q4: Vec<u8>,
}

impl Q4kDec {
    /// Its super-blocks; panics unless every buffer holds that many.
    pub(super) fn nb(&self) -> usize {
        let nb = self.d.len();
        assert!(
            self.dmin.len() == nb
                && self.sc.len() == nb
                && self.m.len() == nb
                && self.q4.len() == nb * Q4K_QK,
            "Q4kDec: not a decoded row"
        );
        nb
    }
}

/// A Q6_K row decoded by `q6k_decode_avx2` or `q6k_decode_vnni` (the same bytes): per super-block
/// `d`, the sixteen sub-block scales, and the 6-bit codes (`q6`, 256 a super-block).
#[derive(Default)]
pub struct Q6kDec {
    pub(super) d: Vec<f32>,
    pub(super) scales: Vec<i8>,
    pub(super) q6: Vec<u8>,
}

impl Q6kDec {
    /// Its super-blocks; panics unless every buffer holds that many.
    pub(super) fn nb(&self) -> usize {
        let nb = self.d.len();
        assert!(
            self.scales.len() == nb * 16 && self.q6.len() == nb * Q6K_QK,
            "Q6kDec: not a decoded row"
        );
        nb
    }
}

/// A Q5_0 row decoded by `q5_0_expand_codes`: each 32-block's scale (`d`) and its 5-bit codes, a
/// byte each (`codes`).
#[derive(Default)]
pub struct Q5_0Dec {
    pub(super) codes: Vec<u8>,
    pub(super) d: Vec<f32>,
}

impl Q5_0Dec {
    /// Its blocks; panics unless the codes hold that many.
    pub(super) fn nb(&self) -> usize {
        let nb = self.d.len();
        assert!(
            self.codes.len() == nb * Q5_0_QK,
            "Q5_0Dec: not a decoded row"
        );
        nb
    }
}

/// Panics unless every activation covers `in_f` inputs in each field a dot reads: the dots load
/// `qs` and `bsums16` unchecked (`load256`/`load512` check only in debug builds), and index `d`
/// and `bsums`.
fn check_q8(acts: &[Q8], in_f: usize) {
    for a in acts {
        assert!(
            a.qs.len() >= in_f
                && a.d.len() >= in_f / 256
                && a.bsums.len() >= in_f / 32
                && a.bsums16.len() >= in_f / 16,
            "activation too short for a {in_f}-input row"
        );
    }
}

/// [`check_q8`] for the 32-element activation: `qs` is loaded unchecked, `d` and `bsum` indexed.
fn check_q8x32(acts: &[Q8x32], in_f: usize) {
    for a in acts {
        assert!(
            a.qs.len() >= in_f && a.d.len() >= in_f / 32 && a.bsum.len() >= in_f / 32,
            "activation too short for a {in_f}-input row"
        );
    }
}

/// The panic for a dot asked for where its `new` said there is no split form.
fn no_tier() -> ! {
    panic!("row dots below AVX2: the kernel's `new` returns None here")
}

/// [`vec_dot_q8_0_batch`] split (see the module doc); `in_f` a multiple of 256.
pub struct Q8_0Rows<const CAPPED: bool> {
    in_f: usize,
}

impl<const CAPPED: bool> Q8_0Rows<CAPPED> {
    pub(crate) fn new(in_f: usize) -> Option<Self> {
        (in_f.is_multiple_of(256) && simd::avx2::<CAPPED>()).then_some(Self { in_f })
    }
}

impl<const CAPPED: bool> RowDots for Q8_0Rows<CAPPED> {
    type Act = Q8;
    type Dec = Q8_0Dec;
    fn act_bytes(a: &Q8) -> usize {
        a.bytes()
    }
    fn dec_bytes(&self) -> usize {
        self.in_f + 4 * (self.in_f / Q8_0_QK)
    }
    fn decode(&self, row: &[u8], dec: &mut Q8_0Dec) {
        q8_0_decode(row, self.in_f / 256, dec);
    }
    fn dot(&self, dec: &Q8_0Dec, acts: &[Q8], out: &mut [f32]) {
        assert_eq!(
            dec.nb() * 256,
            self.in_f,
            "Q8_0Rows: row decoded for another width"
        );
        check_q8(acts, self.in_f);
        if simd::vnni::<CAPPED>() {
            // SAFETY: the tier check licenses AVX-512BW and AVX-512 VNNI; `nb` checked the decoded
            // row and `check_q8` every activation field the dot reads (including `bsums`). The load
            // widths rest on the assertions on `Q8_0_QK` in `q8_0.rs`.
            return unsafe { vec_dot_q8_0_dec_vnni(dec, acts, out) };
        }
        if simd::avx512::<CAPPED>() {
            // SAFETY: the tier check licenses AVX-512BW; `nb` checked the decoded row and
            // `check_q8` every activation field the dot reads. The load widths rest on the
            // assertions on `Q8_0_QK` in `q8_0.rs`.
            return unsafe { vec_dot_q8_0_dec_avx512bw(dec, acts, out) };
        }
        if simd::avxvnni::<CAPPED>() {
            // SAFETY: as above, for AVX2 and AVX-VNNI.
            return unsafe { vec_dot_q8_0_dec_avxvnni(dec, acts, out) };
        }
        if simd::avx2::<CAPPED>() {
            // SAFETY: as above, for AVX2.
            return unsafe { vec_dot_q8_0_dec_avx2(dec, acts, out) };
        }
        no_tier()
    }
}

/// [`vec_dot_q4k_batch`] split (see the module doc); `in_f` a multiple of 256.
pub struct Q4kRows<const CAPPED: bool> {
    in_f: usize,
}

impl<const CAPPED: bool> Q4kRows<CAPPED> {
    pub(crate) fn new(in_f: usize) -> Option<Self> {
        (in_f.is_multiple_of(Q4K_QK) && simd::avx2::<CAPPED>()).then_some(Self { in_f })
    }
}

impl<const CAPPED: bool> RowDots for Q4kRows<CAPPED> {
    type Act = Q8;
    type Dec = Q4kDec;
    fn act_bytes(a: &Q8) -> usize {
        a.bytes()
    }
    fn dec_bytes(&self) -> usize {
        // Per super-block: d and dmin, eight scales and eight mins, 256 code bytes.
        self.in_f / Q4K_QK * (8 + 64 + Q4K_QK)
    }
    fn decode(&self, row: &[u8], dec: &mut Q4kDec) {
        if simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; `q4k_decode_row` checks its own slicing.
            return unsafe { q4k_decode_row(row, self.in_f / Q4K_QK, dec) };
        }
        no_tier()
    }
    fn dot(&self, dec: &Q4kDec, acts: &[Q8], out: &mut [f32]) {
        assert_eq!(
            dec.nb() * Q4K_QK,
            self.in_f,
            "Q4kRows: row decoded for another width"
        );
        check_q8(acts, self.in_f);
        if simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW and VNNI; `dec.nb()` checked the decoded row and
            // `check_q8` every activation field the dot reads. The load widths rest on the
            // assertions on `Q4K_QK` in `q4k.rs`.
            return unsafe { vec_dot_q4k_dec_vnni(dec, acts, out) };
        }
        if simd::avx512::<CAPPED>() {
            // SAFETY: as on the VNNI arm, for AVX-512BW.
            return unsafe { vec_dot_q4k_dec_avx512bw(dec, acts, out) };
        }
        if simd::avxvnni::<CAPPED>() {
            // SAFETY: as on the VNNI arm, for AVX2 and AVX-VNNI.
            return unsafe { vec_dot_q4k_dec_avxvnni(dec, acts, out) };
        }
        if simd::avx2::<CAPPED>() {
            // SAFETY: as on the VNNI arm, for AVX2.
            return unsafe { vec_dot_q4k_dec_avx2(dec, acts, out) };
        }
        no_tier()
    }
}

/// [`vec_dot_q6k_batch`] split (see the module doc); `in_f` a multiple of 256.
pub struct Q6kRows<const CAPPED: bool> {
    in_f: usize,
}

impl<const CAPPED: bool> Q6kRows<CAPPED> {
    pub(crate) fn new(in_f: usize) -> Option<Self> {
        (in_f.is_multiple_of(Q6K_QK) && simd::avx2::<CAPPED>()).then_some(Self { in_f })
    }
}

impl<const CAPPED: bool> RowDots for Q6kRows<CAPPED> {
    type Act = Q8;
    type Dec = Q6kDec;
    fn act_bytes(a: &Q8) -> usize {
        a.bytes()
    }
    fn dec_bytes(&self) -> usize {
        // Per super-block: d, sixteen scales, 256 code bytes.
        self.in_f / Q6K_QK * (4 + 16 + Q6K_QK)
    }
    fn decode(&self, row: &[u8], dec: &mut Q6kDec) {
        if simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW; the kernel cuts the row with checked slicing
            // and sizes `dec` itself.
            return unsafe { q6k_decode_vnni(row, self.in_f / Q6K_QK, dec) };
        }
        if simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2; as on the arm above.
            return unsafe { q6k_decode_avx2(row, self.in_f / Q6K_QK, dec) };
        }
        no_tier()
    }
    fn dot(&self, dec: &Q6kDec, acts: &[Q8], out: &mut [f32]) {
        assert_eq!(
            dec.nb() * Q6K_QK,
            self.in_f,
            "Q6kRows: row decoded for another width"
        );
        check_q8(acts, self.in_f);
        if simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW and VNNI; `dec.nb()` checked the decoded row and
            // `check_q8` every activation field the dot reads. The load widths rest on the
            // assertions on `Q6K_QK` in `q6k.rs`.
            return unsafe { vec_dot_q6k_dec_vnni(dec, acts, out) };
        }
        if simd::avxvnni::<CAPPED>() {
            // SAFETY: as on the arm above, for AVX2 and AVX-VNNI.
            return unsafe { vec_dot_q6k_dec_avxvnni(dec, acts, out) };
        }
        if simd::avx2::<CAPPED>() {
            // SAFETY: as on the arm above, for AVX2.
            return unsafe { vec_dot_q6k_dec_avx2(dec, acts, out) };
        }
        no_tier()
    }
}

/// [`vec_dot_q5_0_32_batch`] split (see the module doc); `in_f` a multiple of 32.
pub struct Q5_0Rows<const CAPPED: bool> {
    in_f: usize,
}

impl<const CAPPED: bool> Q5_0Rows<CAPPED> {
    pub(crate) fn new(in_f: usize) -> Option<Self> {
        (in_f.is_multiple_of(Q5_0_QK) && simd::avx2::<CAPPED>()).then_some(Self { in_f })
    }
}

impl<const CAPPED: bool> RowDots for Q5_0Rows<CAPPED> {
    type Act = Q8x32;
    type Dec = Q5_0Dec;
    fn act_bytes(a: &Q8x32) -> usize {
        a.bytes()
    }
    fn dec_bytes(&self) -> usize {
        self.in_f + 4 * (self.in_f / Q5_0_QK)
    }
    fn decode(&self, row: &[u8], dec: &mut Q5_0Dec) {
        q5_0_expand_codes(row, self.in_f / Q5_0_QK, dec);
    }
    fn dot(&self, dec: &Q5_0Dec, acts: &[Q8x32], out: &mut [f32]) {
        assert_eq!(
            dec.nb() * Q5_0_QK,
            self.in_f,
            "Q5_0Rows: row decoded for another width"
        );
        check_q8x32(acts, self.in_f);
        if simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses the VNNI tier; `dec.nb()` checked the decoded row and
            // `check_q8x32` every activation field the dot reads. The load widths rest on the
            // assertion on `Q5_0_QK` in `block32/q5_0.rs`.
            return unsafe { vec_dot_q5_0_32_dec_vnni(dec, acts, out) };
        }
        if simd::avxvnni::<CAPPED>() {
            // SAFETY: as on the arm above, for AVX2 and AVX-VNNI.
            return unsafe { vec_dot_q5_0_32_dec_avxvnni(dec, acts, out) };
        }
        if simd::avx2::<CAPPED>() {
            // SAFETY: as on the arm above, for AVX2.
            return unsafe { vec_dot_q5_0_32_dec_avx2(dec, acts, out) };
        }
        no_tier()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{quantize_q8, quantize_q8_32};
    use crate::simd::{SimdTier, with_tier};
    use crate::synth::{spiky_row, synth_weights};
    use infr_core::tensor::DType;

    /// The token blockings each kernel runs under: whole runs of each size, and one irregular cut.
    fn blockings(m: usize) -> Vec<Vec<std::ops::Range<usize>>> {
        let mut out: Vec<Vec<_>> = [1usize, 2, 3, 5, 8, m]
            .iter()
            .map(|&step| (0..m).step_by(step).map(|a| a..(a + step).min(m)).collect())
            .collect();
        let mut cut = Vec::new();
        let mut a = 0;
        for len in [3usize, 1, 4, 1, 5, 9, 2, 6].iter().cycle() {
            if a >= m {
                break;
            }
            cut.push(a..(a + len).min(m));
            a += len;
        }
        out.push(cut);
        out
    }

    /// At every tier the host has from AVX2 up, `k` decodes each of `rows` rows of `w` once and
    /// runs its tokens in every blocking: each value must equal `scalar`'s for that token alone
    /// (the untouched scalar batch kernel, at one token), and the tier must have run its widest
    /// form no wider than itself (`forms`, the tiers the kernel has code for).
    fn check<K: RowDots>(
        label: &str,
        forms: &[SimdTier],
        new: impl Fn() -> Option<K>,
        w: &[u8],
        rows: usize,
        acts: &[K::Act],
        scalar: impl Fn(&[u8], &K::Act) -> f32,
    ) {
        let bpr = w.len() / rows;
        let row = |o: usize| &w[o * bpr..(o + 1) * bpr];
        let want: Vec<Vec<f32>> = (0..rows)
            .map(|o| acts.iter().map(|a| scalar(row(o), a)).collect())
            .collect();
        let tiers = [SimdTier::Avx2, SimdTier::Avx512, SimdTier::Avx512Vnni];
        let mut ran = 0;
        for tier in tiers.into_iter().filter(|t| t.supported()) {
            let ((), took) = with_tier(tier, || {
                let k = new().expect("a split form at AVX2 and up");
                let mut decs: Vec<K::Dec> = (0..rows).map(|_| K::Dec::default()).collect();
                for (o, dec) in decs.iter_mut().enumerate() {
                    k.decode(row(o), dec);
                }
                for blocks in blockings(acts.len()) {
                    let mut got = vec![vec![f32::NAN; acts.len()]; rows];
                    for t in &blocks {
                        for (dec, out) in decs.iter().zip(&mut got) {
                            k.dot(dec, &acts[t.clone()], &mut out[t.clone()]);
                        }
                    }
                    for (o, (g, e)) in got.iter().zip(&want).enumerate() {
                        for (r, (g, e)) in g.iter().zip(e).enumerate() {
                            assert_eq!(
                                g.to_bits(),
                                e.to_bits(),
                                "{label} {tier:?} blocks {blocks:?}: row {o} token {r}: got {g}, \
                                 scalar {e}"
                            );
                        }
                    }
                }
            });
            let form = forms.iter().copied().filter(|&f| f <= tier).max();
            assert_eq!(took, form, "{label} at {tier:?}: ran {took:?}");
            ran += 1;
        }
        assert!(ran > 0, "{label}: the host has no tier with a split form");
    }

    /// Every split kernel gives the scalar kernel's bits on every token however its tokens are
    /// cut into blocks over rows decoded once, at every tier it has: Q8_0, Q4_K and Q6_K over
    /// three super-blocks (so a change in their summing order shows), Q5_0 over an odd block
    /// count (the VNNI kernel's pair loop and its tail), with an odd token count (the Q6_K VNNI
    /// kernel's token pairs and its tail).
    #[test]
    fn split_kernels_match_the_scalar_kernel_under_every_token_blocking() {
        let (rows, m) = (5usize, 29usize);
        let scalar = |f: &dyn Fn() -> f32| with_tier(SimdTier::Scalar, f).0;
        let in_f = 768;
        let q8s: Vec<Q8> = (0..m).map(|r| quantize_q8(&spiky_row(r, in_f))).collect();
        let w = |dt| synth_weights(dt, rows, in_f, 0x51, &[(1.0, 1.0), (-0.5, 2.0)]);
        let one = |kernel: fn(&[u8], &[Q8], usize, &mut [f32]), row: &[u8], q: &Q8| {
            scalar(&|| {
                let mut o = [0f32];
                kernel(row, std::slice::from_ref(q), in_f, &mut o);
                o[0]
            })
        };
        check(
            "Q8_0",
            &[SimdTier::Avx2, SimdTier::Avx512, SimdTier::Avx512Vnni],
            || Q8_0Rows::<true>::new(in_f),
            &w(DType::Q8_0),
            rows,
            &q8s,
            |r, q| one(vec_dot_q8_0_batch::<true>, r, q),
        );
        check(
            "Q4_K",
            &[SimdTier::Avx2, SimdTier::Avx512, SimdTier::Avx512Vnni],
            || Q4kRows::<true>::new(in_f),
            &w(DType::Q4K),
            rows,
            &q8s,
            |r, q| one(vec_dot_q4k_batch::<true>, r, q),
        );
        check(
            "Q6_K",
            &[SimdTier::Avx2, SimdTier::Avx512Vnni],
            || Q6kRows::<true>::new(in_f),
            &w(DType::Q6K),
            rows,
            &q8s,
            |r, q| one(vec_dot_q6k_batch::<true>, r, q),
        );
        let in_f = 544;
        let q8s32: Vec<Q8x32> = (0..m)
            .map(|r| quantize_q8_32(&spiky_row(r, in_f)))
            .collect();
        let w5 = synth_weights(DType::Q5_0, rows, in_f, 0x52, &[(1.0, 1.0), (-0.5, 2.0)]);
        check(
            "Q5_0",
            &[SimdTier::Avx2, SimdTier::Avx512Vnni],
            || Q5_0Rows::<true>::new(in_f),
            &w5,
            rows,
            &q8s32,
            |r, q| {
                scalar(&|| {
                    let mut o = [0f32];
                    vec_dot_q5_0_32_batch::<true>(r, std::slice::from_ref(q), in_f, &mut o);
                    o[0]
                })
            },
        );
    }

    /// An activation whose `bsums16` is one entry short (which the Q6_K VNNI dot loads with an
    /// unchecked 64-byte load) is refused with a panic before any SIMD code runs.
    #[test]
    #[should_panic(expected = "activation too short")]
    fn a_short_bsums16_is_refused() {
        let in_f = 512;
        let w = synth_weights(DType::Q6K, 1, in_f, 0x53, &[(1.0, 1.0)]);
        let k = Q6kRows::<false>::new(in_f).expect("an AVX2 host");
        let mut dec = Q6kDec::default();
        k.decode(&w, &mut dec);
        let mut q = quantize_q8(&spiky_row(0, in_f));
        q.bsums16.pop();
        k.dot(&dec, std::slice::from_ref(&q), &mut [0.0]);
    }

    /// Below AVX2 no kernel offers a split form, so the caller keeps the batch kernels.
    #[test]
    fn no_split_form_below_avx2() {
        let none = with_tier(SimdTier::Scalar, || {
            Q8_0Rows::<true>::new(256).is_none()
                && Q4kRows::<true>::new(256).is_none()
                && Q6kRows::<true>::new(256).is_none()
                && Q5_0Rows::<true>::new(256).is_none()
        });
        assert!(none.0);
    }
}
