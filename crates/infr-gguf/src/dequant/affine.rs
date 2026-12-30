//! The affine block quants (legacy and K-quants): their factored form, the per-block
//! decoders and the expansion to f32.
use crate::Result;
use infr_core::decode_spec::block_layout;

// per-call leaf, too small to probe (see docs/perf/playbook.md)
#[cfg_attr(feature = "profile", infr_prof::skip)]
#[inline]
pub fn k4(j: usize, q: &[u8]) -> (u32, u32) {
    // get_scale_min_k4: extract 6-bit scale `d` and min `m` for sub-block j (0..8) from scales[12]
    if j < 4 {
        ((q[j] & 63) as u32, (q[j + 4] & 63) as u32)
    } else {
        (
            ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)) as u32,
            ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as u32,
        )
    }
}

/// A quant tensor in FACTORED unified form: `weight[g] = (d·sc)·code + (dmin·m)`, with one u8
/// `code` per element, one `(sc, m)` i16 pair per consecutive 16-element block, and one `(d, dmin)`
/// f16 pair per `dblk` elements (32 for the legacy formats, 256 for K-quants) — the two-level
/// scale structure every affine GGUF quant actually has. Recomputing `f32(d) * f32(sc)` yields
/// [`dequant_block`](super::dequant_block)'s per-block f32 scale bit-for-bit (it is the same f32
/// multiply; sign flips and the ×4/×32 factors folded into `m` are exact power-of-two scalings), so
/// a consumer keeping this compact form reconstructs the exact dequant reference while reading
/// ~2 bits/elem of scale metadata instead of 64.
pub struct Factored {
    /// Per-element quant index.
    pub codes: Vec<u8>,
    /// Per-16-element-block `(sc, m)` multipliers, interleaved `[sc0, m0, sc1, m1, ..]`.
    pub scm: Vec<i16>,
    /// Per-`dblk` `(d, dmin)` f16 super scales, interleaved `[d0, dmin0, d1, dmin1, ..]`.
    pub dd: Vec<half::f16>,
    /// Elements per `(d, dmin)` pair.
    pub dblk: usize,
}

// per-call leaf, too small to probe (see docs/perf/playbook.md)
#[cfg_attr(feature = "profile", infr_prof::skip)]
fn rf16(b: &[u8]) -> half::f16 {
    half::f16::from_le_bytes([b[0], b[1]])
}

/// Whether `dtype` is an affine quant with a [`Factored`] form — the formats
/// [`dequant_factored`] and [`factor_block`] decode.
pub fn has_factored_form(dtype: infr_core::DType) -> bool {
    dtype.is_legacy_round() || dtype.is_kquant()
}

/// Decode any affine quant into [`Factored`] form. Each format's decoder under [`factor_block`]
/// mirrors the llama.cpp reference dequant (see its comment), but instead of expanding to
/// per-element f32 scale/min it records the format's own structure: the f16 super scale(s) per
/// block and the small integer multipliers per 16-element sub-block.
///
/// # Errors
/// [`Error::Unsupported`](crate::Error::Unsupported) for a dtype without a factored form,
/// [`Error::Malformed`](crate::Error::Malformed) for `bytes` that are not whole blocks.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn dequant_factored(dtype: infr_core::DType, bytes: &[u8]) -> Result<Factored> {
    // Only affine quants have a factored form; a non-affine dtype (F16/Iq*/Tq*/fp4)
    // must error, never panic — callers can pass an untrusted-model dtype here.
    // Which formats have a factored form is the decision here; the block GEOMETRY comes from the
    // shared decode spec (`infr_core::decode_spec::block_layout`) rather than a second hand-kept
    // `(elems, bytes)` table that could drift from the loader's.
    if !has_factored_form(dtype) {
        return Err(super::unsupported(format_args!(
            "dequant_factored: non-affine dtype {dtype:?}"
        )));
    }
    let (qpb, bpb) = block_layout(dtype);
    super::check_whole(dtype, bytes.len(), bpb, "blocks")?;
    let nblk = bytes.len() / bpb;
    let numel = nblk.checked_mul(qpb).ok_or_else(|| {
        super::malformed(format_args!(
            "dequant_factored: {nblk} blocks of {dtype:?} overflows usize elements"
        ))
    })?;
    let scm_len = (numel / 16).checked_mul(2).ok_or_else(|| {
        super::malformed(format_args!(
            "dequant_factored: {nblk} blocks of {dtype:?} overflows usize scales"
        ))
    })?;
    let dblk = qpb; // every affine format's (d, dmin) covers exactly one quant block
    let mut codes = vec![0u8; numel];
    let mut scm = vec![0i16; scm_len];
    let mut dd = vec![half::f16::ZERO; nblk * 2];
    let spb = qpb / 16 * 2; // `scm` entries per quant block
    for b in 0..nblk {
        let [d, dmin] = factor_block(
            dtype,
            &bytes[b * bpb..(b + 1) * bpb],
            &mut codes[b * qpb..(b + 1) * qpb],
            &mut scm[b * spb..(b + 1) * spb],
        );
        dd[2 * b] = d;
        dd[2 * b + 1] = dmin;
    }
    Ok(Factored {
        codes,
        scm,
        dd,
        dblk,
    })
}

/// Target for the canonical affine block decoders: either recording `(codes, scm, dd)` for
/// [`Factored`] or expanding straight into `f32` without intermediate stack buffers.
trait AffineSink {
    fn set_super(&mut self, d: half::f16, dmin: half::f16);
    fn run<const N: usize>(&mut self, off: usize, sc: i16, m: i16, code: impl FnMut(usize) -> u8);
    fn quad16(
        &mut self,
        off: usize,
        sc: [i16; 4],
        m: [i16; 4],
        codes: impl FnMut(usize) -> [u8; 4],
    );
}

struct FactoredSink<'a> {
    codes: &'a mut [u8],
    scm: &'a mut [i16],
    dd: [half::f16; 2],
}

impl AffineSink for FactoredSink<'_> {
    #[inline(always)]
    fn set_super(&mut self, d: half::f16, dmin: half::f16) {
        self.dd = [d, dmin];
    }

    #[inline(always)]
    fn run<const N: usize>(
        &mut self,
        off: usize,
        sc: i16,
        m: i16,
        mut code: impl FnMut(usize) -> u8,
    ) {
        const { assert!(N == 16 || N == 32) };
        let b16 = off / 16;
        set_run_scale(self.scm, b16, sc, m);
        if N == 32 {
            set_run_scale(self.scm, b16 + 1, sc, m);
        }
        for (i, slot) in self.codes[off..off + N].iter_mut().enumerate() {
            *slot = code(i);
        }
    }

    #[inline(always)]
    fn quad16(
        &mut self,
        off: usize,
        sc: [i16; 4],
        m: [i16; 4],
        mut codes: impl FnMut(usize) -> [u8; 4],
    ) {
        let b16 = off / 16;
        for q in 0..4 {
            set_run_scale(self.scm, b16 + 2 * q, sc[q], m[q]);
        }
        let dst = &mut self.codes[off..off + 112];
        for l in 0..16 {
            let c = codes(l);
            dst[l] = c[0];
            dst[32 + l] = c[1];
            dst[64 + l] = c[2];
            dst[96 + l] = c[3];
        }
    }
}

struct F32Sink<'a> {
    d: f32,
    dmin: f32,
    out: &'a mut [f32],
}

impl AffineSink for F32Sink<'_> {
    #[inline(always)]
    fn set_super(&mut self, d: half::f16, dmin: half::f16) {
        self.d = d.to_f32();
        self.dmin = dmin.to_f32();
    }

    #[inline(always)]
    fn run<const N: usize>(
        &mut self,
        off: usize,
        sc: i16,
        m: i16,
        mut code: impl FnMut(usize) -> u8,
    ) {
        let scf = self.d * sc as f32;
        let mnf = self.dmin * m as f32;
        for (i, slot) in self.out[off..off + N].iter_mut().enumerate() {
            *slot = scf * code(i) as f32 + mnf;
        }
    }

    #[inline(always)]
    fn quad16(
        &mut self,
        off: usize,
        sc: [i16; 4],
        m: [i16; 4],
        mut codes: impl FnMut(usize) -> [u8; 4],
    ) {
        let scf = sc.map(|s| self.d * s as f32);
        let mnf = m.map(|mv| self.dmin * mv as f32);
        let dst = &mut self.out[off..off + 112];
        for l in 0..16 {
            let c = codes(l);
            dst[l] = scf[0] * c[0] as f32 + mnf[0];
            dst[32 + l] = scf[1] * c[1] as f32 + mnf[1];
            dst[64 + l] = scf[2] * c[2] as f32 + mnf[2];
            dst[96 + l] = scf[3] * c[3] as f32 + mnf[3];
        }
    }
}

/// Decode ONE quant block `blk` of the affine `dtype` into its factored parts: the block's
/// `qpb` codes into `codes`, its `(sc, m)` pair per 16 elements into `scm` (interleaved, as in
/// [`Factored::scm`]), and its `[d, dmin]` super scales as the return value. The value of element
/// `i` is then `(d·sc)·codes[i] + (dmin·m)` — see [`expand_factored`].
///
/// The one place the affine formats' bit layouts are decoded: [`dequant_factored`] runs it per
/// block, and [`dequant_affine_into`] shares the same per-format decoders to expand straight to
/// `f32`. `#[inline(always)]` so a caller passing a constant `dtype` can have the dispatch folded
/// away.
///
/// # Panics
/// On a dtype without a factored form ([`has_factored_form`]), or on buffers not sized to one
/// block.
#[inline(always)]
pub fn factor_block(
    dtype: infr_core::DType,
    blk: &[u8],
    codes: &mut [u8],
    scm: &mut [i16],
) -> [half::f16; 2] {
    use infr_core::DType::*;
    let mut sink = FactoredSink {
        codes,
        scm,
        dd: [half::f16::ZERO; 2],
    };
    match dtype {
        Q4_0 => decode_q4_0(blk, &mut sink),
        Q4_1 => decode_q4_1(blk, &mut sink),
        Q5_0 => decode_q5_0(blk, &mut sink),
        Q5_1 => decode_q5_1(blk, &mut sink),
        Q8_0 => decode_q8_0(blk, &mut sink),
        Q2K => decode_q2_k(blk, &mut sink),
        Q3K => decode_q3_k(blk, &mut sink),
        Q4K => decode_q4_k(blk, &mut sink),
        Q5K => decode_q5_k(blk, &mut sink),
        Q6K => decode_q6_k(blk, &mut sink),
        other => panic!("factor_block: {other:?} has no factored form"),
    }
    sink.dd
}

/// Dequantize whole blocks of an affine quant (`has_factored_form(dtype)`) straight into `out`,
/// sharing the canonical bit-layout decoders with [`factor_block`] and producing the exact same
/// bits as `dequant_factored` + `expand_factored`.
///
/// # Panics
/// Panics if `dtype` has no factored form, if `bytes` is not whole blocks of `dtype`, or if
/// `out.len()` does not match the decoded element count.
#[inline(always)]
pub fn dequant_affine_into(dtype: infr_core::DType, bytes: &[u8], out: &mut [f32]) {
    use infr_core::DType::*;
    let (qpb, bpb) = block_layout(dtype);
    assert!(
        has_factored_form(dtype),
        "dequant_affine_into: {dtype:?} has no factored form"
    );
    assert!(
        bytes.len().is_multiple_of(bpb) && out.len() == bytes.len() / bpb * qpb,
        "dequant_affine_into: {} bytes of {dtype:?} vs {} output slots",
        bytes.len(),
        out.len()
    );
    macro_rules! arm {
        ($d:ident, $f:ident) => {{
            let (qpb, bpb) = const { block_layout($d) };
            for (blk, o) in bytes.chunks_exact(bpb).zip(out.chunks_exact_mut(qpb)) {
                let mut sink = F32Sink {
                    d: 0.0,
                    dmin: 0.0,
                    out: o,
                };
                $f(blk, &mut sink);
            }
        }};
    }
    match dtype {
        Q4_0 => arm!(Q4_0, decode_q4_0),
        Q4_1 => arm!(Q4_1, decode_q4_1),
        Q5_0 => arm!(Q5_0, decode_q5_0),
        Q5_1 => arm!(Q5_1, decode_q5_1),
        Q8_0 => arm!(Q8_0, decode_q8_0),
        Q2K => arm!(Q2K, decode_q2_k),
        Q3K => arm!(Q3K, decode_q3_k),
        Q4K => arm!(Q4K, decode_q4_k),
        Q5K => arm!(Q5K, decode_q5_k),
        Q6K => arm!(Q6K, decode_q6_k),
        other => unreachable!("`has_factored_form` excludes {other:?}"),
    }
}

/// Write the `(sc, m)` pair of 16-element run `b16` into `scm`.
#[inline(always)]
fn set_run_scale(scm: &mut [i16], b16: usize, sc: i16, m: i16) {
    scm[2 * b16] = sc;
    scm[2 * b16 + 1] = m;
}

/// Split the 16 bytes of a Q4_0/Q4_1 block into its 32 codes: low nibbles first, then high.
#[inline(always)]
fn unpack_q4_nibbles<S: AffineSink>(qs: &[u8], sc: i16, m: i16, sink: &mut S) {
    sink.run::<16>(0, sc, m, |j| qs[j] & 0x0F);
    sink.run::<16>(16, sc, m, |j| qs[j] >> 4);
}

/// Join the 16 bytes of a Q5_0/Q5_1 block with `qh`, which holds each code's fifth bit, into
/// its 32 codes.
#[inline(always)]
fn unpack_q5_codes<S: AffineSink>(qh: u32, qs: &[u8], sc: i16, m: i16, sink: &mut S) {
    sink.run::<16>(0, sc, m, |j| {
        (((qs[j] as u32) & 0x0F) | (((qh >> j) << 4) & 0x10)) as u8
    });
    sink.run::<16>(16, sc, m, |j| {
        (((qs[j] as u32) >> 4) | ((qh >> (j + 12)) & 0x10)) as u8
    });
}

/// Q4_0: y = d*(q4 - 8), q4 ∈ 0..15
///
/// ```text
/// Block: [half d][uint8 qs[16]] → scale = d·1, min = d·(-8)
/// ```
/// Ref: llama.cpp dequantize_row_q4_0 (ggml-quants.c)
#[inline(always)]
fn decode_q4_0<S: AffineSink>(blk: &[u8], sink: &mut S) {
    let d = rf16(blk);
    sink.set_super(d, d);
    unpack_q4_nibbles(&blk[2..18], 1, -8, sink);
}

/// Q4_1: y = d*q4 + m
///
/// ```text
/// Block: [half d][half m][uint8 qs[16]] → scale = d·1, min = m·1
/// ```
/// Ref: llama.cpp dequantize_row_q4_1 (ggml-quants.c)
#[inline(always)]
fn decode_q4_1<S: AffineSink>(blk: &[u8], sink: &mut S) {
    sink.set_super(rf16(blk), rf16(&blk[2..4]));
    unpack_q4_nibbles(&blk[4..20], 1, 1, sink);
}

/// Q5_0: y = d*(q5 - 16), q5 ∈ 0..31
///
/// ```text
/// Block: [half d][uint8 qh[4]][uint8 qs[16]] → scale = d·1, min = d·(-16)
/// ```
/// Ref: llama.cpp dequantize_row_q5_0 (ggml-quants.c)
#[inline(always)]
fn decode_q5_0<S: AffineSink>(blk: &[u8], sink: &mut S) {
    let d = rf16(blk);
    sink.set_super(d, d);
    let qh = u32::from_le_bytes(super::field(&blk[2..6]));
    unpack_q5_codes(qh, &blk[6..22], 1, -16, sink);
}

/// Q5_1: y = d*q5 + m
///
/// ```text
/// Block: [half d][half m][uint8 qh[4]][uint8 qs[16]] → scale = d·1, min = m·1
/// ```
/// Ref: llama.cpp dequantize_row_q5_1 (ggml-quants.c)
#[inline(always)]
fn decode_q5_1<S: AffineSink>(blk: &[u8], sink: &mut S) {
    sink.set_super(rf16(blk), rf16(&blk[2..4]));
    let qh = u32::from_le_bytes(super::field(&blk[4..8]));
    unpack_q5_codes(qh, &blk[8..24], 1, 1, sink);
}

/// Q8_0: y = d*q8, q8 i8 stored biased by +128 → scale = d·1, min = d·(-128)
#[inline(always)]
fn decode_q8_0<S: AffineSink>(blk: &[u8], sink: &mut S) {
    let d = rf16(blk);
    sink.set_super(d, d);
    let qs = &blk[2..34];
    sink.run::<32>(0, 1, -128, |i| (qs[i] as i8 as i16 + 128) as u8);
}

/// Q2_K: y = d*(sc&0xF)*q2 - dmin*(sc>>4); per-16-elem sub-block scale/min
///
/// ```text
/// Block (84 bytes): [uint8 scales[16]][uint8 qs[64]][half d][half dmin]
/// ```
/// Ref: llama.cpp dequantize_row_q2_K (ggml-quants.c)
#[inline(always)]
fn decode_q2_k<S: AffineSink>(blk: &[u8], sink: &mut S) {
    let scales = &blk[0..16];
    let qs = &blk[16..80];
    sink.set_super(rf16(&blk[80..82]), rf16(&blk[82..84]));
    let mut out = 0usize;
    let mut is = 0usize;
    let mut qoff = 0usize;
    for _n in 0..2 {
        let mut shift = 0u32;
        for _j in 0..4 {
            for half in 0..2 {
                let sc = scales[is];
                is += 1;
                let q = &qs[qoff + half * 16..qoff + half * 16 + 16];
                sink.run::<16>(out, (sc & 0xF) as i16, -((sc >> 4) as i16), |l| {
                    (q[l] >> shift) & 3
                });
                out += 16;
            }
            shift += 2;
        }
        qoff += 32;
    }
}

/// Q3_K: y = d*(sc6-32)*(q3u - 4); per-16-elem 6-bit sub-block scale
///
/// ```text
/// Block (110 bytes): [uint8 hmask[32]][uint8 qs[64]][uint8 scales[12]][half d]
/// scale = d·(sc6-32), min = -4·scale = d·(-4·(sc6-32))
/// ```
/// Ref: llama.cpp dequantize_row_q3_K (ggml-quants.c)
#[inline(always)]
fn decode_q3_k<S: AffineSink>(blk: &[u8], sink: &mut S) {
    let hmask = &blk[0..32];
    let qs = &blk[32..96];
    let scales_raw = &blk[96..108];
    let d = rf16(&blk[108..110]);
    sink.set_super(d, d);

    // Decode 6-bit scales: port of the llama.cpp bit manipulation exactly.
    // scales_raw is 12 bytes encoding 16 × 6-bit values.
    // kmask1=0x03030303, kmask2=0x0f0f0f0f
    let mut aux = [0u32; 4];
    aux[0] = u32::from_le_bytes(super::field(&scales_raw[0..4]));
    aux[1] = u32::from_le_bytes(super::field(&scales_raw[4..8]));
    aux[2] = u32::from_le_bytes(super::field(&scales_raw[8..12]));
    let kmask1: u32 = 0x0303_0303;
    let kmask2: u32 = 0x0f0f_0f0f;
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    // aux as i8[16] gives decoded 6-bit scales; subtract 32 to get signed scale.
    let sc6 = |i: usize| -> i16 {
        let sc = ((aux[i / 4] >> ((i % 4) * 8)) & 0xFF) as u8 as i8;
        sc as i16 - 32
    };

    let mut out = 0usize;
    let mut is = 0usize;
    let mut qoff = 0usize;
    let mut m = 1u8;
    for _n in 0..2 {
        let mut shift = 0u32;
        for _j in 0..4 {
            for half in 0..2 {
                let s = sc6(is);
                is += 1;
                let q = &qs[qoff + half * 16..qoff + half * 16 + 16];
                let hm = &hmask[half * 16..half * 16 + 16];
                sink.run::<16>(out, s, -4 * s, |l| {
                    let low2 = (q[l] >> shift) & 3;
                    let high = if hm[l] & m != 0 { 1u8 } else { 0u8 };
                    low2 | (high << 2) // 0..7
                });
                out += 16;
            }
            shift += 2;
            m <<= 1;
        }
        qoff += 32;
    }
}

/// Q4_K: y = d*sc6·q4 - dmin*m6; 6-bit scale/min per 32-elem sub-block
///
/// Ref: llama.cpp dequantize_row_q4_K (via get_scale_min_k4)
#[inline(always)]
fn decode_q4_k<S: AffineSink>(blk: &[u8], sink: &mut S) {
    sink.set_super(rf16(&blk[0..2]), rf16(&blk[2..4]));
    let scales = &blk[4..16];
    let qs = &blk[16..144];
    for (j, q) in qs.as_chunks::<32>().0.iter().enumerate() {
        let (sc1, m1) = k4(2 * j, scales);
        sink.run::<32>(j * 64, sc1 as i16, -(m1 as i16), |l| q[l] & 0xF);
        let (sc2, m2) = k4(2 * j + 1, scales);
        sink.run::<32>(j * 64 + 32, sc2 as i16, -(m2 as i16), |l| q[l] >> 4);
    }
}

/// Q5_K: like Q4_K with a 5th code bit from qh
#[inline(always)]
fn decode_q5_k<S: AffineSink>(blk: &[u8], sink: &mut S) {
    sink.set_super(rf16(&blk[0..2]), rf16(&blk[2..4]));
    let scales = &blk[4..16];
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let (mut u1, mut u2) = (1u8, 2u8);
    for (j, q) in qs.as_chunks::<32>().0.iter().enumerate() {
        let (sc1, m1) = k4(2 * j, scales);
        sink.run::<32>(j * 64, sc1 as i16, -(m1 as i16), |l| {
            (q[l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 }
        });
        let (sc2, m2) = k4(2 * j + 1, scales);
        sink.run::<32>(j * 64 + 32, sc2 as i16, -(m2 as i16), |l| {
            (q[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }
        });
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// Q6_K: y = d*sc_i8*(q6 - 32); i8 scale per 16-elem sub-block
///
/// ```text
/// scale = d·sc, min = -32·scale = d·(-32·sc); -32·sc ∈ [-4064, 4096] needs i16.
/// ```
#[inline(always)]
fn decode_q6_k<S: AffineSink>(blk: &[u8], sink: &mut S) {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let scales = &blk[192..208]; // 16 × int8
    let d = rf16(&blk[208..210]);
    sink.set_super(d, d);
    for half in 0..2 {
        let (qlo, qho, sco, base) = (half * 64, half * 32, half * 8, half * 128);
        for g in 0..2 {
            let r = g * 16;
            let sc = [0, 2, 4, 6].map(|k| scales[sco + k + g] as i8 as i16);
            let m = sc.map(|s| -32 * s);
            let ql0 = &ql[qlo + r..qlo + r + 16];
            let ql1 = &ql[qlo + r + 32..qlo + r + 48];
            let qh0 = &qh[qho + r..qho + r + 16];
            sink.quad16(base + r, sc, m, |l| {
                let a = ql0[l];
                let b = ql1[l];
                let h = qh0[l];
                [
                    (a & 0xF) | ((h & 3) << 4),
                    (b & 0xF) | (((h >> 2) & 3) << 4),
                    (a >> 4) | (((h >> 4) & 3) << 4),
                    (b >> 4) | (((h >> 6) & 3) << 4),
                ]
            });
        }
    }
}

/// Expand factored parts sharing one `(d, dmin)` pair to f32: per 16-element run `k`,
/// `out[i] = (d·scm[2k])·codes[i] + (dmin·scm[2k+1])` — a multiply then an add, no FMA
/// contraction. `d`/`dmin` are the block's f16 super scales already widened.
/// [`dequant_block`](super::dequant_block) expands directly through [`dequant_affine_into`] using
/// the same per-16-element arithmetic, bit-identical to `expand_factored`.
#[inline(always)]
pub fn expand_factored(d: f32, dmin: f32, codes: &[u8], scm: &[i16], out: &mut [f32]) {
    let runs = out
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(codes.as_chunks::<16>().0)
        .zip(scm.as_chunks::<2>().0);
    for ((o, c), &[sc, m]) in runs {
        let sc = d * sc as f32;
        let mn = dmin * m as f32;
        for (o, &c) in o.iter_mut().zip(c) {
            *o = sc * c as f32 + mn;
        }
    }
}

#[cfg(test)]
#[path = "affine_tests.rs"]
mod dequant_tests;
