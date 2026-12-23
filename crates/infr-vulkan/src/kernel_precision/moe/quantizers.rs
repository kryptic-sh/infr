//! The quantizer family: the int8 activation quantizers, their planted blocks and what a run
//! stored.

use super::*;

/// The magnitude of the planted outliers in the cases. An invented figure, not a measured one: a
/// first-token activation in the thousands among values of a few units. Real massive activations
/// sit in a few fixed channels of a model; a dump of one is owed to the S10 evidence
/// (`B-S5H-LEFT`), not to these cases, which need only blocks that split and blocks that do not.
pub(crate) const OUTLIER: f32 = 1500.0;

/// The outlier magnitudes the S10 measurements sweep, since [`OUTLIER`] is invented: from one past
/// the split threshold of the values beside it to one well past any figure seen.
pub(crate) const OUTLIER_SWEEP: [f32; 3] = [100.0, OUTLIER, 10_000.0];

/// The magnitude of block 6's two equal maxima in [`outlier_rows`].
pub(super) const TIED_MAX: f32 = 4.0;

/// The largest of the ordinary activations [`outlier_rows`] draws (two decades under it).
pub(crate) const ORDINARY_MAX: f32 = 5.0;

/// Activations of `rows` rows of `k`: values spread over two decades under [`ORDINARY_MAX`], and
/// in rows 0 and 1 the planted blocks the MoE module doc lists (block 0 to 3: one activation of
/// `magnitude`, alternating in sign; 4: one ten times the rest; 5: one of `magnitude` alone in a
/// zero block; 6: two equal maxima; 7: all zero).
pub(crate) fn outlier_rows(rows: usize, k: usize, seed: u64, magnitude: f32) -> Vec<f32> {
    // Every planted outlier splits its block: it is past the quantizer's ratio to the largest
    // value beside it.
    assert!(magnitude > crate::recorder::QUANT_Q8_HI_RATIO * ORDINARY_MAX);
    assert!(k >= 8 * BLOCK);
    let mut rng = Lcg::new(seed);
    let mut x: Vec<f32> = (0..rows * k)
        .map(|_| rng.value(false, 2.0) * (ORDINARY_MAX / 10.0))
        .collect();
    for r in 0..rows.min(2) {
        let row = &mut x[r * k..(r + 1) * k];
        for b in 0..4 {
            let lane = (rng.bits() % BLOCK as u64) as usize;
            row[b * BLOCK + lane] = if b % 2 == 0 { magnitude } else { -magnitude };
        }
        let b4 = &mut row[4 * BLOCK..5 * BLOCK];
        let top = b4.iter().fold(0f32, |a, v| a.max(v.abs()));
        b4[9] = 10.0 * top;
        let b5 = &mut row[5 * BLOCK..6 * BLOCK];
        b5.fill(0.0);
        b5[17] = magnitude;
        let b6 = &mut row[6 * BLOCK..7 * BLOCK];
        b6.fill(0.0);
        b6[3] = TIED_MAX;
        b6[20] = -TIED_MAX;
        row[7 * BLOCK..8 * BLOCK].fill(0.0);
    }
    x
}

/// What a quantizer run stored, per row: the codes, the f16 scale bits, the f16 sums and the
/// remainders (`[rem, lane]` per block).
pub(crate) struct Stored {
    pub(crate) codes: Vec<i8>,
    pub(crate) dact: Vec<u16>,
    pub(crate) sact: Vec<u16>,
    pub(crate) hres: Vec<[f32; 2]>,
}

/// Download `n` rows of `k` from the quantizer's buffers.
pub(crate) fn stored(
    be: &VulkanBackend,
    bufs: &[Box<dyn Buffer>; 4],
    n: usize,
    k: usize,
    hi: bool,
) -> Stored {
    let nblk = k / BLOCK;
    let h16 =
        |b: &dyn Buffer| -> Vec<u16> { bytemuck::cast_slice(&down(be, b, n * nblk * 2)).to_vec() };
    Stored {
        codes: down(be, bufs[0].as_ref(), n * k)
            .into_iter()
            .map(|b| b as i8)
            .collect(),
        dact: h16(bufs[1].as_ref()),
        sact: h16(bufs[2].as_ref()),
        hres: if hi {
            down_f32(be, bufs[3].as_ref(), n * nblk * 2)
                .chunks(2)
                .map(|c| [c[0], c[1]])
                .collect()
        } else {
            vec![[0.0; 2]; n * nblk]
        },
    }
}

/// The quantizer's buffers for `rows` rows of `k` (padded past them, as the expert GEMMs read a
/// whole row tile): codes, scales, sums and remainders.
pub(crate) fn quant_bufs(be: &VulkanBackend, rows: usize, k: usize) -> [Box<dyn Buffer>; 4] {
    let (pad, nblk) = (rows.div_ceil(64) * 64 + 64, k / BLOCK);
    [
        zeros(be, pad * k),
        zeros(be, pad * nblk * 2),
        zeros(be, pad * nblk * 2),
        zeros(be, pad * nblk * 8),
    ]
}

/// The f32 scale a block of `v` is quantized with, before it is stored: `amax / 127`, or for an
/// outlier block that splits, the rest's, rounded up to an f16 (`quant_q8.comp`).
pub(crate) fn block_scale(v: &[f32], hi: bool) -> f32 {
    let amax = v.iter().fold(0f32, |a, x| a.max(x.abs()));
    if hi {
        let top = v.iter().position(|x| x.abs() == amax).unwrap_or(0);
        let next = v
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != top)
            .fold(0f32, |a, (_, x)| a.max(x.abs()));
        if amax > crate::recorder::QUANT_Q8_HI_RATIO * next {
            return emulate::f16_read_ceil(next / 127.0);
        }
    }
    amax / 127.0
}

/// A quantizer run's stored outputs against the emulation of each row `rows[s]`: the codes, the
/// scales (with the split mark) and the remainders bit for bit, the sums to their bound.
pub(super) fn judge_quant(rows: &[&[f32]], got: &Stored, k: usize, hi: bool) -> Judged {
    let nblk = k / BLOCK;
    let quant = if hi { Q8_OUTLIER } else { Q8_PLAIN };
    let (mut want, mut mag, mut sums) = (Vec::new(), Vec::new(), Vec::new());
    let (mut mismatch, mut splits) = (Vec::new(), 0);
    for (s, row) in rows.iter().enumerate() {
        let q = emulate::quantize(quant, row).expect("an emulated quantizer");
        for b in 0..nblk {
            let at = s * nblk + b;
            let codes = &got.codes[s * k + b * BLOCK..s * k + (b + 1) * BLOCK];
            if codes != &q.codes[b * BLOCK..(b + 1) * BLOCK] {
                mismatch.push(format!("row {s} block {b}: codes"));
            }
            if got.dact[at] != f16::from_f32(q.dact[b]).to_bits() {
                mismatch.push(format!(
                    "row {s} block {b}: scale {:#06x}, emulated {:#06x}",
                    got.dact[at],
                    f16::from_f32(q.dact[b]).to_bits()
                ));
            }
            if let Some(Some((rem, lane))) = q.hres.get(b) {
                splits += 1;
                let [g_rem, g_lane] = got.hres[at];
                if g_rem.to_bits() != rem.to_bits() || g_lane != *lane as f32 {
                    mismatch.push(format!(
                        "row {s} block {b}: remainder ({g_rem}, {g_lane}), emulated ({rem}, {lane})"
                    ));
                }
            }
            let v = &row[b * BLOCK..(b + 1) * BLOCK];
            let d = block_scale(v, hi);
            let terms: Vec<Bounded> = codes
                .iter()
                .map(|&c| Bounded::exact(d).mul(Bounded::exact(f32::from(c))))
                .collect();
            want.push(Bounded::sum(terms.iter().copied()));
            mag.push(terms.iter().map(|t| t.v.abs()).sum());
            sums.push(f16::from_bits(got.sact[at]).to_f32());
        }
    }
    Judged {
        score: Some(bounded_score(
            &sums,
            &want,
            &mag,
            &|v| store_ulp(Store::F16, v),
            None,
        )),
        rms: false,
        fail: (!mismatch.is_empty()).then(|| {
            format!(
                "{} of the codes, scales and remainders differ from the emulation: {}",
                mismatch.len(),
                mismatch[..mismatch.len().min(4)].join("; ")
            )
        }),
        note: format!(
            "codes, scales and {splits} remainders bit for bit over {} blocks; sact to its bound",
            rows.len() * nblk
        ),
        order: Vec::new(),
    }
}

pub(super) const QUANT_K: usize = 1024;
pub(super) const QUANT_TOKENS: usize = 8;

/// The slot rows of a gathering quantizer: every token twice, in a scrambled order.
fn bucket_rows(tokens: usize) -> Vec<u32> {
    (0..2 * tokens)
        .map(|s| ((s * 5 + 3) % tokens) as u32)
        .collect()
}

pub(super) fn quant_case(gather: bool, hi: bool) -> DirectCase {
    let stem = match (gather, hi) {
        (false, false) => "quant_q8",
        (false, true) => "quant_q8_hi",
        (true, false) => "quant_q8_gather",
        (true, true) => "quant_q8_gather_hi",
    };
    DirectCase {
        family: "moe_quant",
        label: format!("{stem} tokens={QUANT_TOKENS} k={QUANT_K}"),
        stems: vec![stem],
        judged: stem,
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let k = QUANT_K;
            let x = outlier_rows(QUANT_TOKENS, k, 0x9a17, OUTLIER);
            let bx = up_f32(be, &x, BufferUsage::Activations);
            let rows: Vec<u32> = if gather {
                bucket_rows(QUANT_TOKENS)
            } else {
                (0..QUANT_TOKENS as u32).collect()
            };
            let bufs = quant_bufs(be, rows.len(), k);
            let br = up_u32(be, &rows);
            record(be, |rec| {
                let h = hi.then_some(bufs[3].as_ref());
                if gather {
                    rec.quant_q8_gather_with(
                        bx.as_ref(),
                        br.as_ref(),
                        bufs[0].as_ref(),
                        bufs[1].as_ref(),
                        bufs[2].as_ref(),
                        h,
                        rows.len(),
                        k,
                    );
                } else {
                    rec.quant_q8_with(
                        bx.as_ref(),
                        bufs[0].as_ref(),
                        bufs[1].as_ref(),
                        bufs[2].as_ref(),
                        h,
                        rows.len(),
                        k,
                    );
                }
                Ok(())
            })?;
            let got = stored(be, &bufs, rows.len(), k, hi);
            let src: Vec<&[f32]> = rows
                .iter()
                .map(|&t| &x[t as usize * k..(t as usize + 1) * k])
                .collect();
            Ok(judge_quant(&src, &got, k, hi))
        }),
    }
}
