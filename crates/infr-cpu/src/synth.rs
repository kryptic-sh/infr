//! Synthetic weights and activation rows for the crate's tests.

use infr_core::tensor::DType;

/// Every weight format whose activations take the 256-element quantizer (`quantize_q8`), and
/// so can meet a sparse part (`Q8::hi`).
pub const Q8_DTYPES: [DType; 16] = [
    DType::Q4K,
    DType::Q6K,
    DType::Q8_0,
    DType::Q5K,
    DType::Q2K,
    DType::Q3K,
    DType::Iq4Xs,
    DType::Iq2S,
    DType::Iq2Xs,
    DType::Iq2Xxs,
    DType::Iq1S,
    DType::Iq1M,
    DType::Iq3S,
    DType::Iq3Xxs,
    DType::Tq2_0,
    DType::Tq1_0,
];

/// Every weight format whose activations take the 32-element quantizer (`quantize_q8_32`), and
/// so can meet a sparse part (`Q8x32::hi`). `Q8_0` takes it at widths that are not a multiple of
/// 256 (e.g. 640).
pub const Q8_32_DTYPES: [DType; 13] = [
    DType::Q8_0,
    DType::Q4_0,
    DType::Q4_1,
    DType::Q5_0,
    DType::Q5_1,
    DType::Iq4Nl,
    DType::Mxfp4,
    DType::Nvfp4,
    DType::Q2_0,
    DType::Pq2_0,
    DType::Q1_0,
    DType::Pq1_0,
    DType::Ptq1_0,
];

/// `rows` weight rows of `in_f` in format `dt`: LCG payloads (every code pattern), each
/// block's scales the format's own magnitudes times `scales[k]`, `k` cycling through the
/// list block by block (`(b * 5 + b / 7) % len`) so neighbouring blocks differ.
pub fn synth_weights(
    dt: DType,
    rows: usize,
    in_f: usize,
    seed: u32,
    scales: &[(f32, f32)],
) -> Vec<u8> {
    let spec = infr_core::decode_spec::block_spec(dt);
    let (d, min) = infr_testkit::synth_scales(dt);
    let nblk = rows * in_f / spec.block_elems;
    let mut w = Vec::with_capacity(nblk * spec.block_bytes);
    for b in 0..nblk {
        let mut blk =
            infr_testkit::lcg_bytes(seed ^ (b as u32).wrapping_mul(0x9e37), spec.block_bytes);
        let (fd, fm) = scales[(b * 5 + b / 7) % scales.len()];
        spec.write_scales(&mut blk, d * fd, min * fm);
        w.extend_from_slice(&blk);
    }
    w
}

/// The spike patterns the sparse part's tests feed (`(index, value)` over a rest of
/// magnitude under 1.6, so a spike of 30 or more splits its block): one spike; two in a
/// block; spikes in several blocks; at the first and last index of a block; at the first and
/// last index of 8-, 16- and 32-element sub-blocks; in the last block; two equal; two equal
/// and opposite in one 8-element group; two far apart, whose second needs a second part; one
/// so large that its scale times an f16 maximum overflows. `in_f` is a multiple of 256 of
/// at least 512.
pub fn spike_patterns(in_f: usize) -> Vec<Vec<(usize, f32)>> {
    let last = in_f - 256;
    vec![
        vec![(5, 400.0)],
        vec![(3, 412.5), (7, -129.3)],
        vec![(10, 300.0), (300, -250.0), (last + 77, 500.0)],
        vec![(0, 350.0), (255, -280.0)],
        vec![(256, 200.0), (511, -330.0)],
        vec![(8, 300.0), (15, -200.0)],
        vec![(16, 310.0), (31, -90.0)],
        vec![(32, 250.0), (63, 260.0)],
        vec![(127, -300.0), (128, 300.0)],
        vec![(in_f - 1, -3.0e4)],
        vec![(last, 500.0), (last + 129, 400.0)],
        vec![(40, 300.0), (41, 300.0)],
        vec![(70, 300.0), (71, -300.0)],
        vec![(40, 300.0), (200, -300.0)],
        vec![(3, 3000.0), (20, 941.0625)],
        vec![(9, 1.0e37)],
    ]
}

/// Activation row `r` of `in_f`: ordinary values of magnitude under 1.6 with
/// [`spike_patterns`]' pattern `r % len` placed over them.
pub fn spiky_row(r: usize, in_f: usize) -> Vec<f32> {
    let pats = spike_patterns(in_f);
    let mut x: Vec<f32> = (0..in_f)
        .map(|i| (((i * 29 + r * 13) % 97) as f32 - 48.0) / 31.0)
        .collect();
    for &(i, v) in &pats[r % pats.len()] {
        x[i] = v;
    }
    x
}
/// Deterministic quant weight bytes with every block's f16 scale(s) at `d_offs` set to small
/// finite values (random bits there would be NaN/inf half the time).
pub fn det_quant_rows(rows: usize, nb: usize, blk: usize, d_offs: &[usize], seed: u64) -> Vec<u8> {
    let mut rng = rngr::XorShift64::new(seed.wrapping_mul(rngr::GOLDEN_GAMMA) | 1);
    let mut w: Vec<u8> = (0..rows * nb * blk).map(|_| rng.next_u64() as u8).collect();
    for (k, b) in w.chunks_mut(blk).enumerate() {
        for (j, &off) in d_offs.iter().enumerate() {
            let d = half::f16::from_f32(0.01 + 0.001 * ((k + j) % 7) as f32);
            b[off..off + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    w
}
