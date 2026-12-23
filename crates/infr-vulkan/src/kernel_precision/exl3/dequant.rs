//! The dequant family: a trellis, the GPU's `W_hat` of it and the host decoder's.

use super::*;

/// A trellis of `in_f × out_f` weights at `bits` bits each: any bits are a valid trellis.
pub(super) fn trellis(in_f: usize, out_f: usize, bits: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg::new(seed);
    (0..in_f * out_f * bits / 8)
        .map(|_| rng.bits() as u8)
        .collect()
}

/// Run the dequant build of `tiles` tiles per workgroup: `W_hat`'s f16 bits.
pub(super) fn run_dequant(
    be: &crate::VulkanBackend,
    t: &[u8],
    (in_f, out_f, bits, tiles): (usize, usize, usize, usize),
) -> Result<Vec<u16>, String> {
    let bt = up(be, t, BufferUsage::Activations);
    let dst = zeros(be, in_f * out_f * 2);
    record(be, |rec| {
        rec.exl3_dequant_tiles(bt.as_ref(), dst.as_ref(), in_f, out_f, bits, tiles)
            .map_err(|e| e.to_string())
    })?;
    Ok(bytemuck::cast_slice(&down(be, dst.as_ref(), in_f * out_f * 2)).to_vec())
}

/// The host decoder's `W_hat` bits at `bits` bits, in the GPU's layout: `exl3_dequant` stores
/// `[out][in]` (the f16 GEMM's weight), `dequant_exl3_rotated` returns `[in][out]`.
pub(super) fn host_what(t: &[u8], in_f: usize, out_f: usize, bits: usize) -> Vec<u16> {
    let w = infr_gguf::exl3::dequant_exl3_rotated(t, in_f, out_f, bits).expect("a whole trellis");
    (0..in_f * out_f)
        .map(|i| w[(i % in_f) * out_f + i / in_f].to_bits())
        .collect()
}

/// `got` against `want`, bit for bit.
pub(super) fn judge_exact(got: &[u16], want: &[u16]) -> Judged {
    let bad = got.iter().zip(want).filter(|(a, b)| a != b).count();
    Judged {
        score: None,
        rms: false,
        fail: (bad > 0).then(|| format!("{bad} of {} elements differ from the host", want.len())),
        note: format!("{} elements bit for bit", want.len()),
        order: Vec::new(),
    }
}

pub(super) const DEQUANT_IN: usize = 256;
pub(super) const DEQUANT_OUT: usize = 128;

pub(super) fn dequant_case(bits: usize, tiles: usize) -> DirectCase {
    let stem = match tiles {
        2 => "exl3_dequant_t2",
        4 => "exl3_dequant_t4",
        _ => "exl3_dequant_t8",
    };
    DirectCase {
        family: "exl3_dequant",
        label: format!("bits={bits} in={DEQUANT_IN} out={DEQUANT_OUT}"),
        stems: vec![stem],
        judged: stem,
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let t = trellis(
                DEQUANT_IN,
                DEQUANT_OUT,
                bits,
                bits as u64 * 97 + tiles as u64,
            );
            let got = run_dequant(be, &t, (DEQUANT_IN, DEQUANT_OUT, bits, tiles))?;
            Ok(judge_exact(
                &got,
                &host_what(&t, DEQUANT_IN, DEQUANT_OUT, bits),
            ))
        }),
    }
}
