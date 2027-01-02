//! What a reference run is as bytes: the encoding of a cache entry's payload.
use crate::seam::{ForcedLogits, GraphShape, Routing};
use anyhow::{Result, anyhow, bail, ensure};

/// A [`ForcedLogits`] of the CPU reference in a defined encoding, field by field, little-endian:
/// `vocab`, `prefill_rows`, the chunk starts, the positions, the sequence, the logits' bits, the
/// routing (a tag, then its layers, `n_used`, `n_expert`, ids and scores' bits), the graph shape
/// (`combined_gu`, `gated_rmsnorm`, `canvas_in_graph`, `sparse_sc`, `sc_softmax_linear` and
/// `embed_transpose` as a byte each, then the chunk height behind a tag) — the shape
/// `GraphShape::of` reads off the run's backend, the model file and the configuration. An error
/// for a run that built kernels, used the packed int8 dot or reported what its dispatches computed
/// in: the CPU does none of these, and none is read back.
pub fn encode(f: &ForcedLogits) -> Result<Vec<u8>> {
    ensure!(
        f.kernels.is_empty()
            && !f.i8_dot
            && !f.f16_coopmat
            && !f.float_coopmat
            && !f.quant_coopmat
            && !f.coopmat_fresh_acc
            && f.device_arch.is_none()
            && f.device_driver.is_none()
            && f.device_integrated.is_none()
            && f.device_id.is_none()
            && f.precision.is_none(),
        "a run that built kernels, used GPU capabilities or reported its precision is not a CPU \
         reference run"
    );
    let mut out = Vec::with_capacity(f.logits.len() * 4 + f.seq.len() * 4 + 64);
    let u = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
    u(&mut out, f.vocab as u64);
    u(&mut out, f.prefill_rows as u64);
    u(&mut out, f.denoise_rows as u64);
    u(&mut out, f.chunk_starts.len() as u64);
    for &p in &f.chunk_starts {
        u(&mut out, p as u64);
    }
    u(&mut out, f.positions.len() as u64);
    for &p in &f.positions {
        u(&mut out, p as u64);
    }
    u(&mut out, f.seq.len() as u64);
    out.extend(f.seq.iter().flat_map(|t| t.to_le_bytes()));
    u(&mut out, f.logits.len() as u64);
    out.extend(f.logits.iter().flat_map(|x| x.to_bits().to_le_bytes()));
    match &f.routing {
        None => out.push(0),
        Some(r) => {
            out.push(1);
            encode_routing(&mut out, r);
        }
    }
    out.push(f.shape.combined_gu.into());
    out.push(f.shape.gated_rmsnorm.into());
    out.push(f.shape.canvas_in_graph.into());
    out.push(f.shape.sparse_sc.into());
    out.push(f.shape.sc_softmax_linear.into());
    out.push(f.shape.embed_transpose.into());
    match f.shape.ubatch {
        None => out.push(0),
        Some(rows) => {
            out.push(1);
            u(&mut out, rows as u64);
        }
    }
    Ok(out)
}

pub(super) fn encode_routing(out: &mut Vec<u8>, r: &Routing) {
    let u = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
    u(out, r.layers.len() as u64);
    for &l in &r.layers {
        u(out, l as u64);
    }
    u(out, r.n_used as u64);
    u(out, r.n_expert as u64);
    u(out, r.ids.len() as u64);
    out.extend(r.ids.iter().flat_map(|t| t.to_le_bytes()));
    u(out, r.scores.len() as u64);
    out.extend(r.scores.iter().flat_map(|x| x.to_bits().to_le_bytes()));
}

/// [`encode`]'s inverse. An error for bytes it did not write (a short field, a length past the end,
/// anything left over) and for a run whose rows do not fit its positions and sequence.
pub fn decode(b: &[u8]) -> Result<ForcedLogits> {
    let mut r = Reader(b);
    let vocab = r.usize()?;
    let prefill_rows = r.usize()?;
    let denoise_rows = r.usize()?;
    let n = r.usize()?;
    let chunk_starts = (0..n).map(|_| r.usize()).collect::<Result<_>>()?;
    let n = r.usize()?;
    let positions: Vec<usize> = (0..n).map(|_| r.usize()).collect::<Result<_>>()?;
    let seq = r.u32s()?;
    let logits = r.f32s()?;
    let routing = match r.take(1)?[0] {
        0 => None,
        1 => {
            let n = r.usize()?;
            let layers = (0..n).map(|_| r.usize()).collect::<Result<_>>()?;
            Some(Routing {
                layers,
                n_used: r.usize()?,
                n_expert: r.usize()?,
                ids: r.u32s()?,
                scores: r.f32s()?,
            })
        }
        t => bail!("routing tag {t}"),
    };
    let combined_gu = match r.take(1)?[0] {
        0 => false,
        1 => true,
        t => bail!("combined_gu byte {t}"),
    };
    let gated_rmsnorm = match r.take(1)?[0] {
        0 => false,
        1 => true,
        t => bail!("gated_rmsnorm byte {t}"),
    };
    let canvas_in_graph = match r.take(1)?[0] {
        0 => false,
        1 => true,
        t => bail!("canvas_in_graph byte {t}"),
    };
    let sparse_sc = match r.take(1)?[0] {
        0 => false,
        1 => true,
        t => bail!("sparse_sc byte {t}"),
    };
    let sc_softmax_linear = match r.take(1)?[0] {
        0 => false,
        1 => true,
        t => bail!("sc_softmax_linear byte {t}"),
    };
    let embed_transpose = match r.take(1)?[0] {
        0 => false,
        1 => true,
        t => bail!("embed_transpose byte {t}"),
    };
    let ubatch = match r.take(1)?[0] {
        0 => None,
        1 => Some(r.usize()?),
        t => bail!("ubatch tag {t}"),
    };
    ensure!(r.0.is_empty(), "{} bytes past the end", r.0.len());
    // What the gate slices a run by: a row per position, the prefill's and denoise's rows among
    // them, a token fed for every decode step, and every non-denoise position inside the sequence.
    let decode_end = positions.len().checked_sub(denoise_rows);
    ensure!(
        positions.len().checked_mul(vocab) == Some(logits.len())
            && decode_end
                .and_then(|end| end.checked_sub(prefill_rows))
                .is_some_and(|steps| steps <= seq.len())
            && decode_end.is_some_and(|end| positions[..end].iter().all(|&p| p < seq.len())),
        "the run's rows do not fit: {} positions, {prefill_rows} of them prefilled, \
         {denoise_rows} denoised, {vocab} logits a row, {} logits, {} tokens",
        positions.len(),
        logits.len(),
        seq.len()
    );
    Ok(ForcedLogits {
        positions,
        logits,
        vocab,
        prefill_rows,
        denoise_rows,
        seq,
        kernels: Vec::new(),
        i8_dot: false,
        f16_coopmat: false,
        float_coopmat: false,
        quant_coopmat: false,
        coopmat_fresh_acc: false,
        device_arch: None,
        device_driver: None,
        device_integrated: None,
        device_id: None,
        routing,
        chunk_starts,
        precision: None,
        shape: GraphShape {
            combined_gu,
            gated_rmsnorm,
            canvas_in_graph,
            sparse_sc,
            sc_softmax_linear,
            embed_transpose,
            ubatch,
        },
    })
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(n <= self.0.len(), "a field runs past the end");
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn usize(&mut self) -> Result<usize> {
        let v = u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .expect("take returns as many bytes as asked"),
        );
        usize::try_from(v).map_err(|_| anyhow!("{v} does not fit a usize"))
    }

    fn words(&mut self) -> Result<impl Iterator<Item = [u8; 4]> + 'a> {
        let n = self.usize()?;
        let bytes = self.take(
            n.checked_mul(4)
                .ok_or_else(|| anyhow!("a length overflows"))?,
        )?;
        Ok(bytes.as_chunks::<4>().0.iter().copied())
    }

    fn u32s(&mut self) -> Result<Vec<u32>> {
        Ok(self.words()?.map(u32::from_le_bytes).collect())
    }

    fn f32s(&mut self) -> Result<Vec<f32>> {
        Ok(self
            .words()?
            .map(|w| f32::from_bits(u32::from_le_bytes(w)))
            .collect())
    }
}

/// Whether two runs are the same, bit for bit, in every field the cache stores.
pub(super) fn same_bits(a: &ForcedLogits, b: &ForcedLogits) -> Result<bool> {
    Ok(encode(a)? == encode(b)?)
}
