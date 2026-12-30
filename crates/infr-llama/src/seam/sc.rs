//! DiffusionGemma self-conditioning: the host self-cond MLP, the in-graph soft-embedding weight
//! builder, and the canvas-denoise request and plan-cache types.
use super::runner::DecodeHandles;
use crate::Config;
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Plan};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_gguf::Gguf;

/// The compiled denoise graphs of ONE `(cc, p, route)` shape — one per self-conditioning shape
/// (`DenoisePlan`): a block's step 0 runs with self-conditioning off and its steps 1+ with it on,
/// and on a backend whose graph varies with SC (Vulkan, Metal, an emulated canvas-in-graph CPU
/// run) those are TWO graphs (`gpu_sc: Some(false)` vs `Some(true)`, see `build_graph`'s doc).
/// Both stay compiled for the shape, so an SC on/off transition replays the other graph instead
/// of rebuilding the one it replaced. A plain CPU run (host SC: the graph never varies with SC)
/// builds only the no-SC plan.
///
/// Keyed by `(cc, p, route)` — `cc` (canvas length) is the model's fixed `canvas_length` within a
/// session and `p` (prompt length) only changes when a block commits and the next block's
/// prefill grows the prefix, so within one block every step hits this cache: only the canvas
/// hidden/positions get re-uploaded into the buffers held here, the plans themselves replay.
pub(super) struct DenoiseCache {
    pub(super) cc: usize,
    pub(super) p: usize,
    /// What the plans read back of the routers for a `RouteTap`, `None` for an untapped call: a
    /// part of the key, since it adds ops and inputs.
    pub(super) route: Option<super::routing::RouteAsk>,
    /// Indexed by whether the plan holds the in-graph SC subgraph (`ScMode::plan_sc`): `[0]` the
    /// no-SC plan, `[1]` the SC plan.
    pub(super) plans: [Option<DenoisePlan>; 2],
}

/// One compiled denoise graph of a [`DenoiseCache`] shape and the buffers it keeps.
pub(super) struct DenoisePlan {
    pub(super) plan: Box<dyn Plan>,
    pub(super) dh: DecodeHandles,
    pub(super) hidden_buf: Box<dyn Buffer>,
    pub(super) pos_buf: Box<dyn Buffer>,
    /// `None` on Vulkan, Metal, and on a CPU backend that asked for the canvas in its graph
    /// (docs/models/diffusion-gemma.md), which bind `dh.logits` to `SeamKv::sc_ping` (a
    /// session-persistent ping-pong pair) instead of a buffer owned by this per-plan cache — see
    /// the denoise call site. `Some` on a plain CPU run, which keeps the per-plan-owned output
    /// buffer.
    pub(super) logits_buf: Option<Box<dyn Buffer>>,
}

/// The one-op graph of [`Op::EbSample`] over `[rows, vocab]` canvas logits, run on each step's
/// freshly written logits after that step's forward. It depends on the canvas length and the
/// model's vocabulary only, so a session keeps it (`SeamKv::eb_plan`) across the canvas plan's
/// rebuilds.
pub(super) struct EbPlan {
    plan: Box<dyn Plan>,
    /// The canvas length the plan was compiled for.
    pub(super) rows: usize,
    x: TensorId,
    draws: TensorId,
    argmax: TensorId,
    entropy: TensorId,
    sampled: TensorId,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl EbPlan {
    pub(super) fn new(be: &dyn Backend, rows: usize, vocab: usize) -> AResult<Self> {
        let f32d = |shape| TensorDesc::new(shape, DType::F32);
        let mut g = Graph::new();
        let x = g.input(f32d(vec![rows, vocab]));
        let draws = g.input(f32d(vec![rows + 1]));
        let [argmax, entropy, sampled] = [(); 3].map(|()| g.output(f32d(vec![rows])));
        g.push(Op::EbSample {
            x,
            draws,
            dst_argmax: argmax,
            dst_entropy: entropy,
            dst_sampled: sampled,
            rows: rows as u32,
            n: vocab as u32,
        });
        Ok(Self {
            plan: be.compile(&g).map_err(|e| anyhow!("{e}"))?,
            rows,
            x,
            draws,
            argmax,
            entropy,
            sampled,
        })
    }

    /// Reduce `logits` with the host-drawn uniforms `u`, one per row, under `temp_inv`.
    pub(super) fn run(
        &self,
        be: &dyn Backend,
        logits: &dyn Buffer,
        u: &[f32],
        temp_inv: f32,
    ) -> AResult<EbReduced> {
        let rows = self.rows;
        if u.len() != rows {
            return Err(anyhow!(
                "denoise: u length {} != {rows} (canvas rows)",
                u.len()
            ));
        }
        let mut draws = u.to_vec();
        draws.push(temp_inv);
        let alloc = |bytes, usage| be.alloc(bytes, usage).map_err(|e| anyhow!("{e}"));
        let draws_buf = alloc(draws.len() * 4, BufferUsage::Staging)?;
        be.upload(draws_buf.as_ref(), bytemuck::cast_slice(&draws))
            .map_err(|e| anyhow!("{e}"))?;
        let argmax_buf = alloc(rows * 4, BufferUsage::Readback)?;
        let entropy_buf = alloc(rows * 4, BufferUsage::Readback)?;
        let sampled_buf = alloc(rows * 4, BufferUsage::Readback)?;
        let mut b = Bindings::new();
        b.bind(self.x, logits);
        b.bind(self.draws, draws_buf.as_ref());
        b.bind(self.argmax, argmax_buf.as_ref());
        b.bind(self.entropy, entropy_buf.as_ref());
        b.bind(self.sampled, sampled_buf.as_ref());
        be.execute(self.plan.as_ref(), &b)?;
        let mut argmax = vec![0u32; rows];
        be.download(argmax_buf.as_ref(), bytemuck::cast_slice_mut(&mut argmax))
            .map_err(|e| anyhow!("{e}"))?;
        let mut entropy = vec![0f32; rows];
        be.download(entropy_buf.as_ref(), bytemuck::cast_slice_mut(&mut entropy))
            .map_err(|e| anyhow!("{e}"))?;
        let mut sampled = vec![0u32; rows];
        be.download(sampled_buf.as_ref(), bytemuck::cast_slice_mut(&mut sampled))
            .map_err(|e| anyhow!("{e}"))?;
        Ok(EbReduced {
            argmax,
            entropy,
            sampled,
        })
    }
}

/// DiffusionGemma's self-conditioning gated-MLP weights, dequantized ONCE (see
/// `SeamKv::self_cond_w`) instead of on every `diffusion_self_cond` call.
pub(super) struct SelfCondWeights {
    pub(super) pre_norm: Vec<f32>,
    pub(super) gate_w: Vec<f32>, // [nff, ne]
    pub(super) up_w: Vec<f32>,   // [nff, ne]
    pub(super) down_w: Vec<f32>, // [ne, nff]
    /// f16 copy of `token_embd` (row-major [vocab, ne], f16 bits) for the SC soft-embed: the
    /// vocab-tiled loop is L3-BANDWIDTH-bound (each canvas row re-reads the tile from L3 —
    /// FMA alone measured neutral), so halving the element width halves the traffic. Same
    /// precision as the reference, whose `sc_embT` is f16 (its CPU matmul then also converts
    /// through f16). Built once per session.
    pub(super) emb16: Vec<u16>,
}

impl SelfCondWeights {
    /// Dequantize the self-cond MLP tensors from `g` and convert `token_embd` (the host f32
    /// `[vocab, ne]` table) to [`emb16`](Self::emb16). Once per session: four
    /// `load_tensor_dequant`s every step are too slow.
    pub(super) fn load(g: &Gguf, token_embd: &[f32]) -> AResult<Self> {
        let (pre_norm, _) = crate::load_tensor_dequant(g, "self_cond_pre_norm.weight")?;
        let (gate_w, _) = crate::load_tensor_dequant(g, "self_cond_gate.weight")?; // [nff, ne]
        let (up_w, _) = crate::load_tensor_dequant(g, "self_cond_up.weight")?; // [nff, ne]
        let (down_w, _) = crate::load_tensor_dequant(g, "self_cond_down.weight")?; // [ne, nff]

        // One-time f16 conversion of the embedding table (see `SelfCondWeights::emb16`).
        let mut emb16 = vec![0u16; token_embd.len()];
        {
            use rayon::prelude::*;
            emb16
                .par_chunks_mut(1 << 16)
                .zip(token_embd.par_chunks(1 << 16))
                .for_each(|(dst, src)| {
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = half::f16::from_f32(v).to_bits();
                    }
                });
        }
        Ok(Self {
            pre_norm,
            gate_w,
            up_w,
            down_w,
            emb16,
        })
    }
}

/// Size `ping` — the denoise loop's ping-pong canvas-logits pair (`SeamKv::sc_ping`) — for a
/// `bytes`-byte `[cc, vocab]` output, allocating it on first use and REallocating it when the
/// canvas length changed: each step binds a buffer as the whole `[cc, vocab]` LM-head output, so a
/// pair sized for a shorter canvas would be written past its end. `ready` makes whatever goes with
/// a new pair (zeroed: it holds no previous step's logits) before the pair is stored, so an error
/// from it, like one from an allocation, leaves `ping` as it was.
pub(super) fn ensure_sc_ping(
    be: &dyn Backend,
    ping: &mut Option<[Box<dyn Buffer>; 2]>,
    bytes: usize,
    ready: impl FnOnce(&[Box<dyn Buffer>; 2]) -> AResult<()>,
) -> AResult<()> {
    if ping.as_ref().is_some_and(|p| p[0].len_bytes() == bytes) {
        return Ok(());
    }
    let pair = [
        be.alloc(bytes, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?,
        be.alloc(bytes, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?,
    ];
    ready(&pair)?;
    *ping = Some(pair);
    Ok(())
}

/// DiffusionGemma self-conditioning block (see docs/models/diffusion-gemma.md's "Self-
/// conditioning is ON by default" and the reference's `dg_canvas_embed`): given the PREVIOUS
/// step's raw canvas logits `[cc, vocab]`, returns the additive signal `sc_sig` (`[cc, ne]`) the
/// caller adds to the scaled canvas embedding before the weightless rms-norm.
/// `sc_sig[row] = sc_down @ (gelu_tanh(sc_gate @ n) * (sc_up @ n))`, `n = rmsnorm(soft,
/// sc_pre_norm)`, `soft = softmax(logits·temp_inv) @ token_embd · √n_embd`.
///
/// Runs entirely on the HOST: `soft` is a `[vocab]`-wide weighted sum of embedding rows, computed
/// directly against the CPU runner's already-dequantized `token_embd` table (a vocab-tiled
/// threaded GEMM — see the `SC_VT` comment in the body) rather than materializing the
/// reference's second on-device transposed-embedding
/// weight (`sc_embT`). CPU keeps this host path (this function). The Vulkan denoise path runs
/// its SC block IN-GRAPH instead (a `sc_embT` device weight + `Op::Softmax` +
/// `Op::Linear`/`Op::GatedAct` — see the SC subgraph in `emit_prologue` and `build_sc_embt` below)
/// since the host matvec here was most of a Vulkan denoise step's wall time, and Metal takes the
/// same in-graph path (see `ScMode` in `runner/denoise.rs`: Metal's Softmax/Linear ops already
/// cover this shape and dtype).
///
/// `scw` is the ONE-TIME dequant of the self-cond tensors (see `SeamKv::self_cond_w`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn diffusion_self_cond(
    scw: &SelfCondWeights,
    c: &Config,
    sc_logits: &[f32],
    temp_inv: f32,
    cc: usize,
) -> AResult<Vec<f32>> {
    use rayon::prelude::*;
    let ne = c.n_embd;
    let vocab = c.vocab;
    debug_assert_eq!(sc_logits.len(), cc * vocab);
    let (pre_norm, gate_w, up_w, down_w) = (&scw.pre_norm, &scw.gate_w, &scw.up_w, &scw.down_w);
    let nff = gate_w.len() / ne;
    let sqrt_ne = (ne as f32).sqrt();
    let eps = c.rms_eps;
    // probs = softmax(logits * temp_inv) over the FULL vocab, all rows up front ([cc, vocab] —
    // ~1 MB/row; materialized so the soft-embed below can be vocab-TILED across rows).
    let mut probs = vec![0f32; cc * vocab];
    probs
        .par_chunks_mut(vocab)
        .enumerate()
        .for_each(|(row, pr)| {
            let logits_row = &sc_logits[row * vocab..(row + 1) * vocab];
            let mx = logits_row
                .iter()
                .fold(f32::NEG_INFINITY, |m, &v| m.max(v * temp_inv));
            for (p, &v) in pr.iter_mut().zip(logits_row) {
                *p = v * temp_inv - mx;
            }
            infr_core::math::exp_slice(pr);
            let mut denom = 0f32;
            for &p in pr.iter() {
                denom += p;
            }
            for p in pr.iter_mut() {
                *p /= denom;
            }
        });
    // soft = (probs @ token_embd) — a [ne] weighted sum over ALL vocab rows per canvas row
    // (token_embd is row-major [vocab, ne], already fully dequantized in host memory).
    //
    // TILED over vocab: the naive per-row loop streams the whole [vocab, ne] f32 table once per
    // canvas row, so the DRAM traffic grows with the canvas. Instead each `SC_VT`-row embedding
    // tile (L3-resident) is consumed by ALL cc rows while hot, so the table streams from DRAM ONCE
    // per step. The accumulation uses FMA (`mul_add`): once the tiling made this loop
    // compute-bound, the unfused mul+add pair was the ceiling — the reference (llama.cpp) runs
    // this very matmul as f16 weights with FMA accumulation, so f32+FMA is strictly MORE precise
    // than upstream. Per-(row, e) accumulation order over v is still fixed (ascending).
    let mut soft_all = vec![0f32; cc * ne];
    const SC_VT: usize = 2048;
    for t0 in (0..vocab).step_by(SC_VT) {
        let t1 = (t0 + SC_VT).min(vocab);
        soft_all
            .par_chunks_mut(ne)
            .enumerate()
            .for_each(|(row, sr)| {
                let pr = &probs[row * vocab..(row + 1) * vocab];
                for v in t0..t1 {
                    let p = pr[v];
                    if p == 0.0 {
                        continue;
                    }
                    let row_e = &scw.emb16[v * ne..v * ne + ne];
                    for (s, &e) in sr.iter_mut().zip(row_e) {
                        *s = half::f16::from_bits(e).to_f32().mul_add(p, *s);
                    }
                }
            });
    }
    drop(probs);
    // sc_pre_norm: a NORMAL (weighted) rmsnorm — unlike the canvas embedding's weightless one.
    let mut normed_all = vec![0f32; cc * ne];
    normed_all
        .par_chunks_mut(ne)
        .enumerate()
        .for_each(|(row, nr)| {
            let mut soft = soft_all[row * ne..(row + 1) * ne].to_vec();
            for s in soft.iter_mut() {
                *s *= sqrt_ne;
            }
            let ms: f32 = soft.iter().map(|&x| x * x).sum::<f32>() / ne as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for ((n, &x), &w) in nr.iter_mut().zip(soft.iter()).zip(pre_norm.iter()) {
                *n = x * inv * w;
            }
        });
    drop(soft_all);
    // Gated-GELU MLP: down(gelu_tanh(gate·normed) * (up·normed)) — WEIGHT-row-major loops, same
    // traffic argument as the soft-embed above: the per-canvas-row version streamed the full
    // gate/up/down tables (~400 MB f32) once per row. Parallelizing over WEIGHT rows instead
    // streams each table once per step, with the [cc, ne] activations (2 MB) L3-hot. `act` is
    // kept TRANSPOSED ([nff, cc]) so both phases read/write contiguously. Bit-identical: every
    // per-(row, f) / per-(row, e) dot accumulates in the same ascending element order.
    let mut act_t = vec![0f32; nff * cc];
    act_t.par_chunks_mut(cc).enumerate().for_each(|(f, ar)| {
        let grow = &gate_w[f * ne..f * ne + ne];
        let urow = &up_w[f * ne..f * ne + ne];
        for (row, a) in ar.iter_mut().enumerate() {
            let normed = &normed_all[row * ne..(row + 1) * ne];
            let gd: f32 = grow.iter().zip(normed).map(|(&w, &x)| w * x).sum();
            let ud: f32 = urow.iter().zip(normed).map(|(&w, &x)| w * x).sum();
            // gelu_pytorch_tanh, the CPU backend's gated GELU exactly.
            let gelu = infr_core::math::gelu_tanh(gd);
            *a = gelu * ud;
        }
    });
    drop(normed_all);
    // down phase, also weight-row-major: one [cc]-wide accumulator per output dim `e`, written
    // TRANSPOSED ([ne, cc]) so every read and write streams contiguously; the final [cc, ne]
    // un-transpose is a 2 MB copy — noise next to the streaming reads it buys.
    let mut sig_t = vec![0f32; ne * cc];
    sig_t.par_chunks_mut(cc).enumerate().for_each(|(e, acc)| {
        let drow = &down_w[e * nff..e * nff + nff];
        for (f, &w) in drow.iter().enumerate() {
            let arow = &act_t[f * cc..(f + 1) * cc];
            for (a, &x) in acc.iter_mut().zip(arow) {
                *a = x.mul_add(w, *a);
            }
        }
    });
    let mut sig = vec![0f32; cc * ne];
    sig.par_chunks_mut(ne).enumerate().for_each(|(row, out)| {
        for (e, o) in out.iter_mut().enumerate() {
            *o = sig_t[e * cc + row];
        }
    });
    Ok(sig)
}

/// Build the in-graph SC soft-embedding weight ONCE (see `SeamKv::sc_embt`) —
/// `token_embd` (already dequantized to f32 host-side, row-major `[vocab, ne]`) TRANSPOSED to f16
/// `[ne, vocab]` row-major (row `e` holds embedding dim `e` across every vocab token), matching
/// `Op::Linear`'s `weight: [out_f, in_f]` convention exactly like the reference's `sc_embT` /
/// `dg_ensure_sc_embT` — the difference being the reference dequantizes `tok_embd` FROM the GGUF
/// dtype on the host, while this runner already has it in f32 (`token_embd`), so this is a plain
/// transpose+cast. Threaded over embedding rows (each row's inner loop reads `token_embd` with a
/// `ne`-element stride — cache-unfriendly, but this runs ONCE per session).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn build_sc_embt(
    be: &dyn Backend,
    token_embd: &[f32],
    ne: usize,
    vocab: usize,
) -> AResult<std::sync::Arc<dyn Buffer>> {
    use half::f16;
    use rayon::prelude::*;
    let mut dst = vec![0u16; ne * vocab]; // f16 bits, row-major [ne, vocab]
    dst.par_chunks_mut(vocab).enumerate().for_each(|(e, row)| {
        for (v, out_v) in row.iter_mut().enumerate() {
            *out_v = f16::from_f32(token_embd[v * ne + e]).to_bits();
        }
    });
    let buf = be
        .alloc(dst.len() * 2, BufferUsage::Weights)
        .map_err(|e| anyhow!("{e}"))?;
    be.upload(buf.as_ref(), bytemuck::cast_slice(&dst))
        .map_err(|e| anyhow!("{e}"))?;
    Ok(std::sync::Arc::from(buf))
}

/// How a denoise step obtains its previous canvas logits for self-conditioning.
#[derive(Clone, Copy)]
pub enum ScLogits<'a> {
    /// Self-conditioning off (`sc_use = 0`, matching the reference's step-0 gate).
    Off,
    /// Self-conditioning on, reading the backend's kept ping slot on Vulkan, Metal, and on an
    /// emulated ping-path CPU backend (zero host upload; the slice may be empty on those paths
    /// past the slot's first call), or the given `[C * vocab]` slice on the plain host path.
    Kept(&'a [f32]),
    /// Self-conditioning on, writing the given `[C * vocab]` host logits into the backend's ping
    /// read slot before executing (on Vulkan, Metal, and emulated ping-path CPU) or using them
    /// directly on the plain host path, so every side conditions on the exact same reference
    /// logits.
    Supplied(&'a [f32]),
}

impl<'a> ScLogits<'a> {
    /// Whether this step self-conditions.
    pub(crate) fn is_on(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// The host slice when self-conditioning is on, or `None` when [`Self::Off`].
    pub(crate) fn slice(self) -> Option<&'a [f32]> {
        match self {
            Self::Off => None,
            Self::Kept(s) | Self::Supplied(s) => Some(s),
        }
    }
}

/// DiffusionGemma canvas-denoise request (see docs/models/diffusion-gemma.md): short-circuits
/// `generate_dense_backend` into ONE forward over the `canvas_tokens.len()` canvas rows, reusing
/// the session's already-prefilled prompt KV (rows `0..P`, `P = state.cached.len()` — the prior
/// causal prefill call's materialized prompt). Mirrors the `verify` early-return below (same
/// short-circuit style) but for the bidirectional canvas mask + decoder scalars + self-cond.
pub struct DenoiseReq<'a> {
    pub canvas_tokens: &'a [u32],
    /// Previous step's raw (pre-softmax, post-softcap) canvas logits `[C * vocab]`, for self-
    /// conditioning ([`ScLogits`]).
    pub sc_logits: ScLogits<'a>,
    /// Self-conditioning softmax temperature divisor (`probs = softmax(sc_logits · temp_inv)`).
    /// Unused when `sc_logits` is `None`.
    pub temp_inv: f32,
    /// Filled with `[C * vocab]` raw logits (pre-softmax, post-softcap) on success — UNLESS the
    /// GPU reducer ran this call (`reduced` comes back `Some`), in which case this is left empty
    /// (no full download — see `u`'s doc).
    pub out_logits: &'a mut Vec<f32>,
    /// `Some` when the caller wants THIS step's raw logits
    /// reduced on the backend into {argmax, entropy, sampled} instead of downloaded whole (see
    /// [`Op::EbSample`]) — `Some(u)` where `u` is `canvas_tokens.len()` host-drawn uniform
    /// `[0,1)` floats (the seeded CDF-inversion draw, `Rng::next_f32_01` per canvas row). `None`
    /// takes the ordinary full-logits path, as the CPU session does.
    pub u: Option<&'a [f32]>,
    /// This step's sampler temperature divisor (`softmax(raw * sample_temp_inv)`, i.e.
    /// `denoise_block`'s local `temp_inv` — NOT `Self::temp_inv`, which is the PREVIOUS step's
    /// self-conditioning divisor). Only meaningful when `u` is `Some`.
    pub sample_temp_inv: f32,
    /// Filled `Some` iff the reducer ran this call, which is when `u` is `Some`. `None` on entry;
    /// still `None` on return means the caller must read the (fully populated) `out_logits`
    /// instead.
    pub reduced: &'a mut Option<EbReduced>,
}

/// One denoise step's sampler state reduced on the backend, one entry per canvas row — the
/// `argmax`/`entropy`/`sampled` triple `diffusion.rs::denoise_block`'s host reduction computes from
/// the FULL downloaded `[C, vocab]` logits. The same math; a GPU's bits differ (see the op's doc).
/// `sampled[pos]` is only ever consumed by the caller for positions this step's entropy bound
/// actually ACCEPTS (see `denoise_block`'s accept loop) — the renoise path never reads it.
// `pub` (not `pub(crate)`): both types below flow through `DiffusionSession::denoise`'s return
// type, and that trait is `pub` (`crate::diffusion`) — a private type in a public trait's
// signature is a hard compile error, not just a lint.
pub struct EbReduced {
    pub argmax: Vec<u32>,
    pub entropy: Vec<f32>,
    pub sampled: Vec<u32>,
}

/// A [`crate::diffusion::DiffusionSession::denoise`] call's outcome — either the ordinary full
/// `[C, vocab]` raw logits (CPU always; GPU when the reducer wasn't requested) or this step's
/// sampler state already reduced on the GPU (Vulkan & Metal).
pub enum DenoiseOutcome {
    Logits(Vec<f32>),
    Reduced(EbReduced),
}

#[cfg(test)]
mod tests {
    use super::{EbPlan, ensure_sc_ping};
    use infr_core::backend::Buffer;

    /// The pair follows the canvas: allocated on first use, kept while the size holds, and
    /// regrown when a longer canvas arrives (each buffer is bound as the whole `[cc, vocab]`
    /// output, so the old pair would be written past its end). A regrow whose `ready` fails keeps
    /// the old pair.
    #[test]
    fn sc_ping_follows_the_canvas_size() {
        let be = infr_cpu::CpuBackend::new();
        let mut ping: Option<[Box<dyn Buffer>; 2]> = None;
        let (short, long) = (4 * 16 * 4, 8 * 16 * 4);
        let len = |p: &Option<[Box<dyn Buffer>; 2]>| {
            let p = p.as_ref().expect("allocated");
            (p[0].len_bytes(), p[1].len_bytes())
        };
        // Whether `ready` ran, which it does for a new pair only.
        let ensure = |ping: &mut _, bytes| {
            let mut made = false;
            ensure_sc_ping(&be, ping, bytes, |_| {
                made = true;
                Ok(())
            })
            .unwrap();
            made
        };
        assert!(ensure(&mut ping, short));
        assert_eq!(len(&ping), (short, short));
        assert!(!ensure(&mut ping, short), "same size: kept");
        assert!(ensure(&mut ping, long), "longer canvas: regrown");
        assert_eq!(len(&ping), (long, long));
        ensure_sc_ping(&be, &mut ping, 2 * long, |_| {
            Err(anyhow::anyhow!("not ready"))
        })
        .expect_err("the failed `ready`");
        assert_eq!(len(&ping), (long, long), "the old pair stays");
    }

    /// The plan hands the op its draws and temperature and reads its three results back: each row
    /// is the reference's row function on that row, and a second step reuses the plan.
    #[test]
    fn eb_plan_reduces_each_row_of_the_bound_logits() {
        use infr_core::backend::{Backend, BufferUsage};
        let be = infr_cpu::CpuBackend::new();
        let (rows, vocab) = (2usize, 5usize);
        let logits: [f32; 10] = [0.0, 2.0, 1.0, 0.5, -1.0, 3.0, 0.0, 3.0, 1.0, 2.0];
        let lb = be.alloc(rows * vocab * 4, BufferUsage::Readback).unwrap();
        be.upload(lb.as_ref(), bytemuck::cast_slice(&logits))
            .unwrap();
        let plan = EbPlan::new(&be, rows, vocab).unwrap();
        let mut scratch = vec![0f32; vocab];
        for (u, temp_inv) in [([0.1f32, 0.9], 1.0f32), ([0.7, 0.3], 2.5)] {
            let got = plan.run(&be, lb.as_ref(), &u, temp_inv).unwrap();
            for r in 0..rows {
                let row = &logits[r * vocab..(r + 1) * vocab];
                let want = infr_core::sampling::eb_sample_row(row, temp_inv, u[r], &mut scratch);
                assert_eq!(
                    (got.argmax[r], got.entropy[r], got.sampled[r]),
                    want,
                    "row {r} at temp_inv {temp_inv}"
                );
            }
        }
        assert!(plan.run(&be, lb.as_ref(), &[0.5], 1.0).is_err());
    }
}
