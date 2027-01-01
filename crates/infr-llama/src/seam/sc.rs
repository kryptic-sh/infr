//! DiffusionGemma self-conditioning: the host self-cond MLP, the in-graph soft-embedding weight
//! builder, and the canvas-denoise request and plan-cache types.
use super::runner::DecodeHandles;
use super::weights::SeamWeights;
use crate::Config;
use crate::seam::TokenEmbd;
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Buffer, BufferUsage, Plan};
use infr_core::sparse_sc::exp_sparse_sc_row;
use infr_core::tensor::DType;
use infr_gguf::Gguf;

/// The compiled denoise graphs of ONE `(cc, p, route)` shape — one per self-conditioning shape
/// (`DenoisePlan`): a block's step 0 runs with self-conditioning off and its steps 1+ with it on,
/// and on a backend whose graph varies with SC (Vulkan, Metal, an emulated canvas-in-graph CPU
/// run) those are TWO graphs (`gpu_sc: Some(false)` vs `Some(true)`, see `build_graph`'s doc).
/// Both stay compiled for the shape, so an SC on/off transition replays the other graph instead
/// of rebuilding the one it replaced. A plain CPU run (host SC: the graph never varies with SC)
/// builds only the no-SC plan.
///
/// Keyed by `(cc, p, route, reducer, sparse)` — `cc` (canvas length) is the model's fixed
/// `canvas_length` within a session and `p` (prompt length) only changes when a block commits
/// and the next block's prefill grows the prefix, so within one block every step hits this
/// cache: only the canvas hidden/positions (and the reducer's draws) get re-uploaded into the
/// buffers held here, the plans themselves replay.
pub(super) struct DenoiseCache {
    pub(super) cc: usize,
    pub(super) p: usize,
    /// What the plans read back of the routers for a `RouteTap`, `None` for an untapped call: a
    /// part of the key, since it adds ops and inputs.
    pub(super) route: Option<super::routing::RouteAsk>,
    /// Whether the plans fold in `Op::EbSample` (`req.u.is_some()` when they were built): a part
    /// of the key, since it adds an input, the sampler op and its outputs.
    pub(super) reducer: bool,
    /// Whether the plans came from the experimental sparse self-conditioning knob
    /// (`kernels.exp_sparse_sc`): a part of the key, since the SC plan holds `Op::ExpSparseSoft`
    /// (and its dropped-mass output) instead of the dense softmax + `sc_embT` GEMM.
    pub(super) sparse: bool,
    /// Indexed by whether the plan holds the in-graph SC subgraph (`ScMode::plan_sc`): `[0]` the
    /// no-SC plan, `[1]` the SC plan.
    pub(super) plans: [Option<DenoisePlan>; 2],
}

/// One compiled denoise graph of a [`DenoiseCache`] shape and the buffers it keeps.
pub(super) struct DenoisePlan {
    pub(super) plan: Box<dyn Plan>,
    pub(super) dh: DecodeHandles,
    /// The host-gathered canvas rows `[cc, n_embd]` f32 (the `hidden` Input). `None` on the
    /// device session start, where the graph gathers the rows from the resident table and this
    /// plan owns `ids_buf` instead.
    pub(super) hidden_buf: Option<Box<dyn Buffer>>,
    /// The canvas token ids `[cc]` i32 (the `tok_ids` Input) the graph's `Op::EmbedGather` reads
    /// on the device session start: `Some` exactly when `hidden_buf` is `None`.
    pub(super) ids_buf: Option<Box<dyn Buffer>>,
    pub(super) pos_buf: Box<dyn Buffer>,
    /// `None` on Vulkan, Metal, and on a CPU backend that asked for the canvas in its graph
    /// (docs/models/diffusion-gemma.md), which bind `dh.logits` to `SeamKv::sc_ping` (a
    /// session-persistent ping-pong pair) instead of a buffer owned by this per-plan cache — see
    /// the denoise call site. `Some` on a plain CPU run, which keeps the per-plan-owned output
    /// buffer.
    pub(super) logits_buf: Option<Box<dyn Buffer>>,
    /// The sparse self-conditioning's per-step dropped probability mass (`Op::ExpSparseSoft`'s
    /// `dst_dropped`), read back to report the error bound each step. `Some` only on an in-graph
    /// SC plan built with `kernels.exp_sparse_sc` on.
    pub(super) dropped_buf: Option<Box<dyn Buffer>>,
}

/// The entropy-bound sampler's per-session buffers: the per-step `draws` upload, the `[rows]`
/// argmax/entropy/sampled readbacks, and (where the denoise graph declares them) the row `max`
/// and `Z` outputs kept for the fused-softmax op. Allocated once per canvas length and
/// reused every denoise step, with the sampler op folded into the denoise graph itself
/// (`build_denoise_plan`).
///
/// The device step loop (`diffusion.rs`'s `DeviceBlock`, `infr_core::eb_step`) keeps its
/// ping-pong pairs here too: a step writes `argmax[step % 2]`, `accepted[step % 2]`,
/// `state[step % 2]` and `canvas[1 - step % 2]` (the ids the next step's `Op::EmbedGather` reads),
/// so it overwrites nothing its predecessor's unread stop flag or the host's per-step readback
/// needs. `entropy`, `sampled` and `renoise` are single: each step's own, consumed by its own
/// kernel.
pub(super) struct EbBufs {
    pub(super) rows: usize,
    pub(super) draws: Box<dyn Buffer>,
    /// `[rows]` f32 slots holding u32 ids: `argmax[0]` is the host path's readback, and the
    /// device step loop's two slots.
    pub(super) argmax: [Box<dyn Buffer>; 2],
    pub(super) entropy: Box<dyn Buffer>,
    pub(super) sampled: Box<dyn Buffer>,
    pub(super) max: Option<Box<dyn Buffer>>,
    pub(super) z: Option<Box<dyn Buffer>>,
    /// The device step loop's `[rows]` i32 canvas ids per slot (the `Op::EmbedGather` `tok_ids`
    /// input the driver binds), the `[rows]` f32 accepted masks, the `[STATE_WORDS]` f32 loop
    /// states and the `[rows]` i32 renoise upload.
    pub(super) canvas: [Box<dyn Buffer>; 2],
    pub(super) accepted: [Box<dyn Buffer>; 2],
    pub(super) state: [Box<dyn Buffer>; 2],
    pub(super) renoise: Box<dyn Buffer>,
    /// The sampler temperature divisor (`DenoiseReq::sample_temp_inv`) the `max`/`z` buffers
    /// hold statistics for: `Some` only when the last successful step both wrote the logits the
    /// ping read slot holds and reduced its sampler with those statistics outputs (so the two
    /// belong together), `None` after a step that wrote no statistics (no reducer, or no stats
    /// outputs) and after a reallocation or a reset. The next step's `Op::SoftmaxLinear` reads
    /// them as its row `max` and `Z`, so `denoise_forward` refuses unless this equals that step's
    /// self-conditioning `temp_inv`.
    pub(super) stats_temp_inv: Option<f32>,
}

/// Size the reducer buffers for a `rows`-row canvas, allocating on first use and reallocating when
/// the canvas length or `stats` (whether the graph writes the `max`/`Z` outputs) changes. A failed
/// allocation leaves `slot` as it was.
pub(super) fn ensure_eb_bufs(
    be: &dyn Backend,
    slot: &mut Option<EbBufs>,
    rows: usize,
    stats: bool,
) -> AResult<()> {
    if slot
        .as_ref()
        .is_some_and(|b| b.rows == rows && b.max.is_some() == stats)
    {
        return Ok(());
    }
    let alloc = |bytes: usize, usage| be.alloc(bytes, usage).map_err(|e| anyhow!("{e}"));
    let draws = alloc((rows + 1) * 4, BufferUsage::Staging)?;
    let argmax = [
        alloc(rows * 4, BufferUsage::Readback)?,
        alloc(rows * 4, BufferUsage::Readback)?,
    ];
    let entropy = alloc(rows * 4, BufferUsage::Readback)?;
    let sampled = alloc(rows * 4, BufferUsage::Readback)?;
    let (max, z) = if stats {
        (
            Some(alloc(rows * 4, BufferUsage::Readback)?),
            Some(alloc(rows * 4, BufferUsage::Readback)?),
        )
    } else {
        (None, None)
    };
    let canvas = [
        alloc(rows * 4, BufferUsage::Staging)?,
        alloc(rows * 4, BufferUsage::Staging)?,
    ];
    let accepted = [
        alloc(rows * 4, BufferUsage::Readback)?,
        alloc(rows * 4, BufferUsage::Readback)?,
    ];
    let state = [
        alloc(infr_core::eb_step::STATE_WORDS * 4, BufferUsage::Readback)?,
        alloc(infr_core::eb_step::STATE_WORDS * 4, BufferUsage::Readback)?,
    ];
    let renoise = alloc(rows * 4, BufferUsage::Staging)?;
    *slot = Some(EbBufs {
        rows,
        draws,
        argmax,
        entropy,
        sampled,
        max,
        z,
        canvas,
        accepted,
        state,
        renoise,
        stats_temp_inv: None,
    });
    Ok(())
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
    /// The largest L2 norm of any `emb16` row (f16-rounded values): the multiplier that turns a
    /// row's dropped probability mass into the sparse SC error bound.
    pub(super) row_norm_max: f32,
}

/// The largest L2 norm of any `[vocab, ne]` f16 row of `emb16`, summed in f64 — the bound's
/// embedding-row norm, measured on the f16 values the gather reads.
fn f16_rows_max_l2(emb16: &[u16], ne: usize) -> f32 {
    use rayon::prelude::*;
    emb16
        .par_chunks(ne)
        .map(|row| {
            row.iter()
                .map(|&b| {
                    let v = f64::from(half::f16::from_bits(b).to_f32());
                    v * v
                })
                .sum::<f64>()
                .sqrt()
        })
        .reduce(|| 0.0, f64::max) as f32
}

/// The sparse self-conditioning's gather table (`kernels.exp_sparse_sc`): row-major f16
/// `[vocab, ne]` (`token_embd` cast, no transpose — what `Op::ExpSparseSoft` indexes) and the
/// largest L2 norm of its rows, the multiplier turning a step's dropped mass into the error
/// bound. Built once per session in place of [`SelfCondWeights::emb16`]'s device twin
/// (`sc_embt`).
pub(super) struct ScSparseEmb {
    pub(super) buf: std::sync::Arc<dyn Buffer>,
    pub(super) row_norm_max: f32,
}

/// Build [`ScSparseEmb`] once per session from the host `token_embd` table.
pub(super) fn build_sc_sparse_emb(
    be: &dyn Backend,
    token_embd: &[f32],
    ne: usize,
    vocab: usize,
) -> AResult<ScSparseEmb> {
    use half::f16;
    use rayon::prelude::*;
    let mut dst = vec![0u16; vocab * ne];
    dst.par_chunks_mut(1 << 16)
        .zip(token_embd.par_chunks(1 << 16))
        .for_each(|(out, src)| {
            for (o, &v) in out.iter_mut().zip(src) {
                *o = f16::from_f32(v).to_bits();
            }
        });
    let row_norm_max = f16_rows_max_l2(&dst, ne);
    let buf = be
        .alloc(dst.len() * 2, BufferUsage::Weights)
        .map_err(|e| anyhow!("{e}"))?;
    be.upload(buf.as_ref(), bytemuck::cast_slice(&dst))
        .map_err(|e| anyhow!("{e}"))?;
    Ok(ScSparseEmb {
        buf: std::sync::Arc::from(buf),
        row_norm_max,
    })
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
        // `pre_norm` is the `[ne]` self-cond pre-norm weight: the embedding row width.
        let ne = pre_norm.len();
        let row_norm_max = f16_rows_max_l2(&emb16, ne);
        Ok(Self {
            pre_norm,
            gate_w,
            up_w,
            down_w,
            emb16,
            row_norm_max,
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
/// `scw` is the ONE-TIME dequant of the self-cond tensors (see `SeamKv::self_cond_w`). With
/// `sparse_k = Some(k)` the experimental sparse path (`kernels.exp_sparse_sc`) keeps only each
/// row's `k` largest probabilities and sums those `k` embedding rows
/// ([`infr_core::sparse_sc::exp_sparse_sc_row`]); the returned number is the largest dropped
/// probability mass over the rows (`0.0` on the dense path), which times
/// [`SelfCondWeights::row_norm_max`] is the sparse error bound.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn diffusion_self_cond(
    scw: &SelfCondWeights,
    c: &Config,
    sc_logits: &[f32],
    temp_inv: f32,
    cc: usize,
    sparse_k: Option<usize>,
) -> AResult<(Vec<f32>, f32)> {
    use rayon::prelude::*;
    let ne = c.n_embd;
    let vocab = c.vocab;
    debug_assert_eq!(sc_logits.len(), cc * vocab);
    let (pre_norm, gate_w, up_w, down_w) = (&scw.pre_norm, &scw.gate_w, &scw.up_w, &scw.down_w);
    let nff = gate_w.len() / ne;
    let sqrt_ne = (ne as f32).sqrt();
    let eps = c.rms_eps;
    let (soft_all, dropped_max) = if let Some(k) = sparse_k {
        // Experimental sparse self-conditioning: per row the top-k probabilities of the full-row
        // softmax, then `soft = Σ p_k · E[idx_k]` over just those embedding rows.
        let per_row: Vec<(Vec<f32>, f32)> = (0..cc)
            .into_par_iter()
            .map(|row| {
                let logits_row = &sc_logits[row * vocab..(row + 1) * vocab];
                let (idx, probs, dropped) = exp_sparse_sc_row(logits_row, temp_inv, k);
                let mut sr = vec![0f32; ne];
                for (&i, &p) in idx.iter().zip(&probs) {
                    let row_e = &scw.emb16[i * ne..i * ne + ne];
                    for (s, &e) in sr.iter_mut().zip(row_e) {
                        *s = half::f16::from_bits(e).to_f32().mul_add(p, *s);
                    }
                }
                (sr, dropped)
            })
            .collect();
        let dropped_max = per_row.iter().map(|(_, d)| *d).fold(0f32, f32::max);
        let mut soft_all = Vec::with_capacity(cc * ne);
        for (sr, _) in per_row {
            soft_all.extend_from_slice(&sr);
        }
        (soft_all, dropped_max)
    } else {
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
        (soft_all, 0.0)
    };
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
    Ok((sig, dropped_max))
}

/// Build the in-graph SC soft-embedding weight ONCE (see `SeamKv::sc_embt`) —
/// `token_embd` TRANSPOSED to f16 `[ne, vocab]` row-major (row `e` holds embedding dim `e` across
/// every vocab token), matching `Op::Linear`'s `weight: [out_f, in_f]` convention exactly like the
/// reference's `sc_embT` / `dg_ensure_sc_embT`.
///
/// `device` is the resident `token_embd` table (`[vocab, ne]`, its own dtype) where this session
/// takes the device path ([`device_session_start`]): the transpose then runs ON the device
/// (`Backend::build_sc_embt`, one `embed_transpose` dispatch) and the host f32 table is never
/// materialized. `None` transposes the host f32 table (`token_embd`), threaded over embedding
/// rows (each row's inner loop reads `token_embd` with an `ne`-element stride — cache-unfriendly,
/// but this runs ONCE per session).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn build_sc_embt(
    be: &dyn Backend,
    device: Option<(&dyn Buffer, DType)>,
    token_embd: TokenEmbd<'_>,
    ne: usize,
    vocab: usize,
) -> AResult<std::sync::Arc<dyn Buffer>> {
    use half::f16;
    use rayon::prelude::*;
    if let Some((table, dtype)) = device {
        let dst = be
            .alloc(ne * vocab * 2, BufferUsage::Weights)
            .map_err(|e| anyhow!("{e}"))?;
        be.build_sc_embt(table, dtype, dst.as_ref(), ne, vocab)
            .map_err(|e| anyhow!("{e}"))?;
        return Ok(std::sync::Arc::from(dst));
    }
    let token_embd = token_embd.get()?;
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

/// The resident `token_embd` table's buffer and dtype, when this session's weight upload holds it
/// on the device: the `token_embd.weight` slot the upload recorded (the tied LM head's, or the
/// untied `gpu_embed` table's).
pub(super) fn resident_token_table(weights: &SeamWeights) -> Option<(&dyn Buffer, DType)> {
    let slot = weights.layout.token_embd?;
    Some((
        weights.wbufs.get(slot)?.as_ref(),
        weights.wspecs.get(slot)?.0,
    ))
}

/// Whether the DiffusionGemma session start runs on the device: the denoise graph gathers the
/// canvas rows from the resident `token_embd` table (`Op::EmbedGather`) and `sc_embT` is built
/// from that table on the device ([`build_sc_embt`]), so the host f32 `token_embd` table is never
/// materialized. Requires the in-graph SC path, the dense (not sparse) SC, the device-resident
/// gather table (`gpu_embed`) and a backend whose `Backend::embed_transpose` accepts the table's
/// dtype; every other path (the CPU's host SC, the experimental sparse SC, Metal, a table with no
/// `embed_transpose` kernel) keeps the host gather and the host transpose, which give the same
/// values.
pub(super) fn device_session_start(
    be: &dyn Backend,
    c: &Config,
    in_graph_sc: bool,
    sparse_sc: bool,
    gpu_embed: bool,
    table: Option<(&dyn Buffer, DType)>,
) -> bool {
    in_graph_sc
        && !sparse_sc
        && gpu_embed
        && table.is_some_and(|(_, dtype)| be.embed_transpose(dtype, c.n_embd, c.vocab))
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
    /// `Some` when this call is one step of the device-resident step loop: the graph reads its
    /// canvas ids from the session's canvas slot, the acceptance, the canvas update and the stop
    /// test run in the backend's kernel ([`Backend::canvas_step`]) right after the forward, and
    /// the driver reads the loop state from its own buffers.
    ///
    /// With `device: Some`, this struct's `out_logits` and `reduced` are not used: nothing but
    /// the state words leaves the device per step.
    pub device: Option<DeviceStepReq<'a>>,
}

/// What a device-resident canvas step adds to [`DenoiseReq`]
/// ([`crate::diffusion::DeviceBlock`], [`infr_core::eb_step`]).
#[derive(Clone, Copy)]
pub struct DeviceStepReq<'a> {
    /// The step's 0-based index within its block. A step writes the slot `step % 2` and reads the
    /// other (`EbBufs`'s pairs); step 0 uploads the block's initial canvas into `canvas[0]` and
    /// the state a block starts from.
    pub step: usize,
    /// This step's fresh random tokens `[cc]`, for the positions the entropy bound refuses.
    pub renoise: &'a [u32],
    /// The block's entropy bound, confidence threshold and stability threshold.
    pub params: infr_core::eb_step::StepParams,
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
    use super::{ensure_eb_bufs, ensure_sc_ping};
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

    /// The reducer buffers are allocated once for a canvas length, kept while the shape holds,
    /// regrown when the canvas or the `max`/`Z` request changes, and every per-row buffer is sized
    /// for the canvas rows (the draws buffer holds the rows plus the temperature divisor, the
    /// state pair the loop's words). Each size list is `rows, draws, argmax[0..2], entropy,
    /// sampled, max, z, canvas[0..2], accepted[0..2], state[0..2], renoise`.
    #[test]
    fn eb_buffers_follow_the_canvas_and_stats_request() {
        let be = infr_cpu::CpuBackend::new();
        let mut slot = None;
        let sizes = |s: &Option<super::EbBufs>| -> Vec<usize> {
            let b = s.as_ref().expect("allocated");
            let mut v = vec![b.rows, b.draws.len_bytes()];
            v.extend([
                b.argmax[0].len_bytes(),
                b.argmax[1].len_bytes(),
                b.entropy.len_bytes(),
                b.sampled.len_bytes(),
            ]);
            v.extend([
                b.max.as_ref().map_or(0, |b| b.len_bytes()),
                b.z.as_ref().map_or(0, |b| b.len_bytes()),
            ]);
            v.extend([
                b.canvas[0].len_bytes(),
                b.canvas[1].len_bytes(),
                b.accepted[0].len_bytes(),
                b.accepted[1].len_bytes(),
                b.state[0].len_bytes(),
                b.state[1].len_bytes(),
                b.renoise.len_bytes(),
            ]);
            v
        };
        let st = infr_core::eb_step::STATE_WORDS * 4;
        ensure_eb_bufs(&be, &mut slot, 4, false).unwrap();
        assert_eq!(
            sizes(&slot),
            [4, 20, 16, 16, 16, 16, 0, 0, 16, 16, 16, 16, st, st, 16]
        );
        let ptr = slot.as_ref().unwrap().argmax[0].as_ref() as *const dyn Buffer as *const ();
        ensure_eb_bufs(&be, &mut slot, 4, false).unwrap();
        let kept = slot.as_ref().unwrap().argmax[0].as_ref() as *const dyn Buffer as *const ();
        assert_eq!(ptr, kept, "same shape: the buffers are kept");
        ensure_eb_bufs(&be, &mut slot, 8, false).unwrap();
        assert_eq!(
            sizes(&slot),
            [8, 36, 32, 32, 32, 32, 0, 0, 32, 32, 32, 32, st, st, 32]
        );
        ensure_eb_bufs(&be, &mut slot, 8, true).unwrap();
        assert_eq!(
            sizes(&slot),
            [8, 36, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, st, st, 32]
        );
        ensure_eb_bufs(&be, &mut slot, 8, true).unwrap();
        let kept =
            slot.as_ref().unwrap().max.as_ref().unwrap().as_ref() as *const dyn Buffer as *const ();
        ensure_eb_bufs(&be, &mut slot, 8, true).unwrap();
        let again =
            slot.as_ref().unwrap().max.as_ref().unwrap().as_ref() as *const dyn Buffer as *const ();
        assert_eq!(kept, again, "same stats request: the buffers are kept");
    }
}
