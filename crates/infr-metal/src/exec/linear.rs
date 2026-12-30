//! `run_op`'s arms for `Linear`.

use super::float_shapes::{
    FloatLinearPath, FloatShapes, MRV_BAND, f16_cmm_ksplit, float_shapes, select_float_linear,
};
use super::*;

pub(super) fn prefer_iq4nl_rt(kern: &str, m: usize) -> bool {
    kern == "linear_iq4nl" && (2..=4).contains(&m)
}

pub(super) fn prefer_q5k_rt(kern: &str, m: usize, enabled: bool) -> bool {
    enabled && kern == "linear_q5k" && m == 4
}

pub(super) const SMM_MIN_M: usize = 4;
pub(super) const SMM_RT1_MAX_M: usize = 8;
pub(super) const SMM_MAX_M: usize = 16;
pub(super) const SMM_OUT_F_MAX: usize = 65535;

/// Whether a quantized `Linear` takes the register-tiled `simdgroup_float8x8` small-M kernels.
/// Starts at 4 rows because 4-row-per-simdgroup `_mrv` (`Q8_0`) still beats it at `m = 3`, keeps
/// `out_f <= 65535` so multi-row `lm_head` stays on `cmm`, and respects the measured `_rt`
/// exceptions (`IQ4_NL` at `m = 4`, `Q5_K` at `m = 4` when `q5k_rt` is on).
pub(super) fn prefer_quant_smm(
    kern: &str,
    m: usize,
    in_f: usize,
    out_f: usize,
    enabled: bool,
    q5k_rt: bool,
) -> bool {
    enabled
        && (SMM_MIN_M..=SMM_MAX_M).contains(&m)
        && in_f.is_multiple_of(64)
        && out_f <= SMM_OUT_F_MAX
        && !prefer_iq4nl_rt(kern, m)
        && !prefer_q5k_rt(kern, m, q5k_rt)
}

/// Token-parallel multi-row GEMV (`*_mrv`) kernel and rows-per-simdgroup for a quantized base.
pub(super) fn quant_mrv_kern(base: &str) -> Option<(&'static str, usize)> {
    Some(match base {
        "linear_q4k" => ("linear_q4k_mrv", 2),
        "linear_q6k" => ("linear_q6k_mrv", 2),
        "linear_q8_0" => ("linear_q8_0_mrv", 4),
        "linear_q4_0" => ("linear_q4_0_mrv", 4),
        "linear_q4_1" => ("linear_q4_1_mrv", 4),
        "linear_q5_0" => ("linear_q5_0_mrv", 4),
        "linear_q5_1" => ("linear_q5_1_mrv", 4),
        "linear_iq4nl" => ("linear_iq4nl_mrv", 4),
        "linear_q5k" => ("linear_q5k_mrv", 1),
        "linear_q3k" => ("linear_q3k_mrv", 1),
        "linear_q2k" => ("linear_q2k_mrv", 1),
        "linear_iq4xs" => ("linear_iq4xs_mrv", 1),
        "linear_mxfp4" => ("linear_mxfp4_mrv", 1),
        "linear_nvfp4" => ("linear_nvfp4_mrv", 1),
        _ => return None,
    })
}

/// The cooperative / row-tiled kernel variants a factored-or-native quant `Linear` can dispatch,
/// all derived from ONE canonical base per `QuiWeight::kern`. Every base has a real `_hmm`/`_cmm`/
/// `_rt` shader kernel, so those derive as `base + suffix`; a base absent from this registry is a
/// REGISTRY error (a new dtype wired into `weight_qui` without its Linear kernels), never the old
/// silent `_ => "linear_quik8_*"` default that would read foreign-packed codes as quik8.
///
pub(super) struct QuiLinearKerns {
    pub(super) hmm: &'static str,
    pub(super) cmm: &'static str,
    pub(super) cmm_ks: &'static str,
    pub(super) rt: &'static str,
    pub(super) smm_rt1: &'static str,
    pub(super) smm_rt2: &'static str,
}

pub(super) fn qui_linear_kerns(base: &str) -> Option<QuiLinearKerns> {
    macro_rules! kset {
        ($b:literal) => {
            QuiLinearKerns {
                hmm: concat!($b, "_hmm"),
                cmm: concat!($b, "_cmm"),
                cmm_ks: concat!($b, "_cmm_ks"),
                rt: concat!($b, "_rt"),
                smm_rt1: concat!($b, "_smm_rt1"),
                smm_rt2: concat!($b, "_smm_rt2"),
            }
        };
    }
    Some(match base {
        "linear_quik4" => kset!("linear_quik4"),
        "linear_quik6" => kset!("linear_quik6"),
        "linear_quik8" => kset!("linear_quik8"),
        "linear_q4k" => kset!("linear_q4k"),
        "linear_q5k" => kset!("linear_q5k"),
        "linear_q2k" => kset!("linear_q2k"),
        "linear_q3k" => kset!("linear_q3k"),
        "linear_q6k" => kset!("linear_q6k"),
        "linear_q8_0" => kset!("linear_q8_0"),
        "linear_q5_0" => kset!("linear_q5_0"),
        "linear_q4_0" => kset!("linear_q4_0"),
        "linear_q5_1" => kset!("linear_q5_1"),
        "linear_q4_1" => kset!("linear_q4_1"),
        "linear_mxfp4" => kset!("linear_mxfp4"),
        "linear_nvfp4" => kset!("linear_nvfp4"),
        "linear_q2_0" => kset!("linear_q2_0"),
        "linear_pq2_0" => kset!("linear_pq2_0"),
        "linear_tq2_0" => kset!("linear_tq2_0"),
        "linear_tq1_0" => kset!("linear_tq1_0"),
        "linear_ptq1_0" => kset!("linear_ptq1_0"),
        "linear_q1_0" => kset!("linear_q1_0"),
        "linear_pq1_0" => kset!("linear_pq1_0"),
        "linear_iq4xs" => kset!("linear_iq4xs"),
        "linear_iq4nl" => kset!("linear_iq4nl"),
        "linear_iq2xxs" => kset!("linear_iq2xxs"),
        "linear_iq3xxs" => kset!("linear_iq3xxs"),
        "linear_iq3s" => kset!("linear_iq3s"),
        "linear_iq2s" => kset!("linear_iq2s"),
        "linear_iq2xs" => kset!("linear_iq2xs"),
        "linear_iq1s" => kset!("linear_iq1s"),
        "linear_iq1m" => kset!("linear_iq1m"),
        _ => return None,
    })
}

pub(super) fn counter_linear_label(enabled: bool, kern: &'static str) -> Option<&'static str> {
    enabled.then_some(kern)
}

/// One `Linear` as both its paths read it: the input on the device, the packed dimensions and the
/// op's fields.
struct LinearArgs {
    bx: Arc<MtlBuffer>,
    p: Vec<u8>,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: u32,
    weight: TensorId,
    dst: TensorId,
}

/// Byte offsets of a fused slice into the streams of a factored or native quant weight.
struct QuiOffsets {
    codes_off: u64,
    scm_off: u64,
    dd_off: u64,
}

/// A quant `Linear` with its weight resolved, as every one of its dispatch routes binds it.
struct QuantLinear<'a> {
    args: &'a LinearArgs,
    qw: Arc<QuiWeight>,
    off: QuiOffsets,
}

/// A GEMV kernel with the grid it is dispatched over.
struct GemvGrid {
    kern: &'static str,
    threads: usize,
    tgw: usize,
}

/// Where the slice at element `w_off` starts in each of `qw`'s streams.
fn qui_offsets(qw: &QuiWeight, w_off: u32) -> Result<QuiOffsets> {
    let e = w_off as u64;
    let dd_off = (e >> qw.dshift) * 4;
    let (codes_off, scm_off, dd_off) = match qw.kern {
        _ if w_off == 0 => (0, 0, 0),
        // Native kernels read raw GGUF blocks; scm/dd are dummy buffers.
        "linear_q4k" => (e / 256 * 144, 0, 0),
        "linear_q6k" => (e / 256 * 210, 0, 0),
        "linear_q5k" => (e / 256 * 176, 0, 0),
        "linear_q2k" => (e / 256 * 84, 0, 0),
        "linear_q3k" => (e / 256 * 110, 0, 0),
        "linear_q8_0" => (e / 32 * 34, 0, 0),
        "linear_q5_0" => (e / 32 * 22, 0, 0),
        "linear_q4_0" => (e / 32 * 18, 0, 0),
        "linear_q5_1" => (e / 32 * 24, 0, 0),
        "linear_q4_1" => (e / 32 * 20, 0, 0),
        "linear_mxfp4" => (e / 32 * 17, 0, 0),
        "linear_nvfp4" => (e / 64 * 36, 0, 0),
        "linear_q2_0" => (e / 64 * 18, 0, 0),
        "linear_pq2_0" => (e / 128 * 34, 0, 0),
        "linear_tq2_0" => (e / 256 * 66, 0, 0),
        "linear_tq1_0" => (e / 256 * 54, 0, 0),
        "linear_ptq1_0" => (e / 128 * 28, 0, 0),
        "linear_q1_0" => (e / 128 * 18, 0, 0),
        "linear_pq1_0" => (e / 64 * 10, 0, 0),
        "linear_iq4xs" => (e / 256 * 136, 0, 0),
        "linear_iq2xxs" => (e / 256 * 66, 0, 0),
        "linear_iq3xxs" => (e / 256 * 98, 0, 0),
        "linear_iq3s" => (e / 256 * 110, 0, 0),
        "linear_iq2s" => (e / 256 * 82, 0, 0),
        "linear_iq2xs" => (e / 256 * 74, 0, 0),
        "linear_iq1s" => (e / 256 * 50, 0, 0),
        "linear_iq1m" => (e / 256 * 56, 0, 0),
        "linear_iq4nl" => (e / 32 * 18, 0, 0),
        "linear_quik4" => (e / 2, e / 4, dd_off),
        "linear_quik6" => (e / 4 * 3, e / 4, dd_off),
        _ => (e, e / 4, dd_off),
    };
    // `set_buffer` offsets must stay 4-byte aligned; every real fused shape does
    // (in_f is a multiple of 512 or the format's stride is already 4-aligned) —
    // reject the pathological remainder instead of tripping API validation.
    if codes_off % 4 != 0 || scm_off % 4 != 0 || dd_off % 4 != 0 {
        return Err(Error::Unsupported(
            "metal: Linear w_off lands off 4-byte alignment".into(),
        ));
    }
    Ok(QuiOffsets {
        codes_off,
        scm_off,
        dd_off,
    })
}

impl MetalBackend {
    pub(super) fn linear(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx {
            idx,
            g,
            bindings,
            r,
            fused_kv_write,
        } = cx;
        let Op::Linear {
            x,
            weight,
            dst,
            m,
            in_f,
            out_f,
            w_off,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::Linear` here");
        };
        let (m, in_f, out_f) = (m as usize, in_f as usize, out_f as usize);
        let bx = self.ensure_device(r, x)?;
        // `dev_dst` is deferred into each route's own dispatch: the fused-residual
        // peephole writes the absorbed Add's dst via its OWN `dev_dst` and never touches
        // this one, so allocating it up front left a dead per-op buffer on that path.
        let mut p = (m as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(in_f as u32).to_ne_bytes());
        p.extend_from_slice(&(out_f as u32).to_ne_bytes());
        // 32 lanes (one simdgroup) per output element — see `linear_f32`/`linear_quik*`.
        let wdt = g.desc(weight).dtype;
        let args = LinearArgs {
            bx,
            p,
            m,
            in_f,
            out_f,
            w_off,
            weight,
            dst,
        };
        let cx = RunCtx {
            idx,
            g,
            bindings,
            r,
            fused_kv_write,
        };
        if infr_gguf::dequant::is_quant(wdt)
            || matches!(
                wdt,
                DType::Iq4Xs
                    | DType::Iq4Nl
                    | DType::Iq2Xxs
                    | DType::Iq3Xxs
                    | DType::Iq2Xs
                    | DType::Iq2S
                    | DType::Iq3S
                    | DType::Iq1S
                    | DType::Iq1M
                    | DType::Mxfp4
                    | DType::Nvfp4
                    | DType::Q2_0
                    | DType::Pq2_0
                    | DType::Tq2_0
                    | DType::Tq1_0
                    | DType::Ptq1_0
                    | DType::Q1_0
                    | DType::Pq1_0
            )
        {
            self.linear_quant(cx, args)
        } else {
            self.linear_float(cx, &args, wdt)
        }
    }

    /// A factored or native quant weight: resolve its streams, then take the multi-row GEMV, the
    /// cooperative tile, the half-fragment GEMM or the GEMV route.
    fn linear_quant(&self, cx: RunCtx<'_, '_>, mut args: LinearArgs) -> Result<()> {
        let RunCtx {
            idx,
            g,
            bindings,
            r,
            ..
        } = cx;
        let LinearArgs {
            m,
            in_f,
            out_f,
            w_off,
            weight,
            ..
        } = args;
        // Native quant: decode the compact factored weight inline — no f32 blow-up.
        // Kernel matches the weight's code packing (4/6/8-bit). Multi-row (prefill)
        // takes the row-tiled variant: one simdgroup per (8-row tile, output), each
        // weight block decoded once for all 8 rows, instead of the GEMV kernel
        // re-streaming the whole weight matrix once per row.
        let qw = self.weight_qui(weight, g, bindings)?;
        // Fused-QKV slice: `w_off` is a whole-row element offset into the shared
        // concatenated weight (the runner bakes it as `row0 * in_f`), so it lands on
        // a block boundary in every stream — bind each stream at the corresponding
        // byte offset and the kernels see the slice as a standalone [out_f, in_f]
        // weight. Native K-quant streams are raw GGUF blocks (144 B / 210 B per 256
        // elements); factored streams are bit-packed codes + 4 B scm per 16 elements
        // + 4 B (d, dmin) per 2^dshift elements.
        let off = qui_offsets(&qw, w_off)?;
        // sgs = simdgroups to launch; tg = threadgroup width. GEMM tiles 8x16 per
        // simdgroup (4 simdgroups per threadgroup for the staging tile). The GEMM
        // kernel requires its full 128-thread threadgroup (per-simdgroup staging
        // tiles indexed by simdgroup_index_in_threadgroup), so it is gated on the
        // pipeline's own thread cap — see the Attention arm for why that cap can
        // drop below the kernel's need — and degrades to the row-tiled kernel.
        // One canonical registry for every `_hmm`/`_cmm`/`_cmm_ks`/`_rt` variant (see
        // `qui_linear_kerns`) — a base with no entry is a loud registry error, not a
        // silent quik8 default reading foreign-packed codes.
        let kerns = qui_linear_kerns(qw.kern).ok_or_else(|| {
            Error::Unsupported(format!(
                "metal Linear: no kernel registry entry for base {}",
                qw.kern
            ))
        })?;
        let hmm_kern = kerns.hmm;
        let cmm_kern = kerns.cmm;
        let q5k_rt = self.metal().q5k_rt;
        args.p.extend_from_slice(&qw.dshift.to_ne_bytes());
        // Register-tiled small-M kernel (`m = 4..=16`, `in_f % 64 == 0`, `out_f <= 65535`),
        // checked before `cmm`/`hmm` pipeline fetches so pure small-M runs do not build unused
        // cooperative GEMM pipelines. Respects the measured `IQ4_NL` / `Q5_K` `m = 4` `_rt`
        // exceptions and leaves multi-row `lm_head` on `cmm`.
        if prefer_quant_smm(qw.kern, m, in_f, out_f, self.metal().smm, q5k_rt)
            && self.linear_smm(r, &args, &qw, &off, &kerns)?
        {
            return Ok(());
        }
        // Prefer the cooperative 32x64 threadgroup tile when SMM is off or inapplicable (including
        // multi-row `lm_head` above 65535); per-simdgroup HGEMM covers `out_f % 64 != 0` leftovers,
        // and both need the full 128-thread group.
        // m >= 2 (not 16): small multi-row batches — a chat turn's short suffix
        // prefill, speculative VERIFY's k+1 candidate rows — are weight-stream
        // bound, so the cooperative tile wins even mostly empty (it reads the
        // stream ONCE at GEMM rate; the row-tiled shape re-streams at ~1/3 the
        // bandwidth: 140 ms vs ~45 ms per 8B verify forward). m == 1 keeps the
        // exact-f32 GEMV (decode's precision contract).
        // IQ4_NL is the measured exception at m=2..4: its non-linear codebook keeps
        // the mostly-empty CMM tile decode-bound, while RT reuses each decoded block
        // across rows. Gemma 6912x1152 measured 39%/25%/8% faster; CMM wins at m=5.
        // Q5_K is another exception at exactly m=4: RT cuts the affected Qwen3.5
        // profile bucket by 22% and improves pp4 by 6.1%. Other row counts remain on
        // their existing routes; INFR_METAL_Q5K_RT=0 restores SMM/CMM for A/B.
        // Fetch each candidate PSO ONCE (the cap read and the later dispatch share it),
        // preserving the original `?` propagation: `get` only runs — and can only
        // error — when the shape pre-conditions hold, exactly as before.
        let cmm_pso = if m >= 2
            && !prefer_iq4nl_rt(qw.kern, m)
            && !prefer_q5k_rt(qw.kern, m, q5k_rt)
            && out_f % 64 == 0
        {
            Some(self.pipelines.get(cmm_kern)?)
        } else {
            None
        };
        let cmm_ok = cmm_pso
            .as_ref()
            .is_some_and(|pl| pl.max_total_threads_per_threadgroup() >= 128);
        let hmm_pso = if m >= 16 && out_f % 16 == 0 {
            Some(self.pipelines.get(hmm_kern)?)
        } else {
            None
        };
        let hmm_ok = hmm_pso
            .as_ref()
            .is_some_and(|pl| pl.max_total_threads_per_threadgroup() >= 128);
        let q = QuantLinear {
            args: &args,
            qw,
            off,
        };
        // Multi-row GEMV for m = 2..=8 shapes (speculative verify, short suffix prefills): one
        // simdgroup per (row group, token), scheduled so that the tokens' weight reads coalesce in
        // the caches, where the cooperative tile is latency-bound on its serial k-loop at these
        // sizes. Respect the measured RT exceptions (IQ4_NL at m=2..=4, Q5_K at m=4 when enabled).
        let mr_kern = (!prefer_iq4nl_rt(q.qw.kern, m) && !prefer_q5k_rt(q.qw.kern, m, q5k_rt))
            .then(|| quant_mrv_kern(q.qw.kern))
            .flatten();
        // mrv's edge was measured on the per-layer projections (out_f <= 9216). The tied
        // lm_head is out_f = 248320 — 27x wider — where mrv spawns out_f/2 * m (~870k) simdgroups
        // and loses to the cmm GEMM tile, which streams the weight once at GEMM rate.
        // Measured on qwen3.5-4B-MTP verify (m=7): routing the lm_head to cmm is +8% on
        // the MTP cycle (1.30x -> 1.39x), token-identical to greedy. Gate at 65536 —
        // comfortably above every per-layer out_f, below any real lm_head/vocab width.
        // INFR_METAL_LMHEAD_MRV forces the old mrv path (A/B + escape hatch) by
        // lifting the band's `out_f` ceiling. The m window + that ceiling are the
        // shared `infr_core::tier` band ([`MRV_BAND`]); the per-dtype kernel choice
        // above stays Metal's own.
        let band = infr_core::tier::MultiRowBand {
            out_f_max: if self.metal().lmhead_mrv {
                usize::MAX
            } else {
                MRV_BAND.out_f_max
            },
            ..MRV_BAND
        };
        let mrv_tier = infr_core::tier::linear_tier(m, out_f, &[band]);
        if let (infr_core::tier::LinearTier::MultiRow { .. }, Some((kn, rpg)), 0) =
            (mrv_tier, mr_kern, w_off)
        {
            return self.linear_mrv(r, &q, kn, rpg);
        }
        if cmm_ok {
            // `cmm_ok` implies `cmm_pso` is `Some` (both come from the same fetch).
            let pso = cmm_pso.expect("cmm_ok implies a fetched cmm PSO");
            return self.linear_cmm(r, &q, &kerns, pso);
        }
        if hmm_ok {
            // `hmm_ok` implies `hmm_pso` is `Some` (same fetch).
            let pso = hmm_pso.expect("hmm_ok implies a fetched hmm PSO");
            return self.linear_hmm(r, &q, hmm_kern, pso);
        }
        self.linear_gemv(r, &q, idx, &kerns)
    }

    /// Per-row power-of-two scale buffer for half-cast prefill GEMMs (`row_scale_f16`).
    pub(super) fn row_scale_f16(
        &self,
        r: &mut Resident,
        src: &MtlBuffer,
        m: usize,
        k: usize,
        tag: u8,
    ) -> Result<Arc<MtlBuffer>> {
        let srow = self.scratch_buf(m.max(1), tag)?;
        let pso = self.pipelines.get("row_scale_f16")?;
        let mut p = (m as u32).to_ne_bytes().to_vec();
        p.extend_from_slice(&(k as u32).to_ne_bytes());
        if let Some(label) = counter_linear_label(self.counter_set.is_some(), "row_scale_f16") {
            r.cur_op = label;
        }
        self.encode_tg_w(r, &pso, &[src, srow.as_ref()], 1 << 1, &p, m * 32, 32);
        Ok(srow)
    }

    /// The register-tiled `simdgroup_float8x8` small-M kernel (`m = 4..=16`).
    /// Returns `Ok(false)` when the pipeline allows fewer than 128 threads, letting the caller
    /// fall through to `mrv` / `cmm` / `rt`.
    fn linear_smm(
        &self,
        r: &mut Resident,
        args: &LinearArgs,
        qw: &QuiWeight,
        off: &QuiOffsets,
        kerns: &QuiLinearKerns,
    ) -> Result<bool> {
        let QuiOffsets {
            codes_off,
            scm_off,
            dd_off,
        } = *off;
        let LinearArgs {
            ref bx,
            ref p,
            m,
            out_f,
            dst,
            ..
        } = *args;
        let sk = if m <= SMM_RT1_MAX_M {
            kerns.smm_rt1
        } else {
            kerns.smm_rt2
        };
        let pso = self.pipelines.get(sk)?;
        if pso.max_total_threads_per_threadgroup() < 128 {
            return Ok(false);
        }
        let bd = self.dev_dst(r, dst, m * out_f)?;
        if let Some(label) = counter_linear_label(self.counter_set.is_some(), sk) {
            r.cur_op = label;
        }
        let tgs = out_f.div_ceil(16);
        self.encode_tg_off(
            r,
            &pso,
            &[
                (bx.as_ref(), 0),
                (&qw.codes, codes_off),
                (&qw.scm, scm_off),
                (&qw.dd, dd_off),
                (bd.as_ref(), 0),
            ],
            1 << 4,
            p,
            tgs * 128,
            128,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(true)
    }

    /// The multi-row GEMV `kn`: one simdgroup per (row group of `rpg` rows, token).
    fn linear_mrv(
        &self,
        r: &mut Resident,
        q: &QuantLinear<'_>,
        kn: &'static str,
        rpg: usize,
    ) -> Result<()> {
        let QuantLinear {
            args,
            ref qw,
            off:
                QuiOffsets {
                    codes_off,
                    scm_off,
                    dd_off,
                },
        } = *q;
        let LinearArgs {
            ref bx,
            ref p,
            m,
            out_f,
            dst,
            ..
        } = *args;
        let pso = self.pipelines.get(kn)?;
        let bd = self.dev_dst(r, dst, m * out_f)?;
        let sgs = out_f.div_ceil(rpg) * m;
        if let Some(label) = counter_linear_label(self.counter_set.is_some(), kn) {
            r.cur_op = label;
        }
        self.encode_tg_off(
            r,
            &pso,
            &[
                (bx.as_ref(), 0),
                (&qw.codes, codes_off),
                (&qw.scm, scm_off),
                (&qw.dd, dd_off),
                (bd.as_ref(), 0),
            ],
            1 << 4,
            p,
            sgs * 32,
            32,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// The cooperative 32x64 tile, split along k when a shallow row count would underfill the GPU.
    fn linear_cmm(
        &self,
        r: &mut Resident,
        q: &QuantLinear<'_>,
        kerns: &QuiLinearKerns,
        cmm_pso: Pso,
    ) -> Result<()> {
        let QuantLinear {
            args,
            ref qw,
            off:
                QuiOffsets {
                    codes_off,
                    scm_off,
                    dd_off,
                },
        } = *q;
        let LinearArgs {
            ref bx,
            ref p,
            m,
            in_f,
            out_f,
            dst,
            ..
        } = *args;
        let cmm_kern = kerns.cmm;
        let srow = self.row_scale_f16(r, bx.as_ref(), m, in_f, 27)?;
        // Split-K for small-m deep-k (verify rows, short suffix prefills): the
        // plain tile's out_f/64 threadgroups underfill the GPU and serialize
        // the whole k loop. ksplit tiles share the k-dim into an f32 partial
        // plane, reduced in fixed order. Gated to shapes where each split
        // still gets >= 4 K-steps.
        let nto = out_f / 64;
        let ntm = m.div_ceil(32);
        let ks_split = if m < 16 {
            (160 / (nto * ntm).max(1)).min(8).min(in_f / 32 / 4).max(1)
        } else {
            1
        };
        if ks_split > 1 {
            let ks_kern = kerns.cmm_ks;
            let kchunk = (in_f / 32 / ks_split).max(1) * 32;
            // ceil to cover the tail: ksplit*kchunk must reach in_f
            let kchunk = if kchunk * ks_split < in_f {
                kchunk + 32
            } else {
                kchunk
            };
            let parts = self.scratch_buf(ks_split * m * out_f, 8)?;
            let mut kp = p.clone();
            kp.extend_from_slice(&(ks_split as u32).to_ne_bytes());
            kp.extend_from_slice(&(kchunk as u32).to_ne_bytes());
            let pso = self.pipelines.get(ks_kern)?;
            if let Some(label) = counter_linear_label(self.counter_set.is_some(), ks_kern) {
                r.cur_op = label;
            }
            self.encode_tg_off(
                r,
                &pso,
                &[
                    (bx.as_ref(), 0),
                    (&qw.codes, codes_off),
                    (&qw.scm, scm_off),
                    (&qw.dd, dd_off),
                    (parts.as_ref(), 0),
                    (srow.as_ref(), 0),
                ],
                1 << 4,
                &kp,
                ntm * nto * ks_split * 128,
                128,
            );
            let rp_pso = self.pipelines.get("cmm_ks_reduce")?;
            let bd = self.dev_dst(r, dst, m * out_f)?;
            let mut rp = ((m * out_f) as u32).to_ne_bytes().to_vec();
            rp.extend_from_slice(&(ks_split as u32).to_ne_bytes());
            rp.extend_from_slice(&(out_f as u32).to_ne_bytes());
            if let Some(label) = counter_linear_label(self.counter_set.is_some(), "cmm_ks_reduce") {
                r.cur_op = label;
            }
            self.encode_w(
                r,
                &rp_pso,
                &[parts.as_ref(), bd.as_ref(), srow.as_ref()],
                1 << 1,
                &rp,
                m * out_f,
            );
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        // Reads f32 x directly (scales and casts to f16 while staging).
        let bd = self.dev_dst(r, dst, m * out_f)?;
        if let Some(label) = counter_linear_label(self.counter_set.is_some(), cmm_kern) {
            r.cur_op = label;
        }
        self.encode_tg_off(
            r,
            &cmm_pso,
            &[
                (bx.as_ref(), 0),
                (&qw.codes, codes_off),
                (&qw.scm, scm_off),
                (&qw.dd, dd_off),
                (bd.as_ref(), 0),
                (srow.as_ref(), 0),
            ],
            1 << 4,
            p,
            m.div_ceil(32) * (out_f / 64) * 128,
            128,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// Row-scale and cast `x` to f16, then run the per-simdgroup half-fragment GEMM.
    fn linear_hmm(
        &self,
        r: &mut Resident,
        q: &QuantLinear<'_>,
        hmm_kern: &'static str,
        pso: Pso,
    ) -> Result<()> {
        let QuantLinear {
            args,
            ref qw,
            off:
                QuiOffsets {
                    codes_off,
                    scm_off,
                    dd_off,
                },
        } = *q;
        let LinearArgs {
            ref bx,
            ref p,
            m,
            in_f,
            out_f,
            dst,
            ..
        } = *args;
        // Prefill GEMM runs on half fragments (see `HGEMM_KERNEL`): row-scale + cast x to an
        // f16 scratch first, then one GEMM dispatch reads it and rescales each output row by srow.
        let xh = self.scratch_buf((m * in_f * 2).max(4).div_ceil(4), 21)?;
        let srow = self.scratch_buf(m.max(1), 27)?;
        let bd = self.dev_dst(r, dst, m * out_f)?;
        let cast = self.pipelines.get("cast_f32_f16_srow")?;
        let mut cp = (m as u32).to_ne_bytes().to_vec();
        cp.extend_from_slice(&(in_f as u32).to_ne_bytes());
        if let Some(label) = counter_linear_label(self.counter_set.is_some(), "cast_f32_f16_srow") {
            r.cur_op = label;
        }
        self.encode_tg_w(
            r,
            &cast,
            &[bx.as_ref(), xh.as_ref(), srow.as_ref()],
            (1 << 1) | (1 << 2),
            &cp,
            m * 32,
            32,
        );
        if let Some(label) = counter_linear_label(self.counter_set.is_some(), hmm_kern) {
            r.cur_op = label;
        }
        self.encode_tg_off(
            r,
            &pso,
            &[
                (xh.as_ref(), 0),
                (&qw.codes, codes_off),
                (&qw.scm, scm_off),
                (&qw.dd, dd_off),
                (bd.as_ref(), 0),
                (srow.as_ref(), 0),
            ],
            1 << 4,
            p,
            m.div_ceil(32) * (out_f / 16) * 32,
            128,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// The row-tiled kernel for several rows, or for one row the GEMV, k-split where the shape and
    /// the pipeline's thread cap allow.
    fn quant_gemv_grid(&self, q: &QuantLinear<'_>, kerns: &QuiLinearKerns) -> GemvGrid {
        let qw = &q.qw;
        let LinearArgs { m, in_f, out_f, .. } = *q.args;
        let (kern, threads, tgw): (&'static str, usize, usize) = if m > 1 {
            (kerns.rt, m.div_ceil(8) * out_f * 32, 32)
        } else {
            // The native mul_mv-shape GEMVs cover TWO output rows per simdgroup
            // (FOUR for Q8_0/Q5_0). Small/mid row counts underfill the GPU with
            // one simdgroup per row group AND serialize the whole k-dim, so they
            // take the k-SPLIT variant: 4 cooperating simdgroups per row group
            // (needs the full 128-thread threadgroup — cap-gated with a fall
            // back to the single-simdgroup form). Big row counts (the LM head)
            // already saturate and keep NSG=1.
            let rpg = match qw.kern {
                "linear_q4k" | "linear_q6k" => 2usize,
                "linear_q8_0" | "linear_q5_0" | "linear_q4_0" | "linear_q5_1" | "linear_q4_1"
                | "linear_iq4nl" => 4,
                _ => 1,
            };
            let groups = out_f.div_ceil(rpg);
            // The k-dim must be deep enough that each of the 4 simdgroups gets
            // at least two of the body's blocks-in-flight passes — a shallow k
            // (0.6B's in_f=1024 is FOUR Q4_K superblocks) leaves simdgroups
            // idle and pays the reduce for nothing (measured -8% there).
            let ks_kern = match qw.kern {
                "linear_q4k" if in_f >= 8192 => Some("linear_q4k_ks"),
                "linear_q6k" if in_f >= 4096 => Some("linear_q6k_ks"),
                "linear_q8_0" if in_f >= 2048 => Some("linear_q8_0_ks"),
                "linear_q5_0" if in_f >= 2048 => Some("linear_q5_0_ks"),
                "linear_q4_0" if in_f >= 2048 => Some("linear_q4_0_ks"),
                "linear_q5_1" if in_f >= 2048 => Some("linear_q5_1_ks"),
                "linear_q4_1" if in_f >= 2048 => Some("linear_q4_1_ks"),
                _ => None,
            };
            let ks = groups <= 4096
                && ks_kern.is_some_and(|kn| {
                    self.pipelines
                        .get(kn)
                        .is_ok_and(|pl| pl.max_total_threads_per_threadgroup() >= 128)
                });
            if ks {
                (
                    ks_kern.expect("checked by the condition"),
                    groups * 128,
                    128,
                )
            } else {
                (qw.kern, groups * 32, 32)
            }
        };
        GemvGrid { kern, threads, tgw }
    }

    /// The GEMV route: the fused-residual form where this op absorbed the following `Add`, else the
    /// plain one.
    fn linear_gemv(
        &self,
        r: &mut Resident,
        q: &QuantLinear<'_>,
        idx: usize,
        kerns: &QuiLinearKerns,
    ) -> Result<()> {
        let QuantLinear {
            args,
            ref qw,
            off:
                QuiOffsets {
                    codes_off,
                    scm_off,
                    dd_off,
                },
        } = *q;
        let LinearArgs {
            ref bx,
            ref p,
            m,
            out_f,
            dst,
            ..
        } = *args;
        let grid = self.quant_gemv_grid(q, kerns);
        // Residual peephole: this Linear absorbed the following Add — take the
        // fused-residual variant and write the Add's dst directly.
        if let Some(&fused) = r.fused.get(&idx) {
            return self.linear_gemv_add(r, q, fused, grid);
        }
        let GemvGrid { kern, threads, tgw } = grid;
        // Deferred past the fused check above, which returns early into `linear_gemv_add`.
        let bd = self.dev_dst(r, dst, m * out_f)?;
        let pso = self.pipelines.get(kern)?;
        if let Some(label) = counter_linear_label(self.counter_set.is_some(), kern) {
            r.cur_op = label;
        }
        self.encode_tg_off(
            r,
            &pso,
            &[
                (bx.as_ref(), 0),
                (&qw.codes, codes_off),
                (&qw.scm, scm_off),
                (&qw.dd, dd_off),
                (bd.as_ref(), 0),
            ],
            1 << 4,
            p,
            threads,
            tgw,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// Writes the absorbed `Add`'s destination, `x` through the weight plus the residual.
    fn linear_gemv_add(
        &self,
        r: &mut Resident,
        q: &QuantLinear<'_>,
        fused: (TensorId, TensorId),
        grid: GemvGrid,
    ) -> Result<()> {
        let QuantLinear {
            args,
            ref qw,
            off:
                QuiOffsets {
                    codes_off,
                    scm_off,
                    dd_off,
                },
        } = *q;
        let LinearArgs {
            ref bx,
            ref p,
            out_f,
            ..
        } = *args;
        let (res, fdst) = fused;
        let GemvGrid { kern, threads, tgw } = grid;
        let fk = match kern {
            "linear_q4k" => "linear_q4k_add",
            "linear_q8_0" => "linear_q8_0_add",
            "linear_q5_0" => "linear_q5_0_add",
            "linear_q4_0" => "linear_q4_0_add",
            "linear_q5_1" => "linear_q5_1_add",
            "linear_q4_1" => "linear_q4_1_add",
            "linear_iq4nl" => "linear_iq4nl_add",
            "linear_q4k_ks" => "linear_q4k_ks_add",
            "linear_q6k_ks" => "linear_q6k_ks_add",
            "linear_q8_0_ks" => "linear_q8_0_ks_add",
            "linear_q5_0_ks" => "linear_q5_0_ks_add",
            "linear_q4_0_ks" => "linear_q4_0_ks_add",
            "linear_q5_1_ks" => "linear_q5_1_ks_add",
            "linear_q4_1_ks" => "linear_q4_1_ks_add",
            _ => "linear_q6k_add",
        };
        let bres = self.ensure_device(r, res)?;
        let bfd = self.dev_dst(r, fdst, out_f)?;
        let pso = self.pipelines.get(fk)?;
        if let Some(label) = counter_linear_label(self.counter_set.is_some(), fk) {
            r.cur_op = label;
        }
        self.encode_tg_off(
            r,
            &pso,
            &[
                (bx.as_ref(), 0),
                (&qw.codes, codes_off),
                (&qw.scm, scm_off),
                (&qw.dd, dd_off),
                (bfd.as_ref(), 0),
                (bres.as_ref(), 0),
            ],
            1 << 4,
            p,
            threads,
            tgw,
        );
        r.loc[fdst.0 as usize] = Loc::Device;
        Ok(())
    }

    /// Split-K cooperative F16 GEMM (`linear_f16_cmm_ks` + `cmm_ks_reduce_unscaled`) for deep-K
    /// shapes. Activations stay in `float` (matching `linear_f16_cmm`), so no `row_scale_f16`
    /// pass is needed. Returns `Ok(false)` when the pipeline cap is below 128 threads, letting
    /// `linear_float` fall back cleanly to single-pass `linear_f16_cmm`.
    fn linear_f16_cmm_ks(
        &self,
        r: &mut Resident,
        args: &LinearArgs,
        bw: &MtlBuffer,
        dummy: &MtlBuffer,
        bd: &MtlBuffer,
        (ksplit, kchunk): (usize, usize),
    ) -> Result<bool> {
        let ks_pso = self.pipelines.get("linear_f16_cmm_ks")?;
        if ks_pso.max_total_threads_per_threadgroup() < 128 {
            return Ok(false);
        }
        let LinearArgs {
            ref bx,
            ref p,
            m,
            out_f,
            w_off,
            ..
        } = *args;
        let parts = self.scratch_buf(ksplit * m * out_f, 8)?;
        let mut kp = p.clone();
        kp.extend_from_slice(&0u32.to_ne_bytes());
        kp.extend_from_slice(&(ksplit as u32).to_ne_bytes());
        kp.extend_from_slice(&(kchunk as u32).to_ne_bytes());
        if let Some(label) = counter_linear_label(self.counter_set.is_some(), "linear_f16_cmm_ks") {
            r.cur_op = label;
        }
        let nto = out_f / 64;
        let ntm = m.div_ceil(32);
        self.encode_tg_off(
            r,
            &ks_pso,
            &[
                (bx.as_ref(), 0),
                (bw, w_off as u64 * 2),
                (dummy, 0),
                (dummy, 0),
                (parts.as_ref(), 0),
                (dummy, 0),
            ],
            1 << 4,
            &kp,
            ntm * nto * ksplit * 128,
            128,
        );
        let rp_pso = self.pipelines.get("cmm_ks_reduce_unscaled")?;
        let mut rp = ((m * out_f) as u32).to_ne_bytes().to_vec();
        rp.extend_from_slice(&(ksplit as u32).to_ne_bytes());
        if let Some(label) =
            counter_linear_label(self.counter_set.is_some(), "cmm_ks_reduce_unscaled")
        {
            r.cur_op = label;
        }
        self.encode_w(r, &rp_pso, &[parts.as_ref(), bd], 1 << 1, &rp, m * out_f);
        Ok(true)
    }

    /// A float weight: a native-read kernel where its dtype's switches allow one, else the f32
    /// device cache.
    fn linear_float(&self, cx: RunCtx<'_, '_>, args: &LinearArgs, wdt: DType) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let LinearArgs {
            ref bx,
            ref p,
            m,
            in_f,
            out_f,
            w_off,
            weight,
            dst,
        } = *args;
        // dev_dst deferred here (see `linear`): every native-float sub-path
        // below writes it, none returns before it.
        let bd = self.dev_dst(r, dst, m * out_f)?;
        let mcfg = self.metal();
        let shapes = float_shapes(wdt, m, in_f, out_f, mcfg);
        let FloatShapes {
            f16_native,
            f32_native,
            bf16_native,
            f16_cmm,
            bf16_cmm,
            f32_cmm,
            ..
        } = shapes;
        // Fetch each candidate cmm PSO ONCE; the cap read and the dispatch share it
        // (the three are mutually exclusive by `wdt`). `?` still only fires when the
        // shape pre-conditions hold, exactly as the old `&& get(..)?` chain did.
        let f16_cmm_pso = if f16_cmm {
            Some(self.pipelines.get("linear_f16_cmm")?)
        } else {
            None
        };
        let bf16_cmm_pso = if bf16_cmm {
            Some(self.pipelines.get("linear_bf16_cmm")?)
        } else {
            None
        };
        let f32_cmm_pso = if f32_cmm {
            Some(self.pipelines.get("linear_f32_cmm")?)
        } else {
            None
        };
        let cap_ok = |p: &Option<Pso>| -> Option<Pso> {
            p.clone()
                .filter(|pl| pl.max_total_threads_per_threadgroup() >= 128)
        };
        let native_cmm: Option<(&'static str, Pso)> = if let Some(pl) = cap_ok(&f16_cmm_pso) {
            Some(("linear_f16_cmm", pl))
        } else if let Some(pl) = cap_ok(&bf16_cmm_pso) {
            Some(("linear_bf16_cmm", pl))
        } else if let Some(pl) = cap_ok(&f32_cmm_pso) {
            Some(("linear_f32_cmm", pl))
        } else {
            None
        };
        let (kern, elem_bytes) = match wdt {
            DType::F16 if f16_native => ("linear_f16", 2u64),
            DType::F32 if f32_native => ("linear_f32", 4u64),
            DType::Bf16 if bf16_native => ("linear_bf16", 2u64),
            _ => ("linear_f32", 4u64),
        };
        match select_float_linear(wdt, m, out_f, w_off, &shapes, mcfg, native_cmm.is_some()) {
            FloatLinearPath::Cmm => {
                let (cmm_kern, cmm) = native_cmm.expect("FloatLinearPath::Cmm implies native_cmm");
                let bw = metal_buf(bindings.get(weight).expect("metal backend: unbound Weight"));
                let dummy = self.scratch_buf(1, 14)?;
                if wdt == DType::F16
                    && let Some(ks) = f16_cmm_ksplit(m, in_f, out_f)
                    && self.linear_f16_cmm_ks(r, args, &bw.raw, dummy.as_ref(), bd.as_ref(), ks)?
                {
                    r.loc[dst.0 as usize] = Loc::Device;
                    return Ok(());
                }
                if let Some(label) = counter_linear_label(self.counter_set.is_some(), cmm_kern) {
                    r.cur_op = label;
                }
                let mut cp = p.clone();
                cp.extend_from_slice(&0u32.to_ne_bytes());
                self.encode_tg_off(
                    r,
                    &cmm,
                    &[
                        (bx.as_ref(), 0),
                        (&bw.raw, w_off as u64 * elem_bytes),
                        (dummy.as_ref(), 0),
                        (dummy.as_ref(), 0),
                        (bd.as_ref(), 0),
                        (dummy.as_ref(), 0),
                    ],
                    1 << 4,
                    &cp,
                    m.div_ceil(32) * (out_f / 64) * 128,
                    128,
                );
            }
            FloatLinearPath::Mrv(mrv_kern) => {
                let bw = metal_buf(bindings.get(weight).expect("metal backend: unbound Weight"));
                let pso = self.pipelines.get(mrv_kern)?;
                if let Some(label) = counter_linear_label(self.counter_set.is_some(), mrv_kern) {
                    r.cur_op = label;
                }
                self.encode_tg_off(
                    r,
                    &pso,
                    &[(bx.as_ref(), 0), (&bw.raw, 0), (bd.as_ref(), 0)],
                    1 << 2,
                    p,
                    m * out_f * 32,
                    32,
                );
            }
            FloatLinearPath::Rt(rt_kern) => {
                let rt = self.pipelines.get(rt_kern)?;
                if let Some(label) = counter_linear_label(self.counter_set.is_some(), rt_kern) {
                    r.cur_op = label;
                }
                let bw = metal_buf(bindings.get(weight).expect("metal backend: unbound Weight"));
                let dummy = self.scratch_buf(1, 14)?;
                let mut rp = p.clone();
                rp.extend_from_slice(&0u32.to_ne_bytes());
                self.encode_tg_off(
                    r,
                    &rt,
                    &[
                        (bx.as_ref(), 0),
                        (&bw.raw, w_off as u64 * elem_bytes),
                        (dummy.as_ref(), 0),
                        (dummy.as_ref(), 0),
                        (bd.as_ref(), 0),
                    ],
                    1 << 4,
                    &rp,
                    m.div_ceil(8) * out_f * 32,
                    32,
                );
            }
            FloatLinearPath::Native => {
                // Read uploaded float weights directly. F16/BF16 also halve the stream; both
                // avoid a host read and redundant f32 device-cache allocation.
                let bw = metal_buf(bindings.get(weight).expect("metal backend: unbound Weight"));
                let pso = self.pipelines.get(kern)?;
                if let Some(label) = counter_linear_label(self.counter_set.is_some(), kern) {
                    r.cur_op = label;
                }
                self.encode_tg_off(
                    r,
                    &pso,
                    &[
                        (bx.as_ref(), 0),
                        (&bw.raw, w_off as u64 * elem_bytes),
                        (bd.as_ref(), 0),
                    ],
                    1 << 2,
                    p,
                    m * out_f * 32,
                    32,
                );
            }
            FloatLinearPath::FallbackF32 => {
                // Forced-control float weight (native read disabled): dequant-to-f32 device cache.
                let bw = self.weight_buf(weight, CacheUse::LinearFallback, g, bindings)?;
                let pso = self.pipelines.get(kern)?;
                if let Some(label) = counter_linear_label(self.counter_set.is_some(), kern) {
                    r.cur_op = label;
                }
                self.encode_tg_off(
                    r,
                    &pso,
                    &[
                        (bx.as_ref(), 0),
                        (bw.as_ref(), w_off as u64 * elem_bytes),
                        (bd.as_ref(), 0),
                    ],
                    1 << 2,
                    p,
                    m * out_f * 32,
                    32,
                );
            }
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }
}
