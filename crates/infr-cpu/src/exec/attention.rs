//! Attention over the KV cache, and the cache's write.

use super::*;
use crate::kernels::{Q8_0_BYTES, Q8_0_QK};
use infr_core::graph::CompSegment;

/// Query rows one `Op::Attention` task runs for one head; see the dispatch there.
pub(crate) const ATTN_QUERY_BLOCK: usize = 16;

/// Keys one `dot_n` call of [`Attend`] scores: it overlaps their FMA chains, and each value is
/// bit-identical to a lone `dot`.
const KEYS: usize = 4;

/// A compressed segment as one `Op::Attention` reads it: its rows, the score bias and the op's
/// segment.
type CompKeys<'a> = (attn_kv::CompRows, Option<&'a [f32]>, CompSegment);

/// What the work of one (query row, head) pair of `Op::Attention` reads.
struct Attend<'a> {
    dots: Dots,
    /// `[rows, n_head, head_dim]`.
    qs: &'a [f32],
    ks: attn_kv::KvRows<'a>,
    vs: attn_kv::KvRows<'a>,
    rows: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    /// Query heads per kv head.
    group: usize,
    scale: f32,
    /// The absolute position of query row 0.
    pos: usize,
    /// The cache's rows: position `j` lives at row `j % cap_rows`.
    cap_rows: usize,
    /// The sliding window's span, 0 for none.
    window: usize,
    /// A bidirectional mask's first key.
    canvas_lo: Option<usize>,
    cs: Option<&'a CompKeys<'a>>,
    /// One sink logit per head.
    sk: Option<&'a [f32]>,
    /// The additive score bias `[rows, kv_len]`, by key position.
    kbias: Option<&'a [f32]>,
}

impl<'a> Attend<'a> {
    /// Head `h` of query row `ti`, into `ob_slice`, that pair's `head_dim` values of the output.
    #[inline(always)]
    fn attend(&self, ti: usize, h: usize, ob_slice: &mut [f32]) {
        let Attend {
            qs,
            kv_len,
            nh,
            hd,
            pos,
            window,
            canvas_lo,
            group,
            ..
        } = *self;
        // The weighted V rows accumulate into this slice from zero.
        ob_slice.fill(0.0);
        let kvh = h / group;
        let qb = (ti * nh + h) * hd;
        let abs = pos + ti; // absolute position of this query
        let (lo, hi) = match canvas_lo {
            // bidirectional: every row attends the same fixed [lo, kv_len).
            Some(clo) => (clo, kv_len),
            // causal (± SWA): [lo, abs] — SWA clips lo to abs-window+1.
            None => {
                let lo = if window > 0 && abs + 1 > window {
                    abs + 1 - window
                } else {
                    0
                };
                (lo, abs + 1)
            }
        };
        let n_keys = hi - lo;
        // The compressed keys that can carry weight, scored after the raw ones in
        // the same buffer so one max, one denominator and one weighted sum cover
        // both (the reference's concatenated `[raw | compressed]` attention). A
        // key the bias sets to `-inf` is not scored at all: its exponential is
        // exactly 0, so leaving it out of the max, the denominator and the sum
        // changes none of them — llama.cpp's flash attention skips it the same
        // way.
        let kept_j: &[u32] = self.cs.map_or(&[], |(seg, _, _)| &seg.keys[ti]);
        let n_comp = kept_j.len();
        let mut sc = vec![0f32; n_keys + n_comp];
        let (sc_raw, sc_comp) = sc.split_at_mut(n_keys);
        let qrow = &qs[qb..qb + hd];
        let mx = self.raw_scores(ti, kvh, lo, qrow, sc_raw);
        let mut mx = self.comp_scores(ti, kvh, qrow, kept_j, sc_comp, mx);
        // The sink joins the max first (so a dominating sink can't overflow the
        // exps), then the denominator — `ggml_compute_forward_soft_max_f32`'s two
        // `if (sk)` lines, in that order.
        let sink = self.sk.map(|w| w[h]);
        if let Some(sv) = sink {
            mx = mx.max(sv);
        }
        // Each score becomes its exponential in place: the denominator sums
        // them in key order and the weights below divide the same values, so
        // every exp is taken once.
        math::exp_sub_slice(&mut sc, mx);
        let mut l = 0f32;
        for &s in sc.iter() {
            l += s;
        }
        if let Some(sv) = sink {
            l += math::exp(sv - mx);
        }
        self.add_values(kvh, lo, kept_j, &sc, l, ob_slice);
    }

    /// The scaled and biased scores of the raw keys from `lo` on into `sc_raw`, and their max.
    #[inline(always)]
    fn raw_scores(
        &self,
        ti: usize,
        kvh: usize,
        lo: usize,
        qrow: &[f32],
        sc_raw: &mut [f32],
    ) -> f32 {
        let Attend {
            dots,
            ks,
            kv_len,
            hd,
            scale,
            cap_rows,
            kbias,
            ..
        } = *self;
        let mut mx = f32::NEG_INFINITY;
        let krow = |jr: usize| self.key_at(jr, kvh);
        let mut key_rows = ring_rows(lo, cap_rows);
        let (quads, tail) = sc_raw.as_chunks_mut::<KEYS>();
        for quad in quads {
            let jr: [usize; KEYS] = std::array::from_fn(|_| key_rows.next().unwrap());
            *quad = ks.dot_n(dots, qrow, jr.map(krow), hd);
        }
        for (scj, jr) in tail.iter_mut().zip(key_rows) {
            *scj = ks.dot(dots, qrow, krow(jr), hd);
        }
        for (jj, scj) in sc_raw.iter_mut().enumerate() {
            let j = lo + jj;
            *scj *= scale;
            // The top-k mask joins the score BEFORE the max, at key POSITION `j`
            // (not the ring row) — same rule as `Op::Mla::key_bias`.
            if let Some(kbias) = kbias {
                *scj += kbias[ti * kv_len + j];
            }
            mx = mx.max(*scj);
        }
        mx
    }

    /// The scaled and biased scores of the compressed keys `kept_j` into `sc_comp`, and the max
    /// of them and `mx`.
    #[inline(always)]
    fn comp_scores(
        &self,
        ti: usize,
        kvh: usize,
        qrow: &[f32],
        kept_j: &[u32],
        sc_comp: &mut [f32],
        mut mx: f32,
    ) -> f32 {
        let Attend { dots, scale, .. } = *self;
        let (cquads, ctail) = sc_comp.as_chunks_mut::<KEYS>();
        let (kquads, ktail) = kept_j.as_chunks::<KEYS>();
        for (quad, js) in cquads.iter_mut().zip(kquads) {
            *quad = dots.dot_n(qrow, js.map(|j| self.comp_row(j, kvh)));
        }
        for (scj, &j) in ctail.iter_mut().zip(ktail) {
            *scj = dots.dot(qrow, self.comp_row(j, kvh));
        }
        let cbias = self.cs.and_then(|(_, b, c)| b.map(|b| (b, c.len)));
        for (scj, &j) in sc_comp.iter_mut().zip(kept_j) {
            *scj *= scale;
            if let Some((b, len)) = cbias {
                *scj += b[ti * len as usize + j as usize];
            }
            mx = mx.max(*scj);
        }
        mx
    }

    /// Add to `ob_slice` the value rows weighted by `sc`'s exponentials over their sum `l`: the
    /// raw keys from `lo` on, then the compressed keys `kept_j`.
    #[inline(always)]
    fn add_values(
        &self,
        kvh: usize,
        lo: usize,
        kept_j: &[u32],
        sc: &[f32],
        l: f32,
        ob_slice: &mut [f32],
    ) {
        let Attend {
            dots,
            vs,
            hd,
            cap_rows,
            ..
        } = *self;
        let (e_raw, e_comp) = sc.split_at(sc.len() - kept_j.len());
        for (&e, jr) in e_raw.iter().zip(ring_rows(lo, cap_rows)) {
            let p = e / l;
            // Independent lanes — vectorizes to FMA.
            vs.axpy(dots, ob_slice, self.key_at(jr, kvh), hd, p);
        }
        // A compressed key's value row is its key row.
        for (&e, &j) in e_comp.iter().zip(kept_j) {
            let p = e / l;
            dots.axpy(ob_slice, self.comp_row(j, kvh), p);
        }
    }

    /// The element offset of cache row `jr` for kv head `kvh`.
    #[inline(always)]
    fn key_at(&self, jr: usize, kvh: usize) -> usize {
        (jr * self.nkv + kvh) * self.hd
    }

    /// Compressed block `j`'s key and value row for kv head `kvh`. It is the cache's row `j`: no
    /// ring, the cache holds every block. Only the rows some query keeps were converted, at
    /// their `slot`.
    #[inline(always)]
    fn comp_row(&self, j: u32, kvh: usize) -> &[f32] {
        let seg = &self.cs.expect("n_comp > 0 implies comp").0;
        seg.row(j, kvh, self.hd, self.nkv)
    }
}

/// Key j's cache row, j % cap_rows on a ring, for every j from `lo` on, walked without a
/// division per key.
#[inline(always)]
fn ring_rows(lo: usize, cap_rows: usize) -> impl Iterator<Item = usize> {
    let mut jr = if cap_rows > 0 { lo % cap_rows } else { lo };
    std::iter::from_fn(move || {
        let r = jr;
        jr += 1;
        if jr == cap_rows {
            jr = 0;
        }
        Some(r)
    })
}

impl CpuBackend {
    pub(super) fn op_write_kv(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            dots,
            emu,
            op_idx,
            ..
        } = cx;
        let Op::WriteKv {
            src,
            cache,
            rows,
            row_stride,
            pos,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::WriteKv` here")
        };
        let (rows, rs, pos) = (rows as usize, row_stride as usize, pos as usize);
        // The emulated reference stores the source as the GPU's store read it: the
        // f16 a fused RoPE wrote, say, rather than the f32 this graph holds.
        let kv_round = emu.map_or(
            infr_core::precision::Round::None,
            |(e, phase, id, forward)| e.kv_source(phase, id, forward, op_idx as u32),
        );
        let rounded: Vec<f32>;
        let s: &[f32] = match kv_round {
            infr_core::precision::Round::None => &vals[src.0 as usize],
            r => {
                rounded = vals[src.0 as usize]
                    .iter()
                    .map(|&v| infr_core::emulate::round(r, v))
                    .collect();
                &rounded
            }
        };
        // Write the new row(s) straight into the persistent KV buffer — only `rows` rows
        // touched, not the whole `max_ctx`-sized cache. The cache's dtype, read from the
        // graph, picks how a row is stored: cast to f16 or bf16, quantized to Q8_0, a
        // TurboQuant or a `kvquant` format, and otherwise copied as f32.
        let buf = bindings.get(cache).expect("cpu backend: unbound KV cache");
        let mut d = cpu_buf(buf).owned();
        // SWA ring cache: position p lands at row p % cap_rows — the ring only ever
        // recycles rows whose positions the sliding-window mask already excludes (see
        // the seam runner's ring sizing), so this is exact. A write crossing the wrap
        // splits into two contiguous segments `(src_row, dst_row, n_rows)`; on a
        // full-context cache pos < cap_rows and segment 0 is the old single write.
        let cap_rows = g.desc(cache).numel() / rs.max(1);
        let pos_r = if cap_rows > 0 { pos % cap_rows } else { pos };
        let segs: [(usize, usize, usize); 2] = if cap_rows > 0 && pos_r + rows > cap_rows {
            let r1 = cap_rows - pos_r;
            [(0, pos_r, r1), (r1, 0, rows - r1)]
        } else {
            [(0, pos_r, rows), (0, 0, 0)]
        };
        for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
            let s = &s[sr * rs..sr * rs + nr * rs];
            let base = dr * rs;
            let n = nr * rs;
            match g.desc(cache).dtype {
                DType::F16 => {
                    let df: &mut [u16] = bytemuck::cast_slice_mut(&mut d);
                    dots.f16_from_f32(&mut df[base..base + n], &s[..n]);
                }
                DType::Q8_0 => {
                    // `base`/`n` are element counts and rows are 32-aligned (the runner
                    // gates on it), so blocks never straddle a write.
                    debug_assert!(base % Q8_0_QK == 0 && n % Q8_0_QK == 0);
                    let off = base / Q8_0_QK * Q8_0_BYTES;
                    crate::kvquant::quantize_q8_0_row(
                        &s[..n],
                        &mut d[off..off + n / Q8_0_QK * Q8_0_BYTES],
                    );
                }
                DType::Bf16 => {
                    let df: &mut [u16] = bytemuck::cast_slice_mut(&mut d);
                    for i in 0..n {
                        df[base + i] = half::bf16::from_f32(s[i]).to_bits();
                    }
                }
                dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4) => {
                    // TurboQuant: each 128-elem group (a head_dim slice) → one block
                    // (L2-norm + WHT + 2/3/4-bit PolarQuant). base/n are 128-aligned (the
                    // runner gates head_dim%128), so blocks never straddle a write.
                    debug_assert!(base % crate::turbo::QK == 0 && n % crate::turbo::QK == 0);
                    let bb = crate::turbo::block_bytes(dt);
                    let blk0 = base / crate::turbo::QK;
                    for b in 0..n / crate::turbo::QK {
                        let off = (blk0 + b) * bb;
                        crate::turbo::quantize_block(
                            dt,
                            &s[b * crate::turbo::QK..b * crate::turbo::QK + crate::turbo::QK],
                            &mut d[off..off + bb],
                        );
                    }
                }
                dt if crate::kvquant::supported(dt) => {
                    // Mainline low-bit KV quants (q4_0/q4_1/q5_0/q5_1/iq4_nl): quantize the
                    // f32 activations into 32-elem blocks. base/n are 32-aligned (kv_align_ok).
                    let qk = crate::kvquant::QK;
                    debug_assert!(base % qk == 0 && n % qk == 0);
                    let bb = infr_gguf::nbytes(dt, qk);
                    let off = (base / qk) * bb;
                    crate::kvquant::quantize_row(dt, &s[..n], &mut d[off..off + n / qk * bb]);
                }
                _ => {
                    let df: &mut [f32] = bytemuck::cast_slice_mut(&mut d);
                    df[base..base + n].copy_from_slice(&s[..n]);
                }
            }
        }
        Ok(())
    }

    pub(super) fn op_attention(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            dots,
            emu,
            op_idx,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let attn_emu = self.attn_emu_reader(emu);
        let Op::Attention {
            q,
            k_cache,
            v_cache,
            dst,
            rows,
            kv_len,
            n_head,
            n_kv,
            head_dim,
            scale,
            mask,
            pos,
            sinks,
            key_bias,
            comp,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Attention` here")
        };
        if let Err(e) = infr_core::graph::check_attention(g, op) {
            panic!("cpu backend: {e}");
        }
        op_tap::record(op_tap::TappedOp::Attention { rows });
        let (rows, kv_len, nh, nkv, hd) = (
            rows as usize,
            kv_len as usize,
            n_head as usize,
            n_kv as usize,
            head_dim as usize,
        );
        // The emulated reference rounds Q, K and V as the GPU kernel read them.
        let attn = attn_emu(op_idx)?;
        let q_rounded: Vec<f32>;
        let qs: &[f32] = if attn.q == infr_core::precision::Round::None {
            &vals[q.0 as usize]
        } else {
            q_rounded = {
                let mut r = vals[q.0 as usize].clone();
                attn_emu::AttnEmu::round(attn.q, &mut r);
                r
            };
            &q_rounded
        };
        // K and V live in their persistent buffers, each in its cache's dtype; attention
        // reads at most `kv_len` rows of them, never the whole `max_ctx` cache.
        let kbuf = bindings.get(k_cache).expect("cpu backend: unbound k_cache");
        let vbuf = bindings.get(v_cache).expect("cpu backend: unbound v_cache");
        // `k_cache` and `v_cache` stay locked while `comp.cache` and `sinks` are read
        // below; refuse any owned-buffer alias before taking either guard so a second
        // lock on the same non-reentrant mutex cannot deadlock.
        let comp_buf = comp.map(|c| {
            bindings
                .get(c.cache)
                .expect("cpu backend: unbound compressed cache")
        });
        let sinks_buf = sinks.map(|s| bindings.get(s).expect("cpu backend: unbound Weight"));
        let attn_others = [("comp.cache", comp_buf), ("sinks", sinks_buf)];
        check_relock("Op::Attention", ("k_cache", kbuf), &attn_others)
            .map_err(|m| self.refuse(m))?;
        check_relock("Op::Attention", ("v_cache", vbuf), &attn_others)
            .map_err(|m| self.refuse(m))?;
        // The valid KV rows, as f32 or read in place. K and V pick their cache dtype
        // INDEPENDENTLY (f16 matches the GPU's f16 KV; Q8_0 blocks dequant via
        // y = d*q) — the inner dot then runs in f32 either way.
        //
        // SWA ring cache: the cache holds only `cap_rows` rows (window + ubatch — see
        // the seam runner's ring sizing) and position j lives at row j % cap_rows.
        // The ring only ever recycles rows whose positions the sliding-window mask
        // (`lo`) already excludes, so the mapping is exact; on a full-context cache
        // kv_len <= cap_rows and position j is row j.
        let cap_rows = g.desc(k_cache).numel() / (nkv * hd).max(1);
        let need = kv_len.min(cap_rows) * nkv * hd;
        let (k_in_place, v_in_place) = self.kv_in_place(g, k_cache, v_cache, kbuf, vbuf, attn);
        let kguard = k_in_place.then(|| cpu_buf(kbuf).read());
        let ks_own =
            (!k_in_place).then(|| self.widen_kv(rc, kbuf, g.desc(k_cache).dtype, need, attn.k));
        let ks = match (&kguard, &ks_own) {
            (Some(g_), _) => attn_kv::KvRows::in_place(g_, g.desc(k_cache).dtype, need),
            (None, Some(v)) => attn_kv::KvRows::F32(v),
            (None, None) => unreachable!("K is read in place or materialized"),
        };
        let vguard = (v_in_place && v_cache != k_cache).then(|| cpu_buf(vbuf).read());
        let vs_own = (!v_in_place && v_cache != k_cache)
            .then(|| self.widen_kv(rc, vbuf, g.desc(v_cache).dtype, need, attn.v));
        if v_cache == k_cache && attn.k != attn.v {
            return Err(self.refuse(format!(
                "cpu backend: emulation: op {op_idx}: one cache serves as K and V, \
                     which the table rounds differently"
            )));
        }
        let vs = match (&vguard, &vs_own) {
            (Some(g_), _) => attn_kv::KvRows::in_place(g_, g.desc(v_cache).dtype, need),
            (None, Some(v)) => attn_kv::KvRows::F32(v),
            // One cache serves as both sides, read as K is.
            (None, None) => ks,
        };
        // DeepSeek V4's compressed segment (`None` everywhere else): its first `len`
        // rows, which serve as both its keys and its values, and its optional
        // `[rows, len]` score bias. See `Op::Attention::comp`.
        let cs = comp.map(|c| {
            let cbuf = bindings
                .get(c.cache)
                .expect("cpu backend: unbound compressed cache");
            let bias = c.bias.map(|b| &vals[b.0 as usize][..]);
            let seg = attn_kv::comp_rows(
                self.pool(),
                rc,
                &cpu_buf(cbuf).read(),
                g.desc(c.cache).dtype,
                nkv * hd,
                bias,
                rows,
                pos,
                c,
            );
            (seg, bias, c)
        });
        // Per-head attention sinks (V4's `attn_sinks`, `None` everywhere else): one
        // extra logit per head in the max AND the denominator, never in the numerator.
        // See `Op::Attention::sinks`.
        let sk = sinks.map(weight);
        // DeepSeek V4 CSA's additive per-(row, key) top-k score mask (`None` everywhere
        // else) — indexed by KEY POSITION, not the ring row. See `Op::Attention::key_bias`.
        let kbias = key_bias.map(|b| vals[b.0 as usize].clone());
        if cs.is_some()
            && (attn.k != infr_core::precision::Round::None
                || attn.v != infr_core::precision::Round::None)
        {
            return Err(self.refuse(format!(
                "cpu backend: emulation: op {op_idx}: K or V rounded over a \
                     compressed segment, whose rows this emulation does not round"
            )));
        }
        let group = nh / nkv;
        // `Causal`/`SlidingWindow` clip the causal END at `abs+1` (per-row, from
        // `pos`); `Canvas` (DiffusionGemma denoise — see `AttnMask::Canvas`'s doc)
        // ignores `pos` entirely and gives every row the SAME fixed bidirectional
        // range `[lo, kv_len)`.
        let (window, canvas_lo) = match mask {
            AttnMask::Causal => (0usize, None),
            AttnMask::SlidingWindow(w) => (w, None),
            AttnMask::Canvas { lo } => (0usize, Some(lo)),
        };
        let mut out = rc.for_overwrite(rows * nh * hd);
        let attend = Attend {
            dots,
            qs,
            ks,
            vs,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            group,
            scale,
            pos: pos as usize,
            cap_rows,
            window,
            canvas_lo,
            cs: cs.as_ref(),
            sk: sk.as_ref().map(|w| w.as_slice()),
            kbias: kbias.as_deref(),
        };
        // Each (ti, h) pair writes exactly one hd-sized output slice with no
        // cross-iteration deps → embarrassingly parallel.
        self.attend_all(&attend, attn, op_idx, &mut out)?;
        for own in [ks_own, vs_own].into_iter().flatten() {
            rc.give(own);
        }
        if let Some((seg, _, _)) = cs {
            rc.give(seg.rows);
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    /// Whether K and whether V are read in place; a side that is not is materialized as f32.
    fn kv_in_place(
        &self,
        g: &Graph,
        k_cache: TensorId,
        v_cache: TensorId,
        kbuf: &dyn Buffer,
        vbuf: &dyn Buffer,
        attn: attn_emu::AttnEmu,
    ) -> (bool, bool) {
        // An f16 or f32 side that is not rounded is read where it lies: widening the
        // whole prefix to f32 on every call costs more than the dots that read it.
        // The emulation's rows (`needs_rows`) work on materialized f32, and so does
        // every other dtype.
        let in_place = |cache: TensorId, round| {
            self.attn_kv_in_place
                && !attn.needs_rows()
                && round == infr_core::precision::Round::None
                && attn_kv::KvRows::readable_in_place(g.desc(cache).dtype)
        };
        let (k_in_place, v_in_place) = (in_place(k_cache, attn.k), in_place(v_cache, attn.v));
        // A read guard is held across the attention only for a side read in place, and
        // one at a time per buffer: an owned buffer's guard is a non-reentrant mutex,
        // and a cache that serves as both K and V (deepseek4, whose attention reads its
        // K rows as V) binds one buffer to both sides, as can two tensors. Such a pair
        // is materialized when they are distinct tensors (each read then drops its
        // guard) and shares K's guard when it is one tensor.
        let same_owned_buffer = v_cache != k_cache
            && matches!(cpu_buf(kbuf).store, CpuStore::Owned(_))
            && cpu_buf(kbuf).uid == cpu_buf(vbuf).uid;
        let (k_in_place, v_in_place) = if same_owned_buffer {
            (false, false)
        } else {
            (k_in_place, v_in_place)
        };
        #[cfg(test)]
        self.kv_sides_in_place.fetch_add(
            usize::from(k_in_place) + usize::from(v_in_place && v_cache != k_cache),
            std::sync::atomic::Ordering::Relaxed,
        );
        (k_in_place, v_in_place)
    }

    /// The first `need` elements of the cache bound as `buf`, stored as `dt`, as f32 rounded to
    /// `round`. The buffer's read guard is dropped before this returns.
    fn widen_kv(
        &self,
        rc: &mut recycle::Recycler,
        buf: &dyn Buffer,
        dt: DType,
        need: usize,
        round: infr_core::precision::Round,
    ) -> Vec<f32> {
        let mut rows = attn_kv::kv_prefix_f32(self.pool(), rc, &cpu_buf(buf).read(), dt, need);
        attn_emu::AttnEmu::round(round, &mut rows);
        rows
    }

    /// Run [`Attend::attend`] for every (query row, head) pair into `out`, or where `attn` rounds
    /// what only the emulation's own rows do, those rows instead.
    fn attend_all(
        &self,
        a: &Attend<'_>,
        attn: attn_emu::AttnEmu,
        op_idx: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let Attend { rows, nh, hd, .. } = *a;
        // One task is one head over a block of consecutive query rows, so the block
        // re-reads that head's K/V rows from its core's own cache; with one
        // (row, head) pair per task every query fetched the whole prefix again
        // from the shared L3. Blocks run latest first: under a causal mask a later
        // row attends more keys, and the big tasks are best not left for the tail.
        // Each pair's arithmetic is unchanged, so the output is too.
        let qblk = self.attn_query_block;
        let n_blocks = rows.div_ceil(qblk);
        assert_eq!(out.len(), rows * nh * hd);
        let outp = pool::SendPtr::new(out.as_mut_ptr());
        if attn.needs_rows() {
            let geometry = attn_emu::Geometry {
                qs: a.qs,
                ks: a.ks.f32(),
                vs: a.vs.f32(),
                rows,
                kv_len: a.kv_len,
                nh,
                nkv: a.nkv,
                hd,
                scale: a.scale,
                pos: a.pos,
                cap_rows: a.cap_rows,
                window: a.window,
                canvas_lo: a.canvas_lo,
                extras: a.cs.is_some() || a.sk.is_some() || a.kbias.is_some(),
            };
            attn.attend(self.pool(), a.dots, &geometry, out)
                .map_err(|m| self.refuse(format!("cpu backend: emulation: op {op_idx}: {m}")))?;
        } else {
            self.pool().run(n_blocks * nh, &|task| {
                let blk = n_blocks - 1 - task / nh;
                let h = task % nh;
                let t1 = ((blk + 1) * qblk).min(rows);
                for ti in blk * qblk..t1 {
                    assert!(ti < rows && h < nh, "attention task outside the output");
                    // SAFETY: `(ti, h)` with `ti < rows` and `h < nh` (both asserted) is
                    // in bounds of `out` (asserted length), and each pair belongs to exactly
                    // one task, so no two tasks touch the same slice; `out` outlives the
                    // `run`.
                    let ob_slice = unsafe {
                        std::slice::from_raw_parts_mut(outp.get().add((ti * nh + h) * hd), hd)
                    };
                    a.attend(ti, h, ob_slice);
                }
            });
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
