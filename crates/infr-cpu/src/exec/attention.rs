//! Attention, the KV-cache write and the ops around them.

use super::*;
use crate::kernels::{Q8_0_BYTES, Q8_0_QK};

/// Query rows one `Op::Attention` task runs for one head; see the dispatch there.
pub(crate) const ATTN_QUERY_BLOCK: usize = 16;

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
        // touched, not the whole `max_ctx`-sized cache. The cache dtype (f16 to match the
        // GPU and halve memory, or f32) is read from the graph; cast on write.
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
        // K/V live in their persistent buffers (f32); borrow them — attention reads only
        // the first `kv_len` rows, never the whole `max_ctx` cache.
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
        // kv_len <= cap_rows and everything below is the old identity indexing.
        let cap_rows = g.desc(k_cache).numel() / (nkv * hd).max(1);
        let need = kv_len.min(cap_rows) * nkv * hd;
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
        let kguard = k_in_place.then(|| cpu_buf(kbuf).read());
        let ks_own = (!k_in_place).then(|| {
            let mut ks = attn_kv::kv_prefix_f32(
                self.pool(),
                rc,
                &cpu_buf(kbuf).read(),
                g.desc(k_cache).dtype,
                need,
            );
            attn_emu::AttnEmu::round(attn.k, &mut ks);
            ks
        });
        let ks = match (&kguard, &ks_own) {
            (Some(g_), _) => attn_kv::KvRows::in_place(g_, g.desc(k_cache).dtype, need),
            (None, Some(v)) => attn_kv::KvRows::F32(v),
            (None, None) => unreachable!("K is read in place or materialized"),
        };
        let vguard = (v_in_place && v_cache != k_cache).then(|| cpu_buf(vbuf).read());
        let vs_own = (!v_in_place && v_cache != k_cache).then(|| {
            let mut vs = attn_kv::kv_prefix_f32(
                self.pool(),
                rc,
                &cpu_buf(vbuf).read(),
                g.desc(v_cache).dtype,
                need,
            );
            attn_emu::AttnEmu::round(attn.v, &mut vs);
            vs
        });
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
        // Each (ti, h) pair writes exactly one hd-sized output slice with no
        // cross-iteration deps → embarrassingly parallel.
        let attend = |ti: usize, h: usize, ob_slice: &mut [f32]| {
            // The weighted V rows accumulate into this slice from zero.
            ob_slice.fill(0.0);
            let kvh = h / group;
            let qb = (ti * nh + h) * hd;
            let abs = pos as usize + ti; // absolute position of this query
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
            let kept_j: &[u32] = cs.as_ref().map_or(&[], |(seg, _, _)| &seg.keys[ti]);
            let n_comp = kept_j.len();
            let mut sc = vec![0f32; n_keys + n_comp];
            let (sc_raw, sc_comp) = sc.split_at_mut(n_keys);
            let mut mx = f32::NEG_INFINITY;
            let qrow = &qs[qb..qb + hd];
            // Key j's cache row, j % cap_rows on a ring, walked without a division
            // per key.
            let ring_rows = |lo: usize| {
                let mut jr = if cap_rows > 0 { lo % cap_rows } else { lo };
                std::iter::from_fn(move || {
                    let r = jr;
                    jr += 1;
                    if jr == cap_rows {
                        jr = 0;
                    }
                    Some(r)
                })
            };
            // Raw q·k dots, several keys at a time (`dot_n` overlaps their FMA
            // chains; each value is bit-identical to a lone `dot`).
            const KEYS: usize = 4;
            let krow = |jr: usize| (jr * nkv + kvh) * hd;
            let mut key_rows = ring_rows(lo);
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
                if let Some(kbias) = &kbias {
                    *scj += kbias[ti * kv_len + j];
                }
                mx = mx.max(*scj);
            }
            // Compressed block `j` is the cache's row `j`: no ring, the cache holds
            // every block. Only the rows some query keeps were converted, at their
            // `slot`.
            let crow = |j: u32| {
                let seg = &cs.as_ref().expect("n_comp > 0 implies comp").0;
                seg.row(j, kvh, hd, nkv)
            };
            let (cquads, ctail) = sc_comp.as_chunks_mut::<KEYS>();
            let (kquads, ktail) = kept_j.as_chunks::<KEYS>();
            for (quad, js) in cquads.iter_mut().zip(kquads) {
                *quad = dots.dot_n(qrow, js.map(crow));
            }
            for (scj, &j) in ctail.iter_mut().zip(ktail) {
                *scj = dots.dot(qrow, crow(j));
            }
            let cbias = cs.as_ref().and_then(|(_, b, c)| b.map(|b| (b, c.len)));
            for (scj, &j) in sc_comp.iter_mut().zip(kept_j) {
                *scj *= scale;
                if let Some((b, len)) = cbias {
                    *scj += b[ti * len as usize + j as usize];
                }
                mx = mx.max(*scj);
            }
            // The sink joins the max first (so a dominating sink can't overflow the
            // exps), then the denominator — `ggml_compute_forward_soft_max_f32`'s two
            // `if (sk)` lines, in that order.
            let sink = sk.as_ref().map(|w| w[h]);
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
            let (e_raw, e_comp) = sc.split_at(n_keys);
            for (&e, jr) in e_raw.iter().zip(ring_rows(lo)) {
                let p = e / l;
                // Independent lanes — vectorizes to FMA.
                vs.axpy(dots, ob_slice, (jr * nkv + kvh) * hd, hd, p);
            }
            // A compressed key's value row is its key row.
            for (&e, &j) in e_comp.iter().zip(kept_j) {
                let p = e / l;
                dots.axpy(ob_slice, crow(j), p);
            }
        };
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
                qs,
                ks: ks.f32(),
                vs: vs.f32(),
                rows,
                kv_len,
                nh,
                nkv,
                hd,
                scale,
                pos: pos as usize,
                cap_rows,
                window,
                canvas_lo,
                extras: cs.is_some() || sk.is_some() || kbias.is_some(),
            };
            attn.attend(self.pool(), dots, &geometry, &mut out)
                .map_err(|m| self.refuse(format!("cpu backend: emulation: op {op_idx}: {m}")))?;
        } else {
            self.pool().run(n_blocks * nh, &|task| {
                let blk = n_blocks - 1 - task / nh;
                let h = task % nh;
                let t1 = ((blk + 1) * qblk).min(rows);
                for ti in blk * qblk..t1 {
                    assert!(ti < rows && h < nh, "attention task outside the output");
                    // SAFETY: `(ti, h)` with `ti < rows` and `h < nh` (both asserted) is
                    // in bounds of `out` (asserted length), and each pair belongs to exactly one task,
                    // so no two tasks touch the same slice; `out` outlives the `run`.
                    let ob_slice = unsafe {
                        std::slice::from_raw_parts_mut(outp.get().add((ti * nh + h) * hd), hd)
                    };
                    attend(ti, h, ob_slice);
                }
            });
        }
        for own in [ks_own, vs_own].into_iter().flatten() {
            rc.give(own);
        }
        if let Some((seg, _, _)) = cs {
            rc.give(seg.rows);
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    // Position-dependent attention temperature — see the `Op::AttnTemp` doc.
    // `llm_graph_input_attn_temp::set_input` takes the logarithm in f64 and rounds the
    // factor to f32 once; the logarithm here is the correctly rounded f32 one (the
    // platform's is off limits, `infr_core::math`), and the rest is f64 like there.
    pub(super) fn op_attn_temp(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::AttnTemp {
            x,
            dst,
            rows,
            n,
            pos,
            floor_scale,
            scale,
            offset,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::AttnTemp` here")
        };
        op_tap::record(op_tap::TappedOp::AttnTemp { rows, pos });
        if floor_scale == 0 {
            return Err(infr_core::error::Error::backend(
                "cpu backend: Op::AttnTemp with floor_scale 0".to_string(),
            ));
        }
        let (rows, n) = (rows as usize, n as usize);
        let xs = &vals[x.0 as usize];
        let mut out = rc.zeroed(rows * n);
        self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
            let p = u64::from(pos) + r as u64 + u64::from(offset);
            let k = (p / u64::from(floor_scale)) as f32;
            let t = (f64::from(math::ln(k + 1.0)) * f64::from(scale) + 1.0) as f32;
            for (c, o) in orow.iter_mut().enumerate() {
                *o = xs[r * n + c] * t;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    // LFM3 attention output gate: one sigmoid per (row, head), broadcast over the
    // head's `head_dim` lanes — see the `Op::HeadGate` doc.
    pub(super) fn op_head_gate(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::HeadGate {
            x,
            gate,
            dst,
            rows,
            n_head,
            head_dim,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::HeadGate` here")
        };
        let (nh, hd) = (n_head as usize, head_dim as usize);
        let xs = &vals[x.0 as usize];
        let gv = &vals[gate.0 as usize]; // [rows, n_head] raw logits
        let mut out = rc.zeroed(rows as usize * nh * hd);
        self.pool().for_chunks_mut(&mut out, hd, 16, &|rh, orow| {
            let g = math::sigmoid(gv[rh]);
            for (i, o) in orow.iter_mut().enumerate() {
                *o = xs[rh * hd + i] * g;
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_gather_rows(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { g, vals, .. } = cx;
        let Op::GatherRows {
            src,
            idx,
            dst,
            rows,
            idx_off,
            src_stride,
            src_col,
            n,
            group,
            dst_group_stride,
            dst_row_off,
            fill,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::GatherRows` here")
        };
        let n_src =
            infr_core::graph::check_gather_rows(g, op).unwrap_or_else(|e| panic!("cpu {e}"));
        let (rows, idx_off, ss, sc, n) = (
            rows as usize,
            idx_off as usize,
            src_stride as usize,
            src_col as usize,
            n as usize,
        );
        let (group, dgs, dro) = (
            group as usize,
            dst_group_stride as usize,
            dst_row_off as usize,
        );
        // Validate every index before mutating `dst`: finite negative values are the
        // fill sentinel, while non-finite (`NaN`/`±inf`), fractional, or out-of-range
        // non-negative values are rejected cleanly instead of clamping to `0`.
        for r in 0..rows {
            let raw = vals[idx.0 as usize][idx_off + r];
            if !raw.is_finite() {
                return Err(self.refuse(format!(
                    "cpu Op::GatherRows: non-finite index {raw} at entry {}",
                    idx_off + r
                )));
            }
            if raw >= 0.0 {
                checked_row_index(raw, n_src, "cpu Op::GatherRows").map_err(|m| self.refuse(m))?;
            }
        }
        // `idx` is an I32 handle, carried here as f32-widened integers. The dtype
        // check makes it a third tensor, so it is set aside while `src` and `dst` are
        // borrowed and put back after.
        let ids = std::mem::take(&mut vals[idx.0 as usize]);
        let (s, d) = borrow_two_mut(vals, src.0 as usize, dst.0 as usize);
        for r in 0..rows {
            let i = ids[idx_off + r];
            let row = (r / group) * dgs + dro + r % group;
            let out = &mut d[row * n..(row + 1) * n];
            if i < 0.0 {
                out.fill(fill);
            } else {
                let i = i as usize;
                out.copy_from_slice(&s[i * ss + sc..i * ss + sc + n]);
            }
        }
        vals[idx.0 as usize] = ids;
        Ok(())
    }

    pub(super) fn op_mla(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            dots,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows,
            kv_len,
            n_head,
            q_head_dim,
            kv_lora_rank,
            qk_nope_dim,
            qk_rope_dim,
            v_head_dim,
            scale,
            mask,
            pos,
            theta,
            freq_factors,
            key_bias,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::Mla` here")
        };
        op_tap::record(op_tap::TappedOp::Mla { rows });
        if let Some(b) = key_bias {
            if let Err(e) =
                infr_core::graph::check_score_bias(g, b, rows, kv_len, "Op::Mla key_bias")
            {
                panic!("cpu backend: {e}");
            }
        }
        let (rows, kv_len, nh, qhd, kv_lora, np, qkr, vhd) = (
            rows as usize,
            kv_len as usize,
            n_head as usize,
            q_head_dim as usize,
            kv_lora_rank as usize,
            qk_nope_dim as usize,
            qk_rope_dim as usize,
            v_head_dim as usize,
        );
        let key_len = kv_lora + qkr;
        let qs = &vals[q.0 as usize];
        // K cache: one key_len-wide row per token. V = first kv_lora columns of same row.
        let kbuf = bindings.get(k_cache).expect("cpu backend: unbound k_cache");
        // `k_cache` stays locked while `weight` may read `wk_b` and `wv_b`.
        refuse_relock(
            "Op::Mla",
            ("k_cache", kbuf),
            &[("wk_b", bindings.get(wk_b)), ("wv_b", bindings.get(wv_b))],
        );
        let kguard = cpu_buf(kbuf).read();
        let cap_rows = g.desc(k_cache).numel() / key_len.max(1);
        let need = kv_len.min(cap_rows) * key_len;
        let ks = dequant_cache_prefix(&kguard, g.desc(k_cache).dtype, need);
        // Weights: wk_b [n_head, kv_lora, qk_nope], wv_b [n_head, kv_lora, v_head].
        let wk = weight(wk_b);
        let wv = weight(wv_b);
        // Masking
        let (window, canvas_lo) = match mask {
            AttnMask::Causal => (0usize, None),
            AttnMask::SlidingWindow(w) => (w, None),
            AttnMask::Canvas { lo } => (0usize, Some(lo)),
        };
        let hf = qkr / 2; // rope pair count
        let mla_freqs = self.rope_freqs(theta, qkr);
        let ff = freq_factors.map(|f| vals[f.0 as usize].clone());
        // deepseek32's top-k score mask `[rows, kv_len]` (0 on the selected keys,
        // -inf elsewhere) — indexed by KEY POSITION, not by the ring row. `None` on
        // deepseek2, where the arithmetic below is byte-for-byte what it was.
        let kb = key_bias.map(|b| vals[b.0 as usize].clone());
        let mut out = rc.zeroed(rows * nh * vhd);
        self.pool()
            .for_chunks_mut(&mut out, vhd, 2, &|i, ob_slice| {
                let ti = i / nh;
                let h = i % nh;
                let abs = pos as usize + ti;
                let (lo, hi) = match canvas_lo {
                    Some(clo) => (clo, kv_len),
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
                // Build q_full: absorb q_nope, rope q_pe.
                let qhead_off = (ti * nh + h) * qhd;
                let q_nope = &qs[qhead_off..qhead_off + np];
                let q_pe_raw = &qs[qhead_off + np..qhead_off + qhd];
                // q_absorbed = wk_b[h]^T @ q_nope  (shape [kv_lora])
                let wk_off = h * kv_lora * np;
                let mut q_full = vec![0f32; key_len];
                for j in 0..kv_lora {
                    let mut s = 0f32;
                    for i in 0..np {
                        // wk_b[h][i][j]: element [i][j] of the per-head
                        // [qk_nope_dim, kv_lora_rank] matrix as stored in the GGUF —
                        // i is the FAST (row) dim: flat = i + j*qk_nope_dim.
                        s += wk[wk_off + i + j * np] * q_nope[i];
                    }
                    q_full[j] = s;
                }
                // Rope q_pe into q_full[kv_lora..]
                for p in 0..hf {
                    let (i0, i1) = (2 * p, 2 * p + 1);
                    let (s, c) =
                        math::rope_sin_cos(abs as f32, mla_freqs[p], ff.as_ref().map(|ff| ff[p]));
                    let a = q_pe_raw[i0];
                    let b = q_pe_raw[i1];
                    q_full[kv_lora + i0] = a * c - b * s;
                    q_full[kv_lora + i1] = a * s + b * c;
                }
                // SDPA: dot q_full against each cached K row, softmax, accumulate V.
                let mut sc = vec![0f32; n_keys];
                let mut mx = f32::NEG_INFINITY;
                for (jj, scj) in sc.iter_mut().enumerate() {
                    let j = lo + jj;
                    let jr = if cap_rows > 0 { j % cap_rows } else { j };
                    let krow = jr * key_len;
                    // dot(q_full, K row j), plus the optional top-k mask at key j
                    *scj = dots.dot(&q_full, &ks[krow..krow + key_len]) * scale;
                    if let Some(kb) = &kb {
                        *scj += kb[ti * kv_len + j];
                    }
                    mx = mx.max(*scj);
                }
                // Each score becomes its exponential once; the sum and the
                // weights read the same values.
                math::exp_sub_slice(&mut sc, mx);
                let mut l = 0f32;
                for &e in &sc {
                    l += e;
                }
                // Accumulate: V is first kv_lora columns of K. Each key's projected
                // value row is gathered first, then added in by one `axpy`
                // (`p.mul_add(v, o)` and `v.mul_add(p, o)` are the same fused value).
                let mut vrow = vec![0f32; vhd];
                for (jj, &e) in sc.iter().enumerate() {
                    let j = lo + jj;
                    let jr = if cap_rows > 0 { j % cap_rows } else { j };
                    let p = e / l;
                    let krow = jr * key_len;
                    // attn_out[jj] += p * V[jj] where V[jj] = ks[krow..krow+kv_lora]
                    // Apply wv_b[h] to the accumulated output directly:
                    // ob_slice += p * wv_b[h] @ V[jj]
                    let wv_off = h * kv_lora * vhd;
                    for (o_idx, v) in vrow.iter_mut().enumerate() {
                        let mut vs = 0f32;
                        for a_idx in 0..kv_lora {
                            // wv_b[h][a_idx][o_idx]: element [a][o] with a the FAST
                            // (row) dim — flat = a + o*kv_lora (GGUF layout).
                            vs += wv[wv_off + a_idx + o_idx * kv_lora] * ks[krow + a_idx];
                        }
                        *v = vs;
                    }
                    dots.axpy(&mut ob_slice[..vhd], &vrow, p);
                }
            });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_lightning_indexer<const CAP: bool>(
        &self,
        cx: ExecCtx<'_>,
        op: &Op,
    ) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let Op::LightningIndexer {
            q,
            k_cache,
            weights,
            dst,
            rows,
            kv_len,
            n_head,
            head_dim,
            top_k,
            scale,
            pos,
            block_ratio,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::LightningIndexer` here")
        };
        assert!(
            block_ratio >= 1,
            "cpu Op::LightningIndexer: block_ratio 0 — a key covers at least one \
                 position"
        );
        let (rows, kv_len, nh, hd, top_k, pos, block_ratio) = (
            rows as usize,
            kv_len as usize,
            n_head as usize,
            head_dim as usize,
            top_k as usize,
            pos as usize,
            block_ratio as usize,
        );
        assert!(
            kv_len > 0 && top_k > 0,
            "cpu Op::LightningIndexer: kv_len {kv_len} / top_k {top_k} — an indexer \
                 over no keys selects nothing; the caller skips it (and its TopkMask)"
        );
        assert!(
            top_k <= kv_len,
            "cpu Op::LightningIndexer: top_k {top_k} exceeds kv_len {kv_len} — there \
                 are not that many keys to name (llama.cpp clamps with \
                 `min(n_kv, n_indexer_top_k)`)"
        );
        let qs = &vals[q.0 as usize];
        let ws = &vals[weights.0 as usize];
        // Indexer K cache: ONE head_dim-wide row per token (MQA), key j at row j — no
        // ring fold (see `Op::LightningIndexer`'s doc: a causal-only mask makes every
        // position back to 0 eligible, so a wrapped cache could not serve this op).
        let kbuf = bindings
            .get(k_cache)
            .expect("cpu backend: unbound indexer k_cache");
        let kguard = cpu_buf(kbuf).read();
        let cap_rows = g.desc(k_cache).numel() / hd.max(1);
        assert!(
            cap_rows >= kv_len,
            "cpu Op::LightningIndexer: indexer cache holds {cap_rows} rows but kv_len \
                 is {kv_len} — a wrapped indexer cache has already lost keys this op must \
                 score"
        );
        // Causal: a key whose block the query has not completed is not eligible
        // (with one position per key, any key past the query's own position), and
        // the cache holds only kv_len keys. Only the eligible prefix is scored or
        // read — nothing reads the rest.
        let his: Vec<usize> = (0..rows)
            .map(|ti| ((pos + ti + 1) / block_ratio).min(kv_len))
            .collect();
        let n_read = his.iter().copied().max().unwrap_or(0) * hd;
        let kdt = g.desc(k_cache).dtype;
        let wide_keys;
        let keys = if kdt == DType::F16 {
            use half::slice::HalfBitsSliceExt;
            indexer::Keys::F16(
                bytemuck::cast_slice::<u8, u16>(&kguard)[..n_read].reinterpret_cast(),
            )
        } else {
            wide_keys = dequant_cache_prefix(&kguard, kdt, n_read);
            indexer::Keys::F32(&wide_keys)
        };
        // Split across the pool by keys, so that one decode row scores on every core.
        // `rows × keys` f32, in a buffer an earlier op of this execute freed when one
        // fits (the previous CSA layer's scores, given back below).
        let buf = rc.for_overwrite(his.iter().copied().max().unwrap_or(0) * rows);
        let sc = indexer::score::<CAP>(self.pool(), buf, qs, ws, keys, nh, hd, scale, &his);
        let mut out = vec![0f32; rows * top_k];
        let tap = indexer_tap::active().then(|| std::sync::Mutex::new(Vec::new()));
        self.pool()
            .for_chunks_mut(&mut out, top_k, 1, &|ti, slots| {
                let row: Vec<f32> = (0..his[ti]).map(|j| sc[j * rows + ti]).collect();
                indexer::select_top_k(&row, slots);
                if let Some(tap) = &tap {
                    tap.lock().expect("indexer tap lock").push((ti, row));
                }
            });
        if let Some(tap) = tap {
            let mut scored = tap.into_inner().expect("indexer tap lock");
            scored.sort_by_key(|&(ti, _)| ti);
            let out = &out;
            indexer_tap::record(|op| {
                scored
                    .into_iter()
                    .map(move |(ti, scores)| indexer_tap::IndexerRow {
                        op,
                        pos: pos + ti,
                        kept: out[ti * top_k..(ti + 1) * top_k]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect(),
                        scores,
                    })
            });
        }
        rc.give(sc);
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_topk_mask(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::TopkMask {
            idx,
            dst,
            rows,
            kv_len,
            top_k,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::TopkMask` here")
        };
        assert!(
            kv_len > 0 && top_k > 0,
            "cpu Op::TopkMask: kv_len {kv_len} / top_k {top_k} — a mask over no keys \
                 selects nothing; the caller skips it"
        );
        let (rows, kv_len, top_k) = (rows as usize, kv_len as usize, top_k as usize);
        let ids = &vals[idx.0 as usize];
        // `rows × kv_len`: the previous CSA layer's mask buffer when one is free.
        let mut out = rc.for_overwrite(rows * kv_len);
        out.fill(f32::NEG_INFINITY);
        for (t, row) in out.chunks_exact_mut(kv_len).enumerate() {
            for s in 0..top_k {
                // i32 index carried as a u32 bit pattern in the f32 slot — the
                // convention `Op::LightningIndexer` writes and `Op::Argmax` uses.
                let j = ids[t * top_k + s].to_bits() as usize;
                assert!(
                    j < kv_len,
                    "cpu Op::TopkMask: index {j} at (row {t}, slot {s}) is past \
                         kv_len {kv_len} — the indices did not come from a matching \
                         Op::LightningIndexer"
                );
                row[j] = 0.0;
            }
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_compress_pool(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, dots, .. } = cx;
        let Op::CompressPool {
            values,
            scores,
            dst,
            blocks,
            window,
            n_embd,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::CompressPool` here")
        };
        let (blocks, window, ne) = (blocks as usize, window as usize, n_embd as usize);
        assert!(
            window >= 1 && ne >= 1,
            "cpu Op::CompressPool: window {window} / n_embd {ne} — a block pools at \
                 least one row of at least one channel"
        );
        let vs = &vals[values.0 as usize];
        let ss = &vals[scores.0 as usize];
        let need = blocks * window * ne;
        assert!(
            vs.len() >= need && ss.len() >= need,
            "cpu Op::CompressPool: values {} / scores {} too small for blocks \
                 {blocks}, window {window}, n_embd {ne} (needs {need})",
            vs.len(),
            ss.len(),
        );
        let mut out = rc.zeroed(blocks * ne);
        // One chunk per block. Within it every pass walks the window rows in order and
        // the channels contiguously, so the softmax reduces over the STRIDED window
        // axis without ever transposing the slab — the two `ggml_cont`s the reference
        // pays for its permutes.
        self.pool().for_chunks_mut(&mut out, ne, 1, &|b, o| {
            let vb = &vs[b * window * ne..][..window * ne];
            let sb = &ss[b * window * ne..][..window * ne];
            let mut m = vec![f32::NEG_INFINITY; ne];
            for row in sb.chunks_exact(ne) {
                for (m, &s) in m.iter_mut().zip(row) {
                    *m = m.max(s);
                }
            }
            let mut den = vec![0f32; ne];
            let mut es = vec![0f32; ne];
            for (vr, sr) in vb.chunks_exact(ne).zip(sb.chunks_exact(ne)) {
                for ((e, &m), &s) in es.iter_mut().zip(m.iter()).zip(sr) {
                    *e = s - m;
                }
                math::exp_slice(&mut es);
                for (d, &e) in den.iter_mut().zip(es.iter()) {
                    *d += e;
                }
                dots.mul_add_into(o, vr, &es);
            }
            for ((o, &d), &m) in o.iter_mut().zip(den.iter()).zip(m.iter()) {
                // An all-`-inf` window is `0/0` (`s - m` is `NaN` for every lane): the
                // op defines it as 0.0 on every backend — see `Op::CompressPool`.
                *o = if m == f32::NEG_INFINITY { 0.0 } else { *o / d };
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
