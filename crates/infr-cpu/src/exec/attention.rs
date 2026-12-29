//! `Op::Attention`: attention over the KV cache.

use super::*;
use infr_core::graph::CompSegment;

/// Query rows one `Op::Attention` task runs for one head; see the dispatch there.
pub const ATTN_QUERY_BLOCK: usize = 16;

/// Keys one `dot_n` call of [`Attend`] scores: it overlaps their FMA chains, and each value is
/// bit-identical to a lone `dot`.
const KEYS: usize = 4;

/// Query heads sharing a KV head processed together per [`Dots::dot_mn`] / [`Dots::axpy_m`] call.
const HEAD_PANEL: usize = 4;

/// Keys scored together against a [`HEAD_PANEL`] of query heads (`4 × 2 = 8` accumulators, fitting
/// in AVX2's 16 YMM and NEON's 32 vector registers without spills).
const GROUP_KEYS: usize = 2;

/// Maximum query heads held simultaneously in a task's score buffer so memory stays bounded even
/// when a single thread handles a wide MQA group over a long context.
const MAX_GROUP_SC_HEADS: usize = 16;

/// A compressed segment as one `Op::Attention` reads it: its rows, the score bias and the op's
/// segment.
type CompKeys<'a> = (attn_kv::CompRows, Option<&'a [f32]>, CompSegment);

/// What the work of one (query row, head) pair of `Op::Attention` reads.
struct Attend<'a> {
    dots: Dots,
    /// `[rows, n_head, head_dim]`.
    qs: &'a [f32],
    ks: &'a attn_kv::KvRows<'a>,
    vs: &'a attn_kv::KvRows<'a>,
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
    /// Attention masking mode.
    mask: AttnMask,
    /// Precomputed ALiBi slope per query head (`jina-bert-v2`), `None` when disabled.
    alibi_slopes: Option<&'a [f32]>,
    cs: Option<&'a CompKeys<'a>>,
    /// One sink logit per head.
    sk: Option<&'a [f32]>,
    /// The additive score bias `[rows, kv_len]`, by key position.
    kbias: Option<&'a [f32]>,
}

impl Attend<'_> {
    /// Heads `h0..h0 + g_len` (all sharing `kvh`) of query row `ti`, into `ob_group` (`g_len * hd`
    /// contiguous f32s). Each raw and compressed KV row is loaded (and f16-widened) once per
    /// panel of query heads instead of once per head, with bit-identical per-head arithmetic.
    fn attend_group(
        &self,
        ti: usize,
        kvh: usize,
        h0: usize,
        g_len: usize,
        ob_group: &mut [f32],
        sc_buf: &mut Vec<f32>,
    ) {
        let hd = self.hd;
        let mut off = 0;
        while off < g_len {
            let chunk = MAX_GROUP_SC_HEADS.min(g_len - off);
            let dst = &mut ob_group[off * hd..(off + chunk) * hd];
            if chunk == 1 {
                self.attend(ti, h0 + off, dst);
            } else {
                self.attend_group_chunk(ti, kvh, h0 + off, chunk, dst, sc_buf);
            }
            off += chunk;
        }
    }

    /// Run [`Attend::attend_group`] on at most [`MAX_GROUP_SC_HEADS`] heads sharing `kvh`.
    fn attend_group_chunk(
        &self,
        ti: usize,
        kvh: usize,
        h0: usize,
        g_len: usize,
        ob_group: &mut [f32],
        sc_buf: &mut Vec<f32>,
    ) {
        debug_assert!((2..=MAX_GROUP_SC_HEADS).contains(&g_len));
        let Attend {
            kv_len, pos, mask, ..
        } = *self;
        ob_group.fill(0.0);
        let abs = pos + ti;
        let (lo, hi) = mask_bounds(mask, abs, kv_len);
        let n_keys = hi - lo;
        let kept_j: &[u32] = self.cs.map_or(&[], |(seg, _, _)| &seg.keys[ti]);
        let n_comp = kept_j.len();
        let total_keys = n_keys + n_comp;
        sc_buf.resize(g_len * total_keys, 0.0);
        let sc = &mut sc_buf[..g_len * total_keys];

        let mut mx = self.raw_scores_group(ti, kvh, h0, g_len, lo, n_keys, total_keys, abs, sc);
        if n_comp > 0 {
            self.comp_scores_group(ti, kvh, h0, g_len, n_keys, kept_j, total_keys, sc, &mut mx);
        }

        let mut ls = [0f32; MAX_GROUP_SC_HEADS];
        for m in 0..g_len {
            let h = h0 + m;
            let sink = self.sk.map(|w| w[h]);
            if let Some(sv) = sink {
                mx[m] = mx[m].max(sv);
            }
            let sc_m = &mut sc[m * total_keys..(m + 1) * total_keys];
            math::exp_sub_slice(sc_m, mx[m]);
            let mut l = 0f32;
            for &s in sc_m.iter() {
                l += s;
            }
            if let Some(sv) = sink {
                l += math::exp(sv - mx[m]);
            }
            ls[m] = l;
        }

        self.add_values_group(
            kvh,
            lo,
            n_keys,
            kept_j,
            total_keys,
            sc,
            &ls[..g_len],
            ob_group,
        );
    }

    /// Raw-key scores for `g_len` heads sharing `kvh`, loading each key pair once across the group.
    #[expect(
        clippy::too_many_arguments,
        reason = "grouped attention score inputs for one KV head"
    )]
    fn raw_scores_group(
        &self,
        ti: usize,
        kvh: usize,
        h0: usize,
        g_len: usize,
        lo: usize,
        n_keys: usize,
        total_keys: usize,
        abs: usize,
        sc: &mut [f32],
    ) -> [f32; MAX_GROUP_SC_HEADS] {
        let Attend {
            kv_len,
            scale,
            cap_rows,
            kbias,
            ..
        } = *self;
        let krow = |jr: usize| self.key_at(jr, kvh);
        let mut key_rows = ring_rows(lo, cap_rows);
        let pairs = n_keys / GROUP_KEYS;
        for p in 0..pairs {
            let jr: [usize; GROUP_KEYS] =
                std::array::from_fn(|_| key_rows.next().expect("one item per array slot"));
            self.score_raw_keys(ti, h0, g_len, jr.map(krow), p * GROUP_KEYS, total_keys, sc);
        }
        for jj in pairs * GROUP_KEYS..n_keys {
            let jr = key_rows.next().expect("one item per remaining key");
            self.score_raw_keys(ti, h0, g_len, [krow(jr)], jj, total_keys, sc);
        }
        let mut mx = [f32::NEG_INFINITY; MAX_GROUP_SC_HEADS];
        for (m, mx_m) in mx.iter_mut().enumerate().take(g_len) {
            let h = h0 + m;
            let alibi_slope = self.alibi_slopes.map_or(0.0, |slopes| slopes[h]);
            let sc_raw = &mut sc[m * total_keys..m * total_keys + n_keys];
            let mut m_mx = f32::NEG_INFINITY;
            for (jj, scj) in sc_raw.iter_mut().enumerate() {
                let j = lo + jj;
                *scj *= scale;
                if alibi_slope != 0.0 {
                    *scj += alibi_slope * (-(j.abs_diff(abs) as f32));
                }
                if let Some(kbias) = kbias {
                    *scj += kbias[ti * kv_len + j];
                }
                m_mx = m_mx.max(*scj);
            }
            *mx_m = m_mx;
        }
        mx
    }

    /// Dot `g_len` query heads against `N` raw cache rows at element offsets `at`.
    #[inline(always)]
    #[expect(clippy::too_many_arguments, reason = "grouped raw-key dot inputs")]
    fn score_raw_keys<const N: usize>(
        &self,
        ti: usize,
        h0: usize,
        g_len: usize,
        at: [usize; N],
        jj: usize,
        total_keys: usize,
        sc: &mut [f32],
    ) {
        let Attend {
            dots,
            qs,
            ks,
            nh,
            hd,
            ..
        } = *self;
        let qrow = |m: usize| {
            let qb = (ti * nh + h0 + m) * hd;
            &qs[qb..qb + hd]
        };
        let mut p0 = 0;
        while p0 + HEAD_PANEL <= g_len {
            let q_panel: [&[f32]; HEAD_PANEL] = std::array::from_fn(|m| qrow(p0 + m));
            let d = ks.dot_mn(dots, q_panel, at, hd);
            for (m, dm) in d.iter().enumerate() {
                sc[(p0 + m) * total_keys + jj..][..N].copy_from_slice(dm);
            }
            p0 += HEAD_PANEL;
        }
        if p0 + 2 <= g_len {
            let q_panel = [qrow(p0), qrow(p0 + 1)];
            let d = ks.dot_mn(dots, q_panel, at, hd);
            for (m, dm) in d.iter().enumerate() {
                sc[(p0 + m) * total_keys + jj..][..N].copy_from_slice(dm);
            }
            p0 += 2;
        }
        if p0 < g_len {
            let d = ks.dot_n(dots, qrow(p0), at, hd);
            sc[p0 * total_keys + jj..][..N].copy_from_slice(&d);
        }
    }

    /// Compressed-key scores for `g_len` heads sharing `kvh`, loading each compressed key pair
    /// once across the group.
    #[expect(
        clippy::too_many_arguments,
        reason = "grouped compressed-key score inputs"
    )]
    fn comp_scores_group(
        &self,
        ti: usize,
        kvh: usize,
        h0: usize,
        g_len: usize,
        n_keys: usize,
        kept_j: &[u32],
        total_keys: usize,
        sc: &mut [f32],
        mx: &mut [f32; MAX_GROUP_SC_HEADS],
    ) {
        let Attend { scale, .. } = *self;
        let (kpairs, ktail) = kept_j.as_chunks::<GROUP_KEYS>();
        for (p, js) in kpairs.iter().enumerate() {
            let ks = js.map(|j| self.comp_row(j, kvh));
            self.score_comp_keys(ti, h0, g_len, ks, n_keys + p * GROUP_KEYS, total_keys, sc);
        }
        for (t, &j) in ktail.iter().enumerate() {
            let jj = n_keys + kpairs.len() * GROUP_KEYS + t;
            self.score_comp_keys(ti, h0, g_len, [self.comp_row(j, kvh)], jj, total_keys, sc);
        }
        let cbias = self.cs.and_then(|(_, b, c)| b.map(|b| (b, c.len)));
        for (m, mx_m) in mx.iter_mut().enumerate().take(g_len) {
            let sc_comp = &mut sc[m * total_keys + n_keys..(m + 1) * total_keys];
            let mut m_mx = *mx_m;
            for (scj, &j) in sc_comp.iter_mut().zip(kept_j) {
                *scj *= scale;
                if let Some((b, len)) = cbias {
                    *scj += b[ti * len as usize + j as usize];
                }
                m_mx = m_mx.max(*scj);
            }
            *mx_m = m_mx;
        }
    }

    /// Dot `g_len` query heads against `N` compressed f32 key rows `ks`.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "grouped compressed-key dot inputs"
    )]
    fn score_comp_keys<const N: usize>(
        &self,
        ti: usize,
        h0: usize,
        g_len: usize,
        ks: [&[f32]; N],
        jj: usize,
        total_keys: usize,
        sc: &mut [f32],
    ) {
        let Attend {
            dots, qs, nh, hd, ..
        } = *self;
        let qrow = |m: usize| {
            let qb = (ti * nh + h0 + m) * hd;
            &qs[qb..qb + hd]
        };
        let mut p0 = 0;
        while p0 + HEAD_PANEL <= g_len {
            let q_panel: [&[f32]; HEAD_PANEL] = std::array::from_fn(|m| qrow(p0 + m));
            let d = dots.dot_mn(q_panel, ks);
            for (m, dm) in d.iter().enumerate() {
                sc[(p0 + m) * total_keys + jj..][..N].copy_from_slice(dm);
            }
            p0 += HEAD_PANEL;
        }
        if p0 + 2 <= g_len {
            let q_panel = [qrow(p0), qrow(p0 + 1)];
            let d = dots.dot_mn(q_panel, ks);
            for (m, dm) in d.iter().enumerate() {
                sc[(p0 + m) * total_keys + jj..][..N].copy_from_slice(dm);
            }
            p0 += 2;
        }
        if p0 < g_len {
            let d = dots.dot_n(qrow(p0), ks);
            sc[p0 * total_keys + jj..][..N].copy_from_slice(&d);
        }
    }

    /// Accumulate weighted raw and compressed V rows across `g_len` heads sharing `kvh`, reading
    /// (and f16-widening) each V row once per panel of heads.
    #[expect(
        clippy::too_many_arguments,
        reason = "grouped value accumulation inputs"
    )]
    fn add_values_group(
        &self,
        kvh: usize,
        lo: usize,
        n_keys: usize,
        kept_j: &[u32],
        total_keys: usize,
        sc: &[f32],
        ls: &[f32],
        ob_group: &mut [f32],
    ) {
        let Attend {
            dots,
            vs,
            hd,
            cap_rows,
            ..
        } = *self;
        for (jj, jr) in (0..n_keys).zip(ring_rows(lo, cap_rows)) {
            let at = self.key_at(jr, kvh);
            let mut p0 = 0;
            let mut rest = &mut *ob_group;
            while rest.len() >= HEAD_PANEL * hd {
                let (chunk, next) = rest.split_at_mut(HEAD_PANEL * hd);
                let (o0, r1) = chunk.split_at_mut(hd);
                let (o1, r2) = r1.split_at_mut(hd);
                let (o2, o3) = r2.split_at_mut(hd);
                let ps = std::array::from_fn(|m| sc[(p0 + m) * total_keys + jj] / ls[p0 + m]);
                vs.axpy_m(dots, [o0, o1, o2, o3], at, hd, ps);
                p0 += HEAD_PANEL;
                rest = next;
            }
            if rest.len() >= 2 * hd {
                let (chunk, next) = rest.split_at_mut(2 * hd);
                let (o0, o1) = chunk.split_at_mut(hd);
                let ps = [
                    sc[p0 * total_keys + jj] / ls[p0],
                    sc[(p0 + 1) * total_keys + jj] / ls[p0 + 1],
                ];
                vs.axpy_m(dots, [o0, o1], at, hd, ps);
                p0 += 2;
                rest = next;
            }
            if !rest.is_empty() {
                let p = sc[p0 * total_keys + jj] / ls[p0];
                vs.axpy(dots, rest, at, hd, p);
            }
        }
        for (t, &j) in kept_j.iter().enumerate() {
            let jj = n_keys + t;
            let vrow = self.comp_row(j, kvh);
            let mut p0 = 0;
            let mut rest = &mut *ob_group;
            while rest.len() >= HEAD_PANEL * hd {
                let (chunk, next) = rest.split_at_mut(HEAD_PANEL * hd);
                let (o0, r1) = chunk.split_at_mut(hd);
                let (o1, r2) = r1.split_at_mut(hd);
                let (o2, o3) = r2.split_at_mut(hd);
                let ps = std::array::from_fn(|m| sc[(p0 + m) * total_keys + jj] / ls[p0 + m]);
                dots.axpy_m([o0, o1, o2, o3], vrow, ps);
                p0 += HEAD_PANEL;
                rest = next;
            }
            if rest.len() >= 2 * hd {
                let (chunk, next) = rest.split_at_mut(2 * hd);
                let (o0, o1) = chunk.split_at_mut(hd);
                let ps = [
                    sc[p0 * total_keys + jj] / ls[p0],
                    sc[(p0 + 1) * total_keys + jj] / ls[p0 + 1],
                ];
                dots.axpy_m([o0, o1], vrow, ps);
                p0 += 2;
                rest = next;
            }
            if !rest.is_empty() {
                let p = sc[p0 * total_keys + jj] / ls[p0];
                dots.axpy(rest, vrow, p);
            }
        }
    }

    /// Head `h` of query row `ti`, into `ob_slice`, that pair's `head_dim` values of the output.
    #[inline(always)]
    fn attend(&self, ti: usize, h: usize, ob_slice: &mut [f32]) {
        let Attend {
            qs,
            kv_len,
            nh,
            hd,
            pos,
            mask,
            group,
            ..
        } = *self;
        // The weighted V rows accumulate into this slice from zero.
        ob_slice.fill(0.0);
        let kvh = h / group;
        let qb = (ti * nh + h) * hd;
        let abs = pos + ti; // absolute position of this query
        let (lo, hi) = mask_bounds(mask, abs, kv_len);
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
        let alibi_slope = self.alibi_slopes.map_or(0.0, |slopes| slopes[h]);
        let mx = self.raw_scores(ti, kvh, lo, abs, alibi_slope, qrow, sc_raw);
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
    #[expect(
        clippy::too_many_arguments,
        reason = "attention score inputs for one head"
    )]
    fn raw_scores(
        &self,
        ti: usize,
        kvh: usize,
        lo: usize,
        abs: usize,
        alibi_slope: f32,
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
            let jr: [usize; KEYS] =
                std::array::from_fn(|_| key_rows.next().expect("one item per array slot"));
            *quad = ks.dot_n(dots, qrow, jr.map(krow), hd);
        }
        for (scj, jr) in tail.iter_mut().zip(key_rows) {
            *scj = ks.dot(dots, qrow, krow(jr), hd);
        }
        for (jj, scj) in sc_raw.iter_mut().enumerate() {
            let j = lo + jj;
            *scj *= scale;
            if alibi_slope != 0.0 {
                *scj += alibi_slope * (-(j.abs_diff(abs) as f32));
            }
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
    /// ring, the cache holds every block. Its converted copy is at its `slot`;
    /// [`attn_kv::comp_rows`] says which rows are converted.
    #[inline(always)]
    fn comp_row(&self, j: u32, kvh: usize) -> &[f32] {
        let seg = &self.cs.expect("n_comp > 0 implies comp").0;
        seg.row(j, kvh, self.hd, self.nkv)
    }
}

/// Key range `[lo, hi)` attended by a query at absolute position `abs` over `kv_len` keys.
#[inline(always)]
pub(super) fn mask_bounds(mask: AttnMask, abs: usize, kv_len: usize) -> (usize, usize) {
    match mask {
        AttnMask::Causal => (0, abs + 1),
        AttnMask::SlidingWindow(w) => {
            let lo = if w > 0 && abs + 1 > w { abs + 1 - w } else { 0 };
            (lo, abs + 1)
        }
        AttnMask::Canvas { lo } => (lo, kv_len),
        AttnMask::BidirectionalSwa(w) => {
            let half = w / 2;
            let lo = abs.saturating_sub(half);
            let hi = (abs + half + 1).min(kv_len);
            (lo.min(hi), hi)
        }
        AttnMask::BidirectionalLeftWindow(w) => {
            let lo = if w > 0 { abs.saturating_sub(w - 1) } else { 0 };
            (lo.min(kv_len), kv_len)
        }
        AttnMask::BidirectionalAlibi { .. } => (0, kv_len),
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
            return Err(infr_core::error::Error::backend(format!(
                "cpu backend: {e}"
            )));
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
        let kbuf = bound(g, bindings, k_cache)?;
        let vbuf = bound(g, bindings, v_cache)?;
        // `k_cache` and `v_cache` stay locked while `comp.cache` and `sinks` are read
        // below; refuse any owned-buffer alias before taking either guard so a second
        // lock on the same non-reentrant mutex cannot deadlock.
        let comp_buf = comp.map(|c| bound(g, bindings, c.cache)).transpose()?;
        let sinks_buf = sinks.map(|s| bound(g, bindings, s)).transpose()?;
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
        // already excludes, so the mapping is exact; on a full-context cache
        // kv_len <= cap_rows and position j is row j.
        let cap_rows = g.desc(k_cache).numel() / (nkv * hd).max(1);
        let need = kv_len.min(cap_rows) * nkv * hd;
        let (k_in_place, v_in_place) = self.kv_in_place(g, k_cache, v_cache, kbuf, vbuf, attn);
        let kguard = k_in_place.then(|| cpu_buf(kbuf).read());
        let ks_own =
            (!k_in_place).then(|| self.widen_kv(rc, kbuf, g.desc(k_cache).dtype, need, attn.k));
        let ks_rows = match (&kguard, &ks_own) {
            (Some(g_), _) => attn_kv::KvRows::in_place(g_, g.desc(k_cache).dtype, need),
            (None, Some(v)) => attn_kv::KvRows::F32(std::borrow::Cow::Borrowed(v)),
            (None, None) => unreachable!("K is read in place or materialized"),
        };
        let ks = &ks_rows;
        let vguard = (v_in_place && v_cache != k_cache).then(|| cpu_buf(vbuf).read());
        let vs_own = (!v_in_place && v_cache != k_cache)
            .then(|| self.widen_kv(rc, vbuf, g.desc(v_cache).dtype, need, attn.v));
        if v_cache == k_cache && attn.k != attn.v {
            return Err(self.refuse(format!(
                "cpu backend: emulation: op {op_idx}: one cache serves as K and V, \
                     which the table rounds differently"
            )));
        }
        let vs_rows = match (&vguard, &vs_own) {
            (Some(g_), _) => Some(attn_kv::KvRows::in_place(g_, g.desc(v_cache).dtype, need)),
            (None, Some(v)) => Some(attn_kv::KvRows::F32(std::borrow::Cow::Borrowed(v))),
            // One cache serves as both sides, read as K is.
            (None, None) => None,
        };
        let vs = vs_rows.as_ref().unwrap_or(ks);
        // DeepSeek V4's compressed segment (`None` everywhere else): its first `len`
        // rows, which serve as both its keys and its values, and its optional
        // `[rows, len]` score bias. See `Op::Attention::comp`.
        let cs = comp.zip(comp_buf).map(|(c, cbuf)| {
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
        let sk = sinks.map(weight).transpose()?;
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
        let alibi_slopes = match mask {
            AttnMask::BidirectionalAlibi { max_bias_bits } => {
                let max_bias = f32::from_bits(max_bias_bits);
                let slopes = if max_bias > 0.0 && nh > 0 {
                    let n_head_log2 = 1usize << (usize::BITS - 1 - nh.leading_zeros());
                    let m0 = math::powf(2.0, -max_bias / n_head_log2 as f32);
                    let m1 = math::powf(2.0, -(max_bias * 0.5) / n_head_log2 as f32);
                    (0..nh)
                        .map(|h| {
                            if h < n_head_log2 {
                                math::powf(m0, (h + 1) as f32)
                            } else {
                                math::powf(m1, (2 * (h - n_head_log2) + 1) as f32)
                            }
                        })
                        .collect()
                } else {
                    vec![0.0f32; nh]
                };
                Some(slopes)
            }
            _ => None,
        };
        if matches!(
            mask,
            AttnMask::BidirectionalSwa(_) | AttnMask::BidirectionalAlibi { .. }
        ) && attn.needs_rows()
        {
            return Err(self.refuse(format!(
                "cpu backend: emulation: op {op_idx}: {mask:?} does not support row emulation"
            )));
        }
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
            mask,
            alibi_slopes: alibi_slopes.as_deref(),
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
    /// Where one tensor is both K and V, V's answer is unused: V reads K's rows.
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

    /// Run [`Attend::attend`] for every (query row, head) pair into `out`, or, where
    /// `attn.needs_rows()`, the emulation's rows ([`attn_emu::AttnEmu::attend`]) instead.
    fn attend_all(
        &self,
        a: &Attend<'_>,
        attn: attn_emu::AttnEmu,
        op_idx: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let Attend { rows, nh, hd, .. } = *a;
        // One task is one head over a block of consecutive query rows, so the block
        // re-reads that head's K/V rows from its core's own cache instead of every
        // query fetching the whole prefix from the shared L3. Blocks run latest
        // first: under a causal mask a later row attends more keys, and the big tasks
        // are best not left for the tail. Each pair is computed on its own, so how
        // pairs are grouped into tasks does not change the output.
        let qblk = self.attn_query_block;
        let n_blocks = rows.div_ceil(qblk);
        assert_eq!(out.len(), rows * nh * hd);
        let outp = pool::SendPtr::new(out.as_mut_ptr());
        if attn.needs_rows() {
            let (window, canvas_lo) = match a.mask {
                AttnMask::Causal => (0usize, None),
                AttnMask::SlidingWindow(w) => (w, None),
                AttnMask::Canvas { lo } => (0usize, Some(lo)),
                AttnMask::BidirectionalSwa(_)
                | AttnMask::BidirectionalLeftWindow(_)
                | AttnMask::BidirectionalAlibi { .. } => {
                    return Err(self.refuse(format!(
                        "cpu backend: emulation: op {op_idx}: {:?} \
                         has no GPU kernel to emulate",
                        a.mask
                    )));
                }
            };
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
                window,
                canvas_lo,
                extras: a.cs.is_some() || a.sk.is_some() || a.kbias.is_some(),
            };
            attn.attend(self.pool(), a.dots, &geometry, out)
                .map_err(|m| self.refuse(format!("cpu backend: emulation: op {op_idx}: {m}")))?;
        } else {
            // Group query heads that share a KV head (`kvh`) into one task so each raw and
            // compressed KV row is loaded and f16-widened once per head panel instead of once per
            // query head. When `n_blocks * nkv` is smaller than the pool's thread count (e.g.
            // single-row decode with `n_kv = 1` or `n_kv = 8`), split each KV head's query group
            // into balanced sub-groups of at least `HEAD_PANEL` heads so cores stay busy while
            // still amortizing every KV load.
            let Attend { nkv, group, .. } = *a;
            let base_tasks = n_blocks * nkv;
            let threads = self.pool().threads().max(1);
            let min_heads = HEAD_PANEL.min(group);
            let max_splits = group.div_ceil(min_heads);
            let g_splits = if base_tasks == 0 {
                1
            } else {
                threads.div_ceil(base_tasks).clamp(1, max_splits)
            };
            let tasks_per_block = nkv * g_splits;
            self.pool().run(n_blocks * tasks_per_block, &|task| {
                let blk = n_blocks - 1 - task / tasks_per_block;
                let rem = task % tasks_per_block;
                let kvh = rem / g_splits;
                let gs = rem % g_splits;
                let h0 = kvh * group + (gs * group) / g_splits;
                let h1 = kvh * group + ((gs + 1) * group) / g_splits;
                let g_len = h1 - h0;
                let t1 = ((blk + 1) * qblk).min(rows);
                let mut sc_buf = Vec::new();
                for ti in blk * qblk..t1 {
                    assert!(
                        ti < rows && h1 <= nh && g_len > 0,
                        "attention task outside the output"
                    );
                    // SAFETY: `ti < rows` and `h0 < h1 <= nh` (asserted) are in bounds of `out`
                    // (asserted length), and the `(kvh, gs)` partition assigns each `(ti, h)` to
                    // exactly one task, so no two tasks touch overlapping slices; `out` outlives
                    // the `run`.
                    let ob_group = unsafe {
                        std::slice::from_raw_parts_mut(
                            outp.get().add((ti * nh + h0) * hd),
                            g_len * hd,
                        )
                    };
                    a.attend_group(ti, kvh, h0, g_len, ob_group, &mut sc_buf);
                }
            });
        }
        Ok(())
    }

    pub(super) fn op_msa_attention(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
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
        let attn_emu = self.attn_emu_reader(emu);
        let Op::MsaAttention {
            q,
            k_cache,
            v_cache,
            block_idx,
            dst,
            rows,
            kv_len,
            n_head,
            n_kv,
            head_dim,
            scale,
            block_size,
            top_k,
            pos,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::MsaAttention` here")
        };
        let (n_blk, cap_rows) = infr_core::graph::check_msa_attention(g, op)
            .map_err(|e| infr_core::error::Error::backend(format!("cpu backend: {e}")))?;
        op_tap::record(op_tap::TappedOp::Attention { rows });
        let (rows, kv_len, nh, nkv, hd, blk, top_k, pos) = (
            rows as usize,
            kv_len as usize,
            n_head as usize,
            n_kv as usize,
            head_dim as usize,
            block_size as usize,
            top_k as usize,
            pos as usize,
        );
        let attn = attn_emu(op_idx)?;
        if attn.needs_rows() {
            return Err(self.refuse(format!(
                "cpu backend: emulation: op {op_idx}: MsaAttention does not support row emulation"
            )));
        }
        let qs = &vals[q.0 as usize];
        if qs.len() < rows * nh * hd {
            return Err(self.refuse(format!(
                "cpu Op::MsaAttention: q holds {} elements, need {}",
                qs.len(),
                rows * nh * hd
            )));
        }
        let bidx = &vals[block_idx.0 as usize];
        if bidx.len() < rows * nkv * top_k {
            return Err(self.refuse(format!(
                "cpu Op::MsaAttention: block_idx holds {} entries, need {}",
                bidx.len(),
                rows * nkv * top_k
            )));
        }
        for (i, v) in bidx[..rows * nkv * top_k].iter().enumerate() {
            let b = v.to_bits() as usize;
            if b >= n_blk {
                return Err(self.refuse(format!(
                    "cpu Op::MsaAttention: block index {b} at entry {i} is past block count {n_blk}"
                )));
            }
        }
        let kbuf = bound(g, bindings, k_cache)?;
        let vbuf = bound(g, bindings, v_cache)?;
        let need = kv_len.min(cap_rows) * nkv * hd;
        let (k_in_place, v_in_place) = self.kv_in_place(g, k_cache, v_cache, kbuf, vbuf, attn);
        let kguard = k_in_place.then(|| cpu_buf(kbuf).read());
        let ks_own =
            (!k_in_place).then(|| self.widen_kv(rc, kbuf, g.desc(k_cache).dtype, need, attn.k));
        let ks_rows = match (&kguard, &ks_own) {
            (Some(g_), _) => attn_kv::KvRows::in_place(g_, g.desc(k_cache).dtype, need),
            (None, Some(v)) => attn_kv::KvRows::F32(std::borrow::Cow::Borrowed(v)),
            (None, None) => unreachable!("K is read in place or materialized"),
        };
        let ks = &ks_rows;
        let vguard = (v_in_place && v_cache != k_cache).then(|| cpu_buf(vbuf).read());
        let vs_own = (!v_in_place && v_cache != k_cache)
            .then(|| self.widen_kv(rc, vbuf, g.desc(v_cache).dtype, need, attn.v));
        let vs_rows = match (&vguard, &vs_own) {
            (Some(g_), _) => Some(attn_kv::KvRows::in_place(g_, g.desc(v_cache).dtype, need)),
            (None, Some(v)) => Some(attn_kv::KvRows::F32(std::borrow::Cow::Borrowed(v))),
            (None, None) => None,
        };
        let vs = vs_rows.as_ref().unwrap_or(ks);
        let group = nh / nkv;
        let mut out = rc.for_overwrite(rows * nh * hd);
        out.fill(0.0);
        self.pool()
            .for_chunks_mut(&mut out, hd, 1, &|pair, ob_slice| {
                let ti = pair / nh;
                let h = pair % nh;
                let kvh = h / group;
                let abs = pos + ti;
                let hi = (abs + 1).min(kv_len);
                let mut selected = vec![false; n_blk];
                let slot_base = (ti * nkv + kvh) * top_k;
                for s in 0..top_k {
                    selected[bidx[slot_base + s].to_bits() as usize] = true;
                }
                let qrow = &qs[(ti * nh + h) * hd..(ti * nh + h + 1) * hd];
                let mut keys: Vec<usize> = Vec::with_capacity(top_k * blk);
                let mut sc: Vec<f32> = Vec::with_capacity(top_k * blk);
                let mut mx = f32::NEG_INFINITY;
                for (b, &sel) in selected.iter().enumerate() {
                    if !sel {
                        continue;
                    }
                    let j0 = b * blk;
                    if j0 >= hi {
                        continue;
                    }
                    let j1 = ((b + 1) * blk).min(hi);
                    for j in j0..j1 {
                        let s = ks.dot(dots, qrow, (j * nkv + kvh) * hd, hd) * scale;
                        mx = mx.max(s);
                        keys.push(j);
                        sc.push(s);
                    }
                }
                if sc.is_empty() {
                    return;
                }
                math::exp_sub_slice(&mut sc, mx);
                let mut l = 0f32;
                for &e in &sc {
                    l += e;
                }
                for (&e, &j) in sc.iter().zip(&keys) {
                    let p = e / l;
                    vs.axpy(dots, ob_slice, (j * nkv + kvh) * hd, hd, p);
                }
            });
        for own in [ks_own, vs_own].into_iter().flatten() {
            rc.give(own);
        }
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
