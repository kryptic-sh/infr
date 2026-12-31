//! The `Recorder`'s token selection: argmax and the top-k samplers, and the decode-replay id ring
//! and params advance that carry the chosen token from one step to the next.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Greedy argmax over `[rows, n]` logits → token ids (u32) in `out_id[0..rows]`. Lets greedy
    /// decode (rows == 1) and the MTP verify accept (rows == m, issue #31) read back 4 bytes/row
    /// instead of the whole vocab logits.
    pub fn argmax(
        &self,
        logits: &dyn Buffer,
        part: &dyn Buffer,
        out_id: &dyn Buffer,
        n: usize,
        rows: usize,
    ) {
        // Two-stage (see argmax.comp): 256 slice partials in parallel across the GPU, then a
        // one-workgroup reduce. `part` = 512 f32 scratch (vals + idx bit-patterns), reused across
        // rows — the hazard tracker orders row r+1's partial pass after row r's reduce (WAR).
        // Rows loop sequentially (m is small, 2-7 for MTP); a single-workgroup whole-vocab scan
        // measured 18% SLOWER than the download it replaced, so each row keeps the full
        // 256-workgroup two-stage shape.
        let k1 = self
            .be
            .kernel("argmax_part", crate::kernels::argmax_part_spv(), 2, 8);
        let k2 = self.be.kernel("argmax", crate::kernels::argmax_spv(), 2, 8);
        for row in 0..rows {
            let mut p1 = [0u8; 8];
            p1[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
            p1[4..8].copy_from_slice(&((row * n) as u32).to_ne_bytes());
            self.neutral();
            self.dispatch(k1, &[Self::vkb(logits), Self::vkb(part)], 1, &p1, 256);
            let mut p2 = [0u8; 8];
            p2[0..4].copy_from_slice(&256u32.to_ne_bytes());
            p2[4..8].copy_from_slice(&(row as u32).to_ne_bytes());
            self.neutral();
            self.dispatch(k2, &[Self::vkb(part), Self::vkb(out_id)], 1, &p2, 1);
        }
    }

    /// Fused single-row argmax + softmax top-1 probability (`Op::ArgmaxProb`) — the MTP
    /// draft-loop accept (issue #33 follow-up to [`Recorder::argmax`]'s VERIFY-side fusion,
    /// de35727): `out_id[0]`/`out_prob[0]` read back 8 bytes total instead of the `[n]` logits row
    /// plus the host argmax + `sum exp` scan it replaces (measured the dominant per-step draft
    /// cost, not the download itself — see `Op::ArgmaxProb`'s doc). Two-stage, the SAME
    /// 256-workgroup-partials -> 1-workgroup-merge shape as `argmax`, with an online-softmax
    /// `sum_exp` carried alongside the (max, idx) reduction (see argmax_prob.comp). Single row
    /// only — the draft loop self-chains one token at a time.
    pub fn argmax_prob(
        &self,
        logits: &dyn Buffer,
        part: &dyn Buffer,
        out_id: &dyn Buffer,
        out_prob: &dyn Buffer,
        n: usize,
    ) {
        let k1 = self.be.kernel(
            "argmax_prob_part",
            crate::kernels::argmax_prob_part_spv(),
            2,
            4,
        );
        let k2 = self
            .be
            .kernel("argmax_prob", crate::kernels::argmax_prob_spv(), 3, 4);
        let p1 = (n as u32).to_ne_bytes();
        self.neutral();
        self.dispatch(k1, &[Self::vkb(logits), Self::vkb(part)], 1, &p1, 256);
        let p2 = 256u32.to_ne_bytes();
        // TWO output buffers (`out_id` AND `out_prob`) — `n_out` must be 2, not 1, or the hazard
        // tracker's `dispatch3` split treats `out_id` as a READ (see that fn's doc), so a LATER op
        // in the SAME graph that reads `out_id` (issue #33's chained draft loop feeds it straight
        // into the next step's `Op::EmbedGather` `ids`) gets no RAW barrier against this write —
        // previously harmless because nothing downstream of a fused `id_prob` ever read `out_id`
        // within the same `execute()` call (the caller always downloaded it after a full
        // queue-idle `execute`), until `build_mtp_draft_chain_graph` did exactly that.
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(part), Self::vkb(out_id), Self::vkb(out_prob)],
            2,
            &p2,
            1,
        );
    }

    /// Log the sampled token id into the chained-decode ring: `ring[params[0] & 63] = id[0]`.
    /// Recorded LAST in the decode replay (after Argmax/Sample wrote `id`) — the host reads the
    /// whole chunk's ids from the ring after ONE n-replay submission.
    pub fn id_log(&self, params: &dyn Buffer, id: &dyn Buffer, ring: &dyn Buffer) {
        let k = self.be.kernel("id_log", crate::kernels::id_log_spv(), 3, 0);
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(params), Self::vkb(id), Self::vkb(ring)],
            1,
            &[],
            1,
        );
    }

    /// Log the sampled token id into the device penalty history buffer when
    /// `params[0] + 1 >= prompt_len`: `hist[seed_len + (params[0] - (prompt_len - 1))] = id[0]`.
    /// Recorded alongside [`Self::id_log`] when a decode replay contains `Op::Penalties`.
    pub fn hist_log(
        &self,
        params: &dyn Buffer,
        id: &dyn Buffer,
        hist: &dyn Buffer,
        prompt_len: u32,
        seed_len: u32,
    ) {
        let k = self
            .be
            .kernel("hist_log", crate::kernels::hist_log_spv(), 3, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&prompt_len.to_ne_bytes());
        push[4..8].copy_from_slice(&seed_len.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(params), Self::vkb(id), Self::vkb(hist)],
            1,
            &push,
            1,
        );
    }

    /// On-device repetition, presence, and frequency penalties (`Op::Penalties`) for the static
    /// path (baked `pos`). Mutates `logits` in place and sparse-clears `state` back to zero.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn penalties(
        &self,
        hist: &dyn Buffer,
        logits: &dyn Buffer,
        state: &dyn Buffer,
        vocab: u32,
        prompt_len: u32,
        seed_len: u32,
        last_n: u32,
        repeat: f32,
        presence: f32,
        frequency: f32,
        pos: u32,
    ) {
        let k = self
            .be
            .kernel("penalties", crate::kernels::penalties_spv(), 3, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&vocab.to_ne_bytes());
        push[4..8].copy_from_slice(&prompt_len.to_ne_bytes());
        push[8..12].copy_from_slice(&seed_len.to_ne_bytes());
        push[12..16].copy_from_slice(&last_n.to_ne_bytes());
        push[16..20].copy_from_slice(&repeat.to_ne_bytes());
        push[20..24].copy_from_slice(&presence.to_ne_bytes());
        push[24..28].copy_from_slice(&frequency.to_ne_bytes());
        push[28..32].copy_from_slice(&pos.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(hist), Self::vkb(logits), Self::vkb(state)],
            2,
            &push,
            1,
        );
    }

    /// On-device repetition, presence, and frequency penalties (`Op::Penalties`) for the
    /// record-once / chained decode replay (`RopeMode::Dynamic`): reads `pos` from `params[0]`
    /// instead of a baked push constant.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn penalties_dyn(
        &self,
        hist: &dyn Buffer,
        params: &dyn Buffer,
        logits: &dyn Buffer,
        state: &dyn Buffer,
        vocab: u32,
        prompt_len: u32,
        seed_len: u32,
        last_n: u32,
        repeat: f32,
        presence: f32,
        frequency: f32,
    ) {
        let k = self
            .be
            .kernel("penalties_dyn", crate::kernels::penalties_dyn_spv(), 4, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&vocab.to_ne_bytes());
        push[4..8].copy_from_slice(&prompt_len.to_ne_bytes());
        push[8..12].copy_from_slice(&seed_len.to_ne_bytes());
        push[12..16].copy_from_slice(&last_n.to_ne_bytes());
        push[16..20].copy_from_slice(&repeat.to_ne_bytes());
        push[20..24].copy_from_slice(&presence.to_ne_bytes());
        push[24..28].copy_from_slice(&frequency.to_ne_bytes());
        push[28..32].copy_from_slice(&0u32.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[
                Self::vkb(hist),
                Self::vkb(params),
                Self::vkb(logits),
                Self::vkb(state),
            ],
            2,
            &push,
            1,
        );
    }

    /// Advance the decode-replay `params` SSBO on the device: `[pos, kv_len] -> [pos+1, pos+2]`.
    /// Recorded FIRST in the decode replay so the position stream never leaves the GPU.
    pub fn params_advance(&self, params: &dyn Buffer) {
        let k = self
            .be
            .kernel("params_advance", crate::kernels::params_advance_spv(), 1, 0);
        self.neutral();
        self.dispatch(k, &[Self::vkb(params)], 1, &[], 1);
    }

    /// Vocab-scale GPU stochastic sampling (`Op::Sample`): temperature + top-k + top-p + min-p over
    /// `n` logits → token id in `out_id[0]`, with the uniform draw read from the 1-float `u` BUFFER
    /// (record-once replayable — the host rewrites 4 bytes per token). Two-stage (see
    /// sample_topk.comp); `cand` = `2*256*top_k` f32 scratch for `2 <= top_k <= SAMPLE_KMAX`, or
    /// `2*256*SAMPLE_KMAX + 512` f32 scratch when `top_k == 0` (full-vocabulary mode, writing
    /// `u32::MAX` to `out_id[0]` if the kept support overflows `SAMPLE_KMAX`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn sample_topk(
        &self,
        logits: &dyn Buffer,
        cand: &dyn Buffer,
        u: &dyn Buffer,
        out_id: &dyn Buffer,
        n: usize,
        top_k: usize,
        temp: f32,
        top_p: f32,
        min_p: f32,
    ) {
        debug_assert!(top_k == 0 || top_k >= 2);
        assert_shared_limit("sample_topk", "top_k", top_k, SAMPLE_KMAX);
        let k_cand = if top_k == 0 { SAMPLE_KMAX } else { top_k };
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(top_k as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&temp.to_ne_bytes());
        push[12..16].copy_from_slice(&top_p.to_ne_bytes());
        push[16..20].copy_from_slice(&min_p.to_ne_bytes());
        let k1 = self.be.kernel(
            "sample_topk_part",
            crate::kernels::sample_topk_part_spv(),
            2,
            20,
        );
        self.neutral();
        self.dispatch(k1, &[Self::vkb(logits), Self::vkb(cand)], 1, &push, 256);
        let mut push2 = [0u8; 20];
        push2[0..4].copy_from_slice(&(256u32 * k_cand as u32).to_ne_bytes());
        push2[4..20].copy_from_slice(&push[4..20]);
        let k2 = self
            .be
            .kernel("sample_topk", crate::kernels::sample_topk_spv(), 3, 20);
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(cand), Self::vkb(u), Self::vkb(out_id)],
            1,
            &push2,
            1,
        );
    }

    /// Vocab-scale GPU stochastic sampling for the CHAINED/record-once decode replay (`Op::Sample`
    /// under `RopeMode::Dynamic`): identical to [`Recorder::sample_topk`], but stage 2 reads its
    /// uniform draw from the 64-slot `u` ring at `u_buf[params[0] & 63]` instead of `u_buf[0]` —
    /// the same ring geometry `id_log` keys its ring on, so ONE recording replays correctly whether
    /// the caller drives it singly (`execute`) or chained (`execute_chain`, N replays/submission),
    /// consuming the host RNG stream in lockstep with the per-token host sampler either way.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn sample_topk_chain(
        &self,
        logits: &dyn Buffer,
        cand: &dyn Buffer,
        u: &dyn Buffer,
        params: &dyn Buffer,
        out_id: &dyn Buffer,
        n: usize,
        top_k: usize,
        temp: f32,
        top_p: f32,
        min_p: f32,
    ) {
        debug_assert!(top_k == 0 || top_k >= 2);
        assert_shared_limit("sample_topk_chain", "top_k", top_k, SAMPLE_KMAX);
        let k_cand = if top_k == 0 { SAMPLE_KMAX } else { top_k };
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(top_k as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&temp.to_ne_bytes());
        push[12..16].copy_from_slice(&top_p.to_ne_bytes());
        push[16..20].copy_from_slice(&min_p.to_ne_bytes());
        let k1 = self.be.kernel(
            "sample_topk_part",
            crate::kernels::sample_topk_part_spv(),
            2,
            20,
        );
        self.neutral();
        self.dispatch(k1, &[Self::vkb(logits), Self::vkb(cand)], 1, &push, 256);
        let mut push2 = [0u8; 20];
        push2[0..4].copy_from_slice(&(256u32 * k_cand as u32).to_ne_bytes());
        push2[4..20].copy_from_slice(&push[4..20]);
        // Binding order matches sample_topk.comp's CHAIN layout: cand(0), u_buf(1), params(2),
        // out_id(3) — `params` is a READ so it sits before the write (`dispatch`'s hazard tracker
        // treats the trailing `n_out` bound buffers as writes).
        let k2 = self.be.kernel(
            "sample_topk_chain",
            crate::kernels::sample_topk_chain_spv(),
            4,
            20,
        );
        self.neutral();
        self.dispatch(
            k2,
            &[
                Self::vkb(cand),
                Self::vkb(u),
                Self::vkb(params),
                Self::vkb(out_id),
            ],
            1,
            &push2,
            1,
        );
    }

    /// DiffusionGemma entropy-bound sampler reduction (docs/models/diffusion-gemma.md): fused
    /// per-canvas-row entropy-bound sampler reduction — argmax/entropy/CDF-sample over `[rows, dim]`
    /// logits, one workgroup per row, plus the row's `max z` and `Z` for the fused-softmax op.
    /// `u` is `rows` host-drawn uniform `[0,1)` floats (the CDF-inversion target draw). Writes
    /// `argmax_out`/`entropy_out`/`sampled_out`/`max_out`/`z_out` (each `[rows]`) — only those tiny
    /// arrays need to leave the GPU, not the `[rows, dim]` logits themselves. See
    /// `dg_eb_sample.comp`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    pub fn dg_eb_sample(
        &self,
        logits: &dyn Buffer,
        u: &dyn Buffer,
        argmax_out: &dyn Buffer,
        entropy_out: &dyn Buffer,
        sampled_out: &dyn Buffer,
        max_out: &dyn Buffer,
        z_out: &dyn Buffer,
        rows: usize,
        dim: usize,
        temp_inv: f32,
    ) {
        let k = self.be.kernel_params(
            "dg_eb_sample",
            crate::kernels::dg_eb_sample_spv(),
            7,
            8,
            self.wg256_pow2_params(),
        );
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&temp_inv.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[
                Self::vkb(logits),
                Self::vkb(u),
                Self::vkb(argmax_out),
                Self::vkb(entropy_out),
                Self::vkb(sampled_out),
                Self::vkb(max_out),
                Self::vkb(z_out),
            ],
            5,
            &push,
            rows as u32,
        );
    }

    /// Experimental sparse self-conditioning soft-embedding (`Op::ExpSparseSoft`, the
    /// `kernels.exp_sparse_sc` knob): per-row top-K probabilities of `[rows, vocab]` logits and
    /// the weighted gather of their `k` embedding rows from the row-major f16 `table`, one
    /// workgroup per row. See `exp_sparse_sc.comp`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    pub fn exp_sparse_sc(
        &self,
        logits: &dyn Buffer,
        table: &dyn Buffer,
        dst: &dyn Buffer,
        dropped: &dyn Buffer,
        rows: usize,
        vocab: usize,
        ne: usize,
        k: usize,
        temp_inv: f32,
    ) {
        let kernel = self
            .be
            .kernel("exp_sparse_sc", crate::kernels::exp_sparse_sc_spv(), 4, 20);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(vocab as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(k as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&temp_inv.to_ne_bytes());
        self.neutral();
        self.dispatch(
            kernel,
            &[
                Self::vkb(logits),
                Self::vkb(table),
                Self::vkb(dst),
                Self::vkb(dropped),
            ],
            2,
            &push,
            rows as u32,
        );
    }
}
