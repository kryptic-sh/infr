//! The `Recorder`'s attention: the decode, split-KV and prefill attention kernels with their replay
//! decisions, the KV-cache stores and dequantizes, and the MLA, indexer and compressor ops.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// MLA attention (DeepSeek V2/V3 absorbed form). One workgroup per (token, head) — the dispatch
    /// below is `rows * n_head` groups — and that group's 128 lanes cooperate on the one head's
    /// math. The KV cache holds ONE row per token (key_length = kv_lora_rank + qk_rope_dim wide).
    ///
    /// The kernel's `sq`/`sv` shared arrays are fixed-size; the caller must have checked the dims
    /// against `adapter::MLA_MAX_KEY_LEN` / `adapter::MLA_MAX_KV_LORA_RANK` (the `Op::Mla` arm of
    /// `lower_op` does) — a wider latent overruns shared memory here with no diagnostic.
    #[allow(clippy::too_many_arguments)]
    pub fn mla(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        wk_b: &dyn Buffer,
        wv_b: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        q_head_dim: u32,
        kv_lora_rank: u32,
        qk_nope_dim: u32,
        qk_rope_dim: u32,
        v_head_dim: u32,
        scale: f32,
        pos: u32,
        mask_type: u32,
        window: u32,
        theta: f32,
        // The internal q_pe rope's per-pair frequencies (`qk_rope_dim/2` floats):
        // `VulkanBackend::rope_freq_table` for `theta` and `qk_rope_dim`.
        freqs: &dyn Buffer,
        cache_cap_rows: u32,
        // `AttnMask::Canvas { lo }`'s lower bound. Read by the shader on `mask_type == 2` only;
        // pass 0 for the causal and sliding-window masks, which derive their own `lo`.
        canvas_lo: u32,
        // YaRN per-pair frequency divisors for the internal q_pe rope (`qk_rope_dim/2` floats) —
        // selects the `-DFREQ_FACTORS` kernel build (a compile-time presence; the plain `mla`
        // build has no ff binding).
        freq_factors: Option<&dyn Buffer>,
        // deepseek32's additive `[rows, kv_len]` top-k score mask — selects the `-DKEY_BIAS`
        // build. Independent of `freq_factors`, hence the four kernels. Both optional reads bind
        // BEFORE `dst`, which must stay the trailing (hazard-tracked write) binding.
        key_bias: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 60];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&q_head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&kv_lora_rank.to_ne_bytes());
        push[20..24].copy_from_slice(&qk_nope_dim.to_ne_bytes());
        push[24..28].copy_from_slice(&qk_rope_dim.to_ne_bytes());
        push[28..32].copy_from_slice(&v_head_dim.to_ne_bytes());
        push[32..36].copy_from_slice(&scale.to_ne_bytes());
        push[36..40].copy_from_slice(&pos.to_ne_bytes());
        push[40..44].copy_from_slice(&mask_type.to_ne_bytes());
        push[44..48].copy_from_slice(&window.to_ne_bytes());
        push[48..52].copy_from_slice(&theta.to_ne_bytes());
        push[52..56].copy_from_slice(&cache_cap_rows.to_ne_bytes());
        push[56..60].copy_from_slice(&canvas_lo.to_ne_bytes());
        // The optional reads bind BEFORE dst: the hazard tracker treats the trailing `n_out`
        // bindings as writes, and `dst` must be the tracked one — binding ff/kbias last would mark
        // read-only buffers as written and leave `dst` untracked (no barrier before the
        // wo-projection read → nondeterminism).
        let mut bufs = vec![
            Self::vkb(q),
            Self::vkb(k_cache),
            Self::vkb(wk_b),
            Self::vkb(wv_b),
            Self::vkb(freqs),
        ];
        bufs.extend(freq_factors.map(Self::vkb));
        bufs.extend(key_bias.map(Self::vkb));
        bufs.push(Self::vkb(dst));
        let sg = crate::gemm::mla_sg_tier(self.be.tuning(), self.be.caps());
        let (name, spv) = crate::gemm::mla_kernel(sg, freq_factors.is_some(), key_bias.is_some());
        // The `-DMLA_SG` builds read `gl_SubgroupID` and index a `MLA_NSG`-wide shared array, both
        // sized from the pinned width — so they go through `kernel_sg`, which sets
        // `requiredSubgroupSize` AND `REQUIRE_FULL_SUBGROUPS`. The scalar builds need neither and
        // keep the unpinned pipeline they have always had.
        let k = if sg {
            self.be
                .kernel_sg(name, spv, bufs.len(), 60, crate::gemm::MLA_SG_WIDTH)
        } else {
            self.be.kernel(name, spv, bufs.len(), 60)
        };
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(k, &bufs, 1, &push, rows * n_head);
    }

    /// Expand `Op::LightningIndexer`'s `[rows, top_k]` key indices into the additive `[rows,
    /// kv_len]` f32 score mask `Recorder::mla`'s `key_bias` adds (`topk_mask.comp`,
    /// `Op::TopkMask`): one workgroup per query row, `-inf` fill then a scatter of `0.0`.
    pub fn topk_mask(
        &self,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        top_k: u32,
    ) {
        let k = self
            .be
            .kernel("topk_mask", crate::gemm::topk_mask_spv(), 2, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&top_k.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(k, &[Self::vkb(idx), Self::vkb(dst)], 1, &push, rows);
    }

    /// DeepSeek V3.2 lightning indexer (`lightning_indexer.comp`, `Op::LightningIndexer`): scores
    /// every cached key against the row's indexer heads and writes the top-`top_k` key indices.
    /// One workgroup per query row — the dispatch below is `rows` groups, and each group's 256
    /// lanes split the KEY axis.
    ///
    /// `scores` is caller-provided scratch of at least `rows * kv_len` f32s; the kernel fills it
    /// (phase 1) and reads it back (phase 2), so it must not alias anything else live. It is
    /// counted as a written binding alongside `dst` so the hazard tracker barriers it.
    #[allow(clippy::too_many_arguments)]
    pub fn lightning_indexer(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        w: &dyn Buffer,
        scores: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        head_dim: u32,
        top_k: u32,
        scale: f32,
        pos: u32,
        block_ratio: u32,
    ) {
        let k = self.be.kernel(
            "lightning_indexer",
            crate::gemm::lightning_indexer_spv(),
            5,
            32,
        );
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&top_k.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[24..28].copy_from_slice(&pos.to_ne_bytes());
        push[28..32].copy_from_slice(&block_ratio.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(w),
                Self::vkb(scores),
                Self::vkb(dst),
            ],
            2, // scores + dst are both written
            &push,
            rows,
        );
    }

    /// Cached attention: q `[q_len,nh,hd]` (abs positions `pos_offset..`) over the K/V cache
    /// `[kv_len,nkv,hd]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        // Sliding-window attention: a query at abs pos `p` attends only keys `j > p - window`.
        // `0` = full causal (llama/qwen3 + gemma full-attention layers).
        window: usize,
        // QK scale: `> 0` overrides the default 1/√hd (gemma4 passes 1.0). `0.0` = default.
        scale: f32,
        // Per-side planar Q8_0 KV read (K and V independent). `cap` = total cache elements (planar
        // scales base), unused when both are f16.
        k_q8: bool,
        v_q8: bool,
        cap: usize,
    ) {
        let (name, spv) = match (k_q8, v_q8) {
            (false, false) => ("attn_kv", crate::gemm::attn_kv_spv()),
            (true, false) => ("attn_kv_kq8", crate::gemm::attn_kv_kq8_spv()),
            (false, true) => ("attn_kv_vq8", crate::gemm::attn_kv_vq8_spv()),
            (true, true) => ("attn_kv_q8", crate::gemm::attn_kv_q8_spv()),
        };
        let kern = self.be.kernel(name, spv, 4, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(o)],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// [`Self::attn_kv`] plus per-head ATTENTION SINKS (`attn_kv.comp`'s -DSINKS build,
    /// `Op::Attention::sinks`): `sinks[nh]` f32 binds at slot 3 (output last at 4), and each head's
    /// sink logit joins the softmax max and denominator without contributing a value row.
    ///
    /// f16 KV, bound, static — no Q8/BDA/params twins, so the adapter must have already refused
    /// those shapes. Doing it that way (rather than adding SINKS to every tier) keeps the sinks
    /// arithmetic in ONE kernel; deepseek4's wiring slice can widen it if the perf demands.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_sinks(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        sinks: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        cap: usize,
    ) {
        let kern = self
            .be
            .kernel("attn_kv_sinks", crate::gemm::attn_kv_sinks_spv(), 5, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            // `o` LAST: the trailing `n_out` bindings are the hazard-tracked writes, so the sinks
            // weight must bind before it (same rule as `rope_ff`'s divisors and `mla_bias`).
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(sinks),
                Self::vkb(o),
            ],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// [`Self::attn_kv`] plus an additive per-(row, key) score BIAS (`attn_kv.comp`'s
    /// -DBIAS build, `Op::Attention::key_bias`): `bias[q_len, kv_len]` f32 binds at slot 3 (output
    /// last at 4), added to each key's scaled score before the softmax max — deepseek4 CSA's top-k
    /// mask. Same f16-KV-only, static, bound restriction as [`Self::attn_kv_sinks`].
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_bias(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        bias: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        cap: usize,
    ) {
        let kern = self
            .be
            .kernel("attn_kv_bias", crate::gemm::attn_kv_bias_spv(), 5, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(bias),
                Self::vkb(o),
            ],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// [`Self::attn_kv_sinks`] plus [`Self::attn_kv_bias`]'s score bias, both at once
    /// (`attn_kv.comp`'s `-DSINKS -DBIAS` build) — DeepSeek V4's CSA layers, which carry
    /// `attn_sinks` AND the lightning indexer's top-k mask on the SAME attention. `sinks[nh]` binds
    /// at slot 3, `bias[q_len, kv_len]` at slot 4, output last at 5.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_sinks_bias(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        sinks: &dyn Buffer,
        bias: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        cap: usize,
    ) {
        let kern = self.be.kernel(
            "attn_kv_sinks_bias",
            crate::gemm::attn_kv_sinks_bias_spv(),
            6,
            36,
        );
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(sinks),
                Self::vkb(bias),
                Self::vkb(o),
            ],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// [`Self::attn_kv`] plus DeepSeek V4's COMPRESSED key segment (`attn_kv.comp`'s
    /// `-DCOMP` builds, `Op::Attention::comp`): `comp[comp_len, nkv*hd]` f16 is attended after the
    /// raw keys in the same online softmax, block `j` visible to the row at `p` iff
    /// `j < (p + 1) / comp_ratio`, and serves as its own values. `sinks[nh]` (optional) binds at
    /// slot 3, then `comp`, then the optional `comp_bias[q_len, comp_len]` f32, output last.
    ///
    /// Same f16-KV-only, static, bound restriction as [`Self::attn_kv_sinks`]; the raw-side
    /// bias of [`Self::attn_kv_bias`] has no `-DCOMP` twin.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_comp(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        sinks: Option<&dyn Buffer>,
        comp: &dyn Buffer,
        comp_bias: Option<&dyn Buffer>,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        cap: usize,
        comp_len: u32,
        comp_ratio: u32,
    ) {
        let (name, spv) = match (sinks.is_some(), comp_bias.is_some()) {
            (false, false) => ("attn_kv_comp", crate::gemm::attn_kv_comp_spv()),
            (false, true) => ("attn_kv_comp_bias", crate::gemm::attn_kv_comp_bias_spv()),
            (true, false) => ("attn_kv_comp_sinks", crate::gemm::attn_kv_comp_sinks_spv()),
            (true, true) => (
                "attn_kv_comp_sinks_bias",
                crate::gemm::attn_kv_comp_sinks_bias_spv(),
            ),
        };
        let mut bufs = vec![Self::vkb(q), Self::vkb(kc), Self::vkb(vc)];
        bufs.extend(sinks.map(Self::vkb));
        bufs.push(Self::vkb(comp));
        bufs.extend(comp_bias.map(Self::vkb));
        // `o` LAST: the trailing binding is the hazard-tracked write.
        bufs.push(Self::vkb(o));
        let kern = self.be.kernel(name, spv, bufs.len(), 44);
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&comp_len.to_ne_bytes());
        push[40..44].copy_from_slice(&comp_ratio.to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(kern, &bufs, 1, &push, (q_len * nh) as u32);
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv`] (#74 slice 1): reads the K/V cache by 64-bit device
    /// address (`k_addr`/`v_addr`, kv_addr.glsl) instead of the bound SSBOs at slots 1/2. Bit-
    /// identical to the bound build (proven by kv_addr_parity.rs); production forks here from
    /// adapter.rs when both KV buffers report a `device_addr` (attn_kv stays dual-arm: the
    /// quantized-KV-prefill scalar read off the Activations dequant scratch has none → bound). Push
    /// grows by k_lo/k_hi/v_lo/v_hi (uvec2 splits, avoiding 8-byte push alignment).
    ///
    /// `kc`/`vc` are still bound at slots 1/2 as INERT descriptors the shader never reads — solely so
    /// `Recorder::sync`'s hazard tracker still sees the KV read and orders it after the store kernel's
    /// write (a BDA pointer read is invisible to that descriptor-based tracker — the dropped-barrier
    /// class fixed for the MoE pager in 843a759). `k_addr`/`v_addr` need not equal
    /// `kc`/`vc`.device_addr(): the parity test parks the SAME cache behind a non-zero prefix and
    /// passes base+prefix, while binding the prefixed buffer for the hazard edge.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        k_q8: bool,
        v_q8: bool,
        cap: usize,
    ) {
        let (name, spv) = match (k_q8, v_q8) {
            (false, false) => ("attn_kv_bda", crate::gemm::attn_kv_bda_spv()),
            (true, false) => ("attn_kv_kq8_bda", crate::gemm::attn_kv_kq8_bda_spv()),
            (false, true) => ("attn_kv_vq8_bda", crate::gemm::attn_kv_vq8_bda_spv()),
            (true, true) => ("attn_kv_q8_bda", crate::gemm::attn_kv_q8_bda_spv()),
        };
        // n_buf stays 4 (q, K, V, o): slots 1/2 keep the KV binds the -DKV_BDA shader ignores — see
        // the doc above (hazard-tracking only), mirroring the weight side's linear_f16 filler bind.
        let kern = self.be.kernel(name, spv, 4, 52);
        let mut push = [0u8; 52];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(k_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
        push[44..48].copy_from_slice(&(v_addr as u32).to_ne_bytes());
        push[48..52].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(o)],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// Non-FA prefill attention: clean coopmat QK → row softmax → coopmat PV (ollama's approach).
    /// `q`=\[mpad,nh,hd\] f16, `kc`/`vc`=\[kv_len,nkv,hd\] f16, `attn`=\[mpad,nh*hd\] f32 out, `s`=
    /// \[nh,mpad,kv_pad\] f32 scratch (mpad=ceil(n/64)*64, kv_pad=ceil(kv_len/256)*256; the
    /// softmax overwrites each row's scores with its f16 P), or f16 under `f16_scores` (half the
    /// scratch, f16 scores as the tier stored them before the f32 ones). `pos_offset` is the
    /// absolute position of query row 0 (for causal masking).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_nonfa(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        s: &dyn Buffer,
        pv_part: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        f16_scores: bool,
    ) {
        let mpad = (n.div_ceil(64) * 64) as u32;
        // kv padded to NONFA_KV_TILE; extra cols are masked in softmax (and their V is not read by
        // attn_pv). Still %64 so the 4-warp fallback + softmax + attn_pv are unaffected.
        let kv_pad = (kv_len.div_ceil(NONFA_KV_TILE) * NONFA_KV_TILE) as u32;
        // attn_qk loads every K row up to kv_pad unguarded (softmax masks the scores past kv_len);
        // past the buffer that is undefined. attn_pv reads no V row at or past kv_len.
        let kv_bytes = kv_pad as usize * nkv * hd * 2;
        debug_assert!(
            kc.len_bytes() >= kv_bytes,
            "attention_prefill_nonfa: K ({} B) must cover the {kv_pad}-row padded read \
             ({kv_bytes} B)",
            kc.len_bytes(),
        );
        // The kernels write every score of the padded [nh, mpad, kv_pad] tile, and index P as f16
        // elements (`p_mul` per score slot) in 32 bits.
        let score_size = if f16_scores { 2 } else { 4 };
        let p_mul = score_size as u32 / 2;
        let score_bytes = nh * mpad as usize * kv_pad as usize * score_size;
        assert!(
            s.len_bytes() >= score_bytes,
            "attention_prefill_nonfa: the scores scratch ({} B) must hold the {score_bytes}-byte \
             padded tile",
            s.len_bytes(),
        );
        assert!(
            u32::try_from(score_bytes / 2).is_ok(),
            "attention_prefill_nonfa: the f16 P index of a {score_bytes}-byte tile overflows 32 bits",
        );
        let hdu = hd as u32;
        // scale override: >0 uses the caller's value (gemma4 = 1.0, QK-norm controls magnitude);
        // 0 keeps the default 1/√hd (qwen3, gemma3).
        let scale = if scale > 0.0 {
            scale
        } else {
            1.0f32 / (hd as f32).sqrt()
        };

        // stage 1: S = scale·Q·Kᵀ. 8-warp/256-thread warptile (BN=256, matches ollama's mul_mm)
        // unless `attn_nonfa.qk_warp` = false forces the 4-warp/2×2 attn_qk.
        let qk_warp = nonfa_qk_warp(self.be.tuning());
        let (qk_name, qk_spv, qk_bn) = match (qk_warp, f16_scores) {
            (true, false) => ("attn_qk_warp", crate::gemm::attn_qk_warp_spv(), 256u32),
            (true, true) => (
                "attn_qk_warp_s16",
                crate::gemm::attn_qk_warp_s16_spv(),
                256u32,
            ),
            (false, false) => ("attn_qk", crate::gemm::attn_qk_spv(), 64u32),
            (false, true) => ("attn_qk_s16", crate::gemm::attn_qk_s16_spv(), 64u32),
        };
        let three_pass = if f16_scores {
            om::ATTN_THREE_PASS_S16
        } else {
            om::ATTN_THREE_PASS
        };
        let kqk = self.be.kernel_sg(qk_name, qk_spv, 3, 24, 32);
        let mut p = [0u8; 24];
        p[0..4].copy_from_slice(&mpad.to_ne_bytes());
        p[4..8].copy_from_slice(&kv_pad.to_ne_bytes());
        p[8..12].copy_from_slice(&hdu.to_ne_bytes());
        p[12..16].copy_from_slice(&(nh as u32).to_ne_bytes());
        p[16..20].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p[20..24].copy_from_slice(&scale.to_ne_bytes());
        let qk_tiles = (mpad / 64) * (kv_pad / qk_bn);
        self.math(three_pass);
        self.dispatch3(
            kqk,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(s)],
            1,
            &p,
            qk_tiles,
            1,
            nh as u32,
        );

        // stage 2: row softmax (causal + optional sliding window), scores S → f16 P, in place
        let ksm = if f16_scores {
            self.be.kernel(
                "attn_softmax_s16",
                crate::gemm::attn_softmax_s16_spv(),
                1,
                20,
            )
        } else {
            self.be
                .kernel("attn_softmax", crate::gemm::attn_softmax_spv(), 2, 20)
        };
        let sm_buffers = [Self::vkb(s), Self::vkb(s)];
        let mut ps = [0u8; 20];
        ps[0..4].copy_from_slice(&mpad.to_ne_bytes());
        ps[4..8].copy_from_slice(&kv_pad.to_ne_bytes());
        ps[8..12].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        ps[12..16].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        ps[16..20].copy_from_slice(&(window as u32).to_ne_bytes());
        self.rounds(Rounds::ProbsF16);
        self.dispatch3(
            ksm,
            &sm_buffers[..if f16_scores { 1 } else { 2 }],
            1,
            &ps,
            mpad,
            1,
            nh as u32,
        );

        // stage 3: O = P·V  (one coopmat GEMM per head). Split-K when under-occupied: at high ctx
        // mpad is small so the base workgroup count ((mpad/64)*(hd/64)*nh) is far below the GPU's
        // capacity while each grinds a huge kv reduction → split the kv dim across gl_WorkGroupID.y
        // into partials, then sum them.
        let pv_base_wg = (mpad / 64) * (hdu / 64) * nh as u32;
        // The `attn_pv.*` tuning parameters: a fixed count (`attn_pv.splits`, never 0 here — 0
        // selects the policy), else the adaptive policy.
        let n_splits = self.be.tuning().pv.count(pv_base_wg, kv_pad);
        let ksplit = kv_pad.div_ceil(n_splits).div_ceil(32) * 32;
        // 8-warp/256-thread PV warptile (BN=128=hd, matches ollama's mul_mm) when hd%128; else the
        // 4-warp/2×2 attn_pv (also handles hd<128, e.g. hd=64). `attn_nonfa.pv_warp` = false
        // forces the 4-warp.
        let pv_warp = nonfa_pv_warp(self.be.tuning(), hdu);
        let (pv_name, pv_spv, pv_bn) = if pv_warp {
            ("attn_pv_warp", crate::gemm::attn_pv_warp_spv(), 128u32)
        } else {
            ("attn_pv", crate::gemm::attn_pv_spv(), 64u32)
        };
        // attn_pv{,_warp}.comp derive `tilesN = hd/BN` as a comment-only precondition: hd<BN
        // div-by-zeros, a non-multiple hd truncates and never covers the top dims. All shipped head
        // dims are BN-multiples (64/128/256), so this never fires — it pins the invariant at dispatch.
        debug_assert!(
            hdu.is_multiple_of(pv_bn),
            "attn_pv: hd ({hdu}) must be a multiple of BN ({pv_bn}); tilesN=hd/BN would truncate dims / div-by-zero"
        );
        let kpv = self.be.kernel_sg(pv_name, pv_spv, 3, 44, 32);
        let mut pp = [0u8; 44];
        pp[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pp[4..8].copy_from_slice(&kv_pad.to_ne_bytes());
        pp[8..12].copy_from_slice(&hdu.to_ne_bytes());
        pp[12..16].copy_from_slice(&(nh as u32).to_ne_bytes());
        pp[16..20].copy_from_slice(&(nkv as u32).to_ne_bytes());
        pp[20..24].copy_from_slice(&n_splits.to_ne_bytes());
        pp[24..28].copy_from_slice(&ksplit.to_ne_bytes());
        pp[28..32].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        pp[32..36].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        pp[36..40].copy_from_slice(&(window as u32).to_ne_bytes());
        pp[40..44].copy_from_slice(&p_mul.to_ne_bytes());
        let pv_tiles = (mpad / 64) * (hdu / pv_bn);
        let pv_out = if n_splits == 1 { attn } else { pv_part };
        self.math(three_pass);
        self.dispatch3(
            kpv,
            &[Self::vkb(s), Self::vkb(vc), Self::vkb(pv_out)],
            1,
            &pp,
            pv_tiles,
            n_splits,
            nh as u32,
        );
        if n_splits > 1 {
            // sum the per-split partials → attn
            let total = mpad * nh as u32 * hdu;
            let kr = self
                .be
                .kernel("attn_pv_reduce", crate::gemm::attn_pv_reduce_spv(), 2, 8);
            let mut pr = [0u8; 8];
            pr[0..4].copy_from_slice(&total.to_ne_bytes());
            pr[4..8].copy_from_slice(&n_splits.to_ne_bytes());
            self.neutral();
            self.dispatch_wide(
                kr,
                &[Self::vkb(pv_part), Self::vkb(attn)],
                1,
                &pr,
                total.div_ceil(256),
            );
        }
    }

    /// Flash-attention prefill: fused QK→softmax→PV, no materialized S buffer. `q`=\[mpad,nh,hd\] f16,
    /// `kc`/`vc`=\[kv_len,nkv,hd\] f16, `attn`=\[mpad,nh*hd\] f32 out. `pos_offset` = abs position of row
    /// 0 (causal). Split-K over kv for occupancy at high ctx (few q tiles): each (q-tile, head, split)
    /// emits an online-softmax partial into `po`/`pm`/`pl`, merged by attn_flash_combine. Scratch
    /// (caller, sized for ≤8 splits): `po` = 8·mpad·nh·hd f32, `pm`/`pl` = 8·mpad·nh f32. n_splits==1
    /// → single fused kernel writing `attn` directly (no scratch touched).
    ///
    /// `stage` (Levers 2 & 5): `Off` = the default (direct coopMatLoad from bound descriptor, f16
    /// `kc`/`vc`). `Dequant(dt)` (Lever 2) decodes the QUANTIZED GGUF block cache (dt) to f16 in the
    /// QK/PV stage — the caller passes the cache directly and skips the dequant_kv_f16 prepass; on the
    /// warp-eligible hd==128 geometry it uses the register-tiled `attn_flash_warp_deq_*` build (keeps
    /// the fast kernel), else the `attn_flash_partial` staged build. `Stage` (Lever 5, f16) has builds
    /// only for `attn_flash_partial`, so it alone forces the split-K partial+combine path (no fused
    /// `attn_flash`, no `attn_flash_warp`). Both staged modes still use partial+combine at n_splits==1.
    ///
    /// `attn_flash.gqa_fold` sends eligible small-m GQA calls (bound `Off` path at hd 128 with
    /// warp enabled, where `flash_fold_plan` activates) to the folded `attn_flash_own` build
    /// (`attn_flash_own_fold{,_bm32,_bm16}`), taking precedence over `attn_flash.sg_rows` and
    /// `attn_flash.row_own` while keeping unfolded prefill on those builds. Scratch must be sized
    /// for the resolved split count (up to `attn_flash.fold_max_splits` when folded, else
    /// `ATTN_PREFILL_MAX_SPLITS`).
    ///
    /// `attn_flash.coopmat2` (with `caps.coopmat2` and the f16 coopmat tier) sends the bound `Off`
    /// path at hd 128 with the warp kernel enabled to `attn_flash_cm2` (64 rows a workgroup,
    /// in-fragment softmax), taking precedence over `attn_flash.gqa_fold`, `attn_flash.sg_rows` and
    /// `attn_flash.row_own`.
    ///
    /// `attn_flash.sg_rows` sends the bound `Off` path at hd 128 with the warp kernel enabled to
    /// `attn_flash_sg` (64 rows a workgroup, each subgroup owning 16, bit-identical to
    /// `attn_flash_warp{,_bm32}` and `attn_flash_own`), taking precedence over `attn_flash.row_own`
    /// and `attn_flash_warp`; every other path (another head dim, `kv_addr`, `Stage`, `Dequant`,
    /// `attn_flash.warp = false`) keeps the build it takes
    /// with the parameter off.
    ///
    /// `scale` multiplies the raw Q·K score; `0.0` takes the kernel's own `1/√hd`, the arithmetic
    /// every caller before the parameter ran (the convention of the other attention kernels'
    /// `scale` push constant).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_flash(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        po: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        stage: FlashStage,
        // #74 slice 4 resurrection: Some((k_addr, v_addr)) → read the KV cache by 64-bit device address
        // (kv_addr.glsl coopMatLoad base) via the `_bda` builds, opt-in (`attn_flash.kv_bda`) from
        // the adapter. None → bound descriptors, EXACTLY as before. Only honored on the split-K Off
        // path (partial/warp) — the fused single-kernel `attn_flash` and the Stage/Dequant
        // experimental builds have no BDA arm, so they stay bound even when this is Some. kc/vc are
        // ALWAYS bound (inert under BDA) so Recorder::sync keeps the KV store→read hazard edge.
        kv_addr: Option<(u64, u64)>,
        scale: f32,
    ) {
        let mpad = (n.div_ceil(64) * 64) as u32;
        // The `Off` builds load whole K tiles straight from the bound buffer with no kv_len guard
        // (their V tiles past kv_len are staged as zeros, attn_flash_vtile.glsl; the staged builds
        // guard both), so K must cover the padded rows.
        if matches!(stage, FlashStage::Off) {
            let kv_bytes = kv_len.div_ceil(FLASH_KV_TILE) * FLASH_KV_TILE * nkv * hd * 2;
            debug_assert!(
                kc.len_bytes() >= kv_bytes,
                "attention_prefill_flash: K ({} B) must cover the tile-padded read ({kv_bytes} B)",
                kc.len_bytes(),
            );
        }
        let base_wg = (mpad / 64) * nh as u32;
        // `attn_flash.splits`, else the `attn_flash.*` policy.
        let unfolded_splits = self.be.tuning().flash.count(base_wg, kv_len as u32);
        // hd=128 → register-blocked partial (always via partial+combine). Other hd → the
        // 4-subgroup path: single fused kernel for n_splits==1, else the scalar partial.
        //
        // The warp partial's shared scratch is bm*972 B (Ss+Ps+Os+mrow/lrow/corr and the masked
        // V tiles, BN=64/HD=128): bm=64 → 62208 B (needs 64 KB, e.g. RADV); bm=32 → 31104 B (fits
        // NVIDIA 48 KB / MoltenVK 32 KB). A full tile takes bm=64 when the device's
        // maxComputeSharedMemorySize allows it, unless `attn_flash.force_bm32` holds it to bm=32;
        // anything else takes bm=32, with no check that it fits (the `-DSTAGE` bm=32 builds need
        // 33152 B: docs/backlog.md B-FLASH-STAGE-32K).
        // `attn_flash.force_bm32` forces the small (31104 B) tile even on a 64 KB device: a tuning
        // row sets it where the small tile is the faster one (bit-identical output), and a test
        // pins it so the bm=32 shaders run on any GPU.
        let force_bm32 = self.be.tuning().flash_force_bm32;
        // `attn_flash.warp = false` routes to the non-warp partial. Both
        // warp and non-warp paths have a bm=32 build (at most 31104 B) that fits sub-64 KB
        // devices, so the knob is honored everywhere — no longer forced back to warp on NVIDIA /
        // MoltenVK.
        // Dequant-in-flash (Lever 2) now has a WARP build (attn_flash_warp_deq_*), so `Dequant` also
        // keeps the fast register-tiled warp path here — it no longer forfeits warp to the ~2x-slower
        // `attn_flash_partial` (kv-decode-perf-levers). `Stage` (Lever 5, f16) still has builds only
        // for the split-K `attn_flash_partial`, so it alone forces that path (no fused `attn_flash`).
        let warp = matches!(stage, FlashStage::Off | FlashStage::Dequant(_))
            && hd == 128
            && flash_warp_on(self.be.tuning());
        let bound_off_warp = warp && matches!(stage, FlashStage::Off) && kv_addr.is_none();
        // The dequant builds decode the quantized cache and stage K and V as f16.
        let kv = om::kv_inline(match stage {
            FlashStage::Dequant(dt) => Some(dt),
            _ => None,
        });
        // `attn_flash.coopmat2`: the bound f16 warp path takes the VK_NV_cooperative_matrix2
        // build (64 rows a workgroup, clamped K/V loads), ahead of the fold, `sg_rows` and
        // `row_own`; every other path keeps its build.
        let cm2 =
            bound_off_warp && crate::gemm::flash_coopmat2_ok(self.be.caps(), self.be.tuning());
        // Plan 27 S1: `attn_flash.row_own` takes the accumulator-O build, which has no BDA twin —
        // an address-read KV cache keeps the shared-O `_bda` build.
        let row_own = bound_off_warp && !cm2 && self.be.tuning().flash_row_own;
        // Plan 27 S5: the GQA fold picks its own tile (the build the folded rows fill) and split
        // count (raised to refill the grid the fold shrank). When it activates it takes precedence
        // over `attn_flash.sg_rows` and `attn_flash.row_own`; unfolded calls keep their own route.
        let fold = if bound_off_warp && !cm2 {
            flash_fold_plan(
                self.be.tuning(),
                self.be.max_shared_memory_bytes(),
                self.be.caps().compute_units,
                n,
                nh,
                nkv,
                kv_len,
            )
        } else {
            None
        };
        let n_splits = fold.map_or(unfolded_splits, |(_, splits)| splits);
        // Partial tiles (rows < 64, the small-m deep-kv tier) take BM=32 (or BM=16 for row_own at
        // n <= 16): less padded-row waste and less shared scratch. Full tiles (rows >= 64) keep
        // the device-based pick — BM=64 wins there when shared fits.
        let bm = match fold {
            Some((bm, _)) => bm,
            None if cm2 => 64,
            None => flash_bm(self.be.max_shared_memory_bytes(), n, force_bm32, row_own),
        };
        // Each workgroup covers `bm` query rows → mpad/bm×nh groups (mpad is 64-aligned → /16, /32
        // exact). Folded, a workgroup covers bm/g tokens of one KV head: ceil(rows/(bm/g))×nkv
        // groups, so the padding tokens do not dispatch.
        let tile_wg = match fold {
            Some((bm, _)) => (n as u32).div_ceil(bm / (nh / nkv) as u32) * nkv as u32,
            None => (mpad / bm) * nh as u32,
        };
        if n_splits == 1 && !warp && matches!(stage, FlashStage::Off) {
            let (fname, fspv): (&'static str, &[u32]) = if bm == 32 {
                ("attn_flash_bm32", crate::gemm::attn_flash_bm32_spv())
            } else {
                ("attn_flash", crate::gemm::attn_flash_spv())
            };
            let k = self.be.kernel_sg(fname, fspv, 4, 28, 32);
            let mut p = [0u8; 28];
            p[0..4].copy_from_slice(&mpad.to_ne_bytes());
            p[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
            p[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
            p[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
            p[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
            p[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
            p[24..28].copy_from_slice(&scale.to_ne_bytes());
            self.math(om::attn_flash(kv, kv));
            self.dispatch(
                k,
                &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(attn)],
                1,
                &p,
                tile_wg,
            );
            return;
        }
        // split-K partials
        debug_assert!(
            po.len_bytes() >= n_splits as usize * mpad as usize * nh * hd * 4
                && pm.len_bytes() >= n_splits as usize * mpad as usize * nh * 4
                && pl.len_bytes() >= n_splits as usize * mpad as usize * nh * 4,
            "attention_prefill_flash: partials scratch too small for {n_splits} splits \
             (po={} B, pm={} B, pl={} B)",
            po.len_bytes(),
            pm.len_bytes(),
            pl.len_bytes(),
        );
        let ksplit = (kv_len as u32).div_ceil(n_splits).div_ceil(64) * 64;
        // BDA is only wired for the Off (f16) split-K path — the Stage/Dequant experimental builds have
        // no `_bda` twin (a separate, mutually-exclusive flag family). So opt into BDA only when Off.
        let bda = kv_addr.is_some() && matches!(stage, FlashStage::Off);
        // hd=128 → register-blocked warp partial; else the 4-subgroup partial. Each picks its
        // bm-sized shared build (at most bm*972 B, FLASH_SHARED_PER_ROW) and covers tile_wg groups.
        // `attn_flash.sg_rows`: the bound f16 warp path takes the build whose subgroups each own
        // 16 rows, 64 rows a workgroup whatever the tile pick (bit-identical to either tile),
        // taking precedence over `attn_flash.row_own` and `attn_flash_warp` — except when
        // `attn_flash.gqa_fold` activates for a small-m GQA call, which takes the folded build.
        let sg_rows = fold.is_none()
            && !cm2
            && warp
            && !bda
            && matches!(stage, FlashStage::Off)
            && self.be.tuning().flash_sg_rows;
        let tile_wg = if sg_rows {
            (mpad / 64) * nh as u32
        } else {
            tile_wg
        };
        let (pname, pspv): (&'static str, &[u32]) = match stage {
            FlashStage::Off if fold.is_some() => {
                crate::gemm::attn_flash_own_fold_spv(fold.expect("checked").0)
            }
            FlashStage::Off if cm2 => ("attn_flash_cm2", crate::gemm::attn_flash_cm2_spv()),
            FlashStage::Off if sg_rows => ("attn_flash_sg", crate::gemm::attn_flash_sg_spv()),
            FlashStage::Stage => crate::gemm::attn_flash_partial_stage_spv(bm == 32),
            // Dequant on the warp-eligible geometry keeps the register-tiled warp path; otherwise
            // (hd!=128 impossible here, or `attn_flash.warp = false`) falls to the split-K partial
            // build.
            FlashStage::Dequant(dt) if warp => crate::gemm::attn_flash_warp_deq_spv(dt, bm == 32)
                .expect("attention_prefill_flash: no warp dequant-in-flash build for KV dtype"),
            FlashStage::Dequant(dt) => crate::gemm::attn_flash_partial_deq_spv(dt, bm == 32)
                .expect("attention_prefill_flash: no dequant-in-flash build for KV dtype"),
            FlashStage::Off => {
                if row_own {
                    crate::gemm::attn_flash_own_spv(bm)
                } else {
                    match (warp, bm, bda) {
                        (true, 32, true) => (
                            "attn_flash_warp_bm32_bda",
                            crate::gemm::attn_flash_warp_bm32_bda_spv(),
                        ),
                        (true, 32, false) => (
                            "attn_flash_warp_bm32",
                            crate::gemm::attn_flash_warp_bm32_spv(),
                        ),
                        (true, _, true) => (
                            "attn_flash_warp_bda",
                            crate::gemm::attn_flash_warp_bda_spv(),
                        ),
                        (true, _, false) => ("attn_flash_warp", crate::gemm::attn_flash_warp_spv()),
                        (false, 32, true) => (
                            "attn_flash_partial_bm32_bda",
                            crate::gemm::attn_flash_partial_bm32_bda_spv(),
                        ),
                        (false, 32, false) => (
                            "attn_flash_partial_bm32",
                            crate::gemm::attn_flash_partial_bm32_spv(),
                        ),
                        (false, _, true) => (
                            "attn_flash_partial_bda",
                            crate::gemm::attn_flash_partial_bda_spv(),
                        ),
                        (false, _, false) => {
                            ("attn_flash_partial", crate::gemm::attn_flash_partial_spv())
                        }
                    }
                }
            }
        };
        // BDA grows the push by four u32 (k_lo/k_hi/v_lo/v_hi) after the 8 base fields and the
        // scale; bound keeps those 9 words.
        let plen: usize = if bda { 52 } else { 36 };
        let (pname, pspv) = flash_kernel(self.be.tuning(), (pname, pspv));
        let kp = self.be.kernel_sg(pname, pspv, 6, plen as u32, 32);
        let mut pp = [0u8; 52];
        pp[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pp[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        pp[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        pp[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        pp[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        pp[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        pp[24..28].copy_from_slice(&n_splits.to_ne_bytes());
        pp[28..32].copy_from_slice(&ksplit.to_ne_bytes());
        pp[32..36].copy_from_slice(&scale.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr.filter(|_| bda) {
            pp[36..40].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            pp[40..44].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            pp[44..48].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            pp[48..52].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        self.math(om::attn_flash(kv, kv));
        self.dispatch3(
            kp,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(po),
                Self::vkb(pm),
                Self::vkb(pl),
            ],
            3,
            &pp[..plen],
            tile_wg,
            n_splits,
            1,
        );
        // combine → attn
        let kc2 = self.be.kernel_sg(
            "attn_flash_combine",
            crate::gemm::attn_flash_combine_spv(),
            4,
            16,
            32,
        );
        let mut pc2 = [0u8; 16];
        pc2[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pc2[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        pc2[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        pc2[12..16].copy_from_slice(&n_splits.to_ne_bytes());
        self.neutral();
        self.dispatch(
            kc2,
            &[Self::vkb(po), Self::vkb(pm), Self::vkb(pl), Self::vkb(attn)],
            1,
            &pc2,
            mpad * nh as u32,
        );
    }

    /// Non-coopmat shared-memory fma flash-attention prefill (`attn_nc_fa.comp`, adapter.rs
    /// `nc_fa_ok` — the Intel Arc tier): fused tile QK^T → online softmax → PV, one workgroup per
    /// (BM-row query tile, head), no subgroup ops, no pinned subgroup size, no scratch buffers.
    /// Handles causal + sliding-window masks, ring KV caches (position → row via the `cap` push
    /// constant, attn_partial's mapping), caller scale (0 → 1/√hd) and GQA. f16 KV only (the
    /// adapter dequants quantized KV to the f16 ring-layout scratch before rows>1 attention).
    /// `q`/`attn` rows need NOT be tile-padded: pad rows stage zeros / are never written. The
    /// P·V loop's shape is the backend's `attn_nc_fa.pv_unroll8`; `attn_nc_fa.gqa_heads` lets a
    /// workgroup take 2 or 4 heads of one kv group (narrowed by `gemm::attn_gqa_heads`),
    /// bit-identical to the one-head tiles, and `attn_nc_fa.rows = 64` doubles a GQA tile's rows
    /// where `gemm::attn_nc_fa_rows` allows it, bit-identical to 32 (for finite inputs).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_nc_fa(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos: usize,
        window: usize,
        scale: f32,
        cap: usize,
    ) {
        let gqa = crate::gemm::attn_gqa_heads(self.tuning().attn_nc_fa_gqa_heads, nh, nkv);
        let rows64 = crate::gemm::attn_nc_fa_rows(
            self.tuning().attn_nc_fa_rows,
            gqa,
            hd,
            self.be.max_shared_memory_bytes(),
        );
        let (name, spv, bm) =
            crate::gemm::attn_nc_fa_spv(hd, self.tuning().attn_nc_fa_pv_unroll8, gqa, rows64)
                .expect("attention_prefill_nc_fa: hd gated <= 512");
        let k = self.be.kernel(name, spv, 4, 36);
        let mut p = [0u8; 36];
        p[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        p[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        p[20..24].copy_from_slice(&(pos as u32).to_ne_bytes());
        p[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p[28..32].copy_from_slice(&scale.to_ne_bytes());
        p[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        // One workgroup per (query tile of bm / gqa rows, group of gqa heads; gqa divides nh),
        // reading only `gl_WorkGroupID`.
        let groups = (rows.div_ceil(bm / gqa) * (nh / gqa)) as u32;
        // QK^T and PV over at most `kv_len` keys, two FLOPs per multiply-add.
        if rows > 1 {
            self.work_next(
                crate::work::Family::FloatTile,
                4 * rows as u64 * kv_len as u64 * hd as u64 * nh as u64,
                crate::work::Split::Flat,
            );
        }
        self.math(om::ATTN_F32);
        self.dispatch(
            k,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(attn)],
            1,
            &p,
            groups,
        );
    }

    /// FlashAttention-2 register-O prefill (Br=128, per-thread register accumulator → no \[Br\]\[HD\]
    /// shared O; 2× the query tile of the shared-Os flash → fewer q-tiles). hd MUST be 128 and the
    /// caller MUST allocate q/attn/po to mpad128 = ceil(n/128)*128 rows. Split-K → partials → combine.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_flash_reg(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        po: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        // #74 slice 4 resurrection: Some((k_addr, v_addr)) → read KV by device address via the `_bda`
        // builds (kc/vc stay bound inert for the store→read hazard edge); None → bound, as before.
        kv_addr: Option<(u64, u64)>,
    ) {
        // Register-O shared = BR*FLASH_REG_SHARED_PER_ROW: BR=128 → 62976 B (needs 64 KB); BR=64 →
        // 31488 B (NVIDIA 48 KB / MoltenVK 32 KB). BR=128 where it fits, else BR=64, with no
        // check that BR=64 fits.
        let br = flash_reg_br(self.be.max_shared_memory_bytes());
        self.attention_prefill_flash_reg_br(
            q, kc, vc, attn, po, pm, pl, n, kv_len, nh, nkv, hd, pos_offset, kv_addr, br,
        );
    }

    /// [`Self::attention_prefill_flash_reg`] with the row tile `br` (128 or 64) given, so a test
    /// can run the BR=64 build on a device whose shared memory would pick 128.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_prefill_flash_reg_br(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        po: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        kv_addr: Option<(u64, u64)>,
        br: u32,
    ) {
        // mpad is 128-aligned → divisible by both BR tiles.
        let mpad = (n.div_ceil(128) * 128) as u32;
        let base_wg = (mpad / br) * nh as u32;
        // `attn_flash.splits`, else the `attn_flash.*` policy.
        let n_splits = self.be.tuning().flash.count(base_wg, kv_len as u32);
        let ksplit = (kv_len as u32).div_ceil(n_splits).div_ceil(64) * 64;
        let bda = kv_addr.is_some();
        let (rname, rspv): (&'static str, &[u32]) = match (br == 64, bda) {
            (true, true) => (
                "attn_flash_reg_br64_bda",
                crate::gemm::attn_flash_reg_br64_bda_spv(),
            ),
            (true, false) => (
                "attn_flash_reg_br64",
                crate::gemm::attn_flash_reg_br64_spv(),
            ),
            (false, true) => ("attn_flash_reg_bda", crate::gemm::attn_flash_reg_bda_spv()),
            (false, false) => ("attn_flash_reg", crate::gemm::attn_flash_reg_spv()),
        };
        let plen: usize = if bda { 48 } else { 32 };
        let kp = self.be.kernel_sg(rname, rspv, 6, plen as u32, 32);
        let mut pp = [0u8; 48];
        pp[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pp[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        pp[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        pp[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        pp[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        pp[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        pp[24..28].copy_from_slice(&n_splits.to_ne_bytes());
        pp[28..32].copy_from_slice(&ksplit.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            pp[32..36].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            pp[36..40].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            pp[40..44].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            pp[44..48].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        self.math(om::ATTN_FLASH);
        self.dispatch3(
            kp,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(po),
                Self::vkb(pm),
                Self::vkb(pl),
            ],
            3,
            &pp[..plen],
            base_wg,
            n_splits,
            1,
        );
        let kc2 = self.be.kernel_sg(
            "attn_flash_combine",
            crate::gemm::attn_flash_combine_spv(),
            4,
            16,
            32,
        );
        let mut pc2 = [0u8; 16];
        pc2[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pc2[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        pc2[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        pc2[12..16].copy_from_slice(&n_splits.to_ne_bytes());
        self.neutral();
        self.dispatch(
            kc2,
            &[Self::vkb(po), Self::vkb(pm), Self::vkb(pl), Self::vkb(attn)],
            1,
            &pc2,
            mpad * nh as u32,
        );
    }

    /// Cast-copy f32 `src[0..n]` → f16 `dst[off..off+n]`: activations into an f16 GEMM operand, an
    /// f32 KV cache into an f16 scratch, a cross-dtype copy.
    pub fn store_f16(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize, off: usize) {
        self.store_f16_cast(src, dst, n, off, 0, Rounds::F16)
    }

    /// [`Self::store_f16`] into the f16 KV cache, with a SOURCE element offset — the second half
    /// of a KV write that crosses an SWA ring cache's wrap boundary reads the source's tail
    /// (`src[src_off..]`).
    pub fn store_f16_off(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_off: usize,
    ) {
        let kv = om::kv_store(false, infr_core::DType::F16);
        self.store_f16_cast(src, dst, n, off, src_off, kv)
    }

    /// The f32 → f16 cast of [`Self::store_f16`] and [`Self::store_f16_off`], its dispatch marked
    /// as rounding `rounds`.
    pub(super) fn store_f16_cast(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_off: usize,
        rounds: Rounds,
    ) {
        let k = self
            .be
            .kernel("store_f16", crate::gemm::store_f16_spv(), 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_off as u32).to_ne_bytes());
        // [12..16] cap: dyn-only (ring row modulo), zero here.
        self.rounds(rounds);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// `-DKV_BDA` twin of [`Self::store_f16_off`]: writes the f16 cache at `dst_addr`. `dst` stays
    /// bound at slot 1 as the inert write descriptor keeping the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn store_f16_off_at(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        dst_addr: u64,
        n: usize,
        off: usize,
        src_off: usize,
    ) {
        let k = self
            .be
            .kernel("store_f16_bda", crate::gemm::store_f16_bda_spv(), 2, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_off as u32).to_ne_bytes());
        // [12..16] cap: dyn-only, zero here.
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(false, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// `-DKV_BDA` twin of [`Self::store_f16_dyn`]: writes the f16 cache at `dst_addr` (row from
    /// `params`). `dst` stays bound at slot 2 (inert) for the store→read barrier.
    pub fn store_f16_dyn_at(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        dst_addr: u64,
        n: usize,
        cap_rows: usize,
    ) {
        let k = self.be.kernel(
            "store_f16_dyn_bda",
            crate::gemm::store_f16_dyn_bda_spv(),
            3,
            24,
        );
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(false, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(params), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Quantize `src[src_off..src_off+n]` → the Vulkan planar Q8_0 KV cache at element offset
    /// `off`. `cap` = total cache elements (the scales region begins at byte `cap`). `src_f16`
    /// selects the f16-source variant (the un-fused roped K staging); f32 otherwise (the V
    /// projection). `n`/`off`/`src_off` are block-aligned (KV row width is a multiple of 32);
    /// `src_off` > 0 only for the second half of a write crossing an SWA ring cache's wrap.
    #[allow(clippy::too_many_arguments)]
    pub fn store_q8(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        cap: usize,
        src_f16: bool,
        src_off: usize,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the planar-Q8 KV cache) is written by device address; it
        // stays bound at slot 1 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst
            .device_addr()
            .expect("store_q8: KV cache dst must have a device address (BufferUsage::KvCache)");
        let (name, spv) = if src_f16 {
            ("store_q8_f16", crate::gemm::store_q8_f16_spv())
        } else {
            ("store_q8", crate::gemm::store_q8_spv())
        };
        // Pinned like `quant_q8`: the block scale is one `subgroupMax` over the 32-lane workgroup.
        let k = self.be.kernel_sg(name, spv, 2, 24, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(src_off as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        // One workgroup (32 lanes) per 32-element block.
        self.rounds(om::kv_store(src_f16, infr_core::DType::Q8_0));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32) / 32,
        );
    }

    /// Record-once decode variant of [`Recorder::store_q8`]: the write offset is `p_pos*n` (one KV
    /// row at the token's position), `p_pos` read from the `params` SSBO so the buffer replays.
    pub fn store_q8_dyn(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        cap: usize,
        src_f16: bool,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the planar-Q8 KV cache) is written by device address; it
        // stays bound at slot 2 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst
            .device_addr()
            .expect("store_q8_dyn: KV cache dst must have a device address (BufferUsage::KvCache)");
        let (name, spv) = if src_f16 {
            ("store_q8_f16_dyn", crate::gemm::store_q8_f16_dyn_spv())
        } else {
            ("store_q8_dyn", crate::gemm::store_q8_dyn_spv())
        };
        let k = self.be.kernel_sg(name, spv, 3, 24, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        // [4..8] off: unused (from params). [12..16] src_off: always 0 here (a single decode row
        // never crosses the ring wrap). The kernel derives the ring row capacity from cap/n.
        push[8..12].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, infr_core::DType::Q8_0));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(params), Self::vkb(dst)],
            1,
            &push,
            (n as u32) / 32,
        );
    }

    /// Expand `n` elements of the planar Q8_0 cache → an f16 buffer (dequant the KV prefix so the
    /// f16 flash / non-FA prefill kernels can read it; the persistent cache stays Q8). `cap` = total
    /// cache elements (the planar scales region base).
    pub fn dequant_q8_f16(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize, cap: usize) {
        // #74 (slice 5): BDA-only. `src` (the planar-Q8 KV cache) is read by device address; it stays
        // bound at slot 0 as an inert descriptor so Recorder::sync keeps the store→dequant-read barrier.
        let src_addr = src.device_addr().expect(
            "dequant_q8_f16: KV cache src must have a device address (BufferUsage::KvCache)",
        );
        let k = self
            .be
            .kernel("dequant_q8_f16", crate::gemm::dequant_q8_f16_spv(), 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((src_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::KvDequantF16);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Quantize `src[0..n]` → the standard GGUF-block KV cache of `dt` at element offset `off` (one
    /// thread per 32-block). `src_f16` = f16 source (roped K); f32 otherwise (V).
    pub fn quant_kv(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_f16: bool,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the GGUF-block KV cache) is written by device address; it
        // stays bound at slot 1 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst
            .device_addr()
            .expect("quant_kv: KV cache dst must have a device address (BufferUsage::KvCache)");
        let (name, spv) = crate::gemm::quant_kv_kernel(dt, src_f16);
        let k = self.be.kernel(name, spv, 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, dt));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            ((n / 32) as u32).div_ceil(64),
        );
    }

    /// Quantize `src[0..n]` → a TurboQuant KV cache of `dt` at element offset `off` (one thread per
    /// 128-block: L2-norm + WHT + centroid). `src_f16` = f16 K source; f32 V otherwise.
    pub fn quant_turbo(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_f16: bool,
    ) {
        let (name, spv) = crate::gemm::quant_turbo_kernel(dt, src_f16);
        let k = self.be.kernel(name, spv, 2, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, dt));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            ((n / 128) as u32).div_ceil(64),
        );
    }

    /// Expand `n` elements of a TurboQuant KV cache of `dt` → an f16 buffer (unpack + inverse WHT).
    /// One thread per 128-block.
    pub fn dequant_turbo_f16(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
    ) {
        let (name, spv) = crate::gemm::dequant_turbo_kernel(dt);
        let k = self.be.kernel(name, spv, 2, 4);
        let mut push = [0u8; 4];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        self.rounds(Rounds::KvDequantF16);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            ((n / 128) as u32).div_ceil(64),
        );
    }

    /// Cast-store `src[0..n]` → a DENSE KV cache of `dst_dt` (F32/Bf16) at element offset `off`.
    /// `src_f16` = f16 source (roped K); f32 otherwise (V). One thread per element.
    pub fn store_kv_dense(
        &self,
        dst_dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_f16: bool,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the dense KV cache) is written by device address; it stays
        // bound at slot 1 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst.device_addr().expect(
            "store_kv_dense: KV cache dst must have a device address (BufferUsage::KvCache)",
        );
        let (name, spv) = crate::gemm::store_kv_dense_kernel(dst_dt, src_f16);
        let k = self.be.kernel(name, spv, 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, dst_dt));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Expand `n` elements of a standard-GGUF-block KV cache of `dt` → an f16 buffer (reuses the
    /// native_decode `dq()`), so the f16 attention can read a quantized KV prefix. One thread/element.
    pub fn dequant_kv_f16(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
    ) {
        // #74 (slice 5): BDA-only. `src` (the GGUF-block KV cache) is read by device address; it stays
        // bound at slot 0 as an inert descriptor so Recorder::sync keeps the store→dequant-read barrier.
        let src_addr = src.device_addr().expect(
            "dequant_kv_f16: KV cache src must have a device address (BufferUsage::KvCache)",
        );
        let (name, spv) = crate::gemm::dequant_kv_kernel(dt);
        let k = self.be.kernel(name, spv, 2, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(src_addr as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&((src_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::KvDequantF16);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Flash-decoding attention (q_len==1): split the KV range into `n_chunks` chunks of `chunk`,
    /// compute per-chunk softmax partials in parallel (`pm`/`pl`/`pacc`), then combine into `o`.
    /// Parallelizes attention across `nh*n_chunks` workgroups so it stays fast at long context.
    /// Bound-SSBO K/V reads (bindings 1/2). See [`Self::attn_kv_split_at`] for the #74-slice-2
    /// pointer-read twin.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        rows: usize,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        canvas_lo: Option<usize>,
        k_q8: bool,
        v_q8: bool,
        cap: usize,
        batched: bool,
    ) {
        self.attn_kv_split_impl(
            q, kc, vc, o, pm, pl, pacc, rows, pos, kv_len, nh, nkv, hd, chunk, n_chunks, scale,
            window, canvas_lo, k_q8, v_q8, cap, batched, None, None,
        );
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split`] (#74 slice 2): the flash-decoding partial pass
    /// reads the K/V cache by 64-bit device address (`k_addr`/`v_addr`, kv_addr.glsl) instead of the
    /// bound SSBOs at slots 1/2. Bit-identical to the bound build (proven by kv_addr_parity.rs). `kc`/
    /// `vc` stay BOUND at 1/2 as INERT descriptors the `-DKV_BDA` shader never reads — solely so
    /// `Recorder::sync`'s hazard tracker still orders this read after the KV store's write (a BDA read
    /// is invisible to the descriptor tracker). The combine pass (pass 2) reads no KV and is unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        rows: usize,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        canvas_lo: Option<usize>,
        k_q8: bool,
        v_q8: bool,
        cap: usize,
        batched: bool,
        // Lever 1: `Some(dt)` routes pass 1 through the mainline-INLINE `attn_partial` build for the
        // low-bit block quant `dt` (K and V share the dtype) — the cache is read/dequanted in-kernel,
        // no dequant→f16 prepass. Requires the BDA base (this `_at` method); `None` keeps f16/Q8.
        kv_ml: Option<infr_core::DType>,
    ) {
        self.attn_kv_split_impl(
            q,
            kc,
            vc,
            o,
            pm,
            pl,
            pacc,
            rows,
            pos,
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            canvas_lo,
            k_q8,
            v_q8,
            cap,
            batched,
            Some((k_addr, v_addr)),
            kv_ml,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_kv_split_impl(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        // Small-m generalization: `rows` query rows at absolute positions pos..pos+rows-1 (decode
        // = 1 row at kv_len-1). Row r's causal end is pos+r+1; workgroup y picks the row; the
        // partial scratch and `o` are [rows*nh, ...] row-major — the combine treats (rows*nh) as
        // its head count unchanged, and o IS the [rows, nh, hd] dst.
        rows: usize,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        // DiffusionGemma canvas denoise (docs/models/diffusion-gemma.md, `AttnMask::Canvas`): every row
        // attends the SAME fixed bidirectional `[lo, kv_len)`, overriding BOTH the per-row causal
        // end (`qpos1 = pos+row+1` → `kv_len`) and the sliding-window `lo` formula. Rides the
        // shader's otherwise-dead `rows` push-constant slot (see `attn_partial.comp`: the
        // dispatch grid already encodes the row via `gl_WorkGroupID.y`, so the field was never
        // read) as `lo+1` (0 = disabled) — no push-constant layout change, no effect on any
        // existing (non-canvas) caller.
        canvas_lo: Option<usize>,
        // Per-side planar Q8_0 KV read (K and V independent). Planar `cap` = total cache elements
        // (the scales-region base), unused when both are f16.
        k_q8: bool,
        v_q8: bool,
        cap: usize,
        // Rows-batched pass 1 (attn_partial_mrows_c256, K/V once per 4-row group): the caller
        // gates on rows/kv_len/hd (see the adapter's `batched_attn`) and MUST pass chunk <= 256.
        // Mutually exclusive with `canvas_lo` (the adapter's `batched_attn` gate excludes Canvas).
        batched: bool,
        // #74 slice 2: Some((k_addr, v_addr)) routes pass 1's K/V reads through the `-DKV_BDA`
        // attn_partial twins (kv_addr.glsl device-address reads); None keeps the bound-SSBO bindings.
        // kc/vc stay bound at slots 1/2 either way for the store→read hazard edge.
        kv_addr: Option<(u64, u64)>,
        // Lever 1: `Some(dt)` → mainline-INLINE decode build (reads the compact block quant directly,
        // no dequant→f16 prepass). Only ever set with `kv_addr` Some (inline decode needs the BDA
        // base) and with `k_q8`/`v_q8`/`batched` false (mainline is a distinct read path).
        kv_ml: Option<infr_core::DType>,
    ) {
        let bda = kv_addr.is_some();
        let group = nh / nkv;
        let rows_x = self.be.tuning().attn_split_rows_x
            && rows > 1
            && !batched
            && kv_ml.is_none()
            && !k_q8
            && !v_q8
            && rows.saturating_mul(group) <= u16::MAX as usize
            && n_chunks <= u16::MAX as usize
            && nkv <= u16::MAX as usize;
        // pass 1: per-chunk partials (subgroup-reduction QK; needs requiredSubgroupSize=32). Each
        // f16 variant has a `_bda` twin selected when `kv_addr` is Some (device-address K/V reads)
        // and a `-DROWS_X` (`_rx`) twin when `attn_split.rows_x` is enabled on a static rows > 1
        // dispatch (grid `(rows * group, n_chunks, nkv)`).
        let (p1name, p1spv) = if let Some(dt) = kv_ml {
            // Lever 1: mainline low-bit KV decode reads the cache INLINE (per-format FMT build).
            debug_assert!(bda && !k_q8 && !v_q8 && !batched);
            crate::gemm::attn_partial_ml_kernel(dt, crate::gemm::attn_hd_spec_disabled(self.vk()))
        } else {
            match (k_q8, v_q8) {
                (false, false) if crate::gemm::attn_hd_spec_disabled(self.vk()) => {
                    match (bda, rows_x) {
                        (true, true) => (
                            "attn_partial_nohd_bda_rx",
                            crate::gemm::attn_partial_nohd_bda_rx_spv(),
                        ),
                        (true, false) => (
                            "attn_partial_nohd_bda",
                            crate::gemm::attn_partial_nohd_bda_spv(),
                        ),
                        (false, true) => (
                            "attn_partial_nohd_rx",
                            crate::gemm::attn_partial_nohd_rx_spv(),
                        ),
                        (false, false) => {
                            ("attn_partial_nohd", crate::gemm::attn_partial_nohd_spv())
                        }
                    }
                }
                (false, false) if bda && rows_x => (
                    "attn_partial_bda_rx",
                    crate::gemm::attn_partial_bda_rx_spv(),
                ),
                (false, false) if bda => ("attn_partial_bda", crate::gemm::attn_partial_bda_spv()),
                (false, false) if rows_x => ("attn_partial_rx", crate::gemm::attn_partial_rx_spv()),
                (false, false) => ("attn_partial", crate::gemm::attn_partial_spv()),
                (true, false) if bda => (
                    "attn_partial_kq8_bda",
                    crate::gemm::attn_partial_kq8_bda_spv(),
                ),
                (true, false) => ("attn_partial_kq8", crate::gemm::attn_partial_kq8_spv()),
                (false, true) if bda => (
                    "attn_partial_vq8_bda",
                    crate::gemm::attn_partial_vq8_bda_spv(),
                ),
                (false, true) => ("attn_partial_vq8", crate::gemm::attn_partial_vq8_spv()),
                (true, true) if bda => (
                    "attn_partial_q8_bda",
                    crate::gemm::attn_partial_q8_bda_spv(),
                ),
                (true, true) => ("attn_partial_q8", crate::gemm::attn_partial_q8_spv()),
            }
        };
        // Rows-BATCHED pass 1 (`attn_mrows.mode`, see the adapter's `batched_attn_ok`): one
        // workgroup per (head, chunk) — or per `attn_mrows.gqa_heads` heads of one kv head and
        // chunk — streams K/V ONCE for a 4-row group — one subgroupAdd(vec4) per key (per head),
        // scores staged in LDS. The occupancy sweep on a 7900 XTX (pp4@d16384) was
        // monotone in LDS — 22KB (RB=8) 188 t/s, 11KB (RB=4) 325, 7KB (RB=4 + c256) 456, vs the
        // per-row grid's 548 — but even at 7KB the design beats per-row only in a NARROW band:
        // rows >= ~12 AND deep kv (pp16@d16384 832 -> 925, pp32 963 -> 1123; pp4-8 lose or wash,
        // pp16@d4096 loses). On RDNA3 the per-row grid's rows-x extra workgroups fill the DRAM
        // queue better than the batched form's rows-/ bandwidth saving, so the spec-verify band
        // (m <= 8) keeps per-row. If the m >= 12-at-depth band ever matters, route here on
        // (rows, kv_len) — or better, build the LDS-staged K-TILE kernel (per-thread full dots,
        // no cross-lane reductions), which is how llama.cpp wins that cell (1056 t/s).
        // The batched kernel is built `attn_partial_mrows_c256` (-DSC_MAX=256u): its `sc[NS*SC]`
        // score slab holds only SC=256 keys per (head, row) slot, so a chunk > 256 would overrun
        // `sc` (nothing clamps the `sc[k*SC + (j-j0)]` write index in-shader). Pin chunk <= 256 =
        // SC_MAX here.
        debug_assert!(!batched || (chunk <= 256 && hd <= 128 && !k_q8 && !v_q8 && rows >= 2));
        // The lanes of the subgroup the batched kernel is pinned to (`attn_mrows.subgroup`, already
        // 32 where the device cannot pin 16); decode and the per-row grid keep `ATTN_DECODE_DSW`.
        let mrows_sg = self.tuning().attn_mrows_subgroup;
        // Query heads of one kv head a rows-batched workgroup takes (`attn_mrows.gqa_heads`): the
        // `-DGQA_G` builds, whose grid has nh/mrows_gqa workgroups per chunk.
        let mrows_gqa = if batched {
            crate::gemm::attn_mrows_gqa_heads(
                self.tuning().attn_mrows_gqa_heads,
                nh,
                nkv,
                self.be.max_shared_memory_bytes(),
                mrows_sg,
            )
        } else {
            1
        };
        let (p1name, p1spv) = if batched {
            crate::gemm::attn_mrows_kernel(mrows_gqa, bda, mrows_sg)
                .expect("attn_mrows_gqa_heads returns a built count")
        } else {
            (p1name, p1spv)
        };
        // B7 slice 3a — DECODE-ONLY pass 1 (`attn_decode.comp`). Same chunk policy, same pm/pl/pacc
        // layout, same 60-byte BDA push, same 6 bindings, so this is a kernel swap; pass 2 below is
        // untouched. The grid is attn_partial's unless a `-DGQA_G` build takes several heads per
        // workgroup (`gqa` below), which divides its head count. It is `attn_partial_bda`'s hd=128
        // f16 inner loop with every other arm deleted, which is worth 120 → 96 VGPRs and 4.75 →
        // 2.75 KB LDS (occupancy 12 → 16 waves/SIMD). The reduction is the same plain
        // `subgroupAdd`, so the output is BIT-identical — `tests/attn_decode_parity.rs` asserts
        // that on raw bits.
        //
        // Every condition below is an arm no member of the specialized family has. Two axes ARE
        // covered (slice 3b): the head dim, via the `hd` argument to `attn_decode_kernel` (128 /
        // 256 / 512 have their own builds, anything else falls back), and sliding-window, via the
        // `-DSWA -DRING` builds.
        //
        // The ring-cache condition is the subtle one: `attn_partial` maps position j to cache row
        // `j % (cap/(nkv*hd))` whenever `cap` is nonzero, and the NON-`SWA` builds assume the
        // identity. `window == 0` already implies a full-context (non-ring) cache — only
        // sliding-window layers are allocated as rings (`seam::mod`'s `window + ubatch` sizing) —
        // but the row bound is checked rather than inferred, since a wrong answer here is silent
        // garbage rather than a crash. `window > 0` needs no such check: those builds carry the
        // modulo, which is the identity when the cache happens to be full-context.
        let ring_safe = window > 0 || cap == 0 || pos < cap / (nkv * hd);
        let decode_only = !batched
            && self.be.tuning().attn_decode_enabled
            && bda
            && kv_ml.is_none()
            && !k_q8
            && !v_q8
            && rows == 1
            && canvas_lo.is_none()
            && chunk <= crate::attn_chunk::ATTN_DECODE_MAX_CHUNK
            && ring_safe
            // INFR_NO_ATTN_HD=1 exists to A/B the hd 256/512 specialization against the general
            // runtime-hd4 loops; the family's hd256/hd512 builds ARE that specialization, so honor
            // the knob by falling back to `attn_partial_nohd_bda` for those dims. hd == 128 is
            // unaffected by NO_HD_SPEC either way.
            && (hd == 128 || !crate::gemm::attn_hd_spec_disabled(self.vk()));
        // Query heads per workgroup: the `-DGQA_G` builds take several heads of one kv head, so
        // the grid below has nh/gqa workgroups per chunk.
        let gqa = if decode_only {
            let schedule = &self.tuning().attn_decode_gqa_heads;
            let size =
                crate::gemm::decode_kv_bytes(kv_len, nkv, hd, if k_q8 || v_q8 { 1 } else { 2 });
            // A fixed value needs no figure; reading it here is what can run the cache sweep, so
            // `execute` settles it before recording (plan 26's quiet point).
            let llc = if schedule.is_fixed() {
                0
            } else {
                self.be.llc().bytes.unwrap_or(0)
            };
            crate::gemm::attn_decode_gqa_heads(schedule, nh, nkv, hd, window, size, llc)
        } else {
            1
        };
        let fast = if decode_only {
            crate::gemm::attn_decode_kernel(hd, window > 0, false, gqa)
        } else {
            None
        };
        let gqa = if fast.is_some() { gqa } else { mrows_gqa };
        let (p1name, p1spv) = fast.unwrap_or((p1name, p1spv));
        // The -DKV_BDA push grows by k_lo/k_hi/v_lo/v_hi (uvec2 splits) → 60 bytes; the bound push is
        // the base 44. n_buf stays 6 (q, kc, vc, pm, pl, pacc): kc/vc are inert-but-bound under BDA.
        let plen: usize = if bda { 60 } else { 44 };
        let p1_sg = if batched {
            mrows_sg
        } else {
            crate::gemm::ATTN_DECODE_DSW
        };
        let k1 = self.be.kernel_sg(p1name, p1spv, 6, plen as u32, p1_sg);
        let mut p1 = [0u8; 60];
        p1[0..4].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        p1[36..40].copy_from_slice(&(pos as u32).to_ne_bytes());
        // `rows` is dead in `attn_partial.comp` (this slot carries `canvas_lo+1`, 0 = disabled,
        // instead — see `canvas_lo`'s doc above) but `attn_partial_mrows.comp` (the `batched`
        // kernel) genuinely reads it (`rb = min(RB, pc.rows - row0)`, the short-last-row-group
        // clamp) — canvas is never batched (the adapter's `batched_attn` gate excludes Canvas),
        // so keep sending the real row count there.
        debug_assert!(!batched || canvas_lo.is_none());
        let rows_field = if batched {
            rows as u32
        } else {
            canvas_lo.map(|lo| lo as u32 + 1).unwrap_or(0)
        };
        p1[40..44].copy_from_slice(&rows_field.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        // Row-major grid (`attn_split.rows_x`): `(rows * group, n_chunks, nkv)`.
        // Default grid: batched `y = 4-row group`; per-row `y = row`.
        let (gx, gy, gz) = if rows_x {
            ((rows * group) as u32, n_chunks as u32, nkv as u32)
        } else {
            (
                (nh / gqa * n_chunks) as u32,
                (if batched { rows.div_ceil(4) } else { rows }) as u32,
                1,
            )
        };
        self.math(om::attn_f32(om::kv_inline(kv_ml), om::kv_inline(kv_ml)));
        self.dispatch3(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1[..plen],
            gx,
            gy,
            gz,
        );
        // pass 2: combine — split each (row, head)'s hd outputs across `ntile` workgroups for
        // occupancy. The combine is row-agnostic: rows*nh independent [n_chunks] partial sets.
        let k2 = self
            .be
            .kernel("attn_combine", crate::gemm::attn_combine_spv(), 4, 16);
        let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0, else 1, so hd%ntile==0
        // always holds — this pins that invariant at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&((rows * nh) as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            (rows * nh) as u32 * ntile,
        );
    }

    /// PROBE (B7 slice 1) — LDS-staged **K-tile** flash-decoding pass 1 + the stock `attn_combine`.
    ///
    /// Measurement-only alternative to [`Self::attn_kv_split_at`]'s pass 1: `attn_ktile.comp`
    /// stages a tile of K in shared memory with coalesced global reads and gives each THREAD a
    /// whole 128-dim dot, so `attn_partial`'s per-key cross-lane `subgroupAdd` — 59% of decode GPU
    /// time at d32768 — disappears. It writes `pm`/`pl`/`pacc` in exactly `attn_partial`'s layout,
    /// so pass 2 is the same `attn_combine` dispatch byte for byte.
    ///
    /// **Nothing in production calls this**, and nothing should until the probe shows a win: the
    /// only caller is `tests/attn_ktile_probe.rs`. `cfg` picks the tile configuration (0 = 64-key
    /// tile, 1 = 64-key unpadded LDS rows [bank-conflict A/B], 2 = 128-key tile, 3 = 64-key tile
    /// staging half the head dim per pass).
    ///
    /// Specialization asserted below (the kernel handles nothing else — `attn_kv_split_at`
    /// remains the general path): `hd == 128`, `rows == 1`, f16 K/V by device address, causal,
    /// `window == 0`, no canvas, no Q8, no ring cache, `chunk <= 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_ktile_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        cfg: u32,
    ) {
        assert_eq!(hd, 128, "attn_ktile probe is hd=128 only");
        assert!(chunk <= 512, "attn_ktile probe: sc[] holds 512 keys");
        assert!(nh.is_multiple_of(nkv), "attn_ktile probe: nh % nkv != 0");
        let (p1name, p1spv) = match cfg {
            0 => ("attn_ktile_w64", crate::gemm::attn_ktile_w64_spv()),
            1 => (
                "attn_ktile_w64_nopad",
                crate::gemm::attn_ktile_w64_nopad_spv(),
            ),
            2 => ("attn_ktile_w128", crate::gemm::attn_ktile_w128_spv()),
            3 => (
                "attn_ktile_w64_dw32",
                crate::gemm::attn_ktile_w64_dw32_spv(),
            ),
            _ => panic!("attn_ktile probe: unknown cfg {cfg}"),
        };
        // Same 60-byte `-DKV_BDA` push block attn_partial uses, packed identically (the shader
        // reuses that layout verbatim); `window`/`cap`/`rows` stay 0 — the probe's specialization.
        let k1 = self.be.kernel_sg(p1name, p1spv, 6, 60, 32);
        let mut p1 = [0u8; 60];
        p1[0..4].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[36..40].copy_from_slice(&(pos as u32).to_ne_bytes());
        p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
        p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
        p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
        p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch3(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1,
            (nh * n_chunks) as u32,
            1,
            1,
        );
        // pass 2: the STOCK combine, unchanged (rows == 1).
        let k2 = self
            .be
            .kernel("attn_combine", crate::gemm::attn_combine_spv(), 4, 16);
        let ntile = 4u32;
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            nh as u32 * ntile,
        );
    }

    /// PROBE (B7 slice 2) — `attn_partial`'s hd==128 QK loop at a PARAMETERIZED reduction width,
    /// plus the stock `attn_combine`.
    ///
    /// The shipped pass 1 gives all 32 lanes of a wave one key and reduces its 128-dim dot with a
    /// full `subgroupAdd` (reduction width 32, one key in flight per wave); the declined k-tile
    /// probe was width 1. `attn_partial_dsplit.comp` makes the width a build-time constant, so
    /// `width` lanes cooperate on one key (`subgroupClusteredAdd(., width)`) and `32/width` keys
    /// are in flight. Grid, chunk policy and the pm/pl/pacc layout are `attn_partial`'s exactly —
    /// pass 2 is the same `attn_combine` dispatch — so this A/Bs directly against
    /// [`Self::attn_kv_split_at`]. `wg` picks the workgroup size (64 = shipped 2 waves,
    /// 128 = llama.cpp's 4).
    ///
    /// **Nothing in production calls this**, and nothing should until the probe shows a win: the
    /// only caller is `tests/attn_dsplit_probe.rs`.
    ///
    /// Specialization asserted below (identical to the k-tile probe's): `hd == 128`, `rows == 1`,
    /// f16 K/V by device address, causal, `window == 0`, no canvas, no Q8, no ring cache,
    /// `chunk <= 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dsplit_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        width: u32,
        wg: u32,
    ) {
        assert_eq!(hd, 128, "attn_dsplit probe is hd=128 only");
        assert!(chunk <= 512, "attn_dsplit probe: sc[] holds 512 keys");
        assert!(nh.is_multiple_of(nkv), "attn_dsplit probe: nh % nkv != 0");
        let (p1name, p1spv) = match (width, wg) {
            (1, 64) => ("attn_dsplit_w1", crate::gemm::attn_dsplit_w1_spv()),
            (2, 64) => ("attn_dsplit_w2", crate::gemm::attn_dsplit_w2_spv()),
            (4, 64) => ("attn_dsplit_w4", crate::gemm::attn_dsplit_w4_spv()),
            (8, 64) => ("attn_dsplit_w8", crate::gemm::attn_dsplit_w8_spv()),
            (16, 64) => ("attn_dsplit_w16", crate::gemm::attn_dsplit_w16_spv()),
            (32, 64) => ("attn_dsplit_w32", crate::gemm::attn_dsplit_w32_spv()),
            (1, 128) => (
                "attn_dsplit_w1_wg128",
                crate::gemm::attn_dsplit_w1_wg128_spv(),
            ),
            (2, 128) => (
                "attn_dsplit_w2_wg128",
                crate::gemm::attn_dsplit_w2_wg128_spv(),
            ),
            (4, 128) => (
                "attn_dsplit_w4_wg128",
                crate::gemm::attn_dsplit_w4_wg128_spv(),
            ),
            (8, 128) => (
                "attn_dsplit_w8_wg128",
                crate::gemm::attn_dsplit_w8_wg128_spv(),
            ),
            (16, 128) => (
                "attn_dsplit_w16_wg128",
                crate::gemm::attn_dsplit_w16_wg128_spv(),
            ),
            (32, 128) => (
                "attn_dsplit_w32_wg128",
                crate::gemm::attn_dsplit_w32_wg128_spv(),
            ),
            _ => panic!("attn_dsplit probe: unknown (width {width}, wg {wg})"),
        };
        // Same 60-byte `-DKV_BDA` push block attn_partial uses, packed identically (the shader
        // reuses that layout verbatim); `window`/`cap`/`rows` stay 0 — the probe's specialization.
        let k1 = self.be.kernel_sg(p1name, p1spv, 6, 60, 32);
        let mut p1 = [0u8; 60];
        p1[0..4].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[36..40].copy_from_slice(&(pos as u32).to_ne_bytes());
        p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
        p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
        p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
        p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch3(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1,
            (nh * n_chunks) as u32,
            1,
            1,
        );
        // pass 2: the STOCK combine, unchanged (rows == 1).
        let k2 = self
            .be
            .kernel("attn_combine", crate::gemm::attn_combine_spv(), 4, 16);
        let ntile = 4u32;
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            nh as u32 * ntile,
        );
    }

    /// Cast-copy f32 `src[0..n]` → f16 `dst[row*n..]` (one KV row at position pos from `params`;
    /// `cap_rows` = the cache's row capacity, so an SWA ring cache writes row `pos % cap_rows` —
    /// identity on a full-context cache).
    pub fn store_f16_dyn(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        cap_rows: usize,
    ) {
        let k = self
            .be
            .kernel("store_f16_dyn", crate::gemm::store_f16_dyn_spv(), 3, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        // [4..8] off: unused (computed as (pos % cap)*n from params). [8..12] src_off: 0.
        push[12..16].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        self.rounds(om::kv_store(false, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(params), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Causal GQA over the KV cache (q_len==1), pos_offset from `params`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_dyn(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        params: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        window: usize,
        // Q8_0 KV cache (K==V==q8): planar dequant-on-read variant. `false` = f16 cache.
        q8: bool,
        // Planar Q8 scales region base = total cache elements (`cap`). Unused when `q8` is false.
        cap: usize,
    ) {
        let (name, spv) = if q8 {
            ("attn_kv_dyn_q8", crate::gemm::attn_kv_dyn_q8_spv())
        } else {
            ("attn_kv_dyn", crate::gemm::attn_kv_dyn_spv())
        };
        let kern = self.be.kernel(name, spv, 5, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        // [4..8] kv_len: unused
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        // [20..24] pos_offset: unused (from params)
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(params),
                Self::vkb(o),
            ],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_dyn`] (#74 slice 1): record-once decode attention that
    /// reads the K/V cache by 64-bit device address (`k_addr`/`v_addr`). The KV cache buffers are
    /// persistent across the replay, so their addresses are stable — baked into the recorded push
    /// constants, replay-safe. `kc`/`vc` stay bound at slots 1/2 as inert descriptors purely for the
    /// hazard edge (see [`Self::attn_kv_at`]). Push grows by k_lo/k_hi/v_lo/v_hi.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_dyn_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        params: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        let (name, spv) = if q8 {
            ("attn_kv_dyn_q8_bda", crate::gemm::attn_kv_dyn_q8_bda_spv())
        } else {
            ("attn_kv_dyn_bda", crate::gemm::attn_kv_dyn_bda_spv())
        };
        let kern = self.be.kernel(name, spv, 5, 52);
        let mut push = [0u8; 52];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        // [4..8] kv_len: unused (from params)
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        // [20..24] pos_offset: unused (from params)
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(k_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
        push[44..48].copy_from_slice(&(v_addr as u32).to_ne_bytes());
        push[48..52].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(params),
                Self::vkb(o),
            ],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// Split-K decode attention, kv_len from `params`. `chunk`/`n_chunks` stay push constants (they
    /// define the dispatch structure; the caller re-records when they change).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dyn(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
    ) {
        self.attn_kv_split_dyn_inner(
            q, kc, vc, o, pm, pl, pacc, params, nh, nkv, hd, chunk, n_chunks, scale, window, None,
        )
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split_dyn`] (#74 slice 2): the plain record-once
    /// split-K partial pass reading K/V by 64-bit device address. Bit-identical to the bound build;
    /// `kc`/`vc` stay bound at slots 1/2 as inert descriptors for the store→read hazard edge.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dyn_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
    ) {
        self.attn_kv_split_dyn_inner(
            q,
            kc,
            vc,
            o,
            pm,
            pl,
            pacc,
            params,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            Some((k_addr, v_addr)),
        )
    }

    /// Record the split-K replay prologue ONCE per execute: derives the live chunk count from the
    /// params SSBO's kv_len and writes `args = [wg_per_chunk·live, 1, 1, live]` — the indirect
    /// dispatch args and combine loop bound that every subsequent
    /// [`Self::attn_kv_split_dynac`] in the same execute shares (kv_len is the same for every
    /// layer of a token). `wg_per_chunk` is the pass-1 workgroups per chunk: the query heads
    /// divided by [`Self::attn_split_replay_gqa_heads`] for those passes.
    pub fn attn_live_prologue(
        &self,
        params: &dyn Buffer,
        args: &dyn Buffer,
        wg_per_chunk: usize,
        chunk: usize,
        window: usize,
    ) {
        let kl = self
            .be
            .kernel("attn_live", crate::gemm::attn_live_spv(), 2, 12);
        let mut p0 = [0u8; 12];
        p0[0..4].copy_from_slice(&(wg_per_chunk as u32).to_ne_bytes());
        p0[4..8].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p0[8..12].copy_from_slice(&(window as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(kl, &[Self::vkb(params), Self::vkb(args)], 1, &p0, 1);
    }

    /// SELF-CHUNKING variant for record-once REPLAY over a growing kv_len. A one-thread prologue
    /// (`attn_live`) derives the adaptive chunk (~32 chunks/head, 64..512, floored by the baked
    /// minimum `chunk`) from the LIVE kv_len and writes the partial pass's INDIRECT dispatch args
    /// (`args`, ≥16 bytes: \[gx,gy,gz,live\]) — so one recorded plan launches exactly one
    /// workgroup per live chunk and per pass-1 head group at every depth (no dead workgroups
    /// shallow, no re-record deep). The combine
    /// loops the prologue's live count. `n_chunks` is only the pm/pl/pacc scratch STRIDE/capacity
    /// (cap.div_ceil(chunk), ≤1024).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dynac(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        self.attn_kv_split_dynac_impl(
            q, kc, vc, o, pm, pl, pacc, params, args, kv_len, nh, nkv, hd, chunk, n_chunks, scale,
            window, q8, cap, None,
        );
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split_dynac`] (#74 slice 2) — the HOTTEST decode read
    /// path (record-once replay). Pass 1 reads K/V by 64-bit device address (`k_addr`/`v_addr`);
    /// `kc`/`vc` stay bound at slots 1/2 as inert descriptors purely for the store→read hazard edge.
    /// Bit-identical to the bound build. The caches persist across replay, so their addresses are
    /// stable in the baked push.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dynac_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        self.attn_kv_split_dynac_impl(
            q,
            kc,
            vc,
            o,
            pm,
            pl,
            pacc,
            params,
            args,
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            q8,
            cap,
            Some((k_addr, v_addr)),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_kv_split_dynac_impl(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        // The layer's live depth, for a ladder-valued `attn_split.decode_gqa_heads`; 0 when the
        // caller does not know it (auto then keeps one head).
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        // Q8_0 KV cache (K==V==q8): coalesced planar Q8 read variant. `false` = f16 cache.
        q8: bool,
        // Planar Q8 scales region base = total cache elements (`cap`). Unused when `q8` is false.
        cap: usize,
        // #74 slice 2: Some((k_addr, v_addr)) selects the `-DKV_BDA` twins; None keeps bound SSBOs.
        kv_addr: Option<(u64, u64)>,
    ) {
        let bda = kv_addr.is_some();
        // pass 1: self-chunking partials, workgroup count from `args` (the caller records ONE
        // `attn_live_prologue` per (nh, chunk, window, gqa) key — kv_len is identical for every
        // layer of a token, so the args buffer is shared across same-key attention ops instead of
        // re-derived per layer). Each f16 variant has a `_bda` device-address twin.
        let (p1name, p1spv) = match (q8, crate::gemm::attn_hd_spec_disabled(self.vk()), bda) {
            (true, _, false) => (
                "attn_partial_dynac_q8",
                crate::gemm::attn_partial_dynac_q8_spv(),
            ),
            (true, _, true) => (
                "attn_partial_dynac_q8_bda",
                crate::gemm::attn_partial_dynac_q8_bda_spv(),
            ),
            (false, true, false) => (
                "attn_partial_dynac_nohd",
                crate::gemm::attn_partial_dynac_nohd_spv(),
            ),
            (false, true, true) => (
                "attn_partial_dynac_nohd_bda",
                crate::gemm::attn_partial_dynac_nohd_bda_spv(),
            ),
            (false, false, false) => ("attn_partial_dynac", crate::gemm::attn_partial_dynac_spv()),
            (false, false, true) => (
                "attn_partial_dynac_bda",
                crate::gemm::attn_partial_dynac_bda_spv(),
            ),
        };
        // B7 slice 3a — DECODE-ONLY pass 1 on the REPLAY path (`attn_decode.comp -DUSE_PARAMS
        // -DSELF_CHUNK`). This is the one that matters end-to-end: real decode replays a recorded
        // tape, so a specialization wired only into the static path above measures as zero gain.
        // Its SELF_CHUNK arm re-derives the identical adaptive chunk (`max(pc.chunk,
        // min(max(span/32,64),512))`) from the live kv_len, so the `attn_live` prologue's indirect
        // grid — one workgroup per (query head, chunk), or per (GQA_G heads, chunk) for the
        // `-DGQA_G` builds, whose prologue gets nh/GQA_G — matches the kernel's decomposition.
        // `chunk <= 512` keeps the derived chunk inside the kernel's `sc[512]` slab (the policy's
        // own `min(.., 512)` only binds above the baked floor).
        //
        // Slice 3b widens this to `window > 0` (the `-DSWA -DRING` builds: the window mask floor
        // AND the ring row modulo an SWA layer's `window + ubatch`-row cache needs — this path
        // cannot check the row bound the static gate does, because the replayed kv_len is not known
        // at record time, so covering the ring is a precondition for covering SWA at all) and to
        // hd 256/512 (the `-DDHD4=64/128` builds). Anything else still falls back.
        let fast = self.attn_decode_replay_kernel(kv_len, nh, nkv, hd, chunk, window, q8, bda);
        let (p1name, p1spv) = fast.map_or((p1name, p1spv), |(name, spv, _)| (name, spv));
        // attn_partial.comp's `layout(push_constant) uniform PC {...}` block is declared
        // UNCONDITIONALLY (11 x 4-byte members = 44 bytes) — `pos`/`rows` (offsets 36..44) are
        // dead code under `-DUSE_PARAMS` (never read in the compiled SPIR-V for this variant, see
        // the shader's `#ifdef USE_PARAMS` guard), so a range of 36 looked sufficient. It isn't:
        // vkCreateComputePipelines validates the pipeline layout's range against the shader's
        // declared Block SIZE, not per-member static use (VUID-VkComputePipelineCreateInfo-layout-
        // 10069 — confirmed firing on the 7900 XTX under validation layers: "push constant buffer
        // Block with range [0, 44] which is outside the VkPushConstantRange of [0, 36]"). The
        // range must cover the full declared block; the trailing 8 bytes stay zero and unread.
        // BDA push grows to 60 (k_lo/k_hi/v_lo/v_hi at 44..60); bound stays 44. n_buf stays 7.
        let plen: usize = if bda { 60 } else { 44 };
        let k1 = self
            .be
            .kernel_sg(p1name, p1spv, 7, plen as u32, crate::gemm::ATTN_DECODE_DSW);
        let mut p1 = [0u8; 60];
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        self.math(om::ATTN_F32);
        self.dispatch_indirect(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(params),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1[..plen],
            Self::vk_handle(args),
            0,
        );

        // pass 2: combine over the live chunks
        let k2 = self.be.kernel(
            "attn_combine_live",
            crate::gemm::attn_combine_live_spv(),
            5,
            16,
        );
        let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0, else 1, so hd%ntile==0
        // always holds — this pins that invariant at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
                Self::vkb(args),
                Self::vkb(o),
            ],
            1,
            &p2,
            nh as u32 * ntile,
        );
    }

    /// The replay pass 1's decode-only `attn_decode` build and the query heads each of its
    /// workgroups takes, or `None` when the shape keeps the general `attn_partial` builds. The one
    /// place that decision is made, so the kernel [`Self::attn_kv_split_dynac_impl`] records
    /// and the grid [`Self::attn_live_prologue`] writes for it cannot disagree. It records nothing
    /// itself: [`Self::attn_decode_replay_kernel`] wraps it for the lowering call.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_decode_replay_decision(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> Option<(&'static str, &'static [u32], usize)> {
        if !self.be.tuning().attn_decode_enabled
            || !bda
            || q8
            || chunk > crate::attn_chunk::ATTN_DECODE_MAX_CHUNK
            // INFR_NO_ATTN_HD=1 A/Bs the hd 256/512 specialization; the family's hd256/hd512
            // builds ARE it, so leave those dims on `attn_partial_dynac_nohd_bda` when it is set.
            || (hd != 128 && crate::gemm::attn_hd_spec_disabled(self.vk()))
        {
            return None;
        }
        let schedule = &self.tuning().attn_decode_gqa_heads;
        let size = crate::gemm::decode_kv_bytes(kv_len, nkv, hd, if q8 { 1 } else { 2 });
        // A fixed value needs no figure; a ladder without one keeps one head. `execute` settles
        // the figure before recording (plan 26's quiet point).
        let llc = if schedule.is_fixed() {
            0
        } else {
            self.be.llc().bytes.unwrap_or(0)
        };
        let gqa = crate::gemm::attn_decode_gqa_heads(schedule, nh, nkv, hd, window, size, llc);

        let build = crate::gemm::attn_decode_kernel(hd, window > 0, true, gqa);
        build.map(|(n, s)| (n, s, gqa))
    }

    /// [`Self::attn_decode_replay_decision`], recording the group decision this decode tape keeps
    /// ([`Self::take_gqa_decisions`]). Only the lowering call records, so each grouped decode op
    /// adds one entry: [`Self::attn_split_replay_gqa_heads`] asks for the decision without it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_decode_replay_kernel(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> Option<(&'static str, &'static [u32], usize)> {
        let decision =
            self.attn_decode_replay_decision(kv_len, nh, nkv, hd, chunk, window, q8, bda);
        if let Some((_, _, gqa)) = decision {
            self.gqa.borrow_mut().push(crate::gemm::DecodeGqa {
                nh,
                nkv,
                hd,
                window,
                element: if q8 { 1 } else { 2 },
                heads: gqa,
            });
        }
        decision
    }

    /// The query heads one replay split-K pass-1 workgroup takes for this shape (1 unless the
    /// `attn_split.decode_gqa_heads` builds serve it): the prologue recorded for those passes
    /// ([`Self::attn_live_prologue`]) gets `nh` divided by it. `q8` is a Q8_0 KV cache, `bda`
    /// whether the pass reads K/V by device address ([`Self::attn_kv_split_dynac_at`]).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_split_replay_gqa_heads(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> usize {
        self.attn_decode_replay_decision(kv_len, nh, nkv, hd, chunk, window, q8, bda)
            .map_or(1, |(_, _, gqa)| gqa)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_kv_split_dyn_inner(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        // #74 slice 2: Some((k_addr, v_addr)) selects the `-DKV_BDA` twins; None keeps bound SSBOs.
        kv_addr: Option<(u64, u64)>,
    ) {
        let bda = kv_addr.is_some();
        let (p1name, p1spv) = match (crate::gemm::attn_hd_spec_disabled(self.vk()), bda) {
            (true, false) => (
                "attn_partial_dyn_nohd",
                crate::gemm::attn_partial_dyn_nohd_spv(),
            ),
            (true, true) => (
                "attn_partial_dyn_nohd_bda",
                crate::gemm::attn_partial_dyn_nohd_bda_spv(),
            ),
            (false, false) => ("attn_partial_dyn", crate::gemm::attn_partial_dyn_spv()),
            (false, true) => (
                "attn_partial_dyn_bda",
                crate::gemm::attn_partial_dyn_bda_spv(),
            ),
        };
        // Same fix as `attn_kv_split_dynac` above: attn_partial.comp's PC block is always 44
        // bytes (60 under -DKV_BDA); a shorter declared range fails
        // VUID-VkComputePipelineCreateInfo-layout-10069 even though `cap`/`pos`/`rows` are dead
        // code in this (`-DUSE_PARAMS`, no `-DSELF_CHUNK`) variant.
        let plen: usize = if bda { 60 } else { 44 };
        let k1 = self.be.kernel_sg(p1name, p1spv, 7, plen as u32, 32);
        let mut p1 = [0u8; 60];
        // [0..4] kv_len: unused (from params)
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        self.math(om::ATTN_F32);
        self.dispatch(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(params),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1[..plen],
            (nh * n_chunks) as u32,
        );
        // pass 2: combine (structure-only, unchanged from the push-constant path)
        let k2 = self
            .be
            .kernel("attn_combine", crate::gemm::attn_combine_spv(), 4, 16);
        let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0, else 1, so hd%ntile==0
        // always holds — this pins that invariant at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            nh as u32 * ntile,
        );
    }

    pub fn attention(
        &self,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        o: &dyn Buffer,
        t: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
    ) {
        let kern = self
            .be
            .kernel("attention", crate::gemm::attention_spv(), 4, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(
            kern,
            &[Self::vkb(q), Self::vkb(k), Self::vkb(v), Self::vkb(o)],
            1,
            &push,
            (t * nh).div_ceil(ATTENTION_WG) as u32,
        );
    }

    /// Position-dependent attention temperature over `rows` rows of `n` (`Op::AttnTemp`); in
    /// place allowed (`x` may equal `y`). Refuses an element count past the shader's `uint`
    /// index rather than truncating it.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_temp(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        n: usize,
        pos: u32,
        floor_scale: u32,
        scale: f32,
        offset: u32,
    ) -> Result<()> {
        let Some(total) = rows.checked_mul(n).and_then(|t| u32::try_from(t).ok()) else {
            return Err(be(format!(
                "attn_temp: {rows} rows of {n} elements exceed attn_temp.comp's u32 element index"
            )));
        };
        let k = self
            .be
            .kernel("attn_temp", crate::gemm::attn_temp_spv(), 2, 24);
        let mut pc = Vec::with_capacity(24);
        for w in [n as u32, total, pos, floor_scale, scale.to_bits(), offset] {
            pc.extend_from_slice(&w.to_ne_bytes());
        }
        self.neutral();
        self.dispatch_wide(k, &[Self::vkb(x), Self::vkb(y)], 1, &pc, total.div_ceil(64));
        Ok(())
    }

    /// DeepSeek V4 compressor source gather (`gather_rows.comp`, `Op::GatherRows`): f32 rows by
    /// i32 index, `n` columns from `src_col`, into the grouped destination rows the op's doc
    /// defines. One thread per output element. `n_src` is the source's logical row count; an index
    /// at or past it, or a negative one, writes `fill`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows(
        &self,
        src: &dyn Buffer,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        idx_off: u32,
        src_stride: u32,
        src_col: u32,
        n: u32,
        group: u32,
        dst_group_stride: u32,
        dst_row_off: u32,
        n_src: u32,
        fill: f32,
    ) {
        let total = rows * n;
        let k = self
            .be
            .kernel("gather_rows", crate::gemm::gather_rows_spv(), 3, 40);
        let mut push = [0u8; 40];
        for (i, v) in [
            rows,
            idx_off,
            src_stride,
            src_col,
            n,
            group,
            dst_group_stride,
            dst_row_off,
            n_src,
            fill.to_bits(),
        ]
        .into_iter()
        .enumerate()
        {
            push[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(idx), Self::vkb(dst)],
            1,
            &push,
            total.div_ceil(64),
        );
    }

    /// DeepSeek V4 compressor pooling (`compress_pool.comp`, `Op::CompressPool`): per channel,
    /// softmax `scores` over the `window` axis and average `values` under it. One thread per
    /// output element (`blocks * n_embd`), each walking its own window.
    pub fn compress_pool(
        &self,
        values: &dyn Buffer,
        scores: &dyn Buffer,
        dst: &dyn Buffer,
        blocks: u32,
        window: u32,
        n_embd: u32,
    ) {
        let total = blocks * n_embd;
        let k = self
            .be
            .kernel("compress_pool", crate::gemm::compress_pool_spv(), 3, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&window.to_ne_bytes());
        push[4..8].copy_from_slice(&n_embd.to_ne_bytes());
        push[8..12].copy_from_slice(&total.to_ne_bytes());
        // `dispatch_wide`, not `dispatch`: one thread per output element puts `blocks*n_embd`
        // over `MAX_GROUP_COUNT_X` on a real V4 context (a CSA layer's block count is
        // `ceil(n_ctx/4)`), and the shader recovers the flat index across the 2-D split.
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(values), Self::vkb(scores), Self::vkb(dst)],
            1,
            &push,
            total.div_ceil(64),
        );
    }
}
