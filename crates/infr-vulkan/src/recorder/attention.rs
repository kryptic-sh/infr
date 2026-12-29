//! The `Recorder`'s single-pass decode attention: the `attn_kv` forms over the KV cache, the
//! plain `attention` kernel and its temperature scale.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Cached attention: q `[q_len,nh,hd]` (abs positions `pos_offset..`) over the K/V cache
    /// `[kv_len,nkv,hd]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        self.attn_kv_impl(
            q, kc, vc, o, q_len, kv_len, nh, nkv, hd, pos_offset, window, scale, k_q8, v_q8, cap,
            None, None,
        );
    }

    /// Bidirectional non-causal scalar attention fallback (`attn_kv.comp -DBIDIR`): handles
    /// `AttnMask::Canvas` (`mask_type = 0`, `mask_param = lo`), `AttnMask::BidirectionalSwa`
    /// (`mask_type = 1`, `mask_param = window`), and `AttnMask::BidirectionalAlibi`
    /// (`mask_type = 2`, `mask_param = max_bias_bits`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub(crate) fn attn_kv_bidir_impl(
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
        mask_type: u32,
        mask_param: u32,
        scale: f32,
        cap: usize,
    ) {
        assert_shared_limit("attn_kv_bidir", "hd", hd, ATTN_KV_MAX_HD);
        let kern = self.be.kernel_params(
            "attn_kv_bidir",
            crate::kernels::attn_kv_bidir_spv(),
            4,
            40,
            self.wg64_native_params(),
        );
        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&mask_param.to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&mask_type.to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(o)],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn attn_kv_impl(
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
        window: usize,
        scale: f32,
        k_q8: bool,
        v_q8: bool,
        cap: usize,
        kv_addr: Option<(u64, u64)>,
        sinks: Option<&dyn Buffer>,
    ) {
        assert_shared_limit("attn_kv", "hd", hd, ATTN_KV_MAX_HD);
        let bda = kv_addr.is_some();
        let (name, spv) = match (k_q8, v_q8, bda, sinks.is_some()) {
            (false, false, false, false) => ("attn_kv", crate::kernels::attn_kv_spv()),
            (true, false, false, false) => ("attn_kv_kq8", crate::kernels::attn_kv_kq8_spv()),
            (false, true, false, false) => ("attn_kv_vq8", crate::kernels::attn_kv_vq8_spv()),
            (true, true, false, false) => ("attn_kv_q8", crate::kernels::attn_kv_q8_spv()),
            (false, false, true, false) => ("attn_kv_bda", crate::kernels::attn_kv_bda_spv()),
            (true, false, true, false) => {
                ("attn_kv_kq8_bda", crate::kernels::attn_kv_kq8_bda_spv())
            }
            (false, true, true, false) => {
                ("attn_kv_vq8_bda", crate::kernels::attn_kv_vq8_bda_spv())
            }
            (true, true, true, false) => ("attn_kv_q8_bda", crate::kernels::attn_kv_q8_bda_spv()),
            (false, false, false, true) => ("attn_kv_sinks", crate::kernels::attn_kv_sinks_spv()),
            (true, false, false, true) => {
                ("attn_kv_kq8_sinks", crate::kernels::attn_kv_kq8_sinks_spv())
            }
            (false, true, false, true) => {
                ("attn_kv_vq8_sinks", crate::kernels::attn_kv_vq8_sinks_spv())
            }
            (true, true, false, true) => {
                ("attn_kv_q8_sinks", crate::kernels::attn_kv_q8_sinks_spv())
            }
            (false, false, true, true) => {
                ("attn_kv_sinks_bda", crate::kernels::attn_kv_sinks_bda_spv())
            }
            (true, false, true, true) => (
                "attn_kv_kq8_sinks_bda",
                crate::kernels::attn_kv_kq8_sinks_bda_spv(),
            ),
            (false, true, true, true) => (
                "attn_kv_vq8_sinks_bda",
                crate::kernels::attn_kv_vq8_sinks_bda_spv(),
            ),
            (true, true, true, true) => (
                "attn_kv_q8_sinks_bda",
                crate::kernels::attn_kv_q8_sinks_bda_spv(),
            ),
        };
        let n_bufs = if sinks.is_some() { 5 } else { 4 };
        let plen: usize = if bda { 52 } else { 36 };
        let kern = self
            .be
            .kernel_params(name, spv, n_bufs, plen as u32, self.wg64_native_params());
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
        if let Some((k_addr, v_addr)) = kv_addr {
            push[36..40].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            push[40..44].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            push[44..48].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            push[48..52].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        if let Some(sk) = sinks {
            self.math(om::ATTN_F32);
            self.dispatch_wide(
                kern,
                &[
                    Self::vkb(q),
                    Self::vkb(kc),
                    Self::vkb(vc),
                    Self::vkb(sk),
                    Self::vkb(o),
                ],
                1,
                &push[..plen],
                (q_len * nh) as u32,
            );
        } else {
            self.math(om::ATTN_F32);
            self.dispatch_wide(
                kern,
                &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(o)],
                1,
                &push[..plen],
                (q_len * nh) as u32,
            );
        }
    }

    /// [`Self::attn_kv`] plus per-head ATTENTION SINKS (`attn_kv.comp`'s -DSINKS build,
    /// `Op::Attention::sinks`): `sinks[nh]` f32 binds at slot 3 (output last at 4), and each head's
    /// sink logit joins the softmax max and denominator without contributing a value row.
    ///
    /// f16 KV, bound, static — no Q8/BDA/params twins, so the adapter must have already refused
    /// those shapes. Doing it that way (rather than adding SINKS to every tier) keeps the sinks
    /// arithmetic in ONE kernel; deepseek4's wiring slice can widen it if the perf demands.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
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
        assert_shared_limit("attn_kv_sinks", "hd", hd, ATTN_KV_MAX_HD);
        let kern = self.be.kernel_params(
            "attn_kv_sinks",
            crate::kernels::attn_kv_sinks_spv(),
            5,
            36,
            self.wg64_native_params(),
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
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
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
        assert_shared_limit("attn_kv_bias", "hd", hd, ATTN_KV_MAX_HD);
        let kern = self.be.kernel_params(
            "attn_kv_bias",
            crate::kernels::attn_kv_bias_spv(),
            5,
            36,
            self.wg64_native_params(),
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
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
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
        assert_shared_limit("attn_kv_sinks_bias", "hd", hd, ATTN_KV_MAX_HD);
        let kern = self.be.kernel_params(
            "attn_kv_sinks_bias",
            crate::kernels::attn_kv_sinks_bias_spv(),
            6,
            36,
            self.wg64_native_params(),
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
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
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
        assert_shared_limit("attn_kv_comp", "hd", hd, ATTN_KV_MAX_HD);
        let (name, spv) = match (sinks.is_some(), comp_bias.is_some()) {
            (false, false) => ("attn_kv_comp", crate::kernels::attn_kv_comp_spv()),
            (false, true) => ("attn_kv_comp_bias", crate::kernels::attn_kv_comp_bias_spv()),
            (true, false) => (
                "attn_kv_comp_sinks",
                crate::kernels::attn_kv_comp_sinks_spv(),
            ),
            (true, true) => (
                "attn_kv_comp_sinks_bias",
                crate::kernels::attn_kv_comp_sinks_bias_spv(),
            ),
        };
        let mut bufs = vec![Self::vkb(q), Self::vkb(kc), Self::vkb(vc)];
        bufs.extend(sinks.map(Self::vkb));
        bufs.push(Self::vkb(comp));
        bufs.extend(comp_bias.map(Self::vkb));
        // `o` LAST: the trailing binding is the hazard-tracked write.
        bufs.push(Self::vkb(o));
        let kern = self
            .be
            .kernel_params(name, spv, bufs.len(), 44, self.wg64_native_params());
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
    /// adapter/lower/attention/record.rs when both KV buffers report a `device_addr` (attn_kv stays
    /// dual-arm: the quantized-KV-prefill scalar read off the Activations dequant scratch has none
    /// → bound). Push grows by k_lo/k_hi/v_lo/v_hi (uvec2 splits, avoiding 8-byte push alignment).
    ///
    /// `kc`/`vc` are still bound at slots 1/2 as INERT descriptors the shader never reads — solely so
    /// `Recorder::sync`'s hazard tracker still sees the KV read and orders it after the store kernel's
    /// write (a BDA pointer read is invisible to that descriptor-based tracker — the dropped-barrier
    /// class fixed for the MoE pager in 843a759). `k_addr`/`v_addr` need not equal
    /// `kc`/`vc`.device_addr(): the parity test parks the SAME cache behind a non-zero prefix and
    /// passes base+prefix, while binding the prefixed buffer for the hazard edge.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        assert_shared_limit("attn_kv_at", "hd", hd, ATTN_KV_MAX_HD);
        let (name, spv) = match (k_q8, v_q8) {
            (false, false) => ("attn_kv_bda", crate::kernels::attn_kv_bda_spv()),
            (true, false) => ("attn_kv_kq8_bda", crate::kernels::attn_kv_kq8_bda_spv()),
            (false, true) => ("attn_kv_vq8_bda", crate::kernels::attn_kv_vq8_bda_spv()),
            (true, true) => ("attn_kv_q8_bda", crate::kernels::attn_kv_q8_bda_spv()),
        };
        // n_buf stays 4 (q, K, V, o): slots 1/2 keep the KV binds the -DKV_BDA shader ignores — see
        // the doc above (hazard-tracking only), mirroring the weight side's native_gemv_f16_anyk
        // filler bind.
        let kern = self
            .be
            .kernel_params(name, spv, 4, 52, self.wg64_native_params());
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

    /// Causal GQA over the KV cache (q_len==1), pos_offset from `params`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        let kv_dt = if q8 {
            infr_core::DType::Q8_0
        } else {
            infr_core::DType::F16
        };
        self.attn_kv_dyn_impl(
            q, kc, vc, params, o, q_len, nh, nkv, hd, scale, window, kv_dt, cap, None, None,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
    pub(crate) fn attn_kv_dyn_impl(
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
        kv_dt: infr_core::DType,
        cap: usize,
        kv_addr: Option<(u64, u64)>,
        sinks: Option<&dyn Buffer>,
    ) {
        assert_shared_limit("attn_kv_dyn", "hd", hd, ATTN_KV_MAX_HD);
        let bda = kv_addr.is_some();
        let (name, spv) = match (kv_dt, bda, sinks.is_some()) {
            (infr_core::DType::F16, false, false) => {
                ("attn_kv_dyn", crate::kernels::attn_kv_dyn_spv())
            }
            (infr_core::DType::Q8_0, false, false) => {
                ("attn_kv_dyn_q8", crate::kernels::attn_kv_dyn_q8_spv())
            }
            (infr_core::DType::F32, false, false) => {
                ("attn_kv_dyn_f32", crate::kernels::attn_kv_dyn_f32_spv())
            }
            (infr_core::DType::Bf16, false, false) => {
                ("attn_kv_dyn_bf16", crate::kernels::attn_kv_dyn_bf16_spv())
            }
            (infr_core::DType::F16, true, false) => {
                ("attn_kv_dyn_bda", crate::kernels::attn_kv_dyn_bda_spv())
            }
            (infr_core::DType::Q8_0, true, false) => (
                "attn_kv_dyn_q8_bda",
                crate::kernels::attn_kv_dyn_q8_bda_spv(),
            ),
            (infr_core::DType::F32, true, false) => (
                "attn_kv_dyn_f32_bda",
                crate::kernels::attn_kv_dyn_f32_bda_spv(),
            ),
            (infr_core::DType::Bf16, true, false) => (
                "attn_kv_dyn_bf16_bda",
                crate::kernels::attn_kv_dyn_bf16_bda_spv(),
            ),
            (infr_core::DType::F16, false, true) => {
                ("attn_kv_dyn_sinks", crate::kernels::attn_kv_dyn_sinks_spv())
            }
            (infr_core::DType::Q8_0, false, true) => (
                "attn_kv_dyn_q8_sinks",
                crate::kernels::attn_kv_dyn_q8_sinks_spv(),
            ),
            (infr_core::DType::F32, false, true) => (
                "attn_kv_dyn_f32_sinks",
                crate::kernels::attn_kv_dyn_f32_sinks_spv(),
            ),
            (infr_core::DType::Bf16, false, true) => (
                "attn_kv_dyn_bf16_sinks",
                crate::kernels::attn_kv_dyn_bf16_sinks_spv(),
            ),
            (infr_core::DType::F16, true, true) => (
                "attn_kv_dyn_sinks_bda",
                crate::kernels::attn_kv_dyn_sinks_bda_spv(),
            ),
            (infr_core::DType::Q8_0, true, true) => (
                "attn_kv_dyn_q8_sinks_bda",
                crate::kernels::attn_kv_dyn_q8_sinks_bda_spv(),
            ),
            (infr_core::DType::F32, true, true) => (
                "attn_kv_dyn_f32_sinks_bda",
                crate::kernels::attn_kv_dyn_f32_sinks_bda_spv(),
            ),
            (infr_core::DType::Bf16, true, true) => (
                "attn_kv_dyn_bf16_sinks_bda",
                crate::kernels::attn_kv_dyn_bf16_sinks_bda_spv(),
            ),
            (other, _, _) => unreachable!("attn_kv_dyn_impl for unsupported KV dtype {other:?}"),
        };
        let n_bufs = if sinks.is_some() { 6 } else { 5 };
        let plen: usize = if bda { 52 } else { 36 };
        let kern = self
            .be
            .kernel_params(name, spv, n_bufs, plen as u32, self.wg64_native_params());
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
        if let Some((k_addr, v_addr)) = kv_addr {
            push[36..40].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            push[40..44].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            push[44..48].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            push[48..52].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        if let Some(sk) = sinks {
            self.math(om::ATTN_F32);
            self.dispatch_wide(
                kern,
                &[
                    Self::vkb(q),
                    Self::vkb(kc),
                    Self::vkb(vc),
                    Self::vkb(params),
                    Self::vkb(sk),
                    Self::vkb(o),
                ],
                1,
                &push[..plen],
                (q_len * nh) as u32,
            );
        } else {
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
                &push[..plen],
                (q_len * nh) as u32,
            );
        }
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_dyn`] (#74 slice 1): record-once decode attention that
    /// reads the K/V cache by 64-bit device address (`k_addr`/`v_addr`). The KV cache buffers are
    /// persistent across the replay, so their addresses are stable — baked into the recorded push
    /// constants, replay-safe. `kc`/`vc` stay bound at slots 1/2 as inert descriptors purely for the
    /// hazard edge (see [`Self::attn_kv_at`]). Push grows by k_lo/k_hi/v_lo/v_hi.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what picks the kernel"
    )]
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
        assert_shared_limit("attn_kv_dyn_at", "hd", hd, ATTN_KV_MAX_HD);
        let (name, spv) = if q8 {
            (
                "attn_kv_dyn_q8_bda",
                crate::kernels::attn_kv_dyn_q8_bda_spv(),
            )
        } else {
            ("attn_kv_dyn_bda", crate::kernels::attn_kv_dyn_bda_spv())
        };
        let kern = self
            .be
            .kernel_params(name, spv, 5, 52, self.wg64_native_params());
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

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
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
            .kernel("attention", crate::kernels::attention_spv(), 4, 16);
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
    /// place allowed (`x` may equal `y`). When `params` is `Some`, uses `attn_temp_dyn` (reading
    /// `pos` from `params` for record-once decode replay). Refuses an element count past the
    /// shader's `uint` index rather than truncating it.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn attn_temp(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        params: Option<&dyn Buffer>,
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
        let mut pc = Vec::with_capacity(24);
        for w in [n as u32, total, pos, floor_scale, scale.to_bits(), offset] {
            pc.extend_from_slice(&w.to_ne_bytes());
        }
        let (k, binds_storage);
        let binds: &[ash::vk::DescriptorBufferInfo] = if let Some(params) = params {
            k = self
                .be
                .kernel("attn_temp_dyn", crate::kernels::attn_temp_dyn_spv(), 3, 24);
            binds_storage = [Self::vkb(x), Self::vkb(params), Self::vkb(y)];
            &binds_storage
        } else {
            k = self
                .be
                .kernel("attn_temp", crate::kernels::attn_temp_spv(), 2, 24);
            binds_storage = [
                Self::vkb(x),
                Self::vkb(y),
                ash::vk::DescriptorBufferInfo::default(),
            ];
            &binds_storage[..2]
        };
        self.neutral();
        self.dispatch_wide(k, binds, 1, &pc, total.div_ceil(64));
        Ok(())
    }

    /// Per-head position-dependent query scale (`Op::Ssmax`):
    /// `y[r, h, d] = x[r, h, d] * (s[h] * ln(pos + r + 1) + b[h])`. In-place allowed (`x == y`).
    /// When `params` is `Some`, uses `ssmax_dyn` (reading `pos` from `params` for record-once
    /// decode replay). Refuses an element count past the shader's `uint` index rather than
    /// truncating it.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and shape/position parameter"
    )]
    pub fn ssmax(
        &self,
        x: &dyn Buffer,
        s: &dyn Buffer,
        b: &dyn Buffer,
        y: &dyn Buffer,
        params: Option<&dyn Buffer>,
        rows: usize,
        n_head: usize,
        head_dim: usize,
        pos: u32,
    ) -> Result<()> {
        let Some(total) = rows
            .checked_mul(n_head)
            .and_then(|rh| rh.checked_mul(head_dim))
            .and_then(|t| u32::try_from(t).ok())
        else {
            return Err(be(format!(
                "ssmax: {rows} x {n_head} x {head_dim} elements exceed ssmax.comp's u32 element index"
            )));
        };
        if total == 0 {
            return Ok(());
        }
        let mut pc = Vec::with_capacity(16);
        for w in [n_head as u32, head_dim as u32, total, pos] {
            pc.extend_from_slice(&w.to_ne_bytes());
        }
        let (k, binds_storage);
        let binds: &[ash::vk::DescriptorBufferInfo] = if let Some(params) = params {
            k = self
                .be
                .kernel("ssmax_dyn", crate::kernels::ssmax_dyn_spv(), 5, 16);
            binds_storage = [
                Self::vkb(x),
                Self::vkb(s),
                Self::vkb(b),
                Self::vkb(params),
                Self::vkb(y),
            ];
            &binds_storage
        } else {
            k = self.be.kernel("ssmax", crate::kernels::ssmax_spv(), 4, 16);
            binds_storage = [
                Self::vkb(x),
                Self::vkb(s),
                Self::vkb(b),
                Self::vkb(y),
                ash::vk::DescriptorBufferInfo::default(),
            ];
            &binds_storage[..4]
        };
        self.neutral();
        self.dispatch_wide(k, binds, 1, &pc, total.div_ceil(256));
        Ok(())
    }
}
