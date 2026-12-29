//! The `Recorder`'s DeepSeek V4 hyper-connection mixes of the residual stream.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// DeepSeek V4 hyper-connection coefficients (`hyper_mix.comp`, `Op::HyperConnectMix`): one
    /// thread per token computes `pre`, and — when `gates` is `Some((post, comb))` — `post` plus
    /// the Sinkhorn-normalised `hc x hc` mixing matrix. `mix_dim` is `(2 + hc)*hc` with gates and
    /// `hc` without (`build_hc_head`'s narrower `mixes`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn hyper_mix(
        &self,
        mixes: &dyn Buffer,
        scale: &dyn Buffer,
        base: &dyn Buffer,
        pre: &dyn Buffer,
        gates: Option<(&dyn Buffer, &dyn Buffer)>,
        rows: u32,
        hc: u32,
        eps: f32,
        n_iter: u32,
    ) {
        let mut bufs = vec![
            Self::vkb(mixes),
            Self::vkb(scale),
            Self::vkb(base),
            Self::vkb(pre),
        ];
        let mix_dim = match gates {
            Some((post, comb)) => {
                bufs.push(Self::vkb(post));
                bufs.push(Self::vkb(comb));
                (2 + hc) * hc
            }
            None => hc,
        };
        let (name, spv) = match gates {
            Some(_) => ("hyper_mix_gates", crate::kernels::hyper_mix_gates_spv()),
            None => ("hyper_mix", crate::kernels::hyper_mix_spv()),
        };
        let k = self.be.kernel(name, spv, bufs.len(), 20);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&hc.to_ne_bytes());
        push[8..12].copy_from_slice(&mix_dim.to_ne_bytes());
        push[12..16].copy_from_slice(&eps.to_ne_bytes());
        push[16..20].copy_from_slice(&n_iter.to_ne_bytes());
        // `pre` and (with gates) `post` + `comb` are the writes — the trailing bindings.
        let n_out = if gates.is_some() { 3 } else { 1 };
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch(k, &bufs, n_out, &push, rows.div_ceil(64));
    }

    /// DeepSeek V4 hyper-connection stream collapse (`hyper_pre.comp`, `Op::HyperConnectPre`):
    /// `dst[t, i] = Σ_h x[t, h, i] * w[t, h]`, one thread per output element.
    pub fn hyper_pre(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        hc: u32,
        n_embd: u32,
    ) {
        let total = rows * n_embd;
        let k = self
            .be
            .kernel("hyper_pre", crate::kernels::hyper_pre_spv(), 3, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&hc.to_ne_bytes());
        push[4..8].copy_from_slice(&n_embd.to_ne_bytes());
        push[8..12].copy_from_slice(&total.to_ne_bytes());
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(dst)],
            1,
            &push,
            total.div_ceil(64),
        );
    }

    /// DeepSeek V4 hyper-connection stream re-expansion (`hyper_post.comp`,
    /// `Op::HyperConnectPost`): `dst[t, d, i] = x[t,i]*post[t,d] + Σ_src res[t,src,i]*comb[t,
    /// d + hc*src]`, one thread per output element.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn hyper_post(
        &self,
        x: &dyn Buffer,
        residual: &dyn Buffer,
        post: &dyn Buffer,
        comb: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        hc: u32,
        n_embd: u32,
    ) {
        let total = rows * hc * n_embd;
        let k = self
            .be
            .kernel("hyper_post", crate::kernels::hyper_post_spv(), 5, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&hc.to_ne_bytes());
        push[4..8].copy_from_slice(&n_embd.to_ne_bytes());
        push[8..12].copy_from_slice(&total.to_ne_bytes());
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(x),
                Self::vkb(residual),
                Self::vkb(post),
                Self::vkb(comb),
                Self::vkb(dst),
            ],
            1,
            &push,
            total.div_ceil(64),
        );
    }

    /// Comb-free independent hyper-connection mixing coefficients (`hyper_mix.comp -DINDEP`,
    /// `Op::HyperConnectMixIndep`): one thread per `(t, h)` pair computes `pre` and `post`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn hyper_mix_indep(
        &self,
        mixes: &dyn Buffer,
        scale: &dyn Buffer,
        base: &dyn Buffer,
        pre: &dyn Buffer,
        post: &dyn Buffer,
        rows: u32,
        hc: u32,
        eps: f32,
        magnitude: f32,
    ) -> Result<()> {
        let total = rows.checked_mul(hc).ok_or_else(|| {
            be(format!(
                "hyper_mix_indep: {rows} x {hc} exceeds hyper_mix.comp's u32 index"
            ))
        })?;
        total.checked_mul(2).ok_or_else(|| {
            be(format!(
                "hyper_mix_indep: {rows} x 2 x {hc} exceeds hyper_mix.comp's u32 mix index"
            ))
        })?;
        if total == 0 {
            return Ok(());
        }
        let k = self.be.kernel(
            "hyper_mix_indep",
            crate::kernels::hyper_mix_indep_spv(),
            5,
            20,
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&hc.to_ne_bytes());
        push[8..12].copy_from_slice(&total.to_ne_bytes());
        push[12..16].copy_from_slice(&eps.to_ne_bytes());
        push[16..20].copy_from_slice(&magnitude.to_ne_bytes());
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(mixes),
                Self::vkb(scale),
                Self::vkb(base),
                Self::vkb(pre),
                Self::vkb(post),
            ],
            2,
            &push,
            total.div_ceil(64),
        );
        Ok(())
    }

    /// Elementwise gated hyper-connection stream collapse (`hyper_pre_gated.comp`,
    /// `Op::HyperConnectPreGated`): `dst[t, i] = (1/hc) * Σ_h x[t, h, i] * sigmoid(gate[t, h, i])`.
    pub fn hyper_pre_gated(
        &self,
        x: &dyn Buffer,
        gate: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        hc: u32,
        n_embd: u32,
    ) -> Result<()> {
        let total = rows.checked_mul(n_embd).ok_or_else(|| {
            be(format!(
                "hyper_pre_gated: {rows} x {n_embd} exceeds hyper_pre_gated.comp's u32 index"
            ))
        })?;
        total.checked_mul(hc).ok_or_else(|| {
            be(format!(
                "hyper_pre_gated: {rows} x {hc} x {n_embd} exceeds hyper_pre_gated.comp's u32 index"
            ))
        })?;
        if total == 0 {
            return Ok(());
        }
        let inv_hc = 1.0f32 / hc as f32;
        let k = self.be.kernel(
            "hyper_pre_gated",
            crate::kernels::hyper_pre_gated_spv(),
            3,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&hc.to_ne_bytes());
        push[4..8].copy_from_slice(&n_embd.to_ne_bytes());
        push[8..12].copy_from_slice(&total.to_ne_bytes());
        push[12..16].copy_from_slice(&inv_hc.to_ne_bytes());
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(gate), Self::vkb(dst)],
            1,
            &push,
            total.div_ceil(256),
        );
        Ok(())
    }

    /// Comb-free hyper-connection stream re-expansion (`hyper_post_indep.comp` / `-DGATED`):
    /// `dst[t, d, i] = residual[t, d, i] + x[t, i] * w[t, d]`, where `w` is `post[t, d]`
    /// (`gated = false`, `Op::HyperConnectPostIndep`) or `2 * sigmoid(post[t, d])`
    /// (`gated = true`, `Op::HyperConnectPostGated`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn hyper_post_indep(
        &self,
        x: &dyn Buffer,
        residual: &dyn Buffer,
        post: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        hc: u32,
        n_embd: u32,
        gated: bool,
    ) -> Result<()> {
        let total = rows
            .checked_mul(hc)
            .and_then(|rh| rh.checked_mul(n_embd))
            .ok_or_else(|| {
                be(format!(
                    "hyper_post_indep: {rows} x {hc} x {n_embd} exceeds hyper_post_indep.comp's \
                     u32 element index"
                ))
            })?;
        if total == 0 {
            return Ok(());
        }
        let (name, spv) = if gated {
            ("hyper_post_gated", crate::kernels::hyper_post_gated_spv())
        } else {
            ("hyper_post_indep", crate::kernels::hyper_post_indep_spv())
        };
        let k = self.be.kernel(name, spv, 4, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&hc.to_ne_bytes());
        push[4..8].copy_from_slice(&n_embd.to_ne_bytes());
        push[8..12].copy_from_slice(&total.to_ne_bytes());
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(x),
                Self::vkb(residual),
                Self::vkb(post),
                Self::vkb(dst),
            ],
            1,
            &push,
            total.div_ceil(256),
        );
        Ok(())
    }

    /// Cross-layer residual attention (`attn_res.comp`, `Op::AttnRes`): single-pass coalesced
    /// `vec4` + subgroup-reduction RMSNorm scoring over `0..=n_ckpt` sources, softmax, and
    /// weighted residual mix. One workgroup per row.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn attn_res(
        &self,
        bank: &dyn Buffer,
        cur: &dyn Buffer,
        score_w: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        n_ckpt: u32,
        n_embd: u32,
        eps: f32,
    ) -> Result<()> {
        // Matches `MAX_SOURCES` in `shaders/attn_res.comp` (`n_ckpt + 1 <= 1024`).
        const ATTN_RES_MAX_SOURCES: u32 = 1024;
        if n_ckpt < 1 || n_embd < 1 {
            return Err(be(format!(
                "attn_res: n_ckpt ({n_ckpt}) and n_embd ({n_embd}) must be >= 1"
            )));
        }
        if n_ckpt >= ATTN_RES_MAX_SOURCES {
            return Err(be(format!(
                "attn_res: n_ckpt ({n_ckpt}) + 1 exceeds shader MAX_SOURCES ({ATTN_RES_MAX_SOURCES})"
            )));
        }
        n_ckpt
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(n_embd))
            .ok_or_else(|| {
                be(format!(
                    "attn_res: {n_ckpt} x {rows} x {n_embd} exceeds attn_res.comp's u32 index"
                ))
            })?;
        if rows == 0 {
            return Ok(());
        }
        let k = self.be.kernel_params(
            "attn_res",
            crate::kernels::attn_res_spv(),
            4,
            16,
            self.wg256_params(),
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&n_ckpt.to_ne_bytes());
        push[8..12].copy_from_slice(&n_embd.to_ne_bytes());
        push[12..16].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(bank),
                Self::vkb(cur),
                Self::vkb(score_w),
                Self::vkb(dst),
            ],
            1,
            &push,
            rows,
        );
        Ok(())
    }

    /// Per-row L2 magnitude match (`match_magnitude.comp`, `Op::MatchMagnitude`):
    /// `dst[r, i] = (x[r, i] * ||target[r, :]||_2) / ||x[r, :]||_2`. One workgroup per row;
    /// in-place safe (`x == dst`).
    pub fn match_magnitude(
        &self,
        x: &dyn Buffer,
        target: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        dim: u32,
    ) -> Result<()> {
        if dim < 1 {
            return Err(be("match_magnitude: dim must be >= 1"));
        }
        rows.checked_mul(dim).ok_or_else(|| {
            be(format!(
                "match_magnitude: {rows} x {dim} exceeds match_magnitude.comp's u32 element index"
            ))
        })?;
        if rows == 0 {
            return Ok(());
        }
        let k = self.be.kernel_params(
            "match_magnitude",
            crate::kernels::match_magnitude_spv(),
            3,
            8,
            self.wg256_params(),
        );
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&dim.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(target), Self::vkb(dst)],
            1,
            &push,
            rows,
        );
        Ok(())
    }

    /// AltUp prediction step (`altup_predict.comp`, `Op::AltupPredict`):
    /// `dst[t, dst_s, d] = sum_{src_s} x[t, src_s, d] * coefs[t, dst_s * n_altup + src_s] + x[t, dst_s, d]`.
    pub fn altup_predict(
        &self,
        x: &dyn Buffer,
        coefs: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        n_altup: u32,
        n_embd: u32,
    ) -> Result<()> {
        if n_altup < 1 || n_embd < 1 {
            return Err(be(format!(
                "altup_predict: n_altup ({n_altup}) and n_embd ({n_embd}) must be >= 1"
            )));
        }
        let na2 = n_altup
            .checked_mul(n_altup)
            .ok_or_else(|| be("altup_predict: n_altup^2 overflows u32"))?;
        rows.checked_mul(na2).ok_or_else(|| {
            be(format!(
                "altup_predict: {rows} x {n_altup}^2 exceeds altup_predict.comp's u32 coefs index"
            ))
        })?;
        rows.checked_mul(n_altup)
            .and_then(|rn| rn.checked_mul(n_embd))
            .ok_or_else(|| {
                be(format!(
                    "altup_predict: {rows} x {n_altup} x {n_embd} exceeds altup_predict.comp's u32 index"
                ))
            })?;
        let n4_stride = n_embd.div_ceil(4);
        let total_threads = rows.checked_mul(n4_stride).ok_or_else(|| {
            be(format!(
                "altup_predict: {rows} x {n4_stride} exceeds altup_predict.comp's u32 thread index"
            ))
        })?;
        if total_threads == 0 {
            return Ok(());
        }
        let k = self
            .be
            .kernel("altup_predict", crate::kernels::altup_predict_spv(), 3, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&n_altup.to_ne_bytes());
        push[8..12].copy_from_slice(&n_embd.to_ne_bytes());
        push[12..16].copy_from_slice(&n4_stride.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(coefs), Self::vkb(dst)],
            1,
            &push,
            total_threads.div_ceil(64),
        );
        Ok(())
    }
}
