//! The `Recorder`'s norms and rotations: RMS and layer norms, softmax, rope and its fused qk-norm
//! forms, and the DeepSeek V4 hyper-connection mixes of the residual stream.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Fused RMSNorm + in-place add: `dst[r*..] += rmsnorm(x)[r*..] * w`. One workgroup per row.
    /// Replaces the RmsNorm + Add dispatch pair (E2B per-layer projection tail).
    pub fn rmsnorm_add(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self
            .be
            .kernel_sg("rmsnorm_add", crate::kernels::rmsnorm_add_spv(), 3, 12, 32);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(dst)],
            1,
            &push,
            rows as u32,
        );
    }

    /// DeepSeek V4 hyper-connection coefficients (`hyper_mix.comp`, `Op::HyperConnectMix`): one
    /// thread per token computes `pre`, and — when `gates` is `Some((post, comb))` — `post` plus
    /// the Sinkhorn-normalised `hc x hc` mixing matrix. `mix_dim` is `(2 + hc)*hc` with gates and
    /// `hc` without (`build_hc_head`'s narrower `mixes`).
    #[allow(clippy::too_many_arguments)]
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
        self.neutral();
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
        self.neutral();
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
    #[allow(clippy::too_many_arguments)]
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
        self.neutral();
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

    pub fn rmsnorm(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        // 256-thread subgroup kernel (requiredSubgroupSize=32): more load/store parallelism and a
        // single barrier vs the 64-thread WGSL shared-tree. ~2.6× faster as a kernel.
        //
        // DECODE (rows==1) takes the -DWIDE twin instead. The kernel is one-workgroup-per-row, so
        // rows==1 is a SINGLE workgroup: at 256 threads that is 8 wave32s on one WGP with a ~21 KB
        // row, i.e. memory-LATENCY bound with barely any requests in flight. Profiled on
        // gemma-4-31B (dim 5376) it cost 10.5 us/dispatch — vs ~1.2 us for `add` over the SAME
        // vector, which fans out to dim/64 workgroups — and 301 dispatches/token made it 8.9% of
        // ALL decode GPU time. WIDE keeps the one workgroup (the reduction can't be split without a
        // second dispatch) but runs it 1024-wide with vec4 loads: 4x the waves x 4x the bytes per
        // request. Gate is exactly the decode hidden-norm shape — prefill (rows>1) already fills
        // the GPU with row-workgroups, and the per-head Q/K/V norms (rows=n_head, small dim) would
        // just idle 3/4 of the lanes, so both keep the 256-thread build. A device whose compute
        // limits cannot hold the 1024-wide workgroup decodes on the 256-thread build too: same
        // bindings, same push block, same result.
        // The width both builds ask for; the check below is told it, as the build is.
        let sg = 32;
        let wide = rows == 1
            && self.be.tuning().rmsnorm_wide
            && dim >= self.be.tuning().rmsnorm_wide_min_dim
            && dim.is_multiple_of(4)
            && self.be.kernel_limits().admits(
                crate::kernels::rmsnorm_wide_spv(),
                crate::spec::Shape::Pinned(sg),
                self.be.shared.wave64,
            );
        let k = if wide {
            self.be.kernel_sg(
                "rmsnorm_wide",
                crate::kernels::rmsnorm_wide_spv(),
                3,
                12,
                sg,
            )
        } else {
            self.be
                .kernel_sg("rmsnorm", crate::kernels::rmsnorm_spv(), 3, 12, sg)
        };
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// WEIGHTLESS RMSNorm: `y[i] = x[i] * inversesqrt(mean(x²) + eps)`, one workgroup per row
    /// (`rmsnorm.comp`'s -DNO_WEIGHT build) — `Op::QkNorm { weight: None }`, deepseek4's bare
    /// per-head `ggml_rms_norm` on Q. Same reduction as [`Self::rmsnorm`], one binding fewer.
    pub fn rmsnorm_nw(&self, x: &dyn Buffer, y: &dyn Buffer, rows: usize, dim: usize, eps: f32) {
        let k = self
            .be
            .kernel_sg("rmsnorm_nw", crate::kernels::rmsnorm_nw_spv(), 2, 12, 32);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// Mean-centred LayerNorm: `y[i] = (x[i] - mean) * inversesqrt(var + eps) * w[i] + b[i]` per
    /// row (`layernorm.comp`, `Op::LayerNorm`) — deepseek32's `indexer_k_norm`, the only non-RMS
    /// norm in the family. One workgroup per row, like [`Self::rmsnorm`], but two cooperative
    /// reductions instead of one (the mean has to land before the variance sum can start).
    pub fn layernorm(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        b: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self
            .be
            .kernel_sg("layernorm", crate::kernels::layernorm_spv(), 4, 12, 32);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(b), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// Like [`Self::rmsnorm`], but `x`/`y` are f16 instead of f32 (`rmsnorm.comp`'s -DF16IO build)
    /// — llama4's post-rope weightless Q/K L2-norm (`Op::QkNorm` in-place on the f16 rope scratch,
    /// `x == dst`). `w` stays f32 either way.
    pub fn rmsnorm_f16(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self
            .be
            .kernel_sg("rmsnorm_f16", crate::kernels::rmsnorm_f16_spv(), 3, 12, 32);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(y)],
            1,
            &push,
            rows as u32,
        );
    }

    /// Fused per-head RMSNorm + SiLU gate multiply: `y[i] = rmsnorm(x)[i] * silu(z[i])`, one
    /// workgroup per (row, head) — `rmsnorm.comp`'s -DGATE build (`Op::GatedRmsNorm`, qwen35
    /// DeltaNet z-gate). Same reduction as `rmsnorm`; `z` must be the SAME shape/layout as `x`
    /// (`rows*dim` flat, indexed identically — see `Op::GatedRmsNorm`'s doc). Removes the
    /// read-after-write barrier a separate `rmsnorm`→`silu_mul` pair would need (GatedAct reading
    /// QkNorm's freshly-written output).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gate(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        z: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self.be.kernel_sg(
            "rmsnorm_gate",
            crate::kernels::rmsnorm_gate_spv(),
            4,
            12,
            32,
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        // Binding order MUST be x, w, z, y (matches the shader's -DGATE layout) — `y` last so the
        // hazard tracker's `n_out=1` marks only the true output as written (see the shader's doc).
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(z), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// Row-wise softmax: `y[r,:] = softmax(x[r,:] * scale)` over `dim` columns, one workgroup per
    /// row (diffusion-gemma's in-graph self-conditioning — see docs/models/diffusion-gemma.md's Phase-B
    /// and the reference's `dg_canvas_embed`). Same 256-thread subgroup-reduction shape as
    /// `rmsnorm` — `dim` here is the vocab, so the cooperative reduction matters just as much.
    pub fn softmax(&self, x: &dyn Buffer, y: &dyn Buffer, rows: usize, dim: usize, scale: f32) {
        let k = self
            .be
            .kernel_sg("softmax", crate::kernels::softmax_spv(), 2, 12, 32);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&scale.to_ne_bytes());
        self.neutral();
        self.dispatch(k, &[Self::vkb(x), Self::vkb(y)], 1, &push, rows as u32);
    }

    /// Like [`Self::softmax`], but the scale comes from `scale_buf[0]` (a 1-element device buffer,
    /// host-updated via a tiny 4-byte `upload` between calls) instead of a push constant — the
    /// DiffusionGemma denoise self-conditioning path uses this to vary the softmax temperature
    /// every step on a plan compiled/cached ONCE (see `Op::Softmax::scale_buf`'s doc and
    /// docs/models/diffusion-gemma.md's Phase-B). `USE_SCALE_BUF`-compiled variant of the same shader.
    pub fn softmax_dyn(
        &self,
        x: &dyn Buffer,
        scale_buf: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
    ) {
        let k = self
            .be
            .kernel_sg("softmax_dyn", crate::kernels::softmax_dyn_spv(), 3, 8, 32);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(x), Self::vkb(scale_buf), Self::vkb(y)],
            1,
            &push,
            rows as u32,
        );
    }

    /// RoPE in place is allowed (`x` and `y` may be the same buffer). `pos_offset` shifts the
    /// absolute position of the first row (for cached decode).
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        pos_offset: usize,
        // YaRN per-pair frequency divisors (`rope_dim/2` floats) — binds at 2, after `freqs`, and
        // selects the `rope_ff` kernel build (compile-time presence; the plain `rope` build has no
        // ff binding).
        freq_factors: Option<&dyn Buffer>,
        // NEOX split-half pairing instead of the interleaved NORM one (`Op::Rope::neox`) — a
        // second compile-time build rather than a push-constant branch, so the existing NORM
        // pipelines and their push layout are untouched.
        neox: bool,
        // De-rope: negate `sin`, leave `cos` (`Op::Rope::backward` / `ggml_rope_ext_back`). Same
        // compile-time-build treatment as `neox`. NORM only — deepseek4's de-rope is NORM, and a
        // build nothing dispatches is a build nothing tests, so the adapter refuses neox+backward.
        backward: bool,
    ) {
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        // [24..28] out_base: 0 (in-place f32 rope has no output shift)
        match freq_factors {
            Some(ff) => {
                let k = if neox {
                    self.be
                        .kernel("rope_ff_neox", crate::kernels::rope_ff_neox_spv(), 4, 28)
                } else if backward {
                    self.be
                        .kernel("rope_ff_back", crate::kernels::rope_ff_back_spv(), 4, 28)
                } else {
                    self.be
                        .kernel("rope_ff", crate::kernels::rope_ff_spv(), 4, 28)
                };
                self.neutral();
                self.dispatch_wide(
                    k,
                    // ff BEFORE y: the trailing `n_out` bindings are the hazard-tracked writes,
                    // and `y` (index 3) must be that write — binding ff last would mark the
                    // read-only divisors as written and leave `y` untracked (same race as mla_ff).
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(ff), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
            None => {
                let k = if neox {
                    self.be
                        .kernel("rope_neox", crate::kernels::rope_neox_spv(), 3, 28)
                } else if backward {
                    self.be
                        .kernel("rope_back", crate::kernels::rope_back_spv(), 3, 28)
                } else {
                    self.be.kernel("rope", crate::kernels::rope_spv(), 3, 28)
                };
                self.neutral();
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
        }
    }

    /// Interleaved (llama NORM) RoPE writing f16 — the llama q/k analogue of `qk_norm_rope`'s
    /// f16 output: `out_base` shifts the output row (0 for the Q scratch; `pos` for the fused
    /// K cache write via the kv_write peephole). `freq_factors` (`rope_dim/2` per-pair angle
    /// divisors — the llama3 `rope_freqs.weight`) selects the `rope_f16_ff` build and binds
    /// before `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f16(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        pos_offset: usize,
        out_base: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self
                    .be
                    .kernel("rope_f16_ff", crate::kernels::rope_f16_ff_spv(), 4, 28);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(ff), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("rope_f16", crate::kernels::rope_f16_spv(), 3, 28);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
        }
    }

    /// Record-once variant of [`Self::rope_f16`]: pos from `params`; `out_base_mul` is the 0/1
    /// multiplier the shader scales by pos (1 -> write cache row pos, 0 -> row 0 of the Q scratch).
    /// `freq_factors` binds after `params` (the `rope_f16_dyn_ff` build).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f16_dyn(
        &self,
        x: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        out_base_mul: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        // [20..24] pos_offset: unused (from params)
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "rope_f16_dyn_ff",
                    crate::kernels::rope_f16_dyn_ff_spv(),
                    5,
                    28,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("rope_f16_dyn", crate::kernels::rope_f16_dyn_spv(), 4, 28);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
        }
    }

    /// `-DKV_BDA` twin of [`Self::rope_f16`]: writes the f16 K cache at `y_addr`. `y` stays bound
    /// at its (last) slot (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f16_at(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        out_base: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[32..36].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "rope_f16_ff_bda",
                    crate::kernels::rope_f16_ff_bda_spv(),
                    4,
                    36,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(ff), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("rope_f16_bda", crate::kernels::rope_f16_bda_spv(), 3, 36);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
        }
    }

    /// `-DKV_BDA` twin of [`Self::rope_f16_dyn`]: writes the f16 K cache at `y_addr` (pos from
    /// `params`). `y` stays bound at its (last) slot (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f16_dyn_at(
        &self,
        x: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        // [20..24] pos_offset: unused (from params)
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[32..36].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "rope_f16_dyn_ff_bda",
                    crate::kernels::rope_f16_dyn_ff_bda_spv(),
                    5,
                    36,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
            None => {
                let k = self.be.kernel(
                    "rope_f16_dyn_bda",
                    crate::kernels::rope_f16_dyn_bda_spv(),
                    4,
                    36,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
        }
    }

    /// `-DKV_BDA` twin of [`Self::qk_norm_rope`]: writes the fused K cache at `y_addr`. `y` stays
    /// bound at its (last) write slot (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_at(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        freq_factors: Option<&dyn Buffer>,
    ) {
        assert_shared_limit("qk_norm_rope_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        // [32..36] kcap: dyn-only, zero here.
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "qk_norm_rope_ff_bda",
                    crate::kernels::qk_norm_rope_ff_bda_spv(),
                    5,
                    44,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(nw),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
            None => {
                let k = self.be.kernel(
                    "qk_norm_rope_bda",
                    crate::kernels::qk_norm_rope_bda_spv(),
                    4,
                    44,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
        }
    }

    /// `-DKV_BDA` twin of [`Self::qk_norm_rope_interleaved`]: writes the fused K cache at `y_addr`.
    /// `y` stays bound at slot 2 (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_interleaved_at(
        &self,
        qg: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        src_stride: usize,
    ) {
        assert_shared_limit("qk_norm_rope_interleaved_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let k = self.be.kernel(
            "qk_norm_rope_interleaved_bda",
            crate::kernels::qk_norm_rope_interleaved_bda_spv(),
            4,
            44,
        );
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[Self::vkb(qg), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    /// `-DKV_BDA` twin of [`Self::qk_norm_rope_dyn`]: writes the fused K cache at `y_addr` (pos from
    /// `params`). `y` stays bound at its (last) write slot (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_dyn_at(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        ff: Option<&dyn Buffer>,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        kcap: usize,
    ) {
        assert_shared_limit("qk_norm_rope_dyn_at", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let k = match ff {
            Some(_) => self.be.kernel(
                "qk_norm_rope_dyn_ff_bda",
                crate::kernels::qk_norm_rope_dyn_ff_bda_spv(),
                6,
                44,
            ),
            None => self.be.kernel(
                "qk_norm_rope_dyn_bda",
                crate::kernels::qk_norm_rope_dyn_bda_spv(),
                5,
                44,
            ),
        };
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        // [20..24] rope_pos: unused (from params)
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(kcap as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        match ff {
            Some(f) => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(f),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
            None => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
        }
    }

    /// `-DKV_BDA` twin of [`Self::qk_norm_rope_interleaved_dyn`]: writes the fused K cache at
    /// `y_addr` (pos from `params`). `y` stays bound at slot 3 (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_interleaved_dyn_at(
        &self,
        qg: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        src_stride: usize,
    ) {
        assert_shared_limit(
            "qk_norm_rope_interleaved_dyn_at",
            "hd",
            hd,
            QK_NORM_ROPE_MAX_HD,
        );
        let k = self.be.kernel(
            "qk_norm_rope_interleaved_dyn_bda",
            crate::kernels::qk_norm_rope_interleaved_dyn_bda_spv(),
            5,
            44,
        );
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        // [20..24] rope_pos: unused (from params)
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qg),
                Self::vkb(nw),
                Self::vkb(params),
                Self::vkb(freqs),
                Self::vkb(y),
            ],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    /// Qwen3 QK-norm + RoPE over `x[rows, nheads, hd]` → `y` at rows `out_base..`. `nw` is the
    /// per-head \[hd\] norm weight. (q: out_base=0; k: out_base=pos so it lands in the cache.)
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        // gemma4 full-attention layers: per-pair RoPE frequency divisors (`Some`); `None` = normal
        // RoPE (qwen3 / gemma3 / gemma4 SWA layers).
        freq_factors: Option<&dyn Buffer>,
    ) {
        assert_shared_limit("qk_norm_rope", "hd", hd, QK_NORM_ROPE_MAX_HD);
        // 36 bytes: the trailing `kcap` (ring row capacity) is dyn-only and stays 0 here — the
        // STATIC fused-K cache write pre-mods its baked `out_base` row in the adapter instead.
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "qk_norm_rope_ff",
                    crate::kernels::qk_norm_rope_ff_spv(),
                    5,
                    36,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(nw),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("qk_norm_rope", crate::kernels::qk_norm_rope_spv(), 4, 36);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
        }
    }

    /// Fused QkNormRope reading from an INTERLEAVED q+g buffer (stride = nh*2*hd per row,
    /// query for head h at offset h*2*hd). Eliminates per-head CopyStrided dispatches for
    /// qwen35 attention layers (768 dispatches on 27B, 204 on 4B).
    pub fn qk_norm_rope_interleaved(
        &self,
        qg: &dyn Buffer, // interleaved q+g [rows, nh*2*hd]
        nw: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        src_stride: usize, // per-row stride in the qg buffer = nh*2*hd
    ) {
        assert_shared_limit("qk_norm_rope_interleaved", "hd", hd, QK_NORM_ROPE_MAX_HD);
        let k = self.be.kernel(
            "qk_norm_rope_interleaved",
            crate::kernels::qk_norm_rope_interleaved_spv(),
            4,
            36,
        );
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[Self::vkb(qg), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    /// Fused QkNormRope reading from interleaved buffer, Dynamic/record-once variant.
    /// Same as qk_norm_rope_interleaved but with USE_PARAMS: pos from SSBO for decode replay.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_interleaved_dyn(
        &self,
        qg: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        src_stride: usize,
    ) {
        assert_shared_limit(
            "qk_norm_rope_interleaved_dyn",
            "hd",
            hd,
            QK_NORM_ROPE_MAX_HD,
        );
        let k = self.be.kernel(
            "qk_norm_rope_interleaved_dyn",
            crate::kernels::qk_norm_rope_interleaved_dyn_spv(),
            5,
            36,
        );
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&0u32.to_ne_bytes()); // unused rope_pos
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qg),
                Self::vkb(nw),
                Self::vkb(params),
                Self::vkb(freqs),
                Self::vkb(y),
            ],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    /// QK-norm + RoPE, pos from `params`. `out_base_mul` = 0 for Q (write to a temp), 1 for K (write
    /// to the cache at row pos).
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_dyn(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        ff: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        // Fused-K cache write only: the cache's ROW capacity — an SWA ring cache writes row
        // `pos % kcap` (identity on a full-context cache). 0 (no modulo) for the Q write.
        kcap: usize,
    ) {
        assert_shared_limit("qk_norm_rope_dyn", "hd", hd, QK_NORM_ROPE_MAX_HD);
        // With freq_factors (gemma4 full-attention layers) `ff` binds at 4, after `freqs`, and the
        // output shifts to 5 — same PC layout either way.
        let k = match ff {
            Some(_) => self.be.kernel(
                "qk_norm_rope_dyn_ff",
                crate::kernels::qk_norm_rope_dyn_ff_spv(),
                6,
                36,
            ),
            None => self.be.kernel(
                "qk_norm_rope_dyn",
                crate::kernels::qk_norm_rope_dyn_spv(),
                5,
                36,
            ),
        };
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        // [20..24] rope_pos: unused (from params)
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(kcap as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        match ff {
            Some(f) => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(f),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
            None => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
        }
    }
}
