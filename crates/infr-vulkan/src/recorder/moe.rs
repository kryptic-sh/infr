//! The `Recorder`'s mixture-of-experts ops: the router top-k and expert-parallel remap, the
//! bucketed expert gather and scatter, and the weighted expert accumulates.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Whether the id-indexed native GEMV (GPU-resident MoE routing) supports this expert format.
    pub fn native_id_supported(dtype: infr_core::DType) -> bool {
        crate::linear::native_id_kernel_name(dtype).is_some()
    }

    /// GPU MoE router top-k for `n_tokens` tokens (one workgroup per token): top-`n_used` over each
    /// token's `logits[n_expert]` → selected expert `ids` + `wts` (per token, `n_used` each), all in
    /// VRAM (no host round-trip). `scale` = routing scale. `gating` (0 = softmax, 1 = sigmoid,
    /// 2 = sqrt(softplus), 3 = softmax_weight) and `norm_w` (renormalize the selected weights to
    /// sum to 1) select the weighting formula — qwen3moe/qwen35moe/diffusion-gemma pass
    /// (softmax, true); llama4 passes (sigmoid, false); zonos3 passes (softmax_weight, false).
    /// Bound-buffer order matters: `dispatch` treats the last `n_out` buffers as writes, so the two
    /// WRITTEN buffers (`ids`, `wts`) must occupy the trailing slots for the hazard tracker to see
    /// the `ids` write; `bias` is read-only.
    ///
    /// Refuses `n_expert` above `MOE_TOPK_MAX_EXPERTS` rather than dispatching a shader that would
    /// run off its routing scratch.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    pub fn moe_topk(
        &self,
        logits: &dyn Buffer,
        ids: &dyn Buffer,
        wts: &dyn Buffer,
        bias: &dyn Buffer,
        n_tokens: usize,
        n_expert: usize,
        n_used: usize,
        scale: f32,
        gating: u32,
        norm_w: bool,
        has_bias: bool,
        n_expert_groups: u32,
        n_expert_groups_used: u32,
        hash_ids: &dyn Buffer,
        hash: bool,
    ) -> Result<()> {
        self.moe_topk_biased(
            None,
            logits,
            ids,
            wts,
            bias,
            n_tokens,
            n_expert,
            n_used,
            scale,
            gating,
            norm_w,
            has_bias,
            n_expert_groups,
            n_expert_groups_used,
            hash_ids,
            hash,
        )
    }

    /// [`Self::moe_topk`] with `Op::MoeFfn`'s router bias `router_b` (`[n_expert]`), which is
    /// added to every logit ahead of the gating (`moe_topk.comp`'s `-DROUTER_BIAS`), so it moves
    /// the weights as well as the selection. `None` is the plain kernel.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    pub fn moe_topk_biased(
        &self,
        router_b: Option<&dyn Buffer>,
        logits: &dyn Buffer,
        ids: &dyn Buffer,
        wts: &dyn Buffer,
        bias: &dyn Buffer,
        n_tokens: usize,
        n_expert: usize,
        n_used: usize,
        scale: f32,
        gating: u32,
        norm_w: bool,
        has_bias: bool,
        n_expert_groups: u32,
        n_expert_groups_used: u32,
        hash_ids: &dyn Buffer,
        hash: bool,
    ) -> Result<()> {
        self.moe_topk_impl(
            router_b,
            logits,
            ids,
            wts,
            None,
            bias,
            n_tokens,
            n_expert,
            n_used,
            scale,
            gating,
            norm_w,
            has_bias,
            n_expert_groups,
            n_expert_groups_used,
            hash_ids,
            hash,
        )
    }

    /// [`Self::moe_topk_biased`] with optional per-expert selection-score output
    /// (`Op::MoeRoute::dst_scores`, `moe_topk.comp`'s `-DWRITE_SCORES`).
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    pub fn moe_topk_biased_scores(
        &self,
        router_b: Option<&dyn Buffer>,
        logits: &dyn Buffer,
        ids: &dyn Buffer,
        wts: &dyn Buffer,
        scores: Option<&dyn Buffer>,
        bias: &dyn Buffer,
        n_tokens: usize,
        n_expert: usize,
        n_used: usize,
        scale: f32,
        gating: u32,
        norm_w: bool,
        has_bias: bool,
        n_expert_groups: u32,
        n_expert_groups_used: u32,
        hash_ids: &dyn Buffer,
        hash: bool,
    ) -> Result<()> {
        self.moe_topk_impl(
            router_b,
            logits,
            ids,
            wts,
            scores,
            bias,
            n_tokens,
            n_expert,
            n_used,
            scale,
            gating,
            norm_w,
            has_bias,
            n_expert_groups,
            n_expert_groups_used,
            hash_ids,
            hash,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    fn moe_topk_impl(
        &self,
        router_b: Option<&dyn Buffer>,
        logits: &dyn Buffer,
        ids: &dyn Buffer,
        wts: &dyn Buffer,
        scores: Option<&dyn Buffer>,
        bias: &dyn Buffer,
        n_tokens: usize,
        n_expert: usize,
        n_used: usize,
        scale: f32,
        gating: u32,
        norm_w: bool,
        has_bias: bool,
        n_expert_groups: u32,
        n_expert_groups_used: u32,
        hash_ids: &dyn Buffer,
        hash: bool,
    ) -> Result<()> {
        if n_expert > MOE_TOPK_MAX_EXPERTS {
            return Err(be(format!(
                "moe_topk: n_expert ({n_expert}) exceeds the GPU router's ceiling of \
                 MOE_TOPK_MAX_EXPERTS ({MOE_TOPK_MAX_EXPERTS}) — moe_topk.comp's ssel_adj scratch \
                 is sized for this many experts and would corrupt routing above it"
            )));
        }
        if n_used > n_expert {
            return Err(be(format!(
                "moe_topk: n_used ({n_used}) exceeds n_expert ({n_expert}) — moe_topk.comp's \
                 per-slot selection scratch holds at most n_expert ids"
            )));
        }
        // Group-limited routing engages at more than one group with at least one kept (the
        // shader's own test). It splits the experts into equal runs of `n_expert / groups`, so a
        // remainder would sit outside every group, and indexes per-group arrays of a fixed size.
        if n_expert_groups > 1 && n_expert_groups_used > 0 {
            if n_expert_groups > MOE_TOPK_MAX_GROUPS {
                return Err(be(format!(
                    "moe_topk: n_expert_groups ({n_expert_groups}) exceeds the GPU router's \
                     ceiling of MOE_TOPK_MAX_GROUPS ({MOE_TOPK_MAX_GROUPS})"
                )));
            }
            if !n_expert.is_multiple_of(n_expert_groups as usize) {
                return Err(be(format!(
                    "moe_topk: n_expert ({n_expert}) is not divisible by n_expert_groups \
                     ({n_expert_groups}) — group-limited routing needs equal expert groups"
                )));
            }
        }
        let (name, spv) = match (router_b.is_some(), scores.is_some()) {
            (false, false) => ("moe_topk", crate::kernels::moe_topk_spv()),
            (true, false) => (
                "moe_topk_router_bias",
                crate::kernels::moe_topk_router_bias_spv(),
            ),
            (false, true) => ("moe_topk_scores", crate::kernels::moe_topk_scores_spv()),
            (true, true) => (
                "moe_topk_router_bias_scores",
                crate::kernels::moe_topk_router_bias_scores_spv(),
            ),
        };
        let mut bufs = vec![Self::vkb(logits), Self::vkb(bias), Self::vkb(hash_ids)];
        bufs.extend(router_b.map(Self::vkb));
        bufs.extend([Self::vkb(ids), Self::vkb(wts)]);
        bufs.extend(scores.map(Self::vkb));
        let n_out = if scores.is_some() { 3 } else { 2 };
        let k = self.be.kernel(name, spv, bufs.len(), 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(n_expert as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&scale.to_ne_bytes());
        push[12..16].copy_from_slice(&gating.to_ne_bytes());
        push[16..20].copy_from_slice(&(norm_w as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(has_bias as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&n_expert_groups.to_ne_bytes());
        push[28..32].copy_from_slice(&n_expert_groups_used.to_ne_bytes());
        push[32..36].copy_from_slice(&(hash as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(k, &bufs, n_out, &push, n_tokens as u32);
        Ok(())
    }

    /// Paged-MoE decode handoff hit-check (`shaders/moe_paged_hit.comp`): check the `n_slots`
    /// routed expert ids in `ids` against the layer's frozen LUT windows at `gate_w` / `up_w` /
    /// `down_w` (word offsets into `tape`), write the expert id-GEMVs' 12-word indirect
    /// dispatch arg block at `args[args_base..]` (zeroed on a miss) and the layer's miss flag at
    /// `miss[miss_slot]`. Bound order is inputs first and the two writes trailing, matching the
    /// shader's bindings and the registry's hazard tracking.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding, push constant and dispatch-grid pair"
    )]
    pub fn moe_paged_hit(
        &self,
        ids: &dyn Buffer,
        tape: &dyn Buffer,
        args: &dyn Buffer,
        miss: &dyn Buffer,
        n_slots: usize,
        n_expert: usize,
        gate_w: u32,
        up_w: u32,
        down_w: u32,
        roles: u32,
        args_base: u32,
        miss_slot: u32,
        gate_grid: [u32; 2],
        up_grid: [u32; 2],
        down_grid: [u32; 2],
    ) {
        // Validate every binding extent before recording anything: the shader indexes
        // `ids[0..n_slots]`, `tape[w..w+n_expert]` for each active role window, the 12-word
        // `args` block at `args_base`, and `miss[miss_slot]`.
        let tape_end = |w: u32| {
            u64::from(w)
                .checked_add(n_expert as u64)
                .and_then(|words| words.checked_mul(4))
        };
        let mut tape_need = tape_end(gate_w)
            .zip(tape_end(down_w))
            .map(|(g, d)| g.max(d));
        if roles >= 3 {
            tape_need = tape_need.zip(tape_end(up_w)).map(|(cur, u)| cur.max(u));
        }
        let ids_need = (n_slots as u64).checked_mul(4);
        let args_need = u64::from(args_base)
            .checked_add(12)
            .and_then(|words| words.checked_mul(4));
        let miss_need = u64::from(miss_slot)
            .checked_add(1)
            .and_then(|words| words.checked_mul(4));
        let (Some(ids_need), Some(tape_need), Some(args_need), Some(miss_need)) =
            (ids_need, tape_need, args_need, miss_need)
        else {
            self.fail(be(format!(
                "moe_paged_hit: n_slots={n_slots}, n_expert={n_expert}, args_base={args_base}, \
                 miss_slot={miss_slot} overflow the bindings' 64-bit byte extents"
            )));
            return;
        };
        for (what, have, need) in [
            ("ids", ids.len_bytes(), ids_need),
            ("tape", tape.len_bytes(), tape_need),
            ("args", args.len_bytes(), args_need),
            ("miss", miss.len_bytes(), miss_need),
        ] {
            if (have as u64) < need {
                self.fail(be(format!(
                    "moe_paged_hit: {what} holds {have} bytes, short of the {need} bytes its \
                     windows reach"
                )));
                return;
            }
        }
        let k = self
            .be
            .kernel("moe_paged_hit", crate::kernels::moe_paged_hit_spv(), 4, 56);
        let mut push = [0u8; 56];
        push[0..4].copy_from_slice(&(n_slots as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_expert as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&gate_w.to_ne_bytes());
        push[12..16].copy_from_slice(&up_w.to_ne_bytes());
        push[16..20].copy_from_slice(&down_w.to_ne_bytes());
        push[20..24].copy_from_slice(&roles.to_ne_bytes());
        push[24..28].copy_from_slice(&args_base.to_ne_bytes());
        push[28..32].copy_from_slice(&miss_slot.to_ne_bytes());
        push[32..36].copy_from_slice(&gate_grid[0].to_ne_bytes());
        push[36..40].copy_from_slice(&gate_grid[1].to_ne_bytes());
        push[40..44].copy_from_slice(&up_grid[0].to_ne_bytes());
        push[44..48].copy_from_slice(&up_grid[1].to_ne_bytes());
        push[48..52].copy_from_slice(&down_grid[0].to_ne_bytes());
        push[52..56].copy_from_slice(&down_grid[1].to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[
                Self::vkb(ids),
                Self::vkb(tape),
                Self::vkb(args),
                Self::vkb(miss),
            ],
            2,
            &push,
            1,
        );
        // The next barrier `sync` records covers the indirect-command read, even one for another
        // pass ahead of the id-GEMVs these arguments are for.
        self.args_unfenced.set(true);
    }

    /// Expert-parallel (multi-GPU EP) band remap: after the replicated router `moe_topk`, rewrite
    /// this rank's copy of the GLOBAL top-k `ids` into LOCAL expert-shard indices for the band
    /// `[lo, hi)` (`id-lo` in-band; `0` out-of-band) and zero the out-of-band `wts`, so THIS rank's
    /// expert GEMVs/GEMMs compute only its owned experts and the weighted combine drops the rest.
    /// `n = rows * n_used` packed (token, slot) assignments. Both buffers are read-modify-write. See
    /// `moe_ep_band_remap.comp` and `Op::MoeFfn`'s `ep_band`.
    pub fn moe_ep_band_remap(
        &self,
        ids: &dyn Buffer,
        wts: &dyn Buffer,
        n: usize,
        lo: u32,
        hi: u32,
    ) {
        let k = self.be.kernel(
            "moe_ep_band_remap",
            crate::kernels::moe_ep_band_remap_spv(),
            2,
            12,
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&lo.to_ne_bytes());
        push[8..12].copy_from_slice(&hi.to_ne_bytes());
        // ids + wts are both read-modify-write — bind both in the WRITE slots (n_out = 2) so the
        // downstream expert GEMVs get a RAW barrier against this rewrite.
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(ids), Self::vkb(wts)],
            2,
            &push,
            n.div_ceil(MOE_EP_BAND_REMAP_WG) as u32,
        );
    }

    /// llama4 weight-before-FFN fallback: in-place per-row scale `y[row*width+i] *= w[row]` —
    /// applied to the gate/up projection OUTPUT (before the activation), exact-equivalent to the
    /// CPU's input-side fold since gate/up are linear (see `Op::MoeFfn`'s `weight_before` doc and
    /// the shader comment). The Silu `weight_before` lowering skips this dispatch and folds the
    /// same multiply into `silu_mul*_weight_before`; this remains for any non-Silu act. `n_rows`/`w`
    /// are at whatever granularity `y` is packed at (small-m: n_slots = rows*n_used; batched:
    /// n_pairs bucket-sorted assignments).
    pub fn moe_weight_scale(&self, y: &dyn Buffer, w: &dyn Buffer, n_rows: usize, width: usize) {
        let k = self.be.kernel(
            "moe_weight_scale",
            crate::kernels::moe_weight_scale_spv(),
            2,
            8,
        );
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n_rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(width as u32).to_ne_bytes());
        // w first, y LAST: dispatch3 hazard-tracks the last n_out buffers as writes — y is the
        // read-modify-write target, so it must sit in the write slot or the downstream activation
        // kernel races the in-place scale (shader bindings match this order).
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(w), Self::vkb(y)],
            1,
            &push,
            ((n_rows * width) as u32).div_ceil(64),
        );
    }

    /// Per-expert input-side weight scale (`Op::MoeFfn::in_scale`): in-place per-row scale
    /// `y[row*width+i] *= scale[ids[row]]`, applied to gate/up GEMM/GEMV outputs before
    /// activation/clamping.
    pub fn moe_id_scale(
        &self,
        y: &dyn Buffer,
        scale: &dyn Buffer,
        ids: &dyn Buffer,
        n_rows: usize,
        width: usize,
    ) {
        let k = self
            .be
            .kernel("moe_id_scale", crate::kernels::moe_id_scale_spv(), 3, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n_rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(width as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(scale), Self::vkb(ids), Self::vkb(y)],
            1,
            &push,
            ((n_rows * width) as u32).div_ceil(64),
        );
    }

    /// MoE bucketing pass 1 (count): tally assignments per expert into `counts` (pre-zeroed).
    pub fn moe_bucket_count(&self, tok_ids: &dyn Buffer, counts: &dyn Buffer, n_pairs: usize) {
        let k = self.be.kernel(
            "moe_bucket_count",
            crate::kernels::moe_bucket_count_spv(),
            2,
            4,
        );
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(tok_ids), Self::vkb(counts)],
            1,
            &(n_pairs as u32).to_ne_bytes(),
            (n_pairs as u32).div_ceil(64),
        );
    }

    /// MoE bucketing pass 2 (scan): exclusive prefix sum `counts → offsets`. The scatter's `fill`
    /// counters are zeroed separately (`rec.zero`) so the clear overlaps the count/scan instead of
    /// riding this 1-lane serial pass.
    pub fn moe_bucket_scan(&self, counts: &dyn Buffer, offsets: &dyn Buffer, n_expert: usize) {
        let k = self.be.kernel(
            "moe_bucket_scan",
            crate::kernels::moe_bucket_scan_spv(),
            2,
            4,
        );
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(counts), Self::vkb(offsets)],
            1,
            &(n_expert as u32).to_ne_bytes(),
            1,
        );
    }

    /// MoE bucketing pass 3 (scatter): group token rows + weights by expert into `bucket_rows` /
    /// `bucket_wts` (each expert's run starts at `offsets[e]`). `dscale`, when given, is a
    /// per-expert weight (diffusion-gemma's `ffn_down_exps.scale`) baked into `bucket_wts` at
    /// scatter time — the scatter already has the expert id (`e`) in hand to index it, so this
    /// is a free multiply here vs. a separate post-GEMM pass, and `moe_scatter_reduce` needs no
    /// changes at all (it just sums already-scaled weights). Equivalent to the per-token path's
    /// `moe_accumulate_scaled` since the scale is linear in the down output.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn moe_bucket_scatter(
        &self,
        tok_ids: &dyn Buffer,
        tok_wts: &dyn Buffer,
        offsets: &dyn Buffer,
        fill: &dyn Buffer,
        bucket_rows: &dyn Buffer,
        bucket_wts: &dyn Buffer,
        inv_pos: &dyn Buffer,
        dscale: Option<&dyn Buffer>,
        n_pairs: usize,
        n_used: usize,
    ) {
        let (name, spv): (_, _) = match dscale {
            Some(_) => (
                "moe_bucket_scatter_scaled",
                crate::kernels::moe_bucket_scatter_scaled_spv(),
            ),
            None => (
                "moe_bucket_scatter",
                crate::kernels::moe_bucket_scatter_spv(),
            ),
        };
        let nb = if dscale.is_some() { 8 } else { 7 };
        let k = self.be.kernel(name, spv, nb, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n_pairs as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        let mut bufs = vec![Self::vkb(tok_ids), Self::vkb(tok_wts), Self::vkb(offsets)];
        if let Some(ds) = dscale {
            bufs.push(Self::vkb(ds));
        }
        bufs.extend_from_slice(&[
            Self::vkb(fill),
            Self::vkb(bucket_rows),
            Self::vkb(bucket_wts),
            Self::vkb(inv_pos),
        ]);
        self.neutral();
        self.dispatch_wide(k, &bufs, 4, &push, (n_pairs as u32).div_ceil(64));
    }

    /// Fused gather+quant for the batched MoE pipeline: quantize `n_slots` BUCKET rows (each
    /// reading its source token row via `bucket_rows`) straight into the packed expert-grouped
    /// layout — one dispatch replaces the per-expert gather and per-expert quant stages.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn quant_q8_gather(
        &self,
        a: &dyn Buffer,
        bucket_rows: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n_slots: usize,
        k_dim: usize,
    ) {
        self.quant_q8_gather_with(a, bucket_rows, qa, dact, sact, None, n_slots, k_dim);
    }

    /// [`Self::quant_q8_gather`], on the outlier quantizer (`quant_q8.comp`'s `-DHI` build) when
    /// `hres` is given: a block whose largest activation stands over `QUANT_Q8_HI_RATIO` times
    /// above the rest carries its remainder and lane there (`[n_slots, k_dim/32]` `vec2`, 8 bytes
    /// a block, written for such blocks only) and is marked by the sign bit of its `dact`, which
    /// therefore only [`Self::matmul_mmq_experts_with`] can read. `None` is the plain build.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn quant_q8_gather_with(
        &self,
        a: &dyn Buffer,
        bucket_rows: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        hres: Option<&dyn Buffer>,
        n_slots: usize,
        k_dim: usize,
    ) {
        let (name, spv) = match hres {
            None => ("quant_q8_gather", crate::kernels::quant_q8_gather_spv()),
            Some(_) => (
                "quant_q8_gather_hi",
                crate::kernels::quant_q8_gather_hi_spv(),
            ),
        };
        // `hres` last when given; the plain build binds the first five (no allocation per call).
        let all = [
            Self::vkb(a),
            Self::vkb(bucket_rows),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
            Self::vkb(hres.unwrap_or(sact)),
        ];
        let bufs = &all[..5 + usize::from(hres.is_some())];
        let params = self.quant_q8_params();
        let blocks_per_wg = (params.sg * params.warps) as usize / 32;
        let kq = self.be.kernel_params(name, spv, bufs.len(), 12, params);
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&(n_slots as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k_dim as u32).to_ne_bytes());
        p[8..12].copy_from_slice(&32u32.to_ne_bytes());
        self.rounds_tail(
            Rounds::ActInt8(if hres.is_some() { Q8_OUTLIER } else { Q8_PLAIN }),
            Outputs {
                full: 0,
                rounded: 3 + usize::from(hres.is_some()),
            },
        );
        self.dispatch_wide(
            kq,
            bufs,
            bufs.len() - 2,
            &p,
            (n_slots * (k_dim / 32)).div_ceil(blocks_per_wg) as u32,
        );
    }

    /// The x workgroup count of the expert GEMM `name` ([`expert_grid_x`] at this device's
    /// `maxComputeWorkGroupCount[0]`, `KernelLimits::workgroup_count`), or `None` once the
    /// refusal is kept for finishing the recorder to return: the dispatch is not recorded, and the
    /// open command buffer never runs. An `n` that is not a whole number of `bn`-column tiles is
    /// refused too: the grid would cover only the whole tiles (none at all below one tile), and
    /// the columns past them would keep whatever the output buffer held.
    pub(super) fn expert_grid_x_or_refuse(
        &self,
        name: &str,
        dtype: infr_core::DType,
        rows: usize,
        bm: usize,
        n: usize,
        bn: usize,
    ) -> Option<u32> {
        if !n.is_multiple_of(bn) {
            self.fail(be(format!(
                "vulkan recorder: batched-MoE expert GEMM {name} ({dtype:?}) covers its output \
                 width in whole {bn}-column tiles, and n={n} is not a multiple of {bn}"
            )));
            return None;
        }
        let max_x = self.be.kernel_limits().workgroup_count[0];
        match expert_grid_x(rows, bm, n, bn, max_x) {
            Ok(gx) => Some(gx),
            Err(gx) => {
                self.fail(be(format!(
                    "vulkan recorder: batched-MoE expert GEMM {name} (rows={rows}, n={n}, \
                     {dtype:?}) needs {gx} workgroups in one grid dimension, past this device's \
                     maxComputeWorkGroupCount[0] of {max_x} — run prefill in smaller batches (a \
                     smaller INFR_UBATCH)"
                )));
                None
            }
        }
    }

    /// Batched-MoE epilogue: `dst[t] = Σ_s bucket_wts[p]·y_all[p]` over the token's `n_used`
    /// assignments (p = inv_pos[t·n_used+s]) — fixed slot order, deterministic, no atomics, and
    /// dst is written directly (no zero + per-expert accumulate passes). `prescaled` (llama4's
    /// weight-before-FFN): `bucket_wts` was already folded into the packed activations upstream
    /// (`moe_weight_scale`) — sum `y_all` unweighted instead of multiplying by `bucket_wts` again.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn moe_scatter_reduce(
        &self,
        y_all: &dyn Buffer,
        bucket_wts: &dyn Buffer,
        inv_pos: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        ne: usize,
        n_used: usize,
        prescaled: bool,
    ) {
        let k = self.be.kernel(
            "moe_scatter_reduce",
            crate::kernels::moe_scatter_reduce_spv(),
            4,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(prescaled as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(y_all),
                Self::vkb(bucket_wts),
                Self::vkb(inv_pos),
                Self::vkb(dst),
            ],
            1,
            &push,
            ((rows * ne) as u32).div_ceil(64),
        );
    }

    /// Like [`Self::moe_scatter_reduce`], with a residual epilogue (`-DUSE_RES`):
    /// `dst = (dst_is_a ? acc + res : res + acc)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant"
    )]
    pub fn moe_scatter_reduce_res(
        &self,
        y_all: &dyn Buffer,
        bucket_wts: &dyn Buffer,
        inv_pos: &dyn Buffer,
        residual: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        ne: usize,
        n_used: usize,
        prescaled: bool,
        dst_is_a: bool,
    ) {
        let k = self.be.kernel(
            "moe_scatter_reduce_res",
            crate::kernels::moe_scatter_reduce_res_spv(),
            5,
            20,
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(prescaled as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(dst_is_a as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(y_all),
                Self::vkb(bucket_wts),
                Self::vkb(inv_pos),
                Self::vkb(residual),
                Self::vkb(dst),
            ],
            1,
            &push,
            ((rows * ne) as u32).div_ceil(64),
        );
    }

    /// Weighted accumulate of all selected experts' down outputs into `dst`:
    /// `dst[row*ne+i] = Σ_slot wts[row*n_used+slot] * down[(row*n_used+slot)*ne + i]`. Folds the
    /// per-expert axpys into one op. `rows` widens this to independent tokens via grid.y (the MoE
    /// small-m fast path — see `small_m_ffn` in adapter/lower/moe/small_m.rs); `rows == 1` is the
    /// original decode call. `prescaled` (llama4's weight-before-FFN): `wts` was already folded
    /// into the gate/up activations upstream (`moe_weight_scale`) — sum `down` unweighted instead
    /// of multiplying by `wts` again.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    pub fn moe_accumulate(
        &self,
        down: &dyn Buffer,
        wts: &dyn Buffer,
        hidden: &dyn Buffer,
        ne: usize,
        n_used: usize,
        rows: usize,
        prescaled: bool,
    ) {
        let k = self.be.kernel(
            "moe_accumulate",
            crate::kernels::moe_accumulate_spv(),
            3,
            12,
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(prescaled as u32).to_ne_bytes());
        self.neutral();
        self.dispatch3(
            k,
            &[Self::vkb(down), Self::vkb(wts), Self::vkb(hidden)],
            1,
            &push,
            (ne as u32).div_ceil(256),
            rows as u32,
            1,
        );
    }

    /// Like [`Self::moe_accumulate`], with a residual epilogue (`-DUSE_RES`):
    /// `dst = (dst_is_a ? acc + res : res + acc)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    pub fn moe_accumulate_res(
        &self,
        down: &dyn Buffer,
        wts: &dyn Buffer,
        residual: &dyn Buffer,
        hidden: &dyn Buffer,
        ne: usize,
        n_used: usize,
        rows: usize,
        prescaled: bool,
        dst_is_a: bool,
    ) {
        let k = self.be.kernel(
            "moe_accumulate_res",
            crate::kernels::moe_accumulate_res_spv(),
            4,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(prescaled as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(dst_is_a as u32).to_ne_bytes());
        self.neutral();
        self.dispatch3(
            k,
            &[
                Self::vkb(down),
                Self::vkb(wts),
                Self::vkb(residual),
                Self::vkb(hidden),
            ],
            1,
            &push,
            (ne as u32).div_ceil(256),
            rows as u32,
            1,
        );
    }

    /// Like [`Self::moe_accumulate_scaled`], with a residual epilogue (`-DUSE_RES`):
    /// `dst = (dst_is_a ? acc + res : res + acc)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    pub fn moe_accumulate_scaled_res(
        &self,
        down: &dyn Buffer,
        wts: &dyn Buffer,
        ids: &dyn Buffer,
        dscale: &dyn Buffer,
        residual: &dyn Buffer,
        hidden: &dyn Buffer,
        ne: usize,
        n_used: usize,
        rows: usize,
        dst_is_a: bool,
    ) {
        let k = self.be.kernel(
            "moe_accumulate_scaled_res",
            crate::kernels::moe_accumulate_scaled_res_spv(),
            6,
            12,
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(dst_is_a as u32).to_ne_bytes());
        self.neutral();
        self.dispatch3(
            k,
            &[
                Self::vkb(down),
                Self::vkb(wts),
                Self::vkb(ids),
                Self::vkb(dscale),
                Self::vkb(residual),
                Self::vkb(hidden),
            ],
            1,
            &push,
            (ne as u32).div_ceil(256),
            rows as u32,
            1,
        );
    }

    /// `acc += wts[slot] * x` (indexed axpy) — the scale is read from a GPU buffer (the on-GPU router
    /// weights), so the weighted MoE expert accumulate needs no host scale.
    pub fn add_scaled_id(
        &self,
        x: &dyn Buffer,
        wts: &dyn Buffer,
        slot: usize,
        acc: &dyn Buffer,
        n: usize,
    ) {
        let k = self
            .be
            .kernel("add_scaled_id", crate::kernels::add_scaled_id_spv(), 3, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(slot as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(wts), Self::vkb(acc)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Shared-expert combine: `dst[r,c] = moe[r,c] + (gate ? sigmoid(gate[r]) : 1) * shexp[r,c]`
    /// over `total = rows*n` elements — `gate` is a length-`rows` buffer (one raw pre-sigmoid logit
    /// per row), broadcast across each row's `n` columns. An optional residual add folds the
    /// following `Add` into the epilogue in the absorbed Add's operand order (`dst_is_a`). See
    /// `Op::MoeSharedExpertAdd`'s doc.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    pub fn moe_shared_expert_add(
        &self,
        moe: &dyn Buffer,
        shexp: &dyn Buffer,
        gate: Option<&dyn Buffer>,
        residual: Option<(&dyn Buffer, bool)>,
        dst: &dyn Buffer,
        rows: usize,
        n: usize,
    ) -> Result<()> {
        let total = (rows * n) as u32;
        let gate_buf = match gate {
            Some(g) => g,
            None => self.be.unused_binding()?,
        };
        let (res_buf, dst_is_a) = match residual {
            Some((r, is_a)) => (r, is_a),
            None => (self.be.unused_binding()?, false),
        };
        let flags = u32::from(gate.is_some())
            | (u32::from(residual.is_some()) << 1)
            | (u32::from(dst_is_a) << 2);
        let k = self.be.kernel(
            "moe_shared_expert_add",
            crate::kernels::moe_shared_expert_add_spv(),
            5,
            12,
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&total.to_ne_bytes());
        push[8..12].copy_from_slice(&flags.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(moe),
                Self::vkb(shexp),
                Self::vkb(gate_buf),
                Self::vkb(res_buf),
                Self::vkb(dst),
            ],
            1,
            &push,
            total.div_ceil(64),
        );
        Ok(())
    }

    /// Like [`Self::moe_accumulate`], but scales each selected expert's down output by a per-expert
    /// weight BEFORE the weighted sum: `hidden[row*ne+i] += sum_slot wts[row*n_used+slot] *
    /// dscale[ids[row*n_used+slot]] * down[(row*n_used+slot)*ne+i]` (diffusion-gemma
    /// `ffn_down_exps.scale`). `ids` is the same expert-id buffer `moe_topk` filled. `rows` widens
    /// this to independent tokens via grid.y (the MoE small-m fast path); `rows == 1` is the
    /// original per-token call.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per binding and push constant, and what sizes the grid"
    )]
    pub fn moe_accumulate_scaled(
        &self,
        down: &dyn Buffer,
        wts: &dyn Buffer,
        ids: &dyn Buffer,
        dscale: &dyn Buffer,
        hidden: &dyn Buffer,
        ne: usize,
        n_used: usize,
        rows: usize,
    ) {
        let k = self.be.kernel(
            "moe_accumulate_scaled",
            crate::kernels::moe_accumulate_scaled_spv(),
            5,
            8,
        );
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        self.neutral();
        self.dispatch3(
            k,
            &[
                Self::vkb(down),
                Self::vkb(wts),
                Self::vkb(ids),
                Self::vkb(dscale),
                Self::vkb(hidden),
            ],
            1,
            &push,
            (ne as u32).div_ceil(256),
            rows as u32,
            1,
        );
    }
}
