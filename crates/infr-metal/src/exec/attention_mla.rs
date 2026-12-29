//! `run_op`'s arms for MLA and the DeepSeek V4 indexer and compressor.

use super::*;

/// Capacity of `mla_f16kv_one`'s `float q_full[]` — the absorbed+roped query, `kv_lora_rank +
/// qk_rope_dim` wide.
///
/// MIRRORS `constant constexpr uint MLA_MAX_KEY_LEN` in `shaders/attention.metal`. The kernel
/// cannot reject a dispatch that does not fit, so the `Op::Mla` arm checks it here;
/// `mla_shader_bounds_match_host` parses the shader source and fails if the two ever drift.
pub const MLA_MAX_KEY_LEN: u32 = 576;

/// Capacity of `mla_f16kv_one`'s `float vacc[]` — the V accumulator, `kv_lora_rank` wide.
/// MIRRORS `constant constexpr uint MLA_MAX_KV_LORA_RANK` in `shaders/attention.metal`; see
/// [`MLA_MAX_KEY_LEN`].
pub const MLA_MAX_KV_LORA_RANK: u32 = 512;

impl MetalBackend {
    pub(super) fn mla(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows,
            mut kv_len,
            n_head,
            q_head_dim,
            kv_lora_rank,
            qk_nope_dim,
            qk_rope_dim,
            v_head_dim,
            scale,
            mask,
            mut pos,
            theta,
            freq_factors,
            key_bias,
            sinks,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::Mla` here");
        };
        if let (Some(dp), 1) = (r.dynpos, rows) {
            pos = dp;
            kv_len = dp + 1;
        }
        if let Some(b) = key_bias {
            infr_core::graph::check_score_bias(g, b, rows, kv_len, "Op::Mla key_bias")
                .map_err(Error::Unsupported)?;
        }
        if let Some(sk) = sinks
            && g.desc(sk).numel() < n_head as usize
        {
            return Err(Error::Backend(format!(
                "metal Op::Mla: sinks length {} < n_head {n_head}",
                g.desc(sk).numel()
            )));
        }
        // MLA attention (DeepSeek V2/V3 absorbed form), ported from the Vulkan mla.comp:
        // the kernel reads the K cache in its native f16 (`device const half*`, one half per
        // element — the Metal layout, not Vulkan's u32-packed-pair), so an f16 cache is
        // required here just as it is there. One thread per (token, head) does absorption,
        // internal rope, two-pass SDPA and the wv_b output projection. `freq_factors`
        // (YaRN divisors) selects the `mla_f16kv_ff` twin, which divides its q_pe angle by
        // the bound per-pair divisor.
        if g.desc(k_cache).dtype != DType::F16 {
            return Err(Error::Unsupported(
                "metal Op::Mla: f16 KV cache required (kernel reads the cache as f16 \
                 halves — no unpacked/dense path yet)"
                    .into(),
            ));
        }
        // `mla_f16kv_one` keeps the absorbed query and the V accumulator in FIXED-size
        // private arrays, and an MSL array write past its end is undefined — corrupted
        // neighbouring stack slots, not a fault. The kernel cannot refuse the work; this
        // is the last place that can, and it still has the dims to name.
        if kv_lora_rank + qk_rope_dim > MLA_MAX_KEY_LEN || kv_lora_rank > MLA_MAX_KV_LORA_RANK {
            return Err(Error::Unsupported(format!(
                "metal Op::Mla: dims exceed mla_f16kv's fixed scratch arrays — \
                 kv_lora_rank {kv_lora_rank} + qk_rope_dim {qk_rope_dim} = key_len {} \
                 (max {MLA_MAX_KEY_LEN}), kv_lora_rank max {MLA_MAX_KV_LORA_RANK}",
                kv_lora_rank + qk_rope_dim
            )));
        }
        let key_len = (kv_lora_rank + qk_rope_dim) as usize;
        let cache_cap_rows = (g.desc(k_cache).numel() / key_len.max(1)) as u32;
        // `canvas_lo` rides its own params field rather than sharing `window`: the kernel's
        // causal arm reads `window` too (a causal mask with a window narrows `lo`), so one
        // repurposed slot could not carry both meanings.
        let (mask_type, window, canvas_lo) = match mask {
            infr_core::graph::AttnMask::Causal => (0u32, 0u32, 0u32),
            infr_core::graph::AttnMask::SlidingWindow(w) => (1u32, w as u32, 0u32),
            infr_core::graph::AttnMask::Canvas { lo } => (2u32, 0u32, lo as u32),
            infr_core::graph::AttnMask::BidirectionalSwa(_)
            | infr_core::graph::AttnMask::BidirectionalLeftWindow(_)
            | infr_core::graph::AttnMask::BidirectionalAlibi { .. } => {
                return Err(Error::Unsupported(format!(
                    "metal Op::Mla: mask {mask:?} is not supported"
                )));
            }
        };
        let bq = self.ensure_device(r, q)?;
        let bcache = metal_buf(
            bindings
                .get(k_cache)
                .expect("metal backend: unbound KV cache"),
        );
        let bwk = self.weight_buf(wk_b, CacheUse::NonLinear, g, bindings)?;
        let bwv = self.weight_buf(wv_b, CacheUse::NonLinear, g, bindings)?;
        let bff = freq_factors.map(|f| self.ensure_device(r, f)).transpose()?;
        // deepseek32's `[rows, kv_len]` additive top-k score mask (`Op::TopkMask`'s
        // output); `None` on deepseek2, which keeps the exact kernel it always took.
        let bkb = key_bias.map(|b| self.ensure_device(r, b)).transpose()?;
        let bsk = sinks
            .map(|sk| self.weight_buf(sk, CacheUse::NonLinear, g, bindings))
            .transpose()?;
        let brf = (theta != 0.0 && qk_rope_dim > 0)
            .then(|| self.rope_freq_table(theta, qk_rope_dim as usize))
            .transpose()?;
        let out_elems = rows
            .checked_mul(n_head)
            .and_then(|v| v.checked_mul(v_head_dim))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::Mla: output shape overflow ({rows} x {n_head} x {v_head_dim})"
                ))
            })? as usize;
        let bd = self.dev_dst(r, dst, out_elems)?;
        // MlaParams, byte layout mirrored from `MlaParams` in `shaders/attention.metal`.
        let mut p = rows.to_ne_bytes().to_vec();
        p.extend_from_slice(&kv_len.to_ne_bytes());
        p.extend_from_slice(&n_head.to_ne_bytes());
        p.extend_from_slice(&q_head_dim.to_ne_bytes());
        p.extend_from_slice(&kv_lora_rank.to_ne_bytes());
        p.extend_from_slice(&qk_nope_dim.to_ne_bytes());
        p.extend_from_slice(&qk_rope_dim.to_ne_bytes());
        p.extend_from_slice(&v_head_dim.to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        p.extend_from_slice(&pos.to_ne_bytes());
        p.extend_from_slice(&mask_type.to_ne_bytes());
        p.extend_from_slice(&window.to_ne_bytes());
        p.extend_from_slice(&theta.to_ne_bytes());
        p.extend_from_slice(&cache_cap_rows.to_ne_bytes());
        p.extend_from_slice(&canvas_lo.to_ne_bytes());
        p.extend_from_slice(&u32::from(bsk.is_some()).to_ne_bytes());
        let posbuf = r.posbuf.clone();
        if posbuf.is_some() && (rows != 1 || mask_type == 2) {
            return Err(Error::Unsupported(
                "metal Op::Mla: decode-replay tape requires rows == 1 and causal/SWA mask".into(),
            ));
        }
        let pso = match (bff.is_some(), bkb.is_some(), posbuf.is_some()) {
            (false, false, false) => self.pipelines.get("mla_f16kv")?,
            (true, false, false) => self.pipelines.get("mla_f16kv_ff")?,
            (false, true, false) => self.pipelines.get("mla_f16kv_bias")?,
            (true, true, false) => self.pipelines.get("mla_f16kv_ff_bias")?,
            (false, false, true) => self.pipelines.get("mla_f16kv_dyn")?,
            (true, false, true) => self.pipelines.get("mla_f16kv_ff_dyn")?,
            (false, true, true) => self.pipelines.get("mla_f16kv_bias_dyn")?,
            (true, true, true) => self.pipelines.get("mla_f16kv_ff_bias_dyn")?,
        };
        let threads = (rows as usize) * (n_head as usize);
        let mut bufs: Vec<&MtlBuffer> = vec![
            bq.as_ref(),
            &bcache.raw,
            bwk.as_ref(),
            bwv.as_ref(),
            bd.as_ref(),
        ];
        // ff (if any), kbias (if any), sinks (always bound — reuses `bq` when unused), rf
        // (always bound — reuses `bq` when unroped), then posb (when recording a replay tape)
        // after dst, matching the buffer indices each `mla_f16kv*` entry point declares.
        if let Some(bff) = &bff {
            bufs.push(bff.as_ref());
        }
        if let Some(bkb) = &bkb {
            bufs.push(bkb.as_ref());
        }
        bufs.push(bsk.as_deref().unwrap_or_else(|| bq.as_ref()));
        bufs.push(brf.as_deref().unwrap_or_else(|| bq.as_ref()));
        if let Some(pb) = &posbuf {
            bufs.push(pb);
        }
        self.encode_tg_w(r, &pso, &bufs, 1 << 4, &p, threads, 0);
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn lightning_indexer(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::LightningIndexer {
            q,
            k_cache,
            weights,
            dst,
            rows,
            mut kv_len,
            n_head,
            head_dim,
            top_k,
            scale,
            mut pos,
            block_ratio,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::LightningIndexer` here");
        };
        if block_ratio == 0 {
            return Err(Error::Unsupported(
                "metal Op::LightningIndexer: block_ratio 0 — a key covers at least one \
                 position"
                    .into(),
            ));
        }
        if g.desc(k_cache).dtype != DType::F16 {
            return Err(Error::Unsupported(
                "metal Op::LightningIndexer: f16 indexer KV cache required (kernel reads \
                 the cache as f16 halves — no unpacked/dense path yet)"
                    .into(),
            ));
        }
        let cap_rows = (g.desc(k_cache).numel() / (head_dim as usize).max(1)) as u32;
        let posbuf = r.posbuf.clone();
        if let (Some(dp), 1) = (r.dynpos, rows) {
            pos = dp;
            if block_ratio == 1 {
                kv_len = (dp + 1).min(cap_rows);
            }
        }
        if posbuf.is_some() {
            kv_len = cap_rows;
        }
        if kv_len == 0 || top_k == 0 {
            return Err(Error::Unsupported(format!(
                "metal Op::LightningIndexer: kv_len {kv_len} / top_k {top_k} — an \
                 indexer over no keys selects nothing; the caller skips it (and its \
                 TopkMask)"
            )));
        }
        if top_k > kv_len {
            return Err(Error::Unsupported(format!(
                "metal Op::LightningIndexer: top_k {top_k} exceeds kv_len {kv_len} — \
                 there are not that many keys to name"
            )));
        }
        if cap_rows < kv_len {
            return Err(Error::Unsupported(format!(
                "metal Op::LightningIndexer: indexer cache holds {cap_rows} rows but \
                 kv_len is {kv_len} — a wrapped indexer cache has already lost keys this \
                 op must score"
            )));
        }
        let bq = self.ensure_device(r, q)?;
        let bw = self.ensure_device(r, weights)?;
        let bcache = metal_buf(
            bindings
                .get(k_cache)
                .expect("metal backend: unbound indexer KV cache"),
        );
        // Score scratch — the `[n_kv, n_tokens]` tensor llama.cpp materializes too. Phase 1
        // fills every slot the row reads before phase 2 reads any of them.
        let bs = self.scratch_buf((rows as usize) * (kv_len as usize), 23)?;
        let bd = self.dev_dst(r, dst, (rows as usize) * (top_k as usize))?;
        // LidxParams, byte layout mirrored from recorder.lightning_indexer's push constant.
        let mut p = rows.to_ne_bytes().to_vec();
        p.extend_from_slice(&kv_len.to_ne_bytes());
        p.extend_from_slice(&n_head.to_ne_bytes());
        p.extend_from_slice(&head_dim.to_ne_bytes());
        p.extend_from_slice(&top_k.to_ne_bytes());
        p.extend_from_slice(&scale.to_ne_bytes());
        p.extend_from_slice(&pos.to_ne_bytes());
        p.extend_from_slice(&block_ratio.to_ne_bytes());
        let pso = if posbuf.is_some() {
            self.pipelines.get("lightning_indexer_f16kv_dyn")?
        } else {
            self.pipelines.get("lightning_indexer_f16kv")?
        };
        let mut bufs: Vec<&MtlBuffer> = vec![
            bq.as_ref(),
            &bcache.raw,
            bw.as_ref(),
            bs.as_ref(),
            bd.as_ref(),
        ];
        if let Some(pb) = &posbuf {
            bufs.push(pb);
        }
        // ONE threadgroup per row — the kernel reads its row from
        // `threadgroup_position_in_grid`, so the thread count must be an exact multiple of
        // the width actually launched. Metal clamps a requested width to the pipeline's
        // `maxTotalThreadsPerThreadgroup`, so ask the pipeline first instead of assuming
        // 256 and silently getting two threadgroups per row on a device that caps lower.
        let tgw = 256
            .min(pso.max_total_threads_per_threadgroup() as usize)
            .max(1);
        // scratch (3) and dst (4) are the writes.
        self.encode_tg_w(
            r,
            &pso,
            &bufs,
            (1 << 3) | (1 << 4),
            &p,
            (rows as usize) * tgw,
            tgw,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn lightning_indexer_cand(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::LightningIndexerCand {
            q,
            k_cache,
            weights,
            dst,
            cand_src,
            cand_dst,
            rows,
            mut kv_len,
            n_head,
            head_dim,
            top_k,
            cand_block_size,
            cand_top_k,
            scale,
            mut pos,
            block_ratio,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::LightningIndexerCand` here");
        };
        if block_ratio == 0 {
            return Err(Error::Unsupported(
                "metal Op::LightningIndexerCand: block_ratio 0 — a key covers at least one \
                 position"
                    .into(),
            ));
        }
        if g.desc(k_cache).dtype != DType::F16 {
            return Err(Error::Unsupported(
                "metal Op::LightningIndexerCand: f16 indexer KV cache required".into(),
            ));
        }
        let cap_rows = (g.desc(k_cache).numel() / (head_dim as usize).max(1)) as u32;
        let posbuf = r.posbuf.clone();
        if let (Some(dp), 1) = (r.dynpos, rows) {
            pos = dp;
            if block_ratio == 1 {
                kv_len = (dp + 1).min(cap_rows);
            }
        }
        if posbuf.is_some() {
            kv_len = cap_rows;
        }
        if kv_len == 0 || top_k == 0 {
            return Err(Error::Unsupported(format!(
                "metal Op::LightningIndexerCand: kv_len {kv_len} / top_k {top_k} — an indexer \
                 over no keys selects nothing"
            )));
        }
        if top_k > kv_len {
            return Err(Error::Unsupported(format!(
                "metal Op::LightningIndexerCand: top_k {top_k} exceeds kv_len {kv_len}"
            )));
        }
        if cand_block_size == 0 || cand_top_k == 0 {
            return Err(Error::Unsupported(format!(
                "metal Op::LightningIndexerCand: cand_block_size ({cand_block_size}) and \
                 cand_top_k ({cand_top_k}) must be >= 1"
            )));
        }
        if cand_src.is_some() == cand_dst.is_some() {
            return Err(Error::Unsupported(
                "metal Op::LightningIndexerCand: exactly one of cand_src or cand_dst must be Some"
                    .into(),
            ));
        }
        if cand_src == Some(dst) || cand_dst == Some(dst) {
            return Err(Error::Backend(
                "metal Op::LightningIndexerCand: dst must not alias cand_src or cand_dst".into(),
            ));
        }
        let n_blk = kv_len.div_ceil(cand_block_size);
        if cand_top_k > n_blk {
            return Err(Error::Unsupported(format!(
                "metal Op::LightningIndexerCand: cand_top_k ({cand_top_k}) exceeds block count \
                 {n_blk}"
            )));
        }
        cand_top_k.checked_mul(cand_block_size).ok_or_else(|| {
            Error::Unsupported(format!(
                "metal Op::LightningIndexerCand: cand_top_k ({cand_top_k}) * cand_block_size \
                 ({cand_block_size}) overflows u32"
            ))
        })?;
        let score_elems = rows.checked_mul(kv_len).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::LightningIndexerCand: score scratch overflow ({rows} x {kv_len})"
            ))
        })? as usize;
        let dst_elems = rows.checked_mul(top_k).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::LightningIndexerCand: dst overflow ({rows} x {top_k})"
            ))
        })? as usize;
        let cand_elems = rows.checked_mul(cand_top_k).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::LightningIndexerCand: cand overflow ({rows} x {cand_top_k})"
            ))
        })? as usize;
        let bmax_elems = rows.checked_mul(n_blk).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::LightningIndexerCand: bmax scratch overflow ({rows} x {n_blk})"
            ))
        })? as usize;
        rows.checked_mul(n_head)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::LightningIndexerCand: q overflow ({rows} x {n_head} x {head_dim})"
                ))
            })?;
        let cap_rows = (g.desc(k_cache).numel() / (head_dim as usize).max(1)) as u32;
        if cap_rows < kv_len {
            return Err(Error::Unsupported(format!(
                "metal Op::LightningIndexerCand: indexer cache holds {cap_rows} rows but kv_len \
                 is {kv_len}"
            )));
        }
        let bq = self.ensure_device(r, q)?;
        let bw = self.ensure_device(r, weights)?;
        let bcache = metal_buf(bindings.get(k_cache).ok_or_else(|| {
            Error::Backend("metal Op::LightningIndexerCand: unbound indexer KV cache".into())
        })?);
        let bs = self.scratch_buf(score_elems, 23)?;
        let bd = self.dev_dst(r, dst, dst_elems)?;
        let mut p = Vec::with_capacity(40);
        for w in [
            rows,
            kv_len,
            n_head,
            head_dim,
            top_k,
            scale.to_bits(),
            pos,
            block_ratio,
            cand_block_size,
            cand_top_k,
        ] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        if let Some(cdst) = cand_dst {
            if g.desc(cdst).numel() < cand_elems {
                return Err(Error::Backend(format!(
                    "metal Op::LightningIndexerCand: cand_dst holds {} entries, need {cand_elems}",
                    g.desc(cdst).numel()
                )));
            }
            let bm = self.scratch_buf(bmax_elems, 25)?;
            let bcd = self.dev_dst(r, cdst, cand_elems)?;
            let pso = if posbuf.is_some() {
                self.pipelines.get("lightning_indexer_cand_dst_f16kv_dyn")?
            } else {
                self.pipelines.get("lightning_indexer_cand_dst_f16kv")?
            };
            let tgw = 256
                .min(pso.max_total_threads_per_threadgroup() as usize)
                .max(1);
            let grid = (rows as usize).checked_mul(tgw).ok_or_else(|| {
                Error::Backend("metal Op::LightningIndexerCand: grid overflow".into())
            })?;
            let mut bufs: Vec<&MtlBuffer> = vec![
                bq.as_ref(),
                &bcache.raw,
                bw.as_ref(),
                bs.as_ref(),
                bm.as_ref(),
                bd.as_ref(),
                bcd.as_ref(),
            ];
            if let Some(pb) = &posbuf {
                bufs.push(pb);
            }
            self.encode_tg_w(
                r,
                &pso,
                &bufs,
                (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6),
                &p,
                grid,
                tgw,
            );
            r.loc[cdst.0 as usize] = Loc::Device;
        } else {
            let csrc = cand_src.expect("checked above");
            if g.desc(csrc).numel() < cand_elems {
                return Err(Error::Backend(format!(
                    "metal Op::LightningIndexerCand: cand_src holds {} entries, need {cand_elems}",
                    g.desc(csrc).numel()
                )));
            }
            let bcs = self.ensure_device_i32(r, g, bindings, csrc)?;
            let pso = if posbuf.is_some() {
                self.pipelines.get("lightning_indexer_cand_src_f16kv_dyn")?
            } else {
                self.pipelines.get("lightning_indexer_cand_src_f16kv")?
            };
            let tgw = 256
                .min(pso.max_total_threads_per_threadgroup() as usize)
                .max(1);
            let grid = (rows as usize).checked_mul(tgw).ok_or_else(|| {
                Error::Backend("metal Op::LightningIndexerCand: grid overflow".into())
            })?;
            let mut bufs: Vec<&MtlBuffer> = vec![
                bq.as_ref(),
                &bcache.raw,
                bw.as_ref(),
                bcs.as_ref(),
                bs.as_ref(),
                bd.as_ref(),
            ];
            if let Some(pb) = &posbuf {
                bufs.push(pb);
            }
            self.encode_tg_w(r, &pso, &bufs, (1 << 4) | (1 << 5), &p, grid, tgw);
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn topk_mask(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::TopkMask {
            idx,
            dst,
            rows,
            mut kv_len,
            top_k,
            block_ratio,
            mut pos,
            select_tail,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::TopkMask` here");
        };
        let posbuf = r.posbuf.clone();
        let dst_cap = u32::try_from(g.desc(dst).numel()).unwrap_or(u32::MAX);
        if let (Some(dp), 1) = (r.dynpos, rows) {
            pos = dp;
            if block_ratio == 1 {
                kv_len = (dp + 1).min(dst_cap);
            }
        }
        if posbuf.is_some() && rows == 1 {
            kv_len = dst_cap;
        }
        if block_ratio == 0 {
            return Err(Error::Unsupported(
                "metal Op::TopkMask: block_ratio 0 — a key covers at least one position".into(),
            ));
        }
        if block_ratio == 1 && select_tail {
            return Err(Error::Unsupported(
                "metal Op::TopkMask: select_tail is only valid when block_ratio > 1".into(),
            ));
        }
        // Every index the scatter writes must land inside the mask row; the kernel cannot
        // refuse the dispatch and an out-of-range device write is undefined. Same bound
        // `Op::LightningIndexer` enforces on the indices it produces.
        if kv_len == 0 || top_k == 0 {
            return Err(Error::Unsupported(format!(
                "metal Op::TopkMask: kv_len {kv_len} / top_k {top_k} — a mask over no \
                 keys selects nothing; the caller skips it"
            )));
        }
        if block_ratio == 1 {
            if top_k > kv_len {
                return Err(Error::Unsupported(format!(
                    "metal Op::TopkMask: top_k {top_k} exceeds kv_len {kv_len} — the indices \
                     cannot all name keys inside the mask row"
                )));
            }
        } else {
            let n_blocks = kv_len / block_ratio;
            if n_blocks == 0 || top_k > n_blocks {
                return Err(Error::Unsupported(format!(
                    "metal Op::TopkMask: kv_len {kv_len} with block_ratio {block_ratio} has \
                     {n_blocks} complete blocks, incompatible with top_k {top_k}"
                )));
            }
        }
        let slots = policy::topk_mask_slots(rows, kv_len).map_err(Error::Unsupported)?;
        let set_threads = rows
            .checked_mul(top_k)
            .and_then(|v| v.checked_mul(block_ratio))
            .ok_or_else(|| {
                Error::Unsupported(format!(
                    "metal Op::TopkMask: scatter count overflow ({rows} x {top_k} x {block_ratio})"
                ))
            })? as usize;
        let bi = self.ensure_device_i32(r, g, bindings, idx)?;
        let bd = self.dev_dst(r, dst, slots)?;
        let mut p = Vec::with_capacity(24);
        for w in [
            rows,
            kv_len,
            top_k,
            block_ratio,
            pos,
            u32::from(select_tail),
        ] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        if let Some(pb) = &posbuf {
            let fill = self.pipelines.get("topk_mask_fill_f32_dyn")?;
            self.encode_w(r, &fill, &[pb, bd.as_ref()], 1 << 1, &p, slots);
            let set = self.pipelines.get("topk_mask_set_f32_dyn")?;
            self.encode_w(
                r,
                &set,
                &[bi.as_ref(), pb, bd.as_ref()],
                1 << 2,
                &p,
                set_threads,
            );
        } else {
            let fill = self.pipelines.get("topk_mask_fill_f32")?;
            self.encode_w(r, &fill, &[bd.as_ref()], 1, &p, slots);
            let set = self.pipelines.get("topk_mask_set_f32")?;
            self.encode_w(
                r,
                &set,
                &[bi.as_ref(), bd.as_ref()],
                1 << 1,
                &p,
                set_threads,
            );
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn index_pool(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::IndexPool {
            k_cache,
            pool_idxs,
            ape,
            dst,
            n_pool,
            kpool,
            n_embd,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::IndexPool` here");
        };
        if kpool == 0 || n_embd == 0 {
            return Err(Error::Backend(format!(
                "metal Op::IndexPool: kpool ({kpool}) and n_embd ({n_embd}) must be >= 1"
            )));
        }
        if g.desc(k_cache).dtype != DType::F16 {
            return Err(Error::Unsupported(format!(
                "metal Op::IndexPool: f16 k_cache required, got {:?}",
                g.desc(k_cache).dtype
            )));
        }
        let total = n_pool.checked_mul(n_embd).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::IndexPool: shape overflow ({n_pool} x {n_embd})"
            ))
        })? as usize;
        n_pool.checked_mul(kpool).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::IndexPool: pool_idxs overflow ({n_pool} x {kpool})"
            ))
        })?;
        kpool.checked_mul(n_embd).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::IndexPool: ape overflow ({kpool} x {n_embd})"
            ))
        })?;
        let bd = self.dev_dst(r, dst, total)?;
        if total == 0 {
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        let bcache = metal_buf(
            bindings
                .get(k_cache)
                .expect("metal backend: unbound IndexPool k_cache"),
        );
        // `pool_idxs` is a bound i32 Input: read the raw i32 buffer directly rather than
        // `ensure_device`, which would upload the f32-widened host mirror.
        let bp = metal_buf(bindings.get(pool_idxs).ok_or_else(|| {
            Error::Unsupported("metal Op::IndexPool: pool_idxs must be a bound i32 input".into())
        })?);
        let bape = self.weight_buf(ape, CacheUse::NonLinear, g, bindings)?;
        let row_w = 2 * (n_embd as usize);
        let cap_rows = u32::try_from(g.desc(k_cache).numel() / row_w).unwrap_or(u32::MAX);
        let mut p = Vec::with_capacity(16);
        for w in [n_pool, kpool, n_embd, cap_rows] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        let pso = self.pipelines.get("index_pool_f16kv")?;
        self.encode_w(
            r,
            &pso,
            &[&bcache.raw, &bp.raw, bape.as_ref(), bd.as_ref()],
            1 << 3,
            &p,
            total,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn index_pool_select(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::IndexPoolSelect {
            q,
            k_pooled,
            weights,
            pool_mask,
            pool_idxs,
            tail_idxs,
            dst,
            rows,
            mut kv_len,
            n_pool,
            kpool,
            n_head,
            head_dim,
            n_top_pool,
            scale,
            mut pos,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::IndexPoolSelect` here");
        };
        let posbuf = r.posbuf.clone();
        if let (Some(dp), 1) = (r.dynpos, rows) {
            pos = dp;
        }
        if posbuf.is_some() && rows == 1 {
            kv_len = u32::try_from(g.desc(dst).numel()).unwrap_or(kv_len);
        }
        if n_pool == 0
            || kpool == 0
            || n_head == 0
            || head_dim == 0
            || kv_len == 0
            || n_top_pool == 0
        {
            return Err(Error::Backend(
                "metal Op::IndexPoolSelect: invalid zero dimension".into(),
            ));
        }
        if n_top_pool > n_pool {
            return Err(Error::Backend(format!(
                "metal Op::IndexPoolSelect: n_top_pool ({n_top_pool}) exceeds n_pool ({n_pool})"
            )));
        }
        let score_elems = rows.checked_mul(n_pool).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::IndexPoolSelect: score scratch overflow ({rows} x {n_pool})"
            ))
        })? as usize;
        let dst_elems = rows.checked_mul(kv_len).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::IndexPoolSelect: dst overflow ({rows} x {kv_len})"
            ))
        })? as usize;
        rows.checked_mul(n_head)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::IndexPoolSelect: q overflow ({rows} x {n_head} x {head_dim})"
                ))
            })?;
        n_pool.checked_mul(head_dim).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::IndexPoolSelect: k_pooled overflow ({n_pool} x {head_dim})"
            ))
        })?;
        n_pool.checked_mul(kpool).ok_or_else(|| {
            Error::Backend(format!(
                "metal Op::IndexPoolSelect: pool_idxs overflow ({n_pool} x {kpool})"
            ))
        })?;
        if tail_idxs.is_some() {
            rows.checked_mul(kpool).ok_or_else(|| {
                Error::Backend(format!(
                    "metal Op::IndexPoolSelect: tail_idxs overflow ({rows} x {kpool})"
                ))
            })?;
        }
        let bd = self.dev_dst(r, dst, dst_elems)?;
        if rows == 0 {
            r.loc[dst.0 as usize] = Loc::Device;
            return Ok(());
        }
        let bq = self.ensure_device(r, q)?;
        let bk = self.ensure_device(r, k_pooled)?;
        let bw = self.ensure_device(r, weights)?;
        let bpm = self.ensure_device(r, pool_mask)?;
        let bp = metal_buf(bindings.get(pool_idxs).ok_or_else(|| {
            Error::Unsupported(
                "metal Op::IndexPoolSelect: pool_idxs must be a bound i32 input".into(),
            )
        })?);
        let bt = match tail_idxs {
            Some(tid) => {
                &metal_buf(bindings.get(tid).ok_or_else(|| {
                    Error::Unsupported(
                        "metal Op::IndexPoolSelect: tail_idxs must be a bound i32 input".into(),
                    )
                })?)
                .raw
            }
            None => &bp.raw,
        };
        let bs = self.scratch_buf(score_elems, 24)?;
        let mut p = Vec::with_capacity(40);
        for w in [
            rows,
            kv_len,
            n_pool,
            kpool,
            n_head,
            head_dim,
            n_top_pool,
            scale.to_bits(),
            pos,
            u32::from(tail_idxs.is_some()),
        ] {
            p.extend_from_slice(&w.to_ne_bytes());
        }
        let pso = if posbuf.is_some() {
            self.pipelines.get("index_pool_select_f32_dyn")?
        } else {
            self.pipelines.get("index_pool_select_f32")?
        };
        let tgw = 256
            .min(pso.max_total_threads_per_threadgroup() as usize)
            .max(1);
        let mut bufs: Vec<&MtlBuffer> = vec![
            bq.as_ref(),
            bk.as_ref(),
            bw.as_ref(),
            bpm.as_ref(),
            &bp.raw,
            bt,
            bs.as_ref(),
            bd.as_ref(),
        ];
        if let Some(pb) = &posbuf {
            bufs.push(pb);
        }
        self.encode_tg_w(
            r,
            &pso,
            &bufs,
            (1 << 6) | (1 << 7),
            &p,
            (rows as usize) * tgw,
            tgw,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn compress_pool(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::CompressPool {
            values,
            scores,
            dst,
            blocks,
            window,
            n_embd,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::CompressPool` here");
        };
        if window < 1 || n_embd < 1 {
            return Err(Error::Unsupported(format!(
                "metal Op::CompressPool: window {window} / n_embd {n_embd} — a block \
                 pools at least one row of at least one channel"
            )));
        }
        let total = (blocks as usize) * (n_embd as usize);
        let bv = self.ensure_device(r, values)?;
        let bs = self.ensure_device(r, scores)?;
        let bd = self.dev_dst(r, dst, total)?;
        let mut p = window.to_ne_bytes().to_vec();
        p.extend_from_slice(&n_embd.to_ne_bytes());
        p.extend_from_slice(&(total as u32).to_ne_bytes());
        let pso = self.pipelines.get("compress_pool_f32")?;
        self.encode_w(
            r,
            &pso,
            &[bv.as_ref(), bs.as_ref(), bd.as_ref()],
            1 << 2,
            &p,
            total,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }

    pub(super) fn gather_rows(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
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
            unreachable!("`run_op` sends only `Op::GatherRows` here");
        };
        let n_src = infr_core::graph::check_gather_rows(g, op)
            .map_err(|e| Error::Unsupported(format!("metal {e}")))?;
        let total = rows.checked_mul(n).ok_or_else(|| {
            Error::Unsupported(format!(
                "metal Op::GatherRows: {rows} rows of {n} overflow the kernel's u32 index"
            ))
        })?;
        let bs = self.ensure_device(r, src)?;
        // The indices are read as the raw i32 the caller bound, as `Op::EmbedGather`
        // reads its ids: the host mirror holds them widened to f32.
        let bi = metal_buf(bindings.get(idx).ok_or_else(|| {
            Error::Unsupported("metal Op::GatherRows: idx must be a bound i32 input".into())
        })?);
        // `ensure_device`, not `dev_dst`: rows no index maps to keep what an earlier
        // gather wrote there.
        let bd = self.ensure_device(r, dst)?;
        let mut p = Vec::with_capacity(40);
        for v in [
            rows,
            idx_off,
            src_stride,
            src_col,
            n,
            group,
            dst_group_stride,
            dst_row_off,
            u32::try_from(n_src).unwrap_or(u32::MAX),
            fill.to_bits(),
        ] {
            p.extend_from_slice(&v.to_ne_bytes());
        }
        let pso = self.pipelines.get("gather_rows_f32")?;
        self.encode_w(
            r,
            &pso,
            &[bs.as_ref(), &bi.raw, bd.as_ref()],
            1 << 2,
            &p,
            total as usize,
        );
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }
}
