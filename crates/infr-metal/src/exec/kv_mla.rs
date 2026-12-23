//! `run_op`'s arms for the KV-cache write, MLA and the DeepSeek V4 compressor.

use super::*;

/// Capacity of `mla_f16kv_one`'s `float q_full[]` — the absorbed+roped query, `kv_lora_rank +
/// qk_rope_dim` wide.
///
/// MIRRORS `constant constexpr uint MLA_MAX_KEY_LEN` in `shaders/attention.metal`. The kernel
/// cannot reject a dispatch that does not fit, so the `Op::Mla` arm checks it here;
/// `mla_shader_bounds_match_host` parses the shader source and fails if the two ever drift.
pub(crate) const MLA_MAX_KEY_LEN: u32 = 576;

/// Capacity of `mla_f16kv_one`'s `float vacc[]` — the V accumulator, `kv_lora_rank` wide.
/// MIRRORS `constant constexpr uint MLA_MAX_KV_LORA_RANK` in `shaders/attention.metal`; see
/// [`MLA_MAX_KEY_LEN`].
pub(crate) const MLA_MAX_KV_LORA_RANK: u32 = 512;

/// Refuse an `Op::WriteKv` that would write past the end of its cache (`cache_elems` declared
/// elements, rows `rs` wide). Metal's writers index rows directly by position, with no ring wrap.
/// A replay tape (`dynamic_pos`) reads the position from the positions buffer on the GPU, so only
/// the rows-fit-at-all bound is checkable when recording; the baked `pos` is not the replayed one.
pub(super) fn check_kv_write(
    cache_elems: usize,
    rows: usize,
    rs: usize,
    pos: usize,
    dynamic_pos: bool,
) -> std::result::Result<(), String> {
    let cap_rows = cache_elems / rs.max(1);
    let first = if dynamic_pos { 0 } else { pos };
    match first.checked_add(rows) {
        Some(end) if end <= cap_rows => Ok(()),
        _ if dynamic_pos => Err(format!(
            "metal Op::WriteKv: {rows} rows exceed the KV cache's {cap_rows} rows \
             (row width {rs})"
        )),
        _ => Err(format!(
            "metal Op::WriteKv: {rows} rows at position {pos} overrun the KV cache's \
             {cap_rows} rows (row width {rs})"
        )),
    }
}

impl MetalBackend {
    pub(super) fn write_kv(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
        let Op::WriteKv {
            src,
            cache,
            rows,
            row_stride,
            pos,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::WriteKv` here");
        };
        // Stateful cast-copy of `rows` rows into the persistent KV buffer, on the GPU so it
        // stays in the batch (a host write would force a per-layer flush). Metal's hazard
        // tracking orders this write before the Attention that reads the same cache buffer.
        let (rows, rs, mut pos) = (rows as usize, row_stride as usize, pos as usize);
        if let (Some(dp), 1) = (r.dynpos, rows) {
            pos = dp as usize;
        }
        let bsrc = self.ensure_device(r, src)?;
        let cbuf = metal_buf(
            bindings
                .get(cache)
                .expect("metal backend: unbound KV cache"),
        );
        // Metal has no ring wrap (`kv_swa_ring: false`) and no general check upstream
        // bounds a write by the cache (only the MTP head asserts its own
        // `start_pos + rows <= max_ctx`), so refuse one that would land past the end.
        check_kv_write(g.desc(cache).numel(), rows, rs, pos, r.posbuf.is_some())
            .map_err(Error::Unsupported)?;
        let base = pos * rs;
        let n = rows * rs;
        if let Some(posbuf) = r.posbuf.clone() {
            // Recording a replay tape: the row offset must come from the positions buffer
            // (the baked `pos` is this token's only) — f16/q8/q4_0/iq4_nl cache
            // guaranteed by the gate; the quantizing variants run one thread per block.
            let dt = g.desc(cache).dtype;
            let kern = match dt {
                DType::Q8_0 => "writekv_dyn_q8",
                DType::Q4_0 => "writekv_dyn_q4_0",
                DType::Iq4Nl => "writekv_dyn_iq4_nl",
                _ => "writekv_dyn_f16",
            };
            let pso = self.pipelines.get(kern)?;
            let mut p = (n as u32).to_ne_bytes().to_vec();
            p.extend_from_slice(&(rs as u32).to_ne_bytes());
            let threads = if matches!(dt, DType::Q8_0 | DType::Q4_0 | DType::Iq4Nl) {
                n / 32
            } else {
                n
            };
            self.encode_w(
                r,
                &pso,
                &[bsrc.as_ref(), &cbuf.raw, &posbuf],
                1 << 1,
                &p,
                threads,
            );
        } else {
            // Static per-token write. The decoupled quant formats (block quants, bf16,
            // turbo) force static decode (the replay gate rejects them), so their WriteKv
            // only ever lands here — one thread per block (32-elem blocks, 128 for turbo)
            // or per element (dense). `base` is in elements; each quantize kernel converts
            // to its block byte offset internally.
            let dt = g.desc(cache).dtype;
            let kern = match dt {
                DType::Q8_0 => "writekv_q8",
                DType::F16 => "writekv_f16",
                DType::Q4_0 => "writekv_q4_0",
                DType::Q4_1 => "writekv_q4_1",
                DType::Q5_0 => "writekv_q5_0",
                DType::Q5_1 => "writekv_q5_1",
                DType::Iq4Nl => "writekv_iq4_nl",
                DType::Bf16 => "writekv_bf16",
                DType::Turbo2 => "writekv_turbo2",
                DType::Turbo3 => "writekv_turbo3",
                DType::Turbo4 => "writekv_turbo4",
                _ => "writekv_f32",
            };
            let pso = self.pipelines.get(kern)?;
            let mut p = (n as u32).to_ne_bytes().to_vec();
            p.extend_from_slice(&(base as u32).to_ne_bytes());
            // Per-format thread counts (block quants n/32, turbo n/128, dense n) — from
            // the KV-quant work on main; `encode_w` with write-mask 1<<1 (WriteKv writes
            // only the cache at binding index 1) — from #15's concurrent-replay barriers.
            let threads = match dt {
                DType::Q8_0
                | DType::Q4_0
                | DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::Iq4Nl => n / 32,
                DType::Turbo2 | DType::Turbo3 | DType::Turbo4 => n / 128,
                _ => n,
            };
            self.encode_w(r, &pso, &[bsrc.as_ref(), &cbuf.raw], 1 << 1, &p, threads);
        }
        Ok(())
    }

    pub(super) fn mla(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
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
            unreachable!("`run_op` sends only `Op::Mla` here");
        };
        if let Some(b) = key_bias {
            infr_core::graph::check_score_bias(g, b, rows, kv_len, "Op::Mla key_bias")
                .map_err(Error::Unsupported)?;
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
        let bd = self.dev_dst(
            r,
            dst,
            (rows as usize) * (n_head as usize) * (v_head_dim as usize),
        )?;
        // MlaParams, byte layout mirrored from recorder.mla's 60-byte push constant.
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
        let pso = match (bff.is_some(), bkb.is_some()) {
            (false, false) => self.pipelines.get("mla_f16kv")?,
            (true, false) => self.pipelines.get("mla_f16kv_ff")?,
            (false, true) => self.pipelines.get("mla_f16kv_bias")?,
            (true, true) => self.pipelines.get("mla_f16kv_ff_bias")?,
        };
        let threads = (rows as usize) * (n_head as usize);
        let mut bufs: Vec<&MtlBuffer> = vec![
            bq.as_ref(),
            &bcache.raw,
            bwk.as_ref(),
            bwv.as_ref(),
            bd.as_ref(),
        ];
        // ff then kbias, both after dst — the buffer indices each `mla_f16kv*` entry
        // point declares.
        if let Some(bff) = &bff {
            bufs.push(bff.as_ref());
        }
        if let Some(bkb) = &bkb {
            bufs.push(bkb.as_ref());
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
            kv_len,
            n_head,
            head_dim,
            top_k,
            scale,
            pos,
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
        // DeepSeek V3.2's top-k key selector, ported from the Vulkan
        // `lightning_indexer.comp`: one threadgroup of 256 threads per query row scores
        // every cached key and then runs `top_k` argmax rounds over those scores. Like
        // `Op::Mla` the kernel reads the cache in its native f16 (`device const half*`).
        if g.desc(k_cache).dtype != DType::F16 {
            return Err(Error::Unsupported(
                "metal Op::LightningIndexer: f16 indexer KV cache required (kernel reads \
                 the cache as f16 halves — no unpacked/dense path yet)"
                    .into(),
            ));
        }
        // Every output slot must name a key that exists. llama.cpp clamps at graph-build
        // time (`n_top_k = min(indexer_score->ne[0], n_indexer_top_k)`); the kernel cannot
        // refuse the work, so refuse it here rather than emit a duplicated index.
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
        // Key `j` is row `j` — no ring fold (see `Op::LightningIndexer`'s doc: causal
        // masking makes position 0 eligible for every query, so a wrapped cache has
        // already lost a key this op must score). Refuse one rather than read a row that
        // holds another position.
        let cap_rows = (g.desc(k_cache).numel() / (head_dim as usize).max(1)) as u32;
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
        let pso = self.pipelines.get("lightning_indexer_f16kv")?;
        let bufs: Vec<&MtlBuffer> = vec![
            bq.as_ref(),
            &bcache.raw,
            bw.as_ref(),
            bs.as_ref(),
            bd.as_ref(),
        ];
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

    pub(super) fn topk_mask(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { r, .. } = cx;
        let Op::TopkMask {
            idx,
            dst,
            rows,
            kv_len,
            top_k,
        } = *op
        else {
            unreachable!("`run_op` sends only `Op::TopkMask` here");
        };
        // Every index the scatter writes must land inside the mask row; the kernel cannot
        // refuse the dispatch and an out-of-range device write is undefined. Same bound
        // `Op::LightningIndexer` enforces on the indices it produces.
        if kv_len == 0 || top_k == 0 {
            return Err(Error::Unsupported(format!(
                "metal Op::TopkMask: kv_len {kv_len} / top_k {top_k} — a mask over no \
                 keys selects nothing; the caller skips it"
            )));
        }
        if top_k > kv_len {
            return Err(Error::Unsupported(format!(
                "metal Op::TopkMask: top_k {top_k} exceeds kv_len {kv_len} — the indices \
                 cannot all name keys inside the mask row"
            )));
        }
        let bi = self.ensure_device(r, idx)?;
        let bd = self.dev_dst(r, dst, (rows as usize) * (kv_len as usize))?;
        let mut p = rows.to_ne_bytes().to_vec();
        p.extend_from_slice(&kv_len.to_ne_bytes());
        p.extend_from_slice(&top_k.to_ne_bytes());
        let pso = self.pipelines.get("topk_mask_f32")?;
        self.encode_w(
            r,
            &pso,
            &[bi.as_ref(), bd.as_ref()],
            1 << 1,
            &p,
            rows as usize,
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
