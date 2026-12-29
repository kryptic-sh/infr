//! `lower_op`'s arms for MLA, the lightning indexer, its top-k mask and the compressor's row
//! gather and pool.

use super::*;

/// Capacity of `mla.comp`'s `shared float sq[]` — the absorbed+roped query, `kv_lora_rank +
/// qk_rope_dim` wide.
///
/// `shaders/mla.comp` is built with this limit. The shader cannot reject a dispatch that does not
/// fit, so the `Op::Mla` arm ([`mla`]) refuses it here.
pub(in crate::adapter) const MLA_MAX_KEY_LEN: u32 = crate::recorder::MLA_MAX_KEY_LEN as u32;

/// Capacity of `mla.comp`'s `shared float sv[]` — the V accumulator, `kv_lora_rank` wide.
/// `shaders/mla.comp` is built with it too; see [`MLA_MAX_KEY_LEN`].
pub(in crate::adapter) const MLA_MAX_KV_LORA_RANK: u32 =
    crate::recorder::MLA_MAX_KV_LORA_RANK as u32;

/// Whether three-step `Op::Mla` uses the cooperative-matrix batched `Q8_0` GEMM
/// (`native_gemm_warp -DBATCHED_HEADS`) rather than the non-coopmat FMA fallback
/// (`native_gemm_fma -DFMT_Q8_0 -DBATCHED_HEADS`).
#[inline]
pub(in crate::adapter) fn mla_three_step_uses_coopmat(
    caps: &infr_core::backend::Capabilities,
) -> bool {
    caps.f16_coopmat() && caps.subgroup_min <= 32 && 32 <= caps.subgroup_max
}

/// Whether the device, `mla.route`, and static MLA layer shape satisfy the three-step lowering's
/// gates for native `Q8_0` `wk_b`/`wv_b` matrices (everything in [`mla_uses_three_step`] that
/// does not depend on the per-dispatch `rows` or runtime weight dtypes). Shared by weight loading
/// (`Backend::mla_native_q8_weights`) and lowering so the loader keeps `Q8_0` weights un-widened
/// iff the device will lower them natively.
pub fn mla_three_step_static_ok(
    tuning: &crate::tuning::Tuning,
    caps: &infr_core::backend::Capabilities,
    max_x: u32,
    n_head: u32,
    kv_lora_rank: u32,
    qk_nope_dim: u32,
    v_head_dim: u32,
) -> bool {
    if !matches!(
        tuning.mla_route,
        crate::tuning::MlaRoute::ThreeStep | crate::tuning::MlaRoute::Flash
    ) || n_head == 0
        || n_head > 65_535
        || qk_nope_dim == 0
        || !qk_nope_dim.is_multiple_of(32)
        || kv_lora_rank == 0
        || !kv_lora_rank.is_multiple_of(32)
        || v_head_dim == 0
    {
        return false;
    }
    let bn = if mla_three_step_uses_coopmat(caps) {
        128u32
    } else {
        64u32
    };
    if u64::from(kv_lora_rank.div_ceil(bn)) > u64::from(max_x)
        || u64::from(v_head_dim.div_ceil(bn)) > u64::from(max_x)
    {
        return false;
    }
    let wk_bytes = u64::from(n_head)
        .saturating_mul(u64::from(kv_lora_rank))
        .saturating_mul(u64::from(qk_nope_dim))
        / 32
        * 34;
    let wv_bytes = u64::from(n_head)
        .saturating_mul(u64::from(v_head_dim))
        .saturating_mul(u64::from(kv_lora_rank))
        / 32
        * 34;
    wk_bytes <= u64::from(u32::MAX) && wv_bytes <= u64::from(u32::MAX)
}

/// Whether `Op::Mla` takes the three-step lowering (batched multi-head `Q8_0` absorb + query
/// RoPE, absorbed-query core, batched multi-head `Q8_0` project). Shared by lowering and
/// `arena_scratch` so scratch collection and dispatch never disagree.
#[expect(
    clippy::too_many_arguments,
    reason = "tuning, caps, workgroup limit, weight dtypes, and MLA shape dims"
)]
pub(in crate::adapter) fn mla_uses_three_step(
    tuning: &crate::tuning::Tuning,
    caps: &infr_core::backend::Capabilities,
    max_x: u32,
    wk_dt: infr_core::DType,
    wv_dt: infr_core::DType,
    rows: u32,
    n_head: u32,
    kv_lora_rank: u32,
    qk_nope_dim: u32,
    v_head_dim: u32,
) -> bool {
    if wk_dt != infr_core::DType::Q8_0
        || wv_dt != infr_core::DType::Q8_0
        || rows == 0
        || !mla_three_step_static_ok(
            tuning,
            caps,
            max_x,
            n_head,
            kv_lora_rank,
            qk_nope_dim,
            v_head_dim,
        )
    {
        return false;
    }
    let (bm, bn) = if mla_three_step_uses_coopmat(caps) {
        let bm = if rows <= 16 {
            16u32
        } else if rows <= 32 {
            32u32
        } else {
            64u32
        };
        (bm, 128u32)
    } else {
        (64u32, 64u32)
    };
    let tiles_m = u64::from(rows.div_ceil(bm));
    let absorb_x = tiles_m.saturating_mul(u64::from(kv_lora_rank.div_ceil(bn)));
    let proj_x = tiles_m.saturating_mul(u64::from(v_head_dim.div_ceil(bn)));
    absorb_x <= u64::from(max_x) && proj_x <= u64::from(max_x)
}

/// Active 576/512 cooperative-matrix flash core configuration for three-step `Op::Mla`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::adapter) struct MlaFlashCore {
    pub(in crate::adapter) n_splits: u32,
    /// When true, dispatches `attn_flash_own_bm16_hd576_512_hfold` (16 heads of one token per
    /// tile, unpadded `rows`); when false, dispatches `attn_flash_own_bm16_hd576_512` (16 tokens
    /// of one head per tile, `mpad` rows).
    pub(in crate::adapter) head_fold: bool,
}

impl MlaFlashCore {
    /// Row pitch of `q_abs_f16`, `lat_out`, `pm`, `pl`, and `po` for this core pick.
    pub(in crate::adapter) fn lat_rows(self, rows: u32) -> usize {
        if self.head_fold {
            rows as usize
        } else {
            let bm = crate::recorder::MLA_FLASH_BM as usize;
            (rows as usize).div_ceil(bm) * bm
        }
    }
}

/// Whether a three-step `Op::Mla` dispatch replaces its absorbed `mla.comp` core with the 576/512
/// cooperative-matrix flash core (`attn_flash_own_bm16_hd576_512[_hfold]` + `attn_flash_combine`).
/// Shared by lowering and `arena_scratch` so scratch collection and dispatch never disagree.
#[expect(
    clippy::too_many_arguments,
    reason = "tuning, caps, device limits, mask/option flags, and MLA shape dims"
)]
pub(in crate::adapter) fn mla_uses_flash_core(
    tuning: &crate::tuning::Tuning,
    caps: &infr_core::backend::Capabilities,
    max_shared: u32,
    max_x: u32,
    rows: u32,
    kv_len: u32,
    n_head: u32,
    kv_lora_rank: u32,
    qk_rope_dim: u32,
    cache_cap_rows: u32,
    mask: &AttnMask,
    has_key_bias: bool,
    has_sinks: bool,
) -> Option<MlaFlashCore> {
    if tuning.mla_route != crate::tuning::MlaRoute::Flash
        || !mla_three_step_uses_coopmat(caps)
        || kv_lora_rank != crate::recorder::MLA_FLASH_HD_V
        || kv_lora_rank + qk_rope_dim != crate::recorder::MLA_FLASH_HD_K
        || !matches!(mask, AttnMask::Causal)
        || has_key_bias
        || has_sinks
        || rows == 0
        || kv_len == 0
        || max_shared < crate::recorder::MLA_FLASH_SHARED_BYTES
    {
        return None;
    }
    let kv_pad = kv_len.checked_next_multiple_of(64)?;
    if cache_cap_rows < kv_pad {
        return None;
    }
    let bm = crate::recorder::MLA_FLASH_BM;
    let hfold_wg = rows.checked_mul(n_head.div_ceil(bm))?;
    let row_wg = rows.div_ceil(bm).checked_mul(n_head)?;
    let head_fold = hfold_wg < row_wg;
    let (lat_rows, tile_wg, n_splits) = if head_fold {
        if hfold_wg == 0 || hfold_wg > max_x {
            return None;
        }
        let n_splits = tuning.flash.fold_count(
            hfold_wg,
            kv_len,
            caps.compute_units,
            tuning.flash_fold_max_splits,
            tuning.flash_fold_kv_per_split,
        );
        (rows, hfold_wg, n_splits)
    } else {
        let mpad = rows.checked_next_multiple_of(bm)?;
        if row_wg == 0 || row_wg > max_x {
            return None;
        }
        let n_splits = tuning.flash.count(row_wg, kv_len);
        (mpad, row_wg, n_splits)
    };
    let _ = tile_wg;
    let q_elems = u64::from(lat_rows)
        .checked_mul(u64::from(n_head))?
        .checked_mul(u64::from(crate::recorder::MLA_FLASH_HD_K))?;
    let po_elems = u64::from(n_splits)
        .checked_mul(u64::from(lat_rows))?
        .checked_mul(u64::from(n_head))?
        .checked_mul(u64::from(crate::recorder::MLA_FLASH_HD_V))?;
    let kv_elems =
        u64::from(cache_cap_rows).checked_mul(u64::from(crate::recorder::MLA_FLASH_HD_K))?;
    if q_elems > u64::from(u32::MAX)
        || po_elems > u64::from(u32::MAX)
        || kv_elems > u64::from(u32::MAX)
    {
        return None;
    }
    Some(MlaFlashCore {
        n_splits,
        head_fold,
    })
}

/// Whether a three-step `Op::Mla` dispatch on a device without 16x16x16 f16 coopmat takes the
/// non-coopmat 576/512 shared-memory flash core (`attn_nc_fa_hd576_512*`). Shared by lowering and
/// `arena_scratch` so scratch collection and dispatch never disagree.
#[expect(
    clippy::too_many_arguments,
    reason = "tuning, caps, device limits, mask/option flags, and MLA shape dims"
)]
pub(in crate::adapter) fn mla_uses_nc_fa_core(
    tuning: &crate::tuning::Tuning,
    caps: &infr_core::backend::Capabilities,
    max_shared: u32,
    max_x: u32,
    rows: u32,
    kv_len: u32,
    n_head: u32,
    kv_lora_rank: u32,
    qk_rope_dim: u32,
    cache_cap_rows: u32,
    mask: &AttnMask,
    has_key_bias: bool,
    has_sinks: bool,
) -> bool {
    if tuning.mla_route != crate::tuning::MlaRoute::Flash
        || mla_three_step_uses_coopmat(caps)
        || kv_lora_rank != crate::recorder::MLA_FLASH_HD_V
        || kv_lora_rank + qk_rope_dim != crate::recorder::MLA_FLASH_HD_K
        || !matches!(mask, AttnMask::Causal | AttnMask::SlidingWindow(_))
        || has_key_bias
        || rows == 0
        || kv_len == 0
        || max_shared < crate::kernels::MLA_NC_FA_SHARED_BYTES
    {
        return false;
    }
    let gqa = if has_sinks {
        1u32
    } else {
        crate::kernels::attn_gqa_heads(tuning.attn_nc_fa_gqa_heads, n_head as usize, 1) as u32
    };
    let Some(groups) = rows.div_ceil(16 / gqa).checked_mul(n_head / gqa) else {
        return false;
    };
    if groups == 0 || groups > max_x {
        return false;
    }
    let Some(kv_elems) =
        u64::from(cache_cap_rows).checked_mul(u64::from(crate::recorder::MLA_FLASH_HD_K))
    else {
        return false;
    };
    let Some(q_elems) = u64::from(rows)
        .checked_mul(u64::from(n_head))
        .and_then(|v| v.checked_mul(u64::from(crate::recorder::MLA_FLASH_HD_K)))
    else {
        return false;
    };
    kv_elems <= u64::from(u32::MAX) && q_elems <= u64::from(u32::MAX)
}

pub(in crate::adapter) fn mla(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        rec,
        pool,
        ..
    } = cx;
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
        sinks,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Mla` here");
    };
    if let Some(sk) = sinks {
        let sk_len = graph.desc(*sk).numel();
        if sk_len < *n_head as usize {
            return Err(be(format!(
                "vulkan Op::Mla: sinks length {sk_len} < n_head {n_head}"
            )));
        }
    }
    if let Some(b) = key_bias {
        infr_core::graph::check_score_bias(graph, *b, *rows, *kv_len, "Op::Mla key_bias")
            .map_err(be)?;
    }
    // `mla.comp` holds the absorbed query and the V accumulator in FIXED-size shared
    // arrays, so an over-wide latent would write past them (shared memory is not bounds
    // checked — the symptom is corrupted neighbours or a lost device, not a fault). The
    // kernel cannot refuse the work; this is the last place that can, and it still has the
    // dims to name.
    if *kv_lora_rank + *qk_rope_dim > MLA_MAX_KEY_LEN || *kv_lora_rank > MLA_MAX_KV_LORA_RANK {
        return Err(be(format!(
            "vulkan Op::Mla: dims exceed mla.comp's fixed shared arrays — kv_lora_rank \
             {kv_lora_rank} + qk_rope_dim {qk_rope_dim} = key_len {} (max \
             {MLA_MAX_KEY_LEN}), kv_lora_rank max {MLA_MAX_KV_LORA_RANK}",
            *kv_lora_rank + *qk_rope_dim
        )));
    }
    // `mla.comp` reads the latent cache as packed f16 pairs.
    let kdt = graph.desc(*k_cache).dtype;
    if kdt != infr_core::DType::F16 {
        return Err(be(format!(
            "vulkan Op::Mla: the latent cache must be F16 (mla.comp reads packed f16 \
             pairs), got {kdt:?}"
        )));
    }
    if !kv_lora_rank.is_multiple_of(2) || !qk_rope_dim.is_multiple_of(2) {
        return Err(be(format!(
            "vulkan Op::Mla: kv_lora_rank {kv_lora_rank} and qk_rope_dim {qk_rope_dim} \
             must both be even — mla.comp reads the f16 cache as u32-packed pairs"
        )));
    }
    let key_len = (*kv_lora_rank + *qk_rope_dim) as usize;
    let cap = graph.desc(*k_cache).numel();
    let cache_cap_rows = (cap / key_len.max(1)) as u32;
    // `canvas_lo` rides its own push-constant field rather than sharing `window`: the
    // shader's causal arm reads `window` too (a causal mask with a window narrows `lo`),
    // so one repurposed slot could not carry both meanings.
    let (mask_type, window, canvas_lo) = match mask {
        AttnMask::Causal => (0u32, 0u32, 0u32),
        AttnMask::SlidingWindow(w) => (1u32, *w as u32, 0u32),
        AttnMask::Canvas { lo } => (2u32, 0u32, *lo as u32),
        AttnMask::BidirectionalSwa(_)
        | AttnMask::BidirectionalLeftWindow(_)
        | AttnMask::BidirectionalAlibi { .. } => {
            return Err(be(format!(
                "vulkan adapter: Op::Mla does not support mask {mask:?}"
            )));
        }
    };
    let kbias = key_bias.map(r).transpose()?;
    let sk = sinks.map(r).transpose()?;
    let (rf, ff) = if *theta == 0.0 {
        (None, None)
    } else {
        (
            Some(be_.rope_freq_table(*theta, *qk_rope_dim as usize)?),
            freq_factors.map(r).transpose()?,
        )
    };
    let wk_dt = graph.desc(*wk_b).dtype;
    let wv_dt = graph.desc(*wv_b).dtype;
    let max_x = be_.kernel_limits().workgroup_count[0];
    if mla_uses_three_step(
        be_.tuning(),
        be_.caps(),
        max_x,
        wk_dt,
        wv_dt,
        *rows,
        *n_head,
        *kv_lora_rank,
        *qk_nope_dim,
        *v_head_dim,
    ) {
        let q_abs = pooled(
            pool,
            be_,
            "mla_q_abs",
            (*rows as usize) * (*n_head as usize) * key_len * 4,
        )?;
        let flash_core = mla_uses_flash_core(
            be_.tuning(),
            be_.caps(),
            be_.max_shared_memory_bytes(),
            max_x,
            *rows,
            *kv_len,
            *n_head,
            *kv_lora_rank,
            *qk_rope_dim,
            cache_cap_rows,
            mask,
            key_bias.is_some(),
            sinks.is_some(),
        );
        let nc_fa_core = flash_core.is_none()
            && mla_uses_nc_fa_core(
                be_.tuning(),
                be_.caps(),
                be_.max_shared_memory_bytes(),
                max_x,
                *rows,
                *kv_len,
                *n_head,
                *kv_lora_rank,
                *qk_rope_dim,
                cache_cap_rows,
                mask,
                key_bias.is_some(),
                sinks.is_some(),
            );
        let lat_rows = flash_core.map_or(*rows as usize, |fc| fc.lat_rows(*rows));
        let lat_out = pooled(
            pool,
            be_,
            "mla_lat_out",
            lat_rows * (*n_head as usize) * (*kv_lora_rank as usize) * 4,
        )?;
        let key_len_u32 = key_len as u32;
        let use_cm = mla_three_step_uses_coopmat(be_.caps());
        if use_cm {
            rec.matmul_native_q8_batched_heads(
                r(*q)?,
                r(*wk_b)?,
                pool[&q_abs].as_ref(),
                *rows,
                *n_head,
                *kv_lora_rank,
                *qk_nope_dim,
                *n_head * *q_head_dim,
                *q_head_dim,
                *n_head * key_len_u32,
                key_len_u32,
            );
        } else {
            rec.matmul_native_q8_batched_heads_fma(
                r(*q)?,
                r(*wk_b)?,
                pool[&q_abs].as_ref(),
                *rows,
                *n_head,
                *kv_lora_rank,
                *qk_nope_dim,
                *n_head * *q_head_dim,
                *q_head_dim,
                *n_head * key_len_u32,
                key_len_u32,
            );
        }
        rec.mla_q_rope(
            r(*q)?,
            pool[&q_abs].as_ref(),
            *rows,
            *n_head,
            *q_head_dim,
            *kv_lora_rank,
            *qk_nope_dim,
            *qk_rope_dim,
            *pos,
            rf.as_deref(),
            ff,
        );
        if let Some(MlaFlashCore {
            n_splits,
            head_fold,
        }) = flash_core
        {
            let q_abs_f16 = pooled(
                pool,
                be_,
                "mla_q_abs_f16",
                lat_rows * (*n_head as usize) * key_len * 2,
            )?;
            let pm = pooled(
                pool,
                be_,
                "mla_flash_pm",
                (n_splits as usize) * lat_rows * (*n_head as usize) * 4,
            )?;
            let pl = pooled(
                pool,
                be_,
                "mla_flash_pl",
                (n_splits as usize) * lat_rows * (*n_head as usize) * 4,
            )?;
            let po = if n_splits > 1 {
                Some(pooled(
                    pool,
                    be_,
                    "mla_flash_po",
                    (n_splits as usize)
                        * lat_rows
                        * (*n_head as usize)
                        * (*kv_lora_rank as usize)
                        * 4,
                )?)
            } else {
                None
            };
            rec.store_f16(
                pool[&q_abs].as_ref(),
                pool[&q_abs_f16].as_ref(),
                (*rows as usize) * (*n_head as usize) * key_len,
                0,
            );
            let kc = r(*k_cache)?;
            if head_fold {
                rec.mla_flash_576_512_hfold(
                    pool[&q_abs_f16].as_ref(),
                    kc,
                    kc,
                    pool[&lat_out].as_ref(),
                    po.as_ref().map(|k| pool[k].as_ref()),
                    pool[&pm].as_ref(),
                    pool[&pl].as_ref(),
                    *rows,
                    *kv_len,
                    *n_head,
                    *pos,
                    *scale,
                    n_splits,
                );
            } else {
                rec.mla_flash_576_512(
                    pool[&q_abs_f16].as_ref(),
                    kc,
                    kc,
                    pool[&lat_out].as_ref(),
                    po.as_ref().map(|k| pool[k].as_ref()),
                    pool[&pm].as_ref(),
                    pool[&pl].as_ref(),
                    *rows,
                    *kv_len,
                    *n_head,
                    *pos,
                    *scale,
                    n_splits,
                );
            }
        } else if nc_fa_core {
            let q_abs_f16 = pooled(
                pool,
                be_,
                "mla_q_abs_f16",
                (*rows as usize) * (*n_head as usize) * key_len * 2,
            )?;
            rec.store_f16(
                pool[&q_abs].as_ref(),
                pool[&q_abs_f16].as_ref(),
                (*rows as usize) * (*n_head as usize) * key_len,
                0,
            );
            let kc = r(*k_cache)?;
            rec.mla_nc_fa_576_512(
                pool[&q_abs_f16].as_ref(),
                kc,
                kc,
                pool[&lat_out].as_ref(),
                *rows,
                *kv_len,
                *n_head,
                *pos,
                window,
                *scale,
                cache_cap_rows,
                sk,
            );
        } else {
            rec.mla_absorbed(
                pool[&q_abs].as_ref(),
                r(*k_cache)?,
                pool[&lat_out].as_ref(),
                *rows,
                *kv_len,
                *n_head,
                *kv_lora_rank,
                *qk_rope_dim,
                *scale,
                *pos,
                mask_type,
                window,
                cache_cap_rows,
                canvas_lo,
                kbias,
                sk,
            );
        }
        if use_cm {
            rec.matmul_native_q8_batched_heads(
                pool[&lat_out].as_ref(),
                r(*wv_b)?,
                r(*dst)?,
                *rows,
                *n_head,
                *v_head_dim,
                *kv_lora_rank,
                *n_head * *kv_lora_rank,
                *kv_lora_rank,
                *n_head * *v_head_dim,
                *v_head_dim,
            );
        } else {
            rec.matmul_native_q8_batched_heads_fma(
                pool[&lat_out].as_ref(),
                r(*wv_b)?,
                r(*dst)?,
                *rows,
                *n_head,
                *v_head_dim,
                *kv_lora_rank,
                *n_head * *kv_lora_rank,
                *kv_lora_rank,
                *n_head * *v_head_dim,
                *v_head_dim,
            );
        }
        return Ok(());
    }
    if wk_dt != infr_core::DType::F32 || wv_dt != infr_core::DType::F32 {
        return Err(be(format!(
            "vulkan Op::Mla: single route requires F32 wk_b/wv_b (got {wk_dt:?}, {wv_dt:?}); \
             three_step requires mla.route=three_step|flash and Q8_0 weights"
        )));
    }
    rec.mla(
        r(*q)?,
        r(*k_cache)?,
        r(*wk_b)?,
        r(*wv_b)?,
        r(*dst)?,
        *rows,
        *kv_len,
        *n_head,
        *q_head_dim,
        *kv_lora_rank,
        *qk_nope_dim,
        *qk_rope_dim,
        *v_head_dim,
        *scale,
        *pos,
        mask_type,
        window,
        *theta,
        rf.as_deref(),
        cache_cap_rows,
        canvas_lo,
        ff,
        kbias,
        sk,
    );
    Ok(())
}

pub(in crate::adapter) fn lightning_indexer(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        rec,
        pool,
        op_idx,
        fused_indexer_mask,
        mode,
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
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::LightningIndexer` here");
    };
    if *block_ratio == 0 {
        return Err(be(
            "vulkan Op::LightningIndexer: block_ratio 0 — a key covers at least one position",
        ));
    }
    // Every output slot must name a key that exists. llama.cpp clamps at graph-build time
    // (`n_top_k = min(indexer_score->ne[0], n_indexer_top_k)`); the kernel cannot refuse
    // the work, so refuse it here with the dims to name rather than emit a duplicated or
    // sentinel index.
    if *kv_len == 0 || *top_k == 0 {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: kv_len {kv_len} / top_k {top_k} — an indexer \
             over no keys selects nothing; the caller skips it (and its TopkMask)"
        )));
    }
    if top_k > kv_len {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: top_k {top_k} exceeds kv_len {kv_len} — there \
             are not that many keys to name"
        )));
    }
    // The shader reads the indexer cache as u32-packed f16 PAIRS, so a row must not start
    // mid-word.
    if !head_dim.is_multiple_of(2) {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: head_dim {head_dim} is odd — the f16 cache is \
             read as u32-packed pairs, which needs an even row width"
        )));
    }
    // Key `j` is row `j` — no ring fold (see `Op::LightningIndexer`'s doc: causal masking
    // makes position 0 eligible for every query, so a wrapped cache has already lost a key
    // this op must score). Refuse one rather than read a row that holds another position.
    let cap_rows = (graph.desc(*k_cache).numel() / (*head_dim as usize).max(1)) as u32;
    if cap_rows < *kv_len {
        return Err(be(format!(
            "vulkan Op::LightningIndexer: indexer cache holds {cap_rows} rows but kv_len \
             is {kv_len} — a wrapped indexer cache has already lost keys this op must score"
        )));
    }
    // Score scratch, the `[n_kv, n_tokens]` tensor llama.cpp materializes too. Pooled: one
    // buffer per (rows, kv_len) shape shared by every indexer layer in the graph, since the
    // layers are serialized by dataflow. Fully written by phase 1 before phase 2 reads it.
    let score_cols = match mode {
        RopeMode::Dynamic(_) => cap_rows as usize,
        RopeMode::Static(_) => *kv_len as usize,
    };
    let sk = pooled(pool, be_, "lidx_scores", (*rows as usize) * score_cols * 4)?;
    if let Some(&mask_idx) = fused_indexer_mask.get(&op_idx) {
        let (mask_dst, mask_kv_len, mask_block_ratio, mask_pos, mask_select_tail) =
            match graph.ops.get(mask_idx) {
                Some(Op::TopkMask {
                    idx,
                    dst: mask_dst,
                    rows: mr,
                    kv_len: mk,
                    top_k: mt,
                    block_ratio: mb,
                    pos: mpos,
                    select_tail: mst,
                }) if idx == dst
                    && mr == rows
                    && mt == top_k
                    && *mk > 0
                    && *mb >= 1
                    && ((*mb == 1 && !*mst && mk == kv_len)
                        || (*mb > 1 && *mk / *mb >= *kv_len && *mt <= *mk / *mb)) =>
                {
                    (*mask_dst, *mk, *mb, *mpos, *mst)
                }
                _ => {
                    return Err(be(
                        "vulkan adapter: fused lightning_indexer_mask lacks a matching TopkMask",
                    ));
                }
            };
        match mode {
            RopeMode::Dynamic(params) => rec.lightning_indexer_mask_dyn(
                r(*q)?,
                r(*k_cache)?,
                r(*weights)?,
                *params,
                pool[&sk].as_ref(),
                r(*dst)?,
                r(mask_dst)?,
                *rows,
                cap_rows,
                *n_head,
                *head_dim,
                *top_k,
                *scale,
                *block_ratio,
                mask_kv_len,
                mask_block_ratio,
                mask_select_tail,
            ),
            RopeMode::Static(_) => rec.lightning_indexer_mask(
                r(*q)?,
                r(*k_cache)?,
                r(*weights)?,
                pool[&sk].as_ref(),
                r(*dst)?,
                r(mask_dst)?,
                *rows,
                *kv_len,
                *n_head,
                *head_dim,
                *top_k,
                *scale,
                *pos,
                *block_ratio,
                mask_kv_len,
                mask_block_ratio,
                mask_pos,
                mask_select_tail,
            ),
        }
    } else {
        match mode {
            RopeMode::Dynamic(params) => rec.lightning_indexer_dyn(
                r(*q)?,
                r(*k_cache)?,
                r(*weights)?,
                *params,
                pool[&sk].as_ref(),
                r(*dst)?,
                *rows,
                cap_rows,
                *n_head,
                *head_dim,
                *top_k,
                *scale,
                *block_ratio,
            ),
            RopeMode::Static(_) => rec.lightning_indexer(
                r(*q)?,
                r(*k_cache)?,
                r(*weights)?,
                pool[&sk].as_ref(),
                r(*dst)?,
                *rows,
                *kv_len,
                *n_head,
                *head_dim,
                *top_k,
                *scale,
                *pos,
                *block_ratio,
            ),
        }
    }
    Ok(())
}

pub(in crate::adapter) fn lightning_indexer_cand(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        rec,
        pool,
        mode,
        ..
    } = cx;
    let Op::LightningIndexerCand {
        q,
        k_cache,
        weights,
        dst,
        cand_src,
        cand_dst,
        rows,
        kv_len,
        n_head,
        head_dim,
        top_k,
        cand_block_size,
        cand_top_k,
        scale,
        pos,
        block_ratio,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::LightningIndexerCand` here");
    };
    if *block_ratio == 0 {
        return Err(be(
            "vulkan Op::LightningIndexerCand: block_ratio 0 — a key covers at least one position",
        ));
    }
    if *kv_len == 0 || *top_k == 0 {
        return Err(be(format!(
            "vulkan Op::LightningIndexerCand: kv_len {kv_len} / top_k {top_k} — an indexer \
             over no keys selects nothing"
        )));
    }
    if top_k > kv_len {
        return Err(be(format!(
            "vulkan Op::LightningIndexerCand: top_k {top_k} exceeds kv_len {kv_len} — there \
             are not that many keys to name"
        )));
    }
    if !head_dim.is_multiple_of(2) {
        return Err(be(format!(
            "vulkan Op::LightningIndexerCand: head_dim {head_dim} is odd — the f16 cache is \
             read as u32-packed pairs, which needs an even row width"
        )));
    }
    if *cand_block_size == 0 || *cand_top_k == 0 {
        return Err(be(format!(
            "vulkan Op::LightningIndexerCand: cand_block_size ({cand_block_size}) and \
             cand_top_k ({cand_top_k}) must be >= 1"
        )));
    }
    if cand_src.is_some() == cand_dst.is_some() {
        return Err(be(
            "vulkan Op::LightningIndexerCand: exactly one of cand_src or cand_dst must be Some",
        ));
    }
    let n_blk = kv_len.div_ceil(*cand_block_size);
    if *cand_top_k > n_blk {
        return Err(be(format!(
            "vulkan Op::LightningIndexerCand: cand_top_k ({cand_top_k}) exceeds block count {n_blk}"
        )));
    }
    if cand_top_k.checked_mul(*cand_block_size).is_none() {
        return Err(be(format!(
            "vulkan Op::LightningIndexerCand: cand_top_k ({cand_top_k}) * cand_block_size \
             ({cand_block_size}) overflows u32"
        )));
    }
    let cap_rows = (graph.desc(*k_cache).numel() / (*head_dim as usize).max(1)) as u32;
    if cap_rows < *kv_len {
        return Err(be(format!(
            "vulkan Op::LightningIndexerCand: indexer cache holds {cap_rows} rows but kv_len \
             is {kv_len} — a wrapped indexer cache has already lost keys this op must score"
        )));
    }
    let score_cols = match mode {
        RopeMode::Dynamic(_) => cap_rows as usize,
        RopeMode::Static(_) => *kv_len as usize,
    };
    let sk = pooled(pool, be_, "lidx_scores", (*rows as usize) * score_cols * 4)?;
    if let Some(cdst) = cand_dst {
        let need = (*rows as usize) * (*cand_top_k as usize);
        if graph.desc(*cdst).numel() < need {
            return Err(be(format!(
                "vulkan Op::LightningIndexerCand: cand_dst holds {} entries, need {need}",
                graph.desc(*cdst).numel()
            )));
        }
        let bmax_cols = match mode {
            RopeMode::Dynamic(_) => cap_rows.div_ceil(*cand_block_size) as usize,
            RopeMode::Static(_) => n_blk as usize,
        };
        let bm = pooled(
            pool,
            be_,
            "lidx_cand_bmax",
            (*rows as usize) * bmax_cols * 4,
        )?;
        match mode {
            RopeMode::Dynamic(params) => rec.lightning_indexer_cand_dst_dyn(
                r(*q)?,
                r(*k_cache)?,
                r(*weights)?,
                *params,
                pool[&sk].as_ref(),
                pool[&bm].as_ref(),
                r(*dst)?,
                r(*cdst)?,
                *rows,
                cap_rows,
                *n_head,
                *head_dim,
                *top_k,
                *scale,
                *block_ratio,
                *cand_block_size,
                *cand_top_k,
            ),
            RopeMode::Static(_) => rec.lightning_indexer_cand_dst(
                r(*q)?,
                r(*k_cache)?,
                r(*weights)?,
                pool[&sk].as_ref(),
                pool[&bm].as_ref(),
                r(*dst)?,
                r(*cdst)?,
                *rows,
                *kv_len,
                *n_head,
                *head_dim,
                *top_k,
                *scale,
                *pos,
                *block_ratio,
                *cand_block_size,
                *cand_top_k,
            ),
        }
    } else {
        let csrc = cand_src.expect("checked above");
        let need = (*rows as usize) * (*cand_top_k as usize);
        if graph.desc(csrc).numel() < need {
            return Err(be(format!(
                "vulkan Op::LightningIndexerCand: cand_src holds {} entries, need {need}",
                graph.desc(csrc).numel()
            )));
        }
        match mode {
            RopeMode::Dynamic(params) => rec.lightning_indexer_cand_src_dyn(
                r(*q)?,
                r(*k_cache)?,
                r(*weights)?,
                r(csrc)?,
                *params,
                pool[&sk].as_ref(),
                r(*dst)?,
                *rows,
                cap_rows,
                *n_head,
                *head_dim,
                *top_k,
                *scale,
                *block_ratio,
                *cand_block_size,
                *cand_top_k,
            ),
            RopeMode::Static(_) => rec.lightning_indexer_cand_src(
                r(*q)?,
                r(*k_cache)?,
                r(*weights)?,
                r(csrc)?,
                pool[&sk].as_ref(),
                r(*dst)?,
                *rows,
                *kv_len,
                *n_head,
                *head_dim,
                *top_k,
                *scale,
                *pos,
                *block_ratio,
                *cand_block_size,
                *cand_top_k,
            ),
        }
    }
    Ok(())
}

pub(in crate::adapter) fn topk_mask(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::TopkMask {
        idx,
        dst,
        rows,
        kv_len,
        top_k,
        block_ratio,
        pos,
        select_tail,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::TopkMask` here");
    };
    if *block_ratio == 0 {
        return Err(be(
            "vulkan Op::TopkMask: block_ratio 0 — a key covers at least one position",
        ));
    }
    if *block_ratio == 1 && *select_tail {
        return Err(be(
            "vulkan Op::TopkMask: select_tail is only valid when block_ratio > 1",
        ));
    }
    // Every index the scatter writes must land inside the row. The kernel cannot refuse
    // the dispatch and an out-of-range write into an SSBO is undefined, so refuse here —
    // this is the same bound `Op::LightningIndexer` enforces on its own output.
    if *kv_len == 0 || *top_k == 0 {
        return Err(be(format!(
            "vulkan Op::TopkMask: kv_len {kv_len} / top_k {top_k} — a mask over no keys \
             selects nothing; the caller skips it"
        )));
    }
    if *block_ratio == 1 {
        if top_k > kv_len {
            return Err(be(format!(
                "vulkan Op::TopkMask: top_k {top_k} exceeds kv_len {kv_len} — the indices \
                 cannot all name keys inside the mask row"
            )));
        }
    } else {
        let n_blocks = *kv_len / *block_ratio;
        if n_blocks == 0 || *top_k > n_blocks {
            return Err(be(format!(
                "vulkan Op::TopkMask: kv_len {kv_len} with block_ratio {block_ratio} has \
                 {n_blocks} complete blocks, incompatible with top_k {top_k}"
            )));
        }
    }
    rec.topk_mask(
        r(*idx)?,
        r(*dst)?,
        *rows,
        *kv_len,
        *top_k,
        *block_ratio,
        *pos,
        *select_tail,
    );
    Ok(())
}

pub(in crate::adapter) fn compress_pool(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::CompressPool {
        values,
        scores,
        dst,
        blocks,
        window,
        n_embd,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::CompressPool` here");
    };
    if *window < 1 || *n_embd < 1 {
        return Err(be(format!(
            "vulkan Op::CompressPool: window {window} / n_embd {n_embd} — a block pools \
             at least one row of at least one channel"
        )));
    }
    rec.compress_pool(
        r(*values)?,
        r(*scores)?,
        r(*dst)?,
        *blocks,
        *window,
        *n_embd,
    );
    Ok(())
}

pub(in crate::adapter) fn gather_rows(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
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
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::GatherRows` here");
    };
    let n_src =
        infr_core::graph::check_gather_rows(graph, op).map_err(|e| be(format!("vulkan {e}")))?;
    // The shader's flat element index and the row bound are u32.
    if rows.checked_mul(*n).is_none() {
        return Err(be(format!(
            "vulkan Op::GatherRows: {rows} rows of {n} overflow the kernel's u32 index"
        )));
    }
    rec.gather_rows(
        r(*src)?,
        r(*idx)?,
        r(*dst)?,
        *rows,
        *idx_off,
        *src_stride,
        *src_col,
        *n,
        *group,
        *dst_group_stride,
        *dst_row_off,
        u32::try_from(n_src).unwrap_or(u32::MAX),
        *fill,
    );
    Ok(())
}
