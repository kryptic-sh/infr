//! The snapshot of a slot's recurrent state: taking it, restoring it and dropping it.
use crate::Config;
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Buffer, BufferUsage};

/// The device-resident recurrent-state snapshot backing [`snapshot_delta`] — a copy of both state
/// buffers of every recurrent layer (`Config::is_recurrent_layer`: qwen35 DeltaNet, LFM short
/// convolution; parallel to `layers`), plus the cached-token length the snapshot corresponds to.
/// Allocated once (lazily) and reused every cycle. Its size is the live recurrent state's
/// (`Config::recurrent_state_elems`).
pub(super) struct MtpDeltaCkpt {
    kbufs: Vec<Box<dyn Buffer>>,
    vbufs: Vec<Box<dyn Buffer>>,
    ple_state: Option<Box<dyn Buffer>>,
    /// The layer indices (into `SeamKv::kbufs`/`vbufs`) that are recurrent.
    layers: Vec<usize>,
    cached_len: usize,
    /// False once the slot's tokens no longer start with the ones the snapshot consumed (a reset
    /// or a zeroed state): restoring it then would resume from a prefix that is not there.
    valid: bool,
}

/// Snapshot the recurrent state in `kbufs`/`vbufs` (plus any `q4_ple_state`) into `ckpt`
/// (allocated on first use, through the same `KvCache` allocation as the state itself), recording
/// that it has consumed `cached_len` tokens: one `Backend::copy_buffer` per state buffer. A no-op
/// on a model with no recurrent layers.
pub(super) fn snapshot_delta(
    be: &dyn Backend,
    cfg: &Config,
    kbufs: &[Box<dyn Buffer>],
    vbufs: &[Box<dyn Buffer>],
    ple_state: Option<&dyn Buffer>,
    ckpt: &mut Option<MtpDeltaCkpt>,
    cached_len: usize,
) -> AResult<()> {
    if ckpt.is_none() {
        // The sizes the fit already reserved for the snapshot (`kv_slot_allocs`).
        let sizes: Vec<(usize, (usize, usize))> = (0..cfg.n_layer)
            .filter_map(|l| Some((l, crate::seam::kv_recurrent_alloc_bytes(cfg, l)?)))
            .collect();
        let ple_bytes = crate::seam::q4_ple_state_bytes(cfg);
        if sizes.is_empty() && ple_bytes.is_none() {
            return Ok(());
        }
        let mut layers = Vec::with_capacity(sizes.len());
        let mut ck_k = Vec::with_capacity(sizes.len());
        let mut ck_v = Vec::with_capacity(sizes.len());
        for (l, (k_bytes, v_bytes)) in sizes {
            layers.push(l);
            ck_k.push(
                be.alloc(k_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            );
            ck_v.push(
                be.alloc(v_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            );
        }
        let ck_ple = match ple_bytes {
            Some(bytes) => Some(
                be.alloc(bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            ),
            None => None,
        };
        *ckpt = Some(MtpDeltaCkpt {
            kbufs: ck_k,
            vbufs: ck_v,
            ple_state: ck_ple,
            layers,
            cached_len: 0,
            valid: false,
        });
    }
    let ck = ckpt.as_mut().expect("just ensured Some");
    // Invalid until every copy has landed, so a failed copy cannot leave a half-written snapshot
    // that claims to be restorable.
    ck.valid = false;
    for (i, &l) in ck.layers.iter().enumerate() {
        be.copy_buffer(
            kbufs[l].as_ref(),
            ck.kbufs[i].as_ref(),
            kbufs[l].len_bytes(),
        )
        .map_err(|e| anyhow!("{e}"))?;
        be.copy_buffer(
            vbufs[l].as_ref(),
            ck.vbufs[i].as_ref(),
            vbufs[l].len_bytes(),
        )
        .map_err(|e| anyhow!("{e}"))?;
    }
    if let (Some(src), Some(dst)) = (ple_state, ck.ple_state.as_ref()) {
        be.copy_buffer(src, dst.as_ref(), src.len_bytes())
            .map_err(|e| anyhow!("{e}"))?;
    }
    ck.cached_len = cached_len;
    ck.valid = true;
    Ok(())
}

/// Copy a valid `ckpt` back over the live DeltaNet (and optional PLE conv) state and return the
/// token count it consumed, or `None` (nothing copied) when there is no valid snapshot.
pub(super) fn restore_delta(
    be: &dyn Backend,
    kbufs: &[Box<dyn Buffer>],
    vbufs: &[Box<dyn Buffer>],
    ple_state: Option<&dyn Buffer>,
    ckpt: &Option<MtpDeltaCkpt>,
) -> AResult<Option<usize>> {
    let Some(ck) = ckpt.as_ref().filter(|ck| ck.valid) else {
        return Ok(None);
    };
    for (i, &l) in ck.layers.iter().enumerate() {
        be.copy_buffer(
            ck.kbufs[i].as_ref(),
            kbufs[l].as_ref(),
            ck.kbufs[i].len_bytes(),
        )
        .map_err(|e| anyhow!("{e}"))?;
        be.copy_buffer(
            ck.vbufs[i].as_ref(),
            vbufs[l].as_ref(),
            ck.vbufs[i].len_bytes(),
        )
        .map_err(|e| anyhow!("{e}"))?;
    }
    if let (Some(src), Some(dst)) = (ck.ple_state.as_ref(), ple_state) {
        be.copy_buffer(src.as_ref(), dst, src.len_bytes())
            .map_err(|e| anyhow!("{e}"))?;
    }
    Ok(Some(ck.cached_len))
}

/// The token count a valid `ckpt` has consumed, or `None` when there is nothing to restore.
pub(super) fn delta_snapshot_len(ckpt: &Option<MtpDeltaCkpt>) -> Option<usize> {
    ckpt.as_ref().filter(|ck| ck.valid).map(|ck| ck.cached_len)
}

/// Mark `ckpt` unusable: the tokens it consumed are no longer the slot's prefix.
pub(super) fn invalidate_delta(ckpt: &mut Option<MtpDeltaCkpt>) {
    if let Some(ck) = ckpt.as_mut() {
        ck.valid = false;
    }
}
