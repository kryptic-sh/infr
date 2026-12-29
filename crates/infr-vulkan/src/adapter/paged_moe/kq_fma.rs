//! Paged batched-MoE fp32 expert GEMM dispatches (`native_gemm_kq_fma.comp` `-DEXPERT_GRID`).

use super::*;

/// Gather `xb` by `bucket_rows` into `xa` and record the paged gate (and optional up) fp32 expert
/// GEMM dispatches for either whole-layer contiguous BDA or per-expert LUT placement.
#[expect(
    clippy::too_many_arguments,
    reason = "paged FFN context, placement, pool, recorder, and scratch keys"
)]
pub(super) fn record_gate_up(
    cx: &PagedFfn<'_, '_>,
    placement: &ExpertPlacement,
    pool: &ScratchPool,
    rec: &Recorder<'_>,
    xb: &dyn Buffer,
    bucket_rows: &ScratchKey,
    xa: &ScratchKey,
    counts: &ScratchKey,
    offsets: &ScratchKey,
    ge: &ScratchKey,
    ue: Option<&ScratchKey>,
    n_pairs: usize,
) -> Result<()> {
    let &PagedFfn {
        be_,
        gdt,
        udt,
        ne,
        n_expert,
        n_used,
        nff,
        gu_width,
        rows,
        ..
    } = cx;
    rec.gather_rows(
        xb,
        pool[bucket_rows].as_ref(),
        pool[xa].as_ref(),
        n_pairs as u32,
        0,
        ne as u32,
        0,
        ne as u32,
        1,
        1,
        0,
        rows as u32,
        0.0,
    );
    match placement {
        ExpertPlacement::WholeLayer(bank) => {
            rec.matmul_kq_fma_experts_at(
                gdt,
                "expert_gateup",
                pool[xa].as_ref(),
                bank.gate.addr,
                0,
                bank.gate.stride_bytes,
                pool[counts].as_ref(),
                pool[offsets].as_ref(),
                pool[ge].as_ref(),
                rows,
                ne,
                gu_width,
                n_expert,
                n_used,
            );
            if let Some(ue) = ue {
                let up = bank.up.ok_or_else(|| {
                    be("vulkan adapter: split paged MoeFfn has no whole-layer up role")
                })?;
                rec.suppress_sync(true);
                rec.matmul_kq_fma_experts_at(
                    udt,
                    "expert_gateup",
                    pool[xa].as_ref(),
                    up.addr,
                    0,
                    up.stride_bytes,
                    pool[counts].as_ref(),
                    pool[offsets].as_ref(),
                    pool[ue].as_ref(),
                    rows,
                    ne,
                    nff,
                    n_expert,
                    n_used,
                );
                rec.suppress_sync(false);
            }
        }
        ExpertPlacement::Luts(at) => {
            let guard = be_.moe_pager().lock().expect("moe pager poisoned");
            let sess = guard.as_ref().expect("paged execution requires a session");
            rec.matmul_kq_fma_experts_paged(
                gdt,
                "expert_gateup",
                pool[xa].as_ref(),
                sess.arena_addr(at.gate_id)?,
                sess.slot_bytes(at.gate_id)? as u32,
                sess.tape(),
                at.gate_w as usize,
                pool[counts].as_ref(),
                pool[offsets].as_ref(),
                pool[ge].as_ref(),
                rows,
                ne,
                gu_width,
                n_expert,
                n_used,
            );
            if let Some(ue) = ue {
                rec.suppress_sync(true);
                rec.matmul_kq_fma_experts_paged(
                    udt,
                    "expert_gateup",
                    pool[xa].as_ref(),
                    sess.arena_addr(at.up_id)?,
                    sess.slot_bytes(at.up_id)? as u32,
                    sess.tape(),
                    at.up_w as usize,
                    pool[counts].as_ref(),
                    pool[offsets].as_ref(),
                    pool[ue].as_ref(),
                    rows,
                    ne,
                    nff,
                    n_expert,
                    n_used,
                );
                rec.suppress_sync(false);
            }
        }
    }
    Ok(())
}

/// Record the paged down-projection fp32 expert GEMM dispatch reading packed f32 `ae` directly.
#[expect(
    clippy::too_many_arguments,
    reason = "paged FFN context, placement, pool, recorder, and scratch keys"
)]
pub(super) fn record_down(
    cx: &PagedFfn<'_, '_>,
    placement: &ExpertPlacement,
    pool: &ScratchPool,
    rec: &Recorder<'_>,
    ae: &ScratchKey,
    counts: &ScratchKey,
    offsets: &ScratchKey,
    ye: &ScratchKey,
) -> Result<()> {
    let &PagedFfn {
        be_,
        ddt,
        ne,
        n_expert,
        n_used,
        nff,
        rows,
        ..
    } = cx;
    match placement {
        ExpertPlacement::WholeLayer(bank) => {
            rec.matmul_kq_fma_experts_at(
                ddt,
                "expert_down",
                pool[ae].as_ref(),
                bank.down.addr,
                0,
                bank.down.stride_bytes,
                pool[counts].as_ref(),
                pool[offsets].as_ref(),
                pool[ye].as_ref(),
                rows,
                nff,
                ne,
                n_expert,
                n_used,
            );
        }
        ExpertPlacement::Luts(at) => {
            let guard = be_.moe_pager().lock().expect("moe pager poisoned");
            let sess = guard.as_ref().expect("paged execution requires a session");
            rec.matmul_kq_fma_experts_paged(
                ddt,
                "expert_down",
                pool[ae].as_ref(),
                sess.arena_addr(at.down_id)?,
                sess.slot_bytes(at.down_id)? as u32,
                sess.tape(),
                at.down_w as usize,
                pool[counts].as_ref(),
                pool[offsets].as_ref(),
                pool[ye].as_ref(),
                rows,
                nff,
                ne,
                n_expert,
                n_used,
            );
        }
    }
    Ok(())
}
