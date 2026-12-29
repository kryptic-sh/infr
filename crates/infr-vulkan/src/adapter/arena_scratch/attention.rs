//! The scratch of one attention op: the route's prepass, partials and score tile.

use super::super::lower::attention::AttnCall;
use super::*;

pub(super) fn collect_attention(
    b: &mut ScratchBuilder,
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    is_dynamic: bool,
    op_idx: usize,
    op: &Op,
) {
    let Op::Attention {
        q,
        k_cache,
        v_cache,
        dst,
        rows,
        kv_len,
        n_head,
        n_kv,
        head_dim,
        scale,
        mask,
        pos,
        sinks,
        key_bias,
        comp,
    } = op
    else {
        return;
    };
    let (rows, kv_len, nh, nkv, hd, pos) = (
        *rows as usize,
        *kv_len as usize,
        *n_head as usize,
        *n_kv as usize,
        *head_dim as usize,
        *pos as usize,
    );
    if hd > crate::recorder::ATTN_KV_MAX_HD || comp.is_some() || key_bias.is_some() {
        return;
    }
    let k_q8 = matches!(graph.desc(*k_cache).dtype, infr_core::DType::Q8_0);
    let v_q8 = matches!(graph.desc(*v_cache).dtype, infr_core::DType::Q8_0);
    let cap = graph.desc(*k_cache).numel();
    let att_cap_rows = cap / (nkv * hd).max(1);
    let fuse_q8 = rows == 1
        && hd > 0
        && hd.is_multiple_of(32)
        && graph.desc(*dst).dtype == infr_core::DType::F32
        && next_linear_uses_decode_q8(env, graph, fused_add, op_idx, *dst, nh * hd);
    let a = AttnCall {
        q,
        k_cache,
        v_cache,
        dst,
        rows,
        kv_len,
        nh,
        nkv,
        hd,
        pos,
        scale,
        mask,
        k_q8,
        v_q8,
        cap,
        att_cap_rows,
        fuse_q8,
        sinks: *sinks,
        key_bias: *key_bias,
    };
    let aenv = env.attn_env();
    if is_dynamic {
        let route = attn_route::replay_with(aenv, graph, &a);
        if route.split && fuse_q8 {
            b.use_q8_memo(op_idx, None, *dst, 1, nh * hd, Q8_TAGS_DECODE, "mmv");
        }
        return;
    }
    let route = attn_route::static_route_with(aenv, graph, &a);
    if route.deq_k {
        b.add_op_local(op_idx, "kvdeq_k", route.ne * 2);
    }
    if route.deq_v && !(k_cache == v_cache && route.deq_k) {
        b.add_op_local(op_idx, "kvdeq_v", route.ne * 2);
    }
    match route.tier {
        attn_route::Tier::Flash(flash) => {
            let mpad = rows.div_ceil(64) * 64;
            let kv_bda_active = flash.kv_coopmat_bda && !route.deq_k && !route.deq_v;
            let partials = flash
                .flash_fold
                .filter(|_| {
                    matches!(flash.flash_stage, crate::recorder::FlashStage::Off) && !kv_bda_active
                })
                .map_or(
                    crate::tuning::ATTN_PREFILL_MAX_SPLITS as usize,
                    |(_, n_splits)| n_splits as usize,
                );
            b.add_op_local(op_idx, "flash_po", partials * mpad * nh * hd * 4);
            b.add_op_local(op_idx, "flash_pm", partials * mpad * nh * 4);
            b.add_op_local(op_idx, "flash_pl", partials * mpad * nh * 4);
        }
        attn_route::Tier::Nonfa { nonfa_f16 } => {
            let score_bytes = if nonfa_f16 { 2 } else { 4 };
            let (s_bytes, pv_bytes) = nonfa_scratch_bytes(nh, rows, kv_len, hd, score_bytes);
            b.add_op_local(op_idx, "nonfa_s", s_bytes);
            b.add_op_local(op_idx, "nonfa_pv", pv_bytes);
        }
        attn_route::Tier::SplitK(split) => {
            let n_chunks = split.span.div_ceil(split.chunk);
            b.add_op_local(op_idx, "split_pm", rows * nh * n_chunks * 4);
            b.add_op_local(op_idx, "split_pl", rows * nh * n_chunks * 4);
            b.add_op_local(op_idx, "split_pacc", rows * nh * n_chunks * hd * 4);
            if fuse_q8 {
                b.use_q8_memo(op_idx, None, *dst, 1, nh * hd, Q8_TAGS_DECODE, "mmv");
            }
        }
        attn_route::Tier::Unserved | attn_route::Tier::NcFa | attn_route::Tier::Scalar => {}
    }
}
