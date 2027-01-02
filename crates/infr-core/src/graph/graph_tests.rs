use super::*;

/// A GPU norm kernel reads its weight as f32, so `check_norm_weights_f32` refuses a norm op
/// over an f16 or bf16 weight, naming the op, the tensor and the dtype, in every op that has
/// a weight, and accepts the same graph once the weight is f32.
#[test]
fn a_norm_over_a_non_f32_weight_is_refused_by_name_and_dtype() {
    let graph = |dt: DType| {
        let mut g = Graph::default();
        let x = g.input(TensorDesc::new(vec![8], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![8], DType::F32));
        let w = g.weight(TensorDesc::new(vec![8], dt));
        g.label(w, "blk.0.attn_norm.weight");
        g.push(Op::RmsNorm {
            x,
            weight: w,
            dst,
            rows: 1,
            dim: 8,
            eps: 1e-6,
        });
        g
    };
    assert_eq!(check_norm_weights_f32(&graph(DType::F32)), Ok(()));
    for dt in [DType::F16, DType::Bf16] {
        let err = check_norm_weights_f32(&graph(dt)).expect_err("a non-f32 norm weight");
        assert!(err.contains("RmsNorm"), "{err}");
        assert!(err.contains("blk.0.attn_norm.weight"), "{err}");
        assert!(err.contains(&format!("{dt:?}")), "{err}");
    }
    let mut g = graph(DType::F32);
    let x = g.input(TensorDesc::new(vec![8], DType::F32));
    let dst = g.internal(TensorDesc::new(vec![8], DType::F32));
    let w = g.weight(TensorDesc::new(vec![8], DType::F32));
    let bias = g.weight(TensorDesc::new(vec![8], DType::F16));
    g.push(Op::LayerNorm {
        x,
        weight: w,
        bias,
        dst,
        rows: 1,
        dim: 8,
        eps: 1e-6,
    });
    let err = check_norm_weights_f32(&g).expect_err("an f16 LayerNorm bias");
    assert!(err.contains("LayerNorm") && err.contains("F16"), "{err}");
    // A weight with no label is named by its tensor id.
    assert!(err.contains(&format!("tensor {}", bias.0)), "{err}");
}

/// Every tensor handle `op` holds: each `TensorId` and `Option<TensorId>` field, and the
/// handles inside its `CompSegment` and `HyperGates`. An exhaustive match that names every field
/// of every variant (no `..` and no wildcard arm), so a new variant, or a new field of any type,
/// fails to compile here until it is listed — which is what keeps
/// [`io_names_every_tensor_an_op_holds`] complete.
fn tensor_fields(op: &Op) -> Vec<TensorId> {
    match *op {
        Op::ActQuant {
            x,
            dst,
            rows: _,
            dim: _,
        } => vec![x, dst],
        Op::RmsNorm {
            x,
            weight,
            dst,
            rows: _,
            dim: _,
            eps: _,
        } => vec![x, weight, dst],
        Op::RmsNormAdd {
            x,
            weight,
            dst,
            rows: _,
            dim: _,
            eps: _,
            scale: _,
        } => vec![x, weight, dst],
        Op::LayerNorm {
            x,
            weight,
            bias,
            dst,
            rows: _,
            dim: _,
            eps: _,
        } => vec![x, weight, bias, dst],
        Op::Linear {
            x,
            weight,
            dst,
            m: _,
            in_f: _,
            out_f: _,
            w_off: _,
        } => vec![x, weight, dst],
        Op::Softmax {
            x,
            dst,
            rows: _,
            dim: _,
            scale: _,
            scale_buf,
        } => {
            let mut v = vec![x, dst];
            v.extend(scale_buf);
            v
        }
        Op::QkNorm {
            x,
            weight,
            dst,
            rows: _,
            n_head: _,
            head_dim: _,
            eps: _,
            x_stride: _,
        } => {
            let mut v = vec![x, dst];
            v.extend(weight);
            v
        }
        Op::GatedRmsNorm {
            x,
            weight,
            gate,
            dst,
            rows: _,
            n_head: _,
            head_dim: _,
            eps: _,
        } => vec![x, weight, gate, dst],
        Op::Rope {
            x,
            positions,
            dst,
            rows: _,
            n_head: _,
            head_dim: _,
            rope_dim: _,
            theta: _,
            freq_factors,
            x_stride: _,
            neox: _,
            backward: _,
            x_off: _,
            bias,
        } => {
            let mut v = vec![x, positions, dst];
            v.extend(freq_factors);
            v.extend(bias);
            v
        }
        Op::QkNormRope {
            x,
            weight,
            positions,
            dst,
            rows: _,
            n_head: _,
            head_dim: _,
            rope_dim: _,
            theta: _,
            eps: _,
            freq_factors,
            x_stride: _,
            x_off: _,
            x_head_stride: _,
        } => {
            let mut v = vec![x, weight, positions, dst];
            v.extend(freq_factors);
            v
        }
        Op::WriteKv {
            src,
            cache,
            rows: _,
            row_stride: _,
            pos: _,
            src_off: _,
            src_stride: _,
            bias,
        } => {
            let mut v = vec![src, cache];
            v.extend(bias);
            v
        }
        Op::Attention {
            q,
            k_cache,
            v_cache,
            dst,
            rows: _,
            kv_len: _,
            n_head: _,
            n_kv: _,
            head_dim: _,
            scale: _,
            mask: _,
            pos: _,
            sinks,
            key_bias,
            comp,
        } => {
            let mut v = vec![q, k_cache, v_cache, dst];
            v.extend(sinks);
            v.extend(key_bias);
            if let Some(CompSegment {
                cache,
                len: _,
                ratio: _,
                bias,
            }) = comp
            {
                v.push(cache);
                v.extend(bias);
            }
            v
        }
        Op::MsaIndexer {
            q,
            k_cache,
            dst,
            rows: _,
            kv_len: _,
            n_head: _,
            head_dim: _,
            block_size: _,
            top_k: _,
            local_blocks: _,
            pos: _,
        } => vec![q, k_cache, dst],
        Op::MsaAttention {
            q,
            k_cache,
            v_cache,
            block_idx,
            dst,
            rows: _,
            kv_len: _,
            n_head: _,
            n_kv: _,
            head_dim: _,
            scale: _,
            block_size: _,
            top_k: _,
            pos: _,
        } => vec![q, k_cache, v_cache, block_idx, dst],
        Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows: _,
            kv_len: _,
            n_head: _,
            q_head_dim: _,
            kv_lora_rank: _,
            qk_nope_dim: _,
            qk_rope_dim: _,
            v_head_dim: _,
            scale: _,
            mask: _,
            pos: _,
            theta: _,
            freq_factors,
            key_bias,
            sinks,
        } => {
            let mut v = vec![q, k_cache, wk_b, wv_b, dst];
            v.extend(freq_factors);
            v.extend(key_bias);
            v.extend(sinks);
            v
        }
        Op::TopkMask {
            idx,
            dst,
            rows: _,
            kv_len: _,
            top_k: _,
            block_ratio: _,
            pos: _,
            select_tail: _,
        } => vec![idx, dst],
        Op::HyperConnectMix {
            mixes,
            scale,
            base,
            pre,
            gates,
            rows: _,
            hc: _,
            eps: _,
            n_iter: _,
        } => {
            let mut v = vec![mixes, scale, base, pre];
            if let Some(HyperGates { post, comb }) = gates {
                v.push(post);
                v.push(comb);
            }
            v
        }
        Op::HyperConnectPre {
            x,
            weights,
            dst,
            rows: _,
            hc: _,
            n_embd: _,
        } => vec![x, weights, dst],
        Op::HyperConnectPost {
            x,
            residual,
            post,
            comb,
            dst,
            rows: _,
            hc: _,
            n_embd: _,
        } => vec![x, residual, post, comb, dst],
        Op::HyperConnectPreGated {
            x,
            gate,
            dst,
            rows: _,
            hc: _,
            n_embd: _,
        } => vec![x, gate, dst],
        Op::HyperConnectPostGated {
            x,
            residual,
            inject,
            dst,
            rows: _,
            hc: _,
            n_embd: _,
        } => vec![x, residual, inject, dst],
        Op::HyperConnectMixIndep {
            mixes,
            scale,
            base,
            pre,
            post,
            rows: _,
            hc: _,
            eps: _,
            magnitude: _,
        } => vec![mixes, scale, base, pre, post],
        Op::HyperConnectPostIndep {
            x,
            residual,
            post,
            dst,
            rows: _,
            hc: _,
            n_embd: _,
        } => vec![x, residual, post, dst],
        Op::Silu { x, dst, n: _ }
        | Op::Gelu { x, dst, n: _ }
        | Op::GeluErf { x, dst, n: _ }
        | Op::ReluSquared { x, dst, n: _ }
        | Op::Xielu {
            x,
            dst,
            n: _,
            alpha_n: _,
            alpha_p: _,
            beta: _,
            eps: _,
        }
        | Op::GaussianTopk {
            x,
            dst,
            rows: _,
            dim: _,
            std_mul: _,
        } => vec![x, dst],
        Op::MatchMagnitude {
            x,
            target,
            dst,
            rows: _,
            dim: _,
        } => vec![x, target, dst],
        Op::AltupPredict {
            x,
            coefs,
            dst,
            rows: _,
            n_altup: _,
            n_embd: _,
        } => vec![x, coefs, dst],
        Op::PleGate {
            key,
            query,
            value,
            hc_scale,
            valid,
            dst,
            rows: _,
            hc: _,
            n_embd: _,
            copysign: _,
        } => {
            let mut ids = vec![key, query, value];
            if let Some(s) = hc_scale {
                ids.push(s);
            }
            if let Some(v) = valid {
                ids.push(v);
            }
            ids.push(dst);
            ids
        }
        Op::IndexPool {
            k_cache,
            pool_idxs,
            ape,
            dst,
            n_pool: _,
            kpool: _,
            n_embd: _,
        } => vec![k_cache, pool_idxs, ape, dst],
        Op::IndexPoolSelect {
            q,
            k_pooled,
            weights,
            pool_mask,
            pool_idxs,
            tail_idxs,
            dst,
            rows: _,
            kv_len: _,
            n_pool: _,
            kpool: _,
            n_head: _,
            head_dim: _,
            n_top_pool: _,
            scale: _,
            pos: _,
        } => {
            let mut ids = vec![q, k_pooled, weights, pool_mask, pool_idxs];
            if let Some(tail) = tail_idxs {
                ids.push(tail);
            }
            ids.push(dst);
            ids
        }
        Op::CompressPool {
            values,
            scores,
            dst,
            blocks: _,
            window: _,
            n_embd: _,
        } => vec![values, scores, dst],
        Op::LightningIndexer {
            q,
            k_cache,
            weights,
            dst,
            rows: _,
            kv_len: _,
            n_head: _,
            head_dim: _,
            top_k: _,
            scale: _,
            pos: _,
            block_ratio: _,
        } => vec![q, k_cache, weights, dst],
        Op::LightningIndexerCand {
            q,
            k_cache,
            weights,
            dst,
            cand_src,
            cand_dst,
            rows: _,
            kv_len: _,
            n_head: _,
            head_dim: _,
            top_k: _,
            cand_block_size: _,
            cand_top_k: _,
            scale: _,
            pos: _,
            block_ratio: _,
        } => {
            let mut ids = vec![q, k_cache, weights];
            if let Some(src) = cand_src {
                ids.push(src);
            }
            ids.push(dst);
            if let Some(cdst) = cand_dst {
                ids.push(cdst);
            }
            ids
        }
        Op::GatedAct {
            gate,
            up,
            dst,
            rows: _,
            nff: _,
            act: _,
            up_off: _,
            up_stride: _,
            gate_stride: _,
            gate_block_width: _,
            swiglu_clamp: _,
        } => vec![gate, up, dst],
        Op::GatedActFused {
            gu,
            dst,
            rows: _,
            nff: _,
            act: _,
            swiglu_clamp: _,
        } => vec![gu, dst],
        Op::Add { a, b, dst, n: _ } => vec![a, b, dst],
        Op::AddBias {
            x,
            bias,
            dst,
            rows: _,
            n: _,
        } => vec![x, bias, dst],
        Op::Scale { x, dst, s: _, n: _ } => vec![x, dst],
        Op::MulVec {
            x,
            vec,
            dst,
            rows: _,
            n: _,
        } => vec![x, vec, dst],
        Op::Hadamard {
            x,
            signs,
            dst,
            rows: _,
            n: _,
            block: _,
            inverse: _,
        } => vec![x, signs, dst],
        Op::HadamardPerm { x, signs, dst, .. } => vec![x, signs, dst],
        Op::AttnTemp {
            x,
            dst,
            rows: _,
            n: _,
            pos: _,
            floor_scale: _,
            scale: _,
            offset: _,
        } => vec![x, dst],
        Op::Ssmax {
            x,
            s,
            b,
            dst,
            rows: _,
            n_head: _,
            head_dim: _,
            pos: _,
        } => vec![x, s, b, dst],
        Op::Softcap {
            x,
            dst,
            cap: _,
            n: _,
        } => vec![x, dst],
        Op::Argmax {
            x,
            dst,
            n: _,
            rows: _,
        } => vec![x, dst],
        Op::ArgmaxProb {
            x,
            dst_id,
            dst_prob,
            n: _,
        } => vec![x, dst_id, dst_prob],
        Op::Penalties {
            x,
            hist,
            state,
            n: _,
            prompt_len: _,
            seed_len: _,
            last_n: _,
            repeat: _,
            presence: _,
            frequency: _,
            pos: _,
        } => vec![x, hist, state],
        Op::Sample {
            x,
            u,
            dst,
            n: _,
            top_k: _,
            temp: _,
            top_p: _,
            min_p: _,
        } => vec![x, u, dst],
        Op::EbSample {
            x,
            draws,
            dst_argmax,
            dst_entropy,
            dst_sampled,
            dst_max,
            dst_z,
            rows: _,
            n: _,
        } => {
            let mut v = vec![x, draws, dst_argmax, dst_entropy, dst_sampled];
            v.extend(dst_max);
            v.extend(dst_z);
            v
        }
        Op::SoftmaxLinear {
            x,
            weight,
            max,
            z,
            dst,
            scale: _,
            scale_buf,
            rows: _,
            vocab: _,
            ne: _,
        } => {
            let mut v = vec![x, weight, max, z, dst];
            v.extend(scale_buf);
            v
        }
        Op::ExpSparseSoft {
            x,
            table,
            dst,
            dst_dropped,
            scale: _,
            scale_buf,
            rows: _,
            vocab: _,
            ne: _,
            k: _,
        } => {
            let mut v = vec![x, table, dst];
            v.extend(scale_buf);
            v.extend(dst_dropped);
            v
        }
        Op::EmbedGather {
            ids,
            table,
            dst,
            rows: _,
            ne: _,
            scale: _,
        } => vec![ids, table, dst],
        Op::GatherI32 {
            ids,
            table,
            dst,
            rows: _,
            ne: _,
        } => vec![ids, table, dst],
        Op::GatherRows {
            src,
            idx,
            dst,
            rows: _,
            idx_off: _,
            src_stride: _,
            src_col: _,
            n: _,
            group: _,
            dst_group_stride: _,
            dst_row_off: _,
            fill: _,
        } => vec![src, idx, dst],
        Op::Copy {
            src,
            src_off: _,
            dst,
            dst_off: _,
            n: _,
        } => vec![src, dst],
        Op::CopyStrided {
            src,
            src_off: _,
            src_stride: _,
            dst,
            dst_off: _,
            dst_stride: _,
            rows: _,
            n: _,
        } => vec![src, dst],
        Op::MoeFfn {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            in_scale,
            down_scale,
            fused_gate_up: _,
            ungated: _,
            router_ne: _,
            dst,
            ne: _,
            n_expert: _,
            n_used: _,
            n_ff_exp: _,
            scale: _,
            act: _,
            swiglu_clamp: _,
            gating: _,
            norm_w: _,
            weight_before: _,
            ep_band: _,
            exp_probs_b,
            n_expert_groups: _,
            n_expert_groups_used: _,
            expert_ids,
            router_b,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
        } => {
            let mut v = vec![x, router_x, router, gate_exps, up_exps, down_exps, dst];
            v.extend(
                [router_b, gate_exps_b, up_exps_b, down_exps_b]
                    .into_iter()
                    .flatten(),
            );
            v.extend(in_scale);
            v.extend(down_scale);
            v.extend(exp_probs_b);
            v.extend(expert_ids);
            v
        }
        Op::MoeRoute {
            router_x,
            router,
            exp_probs_b,
            router_b,
            dst_ids,
            dst_scores,
            ne: _,
            n_expert: _,
            n_used: _,
            gating: _,
            n_expert_groups: _,
            n_expert_groups_used: _,
        } => {
            let mut v = vec![router_x, router, dst_ids];
            v.extend(exp_probs_b);
            v.extend(router_b);
            v.extend(dst_scores);
            v
        }
        Op::Conv1dSilu {
            x,
            weight,
            bias,
            state,
            dst,
            rows: _,
            channels: _,
            kernel: _,
        } => {
            let mut v = vec![x, weight];
            v.extend(bias);
            v.extend([state, dst]);
            v
        }
        Op::ShortConv {
            bcx,
            weight,
            state,
            dst,
            rows: _,
            channels: _,
            kernel: _,
        } => vec![bcx, weight, state, dst],
        Op::HeadGate {
            x,
            gate,
            dst,
            rows: _,
            n_head: _,
            head_dim: _,
        } => vec![x, gate, dst],
        Op::DeltaNet {
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows: _,
            n_vhead: _,
            n_khead: _,
            head_k: _,
            head_v: _,
            eps: _,
            grouped_heads: _,
            src_stride: _,
        } => vec![q, k, v, b, a, a_coef, dt_bias, state, dst],
        Op::Kda {
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows: _,
            n_vhead: _,
            n_khead: _,
            head_k: _,
            head_v: _,
            eps: _,
            gate_lower_bound: _,
            src_stride: _,
        } => vec![q, k, v, b, a, a_coef, dt_bias, state, dst],
        Op::Mamba2 {
            x,
            b,
            c,
            dt,
            a,
            d,
            dt_bias,
            state,
            dst,
            rows: _,
            n_head: _,
            head_dim: _,
            d_state: _,
            n_group: _,
        } => vec![x, b, c, dt, a, d, dt_bias, state, dst],
        Op::MoeSharedExpertAdd {
            moe,
            shexp,
            gate,
            dst,
            rows: _,
            n: _,
        } => {
            let mut v = vec![moe, shexp];
            v.extend(gate);
            v.push(dst);
            v
        }
        Op::AttnRes {
            bank,
            cur,
            score_w,
            dst,
            rows: _,
            n_ckpt: _,
            n_embd: _,
            eps: _,
        } => vec![bank, cur, score_w, dst],
    }
}

/// One instance of every [`Op`] variant, each tensor field a distinct handle and every optional
/// handle present. A struct literal must name every field, so a new field fails to compile here.
fn every_op() -> Vec<Op> {
    let next = std::cell::Cell::new(0u32);
    let t = || {
        next.set(next.get() + 1);
        TensorId(next.get())
    };
    vec![
        Op::ActQuant {
            x: t(),
            dst: t(),
            rows: 0,
            dim: 0,
        },
        Op::RmsNorm {
            x: t(),
            weight: t(),
            dst: t(),
            rows: 0,
            dim: 0,
            eps: 0.0,
        },
        Op::RmsNormAdd {
            x: t(),
            weight: t(),
            dst: t(),
            rows: 0,
            dim: 0,
            eps: 0.0,
            scale: 1.0,
        },
        Op::LayerNorm {
            x: t(),
            weight: t(),
            bias: t(),
            dst: t(),
            rows: 0,
            dim: 0,
            eps: 0.0,
        },
        Op::Linear {
            x: t(),
            weight: t(),
            dst: t(),
            m: 0,
            in_f: 0,
            out_f: 0,
            w_off: 0,
        },
        Op::Softmax {
            x: t(),
            dst: t(),
            rows: 0,
            dim: 0,
            scale: 0.0,
            scale_buf: Some(t()),
        },
        Op::QkNorm {
            x: t(),
            weight: Some(t()),
            dst: t(),
            rows: 0,
            n_head: 0,
            head_dim: 0,
            eps: 0.0,
            x_stride: 0,
        },
        Op::GatedRmsNorm {
            x: t(),
            weight: t(),
            gate: t(),
            dst: t(),
            rows: 0,
            n_head: 0,
            head_dim: 0,
            eps: 0.0,
        },
        Op::Rope {
            x: t(),
            positions: t(),
            dst: t(),
            rows: 0,
            n_head: 0,
            head_dim: 0,
            rope_dim: 0,
            theta: 0.0,
            freq_factors: Some(t()),
            x_stride: 0,
            neox: false,
            backward: false,
            x_off: 0,
            bias: None,
        },
        Op::QkNormRope {
            x: t(),
            weight: t(),
            positions: t(),
            dst: t(),
            rows: 0,
            n_head: 0,
            head_dim: 0,
            rope_dim: 0,
            theta: 0.0,
            eps: 0.0,
            freq_factors: Some(t()),
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        },
        Op::WriteKv {
            src: t(),
            cache: t(),
            rows: 0,
            row_stride: 0,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        },
        Op::Attention {
            q: t(),
            k_cache: t(),
            v_cache: t(),
            dst: t(),
            rows: 0,
            kv_len: 0,
            n_head: 0,
            n_kv: 0,
            head_dim: 0,
            scale: 0.0,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: Some(t()),
            key_bias: Some(t()),
            comp: Some(CompSegment {
                cache: t(),
                len: 0,
                ratio: 1,
                bias: Some(t()),
            }),
        },
        Op::MsaIndexer {
            q: t(),
            k_cache: t(),
            dst: t(),
            rows: 0,
            kv_len: 0,
            n_head: 0,
            head_dim: 0,
            block_size: 0,
            top_k: 0,
            local_blocks: 0,
            pos: 0,
        },
        Op::MsaAttention {
            q: t(),
            k_cache: t(),
            v_cache: t(),
            block_idx: t(),
            dst: t(),
            rows: 0,
            kv_len: 0,
            n_head: 0,
            n_kv: 0,
            head_dim: 0,
            scale: 0.0,
            block_size: 0,
            top_k: 0,
            pos: 0,
        },
        Op::Mla {
            q: t(),
            k_cache: t(),
            wk_b: t(),
            wv_b: t(),
            dst: t(),
            rows: 0,
            kv_len: 0,
            n_head: 0,
            q_head_dim: 0,
            kv_lora_rank: 0,
            qk_nope_dim: 0,
            qk_rope_dim: 0,
            v_head_dim: 0,
            scale: 0.0,
            mask: AttnMask::Causal,
            pos: 0,
            theta: 0.0,
            freq_factors: Some(t()),
            key_bias: Some(t()),
            sinks: Some(t()),
        },
        Op::TopkMask {
            idx: t(),
            dst: t(),
            rows: 0,
            kv_len: 0,
            top_k: 0,
            block_ratio: 0,
            pos: 0,
            select_tail: false,
        },
        Op::HyperConnectMix {
            mixes: t(),
            scale: t(),
            base: t(),
            pre: t(),
            gates: Some(HyperGates {
                post: t(),
                comb: t(),
            }),
            rows: 0,
            hc: 0,
            eps: 0.0,
            n_iter: 0,
        },
        Op::HyperConnectPre {
            x: t(),
            weights: t(),
            dst: t(),
            rows: 0,
            hc: 0,
            n_embd: 0,
        },
        Op::HyperConnectPost {
            x: t(),
            residual: t(),
            post: t(),
            comb: t(),
            dst: t(),
            rows: 0,
            hc: 0,
            n_embd: 0,
        },
        Op::HyperConnectPreGated {
            x: t(),
            gate: t(),
            dst: t(),
            rows: 0,
            hc: 0,
            n_embd: 0,
        },
        Op::HyperConnectPostGated {
            x: t(),
            residual: t(),
            inject: t(),
            dst: t(),
            rows: 0,
            hc: 0,
            n_embd: 0,
        },
        Op::HyperConnectMixIndep {
            mixes: t(),
            scale: t(),
            base: t(),
            pre: t(),
            post: t(),
            rows: 0,
            hc: 0,
            eps: 0.0,
            magnitude: 0.0,
        },
        Op::HyperConnectPostIndep {
            x: t(),
            residual: t(),
            post: t(),
            dst: t(),
            rows: 0,
            hc: 0,
            n_embd: 0,
        },
        Op::Silu {
            x: t(),
            dst: t(),
            n: 0,
        },
        Op::AttnRes {
            bank: t(),
            cur: t(),
            score_w: t(),
            dst: t(),
            rows: 0,
            n_ckpt: 0,
            n_embd: 0,
            eps: 0.0,
        },
        Op::ReluSquared {
            x: t(),
            dst: t(),
            n: 0,
        },
        Op::Gelu {
            x: t(),
            dst: t(),
            n: 0,
        },
        Op::GeluErf {
            x: t(),
            dst: t(),
            n: 0,
        },
        Op::Xielu {
            x: t(),
            dst: t(),
            n: 0,
            alpha_n: 0.0,
            alpha_p: 0.0,
            beta: 0.0,
            eps: 0.0,
        },
        Op::GaussianTopk {
            x: t(),
            dst: t(),
            rows: 0,
            dim: 0,
            std_mul: 0.0,
        },
        Op::MatchMagnitude {
            x: t(),
            target: t(),
            dst: t(),
            rows: 0,
            dim: 0,
        },
        Op::AltupPredict {
            x: t(),
            coefs: t(),
            dst: t(),
            rows: 0,
            n_altup: 0,
            n_embd: 0,
        },
        Op::PleGate {
            key: t(),
            query: t(),
            value: t(),
            hc_scale: Some(t()),
            valid: Some(t()),
            dst: t(),
            rows: 0,
            hc: 0,
            n_embd: 0,
            copysign: false,
        },
        Op::IndexPool {
            k_cache: t(),
            pool_idxs: t(),
            ape: t(),
            dst: t(),
            n_pool: 0,
            kpool: 0,
            n_embd: 0,
        },
        Op::IndexPoolSelect {
            q: t(),
            k_pooled: t(),
            weights: t(),
            pool_mask: t(),
            pool_idxs: t(),
            tail_idxs: Some(t()),
            dst: t(),
            rows: 0,
            kv_len: 0,
            n_pool: 0,
            kpool: 0,
            n_head: 0,
            head_dim: 0,
            n_top_pool: 0,
            scale: 0.0,
            pos: 0,
        },
        Op::CompressPool {
            values: t(),
            scores: t(),
            dst: t(),
            blocks: 0,
            window: 0,
            n_embd: 0,
        },
        Op::LightningIndexer {
            q: t(),
            k_cache: t(),
            weights: t(),
            dst: t(),
            rows: 0,
            kv_len: 0,
            n_head: 0,
            head_dim: 0,
            top_k: 0,
            scale: 0.0,
            pos: 0,
            block_ratio: 0,
        },
        Op::LightningIndexerCand {
            q: t(),
            k_cache: t(),
            weights: t(),
            dst: t(),
            cand_src: Some(t()),
            cand_dst: Some(t()),
            rows: 0,
            kv_len: 0,
            n_head: 0,
            head_dim: 0,
            top_k: 0,
            cand_block_size: 0,
            cand_top_k: 0,
            scale: 0.0,
            pos: 0,
            block_ratio: 0,
        },
        Op::GatedAct {
            gate: t(),
            up: t(),
            dst: t(),
            rows: 0,
            nff: 0,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        },
        Op::GatedActFused {
            gu: t(),
            dst: t(),
            rows: 0,
            nff: 0,
            act: Activation::Silu,
            swiglu_clamp: None,
        },
        Op::Add {
            a: t(),
            b: t(),
            dst: t(),
            n: 0,
        },
        Op::AddBias {
            x: t(),
            bias: t(),
            dst: t(),
            rows: 0,
            n: 0,
        },
        Op::Scale {
            x: t(),
            dst: t(),
            s: 0.0,
            n: 0,
        },
        Op::MulVec {
            x: t(),
            vec: t(),
            dst: t(),
            rows: 0,
            n: 0,
        },
        Op::Hadamard {
            x: t(),
            signs: t(),
            dst: t(),
            rows: 0,
            n: 0,
            block: 0,
            inverse: false,
        },
        Op::AttnTemp {
            x: t(),
            dst: t(),
            rows: 0,
            n: 0,
            pos: 0,
            floor_scale: 0,
            scale: 0.0,
            offset: 0,
        },
        Op::Ssmax {
            x: t(),
            s: t(),
            b: t(),
            dst: t(),
            rows: 0,
            n_head: 0,
            head_dim: 0,
            pos: 0,
        },
        Op::Softcap {
            x: t(),
            dst: t(),
            cap: 0.0,
            n: 0,
        },
        Op::Argmax {
            x: t(),
            dst: t(),
            n: 0,
            rows: 0,
        },
        Op::ArgmaxProb {
            x: t(),
            dst_id: t(),
            dst_prob: t(),
            n: 0,
        },
        Op::Penalties {
            x: t(),
            hist: t(),
            state: t(),
            n: 0,
            prompt_len: 1,
            seed_len: 0,
            last_n: 0,
            repeat: 1.0,
            presence: 0.0,
            frequency: 0.0,
            pos: 0,
        },
        Op::Sample {
            x: t(),
            u: t(),
            dst: t(),
            n: 0,
            top_k: 0,
            temp: 0.0,
            top_p: 0.0,
            min_p: 0.0,
        },
        Op::EbSample {
            x: t(),
            draws: t(),
            dst_argmax: t(),
            dst_entropy: t(),
            dst_sampled: t(),
            dst_max: Some(t()),
            dst_z: Some(t()),
            rows: 0,
            n: 0,
        },
        Op::SoftmaxLinear {
            x: t(),
            weight: t(),
            max: t(),
            z: t(),
            dst: t(),
            scale: 1.0,
            scale_buf: Some(t()),
            rows: 0,
            vocab: 0,
            ne: 0,
        },
        Op::ExpSparseSoft {
            x: t(),
            table: t(),
            dst: t(),
            dst_dropped: Some(t()),
            scale: 1.0,
            scale_buf: Some(t()),
            rows: 0,
            vocab: 0,
            ne: 0,
            k: 0,
        },
        Op::EmbedGather {
            ids: t(),
            table: t(),
            dst: t(),
            rows: 0,
            ne: 0,
            scale: 0.0,
        },
        Op::GatherI32 {
            ids: t(),
            table: t(),
            dst: t(),
            rows: 0,
            ne: 0,
        },
        Op::GatherRows {
            src: t(),
            idx: t(),
            dst: t(),
            rows: 0,
            idx_off: 0,
            src_stride: 0,
            src_col: 0,
            n: 0,
            group: 0,
            dst_group_stride: 0,
            dst_row_off: 0,
            fill: 0.0,
        },
        Op::Copy {
            src: t(),
            src_off: 0,
            dst: t(),
            dst_off: 0,
            n: 0,
        },
        Op::CopyStrided {
            src: t(),
            src_off: 0,
            src_stride: 0,
            dst: t(),
            dst_off: 0,
            dst_stride: 0,
            rows: 0,
            n: 0,
        },
        Op::MoeFfn {
            x: t(),
            router_x: t(),
            router: t(),
            gate_exps: t(),
            up_exps: t(),
            down_exps: t(),
            in_scale: Some(t()),
            down_scale: Some(t()),
            fused_gate_up: false,
            ungated: false,
            router_ne: 0,
            dst: t(),
            ne: 0,
            n_expert: 0,
            n_used: 0,
            n_ff_exp: 0,
            scale: 0.0,
            act: Activation::Silu,
            swiglu_clamp: None,
            gating: MoeGating::Softmax,
            norm_w: false,
            weight_before: false,
            ep_band: None,
            exp_probs_b: Some(t()),
            router_b: Some(t()),
            gate_exps_b: Some(t()),
            up_exps_b: Some(t()),
            down_exps_b: Some(t()),
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            expert_ids: Some(t()),
        },
        Op::MoeRoute {
            router_x: t(),
            router: t(),
            exp_probs_b: Some(t()),
            router_b: Some(t()),
            dst_ids: t(),
            dst_scores: Some(t()),
            ne: 0,
            n_expert: 0,
            n_used: 0,
            gating: MoeGating::Softmax,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        },
        Op::Conv1dSilu {
            x: t(),
            weight: t(),
            bias: Some(t()),
            state: t(),
            dst: t(),
            rows: 0,
            channels: 0,
            kernel: 0,
        },
        Op::ShortConv {
            bcx: t(),
            weight: t(),
            state: t(),
            dst: t(),
            rows: 0,
            channels: 0,
            kernel: 0,
        },
        Op::HeadGate {
            x: t(),
            gate: t(),
            dst: t(),
            rows: 0,
            n_head: 0,
            head_dim: 0,
        },
        Op::DeltaNet {
            q: t(),
            k: t(),
            v: t(),
            b: t(),
            a: t(),
            a_coef: t(),
            dt_bias: t(),
            state: t(),
            dst: t(),
            rows: 0,
            n_vhead: 0,
            n_khead: 0,
            head_k: 0,
            head_v: 0,
            eps: 0.0,
            grouped_heads: false,
            src_stride: 0,
        },
        Op::Kda {
            q: t(),
            k: t(),
            v: t(),
            b: t(),
            a: t(),
            a_coef: t(),
            dt_bias: t(),
            state: t(),
            dst: t(),
            rows: 0,
            n_vhead: 0,
            n_khead: 0,
            head_k: 0,
            head_v: 0,
            eps: 0.0,
            gate_lower_bound: None,
            src_stride: 0,
        },
        Op::Mamba2 {
            x: t(),
            b: t(),
            c: t(),
            dt: t(),
            a: t(),
            d: t(),
            dt_bias: t(),
            state: t(),
            dst: t(),
            rows: 0,
            n_head: 0,
            head_dim: 0,
            d_state: 0,
            n_group: 0,
        },
        Op::MoeSharedExpertAdd {
            moe: t(),
            shexp: t(),
            gate: Some(t()),
            dst: t(),
            rows: 0,
            n: 0,
        },
    ]
}

/// **The memoized handle sets follow the ops.** A push after a query answers for the new op; a
/// clone whose ops are replaced (the executors' sub-graphs) answers for its own ops, not the
/// original's; a query after the public `ops` changed length behind the memo panics.
#[test]
fn memoized_sets_never_answer_for_other_ops() {
    let mut g = Graph::new();
    let x = g.input(crate::tensor::TensorDesc::new(
        vec![4],
        crate::tensor::DType::F32,
    ));
    let c = g.input(crate::tensor::TensorDesc::new(
        vec![8],
        crate::tensor::DType::F16,
    ));
    let y = g.internal(crate::tensor::TensorDesc::new(
        vec![4],
        crate::tensor::DType::F32,
    ));
    g.push(Op::Scale {
        x,
        dst: y,
        s: 1.0,
        n: 4,
    });
    assert!(!g.touched().contains(&c) && g.in_place_inputs().is_empty());
    assert!(g.written().contains(&y) && !g.written().contains(&c) && !g.written().contains(&x));
    g.push(Op::WriteKv {
        src: x,
        cache: c,
        rows: 1,
        row_stride: 4,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    assert!(g.touched().contains(&c) && g.in_place_inputs().contains(&c));
    assert!(g.written().contains(&c) && !g.written().contains(&x));
    let mut sub = g.clone();
    sub.ops.truncate(1);
    assert!(!sub.touched().contains(&c) && sub.in_place_inputs().is_empty());
    assert!(!sub.written().contains(&c));
    let stale = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        g.ops.pop();
        g.touched().len()
    }));
    assert!(stale.is_err(), "a query after the ops shrank answered");
}

/// **`has_routed_experts` follows the ops** as the memoized sets do: false before an
/// `Op::MoeFfn` is pushed, true after, false again on a clone cut back before it, and true
/// once that cut says it is a part of a routed forward (`part_of_routed`).
#[test]
fn has_routed_experts_follows_the_ops() {
    let ops = every_op();
    let moe = ops
        .iter()
        .find(|op| matches!(op, Op::MoeFfn { .. }))
        .expect("every_op lists MoeFfn")
        .clone();
    let other = ops
        .iter()
        .find(|op| !matches!(op, Op::MoeFfn { .. }))
        .expect("every_op lists another op")
        .clone();
    let mut g = Graph::new();
    g.push(other);
    assert!(!g.has_routed_experts());
    g.push(moe);
    assert!(g.has_routed_experts());
    let mut sub = g.clone();
    sub.ops.truncate(1);
    assert!(!sub.has_routed_experts());
    sub.part_of_routed = true;
    assert!(
        sub.has_routed_experts(),
        "a part of a routed forward answers for the forward"
    );
}

/// **`Op::io` names every tensor an op holds.** The interpreters (the CPU's and Metal's) load
/// and write back only the handles some op's `io()` lists (`crate::exec::provisions`), so a
/// tensor an op reads but `io()` omits would reach that op as an empty vector. Checked for every
/// variant against [`tensor_fields`].
#[test]
fn io_names_every_tensor_an_op_holds() {
    let ops = every_op();
    let mut seen = std::collections::HashSet::new();
    for op in &ops {
        assert!(seen.insert(op.kind()), "{} listed twice", op.kind());
        let (r, w) = op.io();
        let named: std::collections::HashSet<TensorId> = r.into_iter().chain(w).collect();
        let missing: Vec<TensorId> = tensor_fields(op)
            .into_iter()
            .filter(|id| !named.contains(id))
            .collect();
        assert!(
            missing.is_empty(),
            "Op::{}'s io() omits handles {missing:?}",
            op.kind()
        );
    }
}

/// `Op::remap_io` rewrites every handle an op holds, the optional ones included: the arena
/// planner renames operands through it, and a field it skips keeps reading the old handle.
#[test]
fn remap_io_rewrites_every_tensor_an_op_holds() {
    const MOVED: u32 = 1000;
    let moved = |t: TensorId| TensorId(t.0 + MOVED);
    for mut op in every_op() {
        op.remap_io(moved, moved);
        let kept: Vec<TensorId> = tensor_fields(&op)
            .into_iter()
            .filter(|id| id.0 < MOVED)
            .collect();
        assert!(
            kept.is_empty(),
            "Op::{}'s remap_io() leaves handles {kept:?}",
            op.kind()
        );
    }
}

use crate::tensor::{DType, TensorDesc};

/// `Op::io` reports the exact read/write handles — the contract the multi-device pipeline
/// executor infers each op's device and cut tensors from.
#[test]
fn op_io_reads_and_writes() {
    let t = |n: u32| TensorId(n);
    // Linear reads x + weight, writes dst.
    let lin = Op::Linear {
        x: t(0),
        weight: t(1),
        dst: t(2),
        m: 1,
        in_f: 4,
        out_f: 4,
        w_off: 0,
    };
    assert_eq!(lin.io(), (vec![t(0), t(1)], vec![t(2)]));

    // In-place residual Add: reads a + b, writes dst (== a here).
    let add = Op::Add {
        a: t(2),
        b: t(3),
        dst: t(2),
        n: 4,
    };
    assert_eq!(add.io(), (vec![t(2), t(3)], vec![t(2)]));

    // WriteKv: the KV cache is BOTH read and written (stateful append pins the op's device).
    let wk = Op::WriteKv {
        src: t(5),
        cache: t(6),
        rows: 1,
        row_stride: 8,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    };
    assert_eq!(wk.io(), (vec![t(5), t(6)], vec![t(6)]));

    // Attention reads q + both caches, writes dst (caches are read-only here — WriteKv wrote them).
    let attn = Op::Attention {
        q: t(7),
        k_cache: t(6),
        v_cache: t(8),
        dst: t(9),
        rows: 1,
        kv_len: 1,
        n_head: 1,
        n_kv: 1,
        head_dim: 8,
        scale: 1.0,
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    };
    assert_eq!(attn.io(), (vec![t(7), t(6), t(8)], vec![t(9)]));
}

/// Every optional `Op::MoeFfn` operand is a read when present — `exp_probs_b` included. The CPU
/// interpreter pins paged weights from this list, and the multi-device executors use it to
/// decide which device runs an op and which tensors each segment binds, so a router bias
/// missing here is a weight none of them knows the op reads.
#[test]
fn op_io_moe_ffn_optional_reads() {
    let t = |n: u32| TensorId(n);
    let moe = |in_scale, down_scale, exp_probs_b, expert_ids| Op::MoeFfn {
        x: t(0),
        router_x: t(1),
        router: t(2),
        gate_exps: t(3),
        up_exps: t(4),
        down_exps: t(5),
        in_scale,
        down_scale,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst: t(6),
        ne: 8,
        n_expert: 4,
        n_used: 2,
        n_ff_exp: 8,
        scale: 1.0,
        act: Activation::Silu,
        swiglu_clamp: None,
        gating: MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        expert_ids,
    };
    let base = vec![t(0), t(1), t(2), t(3), t(4), t(5)];
    assert_eq!(moe(None, None, None, None).io(), (base.clone(), vec![t(6)]));
    for (op, extra) in [
        (moe(Some(t(10)), None, None, None), t(10)),
        (moe(None, Some(t(7)), None, None), t(7)),
        (moe(None, None, Some(t(8)), None), t(8)),
        (moe(None, None, None, Some(t(9))), t(9)),
    ] {
        let (reads, writes) = op.io();
        assert_eq!(writes, vec![t(6)]);
        assert!(reads.contains(&extra), "{extra:?} missing from {reads:?}");
        assert_eq!(reads.len(), base.len() + 1);
    }
}

/// Optional read operands (rope `freq_factors`) appear only when present.
#[test]
fn op_io_optional_operands() {
    let t = |n: u32| TensorId(n);
    let rope = |ff: Option<TensorId>| Op::Rope {
        x: t(0),
        positions: t(1),
        dst: t(0),
        rows: 1,
        n_head: 1,
        head_dim: 8,
        rope_dim: 8,
        theta: 1e4,
        freq_factors: ff,
        x_stride: 0,
        neox: false,
        backward: false,
        x_off: 0,
        bias: None,
    };
    assert_eq!(rope(None).io(), (vec![t(0), t(1)], vec![t(0)]));
    assert_eq!(rope(Some(t(2))).io(), (vec![t(0), t(1), t(2)], vec![t(0)]));
    // `Op::QkNorm`'s weight and `Op::Attention`'s sinks are the same shape of optional read.
    let qkn = |w: Option<TensorId>| Op::QkNorm {
        x: t(0),
        weight: w,
        dst: t(0),
        rows: 1,
        n_head: 2,
        head_dim: 4,
        eps: 1e-6,
        x_stride: 0,
    };
    assert_eq!(
        qkn(None).io(),
        (vec![t(0)], vec![t(0)]),
        "V4's weightless Q norm reads no weight at all"
    );
    assert_eq!(qkn(Some(t(1))).io(), (vec![t(0), t(1)], vec![t(0)]));
    // `Op::Attention`'s key_bias is the same shape of optional read as `Op::Mla`'s, and combines
    // independently with sinks (DeepSeek V4's CSA layers carry both at once).
    let attn = |sk: Option<TensorId>, kb: Option<TensorId>| Op::Attention {
        q: t(0),
        k_cache: t(1),
        v_cache: t(2),
        dst: t(3),
        rows: 1,
        kv_len: 1,
        n_head: 1,
        n_kv: 1,
        head_dim: 8,
        scale: 1.0,
        mask: AttnMask::Causal,
        pos: 0,
        sinks: sk,
        key_bias: kb,
        comp: None,
    };
    assert_eq!(
        attn(None, None).io(),
        (vec![t(0), t(1), t(2)], vec![t(3)]),
        "every existing arch (sinks and key_bias both None) reads exactly what it always did"
    );
    assert_eq!(
        attn(Some(t(4)), None).io(),
        (vec![t(0), t(1), t(2), t(4)], vec![t(3)])
    );
    assert_eq!(
        attn(None, Some(t(5))).io(),
        (vec![t(0), t(1), t(2), t(5)], vec![t(3)])
    );
    assert_eq!(
        attn(Some(t(4)), Some(t(5))).io(),
        (vec![t(0), t(1), t(2), t(4), t(5)], vec![t(3)]),
        "sinks and key_bias combine — CSA's shape"
    );
    // `Op::Mla`'s optional top-k score mask is the same shape of optional read operand.
    let mla = |kb: Option<TensorId>| Op::Mla {
        q: t(0),
        k_cache: t(1),
        wk_b: t(2),
        wv_b: t(3),
        dst: t(4),
        rows: 1,
        kv_len: 1,
        n_head: 1,
        q_head_dim: 8,
        kv_lora_rank: 4,
        qk_nope_dim: 4,
        qk_rope_dim: 4,
        v_head_dim: 4,
        scale: 1.0,
        mask: AttnMask::Causal,
        pos: 0,
        theta: 1e4,
        freq_factors: None,
        key_bias: kb,
        sinks: None,
    };
    assert_eq!(
        mla(None).io(),
        (vec![t(0), t(1), t(2), t(3)], vec![t(4)]),
        "deepseek2 (key_bias None) reads exactly what it always did"
    );
    assert_eq!(
        mla(Some(t(5))).io(),
        (vec![t(0), t(1), t(2), t(3), t(5)], vec![t(4)])
    );
    // A minimal graph round-trips a declared handle's kind (keeps the tensor imports live).
    let mut g = Graph::new();
    let w = g.weight(TensorDesc::new(vec![4], DType::F32));
    assert_eq!(g.kind(w), TensorKind::Weight);
}

/// `in_place_inputs` must report exactly the KV-cache handles the ops mutate in place
/// (`WriteKv`'s `cache`, `Attention`'s `k_cache`/`v_cache`) — the set the CPU/Metal `execute`
/// use to skip the O(max_ctx) working-store round-trip — and must be MEMOIZED (computed once,
/// the same set handed back per token) rather than rescanned/re-allocated per call.
#[test]
fn in_place_inputs_is_the_kv_set_and_memoized() {
    let t = |n: u32| TensorId(n);
    let mut g = Graph::new();
    g.push(Op::WriteKv {
        src: t(5),
        cache: t(6),
        rows: 1,
        row_stride: 8,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::Attention {
        q: t(7),
        k_cache: t(6),
        v_cache: t(8),
        dst: t(9),
        rows: 1,
        kv_len: 1,
        n_head: 1,
        n_kv: 1,
        head_dim: 8,
        scale: 1.0,
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    // A non-KV op must NOT contribute any in-place input.
    g.push(Op::Add {
        a: t(9),
        b: t(9),
        dst: t(9),
        n: 8,
    });

    let want: std::collections::HashSet<TensorId> = [t(6), t(8)].into_iter().collect();
    let first = g.in_place_inputs();
    assert_eq!(first, &want);

    // Memoized: a second query returns the SAME cached set (same address), never recomputed.
    let first_ptr = first as *const _;
    let second = g.in_place_inputs();
    assert_eq!(second, &want);
    assert_eq!(
        second as *const _, first_ptr,
        "set was recomputed, not cached"
    );

    // A clone with an already-filled cache carries the same set (byte-identical semantics).
    assert_eq!(g.clone().in_place_inputs(), &want);
}

/// The host butterfly panics on a length it cannot transform whole.
#[test]
#[should_panic(expected = "is not a power of two")]
fn the_hadamard_butterfly_refuses_a_ragged_length() {
    hadamard_block(&mut [1.0; 6]);
}

/// `check_hadamard` takes a good geometry, in place too, and refuses each bad one by name.
#[test]
fn a_bad_hadamard_geometry_is_refused() {
    let mut g = Graph::new();
    let f32d = |n| crate::tensor::TensorDesc::new(vec![n], crate::DType::F32);
    let x = g.input(f32d(3 * 64));
    let signs = g.weight(f32d(64));
    let short = g.weight(f32d(32));
    let dst = g.internal(f32d(3 * 64));
    let op = |x, signs, dst, n, block| Op::Hadamard {
        x,
        signs,
        dst,
        rows: 3,
        n,
        block,
        inverse: false,
    };
    assert_eq!(check_hadamard(&g, &op(x, signs, dst, 64, 16)), Ok(()));
    assert_eq!(check_hadamard(&g, &op(x, signs, x, 64, 64)), Ok(()));
    for (bad, want) in [
        (op(x, signs, dst, 64, 12), "not a power of two"),
        (op(x, signs, dst, 64, 0), "not a power of two"),
        (
            op(
                x,
                signs,
                dst,
                2 * HADAMARD_MAX_BLOCK,
                2 * HADAMARD_MAX_BLOCK,
            ),
            "not a power of two",
        ),
        (op(x, signs, dst, 48, 32), "does not divide"),
        (op(x, short, dst, 64, 16), "signs holds 32"),
        (op(x, signs, short, 64, 16), "dst holds 32"),
    ] {
        let err = check_hadamard(&g, &bad).expect_err(want);
        assert!(err.contains(want), "{err:?} does not say {want:?}");
    }
}

/// `check_gather_rows` rejects geometries whose `dst_rows * n` overflows `u64` with a clean
/// error instead of panicking in debug or wrapping past the `dst_len` guard in release.
#[test]
fn check_gather_rows_rejects_destination_size_overflow() {
    let mut g = Graph::new();
    let rows = 1u32 << 20;
    let n = 1u32 << 24;
    let dst_group_stride = 1u32 << 24;
    let src = g.input(TensorDesc::new(vec![1, n as usize], DType::F32));
    let idx = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
    let dst = g.internal(TensorDesc::new(vec![16], DType::F32));
    let op = Op::GatherRows {
        src,
        idx,
        dst,
        rows,
        idx_off: 0,
        n,
        src_col: 0,
        src_stride: n,
        group: 1,
        dst_row_off: 0,
        dst_group_stride,
        fill: 0.0,
    };
    let err = check_gather_rows(&g, &op).expect_err("must reject u64 overflow");
    assert!(
        err.contains("overflows u64"),
        "expected overflow error, got: {err}"
    );
}

/// `check_eb_sample` takes a good geometry and refuses each bad one by name, a `draws` the graph
/// computes among them.
#[test]
fn a_bad_eb_sample_geometry_is_refused() {
    let mut g = Graph::new();
    let f32d = |n| TensorDesc::new(vec![n], DType::F32);
    let x = g.input(f32d(3 * 8));
    let draws = g.input(f32d(4));
    let short_draws = g.input(f32d(3));
    let computed = g.internal(f32d(4));
    let wrong = g.input(TensorDesc::new(vec![4], DType::F16));
    let out = g.output(f32d(3));
    let short_out = g.output(f32d(2));
    let op = |draws, dst_sampled, max, z, rows, n| Op::EbSample {
        x,
        draws,
        dst_argmax: out,
        dst_entropy: out,
        dst_sampled,
        dst_max: max,
        dst_z: z,
        rows,
        n,
    };
    assert_eq!(
        check_eb_sample(&g, &op(draws, out, Some(out), Some(out), 3, 8)),
        Ok(())
    );
    for (bad, want) in [
        (op(draws, out, None, None, 0, 8), "is empty"),
        (op(draws, out, None, None, 3, 0), "is empty"),
        (op(draws, out, None, None, 3, 9), "x holds 24 values"),
        (
            op(short_draws, out, None, None, 3, 8),
            "draws holds 3 values",
        ),
        (
            op(draws, short_out, None, None, 3, 8),
            "dst_sampled holds 2 values",
        ),
        (
            op(draws, out, Some(short_out), None, 3, 8),
            "dst_max holds 2 values",
        ),
        (
            op(draws, out, None, Some(short_out), 3, 8),
            "dst_z holds 2 values",
        ),
        (op(wrong, out, None, None, 3, 8), "draws must be F32"),
        (op(computed, out, None, None, 3, 8), "must be a graph input"),
    ] {
        let err = check_eb_sample(&g, &bad).expect_err(want);
        assert!(err.contains(want), "{want:?} missing from: {err}");
    }
}

/// `check_softmax_linear` takes a good geometry (with and without a `scale_buf`) and refuses
/// each bad one by name: empty shapes, short `x`/`weight`/`max`/`z`/`dst`, and a dtype that is
/// not the op's.
#[test]
fn a_bad_softmax_linear_geometry_is_refused() {
    let mut g = Graph::new();
    let f32d = |n| TensorDesc::new(vec![n], DType::F32);
    let x = g.input(f32d(2 * 16));
    let weight = g.weight(TensorDesc::new(vec![8 * 16], DType::F16));
    let f32_weight = g.weight(f32d(8 * 16));
    let max = g.input(f32d(2));
    let short_max = g.input(f32d(1));
    let z = g.input(f32d(2));
    let short_z = g.input(f32d(1));
    let f16_z = g.input(TensorDesc::new(vec![2], DType::F16));
    let dst = g.output(f32d(2 * 8));
    let short_dst = g.output(f32d(2 * 7));
    let scale_buf = g.input(f32d(1));
    let f16_scale = g.input(TensorDesc::new(vec![1], DType::F16));
    let op =
        |weight, max, z, dst, scale_buf: Option<TensorId>, rows, vocab, ne| Op::SoftmaxLinear {
            x,
            weight,
            max,
            z,
            dst,
            scale: 1.0,
            scale_buf,
            rows,
            vocab,
            ne,
        };
    let good = op(weight, max, z, dst, Some(scale_buf), 2, 16, 8);
    assert_eq!(check_softmax_linear(&g, &good), Ok(()));
    assert_eq!(
        check_softmax_linear(&g, &op(weight, max, z, dst, None, 2, 16, 8)),
        Ok(())
    );
    for (bad, want) in [
        (
            op(weight, max, z, dst, Some(scale_buf), 0, 16, 8),
            "is empty",
        ),
        (
            op(weight, max, z, dst, Some(scale_buf), 2, 0, 8),
            "is empty",
        ),
        (
            op(weight, max, z, dst, Some(scale_buf), 2, 16, 0),
            "is empty",
        ),
        (
            op(weight, max, z, dst, Some(scale_buf), 3, 16, 8),
            "x holds 32 elements",
        ),
        (
            op(f32_weight, max, z, dst, Some(scale_buf), 2, 16, 8),
            "weight must be F16",
        ),
        (
            op(weight, max, z, dst, Some(scale_buf), 2, 16, 9),
            "weight holds 128 elements",
        ),
        (
            op(weight, short_max, z, dst, Some(scale_buf), 2, 16, 8),
            "max holds 1 elements",
        ),
        (
            op(weight, max, short_z, dst, Some(scale_buf), 2, 16, 8),
            "z holds 1 elements",
        ),
        (
            op(weight, max, f16_z, dst, Some(scale_buf), 2, 16, 8),
            "z must be F32",
        ),
        (
            op(weight, max, z, short_dst, Some(scale_buf), 2, 16, 8),
            "dst holds 14 elements",
        ),
        (
            op(weight, max, z, dst, Some(f16_scale), 2, 16, 8),
            "scale_buf must be F32",
        ),
    ] {
        let err = check_softmax_linear(&g, &bad).expect_err(want);
        assert!(err.contains(want), "{want:?} missing from: {err}");
    }
}

/// `check_embed_transpose` takes the geometries `embed_transpose` writes and refuses each bad one
/// by name: an `ne` off the kernel's 32-element sub-block grid (`F32` included — its arm is tiled
/// the same way), a quantized `ne` short of a whole dtype block, a table or destination too
/// small, a destination that is not f16, and a dtype with no block layout (`Exl3`'s `(0, 0)`
/// sentinel).
#[test]
fn a_bad_embed_transpose_geometry_is_refused() {
    let check = |dtype, table_numel, dst_dtype, dst_numel, ne, vocab| {
        check_embed_transpose(dtype, table_numel, dst_dtype, dst_numel, ne, vocab)
    };
    let ok = |dtype, ne, vocab| check(dtype, vocab * ne, DType::F16, vocab * ne, ne, vocab);
    assert_eq!(ok(DType::F16, 64, 5), Ok(()));
    assert_eq!(ok(DType::F32, 32, 3), Ok(()));
    assert_eq!(ok(DType::Q6K, 256, 3), Ok(()));
    for (bad, want) in [
        (
            check(DType::F32, 300, DType::F16, 300, 100, 3),
            "not a nonzero multiple of 32",
        ),
        (
            check(DType::F16, 96, DType::F16, 96, 48, 2),
            "not a nonzero multiple of 32",
        ),
        (
            check(DType::Q6K, 96, DType::F16, 96, 32, 3),
            "not a whole number of Q6K blocks (256)",
        ),
        (check(DType::F16, 0, DType::F16, 0, 0, 4), "is empty"),
        (check(DType::F16, 0, DType::F16, 0, 32, 0), "is empty"),
        (
            check(DType::F16, 127, DType::F16, 128, 32, 4),
            "table holds 127 elements, short of",
        ),
        (
            check(DType::F16, 128, DType::F32, 128, 32, 4),
            "dst must be F16",
        ),
        (
            check(DType::F16, 128, DType::F16, 127, 32, 4),
            "dst holds 127 elements, short of",
        ),
        (
            check(DType::Exl3, 128, DType::F16, 128, 32, 4),
            "has no element block layout",
        ),
    ] {
        let err = bad.expect_err(want);
        assert!(err.contains(want), "{want:?} missing from: {err}");
    }
}

/// `check_exp_sparse_soft` takes a good geometry and refuses each bad one by name: bad shapes or
/// dtypes, an odd f16 table, a `k` outside `1..=min(vocab, EXP_SPARSE_SC_K)`.
#[test]
fn a_bad_exp_sparse_soft_geometry_is_refused() {
    let mut g = Graph::new();
    let f32d = |n| TensorDesc::new(vec![n], DType::F32);
    let x = g.input(f32d(2 * 16));
    let table = g.weight(TensorDesc::new(vec![16 * 8], DType::F16));
    let odd_table = g.weight(TensorDesc::new(vec![16 * 9], DType::F16));
    let f32_table = g.weight(f32d(16 * 8));
    let dst = g.output(f32d(2 * 8));
    let short_dst = g.output(f32d(2 * 7));
    let dropped = g.output(f32d(2));
    let short_dropped = g.output(f32d(1));
    let scale_buf = g.input(f32d(1));
    let scale_wrong = g.input(TensorDesc::new(vec![1], DType::F16));
    let op = |table, dst, dst_dropped, scale_buf, rows, vocab, ne, k| Op::ExpSparseSoft {
        x,
        table,
        dst,
        dst_dropped: Some(dst_dropped),
        scale: 1.0,
        scale_buf: Some(scale_buf),
        rows,
        vocab,
        ne,
        k,
    };
    assert_eq!(
        check_exp_sparse_soft(&g, &op(table, dst, dropped, scale_buf, 2, 16, 8, 4)),
        Ok(())
    );
    for (bad, want) in [
        (op(table, dst, dropped, scale_buf, 0, 16, 8, 4), "is empty"),
        (op(table, dst, dropped, scale_buf, 2, 0, 8, 4), "is empty"),
        (op(table, dst, dropped, scale_buf, 2, 16, 0, 4), "is empty"),
        (
            op(table, dst, dropped, scale_buf, 2, 16, 8, 0),
            "k 0 is not in 1..=min(16, 64)",
        ),
        (
            op(table, dst, dropped, scale_buf, 2, 16, 8, 17),
            "k 17 is not in 1..=min(16, 64)",
        ),
        (
            op(odd_table, dst, dropped, scale_buf, 1, 15, 9, 4),
            "is odd",
        ),
        (
            op(table, dst, dropped, scale_buf, 3, 16, 8, 4),
            "x holds 32 elements",
        ),
        (
            op(f32_table, dst, dropped, scale_buf, 2, 16, 8, 4),
            "table must be F16",
        ),
        (
            op(table, short_dst, dropped, scale_buf, 2, 16, 8, 4),
            "dst holds 14 elements",
        ),
        (
            op(table, dst, short_dropped, scale_buf, 2, 16, 8, 4),
            "dst_dropped holds 1 elements",
        ),
        (
            op(table, dst, dropped, scale_wrong, 2, 16, 8, 4),
            "scale_buf must be F32",
        ),
    ] {
        let err = check_exp_sparse_soft(&g, &bad).expect_err(want);
        assert!(err.contains(want), "{want:?} missing from: {err}");
    }
}

/// `check_freq_factors` refuses a rope op whose frequency table holds fewer f32 values than the
/// pairs it rotates, or another dtype, and accepts one that holds them all, or no table.
#[test]
fn a_frequency_table_that_does_not_hold_its_layers_pairs_is_refused() {
    let graph = |kind: &str, table: Option<(usize, DType)>| {
        let mut g = Graph::default();
        let f32s = |n: usize| TensorDesc::new(vec![n], DType::F32);
        let x = g.input(f32s(16));
        let positions = g.input(TensorDesc::new(vec![1], DType::I32));
        let dst = g.internal(f32s(16));
        let freq_factors = table.map(|(n, dt)| g.input(TensorDesc::new(vec![n], dt)));
        // Every op rotates 8 wide, narrower than each of its other widths.
        g.push(match kind {
            "Rope" => Op::Rope {
                x,
                positions,
                dst,
                rows: 1,
                n_head: 1,
                head_dim: 16,
                rope_dim: 8,
                theta: 10000.0,
                freq_factors,
                neox: false,
                backward: false,
                x_stride: 0,
                x_off: 0,
                bias: None,
            },
            "QkNormRope" => Op::QkNormRope {
                x,
                weight: x,
                positions,
                dst,
                rows: 1,
                n_head: 1,
                head_dim: 16,
                rope_dim: 8,
                theta: 10000.0,
                eps: 1e-6,
                freq_factors,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            },
            _ => Op::Mla {
                q: x,
                k_cache: x,
                wk_b: x,
                wv_b: x,
                dst,
                rows: 1,
                kv_len: 1,
                n_head: 1,
                q_head_dim: 24,
                kv_lora_rank: 32,
                qk_nope_dim: 16,
                qk_rope_dim: 8,
                v_head_dim: 12,
                scale: 1.0,
                mask: AttnMask::Causal,
                pos: 0,
                theta: 10000.0,
                freq_factors,
                key_bias: None,
                sinks: None,
            },
        });
        g
    };
    for kind in ["Rope", "QkNormRope", "Mla"] {
        for held in [None, Some((4, DType::F32)), Some((5, DType::F32))] {
            assert_eq!(check_freq_factors(&graph(kind, held)), Ok(()), "{held:?}");
        }
        for refused in [(3, DType::F32), (4, DType::F16)] {
            let err = check_freq_factors(&graph(kind, Some(refused))).expect_err("refused");
            let named = format!("Op::{kind} ");
            assert!(err.contains(&named) && err.contains("4 pairs"), "{err}");
        }
    }
}

#[test]
fn bias_operands_are_io_reads_for_rope_and_write_kv() {
    use crate::graph::Op;
    use crate::tensor::TensorId;
    let id = |i: u32| TensorId(i);
    let rope = Op::Rope {
        x: id(0),
        positions: id(1),
        dst: id(2),
        rows: 1,
        n_head: 1,
        head_dim: 4,
        rope_dim: 4,
        theta: 1e4,
        freq_factors: Some(id(3)),
        x_stride: 0,
        x_off: 0,
        bias: Some(id(4)),
        neox: false,
        backward: false,
    };
    assert_eq!(
        rope.io(),
        (vec![id(0), id(1), id(3), id(4)], vec![id(2)]),
        "the optional bias is a read operand of Rope"
    );
    let wk = Op::WriteKv {
        src: id(5),
        cache: id(6),
        rows: 1,
        row_stride: 4,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: Some(id(7)),
    };
    assert_eq!(
        wk.io(),
        (vec![id(5), id(6), id(7)], vec![id(6)]),
        "the optional bias is a read operand of WriteKv"
    );
}

/// Each gated-op field that a backend without it refuses is refused by name, a graph without any is
/// accepted, and every bias is in its op's reads.
#[test]
fn gated_fields_are_refused_by_name() {
    let moe = |act, set: [bool; 5]| {
        let mut g = Graph::new();
        let t = |g: &mut Graph| g.weight(TensorDesc::new(vec![4], DType::F32));
        let x = t(&mut g);
        let b: Vec<Option<TensorId>> = set.iter().map(|&s| s.then(|| t(&mut g))).collect();
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router: x,
            gate_exps: x,
            up_exps: x,
            down_exps: x,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            ungated: false,
            router_ne: 0,
            dst: x,
            ne: 4,
            n_expert: 1,
            n_used: 1,
            n_ff_exp: 4,
            scale: 1.0,
            act,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: b[4],
            router_b: b[0],
            gate_exps_b: b[1],
            up_exps_b: b[2],
            down_exps_b: b[3],
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        (g, b)
    };
    let off = [false; 5];
    assert_eq!(
        check_unimplemented_gated_fields(&moe(Activation::Silu, off).0),
        Ok(())
    );
    // `exp_probs_b` is every backend's.
    let epb = [false, false, false, false, true];
    assert_eq!(
        check_unimplemented_gated_fields(&moe(Activation::Silu, epb).0),
        Ok(())
    );
    let refused = |g: &Graph, what: &str| {
        let e = check_unimplemented_gated_fields(g).expect_err(what);
        assert!(e.contains(what), "{e}");
    };
    refused(&moe(Activation::SwigluOai, off).0, "Activation::SwigluOai");
    refused(
        &moe(
            Activation::Situ {
                beta: 20.0,
                linear_beta: 30.0,
            },
            off,
        )
        .0,
        "Activation::Situ",
    );
    for (i, name) in ["router_b", "gate_exps_b", "up_exps_b", "down_exps_b"]
        .into_iter()
        .enumerate()
    {
        let mut set = off;
        set[i] = true;
        let (g, b) = moe(Activation::Silu, set);
        refused(&g, name);
        let id = b[i].expect("set");
        assert!(g.ops[0].io().0.contains(&id), "{name} is not read by io()");
        let mut visited = false;
        g.ops[0].visit_io(|t| visited |= t == id, |_| {});
        assert!(visited, "{name} is not read by visit_io");
    }
    for fused in [false, true] {
        let mut g = Graph::new();
        let x = g.weight(TensorDesc::new(vec![4], DType::F32));
        let (rows, nff, act, swiglu_clamp) = (1, 4, Activation::SwigluOai, None);
        g.push(if fused {
            Op::GatedActFused {
                gu: x,
                dst: x,
                rows,
                nff,
                act,
                swiglu_clamp,
            }
        } else {
            Op::GatedAct {
                gate: x,
                up: x,
                dst: x,
                rows,
                nff,
                act,
                up_off: 0,
                up_stride: 0,
                gate_stride: 0,
                gate_block_width: 0,
                swiglu_clamp,
            }
        });
        refused(&g, "Activation::SwigluOai");
    }
    let mut g = Graph::new();
    let x = g.weight(TensorDesc::new(vec![4], DType::F32));
    let bias = g.weight(TensorDesc::new(vec![1], DType::F32));
    g.push(Op::MoeRoute {
        router_x: x,
        router: x,
        exp_probs_b: None,
        router_b: Some(bias),
        dst_ids: x,
        dst_scores: None,
        ne: 4,
        n_expert: 1,
        n_used: 1,
        gating: MoeGating::Softmax,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    });
    refused(&g, "router_b");
    assert!(
        g.ops[0].io().0.contains(&bias),
        "router_b is not read by io()"
    );
    let mut visited = false;
    g.ops[0].visit_io(|t| visited |= t == bias, |_| {});
    assert!(visited, "router_b is not read by visit_io");
}
