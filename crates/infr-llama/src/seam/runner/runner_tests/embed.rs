//! Sequence embedding unit tests: `Last`, `Mean`, `Cls` pooling, L2 normalization, Matryoshka
//! truncation, `add_eos_token` tokenization, and warm KV session reuse.

use super::EngineConfig;
use super::bound::load_cpu;
use super::decode::DecodeGateSpy;
use super::harness::{Q35_NE, Q35_VOCAB, llama_gguf, open_synthetic, q35_values};
use crate::chat::{ChatModel, CpuDenseChat};
use crate::seam::TokenEmbd;
use crate::seam::job::EmbedTap;
use crate::{PoolingType, SeamModel, l2_normalize, truncate_and_l2_normalize};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

const NFF: usize = 32;
const HD: usize = Q35_NE / 2;
const EOS_ID: u32 = Q35_VOCAB as u32 - 1;

pub(super) fn qwen3_embed_model(pooling_type: Option<u32>, add_eos: bool) -> SyntheticModel {
    let mut seed = 1u64;
    let mut next_tensor = |name: String, shape: Vec<usize>, base: f32| {
        let len = shape.iter().product();
        let data = q35_values(len, seed, base);
        seed += 1;
        TensorSpec::new(name, shape, Fill::Exact(data))
    };

    let mut tensors = vec![
        next_tensor("token_embd.weight".into(), vec![Q35_NE, Q35_VOCAB], 0.0),
        next_tensor("output_norm.weight".into(), vec![Q35_NE], 1.0),
        next_tensor("output.weight".into(), vec![Q35_NE, Q35_VOCAB], 0.0),
    ];
    for (name, shape, base) in [
        ("attn_norm", vec![Q35_NE], 1.0),
        ("attn_q", vec![Q35_NE, 2 * HD], 0.0),
        ("attn_k", vec![Q35_NE, 2 * HD], 0.0),
        ("attn_v", vec![Q35_NE, 2 * HD], 0.0),
        ("attn_q_norm", vec![HD], 1.0),
        ("attn_k_norm", vec![HD], 1.0),
        ("attn_output", vec![2 * HD, Q35_NE], 0.0),
        ("ffn_norm", vec![Q35_NE], 1.0),
        ("ffn_gate", vec![Q35_NE, NFF], 0.0),
        ("ffn_up", vec![Q35_NE, NFF], 0.0),
        ("ffn_down", vec![NFF, Q35_NE], 0.0),
    ] {
        tensors.push(next_tensor(format!("blk.0.{name}.weight"), shape, base));
    }

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("qwen3".into())),
        ("qwen3.block_count".into(), Meta::U32(1)),
        ("qwen3.context_length".into(), Meta::U32(2048)),
        ("qwen3.embedding_length".into(), Meta::U32(Q35_NE as u32)),
        ("qwen3.feed_forward_length".into(), Meta::U32(NFF as u32)),
        ("qwen3.attention.head_count".into(), Meta::U32(2)),
        ("qwen3.attention.head_count_kv".into(), Meta::U32(2)),
        ("qwen3.attention.key_length".into(), Meta::U32(HD as u32)),
        ("qwen3.attention.value_length".into(), Meta::U32(HD as u32)),
        (
            "qwen3.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("qwen3.rope.dimension_count".into(), Meta::U32(HD as u32)),
        ("qwen3.rope.freq_base".into(), Meta::F32(10000.0)),
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Meta::StrArr(
                (0..Q35_VOCAB)
                    .map(|i| match i {
                        0 => "<bos>".to_string(),
                        n if n == Q35_VOCAB - 1 => "<eos>".to_string(),
                        n => ((b'a' + (n as u8 - 1)) as char).to_string(),
                    })
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            Meta::I32Arr(vec![1; Q35_VOCAB]),
        ),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(EOS_ID)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
        ("tokenizer.ggml.add_eos_token".into(), Meta::Bool(add_eos)),
    ];
    if let Some(p) = pooling_type {
        meta.push(("qwen3.pooling_type".into(), Meta::U32(p)));
    }
    SyntheticModel { meta, tensors }
}

fn load_qwen3(tag: &str, pooling_type: Option<u32>, add_eos: bool, ubatch: usize) -> SeamModel {
    let tmp = TempGguf::write(tag, &qwen3_embed_model(pooling_type, add_eos));
    load_cpu(&tmp, |ec: &mut EngineConfig| {
        ec.device.ubatch = Some(ubatch);
        ec.kernels.cpu.reference = true;
    })
}

/// Independently extract post-final-norm hidden states through the LM-head reference path
/// (`verify_rows_cpu_with_h`), pool according to `pooling`, and L2-normalize.
fn oracle_embedding(model: &SeamModel, tokens: &[u32], pooling: PoolingType) -> Vec<f32> {
    let embd = std::sync::OnceLock::new();
    let tok_embd = crate::seam::TokenEmbd::new(&embd, model.gguf(), model.config());
    let (_logits, h) = crate::seam::verify_rows_cpu_with_h(
        model.gguf(),
        model.config(),
        model.engine_cfg(),
        tok_embd,
        model.per_layer_embd(),
        tokens,
    )
    .expect("oracle rows");
    let ne = model.config().n_embd;
    assert_eq!(h.len(), tokens.len() * ne);
    let mut pooled = vec![0.0f64; ne];
    match pooling {
        PoolingType::Last => {
            let row = &h[(tokens.len() - 1) * ne..];
            for (dst, &src) in pooled.iter_mut().zip(row) {
                *dst = f64::from(src);
            }
        }
        PoolingType::Mean => {
            for row in h.chunks_exact(ne) {
                for (dst, &src) in pooled.iter_mut().zip(row) {
                    *dst += f64::from(src);
                }
            }
            let inv = 1.0 / (tokens.len() as f64);
            for dst in &mut pooled {
                *dst *= inv;
            }
        }
        PoolingType::Cls => {
            for (dst, &src) in pooled.iter_mut().zip(&h[..ne]) {
                *dst = f64::from(src);
            }
        }
        other => panic!("unsupported pooling in oracle: {other:?}"),
    }
    let mut out: Vec<f32> = pooled.into_iter().map(|v| v as f32).collect();
    l2_normalize(&mut out);
    out
}

fn assert_vec_close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    let norm: f64 = got.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    assert!((norm.sqrt() - 1.0).abs() < 1e-5, "not unit norm: {norm}");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "elem {i}: got {g}, want {w} (diff {})",
            (g - w).abs()
        );
    }
}

#[test]
fn last_mean_and_cls_pooling_match_analytical_hidden_states_across_prompt_shapes() {
    let cases = [
        ("embed-last", Some(3), PoolingType::Last),
        ("embed-default-last", None, PoolingType::Last),
        ("embed-mean", Some(1), PoolingType::Mean),
        ("embed-cls", Some(2), PoolingType::Cls),
    ];
    for (tag, raw_pooling, expected) in cases {
        let model = load_qwen3(tag, raw_pooling, false, 8);
        assert_eq!(model.config().effective_pooling_type(), expected);
        // Single-token decode step, multi-token single prefill, and multi-chunk prefill.
        for tokens in [
            vec![1],
            vec![1, 2, 3, 4, 5],
            (0..20).map(|i| (i % 14) + 1).collect::<Vec<u32>>(),
        ] {
            let got = model.embed_ids(&tokens).expect("embed_ids");
            let want = oracle_embedding(&model, &tokens, expected);
            assert_vec_close(&got, &want, 1e-5);
        }
    }
    let last_m = load_qwen3("embed-cmp-last", Some(3), false, 8);
    let mean_m = load_qwen3("embed-cmp-mean", Some(1), false, 8);
    let cls_m = load_qwen3("embed-cmp-cls", Some(2), false, 8);
    let prompt = [1, 4, 7, 9];
    let v_last = last_m.embed_ids(&prompt).unwrap();
    let v_mean = mean_m.embed_ids(&prompt).unwrap();
    let v_cls = cls_m.embed_ids(&prompt).unwrap();
    assert_ne!(v_last, v_mean, "Last and Mean pooling must differ");
    assert_ne!(v_last, v_cls, "Last and Cls pooling must differ");
    assert_ne!(v_mean, v_cls, "Mean and Cls pooling must differ");
}

#[test]
fn text_embedding_honors_add_eos_token_and_matches_token_path() {
    let without_eos = load_qwen3("embed-no-eos", Some(3), false, 8);
    let with_eos = load_qwen3("embed-with-eos", Some(3), true, 8);
    let ids_plain = without_eos.encode_for_embedding("ab").unwrap();
    let ids_eos = with_eos.encode_for_embedding("ab").unwrap();
    assert_eq!(ids_plain.len(), 2);
    assert_eq!(ids_eos.last().copied(), Some(EOS_ID));
    assert_eq!(ids_eos.len(), ids_plain.len() + 1);

    let from_text = with_eos.embed("ab").unwrap();
    let from_ids = with_eos.embed_ids(&ids_eos).unwrap();
    assert_vec_close(&from_text, &from_ids, 1e-6);
}

#[test]
fn session_embeddings_preserve_accuracy_across_warm_calls_for_all_pooling_modes() {
    for (tag, raw, reuse_expected) in [
        ("embed-sess-last", 3, true),
        ("embed-sess-mean", 1, false),
        ("embed-sess-cls", 2, false),
    ] {
        let model = load_qwen3(tag, Some(raw), false, 8);
        let cold_long = model.embed_ids(&[1, 2, 3, 4]).unwrap();
        let mut chat = CpuDenseChat::new(model);
        let (_v1, cached1) = chat.embed_ids_with_stats(&[1, 2, 3], None).unwrap();
        assert_eq!(cached1, 0);
        let (warm_long, cached2) = chat.embed_ids_with_stats(&[1, 2, 3, 4], None).unwrap();
        if reuse_expected {
            assert_eq!(cached2, 3, "{tag} should reuse prefix for Last pooling");
        } else {
            assert_eq!(cached2, 0, "{tag} must reset prefix for non-Last pooling");
        }
        assert_vec_close(&warm_long, &cold_long, 1e-5);
    }
}

#[test]
fn none_and_rank_pooling_models_are_refused_cleanly() {
    for (tag, raw) in [("embed-none", 0), ("embed-rank", 4)] {
        let model = load_qwen3(tag, Some(raw), false, 8);
        let err = model
            .embed_ids(&[1, 2])
            .expect_err("must refuse non-embedding pooling");
        assert!(
            err.downcast_ref::<crate::EmbeddingsUnsupported>().is_some(),
            "unexpected error for {tag}: {err}"
        );
    }
}

#[test]
fn matryoshka_dimensions_truncates_renormalizes_and_refuses_invalid_bounds() {
    let model = load_qwen3("embed-matryoshka", Some(3), false, 8);
    let full = model.embed_ids(&[1, 2, 3]).unwrap();
    assert_eq!(full.len(), Q35_NE);

    let mut trunc = full.clone();
    truncate_and_l2_normalize(&mut trunc, 8).expect("valid dimensions");
    assert_eq!(trunc.len(), 8);
    let mut manual = full[..8].to_vec();
    l2_normalize(&mut manual);
    assert_vec_close(&trunc, &manual, 1e-6);

    assert!(truncate_and_l2_normalize(&mut full.clone(), 0).is_err());
    assert!(truncate_and_l2_normalize(&mut full.clone(), Q35_NE + 1).is_err());
}

#[test]
fn llama_embedding_cli_agrees_with_synthetic_qwen3_last_pooling_when_installed() {
    let Some(path_var) = std::env::var_os("PATH") else {
        return;
    };
    let found = std::env::split_paths(&path_var).any(|dir| {
        let bin = dir.join("llama-embedding");
        bin.is_file()
    });
    if !found {
        return;
    }
    let tmp = TempGguf::write("embed-llama-cmp", &qwen3_embed_model(Some(3), false));
    let output = std::process::Command::new("llama-embedding")
        .arg("-m")
        .arg(tmp.path())
        .arg("--no-warmup")
        .arg("-p")
        .arg("abc")
        .arg("--pooling")
        .arg("last")
        .arg("--embd-normalize")
        .arg("2")
        .arg("--embd-output-format")
        .arg("array")
        .output();
    let Ok(out) = output else {
        return;
    };
    if !out.status.success() {
        eprintln!(
            "skipping llama-embedding check: status={:?} stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let Ok(arr) = serde_json::from_str::<Vec<Vec<f32>>>(stdout.trim()) else {
        eprintln!("skipping llama-embedding check: unparsed stdout={stdout:?}");
        return;
    };
    let llama_vec = arr.first().expect("llama-embedding returned empty array");
    let model = load_cpu(&tmp, |ec: &mut EngineConfig| {
        ec.kernels.cpu.reference = true;
    });
    let infr_vec = model.embed("abc").expect("infr embed");
    assert_eq!(infr_vec.len(), llama_vec.len());
    let dot: f64 = infr_vec
        .iter()
        .zip(llama_vec.iter())
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    assert!(
        dot > 0.999,
        "cosine similarity against llama-embedding too low: {dot}"
    );
}

#[test]
fn embedding_length_out_sizes_causal_embeddings_while_keeping_logits_on_vocab() {
    for (tag, out_dim, pooling_raw, pooling) in [
        ("embed-out-narrow-last", Q35_NE / 2, 3, PoolingType::Last),
        ("embed-out-wide-mean", Q35_NE * 2, 1, PoolingType::Mean),
        ("embed-out-wide-cls", Q35_NE + 4, 2, PoolingType::Cls),
    ] {
        let mut spec = qwen3_embed_model(Some(pooling_raw), false);
        spec.meta.push((
            "qwen3.embedding_length_out".into(),
            Meta::U32(out_dim as u32),
        ));
        let tmp = TempGguf::write(tag, &spec);
        let model = load_cpu(&tmp, |ec: &mut EngineConfig| {
            ec.device.ubatch = Some(4);
            ec.kernels.cpu.reference = true;
        });
        assert_eq!(model.config().n_embd, Q35_NE);
        assert_eq!(model.config().n_embd_out, out_dim);
        assert_eq!(model.config().embed_out_dim(), out_dim);
        assert_eq!(model.config().lm_head_vocab(), Q35_VOCAB);

        // Logits / generation still run with `[n_embd, vocab]` unaffected.
        let logits = model.prefill_logits_cpu(&[1, 2, 3]).expect("logits");
        assert_eq!(logits.len(), Q35_VOCAB);

        for tokens in [vec![1], vec![1, 2, 3], vec![1, 2, 3, 4, 5, 6]] {
            let got = model.embed_ids(&tokens).expect("embed_ids");
            assert_eq!(got.len(), out_dim, "{tag} len={}", tokens.len());

            // Independently verify against the unnormalized oracle hidden rows resized to
            // `out_dim` (sliced or zero-padded) before pooling and L2 normalization.
            let embd = std::sync::OnceLock::new();
            let tok_embd = crate::seam::TokenEmbd::new(&embd, model.gguf(), model.config());
            let (_logits, h) = crate::seam::verify_rows_cpu_with_h(
                model.gguf(),
                model.config(),
                model.engine_cfg(),
                tok_embd,
                model.per_layer_embd(),
                &tokens,
            )
            .expect("oracle rows");
            let mut pooled = vec![0.0f64; out_dim];
            let copy_n = Q35_NE.min(out_dim);
            match pooling {
                PoolingType::Last => {
                    let row = &h[(tokens.len() - 1) * Q35_NE..];
                    for (dst, &src) in pooled[..copy_n].iter_mut().zip(&row[..copy_n]) {
                        *dst = f64::from(src);
                    }
                }
                PoolingType::Mean => {
                    for row in h.as_chunks::<Q35_NE>().0 {
                        for (dst, &src) in pooled[..copy_n].iter_mut().zip(&row[..copy_n]) {
                            *dst += f64::from(src);
                        }
                    }
                    let inv = 1.0 / (tokens.len() as f64);
                    for dst in &mut pooled {
                        *dst *= inv;
                    }
                }
                PoolingType::Cls => {
                    for (dst, &src) in pooled[..copy_n].iter_mut().zip(&h[..copy_n]) {
                        *dst = f64::from(src);
                    }
                }
                other => panic!("unexpected pooling: {other:?}"),
            }
            let mut want: Vec<f32> = pooled.into_iter().map(|v| v as f32).collect();
            l2_normalize(&mut want);
            assert_vec_close(&got, &want, 1e-5);
        }
    }
}

/// When `hc_mult == 1` (`hc.hcw == n_embd`) and `{arch}.embedding_length_out` is unset (`0`),
/// `h_embed` must copy post-`output_norm` `lm_in` rather than pre-`output_norm` `hc.hcr[0]`.
#[test]
fn hc_mult_one_without_embedding_length_out_reads_post_norm_lm_in() {
    use super::super::f32d;
    use super::super::scratch::HcScratch;
    use super::super::tail::{TailCtx, emit_lm_head};
    use infr_core::graph::{Graph, Op};
    use infr_core::tensor::{DType, TensorDesc};

    let build_tail = |mut cfg: crate::Config| {
        let ne = cfg.n_embd;
        let hcw = cfg.hc_mult * ne;
        let mut g = Graph::new();
        let hidden = g.internal(f32d(ne));
        let hn = g.internal(f32d(ne));
        let hcr0 = g.internal(f32d(hcw));
        let w_out_norm = g.weight(TensorDesc::new(vec![ne], DType::F32));
        let dummy = g.internal(f32d(1));
        cfg.norm_eps = 1e-6;
        let tail = TailCtx {
            c: &cfg,
            batch: 1,
            start_pos: 0,
            ne,
            eps: cfg.norm_eps,
            logits_rows: 0,
            h_rows: 1,
            h_embed: true,
            copy_logits_to_host: false,
            gpu_argmax: false,
            gpu_sample: false,
            gpu_penalties: None,
            sampler: crate::sampling::Sampler::default(),
            hidden,
            hn,
            res_bank: None,
            res_cur: None,
            output_res_score: None,
            logits: None,
            w_out_norm: Some(w_out_norm),
            w_out_norm_b: None,
            w_lm: None,
            hadamard: &None,
            hc_head: None,
            q4_hc_head: None,
            altup_unembd_proj: None,
            hc_carry: false,
            hc_ones: None,
            ln_zero: None,
            hc: HcScratch {
                hcw,
                hcr: [hcr0, dummy],
                hc_normed: dummy,
                hc_mixes: dummy,
                hc_hmixes: dummy,
                hc_pre: dummy,
                hc_pre_prev: dummy,
                hc_post: dummy,
                hc_comb: dummy,
                hc_lo: dummy,
                hc_gate: dummy,
                hc_inject: dummy,
            },
        };
        let mut step_f32 = Vec::new();
        let (h_out, _, _, _, _, _) = emit_lm_head(&mut g, &tail, &mut step_f32);
        (g, h_out.expect("h_out"), hn, hcr0)
    };

    // hc_mult == 1 (hy_v4 / deepseek4), embedding_length_out unset (0): must read post-norm `hn`.
    let hy1 = crate::Config {
        hy_v4: true,
        hc_mult: 1,
        n_embd: 16,
        n_embd_out: 0,
        ..Default::default()
    };
    let (g1, ho1, hn1, hcr1) = build_tail(hy1);
    let copy1 = g1
        .ops
        .iter()
        .find_map(|op| match *op {
            Op::Copy { src, dst, n, .. } if dst == ho1 => Some((src, n)),
            _ => None,
        })
        .expect("h_out copy");
    assert_eq!(copy1, (hn1, 16));
    assert_ne!(copy1.0, hcr1);

    // Contrast: hc_mult == 4 with embedding_length_out == 4 * n_embd taps uncollapsed `hcr[0]`.
    let ds4 = crate::Config {
        deepseek4: true,
        hc_mult: 4,
        n_embd: 16,
        n_embd_out: 64,
        ..Default::default()
    };
    let (g4, ho4, hn4, hcr4) = build_tail(ds4);
    let copy4 = g4
        .ops
        .iter()
        .find_map(|op| match *op {
            Op::Copy { src, dst, n, .. } if dst == ho4 => Some((src, n)),
            _ => None,
        })
        .expect("h_out copy");
    assert_eq!(copy4, (hcr4, 64));
    assert_ne!(copy4.0, hn4);
}

/// A bidirectional encoder's whole pass runs under the `StepGate`: it records on the command pool
/// every slot of a `--parallel` engine shares.
#[test]
fn a_bidirectional_embedding_runs_under_the_step_gate() {
    use std::sync::Arc;

    let mut model = llama_gguf("llama-embed", None);
    model
        .meta
        .push(("llama-embed.attention.causal".into(), Meta::Bool(false)));
    let (g, cfg) = open_synthetic("embed-gate", &model);
    assert!(cfg.non_causal, "the model is not bidirectional");
    let ec = EngineConfig::default();
    let gate = Arc::new(crate::sampling::StepGate::new());
    let spy = DecodeGateSpy::new(Arc::clone(&gate), false, None).holding_every_call();
    let bind = crate::seam::cpu_upload_bind(&spy.cpu);
    let req =
        crate::sampling::RequestCtx::with_gate(crate::sampling::RequestSampling::default(), gate);
    let embd = std::sync::OnceLock::new();
    let mut out = Vec::new();
    super::generate_dense_backend(
        &spy,
        &bind,
        &g,
        &cfg,
        &ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &[1, 2, 3],
        0,
        |_| {},
        &mut None,
        32,
        super::ForwardJob {
            req: Some(&req),
            embed: Some(EmbedTap {
                pooling: cfg.effective_pooling_type(),
                out: &mut out,
            }),
            ..Default::default()
        },
    )
    .expect("embedding");
    assert_eq!(out.len(), Q35_NE);
    assert!(spy.execs.load(std::sync::atomic::Ordering::Relaxed) >= 1);
}
