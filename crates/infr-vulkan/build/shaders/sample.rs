//! Sampling builds, with the gather, softmax and decode-replay ops that sit among them.

use super::Entry;

pub(super) const SAMPLE: &[Entry] = &[
    // DeepSeek V3.2 lightning indexer top-k key selection (Op::LightningIndexer), and the
    // expansion of its indices into the additive score mask `Op::Mla` adds (Op::TopkMask).
    ("lightning_indexer", "lightning_indexer", &[]),
    (
        "lightning_indexer",
        "lightning_indexer_dyn",
        &["-DUSE_PARAMS"],
    ),
    (
        "lightning_indexer",
        "lightning_indexer_mask",
        &["-DTOPK_MASK"],
    ),
    (
        "lightning_indexer",
        "lightning_indexer_mask_dyn",
        &["-DTOPK_MASK", "-DUSE_PARAMS"],
    ),
    (
        "lightning_indexer",
        "lightning_indexer_cand_src",
        &["-DCAND_SRC"],
    ),
    (
        "lightning_indexer",
        "lightning_indexer_cand_src_dyn",
        &["-DCAND_SRC", "-DUSE_PARAMS"],
    ),
    (
        "lightning_indexer",
        "lightning_indexer_cand_dst",
        &["-DCAND_DST"],
    ),
    (
        "lightning_indexer",
        "lightning_indexer_cand_dst_dyn",
        &["-DCAND_DST", "-DUSE_PARAMS"],
    ),
    // MiniMax M3 sparse attention indexer (Op::MsaIndexer).
    ("msa_indexer", "msa_indexer", &[]),
    ("msa_indexer", "msa_indexer_dyn", &["-DUSE_PARAMS"]),
    ("msa_indexer", "msa_indexer_q16", &["-DQ_F16"]),
    (
        "msa_indexer",
        "msa_indexer_q16_dyn",
        &["-DQ_F16", "-DUSE_PARAMS"],
    ),
    ("topk_mask", "topk_mask", &[]),
    // DeepSeek V4 Sinkhorn hyper-connections (Op::HyperConnectMix / Pre / Post). `-DGATES`
    // adds the `post` + `comb` outputs; without it the mix kernel is `build_hc_head`'s
    // pre-only form, whose `mixes` is the pre chunk alone.
    ("hyper_mix", "hyper_mix", &[]),
    ("hyper_mix", "hyper_mix_gates", &["-DGATES"]),
    ("hyper_mix", "hyper_mix_indep", &["-DINDEP"]),
    ("hyper_pre", "hyper_pre", &[]),
    ("hyper_pre_gated", "hyper_pre_gated", &[]),
    ("hyper_post", "hyper_post", &[]),
    ("hyper_post_indep", "hyper_post_indep", &[]),
    ("hyper_post_indep", "hyper_post_gated", &["-DGATED"]),
    // DeepSeek V4 compressor pooling (Op::CompressPool) — per-channel softmax over the window
    // axis, then the weighted average.
    ("compress_pool", "compress_pool", &[]),
    // Pooled sparse-indexer key builder (Op::IndexPool) and pool scoring / top-k selection /
    // causal mask expansion (Op::IndexPoolSelect, plain and `-DTAIL_IDXS`).
    ("index_pool", "index_pool", &[]),
    ("index_pool_select", "index_pool_select", &[]),
    (
        "index_pool_select",
        "index_pool_select_dyn",
        &["-DUSE_PARAMS"],
    ),
    (
        "index_pool_select",
        "index_pool_select_tail",
        &["-DTAIL_IDXS"],
    ),
    (
        "index_pool_select",
        "index_pool_select_tail_dyn",
        &["-DTAIL_IDXS", "-DUSE_PARAMS"],
    ),
    // DeepSeek V4 compressor source gather (Op::GatherRows) — f32 rows by i32 index, a column
    // window of each, into the grouped `[blocks, window, n]` layout compress_pool reads.
    ("gather_rows", "gather_rows", &[]),
    ("softmax", "softmax", &[]),
    // DiffusionGemma denoise self-conditioning perf: scale read from a device buffer instead
    // of a push constant (see `Op::Softmax::scale_buf`'s doc + `Recorder::softmax_dyn`).
    ("softmax", "softmax_dyn", &["-DUSE_SCALE_BUF"]),
];

pub(super) const GATHER: &[Entry] = &[
    // Embedding-row gather+dequant (Op::EmbedGather): one .spv per table format.
    ("embed_gather", "embed_gather_f32", &["-DFMT_F32"]),
    ("embed_gather", "embed_gather_q8_0", &["-DFMT_Q8_0"]),
    ("embed_gather", "embed_gather_bf16", &["-DFMT_BF16"]),
    ("embed_gather", "embed_gather_f16", &["-DFMT_F16"]),
    ("embed_gather", "embed_gather_q4_0", &["-DFMT_Q4_0"]),
    ("embed_gather", "embed_gather_q4_1", &["-DFMT_Q4_1"]),
    ("embed_gather", "embed_gather_q5_0", &["-DFMT_Q5_0"]),
    ("embed_gather", "embed_gather_q5_1", &["-DFMT_Q5_1"]),
    ("embed_gather", "embed_gather_q2k", &["-DFMT_Q2K"]),
    ("embed_gather", "embed_gather_q3k", &["-DFMT_Q3K"]),
    ("embed_gather", "embed_gather_q4k", &["-DFMT_Q4K"]),
    ("embed_gather", "embed_gather_q5k", &["-DFMT_Q5K"]),
    ("embed_gather", "embed_gather_q6k", &["-DFMT_Q6K"]),
    ("embed_gather", "embed_gather_iq4nl", &["-DFMT_IQ4NL"]),
    ("embed_gather", "embed_gather_iq4xs", &["-DFMT_IQ4XS"]),
    ("embed_gather", "embed_gather_mxfp4", &["-DFMT_MXFP4"]),
    ("embed_gather", "embed_gather_nvfp4", &["-DFMT_NVFP4"]),
    ("embed_gather", "embed_gather_tq1_0", &["-DFMT_TQ1_0"]),
    ("embed_gather", "embed_gather_tq2_0", &["-DFMT_TQ2_0"]),
    (
        "embed_gather",
        "embed_gather_iq1s",
        &["-DFMT_IQ1S", "-DUSE_GRID"],
    ),
    (
        "embed_gather",
        "embed_gather_iq1m",
        &["-DFMT_IQ1M", "-DUSE_GRID"],
    ),
    (
        "embed_gather",
        "embed_gather_iq2xxs",
        &["-DFMT_IQ2XXS", "-DUSE_GRID"],
    ),
    (
        "embed_gather",
        "embed_gather_iq2xs",
        &["-DFMT_IQ2XS", "-DUSE_GRID"],
    ),
    (
        "embed_gather",
        "embed_gather_iq2s",
        &["-DFMT_IQ2S", "-DUSE_GRID"],
    ),
    (
        "embed_gather",
        "embed_gather_iq3xxs",
        &["-DFMT_IQ3XXS", "-DUSE_GRID"],
    ),
    (
        "embed_gather",
        "embed_gather_iq3s",
        &["-DFMT_IQ3S", "-DUSE_GRID"],
    ),
    // Q2_0 (Bonsai ternary): the shipped Bonsai GGUFs quantize token_embd.weight itself as
    // Q2_0, so the gather kernel needs the format or prefill falls back to host embedding.
    ("embed_gather", "embed_gather_q2_0", &["-DFMT_Q2_0"]),
    // PQ2_0 Bonsai 2 files quantize token_embd.weight as PQ2_0 too.
    (
        "embed_gather",
        "embed_gather_pq2_0",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
    ),
    // Bonsai's Q1_0 files quantize token_embd.weight as Q1_0; PQ1_0 rides along.
    ("embed_gather", "embed_gather_q1_0", &["-DFMT_Q1_0"]),
    (
        "embed_gather",
        "embed_gather_pq1_0",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u"],
    ),
    // PTQ1_0 Bonsai 2 files quantize token_embd.weight as PTQ1_0.
    (
        "embed_gather",
        "embed_gather_ptq1_0",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128"],
    ),
    // DiffusionGemma's `sc_embT` build (`Backend::build_sc_embt`): dequantize + transpose a
    // resident `token_embd` table into the f16 `[ne, vocab]` weight, one .spv per table format
    // (the same roster as embed_gather's).
    ("embed_transpose", "embed_transpose_f32", &["-DFMT_F32"]),
    ("embed_transpose", "embed_transpose_q8_0", &["-DFMT_Q8_0"]),
    ("embed_transpose", "embed_transpose_bf16", &["-DFMT_BF16"]),
    ("embed_transpose", "embed_transpose_f16", &["-DFMT_F16"]),
    ("embed_transpose", "embed_transpose_q4_0", &["-DFMT_Q4_0"]),
    ("embed_transpose", "embed_transpose_q4_1", &["-DFMT_Q4_1"]),
    ("embed_transpose", "embed_transpose_q5_0", &["-DFMT_Q5_0"]),
    ("embed_transpose", "embed_transpose_q5_1", &["-DFMT_Q5_1"]),
    ("embed_transpose", "embed_transpose_q2k", &["-DFMT_Q2K"]),
    ("embed_transpose", "embed_transpose_q3k", &["-DFMT_Q3K"]),
    ("embed_transpose", "embed_transpose_q4k", &["-DFMT_Q4K"]),
    ("embed_transpose", "embed_transpose_q5k", &["-DFMT_Q5K"]),
    ("embed_transpose", "embed_transpose_q6k", &["-DFMT_Q6K"]),
    ("embed_transpose", "embed_transpose_iq4nl", &["-DFMT_IQ4NL"]),
    ("embed_transpose", "embed_transpose_iq4xs", &["-DFMT_IQ4XS"]),
    ("embed_transpose", "embed_transpose_mxfp4", &["-DFMT_MXFP4"]),
    ("embed_transpose", "embed_transpose_nvfp4", &["-DFMT_NVFP4"]),
    ("embed_transpose", "embed_transpose_tq1_0", &["-DFMT_TQ1_0"]),
    ("embed_transpose", "embed_transpose_tq2_0", &["-DFMT_TQ2_0"]),
    (
        "embed_transpose",
        "embed_transpose_iq1s",
        &["-DFMT_IQ1S", "-DUSE_GRID"],
    ),
    (
        "embed_transpose",
        "embed_transpose_iq1m",
        &["-DFMT_IQ1M", "-DUSE_GRID"],
    ),
    (
        "embed_transpose",
        "embed_transpose_iq2xxs",
        &["-DFMT_IQ2XXS", "-DUSE_GRID"],
    ),
    (
        "embed_transpose",
        "embed_transpose_iq2xs",
        &["-DFMT_IQ2XS", "-DUSE_GRID"],
    ),
    (
        "embed_transpose",
        "embed_transpose_iq2s",
        &["-DFMT_IQ2S", "-DUSE_GRID"],
    ),
    (
        "embed_transpose",
        "embed_transpose_iq3xxs",
        &["-DFMT_IQ3XXS", "-DUSE_GRID"],
    ),
    (
        "embed_transpose",
        "embed_transpose_iq3s",
        &["-DFMT_IQ3S", "-DUSE_GRID"],
    ),
    ("embed_transpose", "embed_transpose_q2_0", &["-DFMT_Q2_0"]),
    (
        "embed_transpose",
        "embed_transpose_pq2_0",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
    ),
    ("embed_transpose", "embed_transpose_q1_0", &["-DFMT_Q1_0"]),
    (
        "embed_transpose",
        "embed_transpose_pq1_0",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u"],
    ),
    (
        "embed_transpose",
        "embed_transpose_ptq1_0",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128"],
    ),
    // I32 lookup-table row gather (Op::GatherI32): DeepSeek V4's token-id → expert-id
    // `ffn_gate_tid2eid` selection. Format-free (integers are copied), so one build.
    ("gather_i32", "gather_i32", &[]),
    // Chained-decode id ring log (ring[pos & 63] = sampled id) — see id_log.comp.
    ("id_log", "id_log", &[]),
    // Chained-decode history log (hist[seed_len + pos - (prompt_len - 1)] = sampled id) —
    // see hist_log.comp.
    ("hist_log", "hist_log", &[]),
    // On-device repetition, presence, and frequency penalties (Op::Penalties) — static and
    // record-once/chained (`-DDYN`) builds; see penalties.comp.
    ("penalties", "penalties", &[]),
    ("penalties", "penalties_dyn", &["-DDYN"]),
    // Device-side decode-replay params advance ([pos, kv_len] += 1) — see params_advance.comp.
    ("params_advance", "params_advance", &[]),
    // Two-stage vocab-scale stochastic sampler (Op::Sample): per-slice top-k candidates,
    // then select+softmax+nucleus+CDF over the union.
    ("sample_topk", "sample_topk_part", &[]),
    ("sample_topk", "sample_topk", &["-DPASS2"]),
    // Chained-decode variant: stage 2 reads `u` from a 64-slot ring keyed by the self-advancing
    // `params[0]` instead of a 1-float buffer — see sample_topk.comp's CHAIN doc.
    ("sample_topk", "sample_topk_chain", &["-DPASS2", "-DCHAIN"]),
    // Two-stage greedy argmax (Op::Argmax): slice partials, then a one-workgroup reduce.
    ("argmax", "argmax_part", &[]),
    ("argmax", "argmax", &["-DPASS2"]),
    // Two-stage fused argmax+top1-prob (Op::ArgmaxProb, MTP draft-loop accept): same shape as
    // argmax, plus an online-softmax sum_exp carried alongside the (max, idx) reduction.
    ("argmax_prob", "argmax_prob_part", &[]),
    ("argmax_prob", "argmax_prob", &["-DPASS2"]),
    // DiffusionGemma (docs/models/diffusion-gemma.md): fused per-row entropy-bound
    // sampler reduction — argmax/entropy/CDF-sample over [rows, vocab] logits on-GPU.
    ("dg_eb_sample", "dg_eb_sample", &[]),
    // DiffusionGemma's canvas step (Backend::canvas_step): the entropy-bound acceptance, the
    // renoise choice, the canvas update and the stop test over one 256-row workgroup.
    ("dg_canvas_step", "dg_canvas_step", &[]),
    // Experimental sparse self-conditioning soft-embedding (Op::ExpSparseSoft, the
    // kernels.exp_sparse_sc knob): row top-K probabilities + weighted embedding-row gather.
    ("exp_sparse_sc", "exp_sparse_sc", &[]),
];
