//! Norm and rotary-embedding builds.

use super::Entry;

pub(super) const NORM: &[Entry] = &[
    // Per-token 8-bit absmax activation rounding (`Op::ActQuant`, BitNet b1.58), and its 1024-
    // thread vec4 decode twin (`rows == 1 && dim >= 2048 && dim % 4 == 0`).
    ("act_quant", "act_quant", &[]),
    ("act_quant", "act_quant_wide", &["-DWIDE"]),
    ("rmsnorm", "rmsnorm", &[]),
    // Decode twin of `rmsnorm`: 1024 threads + vec4 loads in the single rows==1 workgroup, to
    // buy back the memory-level parallelism the 256-thread build lacks (see rmsnorm.comp).
    ("rmsnorm", "rmsnorm_wide", &["-DWIDE"]),
    // Fused RMSNorm + in-place ActQuant (`Op::RmsNorm` followed by in-place `Op::ActQuant`):
    // writes the quantized row in place, plus its 1024-thread vec4 decode twin.
    ("rmsnorm", "rmsnorm_act_quant", &["-DACT_QUANT"]),
    (
        "rmsnorm",
        "rmsnorm_act_quant_wide",
        &["-DWIDE", "-DACT_QUANT"],
    ),
    // Fused decode RMSNorm + Q8 activation quantize: writes `y` and `(qa, dact, sact)` in one
    // dispatch when the following decode `Linear` consumes `Q8_TAGS_DECODE`.
    ("rmsnorm", "rmsnorm_q8", &["-DQ8"]),
    ("rmsnorm", "rmsnorm_q8_lo", &["-DQ8", "-DACT_LO"]),
    ("rmsnorm", "rmsnorm_wide_q8", &["-DWIDE", "-DQ8"]),
    // Fused per-head RMSNorm + SiLU gate multiply (qwen35 DeltaNet z-gate, Op::GatedRmsNorm) —
    // same reduction as `rmsnorm`, one extra buffer + the gate multiply on store, plus its fused
    // Q8 and two-code Q8 activation quantize twins (`-DGATE -DQ8`, `-DGATE -DQ8 -DACT_LO`).
    ("rmsnorm", "rmsnorm_gate", &["-DGATE"]),
    ("rmsnorm", "rmsnorm_gate_q8", &["-DGATE", "-DQ8"]),
    (
        "rmsnorm",
        "rmsnorm_gate_q8_lo",
        &["-DGATE", "-DQ8", "-DACT_LO"],
    ),
    ("rmsnorm", "rmsnorm_add", &["-DADD"]),
    // Fused pre-norm residual add + RMSNorm: `res = a + b`, `y = rmsnorm(a + b) * w`, plus its
    // decode `-DWIDE` twin and fused Q8 / two-code Q8 activation quantize builds.
    ("add_rmsnorm", "add_rmsnorm", &[]),
    ("add_rmsnorm", "add_rmsnorm_wide", &["-DWIDE"]),
    ("add_rmsnorm", "add_rmsnorm_q8", &["-DQ8"]),
    ("add_rmsnorm", "add_rmsnorm_q8_lo", &["-DQ8", "-DACT_LO"]),
    ("add_rmsnorm", "add_rmsnorm_wide_q8", &["-DWIDE", "-DQ8"]),
    // f16-in/f16-out RMSNorm (llama4's post-rope weightless Q/K L2-norm, `Op::QkNorm` on the
    // f16 rope scratch — `w` stays f32).
    ("rmsnorm", "rmsnorm_f16", &["-DF16IO"]),
    // Weightless RMSNorm — no `w` binding, no multiply (`Op::QkNorm { weight: None }`,
    // deepseek4's bare per-head `ggml_rms_norm` on Q). f32 only; the adapter refuses a
    // weightless f16 QkNorm rather than carry a build nothing dispatches.
    ("rmsnorm", "rmsnorm_nw", &["-DNO_WEIGHT"]),
    // Per-head RMSNorm writing the f16 or planar Q8_0 KV cache directly (Gemma4 V-norm +
    // WriteKv), static and record-once.
    ("rmsnorm", "rmsnorm_kv_f16_bda", &["-DKV_WRITE"]),
    (
        "rmsnorm",
        "rmsnorm_kv_f16_dyn_bda",
        &["-DKV_WRITE", "-DUSE_PARAMS"],
    ),
    ("rmsnorm", "rmsnorm_kv_q8_bda", &["-DKV_WRITE", "-DKV_Q8"]),
    (
        "rmsnorm",
        "rmsnorm_kv_q8_dyn_bda",
        &["-DKV_WRITE", "-DKV_Q8", "-DUSE_PARAMS"],
    ),
    // Mean-centred LayerNorm (deepseek32's `indexer_k_norm`, Op::LayerNorm) — a separate
    // shader, not an rmsnorm build: it needs two cooperative reductions and a bias binding.
    ("layernorm", "layernorm", &[]),
    // Fused DeepSeek chains: MLA norm+rope+f16 cache write, indexer LayerNorm+rope+
    // f16 cache write, and the in-place NEOX rope+gain query fold.
    ("mla_kv_norm_rope_write", "mla_kv_norm_rope_write", &[]),
    (
        "mla_kv_norm_rope_write",
        "mla_kv_norm_rope_write_ff",
        &["-DFREQ_FACTORS"],
    ),
    ("indexer_kv_write", "indexer_kv_write", &[]),
    (
        "indexer_kv_write",
        "indexer_kv_write_ff",
        &["-DFREQ_FACTORS"],
    ),
    ("rope_gain", "rope_gain", &[]),
    ("rope_gain", "rope_gain_ff", &["-DFREQ_FACTORS"]),
];

pub(super) const ROPE: &[Entry] = &[
    ("rope", "rope", &[]),
    // Test-only: drives rope_angle.glsl for `ops::tests::rope_angle_matches_f64`.
    ("rope_angle_test", "rope_angle_test", &[]),
    // YaRN freq_factors variant: the rotation angle is DIVIDED by ff[pair] (`-DFREQ_FACTORS`
    // adds the ff buffer after the frequency table — see `Recorder::rope`).
    ("rope", "rope_ff", &["-DFREQ_FACTORS"]),
    // NEOX split-half pairing (`Op::Rope::neox`) — deepseek32's lightning indexer, whose rope
    // is NEOX where the MLA rope beside it is NORM. Static f32 in place only, which is the one
    // shape that caller has; the adapter refuses neox on the f16/dyn paths.
    ("rope", "rope_neox", &["-DNEOX"]),
    ("rope", "rope_ff_neox", &["-DFREQ_FACTORS", "-DNEOX"]),
    // De-roping (`Op::Rope::backward`, llama.cpp's `ggml_rope_ext_back`): `sin` negated, `cos`
    // untouched. deepseek4 de-ropes its attention OUTPUT, an f32 scratch, and its rope is NORM
    // — so the same static-f32 rule as NEOX above, with and without YaRN freq_factors (V4's
    // ratio-0 layers rope plain, its compressed layers rope YaRN). The adapter refuses
    // backward on the f16/dyn/neox paths.
    ("rope", "rope_back", &["-DBACKWARD"]),
    ("rope", "rope_ff_back", &["-DFREQ_FACTORS", "-DBACKWARD"]),
    ("rope", "rope_f16", &["-DOUT_F16"]),
    ("rope", "rope_f16_neox", &["-DOUT_F16", "-DNEOX"]),
    (
        "rope",
        "rope_f16_ff_neox",
        &["-DOUT_F16", "-DFREQ_FACTORS", "-DNEOX"],
    ),
    ("rope", "rope_f16_strided", &["-DOUT_F16", "-DSTRIDED"]),
    (
        "rope",
        "rope_f16_strided_neox",
        &["-DOUT_F16", "-DSTRIDED", "-DNEOX"],
    ),
    (
        "rope",
        "rope_f16_dyn_strided",
        &["-DOUT_F16", "-DUSE_PARAMS", "-DSTRIDED"],
    ),
    (
        "rope",
        "rope_f16_strided_bda",
        &["-DOUT_F16", "-DKV_BDA", "-DSTRIDED"],
    ),
    (
        "rope",
        "rope_f16_dyn_strided_bda",
        &["-DOUT_F16", "-DUSE_PARAMS", "-DKV_BDA", "-DSTRIDED"],
    ),
    (
        "rope",
        "rope_f16_q8_strided_bda",
        &["-DOUT_F16", "-DKV_BDA", "-DQ8_CACHE", "-DSTRIDED"],
    ),
    (
        "rope",
        "rope_f16_q8_dyn_strided_bda",
        &[
            "-DOUT_F16",
            "-DUSE_PARAMS",
            "-DKV_BDA",
            "-DQ8_CACHE",
            "-DSTRIDED",
        ],
    ),
    // Bias-prologue builds: `-DBIAS` implies strided addressing in `rope.comp`
    // (`#if defined(STRIDED) || defined(BIAS)`), so these cover strided+bias rows too.
    ("rope", "rope_f16_bias", &["-DOUT_F16", "-DBIAS"]),
    (
        "rope",
        "rope_f16_bias_neox",
        &["-DOUT_F16", "-DBIAS", "-DNEOX"],
    ),
    (
        "rope",
        "rope_f16_dyn_bias",
        &["-DOUT_F16", "-DUSE_PARAMS", "-DBIAS"],
    ),
    (
        "rope",
        "rope_f16_bias_bda",
        &["-DOUT_F16", "-DKV_BDA", "-DBIAS"],
    ),
    (
        "rope",
        "rope_f16_dyn_bias_bda",
        &["-DOUT_F16", "-DUSE_PARAMS", "-DKV_BDA", "-DBIAS"],
    ),
    (
        "rope",
        "rope_f16_q8_bias_bda",
        &["-DOUT_F16", "-DKV_BDA", "-DQ8_CACHE", "-DBIAS"],
    ),
    (
        "rope",
        "rope_f16_q8_dyn_bias_bda",
        &[
            "-DOUT_F16",
            "-DUSE_PARAMS",
            "-DKV_BDA",
            "-DQ8_CACHE",
            "-DBIAS",
        ],
    ),
    ("rope", "rope_f16_dyn", &["-DOUT_F16", "-DUSE_PARAMS"]),
    // The llama/llama4 q/k rope with the llama3 `rope_freqs.weight` divisors: the f16-out
    // and record-once forms above, each with the ff binding (see `Recorder::rope_f16`).
    ("rope", "rope_f16_ff", &["-DOUT_F16", "-DFREQ_FACTORS"]),
    (
        "rope",
        "rope_f16_dyn_ff",
        &["-DOUT_F16", "-DUSE_PARAMS", "-DFREQ_FACTORS"],
    ),
    // Q8_0-cache builds: write the planar Q8_0 K cache directly (absorbing store_q8), ring-mapped.
    (
        "rope",
        "rope_f16_q8_bda",
        &["-DOUT_F16", "-DKV_BDA", "-DQ8_CACHE"],
    ),
    (
        "rope",
        "rope_f16_q8_ff_bda",
        &["-DOUT_F16", "-DFREQ_FACTORS", "-DKV_BDA", "-DQ8_CACHE"],
    ),
    (
        "rope",
        "rope_f16_q8_dyn_bda",
        &["-DOUT_F16", "-DUSE_PARAMS", "-DKV_BDA", "-DQ8_CACHE"],
    ),
    (
        "rope",
        "rope_f16_q8_dyn_ff_bda",
        &[
            "-DOUT_F16",
            "-DUSE_PARAMS",
            "-DFREQ_FACTORS",
            "-DKV_BDA",
            "-DQ8_CACHE",
        ],
    ),
    // Post-RoPE L2-norm + cache-write builds (Llama4 Rope → QkNorm → WriteKv), static/record-once
    // and f16/Q8 caches.
    (
        "rope",
        "rope_f16_l2norm_bda",
        &["-DOUT_F16", "-DKV_BDA", "-DPOST_L2NORM"],
    ),
    (
        "rope",
        "rope_f16_l2norm_ff_bda",
        &["-DOUT_F16", "-DFREQ_FACTORS", "-DKV_BDA", "-DPOST_L2NORM"],
    ),
    (
        "rope",
        "rope_f16_l2norm_dyn_bda",
        &["-DOUT_F16", "-DUSE_PARAMS", "-DKV_BDA", "-DPOST_L2NORM"],
    ),
    (
        "rope",
        "rope_f16_l2norm_dyn_ff_bda",
        &[
            "-DOUT_F16",
            "-DUSE_PARAMS",
            "-DFREQ_FACTORS",
            "-DKV_BDA",
            "-DPOST_L2NORM",
        ],
    ),
    (
        "rope",
        "rope_f16_l2norm_q8_bda",
        &["-DOUT_F16", "-DKV_BDA", "-DPOST_L2NORM", "-DQ8_CACHE"],
    ),
    (
        "rope",
        "rope_f16_l2norm_q8_ff_bda",
        &[
            "-DOUT_F16",
            "-DFREQ_FACTORS",
            "-DKV_BDA",
            "-DPOST_L2NORM",
            "-DQ8_CACHE",
        ],
    ),
    (
        "rope",
        "rope_f16_l2norm_q8_dyn_bda",
        &[
            "-DOUT_F16",
            "-DUSE_PARAMS",
            "-DKV_BDA",
            "-DPOST_L2NORM",
            "-DQ8_CACHE",
        ],
    ),
    (
        "rope",
        "rope_f16_l2norm_q8_dyn_ff_bda",
        &[
            "-DOUT_F16",
            "-DUSE_PARAMS",
            "-DFREQ_FACTORS",
            "-DKV_BDA",
            "-DPOST_L2NORM",
            "-DQ8_CACHE",
        ],
    ),
];

pub(super) const QK_NORM: &[Entry] = &[
    ("qk_norm_rope", "qk_norm_rope", &[]),
    ("qk_norm_rope", "qk_norm_rope_dyn", &["-DUSE_PARAMS"]),
    ("qk_norm_rope", "qk_norm_rope_ff", &["-DFREQ_FACTORS"]),
    (
        "qk_norm_rope",
        "qk_norm_rope_dyn_ff",
        &["-DUSE_PARAMS", "-DFREQ_FACTORS"],
    ),
    // Interleaved q+g variant: reads query elements from strided buffer, eliminates per-head
    // CopyStrided dispatches (qwen35 attention layers).
    ("qk_norm_rope_interleaved", "qk_norm_rope_interleaved", &[]),
    (
        "qk_norm_rope_interleaved",
        "qk_norm_rope_interleaved_dyn",
        &["-DUSE_PARAMS"],
    ),
    // KV-cache u64/BDA store + dequant-read twins: `-DKV_BDA` writes the DEST cache
    // (store kernels) or reads the SOURCE cache (dequant) by 64-bit device address (kv_addr.glsl's
    // writable KvHalfW/KvF32W/KvU16W/KvByteW stores + the kv_word* reads) instead of the bound KV
    // SSBO — the KV descriptor slot disappears from the shader but stays BOUND at the recorder (the
    // dst at its write slot / the src at its read slot) purely so Recorder::sync's descriptor hazard
    // tracker keeps the store→read barrier a BDA access is invisible to. The store_f16 twin below
    // keeps its bound build because it ALSO writes a non-KV f16 scratch (the f32-cast dequant read,
    // Activations, no device address → bound); the store_q8/quant_kv/store_kv_dense/dequant_q8_f16/
    // dequant_kv_f16 kernels are BDA-only: their base builds compile the BDA shader and they
    // have no bound twin — always-KV-cache, no scratch
    // caller. See the adapter's `device_addr()` forks (`adapter/lower/`) and
    // tests/kv_addr_parity.rs.
    ("store_f16", "store_f16_bda", &["-DKV_BDA"]),
    (
        "store_f16",
        "store_f16_dyn_bda",
        &["-DUSE_PARAMS", "-DKV_BDA"],
    ),
    (
        "store_f16",
        "store_f16_f16_dyn_bda",
        &["-DSRC_F16", "-DUSE_PARAMS", "-DKV_BDA"],
    ),
    ("store_f16", "store_f16_strided", &["-DSTRIDED"]),
    (
        "store_f16",
        "store_f16_strided_bda",
        &["-DKV_BDA", "-DSTRIDED"],
    ),
    (
        "store_f16",
        "store_f16_dyn_strided",
        &["-DUSE_PARAMS", "-DSTRIDED"],
    ),
    (
        "store_f16",
        "store_f16_dyn_strided_bda",
        &["-DUSE_PARAMS", "-DKV_BDA", "-DSTRIDED"],
    ),
    ("store_f16", "store_f16_bias", &["-DBIAS"]),
    ("store_f16", "store_f16_bias_bda", &["-DKV_BDA", "-DBIAS"]),
    (
        "store_f16",
        "store_f16_dyn_bias",
        &["-DUSE_PARAMS", "-DBIAS"],
    ),
    (
        "store_f16",
        "store_f16_dyn_bias_bda",
        &["-DUSE_PARAMS", "-DKV_BDA", "-DBIAS"],
    ),
    ("store_q8", "store_q8_strided", &["-DSTRIDED"]),
    (
        "store_q8",
        "store_q8_dyn_strided",
        &["-DUSE_PARAMS", "-DSTRIDED"],
    ),
    ("store_q8", "store_q8_bias", &["-DBIAS"]),
    ("store_q8", "store_q8_dyn_bias", &["-DUSE_PARAMS", "-DBIAS"]),
    ("rope", "rope_f16_bda", &["-DOUT_F16", "-DKV_BDA"]),
    (
        "rope",
        "rope_f16_dyn_bda",
        &["-DOUT_F16", "-DUSE_PARAMS", "-DKV_BDA"],
    ),
    (
        "rope",
        "rope_f16_ff_bda",
        &["-DOUT_F16", "-DFREQ_FACTORS", "-DKV_BDA"],
    ),
    (
        "rope",
        "rope_f16_dyn_ff_bda",
        &["-DOUT_F16", "-DUSE_PARAMS", "-DFREQ_FACTORS", "-DKV_BDA"],
    ),
    ("qk_norm_rope", "qk_norm_rope_bda", &["-DKV_BDA"]),
    (
        "qk_norm_rope",
        "qk_norm_rope_dyn_bda",
        &["-DUSE_PARAMS", "-DKV_BDA"],
    ),
    (
        "qk_norm_rope",
        "qk_norm_rope_ff_bda",
        &["-DFREQ_FACTORS", "-DKV_BDA"],
    ),
    (
        "qk_norm_rope",
        "qk_norm_rope_dyn_ff_bda",
        &["-DUSE_PARAMS", "-DFREQ_FACTORS", "-DKV_BDA"],
    ),
    (
        "qk_norm_rope_interleaved",
        "qk_norm_rope_interleaved_bda",
        &["-DKV_BDA"],
    ),
    (
        "qk_norm_rope_interleaved",
        "qk_norm_rope_interleaved_dyn_bda",
        &["-DUSE_PARAMS", "-DKV_BDA"],
    ),
    // Q8_0-cache builds: write the planar Q8_0 K cache directly with an SWA ring row map.
    (
        "qk_norm_rope",
        "qk_norm_rope_q8_bda",
        &["-DKV_BDA", "-DQ8_CACHE"],
    ),
    (
        "qk_norm_rope",
        "qk_norm_rope_q8_ff_bda",
        &["-DFREQ_FACTORS", "-DKV_BDA", "-DQ8_CACHE"],
    ),
    (
        "qk_norm_rope",
        "qk_norm_rope_q8_dyn_bda",
        &["-DUSE_PARAMS", "-DKV_BDA", "-DQ8_CACHE"],
    ),
    (
        "qk_norm_rope",
        "qk_norm_rope_q8_dyn_ff_bda",
        &["-DUSE_PARAMS", "-DFREQ_FACTORS", "-DKV_BDA", "-DQ8_CACHE"],
    ),
];
