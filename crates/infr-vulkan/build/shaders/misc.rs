//! The builds no other module holds: the spec probe, the recurrent ops, the elementwise ops and
//! the KV cache stores and quantizers.

use super::Entry;

pub(super) const SPEC_PROBE: &[Entry] = &[
    // Reports what a specialization of params.glsl's constants really runs (test-only, read by
    // `spec_tests`).
    ("spec_probe", "spec_probe", &[]),
];

pub(super) const MISC: &[Entry] = &[
    ("deltanet", "deltanet", &[]),
    ("deltanet", "deltanet_grouped", &["-DGROUPED_HEADS"]),
    ("deltanet", "deltanet_q8", &["-DQ8"]),
    (
        "deltanet",
        "deltanet_grouped_q8",
        &["-DGROUPED_HEADS", "-DQ8"],
    ),
    // Strided variant: q/k/v read from single convout buffer with offsets (env-gated).
    ("deltanet_strided", "deltanet_strided", &[]),
    (
        "deltanet_strided",
        "deltanet_grouped_strided",
        &["-DGROUPED_HEADS"],
    ),
    ("deltanet_strided", "deltanet_strided_q8", &["-DQ8"]),
    (
        "deltanet_strided",
        "deltanet_grouped_strided_q8",
        &["-DGROUPED_HEADS", "-DQ8"],
    ),
    // Single-token (rows==1) 0-LDS, 0-barrier single-warp DeltaNet decode at kd==128.
    ("deltanet_decode", "deltanet_decode", &[]),
    ("deltanet_decode", "deltanet_decode_strided", &["-DSTRIDED"]),
    (
        "deltanet_decode",
        "deltanet_decode_grouped",
        &["-DGROUPED_HEADS"],
    ),
    (
        "deltanet_decode",
        "deltanet_decode_grouped_strided",
        &["-DSTRIDED", "-DGROUPED_HEADS"],
    ),
    ("deltanet_decode", "deltanet_decode_q8", &["-DQ8"]),
    (
        "deltanet_decode",
        "deltanet_decode_strided_q8",
        &["-DSTRIDED", "-DQ8"],
    ),
    (
        "deltanet_decode",
        "deltanet_decode_grouped_q8",
        &["-DGROUPED_HEADS", "-DQ8"],
    ),
    (
        "deltanet_decode",
        "deltanet_decode_grouped_strided_q8",
        &["-DSTRIDED", "-DGROUPED_HEADS", "-DQ8"],
    ),
    ("deltanet_chunked", "deltanet_chunked", &[]),
    // The multi-row DeltaNet kernels reading q/k/v from the packed conv output.
    (
        "deltanet_chunked",
        "deltanet_chunked_strided",
        &["-DSTRIDED"],
    ),
    (
        "deltanet_chunked",
        "deltanet_chunked_grouped",
        &["-DGROUPED_HEADS"],
    ),
    (
        "deltanet_chunked",
        "deltanet_chunked_grouped_strided",
        &["-DSTRIDED", "-DGROUPED_HEADS"],
    ),
    ("deltanet_chunked", "deltanet_chunked_q8", &["-DQ8"]),
    (
        "deltanet_chunked",
        "deltanet_chunked_strided_q8",
        &["-DSTRIDED", "-DQ8"],
    ),
    (
        "deltanet_chunked",
        "deltanet_chunked_grouped_q8",
        &["-DGROUPED_HEADS", "-DQ8"],
    ),
    (
        "deltanet_chunked",
        "deltanet_chunked_grouped_strided_q8",
        &["-DSTRIDED", "-DGROUPED_HEADS", "-DQ8"],
    ),
    ("deltanet_prep", "deltanet_prep", &[]),
    ("deltanet_prep", "deltanet_prep_strided", &["-DSTRIDED"]),
    ("deltanet_prep", "deltanet_prep_nc", &["-DNO_COOPMAT"]),
    (
        "deltanet_prep",
        "deltanet_prep_nc_strided",
        &["-DNO_COOPMAT", "-DSTRIDED"],
    ),
    ("deltanet_gates", "deltanet_gates", &[]),
    ("deltanet_scan", "deltanet_scan", &[]),
    ("deltanet_scan", "deltanet_scan_strided", &["-DSTRIDED"]),
    (
        "deltanet_scan",
        "deltanet_scan_grouped",
        &["-DGROUPED_HEADS"],
    ),
    (
        "deltanet_scan",
        "deltanet_scan_grouped_strided",
        &["-DSTRIDED", "-DGROUPED_HEADS"],
    ),
    ("deltanet_scan", "deltanet_scan_q8", &["-DQ8"]),
    (
        "deltanet_scan",
        "deltanet_scan_strided_q8",
        &["-DSTRIDED", "-DQ8"],
    ),
    (
        "deltanet_scan",
        "deltanet_scan_grouped_q8",
        &["-DGROUPED_HEADS", "-DQ8"],
    ),
    (
        "deltanet_scan",
        "deltanet_scan_grouped_strided_q8",
        &["-DSTRIDED", "-DGROUPED_HEADS", "-DQ8"],
    ),
    // Token-serial prefill scan with the state column register-resident (norm + gates + seq).
    // Replaces the chunked prep/gates/scan trio at kd==128; see deltanet_seq.comp.
    ("deltanet_norm", "deltanet_norm", &[]),
    ("deltanet_norm", "deltanet_norm_strided", &["-DSTRIDED"]),
    ("deltanet_gates_seq", "deltanet_gates_seq", &[]),
    ("deltanet_seq", "deltanet_seq", &[]),
    ("deltanet_seq", "deltanet_seq_strided", &["-DSTRIDED"]),
    ("deltanet_seq", "deltanet_seq_grouped", &["-DGROUPED_HEADS"]),
    (
        "deltanet_seq",
        "deltanet_seq_grouped_strided",
        &["-DSTRIDED", "-DGROUPED_HEADS"],
    ),
    ("deltanet_seq", "deltanet_seq_q8", &["-DQ8"]),
    (
        "deltanet_seq",
        "deltanet_seq_strided_q8",
        &["-DSTRIDED", "-DQ8"],
    ),
    (
        "deltanet_seq",
        "deltanet_seq_grouped_q8",
        &["-DGROUPED_HEADS", "-DQ8"],
    ),
    (
        "deltanet_seq",
        "deltanet_seq_grouped_strided_q8",
        &["-DSTRIDED", "-DGROUPED_HEADS", "-DQ8"],
    ),
    // Kimi Delta Attention (Op::Kda): per-key-dim decay, optional gate_lower_bound, 1/sqrt(kd)
    // post-scale. Mirrors the DeltaNet decode / seq / chunked / serial tiers.
    ("kda", "kda", &[]),
    ("kda", "kda_strided", &["-DSTRIDED"]),
    ("kda_decode", "kda_decode", &[]),
    ("kda_decode", "kda_decode_strided", &["-DSTRIDED"]),
    ("kda_chunked", "kda_chunked", &[]),
    ("kda_chunked", "kda_chunked_strided", &["-DSTRIDED"]),
    ("kda_gates_seq", "kda_gates_seq", &[]),
    ("kda_seq", "kda_seq", &[]),
    ("kda_seq", "kda_seq_strided", &["-DSTRIDED"]),
    ("conv1d_silu", "conv1d_silu", &[]),
    ("conv1d_silu", "conv1d_silu_bias", &["-DBIAS"]),
    ("conv1d_silu_par", "conv1d_silu_par", &[]),
    ("conv1d_silu_par", "conv1d_silu_par_bias", &["-DBIAS"]),
    ("conv1d_shift", "conv1d_shift", &[]),
    // Mamba-2 scalar-decay selective scan (`Op::Mamba2`): general wave-portable build and
    // pinned-32 `d_state == 128` 0-LDS fast build.
    ("mamba2", "mamba2", &[]),
    ("mamba2", "mamba2_d128", &["-DFAST128"]),
    // LFM's gated short convolution (Op::ShortConv): the same three conv sources, reading
    // B ⊙ X from the [rows, 3*cc] in-projection and writing C ⊙ conv (no SiLU).
    ("conv1d_silu", "shortconv", &["-DSHORTCONV"]),
    ("conv1d_silu_par", "shortconv_par", &["-DSHORTCONV"]),
    ("conv1d_shift", "shortconv_shift", &["-DSHORTCONV"]),
    // Fused Q8 output quantization for LFM's shortconv feeding `out_proj` (token-serial and the
    // batched pass 1; the history shift pass rebuilds history only).
    ("conv1d_silu", "shortconv_q8", &["-DSHORTCONV", "-DQ8"]),
    (
        "conv1d_silu_par",
        "shortconv_par_q8",
        &["-DSHORTCONV", "-DQ8"],
    ),
    // LFM3 attention output gate (Op::HeadGate): one sigmoid per (row, head).
    ("head_gate", "head_gate", &[]),
    ("head_gate", "head_gate_q8", &["-DQ8"]),
    ("copy_strided", "copy_strided", &[]),
    ("mul_sigmoid", "mul_sigmoid", &[]),
    ("mul_sigmoid", "mul_sigmoid_q8", &["-DQ8"]),
    ("add", "add", &[]),
    ("add", "add_f16", &["-DB_F16"]),
    ("add", "add_bf16", &["-DB_BF16"]),
    ("cast_half", "cast_f32_to_f16", &["-DF16"]),
    ("cast_half", "cast_f32_to_bf16", &["-DBF16"]),
    ("add_bias", "add_bias", &[]),
    ("mul_vec", "mul_vec", &[]),
    // Prism's block Walsh-Hadamard transform (Op::Hadamard / Op::HadamardPerm): `-DHAD_S` is the
    // most elements one workgroup transforms; the narrow build serves blocks up to its width,
    // several to a workgroup; the 512/1024 builds take one block per workgroup with
    // `subgroupShuffleXor` inner stages (`-DHAD_SHUFFLE`); the wide one takes one block per
    // workgroup (`-DHAD_ONE_BLOCK`) and tiles blocks past its 1024-element LDS tile.
    ("hadamard", "hadamard_s128", &["-DHAD_S=128"]),
    ("hadamard", "hadamard_s128_q8", &["-DHAD_S=128", "-DQ8"]),
    (
        "hadamard",
        "hadamard_s512",
        &["-DHAD_S=512", "-DHAD_ONE_BLOCK", "-DHAD_SHUFFLE"],
    ),
    (
        "hadamard",
        "hadamard_s512_q8",
        &["-DHAD_S=512", "-DHAD_ONE_BLOCK", "-DHAD_SHUFFLE", "-DQ8"],
    ),
    (
        "hadamard",
        "hadamard_s1024",
        &["-DHAD_S=1024", "-DHAD_ONE_BLOCK", "-DHAD_SHUFFLE"],
    ),
    (
        "hadamard",
        "hadamard_s1024_q8",
        &["-DHAD_S=1024", "-DHAD_ONE_BLOCK", "-DHAD_SHUFFLE", "-DQ8"],
    ),
    ("hadamard", "hadamard", &["-DHAD_S=4096", "-DHAD_ONE_BLOCK"]),
    (
        "hadamard",
        "hadamard_q8",
        &["-DHAD_S=4096", "-DHAD_ONE_BLOCK", "-DQ8"],
    ),
    // EXL3 trellis kernels: `-DTILES` tiles per dequant workgroup and `-DWARPS`
    // 16-column strips per GEMV workgroup are the `exl3_dequant.tiles` and `exl3_mmv.warps`
    // builds, one per value they admit.
    ("exl3_dequant", "exl3_dequant_t2", &["-DTILES=2"]),
    ("exl3_dequant", "exl3_dequant_t4", &["-DTILES=4"]),
    ("exl3_dequant", "exl3_dequant_t8", &["-DTILES=8"]),
    ("exl3_mmv", "exl3_mmv_w1", &["-DWARPS=1"]),
    ("exl3_mmv", "exl3_mmv_w2", &["-DWARPS=2"]),
    ("exl3_mmv", "exl3_mmv_w4", &["-DWARPS=4"]),
    ("exl3_mmv", "exl3_mmv_w1_res", &["-DWARPS=1", "-DUSE_RES"]),
    ("exl3_mmv", "exl3_mmv_w2_res", &["-DWARPS=2", "-DUSE_RES"]),
    ("exl3_mmv", "exl3_mmv_w4_res", &["-DWARPS=4", "-DUSE_RES"]),
    ("exl3_mmv", "exl3_mmv_mrow_w1", &["-DWARPS=1", "-DMROW"]),
    ("exl3_mmv", "exl3_mmv_mrow_w2", &["-DWARPS=2", "-DMROW"]),
    ("exl3_mmv", "exl3_mmv_mrow_w4", &["-DWARPS=4", "-DMROW"]),
    (
        "exl3_mmv",
        "exl3_mmv_mrow_w1_res",
        &["-DWARPS=1", "-DMROW", "-DUSE_RES"],
    ),
    (
        "exl3_mmv",
        "exl3_mmv_mrow_w2_res",
        &["-DWARPS=2", "-DMROW", "-DUSE_RES"],
    ),
    (
        "exl3_mmv",
        "exl3_mmv_mrow_w4_res",
        &["-DWARPS=4", "-DMROW", "-DUSE_RES"],
    ),
    // Decode with the rotations folded in: `-DFWD_HAD` rotates the activation in the GEMV,
    // and `exl3_reduce_had` reduces the split-K planes and rotates the output back.
    ("exl3_mmv", "exl3_mmv_had_w1", &["-DWARPS=1", "-DFWD_HAD"]),
    ("exl3_mmv", "exl3_mmv_had_w2", &["-DWARPS=2", "-DFWD_HAD"]),
    ("exl3_mmv", "exl3_mmv_had_w4", &["-DWARPS=4", "-DFWD_HAD"]),
    ("exl3_reduce_had", "exl3_reduce_had", &[]),
    ("exl3_reduce_had", "exl3_reduce_had_res", &["-DUSE_RES"]),
    ("attn_temp", "attn_temp", &[]),
    ("attn_temp", "attn_temp_dyn", &["-DUSE_PARAMS"]),
    ("ssmax", "ssmax", &[]),
    ("ssmax", "ssmax_dyn", &["-DUSE_PARAMS"]),
    ("moe_shared_expert_add", "moe_shared_expert_add", &[]),
    ("add_scaled", "add_scaled", &[]),
    ("scale", "scale", &[]),
    ("softcap", "softcap", &[]),
    ("silu", "silu", &[]),
    ("relu_squared", "relu_squared", &[]),
    ("relu_squared", "relu_squared_q8", &["-DQ8"]),
    ("gelu", "gelu", &[]),
    ("gelu", "gelu_q8", &["-DQ8"]),
    ("gelu", "gelu_erf", &["-DERF"]),
    ("gelu", "gelu_erf_q8", &["-DERF", "-DQ8"]),
    ("xielu", "xielu", &[]),
    ("xielu", "xielu_q8", &["-DQ8"]),
    ("ple_gate", "ple_gate", &[]),
    ("attn_res", "attn_res", &[]),
    ("gaussian_topk", "gaussian_topk", &[]),
    ("match_magnitude", "match_magnitude", &[]),
    ("altup_predict", "altup_predict", &[]),
    ("silu_mul", "silu_mul", &[]),
    ("silu_mul", "silu_mul_q8", &["-DQ8"]),
    ("silu_mul", "silu_mul_q8_lo", &["-DQ8", "-DACT_LO"]),
    ("silu_mul", "silu_mul_post_clamp", &["-DPOST_ACT_CLAMP"]),
    (
        "silu_mul",
        "silu_mul_q8_post_clamp",
        &["-DPOST_ACT_CLAMP", "-DQ8"],
    ),
    (
        "silu_mul",
        "silu_mul_q8_post_clamp_lo",
        &["-DPOST_ACT_CLAMP", "-DQ8", "-DACT_LO"],
    ),
    // llama4's weight-before-FFN folded into the SiLU activation (`-DWEIGHT_BEFORE`): the
    // per-row routing weight multiplies gate and up before the activation, bit-identical to
    // `moe_weight_scale` + the plain build.
    ("silu_mul", "silu_mul_weight_before", &["-DWEIGHT_BEFORE"]),
    (
        "silu_mul",
        "silu_mul_q8_weight_before",
        &["-DWEIGHT_BEFORE", "-DQ8"],
    ),
    // gpt-oss's routed-expert activation (`Activation::SwigluOai`) with the per-expert gate/up
    // biases, plain and with the fused Q8 / two-code Q8 quantize.
    ("silu_mul", "swiglu_oai_mul", &["-DSWIGLU_OAI"]),
    ("silu_mul", "swiglu_oai_mul_q8", &["-DSWIGLU_OAI", "-DQ8"]),
    (
        "silu_mul",
        "swiglu_oai_mul_q8_lo",
        &["-DSWIGLU_OAI", "-DQ8", "-DACT_LO"],
    ),
    ("silu_mul", "situ_mul", &["-DSITU"]),
    ("silu_mul", "situ_mul_q8", &["-DSITU", "-DQ8"]),
    (
        "silu_mul",
        "situ_mul_q8_lo",
        &["-DSITU", "-DQ8", "-DACT_LO"],
    ),
    ("silu_mul", "gelu_mul", &["-DGELU"]),
    ("silu_mul", "gelu_mul_q8", &["-DGELU", "-DQ8"]),
    (
        "silu_mul",
        "gelu_mul_q8_lo",
        &["-DGELU", "-DQ8", "-DACT_LO"],
    ),
    ("silu_mul", "gelu_erf_mul", &["-DGELU_ERF"]),
    ("silu_mul", "gelu_erf_mul_q8", &["-DGELU_ERF", "-DQ8"]),
    (
        "silu_mul",
        "gelu_erf_mul_q8_lo",
        &["-DGELU_ERF", "-DQ8", "-DACT_LO"],
    ),
    ("silu_mul", "relu2_mul", &["-DRELU2"]),
    ("silu_mul_fused", "silu_mul_fused", &[]),
    ("silu_mul_fused", "silu_mul_fused_q8", &["-DQ8"]),
    (
        "silu_mul_fused",
        "silu_mul_fused_q8_lo",
        &["-DQ8", "-DACT_LO"],
    ),
    (
        "silu_mul_fused",
        "silu_mul_fused_post_clamp",
        &["-DPOST_ACT_CLAMP"],
    ),
    (
        "silu_mul_fused",
        "silu_mul_fused_q8_post_clamp",
        &["-DPOST_ACT_CLAMP", "-DQ8"],
    ),
    (
        "silu_mul_fused",
        "silu_mul_fused_q8_post_clamp_lo",
        &["-DPOST_ACT_CLAMP", "-DQ8", "-DACT_LO"],
    ),
    (
        "silu_mul_fused",
        "silu_mul_fused_weight_before",
        &["-DWEIGHT_BEFORE"],
    ),
    (
        "silu_mul_fused",
        "silu_mul_fused_q8_weight_before",
        &["-DWEIGHT_BEFORE", "-DQ8"],
    ),
    ("silu_mul_fused", "swiglu_oai_mul_fused", &["-DSWIGLU_OAI"]),
    (
        "silu_mul_fused",
        "swiglu_oai_mul_fused_q8",
        &["-DSWIGLU_OAI", "-DQ8"],
    ),
    (
        "silu_mul_fused",
        "swiglu_oai_mul_fused_q8_lo",
        &["-DSWIGLU_OAI", "-DQ8", "-DACT_LO"],
    ),
    ("silu_mul_fused", "situ_mul_fused", &["-DSITU"]),
    ("silu_mul_fused", "situ_mul_fused_q8", &["-DSITU", "-DQ8"]),
    (
        "silu_mul_fused",
        "situ_mul_fused_q8_lo",
        &["-DSITU", "-DQ8", "-DACT_LO"],
    ),
    ("silu_mul_fused", "gelu_mul_fused", &["-DGELU"]),
    ("silu_mul_fused", "gelu_mul_fused_q8", &["-DGELU", "-DQ8"]),
    (
        "silu_mul_fused",
        "gelu_mul_fused_q8_lo",
        &["-DGELU", "-DQ8", "-DACT_LO"],
    ),
    ("silu_mul_fused", "gelu_erf_mul_fused", &["-DGELU_ERF"]),
    (
        "silu_mul_fused",
        "gelu_erf_mul_fused_q8",
        &["-DGELU_ERF", "-DQ8"],
    ),
    (
        "silu_mul_fused",
        "gelu_erf_mul_fused_q8_lo",
        &["-DGELU_ERF", "-DQ8", "-DACT_LO"],
    ),
    ("silu_mul_fused", "relu2_mul_fused", &["-DRELU2"]),
    ("store_f16", "store_f16", &[]),
    ("store_f16", "store_f16_row", &["-DROW_SCALE"]),
    ("store_f16", "row_scale_f16", &["-DMAX_ONLY"]),
    ("store_f16", "store_f16_dyn", &["-DUSE_PARAMS"]),
    (
        "store_f16",
        "store_f16_f16_dyn",
        &["-DSRC_F16", "-DUSE_PARAMS"],
    ),
    // Quantize a KV row into the Q8_0 cache. f32 source (V) + f16 source (un-fused roped K),
    // each with a record-once (pos from params) variant.
    ("store_q8", "store_q8", &[]),
    ("store_q8", "store_q8_dyn", &["-DUSE_PARAMS"]),
    ("store_q8", "store_q8_f16", &["-DSRC_F16"]),
    // Expand a Q8_0 KV prefix → f16 scratch so the f16 flash/non-FA prefill kernels can run.
    ("dequant_q8_f16", "dequant_q8_f16", &[]),
    (
        "store_q8",
        "store_q8_f16_dyn",
        &["-DSRC_F16", "-DUSE_PARAMS"],
    ),
    // Mainline low-bit KV quants (standard GGUF blocks): a quantize kernel per format (f32 V +
    // f16 K sources, static + `-DUSE_PARAMS` replay) and a dequant→f16 prefix expander per format
    // (reuses native_decode `dq()`).
    ("quant_kv", "quant_kv_q4_0", &["-DFMT_Q4_0"]),
    (
        "quant_kv",
        "quant_kv_q4_0_f16",
        &["-DFMT_Q4_0", "-DSRC_F16"],
    ),
    ("quant_kv", "quant_kv_q4_1", &["-DFMT_Q4_1"]),
    (
        "quant_kv",
        "quant_kv_q4_1_f16",
        &["-DFMT_Q4_1", "-DSRC_F16"],
    ),
    ("quant_kv", "quant_kv_q5_0", &["-DFMT_Q5_0"]),
    (
        "quant_kv",
        "quant_kv_q5_0_f16",
        &["-DFMT_Q5_0", "-DSRC_F16"],
    ),
    ("quant_kv", "quant_kv_q5_1", &["-DFMT_Q5_1"]),
    (
        "quant_kv",
        "quant_kv_q5_1_f16",
        &["-DFMT_Q5_1", "-DSRC_F16"],
    ),
    ("quant_kv", "quant_kv_iq4_nl", &["-DFMT_IQ4NL"]),
    (
        "quant_kv",
        "quant_kv_iq4_nl_f16",
        &["-DFMT_IQ4NL", "-DSRC_F16"],
    ),
    // Record-once decode replay (`-DUSE_PARAMS`) KV quantize builds across all mainline formats.
    (
        "quant_kv",
        "quant_kv_q4_0_dyn",
        &["-DFMT_Q4_0", "-DUSE_PARAMS"],
    ),
    (
        "quant_kv",
        "quant_kv_q4_0_f16_dyn",
        &["-DFMT_Q4_0", "-DSRC_F16", "-DUSE_PARAMS"],
    ),
    (
        "quant_kv",
        "quant_kv_q4_1_dyn",
        &["-DFMT_Q4_1", "-DUSE_PARAMS"],
    ),
    (
        "quant_kv",
        "quant_kv_q4_1_f16_dyn",
        &["-DFMT_Q4_1", "-DSRC_F16", "-DUSE_PARAMS"],
    ),
    (
        "quant_kv",
        "quant_kv_q5_0_dyn",
        &["-DFMT_Q5_0", "-DUSE_PARAMS"],
    ),
    (
        "quant_kv",
        "quant_kv_q5_0_f16_dyn",
        &["-DFMT_Q5_0", "-DSRC_F16", "-DUSE_PARAMS"],
    ),
    (
        "quant_kv",
        "quant_kv_q5_1_dyn",
        &["-DFMT_Q5_1", "-DUSE_PARAMS"],
    ),
    (
        "quant_kv",
        "quant_kv_q5_1_f16_dyn",
        &["-DFMT_Q5_1", "-DSRC_F16", "-DUSE_PARAMS"],
    ),
    (
        "quant_kv",
        "quant_kv_iq4_nl_dyn",
        &["-DFMT_IQ4NL", "-DUSE_PARAMS"],
    ),
    (
        "quant_kv",
        "quant_kv_iq4_nl_f16_dyn",
        &["-DFMT_IQ4NL", "-DSRC_F16", "-DUSE_PARAMS"],
    ),
    ("dequant_kv_f16", "dequant_kv_q4_0", &["-DFMT_Q4_0"]),
    ("dequant_kv_f16", "dequant_kv_q4_1", &["-DFMT_Q4_1"]),
    ("dequant_kv_f16", "dequant_kv_q5_0", &["-DFMT_Q5_0"]),
    ("dequant_kv_f16", "dequant_kv_q5_1", &["-DFMT_Q5_1"]),
    ("dequant_kv_f16", "dequant_kv_iq4_nl", &["-DFMT_IQ4NL"]),
    // Dense KV caches (f32/bf16): a cast-store per (dst, src) (static + `-DUSE_PARAMS` replay)
    // + the bf16→f16 read (native_decode FMT_BF16). f32→f16 read reuses store_f16. K = f16
    // source, V = f32 source.
    ("store_kv_dense", "store_kv_f32", &["-DDST_F32"]),
    (
        "store_kv_dense",
        "store_kv_f32_from_f16",
        &["-DDST_F32", "-DSRC_F16"],
    ),
    ("store_kv_dense", "store_kv_bf16", &["-DDST_BF16"]),
    (
        "store_kv_dense",
        "store_kv_bf16_from_f16",
        &["-DDST_BF16", "-DSRC_F16"],
    ),
    (
        "store_kv_dense",
        "store_kv_f32_dyn",
        &["-DDST_F32", "-DUSE_PARAMS"],
    ),
    (
        "store_kv_dense",
        "store_kv_f32_from_f16_dyn",
        &["-DDST_F32", "-DSRC_F16", "-DUSE_PARAMS"],
    ),
    (
        "store_kv_dense",
        "store_kv_bf16_dyn",
        &["-DDST_BF16", "-DUSE_PARAMS"],
    ),
    (
        "store_kv_dense",
        "store_kv_bf16_from_f16_dyn",
        &["-DDST_BF16", "-DSRC_F16", "-DUSE_PARAMS"],
    ),
    ("dequant_kv_f16", "dequant_kv_bf16", &["-DFMT_BF16"]),
    // TurboQuant KV (WHT-rotated): quantize (f32 V + f16 K) + dequant→f16, per width.
    ("quant_turbo", "quant_turbo_t2", &["-DTURBO2"]),
    (
        "quant_turbo",
        "quant_turbo_t2_f16",
        &["-DTURBO2", "-DSRC_F16"],
    ),
    ("quant_turbo", "quant_turbo_t3", &["-DTURBO3"]),
    (
        "quant_turbo",
        "quant_turbo_t3_f16",
        &["-DTURBO3", "-DSRC_F16"],
    ),
    ("quant_turbo", "quant_turbo_t4", &["-DTURBO4"]),
    (
        "quant_turbo",
        "quant_turbo_t4_f16",
        &["-DTURBO4", "-DSRC_F16"],
    ),
    ("dequant_turbo_f16", "dequant_turbo_t2", &["-DTURBO2"]),
    ("dequant_turbo_f16", "dequant_turbo_t3", &["-DTURBO3"]),
    ("dequant_turbo_f16", "dequant_turbo_t4", &["-DTURBO4"]),
];

pub(super) const PROBES: &[Entry] = &[
    ("splitk_reduce", "splitk_reduce", &[]),
    ("splitk_reduce", "splitk_reduce_srow", &["-DROW_SCALE"]),
    ("bw_scan", "bw_scan", &[]),
    ("bw_check", "bw_check", &[]),
    // The last-level cache sweep's read (`llc/sweep.rs`), run when the figure is first read.
    ("bw_check", "bw_sweep", &["-DSWEEP"]),
    // Known-answer probe for the int8 coopmat accumulator fragment layout the i8cm GEMMs read
    // their `csub[i]` elements with — dispatched at init when such a tier could run; the
    // readback picks the GEMM build, and the tier is REFUSED when it is a layout no build
    // reads (see caps/i8_layout.rs `check_i8_coopmat_layout`).
    ("coopmat_i8_layout", "coopmat_i8_layout", &[]),
    // The same probe for the 8x8 f32 accumulator `attn_flash_cm8` reads element by element, which
    // is refused where the layout is another (caps/f32_layout.rs `check_cm8_layout`).
    ("coopmat_f32_layout_8x8", "coopmat_f32_layout_8x8", &[]),
];
