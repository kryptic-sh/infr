use super::attention_mla::{MLA_MAX_KEY_LEN, MLA_MAX_KV_LORA_RANK};
use super::float_shapes::{
    FloatLinearPath, MRV_BAND, float_mrv_kern, float_shapes, select_float_linear,
};
use super::kv_write::check_kv_write;
use super::linear::{
    SMM_MAX_M, SMM_MIN_M, SMM_OUT_F_MAX, prefer_iq4nl_rt, prefer_q5k_rt, prefer_quant_smm,
    quant_linear_reads_srow, quant_mrv_kern, qui_linear_kerns,
};
use super::norm_rope::{SoftmaxTier, prefer_rmsnorm_vec4, prefer_rmsnorm_wide, softmax_tier};
use super::recurrent::{
    prefer_conv1d_parallel, prefer_deltanet_gate_prep, prefer_deltanet_norm_prep,
};
use super::sample::{argmax_split_groups, sample_split_groups, sample_split_shape, sample_top_k};
use super::*;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::graph::{AttnMask, Graph};
use infr_core::tensor::TensorDesc;

/// Read a `constant constexpr uint <name> = <integer>;` back out of MSL source. Panics when the
/// declaration is gone — a shader that no longer states its bound is exactly the drift this
/// guards.
fn msl_constexpr_u32(src: &str, name: &str) -> u32 {
    let prefix = format!("constant constexpr uint {name} = ");
    for line in src.lines() {
        let Some(rest) = line.trim_start().strip_prefix(prefix.as_str()) else {
            continue;
        };
        let v = rest
            .split(';')
            .next()
            .unwrap_or_else(|| panic!("`{name}` declaration has no value"))
            .trim();
        return v
            .parse()
            .unwrap_or_else(|e| panic!("`{name} = {v}` is not a u32: {e}"));
    }
    panic!("`constant constexpr uint {name}` not found in the shader source");
}

/// `MLA_MAX_KEY_LEN` / `MLA_MAX_KV_LORA_RANK` are the host's copy of `mla_f16kv_one`'s scratch
/// array sizes, and nothing in the toolchain ties the two together — the shader could be
/// re-sized and the `Op::Mla` guard would go on enforcing the old number (rejecting work the
/// kernel now fits, or, the dangerous direction, admitting dims that overrun `q_full`/`vacc`).
/// Read the numbers back out of the shader text and compare, and check the arrays are still
/// declared THROUGH the constants rather than with bare literals this test could not see.
#[test]
fn mla_shader_bounds_match_host() {
    let src = include_str!("../../shaders/attention.metal");
    assert_eq!(
        msl_constexpr_u32(src, "MLA_MAX_KEY_LEN"),
        MLA_MAX_KEY_LEN,
        "attention.metal's q_full[] capacity drifted from the host guard"
    );
    assert_eq!(
        msl_constexpr_u32(src, "MLA_MAX_KV_LORA_RANK"),
        MLA_MAX_KV_LORA_RANK,
        "attention.metal's vacc[] capacity drifted from the host guard"
    );
    assert!(
        src.contains("float q_full[MLA_MAX_KEY_LEN];"),
        "attention.metal's q_full[] is no longer sized by MLA_MAX_KEY_LEN"
    );
    assert!(
        src.contains("float vacc[MLA_MAX_KV_LORA_RANK];"),
        "attention.metal's vacc[] is no longer sized by MLA_MAX_KV_LORA_RANK"
    );
}

#[test]
fn the_f32_cache_refusal_lists_exactly_the_native_table() {
    let m = MetalCfg::default();
    let msg = f32_cache_cause(DType::Iq2Xxs, CacheUse::NonLinear, &m);
    // Every table row is named, and the list is derived: each named format has a kernel.
    for &(d, kern, _) in NATIVE_QUANT_KERNELS {
        assert!(msg.contains(&format!("{d:?}")), "{d:?} missing from: {msg}");
        assert_eq!(native_quant_kernel(d, true), Some(kern));
        // A table dtype is never reported as lacking a kernel, whatever its use.
        for usage in [CacheUse::LinearFallback, CacheUse::NonLinear] {
            let msg = f32_cache_cause(d, usage, &m);
            assert!(!msg.contains("has no native Metal kernel"), "{d:?}: {msg}");
        }
    }
    assert!(msg.contains("Q5K") && msg.contains("Iq1M"), "{msg}");
}

#[test]
fn the_f32_cache_refusal_names_the_true_cause_per_case() {
    let m = MetalCfg {
        f16_native: false,
        kquant_native: false,
        ..MetalCfg::default()
    };
    // (a) A float Linear weight with its switch off names the switch.
    let f16 = f32_cache_cause(DType::F16, CacheUse::LinearFallback, &m);
    assert!(f16.contains("kernels.metal.f16_native=false"), "{f16}");
    assert!(!f16.contains("no native"), "{f16}");
    // (b) A quant outside the table has no kernel; a gated one names its switch.
    let i2s = f32_cache_cause(DType::I2S, CacheUse::LinearFallback, &m);
    assert!(i2s.contains("I2S has no native Metal kernel"), "{i2s}");
    assert!(!i2s.contains("kernels.metal.kquant_native is"), "{i2s}");
    let q5k = f32_cache_cause(DType::Q5K, CacheUse::LinearFallback, &m);
    assert!(
        q5k.contains("only with kernels.metal.kquant_native on"),
        "{q5k}"
    );
    assert!(native_quant_kernel(DType::Q5K, false).is_none());
    assert!(native_quant_kernel(DType::Q4K, false).is_some());
    // (c) A non-Linear tensor names no switch and no missing kernel, even with one off.
    for dt in [DType::F16, DType::Bf16, DType::F32, DType::Q5K] {
        let msg = f32_cache_cause(dt, CacheUse::NonLinear, &m);
        assert!(msg.contains("reads its weights at f32"), "{msg}");
        assert!(!msg.contains("kernels.metal.f16_native=false"), "{msg}");
        assert!(!msg.contains("no native Metal kernel"), "{msg}");
    }
}

#[test]
fn a_kv_write_exceeding_ring_capacity_or_32bit_index_is_refused() {
    // 4 rows of width 8: writes wrap modulo cap_rows, so positions past cap_rows and multi-row
    // writes crossing the wrap boundary are accepted as long as rows <= cap_rows.
    assert!(check_kv_write(32, 1, 8, 3, false).is_ok());
    assert!(check_kv_write(32, 4, 8, 0, false).is_ok());
    assert!(check_kv_write(32, 1, 8, 4, false).is_ok());
    assert!(check_kv_write(32, 2, 8, 3, false).is_ok());
    assert!(check_kv_write(32, 5, 8, 0, false).is_err());
    assert!(check_kv_write(0, 1, 8, 0, false).is_err());
    // A replay tape's position is dynamic: only the row count is checkable.
    assert!(check_kv_write(32, 1, 8, 99, true).is_ok());
    assert!(check_kv_write(32, 5, 8, 0, true).is_err());
    // The writers' element index is 32 bits wide: a cache with 2^16 rows of 2^16 elements fits,
    // while 2^17 rows of 2^16 elements exceeds u32::MAX.
    let (rs, huge) = (1 << 16, 1 << 33);
    assert!(check_kv_write(huge / 2, 1, rs, 0, false).is_ok());
    assert!(check_kv_write(huge, 1, rs, 0, false).is_err());
    assert!(check_kv_write(huge / 2, 1, rs, 0, true).is_ok());
    assert!(check_kv_write(huge, 1, rs, 0, true).is_err());
}

#[test]
fn replay_gpu_decode_op_eligibility() {
    let mut g = infr_core::graph::Graph::new();
    let logits = g.input(TensorDesc::new(vec![128], DType::F32));
    let uniform = g.input(TensorDesc::new(vec![64], DType::F32));
    let ids = g.input(TensorDesc::new(vec![2], DType::I32));
    let q4k = g.weight(TensorDesc::new(vec![8, 256], DType::Q4K));
    // Every natively read quantization now has a gather kernel; pick a dtype with none.
    for &(dt, ..) in NATIVE_QUANT_KERNELS {
        assert!(
            metal_embed_gather_kern(dt).is_some(),
            "{dt:?} has a native Linear kernel but no gather kernel"
        );
    }
    let ungathered = DType::I2S;
    assert!(metal_embed_gather_kern(ungathered).is_none());
    let [q2k, q3k, q5k, ungathered] = [DType::Q2K, DType::Q3K, DType::Q5K, ungathered]
        .map(|dt| g.weight(TensorDesc::new(vec![8, 256], dt)));
    let token = g.output(TensorDesc::new(vec![1], DType::F32));
    let gathered = g.output(TensorDesc::new(vec![2, 256], DType::F32));

    assert_eq!(
        replay_gpu_decode_op_supported(
            &Op::Argmax {
                x: logits,
                dst: token,
                n: 128,
                rows: 1,
            },
            &g,
        ),
        Some(true),
    );
    assert_eq!(
        replay_gpu_decode_op_supported(
            &Op::Argmax {
                x: logits,
                dst: token,
                n: 128,
                rows: 2,
            },
            &g,
        ),
        Some(false),
    );
    assert_eq!(
        replay_gpu_decode_op_supported(
            &Op::ArgmaxProb {
                x: logits,
                dst_id: token,
                dst_prob: token,
                n: 128,
            },
            &g,
        ),
        Some(true),
    );
    assert_eq!(
        replay_gpu_decode_op_supported(
            &Op::Sample {
                x: logits,
                u: uniform,
                dst: token,
                n: 128,
                top_k: 40,
                temp: 0.8,
                top_p: 0.95,
                min_p: 0.0,
            },
            &g,
        ),
        Some(true),
    );
    assert_eq!(
        replay_gpu_decode_op_supported(
            &Op::EmbedGather {
                ids,
                table: q4k,
                dst: gathered,
                rows: 1,
                ne: 256,
                scale: 1.0,
            },
            &g,
        ),
        Some(true),
    );
    assert_eq!(
        replay_gpu_decode_op_supported(
            &Op::EmbedGather {
                ids,
                table: q4k,
                dst: gathered,
                rows: 2,
                ne: 256,
                scale: 1.0,
            },
            &g,
        ),
        Some(false),
    );
    for (table, taped) in [(q2k, true), (q3k, true), (q5k, true), (ungathered, false)] {
        let gather = Op::EmbedGather {
            ids,
            table,
            dst: gathered,
            rows: 1,
            ne: 256,
            scale: 1.0,
        };
        assert_eq!(
            replay_gpu_decode_op_supported(&gather, &g),
            Some(taped),
            "{:?}",
            g.desc(table).dtype
        );
    }
}

#[test]
fn embed_gather_msl_reads_raw_i32_ids() {
    let src = include_str!("../../shaders/embed_gather.metal");
    assert_eq!(
        src.matches("device const int*").count(),
        4,
        "quant, f16, bf16, and f32 gather entry points must share the raw-i32 ID ABI",
    );
    assert!(
        !src.contains("device const float*  ids"),
        "numeric-f32 IDs require a host mirror and cannot be replayed",
    );
}

#[test]
fn sample_msl_has_position_dynamic_entrypoint() {
    let src = include_str!("../../shaders/elementwise_norms.metal");
    assert!(src.contains("kernel void sample_f32_dyn"));
    assert!(
        src.contains("positions[0]") && src.contains("& 63u"),
        "dynamic sampling must select the runner's position-indexed uniform slot",
    );
}

#[test]
fn sample_msl_has_vocab_split_entrypoints() {
    let src = include_str!("../../shaders/elementwise_norms.metal");
    assert!(src.contains("kernel void sample_f32_stage1"));
    assert!(src.contains("kernel void sample_f32_stage2"));
    assert!(src.contains("kernel void sample_f32_stage2_dyn"));
}

#[test]
fn sample_stage1_tracks_selected_logits_per_lane() {
    let src = include_str!("../../shaders/elementwise_norms.metal");
    assert!(src.contains("uint used_mask = 0u"));
    assert!(src.contains("used_mask |= 1u << slot"));
}

#[test]
fn dg_eb_sample_msl_entrypoint_present() {
    let src = include_str!("../../shaders/elementwise_norms.metal");
    assert!(src.contains("kernel void dg_eb_sample("));
    // One coalesced read over the 256 chunks: simdgroup max/min/sum reduce each chunk, then a
    // combine and a rescan of the drawn chunk (no full-row re-reads like the old three passes).
    for needle in [
        "simd_max(lmc)",
        "simd_min(cand)",
        "simd_sum(zs)",
        "chunk_m[c] = M;",
        "chunk_z[t] = local;",
    ] {
        assert!(src.contains(needle), "dg_eb_sample lost its `{needle}`");
    }
    // The executor binds logits, draws, argmax, entropy, sampled and the two row statistics in
    // that order before the param block, and the kernel writes both statistics on every launch.
    for slot in [
        "device const float* logits     [[buffer(0)]]",
        "device const float* draws      [[buffer(1)]]",
        "device uint*        argmax_id  [[buffer(2)]]",
        "device float*       entropy    [[buffer(3)]]",
        "device uint*        sampled_id [[buffer(4)]]",
        "device float*       max_z      [[buffer(5)]]",
        "device float*       z_sum      [[buffer(6)]]",
        "constant EbSampleParams& p     [[buffer(7)]]",
    ] {
        assert!(src.contains(slot), "dg_eb_sample lost its `{slot}` slot");
    }
    assert!(src.contains("max_z[row] = m;"));
    assert!(src.contains("z_sum[row] = ztot;"));
}

#[test]
fn eb_sample_tier_requires_256_threads_and_32_lane_simdgroups() {
    use super::sample::{EbSampleTier, eb_sample_tier};
    for cap in [0, 128, 255] {
        assert_eq!(
            eb_sample_tier(cap, 32),
            EbSampleTier::HostFallback,
            "cap {cap}"
        );
    }
    for cap in [256, 1024] {
        assert_eq!(eb_sample_tier(cap, 32), EbSampleTier::Gpu, "cap {cap}");
    }
    // The kernel's chunk indexing (`c = iter * EB_WARPS + sg`) and its simdgroup reductions
    // assume 32 lanes per simdgroup; any other execution width leaves chunk slots unread.
    for width in [16, 64] {
        for cap in [256, 1024] {
            assert_eq!(
                eb_sample_tier(cap, width),
                EbSampleTier::HostFallback,
                "cap {cap}, simdgroup width {width}"
            );
        }
    }
}

/// The host fallback (`dg_eb_sample` cannot run on the device) writes `Op::EbSample`'s reference
/// outputs per row and `infr_core::sampling::eb_sample_row_stats`' row `max`/`Z` when the graph
/// declares them, leaving the statistics absent when it does not.
#[test]
fn eb_sample_host_fallback_writes_the_stats_too() {
    use super::sample::{EbSampleHost, eb_sample_host_rows};
    let (rows, n) = (3usize, 37usize);
    let logits: Vec<f32> = (0..rows * n)
        .map(|i| ((i * 17) % 29) as f32 * 0.25 - 3.0)
        .collect();
    let draws = [0.125f32, 0.5, 0.875, 1.3];
    let EbSampleHost {
        argmax,
        entropy,
        sampled,
        stats,
    } = eb_sample_host_rows(&logits, &draws, rows, n, true);
    let (maxs, zs) = stats.expect("stats requested");
    let mut scratch = vec![0f32; n];
    for row in 0..rows {
        let row_logits = &logits[row * n..(row + 1) * n];
        let (want_argmax, want_entropy, want_sampled) =
            infr_core::sampling::eb_sample_row(row_logits, draws[rows], draws[row], &mut scratch);
        let (_, want_max, want_z) =
            infr_core::sampling::eb_sample_row_stats(row_logits, draws[rows], &mut scratch);
        assert_eq!(argmax[row], want_argmax, "row {row}: argmax");
        assert_eq!(
            entropy[row].to_bits(),
            want_entropy.to_bits(),
            "row {row}: entropy"
        );
        assert_eq!(sampled[row], want_sampled, "row {row}: sampled");
        assert_eq!(maxs[row].to_bits(), want_max.to_bits(), "row {row}: max");
        assert_eq!(zs[row].to_bits(), want_z.to_bits(), "row {row}: Z");
    }
    let plain = eb_sample_host_rows(&logits, &draws, rows, n, false);
    assert!(
        plain.stats.is_none(),
        "stats declared absent stay unwritten"
    );
    assert_eq!(plain.argmax, argmax);
    assert_eq!(plain.entropy, entropy);
    assert_eq!(plain.sampled, sampled);
}

#[test]
fn qknormrope_uses_combined_sincos() {
    let src = include_str!("../../shaders/rope_ffn.metal");
    assert_eq!(src.matches("rope_sincos(ang)").count(), 3);
}

#[test]
fn rmsnorm_has_vec4_decode_entrypoint() {
    let src = include_str!("../../shaders/elementwise_norms.metal");
    assert!(src.contains("kernel void rmsnorm_vec4_f32"));
    assert!(src.contains("device const float4* x"));
    assert!(src.contains("device const float4* w"));
    assert!(src.contains("device float4*       dst"));
}

#[test]
fn rmsnorm_add_has_a_gpu_entrypoint() {
    let src = include_str!("../../shaders/elementwise_norms.metal");
    assert!(src.contains("kernel void rmsnorm_add_f32"));
    // dst accumulates the normed row, then takes `Op::RmsNormAdd`'s scale.
    assert!(contains_tokens(
        src,
        "float v = dst[base + i] + x[base + i] * s * w[i];"
    ));
    assert!(contains_tokens(
        src,
        "dst[base + i] = (p.scale == 1.0f) ? v : v * p.scale;"
    ));
}

#[test]
fn rmsnorm_wide_and_vec4_policy_covers_up_to_32_rows() {
    assert!(prefer_rmsnorm_vec4(1, 2048));
    assert!(prefer_rmsnorm_vec4(4, 5376));
    assert!(prefer_rmsnorm_vec4(8, 2048));
    assert!(prefer_rmsnorm_vec4(16, 2048));
    assert!(prefer_rmsnorm_vec4(32, 5376));
    assert!(!prefer_rmsnorm_vec4(33, 5376));
    assert!(!prefer_rmsnorm_vec4(1, 1152));
    assert!(!prefer_rmsnorm_vec4(1, 2049));

    assert!(prefer_rmsnorm_wide(4, 512));
    assert!(!prefer_rmsnorm_wide(5, 512));
    assert!(!prefer_rmsnorm_wide(8, 1024));
    assert!(prefer_rmsnorm_wide(8, 1152));
    assert!(prefer_rmsnorm_wide(32, 1152));
    assert!(!prefer_rmsnorm_wide(33, 1152));
}

#[test]
fn gated_rmsnorm_msl_fuses_silu_on_store() {
    let src = include_str!("../../shaders/elementwise_norms.metal");
    assert!(src.contains("kernel void gated_rmsnorm_f32"));
    assert!(src.contains("float silu = z / (1.0f + exp(-z))"));
}

/// Match a shader tripwire on TOKENS, not on exact source formatting — the same helper the
/// `kernel_names` suite uses, and for the same reason: these `.metal` files are macro bodies
/// with column-aligned `\` continuations, so adding one long line re-pads its neighbours and a
/// formatter may respace an expression without changing a bit of generated code. A raw
/// `contains` tripwire goes red on both, and a guard that cries wolf is one the next person
/// relaxes.
fn contains_tokens(src: &str, needle: &str) -> bool {
    let despace = |s: &str| -> String { s.chars().filter(|c| !c.is_whitespace()).collect() };
    despace(src).contains(&despace(needle))
}

#[test]
fn deltanet_msl_has_hoisted_gate_scan() {
    let src = include_str!("../../shaders/deltanet.metal");
    assert!(contains_tokens(src, "kernel void deltanet_gates_f32"));
    assert!(contains_tokens(src, "host_name(\"deltanet_gates_k4\")"));
    // The 8-row crossover itself: rows=4 measured NEUTRAL and rows=2 REGRESSED, so the
    // prepared path must not be taken below 8 (see `prefer_deltanet_gate_prep`).
    assert!(!prefer_deltanet_gate_prep(4));
    assert!(prefer_deltanet_gate_prep(8));
}

#[test]
fn deltanet_msl_has_hoisted_qk_norm() {
    let src = include_str!("../../shaders/deltanet.metal");
    assert!(contains_tokens(src, "kernel void deltanet_norm_f32_t"));
    assert!(contains_tokens(src, "host_name(\"deltanet_prepared_k4\")"));
    // Q/k prep first wins at 8 rows; 4 rows measured neutral because it stays inline.
    assert!(!prefer_deltanet_norm_prep(4));
    assert!(prefer_deltanet_norm_prep(8));
}

#[test]
fn conv1d_msl_has_parallel_prefill_passes() {
    let src = include_str!("../../shaders/deltanet.metal");
    assert!(contains_tokens(src, "kernel void conv1d_silu_par_f32"));
    assert!(contains_tokens(src, "kernel void conv1d_shift_f32"));
    assert!(!prefer_conv1d_parallel(2, 4));
    assert!(prefer_conv1d_parallel(3, 4));
}

#[test]
fn argmax_split_policy_only_targets_vocab_scale_inputs() {
    assert_eq!(argmax_split_groups(151_936), Some(38));
    assert_eq!(argmax_split_groups(32_768), Some(8));
    assert_eq!(argmax_split_groups(8_192), None);
    assert_eq!(argmax_split_groups(4_099), None);
}

#[test]
fn sample_split_policy_only_targets_vocab_scale_inputs() {
    assert_eq!(sample_split_groups(151_936), Some(38));
    assert_eq!(sample_split_groups(32_768), Some(8));
    assert_eq!(sample_split_groups(8_192), None);
    assert_eq!(sample_split_groups(4_099), None);
}

#[test]
fn sample_split_sizes_merge_candidates_from_top_k() {
    assert_eq!(sample_split_shape(151_936, 20), Some((38, 760)));
    assert_eq!(sample_split_shape(151_936, 64), Some((38, 2_432)));
    assert_eq!(sample_split_shape(8_192, 20), None);
}

#[test]
fn sample_top_k_clamps_to_group_cap() {
    assert_eq!(sample_top_k(20), 20);
    assert_eq!(sample_top_k(64), 64);
    // A top_k past the shader's per-group SAMPLE_KMAX must clamp so the packed stage-1 param
    // and the scratch sizing agree (no out-of-bounds device write).
    assert_eq!(sample_top_k(100), 64);
    // The candidate count in `sample_split_shape` is derived from the SAME clamp.
    assert_eq!(sample_split_shape(151_936, 100), Some((38, 38 * 64)));
}

#[test]
fn softmax_tier_needs_full_256_wide_group() {
    assert_eq!(softmax_tier(256), SoftmaxTier::Wide);
    assert_eq!(softmax_tier(1024), SoftmaxTier::Wide);
    // A capacity-capped device can't run the 256-wide cross-lane reduction correctly.
    assert_eq!(softmax_tier(255), SoftmaxTier::HostScalar);
    assert_eq!(softmax_tier(0), SoftmaxTier::HostScalar);
}

#[test]
fn qui_linear_kerns_are_format_matched() {
    // Every base `weight_qui` can produce. The single registry must map each base × suffix to
    // the format-matched kernel name for all four cooperative/row-tiled variants.
    let bases = [
        "linear_quik4",
        "linear_quik6",
        "linear_quik8",
        "linear_q4k",
        "linear_q5k",
        "linear_q2k",
        "linear_q3k",
        "linear_q6k",
        "linear_q8_0",
        "linear_q5_0",
        "linear_q4_0",
        "linear_q5_1",
        "linear_q4_1",
        "linear_mxfp4",
        "linear_nvfp4",
        "linear_q2_0",
        "linear_pq2_0",
        "linear_tq2_0",
        "linear_tq1_0",
        "linear_ptq1_0",
        "linear_q1_0",
        "linear_pq1_0",
        "linear_iq4xs",
        "linear_iq4nl",
        "linear_iq2xxs",
        "linear_iq3xxs",
        "linear_iq3s",
        "linear_iq2s",
        "linear_iq2xs",
        "linear_iq1s",
        "linear_iq1m",
    ];
    for base in bases {
        let k =
            qui_linear_kerns(base).unwrap_or_else(|| panic!("no registry entry for base {base}"));
        assert_eq!(k.hmm, format!("{base}_hmm").as_str());
        assert_eq!(k.cmm, format!("{base}_cmm").as_str());
        assert_eq!(k.rt, format!("{base}_rt").as_str());
        let expected_cmm_ks = format!("{base}_cmm_ks");
        assert_eq!(k.cmm_ks, expected_cmm_ks.as_str());
        assert_eq!(k.smm_rt1, format!("{base}_smm_rt1").as_str());
        assert_eq!(k.smm_rt2, format!("{base}_smm_rt2").as_str());
    }
    // Q2_K/Q3_K are now NATIVE (their `linear_q2k`/`linear_q3k` decode kernels exist), so the
    // registry resolves them like every other native K-quant.
    assert!(qui_linear_kerns("linear_q2k").is_some());
    assert!(qui_linear_kerns("linear_q3k").is_some());
    // An unknown base is still a loud registry miss, never a silent quik8 default.
    assert!(qui_linear_kerns("linear_quik_bogus").is_none());
}

#[test]
fn iq4nl_small_multirow_prefers_rt() {
    assert!(!prefer_iq4nl_rt("linear_iq4nl", 1));
    for m in 2..=4 {
        assert!(prefer_iq4nl_rt("linear_iq4nl", m));
    }
    assert!(!prefer_iq4nl_rt("linear_iq4nl", 5));
    assert!(!prefer_iq4nl_rt("linear_q4_0", 2));
}

/// The mrv m-ladder moved to the shared `infr_core::tier` policy (candidate F): the configured
/// band must reproduce the OLD inline `(2..=8).contains(&m) && out_f < 65536` decision exactly.
#[test]
fn mrv_band_matches_inline_formula() {
    use infr_core::tier::{LinearTier, linear_tier};
    let old = |m: usize, out_f: usize| (2..=8).contains(&m) && out_f < 65536;
    for m in 0usize..=12 {
        for &out_f in &[1usize, 1152, 6912, 9216, 65_535, 65_536, 248_320] {
            let tier = linear_tier(m, out_f, &[MRV_BAND]);
            assert_eq!(
                matches!(tier, LinearTier::MultiRow { .. }),
                old(m, out_f),
                "mrv band m={m} out_f={out_f}"
            );
            assert_eq!(m == 1, tier == LinearTier::Decode, "decode m={m}");
        }
    }
    // INFR_METAL_LMHEAD_MRV lifts ONLY the lm_head ceiling — the m window is untouched.
    let lifted = infr_core::tier::MultiRowBand {
        out_f_max: usize::MAX,
        ..MRV_BAND
    };
    assert!(lifted.contains(8, 248_320));
    assert!(!lifted.contains(9, 248_320));
    assert!(!lifted.contains(1, 6912));
}

#[test]
fn q5k_row_tile_policy_is_limited_to_four_rows() {
    for m in [1usize, 2, 3, 5] {
        assert!(!prefer_q5k_rt("linear_q5k", m, true));
    }
    assert!(prefer_q5k_rt("linear_q5k", 4, true));
    assert!(!prefer_q5k_rt("linear_q5k", 4, false));
    assert!(!prefer_q5k_rt("linear_q4k", 4, true));
}

#[test]
fn quant_smm_policy_targets_4_to_16_rows_with_64_aligned_k() {
    for m in [0usize, 1, 2, 3, SMM_MAX_M + 1, 32] {
        assert!(
            !prefer_quant_smm("linear_q4k", m, 256, 256, true, true),
            "m={m}"
        );
    }
    for m in [SMM_MIN_M, 5, 8, 9, 12, SMM_MAX_M] {
        assert!(
            prefer_quant_smm("linear_q4k", m, 256, 256, true, true),
            "m={m}"
        );
        assert!(
            !prefer_quant_smm("linear_q4k", m, 256, 256, false, true),
            "m={m} disabled"
        );
        assert!(
            !prefer_quant_smm("linear_q4k", m, 224, 256, true, true),
            "m={m} unaligned k"
        );
    }
    assert!(prefer_quant_smm(
        "linear_q4k",
        8,
        256,
        SMM_OUT_F_MAX,
        true,
        true
    ));
    assert!(!prefer_quant_smm(
        "linear_q4k",
        8,
        256,
        SMM_OUT_F_MAX + 1,
        true,
        true
    ));
    assert!(!prefer_quant_smm("linear_iq4nl", 4, 256, 256, true, true));
    assert!(prefer_quant_smm("linear_iq4nl", 5, 256, 256, true, true));
    assert!(!prefer_quant_smm("linear_q5k", 4, 256, 256, true, true));
    assert!(prefer_quant_smm("linear_q5k", 4, 256, 256, true, false));
    assert!(prefer_quant_smm("linear_q5k", 5, 256, 256, true, true));
}

#[test]
fn quant_linear_reads_srow_matches_cmm_routing() {
    let on = MetalCfg::default();
    let no_smm = MetalCfg {
        smm: false,
        ..MetalCfg::default()
    };
    let no_q5k_rt = MetalCfg {
        q5k_rt: false,
        ..MetalCfg::default()
    };
    let no_smm_no_q5k_rt = MetalCfg {
        smm: false,
        q5k_rt: false,
        ..MetalCfg::default()
    };
    let q = |dt, m, out_f, w_off, c| quant_linear_reads_srow(dt, m, 256, out_f, w_off, c);
    for dt in [DType::F16, DType::Bf16, DType::F32] {
        assert!(!q(dt, 40, 256, 0, &on));
    }
    assert!(!q(DType::Q4K, 1, 256, 0, &on));
    assert!(!q(DType::Q4K, 4, 256, 0, &on));
    assert!(!q(DType::Q4K, 4, 256, 0, &no_smm));
    assert!(!q(DType::Q4K, 12, 256, 0, &on));
    assert!(q(DType::Q4K, 12, 256, 0, &no_smm));
    assert!(q(DType::Q4K, 12, 70_016, 0, &on));
    assert!(q(DType::Q4K, 24, 256, 0, &on));
    assert!(!q(DType::Q4K, 40, 80, 0, &on));
    assert!(!q(DType::Iq4Nl, 4, 256, 0, &on));
    assert!(!q(DType::Q5K, 4, 256, 0, &on));
    assert!(!q(DType::Q5K, 4, 256, 128, &no_q5k_rt));
    assert!(q(DType::Q5K, 4, 256, 128, &no_smm_no_q5k_rt));
}

#[test]
fn sc_embt_f16_linear_selects_native_f16_cmm_for_canvas_batches() {
    const VOCAB: usize = 262_144;
    const NE: usize = 2816;
    let mcfg = MetalCfg::default();
    for m in [8usize, 16, 64, 128] {
        let shapes = float_shapes(DType::F16, m, VOCAB, NE, &mcfg);
        assert!(shapes.f16_native, "m={m}");
        assert!(shapes.f16_cmm, "m={m}");
        assert_eq!(
            select_float_linear(DType::F16, m, NE, 0, &shapes, &mcfg, true),
            FloatLinearPath::Cmm,
            "m={m}"
        );
    }
    let m4 = float_shapes(DType::F16, 4, VOCAB, NE, &mcfg);
    assert_eq!(
        select_float_linear(DType::F16, 4, NE, 0, &m4, &mcfg, true),
        FloatLinearPath::Mrv("linear_f16_mrv")
    );
    let m1 = float_shapes(DType::F16, 1, VOCAB, NE, &mcfg);
    assert_eq!(
        select_float_linear(DType::F16, 1, NE, 0, &m1, &mcfg, true),
        FloatLinearPath::Native
    );
}

/// The smallest graph `replay_shape` admits: a `QkNormRope` and a one-row f16 attention. Every
/// tensor is Internal or a Weight, so an empty `Bindings` passes its binding check.
fn replay_base_graph() -> Graph {
    let mut g = Graph::new();
    let x = g.internal(TensorDesc::new(vec![1, 64], DType::F32));
    let w = g.weight(TensorDesc::new(vec![64], DType::F32));
    let positions = g.internal(TensorDesc::new(vec![1], DType::I32));
    let q = g.internal(TensorDesc::new(vec![1, 64], DType::F16));
    g.push(Op::QkNormRope {
        x,
        weight: w,
        positions,
        dst: q,
        rows: 1,
        n_head: 1,
        head_dim: 64,
        rope_dim: 64,
        theta: 1e4,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    let k_cache = g.internal(TensorDesc::new(vec![8, 64], DType::F16));
    let v_cache = g.internal(TensorDesc::new(vec![8, 64], DType::F16));
    let dst = g.internal(TensorDesc::new(vec![1, 64], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache,
        v_cache,
        dst,
        rows: 1,
        kv_len: 1,
        n_head: 1,
        n_kv: 1,
        head_dim: 64,
        scale: 0.125,
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    g
}

struct MoeCase {
    exp_dtype: DType,
    n_expert: u32,
    fused_gate_up: bool,
    in_scale: bool,
    down_scale: bool,
    own_router_x: bool,
}

impl Default for MoeCase {
    fn default() -> Self {
        Self {
            exp_dtype: DType::Q4K,
            n_expert: 2,
            fused_gate_up: false,
            in_scale: false,
            down_scale: false,
            own_router_x: false,
        }
    }
}

/// Append a single-row `MoeFfn` whose device-path eligibility is controlled by `c`.
fn push_moe(g: &mut Graph, c: MoeCase) {
    let x = g.internal(TensorDesc::new(vec![1, 256], DType::F32));
    let router_x = if c.own_router_x {
        g.internal(TensorDesc::new(vec![1, 256], DType::F32))
    } else {
        x
    };
    let ne = c.n_expert as usize;
    let router = g.weight(TensorDesc::new(vec![ne, 256], DType::F32));
    let exps = g.weight(TensorDesc::new(vec![ne, 256, 256], c.exp_dtype));
    let scale = g.weight(TensorDesc::new(vec![ne], DType::F32));
    let dst = g.internal(TensorDesc::new(vec![1, 256], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x,
        router,
        gate_exps: exps,
        up_exps: exps,
        down_exps: exps,
        in_scale: c.in_scale.then_some(scale),
        down_scale: c.down_scale.then_some(scale),
        dst,
        ne: 256,
        n_expert: c.n_expert,
        n_used: 2,
        n_ff_exp: 256,
        scale: 1.0,
        act: infr_core::graph::Activation::Silu,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        fused_gate_up: c.fused_gate_up,
        ungated: false,
        router_ne: 0,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        expert_ids: None,
        swiglu_clamp: None,
    });
}

/// Replay admission must refuse every graph holding an op whose arm computes on the
/// host, since the tape records only device dispatches and would replay without the op.
/// `RmsNormAdd` and device-path `MoeFfn` (including `fused_gate_up`, `down_scale`, and
/// `router_x != x`) run on the GPU and replay; a `MoeFfn` sent to the host (`in_scale`,
/// `F32` expert banks, `n_expert > 1024`, or `kernels.metal.moe=false`), an `EbSample`
/// (multi-row DiffusionGemma op not admitted to single-token decode replay), and a graph that
/// opted out of replay are refused.
#[test]
fn replay_refuses_graphs_with_host_computed_ops() {
    let mut cfg = infr_core::config::Config::default();
    cfg.kernels.metal.moe = true;
    let m = &cfg.kernels.metal;
    let b = Bindings::new();
    assert!(
        replay_shape(&replay_base_graph(), &b, m),
        "the base graph replays"
    );
    for (label, case) in [
        ("default device path", MoeCase::default()),
        (
            "fused_gate_up",
            MoeCase {
                fused_gate_up: true,
                ..Default::default()
            },
        ),
        (
            "down_scale",
            MoeCase {
                down_scale: true,
                ..Default::default()
            },
        ),
        (
            "router_x != x",
            MoeCase {
                own_router_x: true,
                ..Default::default()
            },
        ),
    ] {
        let mut g = replay_base_graph();
        push_moe(&mut g, case);
        assert!(
            replay_shape(&g, &b, m),
            "{label} MoE runs on device and replays"
        );
    }

    let mut g = replay_base_graph();
    let x = g.internal(TensorDesc::new(vec![1, 64], DType::F32));
    let w = g.weight(TensorDesc::new(vec![64], DType::F32));
    let dst = g.internal(TensorDesc::new(vec![1, 64], DType::F32));
    g.push(Op::RmsNormAdd {
        x,
        weight: w,
        dst,
        rows: 1,
        dim: 64,
        eps: 1e-6,
        scale: 1.0,
    });
    assert!(replay_shape(&g, &b, m), "RmsNormAdd runs on the GPU");

    let mut g = replay_base_graph();
    let x = g.internal(TensorDesc::new(vec![1, 64], DType::F32));
    let draws = g.input(TensorDesc::new(vec![2], DType::F32));
    let dst_argmax = g.internal(TensorDesc::new(vec![1], DType::F32));
    let dst_entropy = g.internal(TensorDesc::new(vec![1], DType::F32));
    let dst_sampled = g.internal(TensorDesc::new(vec![1], DType::F32));
    g.push(Op::EbSample {
        x,
        draws,
        dst_argmax,
        dst_entropy,
        dst_sampled,
        dst_max: None,
        dst_z: None,
        rows: 1,
        n: 64,
    });
    assert!(
        !replay_shape(&g, &b, m),
        "EbSample is not admitted to single-token decode replay"
    );

    for (label, case) in [
        (
            "in_scale",
            MoeCase {
                in_scale: true,
                ..Default::default()
            },
        ),
        (
            "F32 expert banks",
            MoeCase {
                exp_dtype: DType::F32,
                ..Default::default()
            },
        ),
        (
            "n_expert > 1024",
            MoeCase {
                n_expert: 1025,
                ..Default::default()
            },
        ),
    ] {
        let mut g = replay_base_graph();
        push_moe(&mut g, case);
        assert!(!replay_shape(&g, &b, m), "MoeFfn {label} runs on the host");
    }

    let mut host_moe = cfg.kernels.metal.clone();
    host_moe.moe = false;
    let mut g = replay_base_graph();
    push_moe(&mut g, MoeCase::default());
    assert!(
        !replay_shape(&g, &b, &host_moe),
        "MoeFfn with kernels.metal.moe=false runs on the host"
    );

    let mut g = replay_base_graph();
    g.no_decode_replay = true;
    assert!(!replay_shape(&g, &b, m), "the graph opted out of replay");
}

/// The scratch pool holds one buffer per tag, reused for any request it fits and grown
/// geometrically. The KV dequant prepass asks for a size that grows by a row per decode token;
/// the old pool, keyed on (size, tag), kept one buffer per size for the backend's life.
#[test]
#[ignore = "requires a Metal GPU"]
fn scratch_pool_keeps_one_buffer_per_tag() {
    let be = MetalBackend::new().expect("Metal backend");
    let row = 64;
    // Every distinct buffer handed out, held so none is freed and its address reused.
    let mut distinct: Vec<Arc<MtlBuffer>> = Vec::new();
    for kv_len in 1..=512 {
        let buf = be.scratch_buf(kv_len * row, 18).unwrap();
        assert!(buf.length() as usize >= kv_len * row * 4);
        if !distinct.iter().any(|b| Arc::ptr_eq(b, &buf)) {
            distinct.push(buf);
        }
    }
    assert_eq!(
        be.scratch.lock().unwrap().len(),
        1,
        "one entry for the tag, not one per size"
    );
    assert_eq!(
        distinct.len(),
        512usize.ilog2() as usize + 1,
        "growth reallocations"
    );
    let last = be.scratch_buf(512 * row, 18).unwrap();
    let small = be.scratch_buf(row, 18).unwrap();
    assert!(
        Arc::ptr_eq(&last, &small),
        "a smaller request reuses the pooled buffer"
    );
}

#[test]
fn replay_admits_single_row_plain_rope_and_refuses_multi_row() {
    let m = &infr_core::config::Config::default().kernels.metal;
    let b = Bindings::new();
    for (neox, backward, with_ff, rows, want) in [
        (false, false, false, 1u32, true),
        (true, false, false, 1, true),
        (false, true, true, 1, true),
        (true, true, true, 1, true),
        (false, false, false, 2, false),
    ] {
        let mut g = Graph::new();
        let x = g.internal(TensorDesc::new(vec![rows as usize, 1, 64], DType::F32));
        let pos = g.internal(TensorDesc::new(vec![rows as usize], DType::I32));
        let ff = with_ff.then(|| g.internal(TensorDesc::new(vec![32], DType::F32)));
        let q = g.internal(TensorDesc::new(vec![rows as usize, 1, 64], DType::F32));
        g.push(Op::Rope {
            x,
            positions: pos,
            dst: q,
            rows,
            n_head: 1,
            head_dim: 64,
            rope_dim: 64,
            theta: 1e4,
            freq_factors: ff,
            x_stride: 0,
            x_off: 0,
            bias: None,
            neox,
            backward,
        });
        let kc = g.internal(TensorDesc::new(vec![16, 1, 64], DType::F16));
        let vc = g.internal(TensorDesc::new(vec![16, 1, 64], DType::F16));
        let dst = g.internal(TensorDesc::new(vec![1, 1, 64], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: 1,
            n_kv: 1,
            head_dim: 64,
            scale: 0.125,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        assert_eq!(
            replay_shape(&g, &b, m),
            want,
            "neox={neox} backward={backward} ff={with_ff} rows={rows}"
        );
    }
}

/// A graph the tape refuses (no attention op), ending in the gather and sample a
/// chain would run. Returns it with its bound tensors: the rope's input and positions, the
/// gather's ids, table and output, and the sample's logits, uniform and output.
fn unreplayable_decode_graph() -> (Graph, [TensorId; 8]) {
    let mut unsupported = Graph::new();
    let bad_rope_x = unsupported.input(TensorDesc::new(vec![1, 1, 64], DType::F32));
    let bad_positions = unsupported.input(TensorDesc::new(vec![1], DType::I32));
    let bad_rope_dst = unsupported.internal(TensorDesc::new(vec![1, 1, 64], DType::F32));
    unsupported.push(Op::Rope {
        x: bad_rope_x,
        positions: bad_positions,
        dst: bad_rope_dst,
        rows: 1,
        n_head: 1,
        head_dim: 64,
        rope_dim: 64,
        theta: 10_000.0,
        freq_factors: None,
        x_stride: 0,
        neox: false,
        backward: false,
        x_off: 0,
        bias: None,
    });
    let bad_ids = unsupported.input(TensorDesc::new(vec![1], DType::I32));
    let bad_table = unsupported.weight(TensorDesc::new(vec![8, 64], DType::F16));
    let bad_gathered = unsupported.output(TensorDesc::new(vec![1, 64], DType::F32));
    unsupported.push(Op::EmbedGather {
        ids: bad_ids,
        table: bad_table,
        dst: bad_gathered,
        rows: 1,
        ne: 64,
        scale: 1.0,
    });
    let bad_logits = unsupported.input(TensorDesc::new(vec![128], DType::F32));
    let bad_uniform = unsupported.input(TensorDesc::new(vec![64], DType::F32));
    let bad_sampled = unsupported.output(TensorDesc::new(vec![1], DType::F32));
    unsupported.push(Op::Sample {
        x: bad_logits,
        u: bad_uniform,
        dst: bad_sampled,
        n: 128,
        top_k: 4,
        temp: 1.0,
        top_p: 1.0,
        min_p: 0.0,
    });
    let ids = [
        bad_rope_x,
        bad_positions,
        bad_ids,
        bad_table,
        bad_gathered,
        bad_logits,
        bad_uniform,
        bad_sampled,
    ];
    (unsupported, ids)
}

/// The bound tensors of [`replayable_decode_graph`].
struct DecodeTensors {
    rope_x: TensorId,
    positions: TensorId,
    rope_weight: TensorId,
    norm_weight: TensorId,
    q: TensorId,
    k_cache: TensorId,
    v_cache: TensorId,
    ids: TensorId,
    table: TensorId,
    gathered: TensorId,
    logits: TensorId,
    uniform: TensorId,
    sampled: TensorId,
    greedy: TensorId,
}

/// A decode graph of head width `hd` the tape records: rope, gated norm, attention, then the
/// embedding gather and both samplers.
fn replayable_decode_graph(hd: usize) -> (Graph, DecodeTensors) {
    let mut g = Graph::new();

    let rope_x = g.input(TensorDesc::new(vec![1, 1, hd], DType::F32));
    let positions = g.input(TensorDesc::new(vec![1], DType::I32));
    let rope_weight = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let rope_dst = g.internal(TensorDesc::new(vec![1, 1, hd], DType::F32));
    g.push(Op::QkNormRope {
        x: rope_x,
        weight: rope_weight,
        positions,
        dst: rope_dst,
        rows: 1,
        n_head: 1,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 10_000.0,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });

    let norm_weight = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let norm_dst = g.internal(TensorDesc::new(vec![1, 1, hd], DType::F32));
    g.push(Op::GatedRmsNorm {
        x: rope_x,
        weight: norm_weight,
        gate: rope_x,
        dst: norm_dst,
        rows: 1,
        n_head: 1,
        head_dim: hd as u32,
        eps: 1e-6,
    });

    let q = g.input(TensorDesc::new(vec![1, 1, hd], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![8, 1, hd], DType::F16));
    let v_cache = g.input(TensorDesc::new(vec![8, 1, hd], DType::F16));
    let attn_dst = g.internal(TensorDesc::new(vec![1, 1, hd], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache,
        v_cache,
        dst: attn_dst,
        rows: 1,
        kv_len: 1,
        n_head: 1,
        n_kv: 1,
        head_dim: hd as u32,
        scale: 0.0625,
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });

    let ids = g.input(TensorDesc::new(vec![1], DType::I32));
    let table = g.weight(TensorDesc::new(vec![8, hd], DType::F16));
    let gathered = g.output(TensorDesc::new(vec![1, hd], DType::F32));
    g.push(Op::EmbedGather {
        ids,
        table,
        dst: gathered,
        rows: 1,
        ne: hd as u32,
        scale: 1.0,
    });

    let logits = g.input(TensorDesc::new(vec![128], DType::F32));
    let uniform = g.input(TensorDesc::new(vec![64], DType::F32));
    let sampled = g.output(TensorDesc::new(vec![1], DType::F32));
    let greedy = g.output(TensorDesc::new(vec![1], DType::F32));
    g.push(Op::Sample {
        x: logits,
        u: uniform,
        dst: sampled,
        n: 128,
        top_k: 4,
        temp: 1.0,
        top_p: 1.0,
        min_p: 0.0,
    });
    g.push(Op::Argmax {
        x: logits,
        dst: greedy,
        n: 128,
        rows: 1,
    });
    let tensors = DecodeTensors {
        rope_x,
        positions,
        rope_weight,
        norm_weight,
        q,
        k_cache,
        v_cache,
        ids,
        table,
        gathered,
        logits,
        uniform,
        sampled,
        greedy,
    };
    (g, tensors)
}

#[test]
#[ignore = "requires a Metal GPU"]
fn replay_gpu_decode_ops_observe_dynamic_inputs() {
    // Head width 256 has the smallest `attnvec_threads` need, so it is the width the runner's
    // pipeline caps admit (docs/backends/metal.md).
    const HD: usize = 256;
    const TEST: &str = "replay_gpu_decode_ops_observe_dynamic_inputs";
    let be = MetalBackend::new().expect("Metal backend");
    let kernel = dyn_attnvec_kern(DType::F16, HD);
    if let Err(why) = be.kernel_fits(kernel, attnvec_threads(HD)) {
        infr_testkit::not_exercised(TEST, &why);
        return;
    }
    let split_fits = crate::policy::decode_split_splits(true, 1, 1, HD, 0).is_some()
        && be.kernel_fits("attnvec_dyn_split_f16kv_hd256", 256).is_ok()
        && be.kernel_fits("attnvec_split_reduce_f32", 32).is_ok();
    let attn_kernels: &[&str] = if split_fits {
        &["attnvec_dyn_split_f16kv_hd256", "attnvec_split_reduce_f32"]
    } else {
        &[kernel]
    };
    let (g, t) = replayable_decode_graph(HD);
    let DecodeTensors {
        rope_x,
        positions,
        rope_weight,
        norm_weight,
        q,
        k_cache,
        v_cache,
        ids,
        table,
        gathered,
        logits,
        uniform,
        sampled,
        greedy,
    } = t;

    let alloc = |bytes: &[u8]| -> Box<dyn Buffer> {
        let buf = be
            .alloc(bytes.len().max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(buf.as_ref(), bytes).unwrap();
        buf
    };
    let zeros_f32 = vec![0u8; HD * 4];
    let zeros_f16_cache = vec![0u8; 8 * HD * 2];
    let table_values: Vec<u16> = (0..8)
        .flat_map(|row| std::iter::repeat_n(half::f16::from_f32(row as f32).to_bits(), HD))
        .collect();
    let norm_weight_values = [1.0f32; HD];
    let logits_values: Vec<f32> = (0..128).map(|i| -(i as f32) * 0.1).collect();
    let mut uniform_values = [0.0f32; 64];
    uniform_values[0] = 0.01;

    let rope_x_buf = alloc(&zeros_f32);
    let rope_weight_buf = alloc(bytemuck::cast_slice(&[1.0f32; HD]));
    let norm_weight_buf = alloc(bytemuck::cast_slice(&norm_weight_values));
    let positions_buf = alloc(bytemuck::cast_slice(&[0i32]));
    let q_buf = alloc(&zeros_f32);
    let k_buf = alloc(&zeros_f16_cache);
    let v_buf = alloc(&zeros_f16_cache);
    let ids_buf = alloc(bytemuck::cast_slice(&[1i32]));
    let table_buf = alloc(bytemuck::cast_slice(&table_values));
    let gathered_buf = alloc(&vec![0u8; HD * 4]);
    let logits_buf = alloc(bytemuck::cast_slice(&logits_values));
    let uniform_buf = alloc(bytemuck::cast_slice(&uniform_values));
    let sampled_buf = alloc(&[0u8; 4]);
    let greedy_buf = alloc(&[0u8; 4]);

    let mut bindings = Bindings::new();
    bindings.bind(rope_x, rope_x_buf.as_ref());
    bindings.bind(rope_weight, rope_weight_buf.as_ref());
    bindings.bind(norm_weight, norm_weight_buf.as_ref());
    bindings.bind(positions, positions_buf.as_ref());
    bindings.bind(q, q_buf.as_ref());
    bindings.bind(k_cache, k_buf.as_ref());
    bindings.bind(v_cache, v_buf.as_ref());
    bindings.bind(ids, ids_buf.as_ref());
    bindings.bind(table, table_buf.as_ref());
    bindings.bind(gathered, gathered_buf.as_ref());
    bindings.bind(logits, logits_buf.as_ref());
    bindings.bind(uniform, uniform_buf.as_ref());
    bindings.bind(sampled, sampled_buf.as_ref());
    bindings.bind(greedy, greedy_buf.as_ref());

    let plan = be.compile(&g).unwrap();
    // Asserted first, before anything runs: a graph the executor refuses to record would
    // otherwise leave this test passing without ever exercising the tape.
    assert_eq!(
        be.replay_blocker(&g, &bindings),
        None,
        "the decode graph must be replay-capable"
    );
    be.observe_dispatches(true);
    be.execute(plan.as_ref(), &bindings).unwrap();
    for &k in attn_kernels {
        be.assert_kernel_dispatched(k);
    }
    let first_tape = {
        let replay = be.replay.lock().unwrap();
        let tape = replay.as_ref().expect("first execute must record a tape");
        (tape.fp, tape.entries.len())
    };

    let mut gathered_bytes = vec![0u8; HD * 4];
    be.download(gathered_buf.as_ref(), &mut gathered_bytes)
        .unwrap();
    assert_eq!(bytemuck::cast_slice::<u8, f32>(&gathered_bytes)[0], 1.0);
    let mut token_bytes = [0u8; 4];
    be.download(sampled_buf.as_ref(), &mut token_bytes).unwrap();
    assert_eq!(u32::from_le_bytes(token_bytes), 0);

    be.upload(ids_buf.as_ref(), bytemuck::cast_slice(&[6i32]))
        .unwrap();
    be.upload(positions_buf.as_ref(), bytemuck::cast_slice(&[7i32]))
        .unwrap();
    uniform_values[7] = 0.99;
    be.upload(uniform_buf.as_ref(), bytemuck::cast_slice(&uniform_values))
        .unwrap();
    // Forget the recording run's dispatches: the second execute must replay the tape, so the
    // dynamic attention kernel has to come back through `encode_tape`.
    be.observe_dispatches(true);
    be.execute(plan.as_ref(), &bindings).unwrap();
    for &k in attn_kernels {
        be.assert_kernel_replayed(k);
    }
    be.observe_dispatches(false);

    let second_tape = {
        let replay = be.replay.lock().unwrap();
        let tape = replay
            .as_ref()
            .expect("second execute must retain the tape");
        (tape.fp, tape.entries.len())
    };
    assert_eq!(
        second_tape, first_tape,
        "second execute rebuilt the replay tape"
    );
    be.download(gathered_buf.as_ref(), &mut gathered_bytes)
        .unwrap();
    assert_eq!(bytemuck::cast_slice::<u8, f32>(&gathered_bytes)[0], 6.0);
    be.download(sampled_buf.as_ref(), &mut token_bytes).unwrap();
    assert_eq!(u32::from_le_bytes(token_bytes), 3);
    be.download(greedy_buf.as_ref(), &mut token_bytes).unwrap();
    assert_eq!(u32::from_le_bytes(token_bytes), 0);

    let mut chain_bindings = Bindings::new();
    chain_bindings.bind(rope_x, rope_x_buf.as_ref());
    chain_bindings.bind(rope_weight, rope_weight_buf.as_ref());
    chain_bindings.bind(norm_weight, norm_weight_buf.as_ref());
    chain_bindings.bind(positions, positions_buf.as_ref());
    chain_bindings.bind(q, q_buf.as_ref());
    chain_bindings.bind(k_cache, k_buf.as_ref());
    chain_bindings.bind(v_cache, v_buf.as_ref());
    chain_bindings.bind(ids, ids_buf.as_ref());
    chain_bindings.bind(table, table_buf.as_ref());
    chain_bindings.bind(gathered, gathered_buf.as_ref());
    chain_bindings.bind(logits, logits_buf.as_ref());
    chain_bindings.bind(uniform, uniform_buf.as_ref());
    chain_bindings.bind(sampled, ids_buf.as_ref());
    chain_bindings.bind(greedy, greedy_buf.as_ref());

    uniform_values[0] = 0.01;
    uniform_values[1] = 0.99;
    uniform_values[2] = 0.01;
    be.upload(uniform_buf.as_ref(), bytemuck::cast_slice(&uniform_values))
        .unwrap();
    be.upload(ids_buf.as_ref(), bytemuck::cast_slice(&[6i32]))
        .unwrap();
    be.upload(positions_buf.as_ref(), bytemuck::cast_slice(&[0i32]))
        .unwrap();

    let chain_plan = be.compile(&g).unwrap();
    let ids = be
        .execute_chain(chain_plan.as_ref(), &chain_bindings, 3)
        .unwrap()
        .expect("Metal replay must support device-side token chains");
    assert_eq!(ids, vec![0, 3, 0]);

    be.download(gathered_buf.as_ref(), &mut gathered_bytes)
        .unwrap();
    assert_eq!(
        bytemuck::cast_slice::<u8, f32>(&gathered_bytes)[0],
        3.0,
        "the third replay must gather the second replay's sampled ID",
    );
    be.download(positions_buf.as_ref(), &mut token_bytes)
        .unwrap();
    assert_eq!(i32::from_le_bytes(token_bytes), 2);

    let (unsupported, ids) = unreplayable_decode_graph();
    let [
        bad_rope_x,
        bad_positions,
        bad_ids,
        bad_table,
        bad_gathered,
        bad_logits,
        bad_uniform,
        bad_sampled,
    ] = ids;
    be.upload(ids_buf.as_ref(), bytemuck::cast_slice(&[6i32]))
        .unwrap();
    let mut bad_bindings = Bindings::new();
    bad_bindings.bind(bad_rope_x, rope_x_buf.as_ref());
    bad_bindings.bind(bad_positions, positions_buf.as_ref());
    bad_bindings.bind(bad_ids, ids_buf.as_ref());
    bad_bindings.bind(bad_table, table_buf.as_ref());
    bad_bindings.bind(bad_gathered, gathered_buf.as_ref());
    bad_bindings.bind(bad_logits, logits_buf.as_ref());
    bad_bindings.bind(bad_uniform, uniform_buf.as_ref());
    bad_bindings.bind(bad_sampled, ids_buf.as_ref());
    let bad_plan = be.compile(&unsupported).unwrap();
    assert!(
        be.execute_chain(bad_plan.as_ref(), &bad_bindings, 3)
            .unwrap()
            .is_none(),
        "a graph without a replayable decode shape cannot chain",
    );
    be.download(ids_buf.as_ref(), &mut token_bytes).unwrap();
    assert_eq!(
        i32::from_le_bytes(token_bytes),
        6,
        "declining a chain must not execute any graph side effects",
    );
}

/// [`replayable_decode_graph`] with K and V writes before its attention, over 8-row caches: a
/// decode position outside them is refused by the recording run, the replay and the chain, and
/// nothing is written.
#[test]
#[ignore = "requires a Metal GPU"]
fn a_replay_past_the_kv_cache_is_refused() {
    const HD: usize = 256;
    const ROWS: usize = 8;
    const TEST: &str = "a_replay_past_the_kv_cache_is_refused";
    let be = MetalBackend::new().expect("Metal backend");
    let kernel = dyn_attnvec_kern(DType::F16, HD);
    if let Err(why) = be.kernel_fits(kernel, attnvec_threads(HD)) {
        infr_testkit::not_exercised(TEST, &why);
        return;
    }
    let (mut g, t) = replayable_decode_graph(HD);
    let at = g
        .ops
        .iter()
        .position(|op| matches!(op, Op::Attention { .. }))
        .expect("an attention");
    for cache in [t.v_cache, t.k_cache] {
        g.ops.insert(
            at,
            Op::WriteKv {
                src: t.q,
                cache,
                rows: 1,
                row_stride: HD as u32,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            },
        );
    }

    let alloc = |bytes: &[u8]| -> Box<dyn Buffer> {
        let buf = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(buf.as_ref(), bytes).unwrap();
        buf
    };
    let floats = |n: usize, v: f32| alloc(bytemuck::cast_slice(&vec![v; n]));
    let halves = |n: usize| alloc(&vec![0u8; n * 2]);
    let rope_x = floats(HD, 0.0);
    let rope_weight = floats(HD, 1.0);
    let norm_weight = floats(HD, 1.0);
    let positions = alloc(bytemuck::cast_slice(&[0i32]));
    let q = floats(HD, 1.0);
    let k_cache = halves(ROWS * HD);
    let v_cache = halves(ROWS * HD);
    let ids = alloc(bytemuck::cast_slice(&[1i32]));
    let table = halves(8 * HD);
    let gathered = floats(HD, 0.0);
    let logits = floats(128, 0.0);
    let uniform = floats(64, 0.0);
    let greedy = alloc(&[0u8; 4]);
    let mut bindings = Bindings::new();
    for (id, buf) in [
        (t.rope_x, &rope_x),
        (t.rope_weight, &rope_weight),
        (t.norm_weight, &norm_weight),
        (t.positions, &positions),
        (t.q, &q),
        (t.k_cache, &k_cache),
        (t.v_cache, &v_cache),
        (t.ids, &ids),
        (t.table, &table),
        (t.gathered, &gathered),
        (t.logits, &logits),
        (t.uniform, &uniform),
        // The chain feeds each step the id the one before it sampled.
        (t.sampled, &ids),
        (t.greedy, &greedy),
    ] {
        bindings.bind(id, buf.as_ref());
    }
    let set = |p: i32| {
        be.upload(positions.as_ref(), bytemuck::cast_slice(&[p]))
            .unwrap();
    };
    let caches = || {
        [&k_cache, &v_cache].map(|buf| {
            let mut bytes = vec![0u8; ROWS * HD * 2];
            be.download(buf.as_ref(), &mut bytes).unwrap();
            bytes
        })
    };
    let refused = |run: Result<()>, why: &str| {
        let before = caches();
        let e = run.expect_err("the decode ran").to_string();
        assert!(e.contains(why), "{e}");
        assert!(caches() == before, "a refused decode wrote the cache");
    };
    const PAST: &str = "-row KV cache";
    const NEGATIVE: &str = "is negative";

    assert_eq!(be.replay_blocker(&g, &bindings), None);
    // A rope op reading a second positions tensor keeps the graph off the tape.
    let (mut two, _) = replayable_decode_graph(HD);
    let other = two.input(TensorDesc::new(vec![1], DType::I32));
    let mut rope = two.ops[0].clone();
    let Op::QkNormRope {
        positions: from, ..
    } = &mut rope
    else {
        panic!("the decode graph starts with its rope");
    };
    *from = other;
    two.push(rope);
    bindings.bind(other, positions.as_ref());
    assert!(!replay_shape(&two, &bindings, be.metal()));
    // The recording run.
    let plan = be.compile(&g).unwrap();
    for (p, why) in [(ROWS as i32, PAST), (-1, NEGATIVE)] {
        set(p);
        refused(be.execute(plan.as_ref(), &bindings), why);
        refused(be.execute_chain(plan.as_ref(), &bindings, 1).map(drop), why);
    }
    assert!(be.replay.lock().unwrap().is_none(), "nothing was recorded");

    set(0);
    be.execute(plan.as_ref(), &bindings)
        .expect("within the cache");
    assert!(be.replay.lock().unwrap().is_some(), "a tape was recorded");
    // The replay.
    for (p, why) in [(ROWS as i32, PAST), (-1, NEGATIVE)] {
        set(p);
        refused(be.execute(plan.as_ref(), &bindings), why);
        refused(be.execute_chain(plan.as_ref(), &bindings, 1).map(drop), why);
    }
    // A chain that starts inside the cache and would end past it.
    set(ROWS as i32 - 2);
    refused(
        be.execute_chain(plan.as_ref(), &bindings, 3).map(drop),
        PAST,
    );
    be.execute_chain(plan.as_ref(), &bindings, 2)
        .expect("a chain to the last row")
        .expect("the plan chains");
}

/// `compile` accepts `Op::MoeRoute` with `router_b` and `dst_scores`.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_route_with_router_b_compiles() {
    let be = MetalBackend::new().expect("Metal backend");
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, 4], DType::F32));
    let w = g.weight(TensorDesc::new(vec![4, 4], DType::F32));
    let b = g.weight(TensorDesc::new(vec![4], DType::F32));
    let dst_ids = g.output(TensorDesc::new(vec![1, 2], DType::F32));
    let dst_scores = g.output(TensorDesc::new(vec![1, 4], DType::F32));
    g.push(Op::MoeRoute {
        router_x: x,
        router: w,
        exp_probs_b: None,
        router_b: Some(b),
        dst_ids,
        dst_scores: Some(dst_scores),
        ne: 4,
        n_expert: 4,
        n_used: 2,
        gating: infr_core::graph::MoeGating::Softmax,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    });
    be.compile(&g)
        .expect("Metal compiles MoeRoute with router_b");
}

#[test]
fn mrv_registry_covers_quant_and_float_formats() {
    for (base, expect_kern, expect_rpg) in [
        ("linear_q4k", "linear_q4k_mrv", 2usize),
        ("linear_q6k", "linear_q6k_mrv", 2),
        ("linear_q8_0", "linear_q8_0_mrv", 4),
        ("linear_q4_0", "linear_q4_0_mrv", 4),
        ("linear_q4_1", "linear_q4_1_mrv", 4),
        ("linear_q5_0", "linear_q5_0_mrv", 4),
        ("linear_q5_1", "linear_q5_1_mrv", 4),
        ("linear_iq4nl", "linear_iq4nl_mrv", 4),
        ("linear_q5k", "linear_q5k_mrv", 1),
        ("linear_q3k", "linear_q3k_mrv", 1),
        ("linear_q2k", "linear_q2k_mrv", 1),
        ("linear_iq4xs", "linear_iq4xs_mrv", 1),
        ("linear_mxfp4", "linear_mxfp4_mrv", 1),
        ("linear_nvfp4", "linear_nvfp4_mrv", 1),
    ] {
        assert_eq!(
            quant_mrv_kern(base),
            Some((expect_kern, expect_rpg)),
            "quant_mrv_kern({base})"
        );
    }
    assert_eq!(float_mrv_kern(DType::F16), Some("linear_f16_mrv"));
    assert_eq!(float_mrv_kern(DType::Bf16), Some("linear_bf16_mrv"));
    assert_eq!(float_mrv_kern(DType::F32), Some("linear_f32_mrv"));
    assert_eq!(float_mrv_kern(DType::Q4K), None);
}

#[test]
fn half_cast_gemms_bind_row_scale_in_msl() {
    let linear = include_str!("../../shaders/linear.metal");
    let moe = include_str!("../../shaders/moe.metal");
    assert!(contains_tokens(linear, "kernel void row_scale_f16"));
    assert!(contains_tokens(linear, "kernel void cast_f32_f16_srow"));
    assert!(contains_tokens(
        linear,
        "device const float* srow [[buffer(5)]]"
    ));
    assert!(contains_tokens(
        moe,
        "device const float* srow [[buffer(8)]]"
    ));
    assert!(contains_tokens(
        moe,
        "device const float* srow [[buffer(5)]]"
    ));
    assert!(contains_tokens(moe, "dst[gid] = s * srow[gid / p.out_f];"));
}

struct ReplayProbeBufs {
    graph: Graph,
    tensors: DecodeTensors,
    bufs: Vec<(TensorId, Box<dyn Buffer>)>,
}

fn alloc_replay_probe_bufs(be: &MetalBackend, hd: usize) -> ReplayProbeBufs {
    let (graph, tensors) = replayable_decode_graph(hd);
    let zeros_f32 = vec![0u8; hd * 4];
    let zeros_f16_cache = vec![0u8; 8 * hd * 2];
    let table_values: Vec<u16> = (0..8)
        .flat_map(|row| std::iter::repeat_n(half::f16::from_f32(row as f32).to_bits(), hd))
        .collect();
    let mut uniform_values = [0.0f32; 64];
    uniform_values[0] = 0.01;
    let logits_values: Vec<f32> = (0..128).map(|i| -(i as f32) * 0.1).collect();
    let entries: Vec<(TensorId, Vec<u8>)> = vec![
        (tensors.rope_x, zeros_f32.clone()),
        (
            tensors.rope_weight,
            bytemuck::cast_slice(&vec![1.0f32; hd]).to_vec(),
        ),
        (
            tensors.norm_weight,
            bytemuck::cast_slice(&vec![1.0f32; hd]).to_vec(),
        ),
        (tensors.positions, bytemuck::cast_slice(&[0i32]).to_vec()),
        (tensors.q, zeros_f32),
        (tensors.k_cache, zeros_f16_cache.clone()),
        (tensors.v_cache, zeros_f16_cache),
        (tensors.ids, bytemuck::cast_slice(&[1i32]).to_vec()),
        (tensors.table, bytemuck::cast_slice(&table_values).to_vec()),
        (tensors.gathered, vec![0u8; hd * 4]),
        (
            tensors.logits,
            bytemuck::cast_slice(&logits_values).to_vec(),
        ),
        (
            tensors.uniform,
            bytemuck::cast_slice(&uniform_values).to_vec(),
        ),
        (tensors.greedy, vec![0u8; 4]),
    ];
    let bufs = entries
        .into_iter()
        .map(|(id, bytes)| {
            let buf = be
                .alloc(bytes.len().max(4), BufferUsage::Activations)
                .unwrap();
            be.upload(buf.as_ref(), &bytes).unwrap();
            (id, buf)
        })
        .collect();
    ReplayProbeBufs {
        graph,
        tensors,
        bufs,
    }
}

fn bind_replay_probe<'a>(probe: &'a ReplayProbeBufs) -> (Bindings<'a>, &'a dyn Buffer) {
    let mut bindings = Bindings::new();
    for (id, buf) in &probe.bufs {
        bindings.bind(*id, buf.as_ref());
    }
    let ids_buf = probe
        .bufs
        .iter()
        .find(|(id, _)| *id == probe.tensors.ids)
        .expect("ids bound")
        .1
        .as_ref();
    bindings.bind(probe.tensors.sampled, ids_buf);
    let pos_buf = probe
        .bufs
        .iter()
        .find(|(id, _)| *id == probe.tensors.positions)
        .expect("positions bound")
        .1
        .as_ref();
    (bindings, pos_buf)
}

#[test]
#[ignore = "requires a Metal GPU"]
fn flush_replay_logs_metal_notice_once_and_counts_forwards() {
    use infr_core::config::{Config, MetalDeviceTime};
    use infr_core::prof::{UntimedReplayKind, untimed_replay_notice, untimed_replays_for};

    const HD: usize = 256;
    const TEST: &str = "flush_replay_logs_metal_notice_once_and_counts_forwards";

    let mut cfg = Config::default();
    cfg.prof.ops = true;
    cfg.prof.metal_device_time = MetalDeviceTime::Flush;
    let be = MetalBackend::new_with(Arc::new(cfg)).expect("Metal backend");
    let kernel = dyn_attnvec_kern(DType::F16, HD);
    if let Err(why) = be.kernel_fits(kernel, attnvec_threads(HD)) {
        infr_testkit::not_exercised(TEST, &why);
        return;
    }

    let probe = alloc_replay_probe_bufs(&be, HD);
    let (bindings, pos_buf) = bind_replay_probe(&probe);
    assert_eq!(be.replay_blocker(&probe.graph, &bindings), None);

    let plan = be.compile(&probe.graph).unwrap();
    let count = || untimed_replays_for(UntimedReplayKind::Metal);
    let before = count();

    // Step 0 records the tape while walking every op (attributed, not counted as untimed).
    be.execute(plan.as_ref(), &bindings).unwrap();
    assert!(be.replay.lock().unwrap().is_some());
    assert_eq!(count(), before);

    // Step 1 replays the tape: counts 1 and logs the Metal notice once.
    let ((), warns1) = infr_testkit::log_capture::capture_warns(|| {
        be.execute(plan.as_ref(), &bindings).unwrap();
    });
    assert_eq!(count(), before + 1);
    assert_eq!(
        warns1,
        vec![untimed_replay_notice(UntimedReplayKind::Metal)]
    );

    // Step 2 replays again: counts 1 more and logs nothing.
    let ((), warns2) = infr_testkit::log_capture::capture_warns(|| {
        be.execute(plan.as_ref(), &bindings).unwrap();
    });
    assert_eq!(count(), before + 2);
    assert!(warns2.is_empty(), "notice must log once per process");

    // Recompiling clears the tape; a 3-step chain records step 0 and replays 2 remaining steps.
    let chain_plan = be.compile(&probe.graph).unwrap();
    be.upload(pos_buf, bytemuck::cast_slice(&[0i32])).unwrap();
    be.execute_chain(chain_plan.as_ref(), &bindings, 3)
        .unwrap()
        .expect("chain runs");
    assert_eq!(count(), before + 4);

    // A second 3-step chain with the tape already recorded replays all 3 steps.
    be.upload(pos_buf, bytemuck::cast_slice(&[0i32])).unwrap();
    be.execute_chain(chain_plan.as_ref(), &bindings, 3)
        .unwrap()
        .expect("chain runs");
    assert_eq!(count(), before + 7);

    // Suppressed replays (warmup) neither count nor log.
    {
        let _sup = be.suppress_profiling();
        be.upload(pos_buf, bytemuck::cast_slice(&[0i32])).unwrap();
        be.execute(chain_plan.as_ref(), &bindings).unwrap();
    }
    assert_eq!(count(), before + 7);

    // INFR_SEAM_REPLAY=0 disables Metal's tape directly on the backend, so repeated executes of
    // one compiled plan walk every op and never trigger untimed replays.
    let mut cfg_off = Config::default();
    cfg_off.prof.ops = true;
    cfg_off.prof.metal_device_time = MetalDeviceTime::Flush;
    cfg_off.kernels.vulkan.replay = false;
    let be_off = MetalBackend::new_with(Arc::new(cfg_off)).expect("Metal backend");
    let probe_off = alloc_replay_probe_bufs(&be_off, HD);
    let (bindings_off, _) = bind_replay_probe(&probe_off);
    assert!(
        be_off
            .replay_blocker(&probe_off.graph, &bindings_off)
            .is_some_and(|why| why.contains("INFR_SEAM_REPLAY=0"))
    );
    let plan_off = be_off.compile(&probe_off.graph).unwrap();
    be_off.execute(plan_off.as_ref(), &bindings_off).unwrap();
    be_off.execute(plan_off.as_ref(), &bindings_off).unwrap();
    assert!(be_off.replay.lock().unwrap().is_none());
    assert_eq!(count(), before + 7);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn counters_mode_gives_row_scale_and_the_following_cmm_their_own_device_rows() {
    use infr_core::config::{Config, MetalDeviceTime};

    const TEST: &str = "counters_mode_gives_row_scale_and_the_following_cmm_their_own_device_rows";
    // Q4_K block: 256 values in 144 bytes. All-zero blocks are valid (scale 0.0) and enough to
    // route m=72 (above the m <= 64 split-K band) through `row_scale_f16` + `linear_q4k_cmm`; the
    // values are not under test.
    const Q4K_BLOCK_BYTES: usize = 144;
    let (m, in_f, out_f) = (72usize, 256usize, 128usize);

    let mut cfg = Config::default();
    cfg.prof.ops = true;
    cfg.prof.metal_device_time = MetalDeviceTime::Counters;
    let be = MetalBackend::new_with(Arc::new(cfg)).expect("Metal backend");
    if be.active_counter_set().is_none() {
        infr_testkit::not_exercised(TEST, "no stage-boundary timestamp counters on this device");
        return;
    }

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q4K));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let w_bytes = vec![0u8; out_f * in_f / 256 * Q4K_BLOCK_BYTES];
    let x_buf = be.alloc(m * in_f * 4, BufferUsage::Activations).unwrap();
    let w_buf = be.alloc(w_bytes.len(), BufferUsage::Activations).unwrap();
    let dst_buf = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
    be.upload(
        x_buf.as_ref(),
        bytemuck::cast_slice(&vec![1.0f32; m * in_f]),
    )
    .unwrap();
    be.upload(w_buf.as_ref(), &w_bytes).unwrap();
    let mut bindings = Bindings::new();
    bindings.bind(x, x_buf.as_ref());
    bindings.bind(w, w_buf.as_ref());
    bindings.bind(dst, dst_buf.as_ref());
    let plan = be.compile(&g).unwrap();

    be.observe_dispatches(true);
    be.execute(plan.as_ref(), &bindings).unwrap();
    be.execute(plan.as_ref(), &bindings).unwrap();
    let names = be.dispatched_kernel_names();
    for k in ["row_scale_f16", "linear_q4k_cmm"] {
        assert!(
            names.contains(&k),
            "expected `{k}` to dispatch; saw {names:?}"
        );
    }

    let pr = be.prof.lock().unwrap();
    let (scale_calls, _) = pr
        .device_row("row_scale_f16")
        .expect("a device row for row_scale_f16");
    let (cmm_calls, cmm_time) = pr
        .device_row("linear_q4k_cmm")
        .expect("a device row of its own for the GEMM after row_scale_f16");
    assert_eq!(scale_calls, 2, "one row_scale_f16 dispatch per forward");
    assert_eq!(cmm_calls, 2, "one linear_q4k_cmm dispatch per forward");
    assert!(cmm_time > std::time::Duration::ZERO);
    assert_eq!(pr.device_row("Linear"), None, "counters rows name kernels");
}

#[test]
fn direct_bind_f32_input_accepts_f32_inputs_that_fit() {
    assert!(direct_bind_f32_input(DType::F32, 0, 1));
    assert!(direct_bind_f32_input(
        DType::F32,
        128 * 262_144,
        128 * 262_144 * 4
    ));
    assert!(direct_bind_f32_input(DType::F32, 4, 32));
    assert!(!direct_bind_f32_input(DType::F32, 4, 12));
    assert!(!direct_bind_f32_input(DType::F32, usize::MAX, usize::MAX));
    assert!(!direct_bind_f32_input(DType::F16, 4, 16));
    assert!(!direct_bind_f32_input(DType::I32, 4, 16));
}

#[test]
#[ignore = "requires a Metal GPU"]
fn f32_graph_input_is_direct_bound_without_host_copy() {
    let be = MetalBackend::new().expect("Metal backend");
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![4], DType::F32));
    let dst = g.output(TensorDesc::new(vec![4], DType::F32));
    g.push(Op::Scale {
        x,
        dst,
        n: 4,
        s: 2.0,
    });

    let init = [1.5f32, -2.0, 3.25, 4.0];
    let x_buf = be.alloc(16, BufferUsage::Activations).unwrap();
    be.upload(x_buf.as_ref(), bytemuck::cast_slice(&init))
        .unwrap();
    let dst_buf = be.alloc(16, BufferUsage::Activations).unwrap();
    let mut bindings = Bindings::new();
    bindings.bind(x, x_buf.as_ref());
    bindings.bind(dst, dst_buf.as_ref());

    // Provision a non-recording Resident the same way `run_graph` does and verify `x` is
    // direct-bound to `x_buf` with `Loc::Device` and an empty host mirror `r.vals`.
    let n = g.tensors.len();
    let mut r = Resident {
        vals: vec![Vec::new(); n],
        dev: vec![None; n],
        loc: vec![Loc::Host; n],
        pooled: Vec::new(),
        cb: None,
        enc: None,
        tape: None,
        posbuf: None,
        fused: std::collections::HashMap::new(),
        csb: Vec::new(),
        counters: CounterLog::default(),
        dynpos: None,
        srow_cache: None,
    };
    for (id, decl, p) in infr_core::exec::provisions(&g) {
        let i = id.0 as usize;
        if p == Provision::Load {
            let buf = metal_buf(bindings.get(id).expect("bound input"));
            assert!(direct_bind_f32_input(
                decl.desc.dtype,
                decl.desc.numel(),
                buf.raw.length() as usize,
            ));
            r.dev[i] = Some(Arc::new(buf.raw.clone()));
            r.loc[i] = Loc::Device;
        }
    }
    let xi = x.0 as usize;
    let bound_ptr = metal_buf(x_buf.as_ref()).raw.contents();
    assert_eq!(r.loc[xi], Loc::Device);
    assert!(
        r.vals[xi].is_empty(),
        "direct-bound f32 input must not populate r.vals"
    );
    assert_eq!(
        be.ensure_device(&mut r, x).unwrap().contents(),
        bound_ptr,
        "ensure_device must return the bound MTLBuffer directly"
    );

    // Host fallback path: `ensure_host` loads `r.vals[xi]` from the direct-bound buffer, and
    // mutating `r.vals[xi]` (`Loc::Host`) still writes back to `x_buf` in `write_back`.
    be.ensure_host(&mut r, &g, x).unwrap();
    assert_eq!(r.loc[xi], Loc::Host);
    assert_eq!(r.vals[xi], init);
    let mutated = [9.0f32, -8.0, 7.0, 6.0];
    r.vals[xi] = mutated.to_vec();
    be.write_back(&g, &bindings, &mut r).unwrap();
    let mut got_x = [0f32; 4];
    be.download(x_buf.as_ref(), bytemuck::cast_slice_mut(&mut got_x))
        .unwrap();
    assert_eq!(got_x, mutated);
}

#[test]
fn direct_bind_f32_output_refuses_aliased_or_undersized_buffers() {
    assert!(direct_bind_f32_output(
        DType::F32,
        128 * 262_144,
        128 * 262_144 * 4,
        false
    ));
    assert!(!direct_bind_f32_output(
        DType::F32,
        128 * 262_144,
        128 * 262_144 * 4,
        true
    ));
    assert!(!direct_bind_f32_output(DType::F32, 4, 12, false));
    assert!(!direct_bind_f32_output(DType::F16, 4, 16, false));
}

#[test]
#[ignore = "requires a Metal GPU"]
fn f32_graph_output_is_direct_bound_without_alloc_or_copy() {
    let be = MetalBackend::new().expect("Metal backend");
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![4], DType::F32));
    let dst = g.output(TensorDesc::new(vec![4], DType::F32));
    g.push(Op::Scale {
        x,
        dst,
        n: 4,
        s: 2.5,
    });

    let init = [1.0f32, -2.0, 3.0, 4.0];
    let x_buf = be.alloc(16, BufferUsage::Activations).unwrap();
    be.upload(x_buf.as_ref(), bytemuck::cast_slice(&init))
        .unwrap();
    let dst_buf = be.alloc(16, BufferUsage::Activations).unwrap();
    let mut bindings = Bindings::new();
    bindings.bind(x, x_buf.as_ref());
    bindings.bind(dst, dst_buf.as_ref());

    // Execute the full graph: `x` and `dst` are both direct-bound, so `dev_dst` never allocates
    // or populates `dev_pool`, and `write_back` does not need a host copy.
    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &bindings).unwrap();
    assert!(
        be.dev_pool.lock().unwrap().entries.is_empty(),
        "direct-bound f32 output must not allocate a pooled destination buffer"
    );
    let mut got = [0f32; 4];
    be.download(dst_buf.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    assert_eq!(got, [2.5, -5.0, 7.5, 10.0]);

    // Verify directly that `dev_dst` returns the pre-bound output buffer without allocation and
    // `write_back` leaves the host mirror untouched.
    let n = g.tensors.len();
    let mut r = Resident {
        vals: vec![Vec::new(); n],
        dev: vec![None; n],
        loc: vec![Loc::Host; n],
        pooled: Vec::new(),
        cb: None,
        enc: None,
        tape: None,
        posbuf: None,
        fused: std::collections::HashMap::new(),
        csb: Vec::new(),
        counters: CounterLog::default(),
        dynpos: None,
        srow_cache: None,
    };
    let di = dst.0 as usize;
    let bound_raw = metal_buf(dst_buf.as_ref()).raw.clone();
    let bound_ptr = bound_raw.contents();
    r.dev[di] = Some(Arc::new(bound_raw));
    let returned = be.dev_dst(&mut r, dst, 4).unwrap();
    assert_eq!(returned.contents(), bound_ptr);
    assert!(r.pooled.is_empty());
    r.loc[di] = Loc::Device;
    be.write_back(&g, &bindings, &mut r).unwrap();
    assert!(
        r.vals[di].is_empty(),
        "write_back must skip downloading a direct-bound device output"
    );

    // Aliasing case: binding `dst` to `x_buf` must NOT direct-bind `dst`, so it allocates a
    // separate destination buffer and writes back cleanly.
    let mut aliased = Bindings::new();
    aliased.bind(x, x_buf.as_ref());
    aliased.bind(dst, x_buf.as_ref());
    be.execute(plan.as_ref(), &aliased).unwrap();
    assert_eq!(
        be.dev_pool.lock().unwrap().entries.len(),
        1,
        "aliased output must use a pooled destination buffer instead of racing with input"
    );
    be.download(x_buf.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    assert_eq!(got, [2.5, -5.0, 7.5, 10.0]);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn repeated_forwards_reuse_internal_dev_dst_buffers() {
    let be = MetalBackend::new().expect("Metal backend");
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![16], DType::F32));
    let mid = g.internal(TensorDesc::new(vec![16], DType::F32));
    let dst = g.output(TensorDesc::new(vec![16], DType::F32));
    g.push(Op::Scale {
        x,
        dst: mid,
        n: 16,
        s: 2.0,
    });
    g.push(Op::Scale {
        x: mid,
        dst,
        n: 16,
        s: 3.0,
    });

    let x_buf = be.alloc(16 * 4, BufferUsage::Activations).unwrap();
    let dst_buf = be.alloc(16 * 4, BufferUsage::Activations).unwrap();
    let mut bindings = Bindings::new();
    bindings.bind(x, x_buf.as_ref());
    bindings.bind(dst, dst_buf.as_ref());
    let plan = be.compile(&g).unwrap();

    // Forward 1: allocates one internal buffer for `mid` and returns it to `dev_pool`.
    let in1: Vec<f32> = (0..16).map(|i| i as f32 + 1.0).collect();
    be.upload(x_buf.as_ref(), bytemuck::cast_slice(&in1))
        .unwrap();
    be.execute(plan.as_ref(), &bindings).unwrap();
    let first_buf = {
        let pool = be.dev_pool.lock().unwrap();
        assert_eq!(
            pool.entries.len(),
            1,
            "only the internal tensor should be pooled"
        );
        Arc::clone(&pool.entries[0].1)
    };
    let mut got = vec![0f32; 16];
    be.download(dst_buf.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    assert_eq!(got, in1.iter().map(|v| v * 6.0).collect::<Vec<_>>());

    // Forward 2: checks out and returns the exact same `Arc<MtlBuffer>` without reallocating.
    let in2: Vec<f32> = (0..16).map(|i| -(i as f32) - 0.5).collect();
    be.upload(x_buf.as_ref(), bytemuck::cast_slice(&in2))
        .unwrap();
    be.execute(plan.as_ref(), &bindings).unwrap();
    let second_buf = {
        let pool = be.dev_pool.lock().unwrap();
        assert_eq!(
            pool.entries.len(),
            1,
            "pool must not grow across identical forwards"
        );
        Arc::clone(&pool.entries[0].1)
    };
    assert!(
        Arc::ptr_eq(&first_buf, &second_buf),
        "repeated forwards must reuse the same pooled Arc<MtlBuffer>"
    );
    assert_eq!(first_buf.contents(), second_buf.contents());
    be.download(dst_buf.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    assert_eq!(got, in2.iter().map(|v| v * 6.0).collect::<Vec<_>>());
}

#[test]
#[ignore = "requires a Metal GPU"]
fn growing_internal_dev_dst_evicts_stale_pooled_buffers() {
    let be = MetalBackend::new().expect("Metal backend");
    let max_retained = policy::POOL_IDLE_FORWARDS_MAX as usize + 1;
    let total_steps = max_retained + 2;
    let first_n = 2048usize;
    // Strictly growing sizes above `POOL_SMALL_REQUEST_MAX_BYTES` so no step can reuse a smaller
    // prior buffer (mirrors MLA `TopkMask` growing with `kv_len` across prefill chunks).
    for step in 0..total_steps {
        let n = first_n + step * 2048;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let mid = g.internal(TensorDesc::new(vec![n], DType::F32));
        let dst = g.output(TensorDesc::new(vec![n], DType::F32));
        g.push(Op::Scale {
            x,
            dst: mid,
            n: n as u32,
            s: 2.0,
        });
        g.push(Op::Scale {
            x: mid,
            dst,
            n: n as u32,
            s: 3.0,
        });

        let x_buf = be.alloc(n * 4, BufferUsage::Activations).unwrap();
        let dst_buf = be.alloc(n * 4, BufferUsage::Activations).unwrap();
        let mut bindings = Bindings::new();
        bindings.bind(x, x_buf.as_ref());
        bindings.bind(dst, dst_buf.as_ref());
        let plan = be.compile(&g).unwrap();
        be.execute(plan.as_ref(), &bindings).unwrap();

        let pool = be.dev_pool.lock().unwrap();
        assert!(
            pool.entries.len() <= max_retained,
            "dev_pool must stay bounded to POOL_IDLE_FORWARDS_MAX + 1 ({max_retained}) entries, \
             got {} at step {step}",
            pool.entries.len()
        );
    }
    let pool = be.dev_pool.lock().unwrap();
    assert_eq!(pool.entries.len(), max_retained);
    assert!(
        !pool
            .entries
            .iter()
            .any(|(_, b)| b.length() as usize == first_n * 4),
        "oldest stale buffer must be evicted once idle past POOL_IDLE_FORWARDS_MAX forwards"
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn interleaved_direct_bound_graph_preserves_pooled_internal_buffers() {
    let be = MetalBackend::new().expect("Metal backend");
    // Graph A has a pooled internal tensor (like DiffusionGemma's denoise graph with Softmax).
    let mut ga = Graph::new();
    let xa = ga.input(TensorDesc::new(vec![16], DType::F32));
    let mid = ga.internal(TensorDesc::new(vec![16], DType::F32));
    let dsta = ga.output(TensorDesc::new(vec![16], DType::F32));
    ga.push(Op::Scale {
        x: xa,
        dst: mid,
        n: 16,
        s: 2.0,
    });
    ga.push(Op::Scale {
        x: mid,
        dst: dsta,
        n: 16,
        s: 3.0,
    });

    // Graph B has only direct-bound inputs/outputs and zero internals (like a single-op
    // EbSample graph).
    let mut gb = Graph::new();
    let xb = gb.input(TensorDesc::new(vec![16], DType::F32));
    let dstb = gb.output(TensorDesc::new(vec![16], DType::F32));
    gb.push(Op::Scale {
        x: xb,
        dst: dstb,
        n: 16,
        s: 0.5,
    });

    let x_buf = be.alloc(16 * 4, BufferUsage::Activations).unwrap();
    let dst_buf = be.alloc(16 * 4, BufferUsage::Activations).unwrap();
    let mut binds_a = Bindings::new();
    binds_a.bind(xa, x_buf.as_ref());
    binds_a.bind(dsta, dst_buf.as_ref());
    let mut binds_b = Bindings::new();
    binds_b.bind(xb, x_buf.as_ref());
    binds_b.bind(dstb, dst_buf.as_ref());

    let plan_a = be.compile(&ga).unwrap();
    let plan_b = be.compile(&gb).unwrap();

    // Forward 1 (Graph A): allocates and pools `mid`.
    be.execute(plan_a.as_ref(), &binds_a).unwrap();
    let first_buf = {
        let pool = be.dev_pool.lock().unwrap();
        assert_eq!(pool.entries.len(), 1);
        Arc::clone(&pool.entries[0].1)
    };

    // Forward 2 (Graph B): uses no pooled internals, must NOT evict Graph A's buffer.
    be.execute(plan_b.as_ref(), &binds_b).unwrap();
    assert_eq!(
        be.dev_pool.lock().unwrap().entries.len(),
        1,
        "interleaved direct-bound graph must not evict Graph A's pooled buffer"
    );

    // Forward 3 (Graph A): reuses the exact same `Arc<MtlBuffer>` from Forward 1.
    be.execute(plan_a.as_ref(), &binds_a).unwrap();
    let second_buf = {
        let pool = be.dev_pool.lock().unwrap();
        assert_eq!(pool.entries.len(), 1);
        Arc::clone(&pool.entries[0].1)
    };
    assert!(
        Arc::ptr_eq(&first_buf, &second_buf),
        "Graph A's second forward must reuse the same pooled Arc<MtlBuffer> across Graph B"
    );
    assert_eq!(first_buf.contents(), second_buf.contents());
}

/// `dg_eb_sample` writes the optional row `max` and `Z` statistics (`dst_max`/`dst_z`): the
/// `infr_core::sampling::eb_sample_row_stats` definition `m = max_v logits[v] * temp_inv` and
/// `Z = sum_v exp(z - m)`, to a compiled graph that declares them.
#[test]
#[ignore = "requires a Metal GPU"]
fn eb_sample_writes_the_row_max_and_z_statistics() {
    let be = MetalBackend::new().expect("Metal backend");
    let mut g = Graph::new();
    let f32d = |n| TensorDesc::new(vec![n], DType::F32);
    let x = g.input(f32d(4));
    let draws = g.input(f32d(2));
    let [argmax, entropy, sampled, max, z] = [(); 5].map(|()| g.output(f32d(1)));
    g.push(Op::EbSample {
        x,
        draws,
        dst_argmax: argmax,
        dst_entropy: entropy,
        dst_sampled: sampled,
        dst_max: Some(max),
        dst_z: Some(z),
        rows: 1,
        n: 4,
    });
    let logits = [0.0f32, 1.0, 2.0, 3.0];
    let temp_inv = 1.0f32;
    let alloc = |data: &[f32]| {
        let buf = be
            .alloc(data.len() * 4, BufferUsage::Activations)
            .expect("alloc");
        be.upload(buf.as_ref(), bytemuck::cast_slice(data))
            .expect("upload");
        buf
    };
    let xb = alloc(&logits);
    let db = alloc(&[0.5, temp_inv]);
    let outs = [argmax, entropy, sampled, max, z].map(|id| (id, alloc(&[0.0])));
    let mut binds = Bindings::new();
    binds.bind(x, xb.as_ref());
    binds.bind(draws, db.as_ref());
    for (id, buf) in &outs {
        binds.bind(*id, buf.as_ref());
    }
    let plan = be.compile(&g).expect("compile");
    be.execute(plan.as_ref(), &binds).expect("execute");
    be.sync().expect("sync");
    let read = |buf: &dyn Buffer| -> f32 {
        let mut w = [0f32; 1];
        be.download(buf, bytemuck::cast_slice_mut(&mut w))
            .expect("download");
        w[0]
    };
    let mut scratch = vec![0f32; logits.len()];
    let (_, want_max, want_z) =
        infr_core::sampling::eb_sample_row_stats(&logits, temp_inv, &mut scratch);
    let got_max = read(outs[3].1.as_ref());
    assert_eq!(got_max, 3.0, "row max is the largest scaled logit");
    assert_eq!(
        got_max.to_bits(),
        want_max.to_bits(),
        "row max against eb_sample_row_stats"
    );
    let got_z = read(outs[4].1.as_ref());
    let rel = (got_z - want_z).abs() / want_z.abs().max(1.0);
    assert!(
        rel <= 1e-4,
        "row Z {got_z}, want {want_z} (rel {rel}) against eb_sample_row_stats"
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn rmsnorm_srow_and_gatedactfused_srow_match_unfused_bits_across_simdgroups() {
    let be = MetalBackend::new().expect("Metal backend");
    let (rows, dim) = (12usize, 320usize);
    let n = rows * dim;

    let run_one =
        |pso_name: &'static str, bufs: &[&MtlBuffer], params: &[u8], threads: usize, tg: usize| {
            let pso = be.pipelines.get(pso_name).expect(pso_name);
            let mut r = Resident {
                vals: Vec::new(),
                dev: Vec::new(),
                loc: Vec::new(),
                pooled: Vec::new(),
                cb: None,
                enc: None,
                tape: None,
                posbuf: None,
                fused: std::collections::HashMap::new(),
                csb: Vec::new(),
                counters: CounterLog::default(),
                dynpos: None,
                srow_cache: None,
            };
            be.encode_tg_w(&mut r, &pso, bufs, u32::MAX, params, threads, tg);
            be.flush(&mut r).expect("flush");
        };
    let read_f32 = |buf: &MtlBuffer, len: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        // SAFETY: `buf` is a shared-storage buffer of at least `len` f32s and GPU work flushed.
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents() as *const f32, out.as_mut_ptr(), len);
        }
        out
    };

    // Rows 0: normal, 1..=8: loud element in simdgroup sg at lane 13, 9: +Inf, 10: -Inf, 11: NaN.
    let mut rms_x = vec![0.5f32; n];
    for r in 0..rows {
        rms_x[r * dim] = 1.0;
        rms_x[r * dim + 1] = -1.0;
    }
    let mut rms_w = vec![1.0f32; dim];
    let mut gu = vec![0.0f32; rows * 2 * dim];
    for r in 0..rows {
        for i in 0..dim {
            gu[r * 2 * dim + i] = 0.25 + ((r * 7 + i) % 11) as f32 * 0.05;
            gu[r * 2 * dim + dim + i] = 1.0;
        }
    }
    for sg in 0..8usize {
        let col = sg * 32 + 13;
        let row = 1 + sg;
        gu[row * 2 * dim + dim + col] = 2_000_000.0;
        // `rms_w[13] = 100_000.0` triggers loud output on rmsnorm rows 1..=8 through lane 13 of
        // simdgroup 0 (32-lane kernel); `gu` puts a loud element in each of the 8 simdgroups.
        rms_x[row * dim + col] = 2.0;
    }
    rms_w[13] = 100_000.0; // triggers loud rmsnorm output in row 1..=8 via lane 13 of sg 0
    rms_x[13] = 0.0; // keep row 0 normal (got_s[0] == 1.0)
    rms_x[9 * dim + 5] = f32::INFINITY;
    rms_x[10 * dim + 5] = f32::NEG_INFINITY;
    rms_x[11 * dim + 5] = f32::NAN;
    gu[9 * 2 * dim + dim + 5] = f32::INFINITY;
    gu[10 * 2 * dim + dim + 5] = f32::NEG_INFINITY;
    gu[11 * 2 * dim + dim + 5] = f32::NAN;

    let mut rms_p = (rows as u32).to_ne_bytes().to_vec();
    rms_p.extend_from_slice(&(dim as u32).to_ne_bytes());
    rms_p.extend_from_slice(&1e-5f32.to_ne_bytes());
    let mut rs_p = (rows as u32).to_ne_bytes().to_vec();
    rs_p.extend_from_slice(&(dim as u32).to_ne_bytes());

    let bx = be.f32_buf(&rms_x).unwrap();
    let bw = be.f32_buf(&rms_w).unwrap();
    let bd_ref = be.zeros_buf(n).unwrap();
    let bd_fus = be.zeros_buf(n).unwrap();
    let sr_ref = be.zeros_buf(rows).unwrap();
    let sr_fus = be.zeros_buf(rows).unwrap();
    run_one("rmsnorm_f32", &[&bx, &bw, &bd_ref], &rms_p, rows * 32, 32);
    run_one("row_scale_f16", &[&bd_ref, &sr_ref], &rs_p, rows * 32, 32);
    run_one(
        "rmsnorm_srow_f32",
        &[&bx, &bw, &bd_fus, &sr_fus],
        &rms_p,
        rows * 32,
        32,
    );
    let got_d = read_f32(&bd_fus, n);
    let want_d = read_f32(&bd_ref, n);
    for (i, (g, w)) in got_d.iter().zip(want_d.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "rmsnorm_srow dst mismatch at {i}");
    }
    let got_s = read_f32(&sr_fus, rows);
    let want_s = read_f32(&sr_ref, rows);
    for r in 0..rows {
        assert_eq!(
            got_s[r].to_bits(),
            want_s[r].to_bits(),
            "rmsnorm_srow srow mismatch at row {r}"
        );
    }
    assert_eq!(got_s[0], 1.0);
    for (r, &s) in got_s.iter().enumerate().skip(1).take(8) {
        assert!(s > 1.0, "expected loud rmsnorm srow on row {r}");
    }
    for (r, &s) in got_s.iter().enumerate().skip(9).take(3) {
        assert_eq!(s, 1.0, "non-finite rmsnorm row {r} stays unscaled");
    }

    // `gatedactfused_srow_f32` (8 simdgroups / 256 threads per row), all act codes 0..=4 + clamp.
    use infr_core::graph::{Activation, SwigluClamp};
    let bgu = be.f32_buf(&gu).unwrap();
    let (gd_ref, gd_fus) = (be.zeros_buf(n).unwrap(), be.zeros_buf(n).unwrap());
    let (gs_ref, gs_fus) = (be.zeros_buf(rows).unwrap(), be.zeros_buf(rows).unwrap());
    let cases = [
        (Activation::Silu, None),
        (Activation::Gelu, None),
        (Activation::Sigmoid, None),
        (Activation::ReluSquared, None),
        (Activation::GeluErf, None),
        (Activation::Silu, Some(SwigluClamp::PostAct(7.0))),
    ];
    for (act, clamp) in cases {
        let act_code = policy::gated_act_code(act);
        let (clamp_mode, clamp_limit) = policy::gated_clamp_params(clamp);
        let (p0, p1) = policy::gated_act_extra_params(act);
        let mut gp = Vec::with_capacity(32);
        for w in [
            rows as u32,
            dim as u32,
            act_code,
            0,
            clamp_mode,
            clamp_limit.to_bits(),
            p0.to_bits(),
            p1.to_bits(),
        ] {
            gp.extend_from_slice(&w.to_ne_bytes());
        }
        run_one("gatedactfused_f32", &[&bgu, &gd_ref], &gp, n, 0);
        run_one("row_scale_f16", &[&gd_ref, &gs_ref], &rs_p, rows * 32, 32);
        run_one(
            "gatedactfused_srow_f32",
            &[&bgu, &gd_fus, &gs_fus],
            &gp,
            rows * 256,
            256,
        );
        let (got_gd, want_gd) = (read_f32(&gd_fus, n), read_f32(&gd_ref, n));
        for (i, (g, w)) in got_gd.iter().zip(want_gd.iter()).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "act={act:?} dst mismatch at {i}");
        }
        let (got_gs, want_gs) = (read_f32(&gs_fus, rows), read_f32(&gs_ref, rows));
        for (r, (g, w)) in got_gs.iter().zip(want_gs.iter()).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "act={act:?} srow mismatch at {r}");
        }
        assert_eq!(got_gs[0], 1.0, "act={act:?}");
        if clamp.is_none() {
            for (r, &s) in got_gs.iter().enumerate().skip(1).take(8) {
                assert!(s > 1.0, "act={act:?} loud row {r} (sg {})", r - 1);
            }
        }
        for (r, &s) in got_gs.iter().enumerate().skip(9).take(3) {
            assert_eq!(s, 1.0, "act={act:?} non-finite row {r} unscaled");
        }
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn srow_cache_reuses_fused_scales_and_invalidates_on_write() {
    let be = MetalBackend::new().expect("Metal backend");
    const Q4K_BLOCK_BYTES: usize = 144;
    let make_q4k = |out_f: usize, in_f: usize| -> Vec<u8> {
        let nblocks = out_f * (in_f / 256);
        let mut bytes = vec![0u8; nblocks * Q4K_BLOCK_BYTES];
        let d_bits = half::f16::from_f32(1.0).to_bits().to_le_bytes();
        for b in 0..nblocks {
            let blk = &mut bytes[b * Q4K_BLOCK_BYTES..(b + 1) * Q4K_BLOCK_BYTES];
            blk[0] = d_bits[0];
            blk[1] = d_bits[1];
            blk[4..16].fill(1); // small non-zero 6-bit scales, dmin = 0
            blk[16..144].fill(0x11); // nibble value 1 everywhere
        }
        bytes
    };
    let matmul_ref = |x: &[f32], w_f32: &[f32], m: usize, k: usize, n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for o in 0..n {
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += x[r * k + i] * w_f32[o * k + i];
                }
                out[r * n + o] = acc;
            }
        }
        out
    };
    let check_close = |got: &[f32], want: &[f32], label: &str| {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(g.is_finite(), "{label}[{i}] is non-finite: {g}");
            let tol = 2.5e-3 * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "{label}[{i}] got {g}, want {w} (diff {}, tol {tol})",
                (g - w).abs()
            );
        }
    };

    let td = |s: &[usize], dt| TensorDesc::new(s.to_vec(), dt);
    let lin = |g: &mut Graph, x, weight, dst, m, in_f, out_f| {
        g.push(Op::Linear {
            x,
            weight,
            dst,
            m: m as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
    };
    let rms = |g: &mut Graph, x, weight, dst, r, d| {
        g.push(Op::RmsNorm {
            x,
            weight,
            dst,
            rows: r as u32,
            dim: d as u32,
            eps: 1e-5,
        });
    };
    let gaf = |g: &mut Graph, gu, dst, r, nff| {
        g.push(Op::GatedActFused {
            gu,
            dst,
            rows: r as u32,
            nff: nff as u32,
            act: infr_core::graph::Activation::Silu,
            swiglu_clamp: None,
        });
    };

    // Graph 1: RmsNorm -> Linear1 -> Linear2 (same input) -> GatedActFused -> Linear3.
    // All row scales come from the fused producers and cache; `row_scale_f16` must not run.
    let (rows, dim, nff, out_f) = (40usize, 256usize, 512usize, 64usize);
    let mut g = Graph::new();
    let x_in = g.input(td(&[rows, dim], DType::F32));
    let w_norm = g.weight(td(&[dim], DType::F32));
    let norm_out = g.internal(td(&[rows, dim], DType::F32));
    let w1 = g.weight(td(&[out_f, dim], DType::Q4K));
    let w2 = g.weight(td(&[out_f, dim], DType::Q4K));
    let y1 = g.output(td(&[rows, out_f], DType::F32));
    let y2 = g.output(td(&[rows, out_f], DType::F32));
    let gu_in = g.input(td(&[rows, 2 * nff], DType::F32));
    let act_out = g.internal(td(&[rows, nff], DType::F32));
    let w3 = g.weight(td(&[out_f, nff], DType::Q4K));
    let y3 = g.output(td(&[rows, out_f], DType::F32));
    rms(&mut g, x_in, w_norm, norm_out, rows, dim);
    lin(&mut g, norm_out, w1, y1, rows, dim, out_f);
    lin(&mut g, norm_out, w2, y2, rows, dim, out_f);
    gaf(&mut g, gu_in, act_out, rows, nff);
    lin(&mut g, act_out, w3, y3, rows, nff, out_f);

    let mut x_host = vec![0.5f32; rows * dim];
    for r in 0..rows {
        x_host[r * dim + (r % dim)] = 1.5;
    }
    let mut wn_host = vec![1.0f32; dim];
    wn_host[7] = 100_000.0; // forces loud rows through rmsnorm_srow_f32
    let mut gu_host = vec![0.25f32; rows * 2 * nff];
    for r in 0..8usize {
        gu_host[r * 2 * nff + nff + r * 32 + 13] = 1_000_000.0; // loud across all 8 simdgroups
    }
    let w12_bytes = make_q4k(out_f, dim);
    let w3_bytes = make_q4k(out_f, nff);
    let alloc_f32 = |data: &[f32]| {
        let b = be.alloc(data.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(data)).unwrap();
        b
    };
    let alloc_bytes = |data: &[u8]| {
        let b = be.alloc(data.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), data).unwrap();
        b
    };
    let (xb, wnb, gub) = (alloc_f32(&x_host), alloc_f32(&wn_host), alloc_f32(&gu_host));
    let (w1b, w2b, w3b) = (
        alloc_bytes(&w12_bytes),
        alloc_bytes(&w12_bytes),
        alloc_bytes(&w3_bytes),
    );
    let (y1b, y2b, y3b) = (
        alloc_f32(&vec![0.0; rows * out_f]),
        alloc_f32(&vec![0.0; rows * out_f]),
        alloc_f32(&vec![0.0; rows * out_f]),
    );
    let mut binds = Bindings::new();
    binds.bind(x_in, xb.as_ref());
    binds.bind(w_norm, wnb.as_ref());
    binds.bind(w1, w1b.as_ref());
    binds.bind(w2, w2b.as_ref());
    binds.bind(gu_in, gub.as_ref());
    binds.bind(w3, w3b.as_ref());
    binds.bind(y1, y1b.as_ref());
    binds.bind(y2, y2b.as_ref());
    binds.bind(y3, y3b.as_ref());

    be.observe_dispatches(true);
    be.execute(be.compile(&g).unwrap().as_ref(), &binds)
        .unwrap();
    be.sync().unwrap();
    let names = be.dispatched_kernel_names();
    assert!(names.contains(&"rmsnorm_srow_f32"), "saw {names:?}");
    assert!(names.contains(&"gatedactfused_srow_f32"), "saw {names:?}");
    assert!(
        !names.contains(&"row_scale_f16"),
        "expected no row_scale_f16 dispatch, saw {names:?}"
    );

    let mut norm_ref = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x_host[r * dim..(r + 1) * dim];
        let ss: f32 = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let s = 1.0 / (ss + 1e-5).sqrt();
        for i in 0..dim {
            norm_ref[r * dim + i] = row[i] * s * wn_host[i];
        }
    }
    let mut act_ref = vec![0.0f32; rows * nff];
    for r in 0..rows {
        for i in 0..nff {
            let gv = gu_host[r * 2 * nff + i];
            let uv = gu_host[r * 2 * nff + nff + i];
            act_ref[r * nff + i] = (gv / (1.0 + (-gv).exp())) * uv;
        }
    }
    let w12_f32 = dequant_block(DType::Q4K, &w12_bytes).unwrap();
    let w3_f32 = dequant_block(DType::Q4K, &w3_bytes).unwrap();
    let want12 = matmul_ref(&norm_ref, &w12_f32, rows, dim, out_f);
    let want3 = matmul_ref(&act_ref, &w3_f32, rows, nff, out_f);
    let (mut got1, mut got2, mut got3) = (
        vec![0.0f32; rows * out_f],
        vec![0.0f32; rows * out_f],
        vec![0.0f32; rows * out_f],
    );
    be.download(y1b.as_ref(), bytemuck::cast_slice_mut(&mut got1))
        .unwrap();
    be.download(y2b.as_ref(), bytemuck::cast_slice_mut(&mut got2))
        .unwrap();
    be.download(y3b.as_ref(), bytemuck::cast_slice_mut(&mut got3))
        .unwrap();
    check_close(&got1, &want12, "y1");
    check_close(&got2, &want12, "y2");
    check_close(&got3, &want3, "y3");

    // Graph 1b: non-cmm consumers (12-row smm and float weights) must stay on plain kernels.
    let mut gs = Graph::new();
    let (sx_in, sw_n) = (
        gs.input(td(&[12, dim], DType::F32)),
        gs.weight(td(&[dim], DType::F32)),
    );
    let (sn, sy) = (
        gs.internal(td(&[12, dim], DType::F32)),
        gs.output(td(&[12, out_f], DType::F32)),
    );
    let sw_q = gs.weight(td(&[out_f, dim], DType::Q4K));
    rms(&mut gs, sx_in, sw_n, sn, 12, dim);
    lin(&mut gs, sn, sw_q, sy, 12, dim, out_f);
    let mut sb = Bindings::new();
    sb.bind(sx_in, xb.as_ref());
    sb.bind(sw_n, wnb.as_ref());
    sb.bind(sw_q, w1b.as_ref());
    sb.bind(sy, y1b.as_ref());
    be.observe_dispatches(true);
    be.execute(be.compile(&gs).unwrap().as_ref(), &sb).unwrap();
    be.sync().unwrap();
    let snames = be.dispatched_kernel_names();
    assert!(
        snames.contains(&"rmsnorm_f32")
            && !snames.contains(&"rmsnorm_srow_f32")
            && snames.contains(&"linear_q4k_smm_rt2"),
        "12-row smm saw {snames:?}"
    );
    let mut gf = Graph::new();
    let (fx_in, fw_n) = (
        gf.input(td(&[rows, dim], DType::F32)),
        gf.weight(td(&[dim], DType::F32)),
    );
    let (fn_out, fy1) = (
        gf.internal(td(&[rows, dim], DType::F32)),
        gf.output(td(&[rows, out_f], DType::F32)),
    );
    let (fw1, fw2) = (
        gf.weight(td(&[out_f, dim], DType::F16)),
        gf.weight(td(&[out_f, nff], DType::F16)),
    );
    let (fgu, fa_out, fy2) = (
        gf.input(td(&[rows, 2 * nff], DType::F32)),
        gf.internal(td(&[rows, nff], DType::F32)),
        gf.output(td(&[rows, out_f], DType::F32)),
    );
    rms(&mut gf, fx_in, fw_n, fn_out, rows, dim);
    lin(&mut gf, fn_out, fw1, fy1, rows, dim, out_f);
    gaf(&mut gf, fgu, fa_out, rows, nff);
    lin(&mut gf, fa_out, fw2, fy2, rows, nff, out_f);
    let (fw1b, fw2b) = (
        alloc_bytes(&vec![0u8; out_f * dim * 2]),
        alloc_bytes(&vec![0u8; out_f * nff * 2]),
    );
    let mut fb = Bindings::new();
    fb.bind(fx_in, xb.as_ref());
    fb.bind(fw_n, wnb.as_ref());
    fb.bind(fw1, fw1b.as_ref());
    fb.bind(fy1, y1b.as_ref());
    fb.bind(fgu, gub.as_ref());
    fb.bind(fw2, fw2b.as_ref());
    fb.bind(fy2, y2b.as_ref());
    be.observe_dispatches(true);
    be.execute(be.compile(&gf).unwrap().as_ref(), &fb).unwrap();
    be.sync().unwrap();
    let fnames = be.dispatched_kernel_names();
    assert!(
        fnames.contains(&"rmsnorm_f32")
            && fnames.contains(&"gatedactfused_f32")
            && !fnames.contains(&"rmsnorm_srow_f32")
            && !fnames.contains(&"gatedactfused_srow_f32"),
        "f16 linear saw {fnames:?}"
    );

    // Graph 2: Linear(x) caches srow=1.0, then Op::Copy writes loud values into on-device x
    // (no dev_dst or host upload), testing encode_tg_off's src-write invalidation directly.
    let mut g2 = Graph::new();
    let (gx, loud) = (
        g2.input(td(&[rows, dim], DType::F32)),
        g2.internal(td(&[rows, dim], DType::F32)),
    );
    let gw = g2.weight(td(&[out_f, dim], DType::Q4K));
    let (g_first, g_second) = (
        g2.output(td(&[rows, out_f], DType::F32)),
        g2.output(td(&[rows, out_f], DType::F32)),
    );
    g2.push(Op::Scale {
        x: gx,
        dst: loud,
        n: (rows * dim) as u32,
        s: 100_000.0,
    });
    lin(&mut g2, gx, gw, g_first, rows, dim, out_f);
    g2.push(Op::Copy {
        src: loud,
        src_off: 0,
        dst: gx,
        dst_off: 0,
        n: (rows * dim) as u32,
    });
    lin(&mut g2, gx, gw, g_second, rows, dim, out_f);
    let x2_host = vec![1.0f32; rows * dim];
    let (gx_b, gw_b) = (alloc_f32(&x2_host), alloc_bytes(&w12_bytes));
    let (gf_b, gs_b) = (
        alloc_f32(&vec![0.0; rows * out_f]),
        alloc_f32(&vec![0.0; rows * out_f]),
    );
    let mut b2 = Bindings::new();
    b2.bind(gx, gx_b.as_ref());
    b2.bind(gw, gw_b.as_ref());
    b2.bind(g_first, gf_b.as_ref());
    b2.bind(g_second, gs_b.as_ref());
    be.execute(be.compile(&g2).unwrap().as_ref(), &b2).unwrap();
    be.sync().unwrap();
    let x2_scaled: Vec<f32> = x2_host.iter().map(|v| v * 100_000.0).collect();
    let want_second = matmul_ref(&x2_scaled, &w12_f32, rows, dim, out_f);
    let mut got_second = vec![0.0f32; rows * out_f];
    be.download(gs_b.as_ref(), bytemuck::cast_slice_mut(&mut got_second))
        .unwrap();
    check_close(&got_second, &want_second, "g_second");

    // Graph 3: Linear(x_loud) caches srow>1.0, then linear_hmm(y_dev=1.0, out_f=80) overwrites
    // tag 27 with 1.0 (y_dev pre-seeded on device), testing encode_tg_off's srow-write guard.
    let hmm_out = 80usize;
    let mut g3 = Graph::new();
    let (hx, hy_in, hy_dev) = (
        g3.input(td(&[rows, dim], DType::F32)),
        g3.input(td(&[rows, dim], DType::F32)),
        g3.internal(td(&[rows, dim], DType::F32)),
    );
    let (hw_cmm, hw_hmm) = (
        g3.weight(td(&[out_f, dim], DType::Q4K)),
        g3.weight(td(&[hmm_out, dim], DType::Q4K)),
    );
    let (h_first, h_mid, h_second) = (
        g3.output(td(&[rows, out_f], DType::F32)),
        g3.output(td(&[rows, hmm_out], DType::F32)),
        g3.output(td(&[rows, out_f], DType::F32)),
    );
    g3.push(Op::Scale {
        x: hy_in,
        dst: hy_dev,
        n: (rows * dim) as u32,
        s: 1.0,
    });
    lin(&mut g3, hx, hw_cmm, h_first, rows, dim, out_f);
    lin(&mut g3, hy_dev, hw_hmm, h_mid, rows, dim, hmm_out);
    lin(&mut g3, hx, hw_cmm, h_second, rows, dim, out_f);
    let (hx_b, hy_b) = (alloc_f32(&x2_scaled), alloc_f32(&x2_host));
    let (hw_hmm_b, hm_b) = (
        alloc_bytes(&make_q4k(hmm_out, dim)),
        alloc_f32(&vec![0.0; rows * hmm_out]),
    );
    let mut b3 = Bindings::new();
    b3.bind(hx, hx_b.as_ref());
    b3.bind(hy_in, hy_b.as_ref());
    b3.bind(hw_cmm, gw_b.as_ref());
    b3.bind(hw_hmm, hw_hmm_b.as_ref());
    b3.bind(h_first, gf_b.as_ref());
    b3.bind(h_mid, hm_b.as_ref());
    b3.bind(h_second, gs_b.as_ref());
    be.observe_dispatches(true);
    be.execute(be.compile(&g3).unwrap().as_ref(), &b3).unwrap();
    be.sync().unwrap();
    assert!(
        be.dispatched_kernel_names().contains(&"linear_q4k_hmm"),
        "expected linear_q4k_hmm in {:?}",
        be.dispatched_kernel_names()
    );
    let mut got_h = vec![0.0f32; rows * out_f];
    be.download(gs_b.as_ref(), bytemuck::cast_slice_mut(&mut got_h))
        .unwrap();
    check_close(&got_h, &want_second, "h_second");
}
