//! Host constants held to the shader sources they mirror.

use super::*;

/// The grid `quant_q8`/`quant_q8_gather` are dispatched at is sized by
/// [`QUANT_Q8_BLOCKS_PER_WG`]; the shader indexes its blocks by its own copy of the number.
#[test]
fn quant_q8_blocks_per_wg_matches_shader() {
    let src = include_str!("../../../shaders/quant_q8.comp");
    let want = format!("#define QUANT_Q8_BLOCKS_PER_WG {QUANT_Q8_BLOCKS_PER_WG}u");
    assert!(src.contains(&want), "quant_q8.comp lacks `{want}`");
}

#[test]
fn rope_wg_matches_shader() {
    let src = include_str!("../../../shaders/rope.comp");
    let want = format!("layout(local_size_x = {ROPE_WG}, local_size_y = 1, local_size_z = 1)");
    assert!(src.contains(&want), "rope.comp lacks `{want}`");
}

#[test]
fn attention_wg_matches_shader() {
    let src = include_str!("../../../shaders/attn.comp");
    let want = format!("layout(local_size_x = {ATTENTION_WG}, local_size_y = 1, local_size_z = 1)");
    assert!(src.contains(&want), "attn.comp lacks `{want}`");
}

#[test]
fn splitk_reduce_wg_matches_shader() {
    let src = include_str!("../../../shaders/splitk_reduce.comp");
    let want =
        format!("layout(local_size_x = {SPLITK_REDUCE_WG}, local_size_y = 1, local_size_z = 1)");
    assert!(src.contains(&want), "splitk_reduce.comp lacks `{want}`");
}

#[test]
fn moe_ep_band_remap_wg_matches_shader() {
    let src = include_str!("../../../shaders/moe_ep_band_remap.comp");
    let want = format!(
        "layout(local_size_x = {MOE_EP_BAND_REMAP_WG}, local_size_y = 1, local_size_z = 1)"
    );
    assert!(src.contains(&want), "moe_ep_band_remap.comp lacks `{want}`");
}

#[test]
fn quant_q8_lo_div_matches_shader() {
    let src = include_str!("../../../shaders/quant_lo.glsl");
    let want = format!("#define QUANT_Q8_LO_DIV {QUANT_Q8_LO_DIV:.1}");
    assert!(src.contains(&want), "quant_lo.glsl lacks `{want}`");
}

#[test]
fn quant_q8_hi_ratio_matches_shader() {
    let src = include_str!("../../../shaders/quant_q8.comp");
    let want = format!("#define QUANT_Q8_HI_RATIO {QUANT_Q8_HI_RATIO:.1}");
    assert!(src.contains(&want), "quant_q8.comp lacks `{want}`");
}

/// Each entry with a limit of its own on what its shader takes refuses a dispatch past it, under
/// its own name, before anything is dispatched.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn entries_refuse_a_dispatch_past_a_shared_array() {
    let be = be_with(|_| {});
    let buf = || be.alloc(1 << 16, BufferUsage::KvCache).unwrap();
    let (a, b) = (buf(), buf());
    let (a, b) = (a.as_ref(), b.as_ref());
    let addr = a.device_addr().unwrap();
    let rec = be.recorder().unwrap();
    // One past each limit.
    let kd = DN_MAX_KD + 1;
    let top_k = SAMPLE_KMAX + 1;
    let hd = ATTN_KV_MAX_HD + 1;
    let split_hd = ATTN_SPLIT_MAX_HD + 1;
    let chunk = ATTN_PARTIAL_MAX_CHUNK + 1;
    let n_chunks = ATTN_MAX_CHUNKS + 1;
    let mrows_chunk = ATTN_MROWS_CHUNK + 1;
    // A rows-batched head is whole vec4s.
    let mrows_hd = ATTN_MROWS_MAX_HD + 4;
    let tpo_log2 = F32_MO_MAX_TPO_LOG2 + 1;
    let flash_hd = ATTN_FLASH_MAX_HD + 1;
    let key_len = MLA_MAX_KEY_LEN + 1;
    let lora_rank = MLA_MAX_KV_LORA_RANK + 1;
    let qk_hd = QK_NORM_ROPE_MAX_HD + 1;
    // A block is a power of two.
    let block = infr_core::graph::HADAMARD_MAX_BLOCK as usize * 2;
    let past = |kernel: &str, what: &str, value: usize| format!("{kernel}: {what}={value} is past");
    let entries: Vec<Refusal> = vec![
        (
            "deltanet",
            past("deltanet", "kd", kd),
            Box::new(|| rec.deltanet(a, a, a, a, a, a, a, b, b, 1, 1, 1, kd, 32, 1e-5, false)),
        ),
        (
            "deltanet_strided",
            past("deltanet_strided", "kd", kd),
            Box::new(|| {
                rec.deltanet_strided(a, a, a, a, a, a, a, b, b, 1, 1, 1, kd, 32, 1e-5, 1, false)
            }),
        ),
        (
            "deltanet_chunked",
            past("deltanet_chunked", "kd", kd),
            Box::new(|| {
                rec.deltanet_chunked(a, a, a, a, a, a, a, b, b, 1, 1, 1, kd, 32, 1e-5, 0, false)
            }),
        ),
        (
            "deltanet_chunked_split",
            past("deltanet_chunked_split", "kd", kd),
            Box::new(|| {
                rec.deltanet_chunked_split(
                    a, a, a, a, a, a, a, b, b, b, b, b, b, b, b, 1, 1, 1, kd, 32, 1e-5, 0, false,
                )
            }),
        ),
        (
            "deltanet_seq_split",
            format!("deltanet_seq_split: kd={kd}"),
            Box::new(|| {
                rec.deltanet_seq_split(
                    a, a, a, a, a, a, a, b, b, b, b, b, b, 1, 1, 1, kd, 32, 1e-5, 0, false,
                )
            }),
        ),
        (
            "sample_topk",
            past("sample_topk", "top_k", top_k),
            Box::new(|| rec.sample_topk(a, b, a, b, 64, top_k, 1.0, 1.0, 0.0)),
        ),
        (
            "sample_topk_chain",
            past("sample_topk_chain", "top_k", top_k),
            Box::new(|| rec.sample_topk_chain(a, b, a, a, b, 64, top_k, 1.0, 1.0, 0.0)),
        ),
        (
            "attn_kv",
            past("attn_kv", "hd", hd),
            Box::new(|| rec.attn_kv(a, a, a, b, 1, 1, 1, 1, hd, 0, 0, 0.0, false, false, 0)),
        ),
        (
            "attn_kv_sinks",
            past("attn_kv_sinks", "hd", hd),
            Box::new(|| rec.attn_kv_sinks(a, a, a, a, b, 1, 1, 1, 1, hd, 0, 0, 0.0, 0)),
        ),
        (
            "attn_kv_bias",
            past("attn_kv_bias", "hd", hd),
            Box::new(|| rec.attn_kv_bias(a, a, a, a, b, 1, 1, 1, 1, hd, 0, 0, 0.0, 0)),
        ),
        (
            "attn_kv_sinks_bias",
            past("attn_kv_sinks_bias", "hd", hd),
            Box::new(|| rec.attn_kv_sinks_bias(a, a, a, a, a, b, 1, 1, 1, 1, hd, 0, 0, 0.0, 0)),
        ),
        (
            "attn_kv_comp",
            past("attn_kv_comp", "hd", hd),
            Box::new(|| {
                rec.attn_kv_comp(
                    a, a, a, None, a, None, b, 1, 1, 1, 1, hd, 0, 0, 0.0, 0, 1, 1,
                )
            }),
        ),
        (
            "attn_kv_at",
            past("attn_kv_at", "hd", hd),
            Box::new(|| {
                rec.attn_kv_at(
                    a, a, a, addr, addr, b, 1, 1, 1, 1, hd, 0, 0, 0.0, false, false, 0,
                )
            }),
        ),
        (
            "attn_kv_dyn",
            past("attn_kv_dyn", "hd", hd),
            Box::new(|| rec.attn_kv_dyn(a, a, a, a, b, 1, 1, 1, hd, 0.0, 0, false, 0)),
        ),
        (
            "attn_kv_dyn_at",
            past("attn_kv_dyn_at", "hd", hd),
            Box::new(|| {
                rec.attn_kv_dyn_at(a, a, a, addr, addr, a, b, 1, 1, 1, hd, 0.0, 0, false, 0)
            }),
        ),
        (
            "attn_kv_split",
            past("attn_kv_split", "hd", split_hd),
            Box::new(|| {
                rec.attn_kv_split(
                    a, a, a, b, b, b, b, 1, 0, 1, 1, 1, split_hd, 64, 1, 0.0, 0, None, false,
                    false, 0, false,
                )
            }),
        ),
        (
            "attn_kv_split_dyn",
            past("attn_kv_split_dyn", "chunk", chunk),
            Box::new(|| rec.attn_kv_split_dyn(a, a, a, b, b, b, b, a, 1, 1, 64, chunk, 1, 0.0, 0)),
        ),
        (
            "attn_kv_split_dynac",
            past("attn_kv_split_dynac", "n_chunks", n_chunks),
            Box::new(|| {
                // SAFETY: the call is refused before anything is recorded.
                unsafe {
                    rec.attn_kv_split_dynac(
                        a, a, a, b, b, b, b, a, a, 1, 1, 1, 64, 64, n_chunks, 0.0, 0, false, 0,
                    )
                }
            }),
        ),
        (
            "attn_kv_split_ktile_at",
            past("attn_kv_split_ktile_at", "n_chunks", n_chunks),
            Box::new(|| {
                rec.attn_kv_split_ktile_at(
                    a, a, a, addr, addr, b, b, b, b, 0, 1, 1, 1, 128, 64, n_chunks, 0.0, 0,
                )
            }),
        ),
        (
            "attn_kv_split_dsplit_at",
            past("attn_kv_split_dsplit_at", "n_chunks", n_chunks),
            Box::new(|| {
                rec.attn_kv_split_dsplit_at(
                    a, a, a, addr, addr, b, b, b, b, 0, 1, 1, 1, 128, 64, n_chunks, 0.0, 1, 64,
                )
            }),
        ),
        (
            "attn_kv_split batched",
            past("attn_partial_mrows", "chunk", mrows_chunk),
            Box::new(|| {
                rec.attn_kv_split(
                    a,
                    a,
                    a,
                    b,
                    b,
                    b,
                    b,
                    2,
                    0,
                    2,
                    1,
                    1,
                    64,
                    mrows_chunk,
                    1,
                    0.0,
                    0,
                    None,
                    false,
                    false,
                    0,
                    true,
                )
            }),
        ),
        (
            "attn_kv_split batched",
            past("attn_partial_mrows", "hd", mrows_hd),
            Box::new(|| {
                rec.attn_kv_split(
                    a, a, a, b, b, b, b, 2, 0, 2, 1, 1, mrows_hd, 64, 1, 0.0, 0, None, false,
                    false, 0, true,
                )
            }),
        ),
        (
            "linear_f32_mo_at",
            past("linear_f32_mo_at", "tpo_log2", tpo_log2),
            Box::new(|| rec.linear_f32_mo_at(addr, a, b, 32, 64, tpo_log2 as u32)),
        ),
        (
            "attention_prefill_flash",
            past("attention_prefill_flash", "hd", flash_hd),
            Box::new(|| {
                let stage = FlashStage::Off;
                rec.attention_prefill_flash(
                    a, a, a, b, b, b, b, 64, 64, 1, 1, flash_hd, 0, stage, None, 0.0,
                )
            }),
        ),
        (
            "attention_prefill_flash_reg",
            format!("attention_prefill_flash_reg: hd={flash_hd}"),
            Box::new(|| {
                rec.attention_prefill_flash_reg(
                    a, a, a, b, b, b, b, 64, 64, 1, 1, flash_hd, 0, None,
                )
            }),
        ),
        (
            "mla",
            past("mla", "key_len", key_len),
            Box::new(|| {
                let lora = MLA_MAX_KV_LORA_RANK as u32;
                let rope = key_len as u32 - lora;
                rec.mla(
                    a,
                    a,
                    a,
                    a,
                    b,
                    1,
                    1,
                    1,
                    1,
                    lora,
                    0,
                    rope,
                    1,
                    1.0,
                    0,
                    0,
                    0,
                    1e4,
                    Some(a),
                    1,
                    0,
                    None,
                    None,
                    None,
                )
            }),
        ),
        (
            "mla",
            past("mla", "kv_lora_rank", lora_rank),
            Box::new(|| {
                let lora = lora_rank as u32;
                rec.mla(
                    a,
                    a,
                    a,
                    a,
                    b,
                    1,
                    1,
                    1,
                    1,
                    lora,
                    0,
                    0,
                    1,
                    1.0,
                    0,
                    0,
                    0,
                    1e4,
                    Some(a),
                    1,
                    0,
                    None,
                    None,
                    None,
                )
            }),
        ),
        (
            "qk_norm_rope",
            past("qk_norm_rope", "hd", qk_hd),
            Box::new(|| {
                rec.qk_norm_rope(a, a, b, 1, 1, qk_hd, 0, 1e4, a, 0, 0, 1e-5, None, 0, 0, 0)
            }),
        ),
        (
            "qk_norm_rope_at",
            past("qk_norm_rope_at", "hd", qk_hd),
            Box::new(|| {
                rec.qk_norm_rope_at(
                    a, a, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 0, 1e-5, None, 0, 0, 0,
                )
            }),
        ),
        (
            "qk_norm_rope_interleaved",
            past("qk_norm_rope_interleaved", "hd", qk_hd),
            Box::new(|| {
                rec.qk_norm_rope_interleaved(a, a, b, 1, 1, qk_hd, 0, 1e4, a, 0, 0, 1e-5, 1)
            }),
        ),
        (
            "qk_norm_rope_interleaved_at",
            past("qk_norm_rope_interleaved_at", "hd", qk_hd),
            Box::new(|| {
                rec.qk_norm_rope_interleaved_at(
                    a, a, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 0, 1e-5, 1,
                )
            }),
        ),
        (
            "qk_norm_rope_dyn",
            past("qk_norm_rope_dyn", "hd", qk_hd),
            Box::new(|| {
                rec.qk_norm_rope_dyn(
                    a, a, a, None, b, 1, 1, qk_hd, 0, 1e4, a, 0, 1e-5, 0, 0, 0, 0,
                )
            }),
        ),
        (
            "qk_norm_rope_dyn_at",
            past("qk_norm_rope_dyn_at", "hd", qk_hd),
            Box::new(|| {
                rec.qk_norm_rope_dyn_at(
                    a, a, a, None, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 1e-5, 0, 0, 0, 0,
                )
            }),
        ),
        (
            "qk_norm_rope_interleaved_dyn",
            past("qk_norm_rope_interleaved_dyn", "hd", qk_hd),
            Box::new(|| {
                rec.qk_norm_rope_interleaved_dyn(a, a, a, b, 1, 1, qk_hd, 0, 1e4, a, 0, 1e-5, 1)
            }),
        ),
        (
            "qk_norm_rope_q8_at",
            past("qk_norm_rope_q8_at", "hd", qk_hd),
            Box::new(|| {
                rec.qk_norm_rope_q8_at(
                    a, a, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 0, 1e-5, 4, None, 0, 0, 0,
                )
            }),
        ),
        (
            "qk_norm_rope_q8_dyn_at",
            past("qk_norm_rope_q8_dyn_at", "hd", qk_hd),
            Box::new(|| {
                rec.qk_norm_rope_q8_dyn_at(
                    a, a, a, None, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 1e-5, 4, 0, 0, 0,
                )
            }),
        ),
        (
            "rope_f16_q8_at",
            past("rope_f16_q8_at", "hd", qk_hd),
            Box::new(|| rec.rope_f16_q8_at(a, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 0, 4, None)),
        ),
        (
            "rope_f16_q8_dyn_at",
            past("rope_f16_q8_dyn_at", "hd", qk_hd),
            Box::new(|| rec.rope_f16_q8_dyn_at(a, a, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 4, None)),
        ),
        (
            "rope_f16_l2norm_at",
            past("rope_f16_l2norm_at", "hd", qk_hd),
            Box::new(|| {
                rec.rope_f16_l2norm_at(a, a, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 0, 1e-5, 4, None)
            }),
        ),
        (
            "rope_f16_l2norm_dyn_at",
            past("rope_f16_l2norm_dyn_at", "hd", qk_hd),
            Box::new(|| {
                rec.rope_f16_l2norm_dyn_at(
                    a, a, a, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 1e-5, 4, None,
                )
            }),
        ),
        (
            "rope_f16_l2norm_q8_at",
            past("rope_f16_l2norm_q8_at", "hd", qk_hd),
            Box::new(|| {
                rec.rope_f16_l2norm_q8_at(
                    a, a, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 0, 1e-5, 4, None,
                )
            }),
        ),
        (
            "rope_f16_l2norm_q8_dyn_at",
            past("rope_f16_l2norm_q8_dyn_at", "hd", qk_hd),
            Box::new(|| {
                rec.rope_f16_l2norm_q8_dyn_at(
                    a, a, a, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 1e-5, 4, None,
                )
            }),
        ),
        (
            "qk_norm_rope_interleaved_dyn_at",
            past("qk_norm_rope_interleaved_dyn_at", "hd", qk_hd),
            Box::new(|| {
                rec.qk_norm_rope_interleaved_dyn_at(
                    a, a, a, b, addr, 1, 1, qk_hd, 0, 1e4, a, 0, 1e-5, 1,
                )
            }),
        ),
        (
            "hadamard",
            past("hadamard", "block", block),
            Box::new(|| {
                rec.hadamard(a, a, b, 1, block, block, false, None).unwrap();
            }),
        ),
    ];
    assert_each_refuses(&entries);
    drop(entries);
    rec.finish().unwrap();
}
