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
