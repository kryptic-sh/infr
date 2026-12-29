#ifndef ALIBI_GLSL
#define ALIBI_GLSL
// Per-head ALiBi slope for `AttnMask::BidirectionalAlibi { max_bias_bits }`, matching
// `crates/infr-cpu/src/exec/attention.rs` and `llama.cpp`'s `ggml_compute_forward_soft_max_f32`.
// Handles both power-of-2 and non-power-of-2 head counts (`n_head_log2 = 1 << floor(log2(nh))`).
float alibi_slope_for_head(uint h, uint nh, uint max_bias_bits) {
    float max_bias = uintBitsToFloat(max_bias_bits);
    if (max_bias <= 0.0 || nh == 0u) {
        return 0.0;
    }
    uint n_head_log2 = 1u << uint(findMSB(nh));
    if (h < n_head_log2) {
        return exp2((-max_bias / float(n_head_log2)) * float(h + 1u));
    }
    return exp2((-(max_bias * 0.5) / float(n_head_log2)) * float(2u * (h - n_head_log2) + 1u));
}
#endif
