// int8 (-DINT8) math shared by native_gemv_kq_warp.comp and native_gemv_kq_warp_mrow.comp, so the
// decode kernel and its multi-row verify twin round every term the same way and agree bit for bit
// row by row. Included after the kernel declares `uint qa[]` (int8 activation codes, 4 per word)
// and `float16_t dact[]` (one scale per 32-element block), the layout quant_q8 writes.
//
// A lane holds 4 consecutive elements of each of 4 different 32-element blocks, and the blocks
// carry different `dact`, so integer sums stay per block and the float scales are applied after.
// The weight-side min term (Q4_K) and the -32 rebias (Q6_K) both need the sum of the lane's
// activation codes; that is one dp4a against packed ones, exact in int, and independent of the
// row, so a kernel computes it once per superblock beside the codes themselves.

struct KqAct {
    uvec4 a;     // the lane's 4 words of codes, one per block
    vec4 da;     // those blocks' scales
    ivec4 isum;  // Σ of each word's 4 codes
};

KqAct kq_i8_act(uvec4 a, vec4 da) {
    KqAct x;
    x.a = a;
    x.da = da;
    x.isum = ivec4(
        dotPacked4x8EXT(0x01010101, int(a.x)),
        dotPacked4x8EXT(0x01010101, int(a.y)),
        dotPacked4x8EXT(0x01010101, int(a.z)),
        dotPacked4x8EXT(0x01010101, int(a.w)));
    return x;
}

// Q4_K: blocks 2*v_im, +1, +4, +5 of the superblock, at word offsets 0, 8, 32 and 40 from the
// lane's first word. `ab` is that first word in `qa`, `db` the first block's index in `dact`.
KqAct kq4k_i8_act(uint ab, uint db) {
    return kq_i8_act(
        uvec4(qa[ab], qa[ab + 8u], qa[ab + 32u], qa[ab + 40u]),
        vec4(float(dact[db]), float(dact[db + 1u]), float(dact[db + 4u]), float(dact[db + 5u])));
}

// Q6_K: the four consecutive blocks 4*v_im .. 4*v_im+3 of the superblock, at word offsets 0, 8,
// 16 and 24.
KqAct kq6k_i8_act(uint ab, uint db) {
    return kq_i8_act(
        uvec4(qa[ab], qa[ab + 8u], qa[ab + 16u], qa[ab + 24u]),
        vec4(float(dact[db]), float(dact[db + 1u]), float(dact[db + 2u]), float(dact[db + 3u])));
}

// One Q4_K row's term for the lane: dm.x·Σ sc·da·dot − dm.y·Σ mn·da·Σcodes. The dp4a sums
// and the products sc·da and da·Σcodes are exact in f32; what rounds is the last block's
// (sc·da)·dot, mn·ms and each link of the fma chain, so `precise` pins the written order.
float kq4k_i8_term(uvec4 sc, uvec4 mn, vec2 dm, uint qs0, uint qs64, KqAct x) {
    int dp0 = dotPacked4x8EXT(int(qs0 & 0x0F0F0F0Fu), int(x.a.x));
    int dp1 = dotPacked4x8EXT(int((qs0 >> 4u) & 0x0F0F0F0Fu), int(x.a.y));
    int dp4 = dotPacked4x8EXT(int(qs64 & 0x0F0F0F0Fu), int(x.a.z));
    int dp5 = dotPacked4x8EXT(int((qs64 >> 4u) & 0x0F0F0F0Fu), int(x.a.w));
    vec4 ms = x.da * vec4(x.isum);
    precise float ps = fma(float(sc.x) * x.da.x, float(dp0),
                       fma(float(sc.y) * x.da.y, float(dp1),
                       fma(float(sc.z) * x.da.z, float(dp4),
                           float(sc.w) * x.da.w * float(dp5))));
    precise float pm = fma(float(mn.x), ms.x,
                       fma(float(mn.y), ms.y,
                       fma(float(mn.z), ms.z, float(mn.w) * ms.w)));
    precise float term = fma(dm.x, ps, -(dm.y * pm));
    return term;
}

// One Q6_K row's Σ sc·da·(Σ code·a − 32·Σ a) over the lane's four blocks, before the row's `d`.
// `q` holds the four words of 6-bit codes (0..63, one per byte).
float kq6k_i8_sum(uvec4 q, ivec4 sc, KqAct x) {
    int s0 = dotPacked4x8EXT(int(q.x), int(x.a.x)) - 32 * x.isum.x;
    int s1 = dotPacked4x8EXT(int(q.y), int(x.a.y)) - 32 * x.isum.y;
    int s2 = dotPacked4x8EXT(int(q.z), int(x.a.z)) - 32 * x.isum.z;
    int s3 = dotPacked4x8EXT(int(q.w), int(x.a.w)) - 32 * x.isum.w;
    precise float s = fma(float(sc.x) * x.da.x, float(s0),
                      fma(float(sc.y) * x.da.y, float(s1),
                      fma(float(sc.z) * x.da.z, float(s2),
                          float(sc.w) * x.da.w * float(s3))));
    return s;
}
