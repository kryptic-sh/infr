// The Q6_K dot of the m = 1 int8 GEMVs (native_mmv, native_mmv_mw): the 32-element sub-block at
// element `gelem` against the activation block (`qaw`, scales `da` / `sa`).
//
// The include site defines `NW(i)` first (wb_rb.glsl).
#ifndef MMV_DPSUB_Q6K_GLSL
#define MMV_DPSUB_Q6K_GLSL
#include "wb_rb.glsl"
#include "wb_ru16.glsl"
#include "wb_f16.glsl"
#include "wb_sgn8.glsl"
float mmv_dpsub(uint gelem, uint qaw[8], float da, float sa) {
    uint bd = (gelem / 256u) * 210u;
    uint p0 = gelem % 256u;
    float d = wb_f16tof32(wb_ru16(bd + 208u));
    uint hf = p0 / 128u; uint og = (p0 % 128u) / 32u;
    uint qho = hf * 32u; uint scbase = bd + 192u + hf * 8u + 2u * og;
    bool high = og >= 2u; uint qshift = og * 2u;
    uint qoff = bd + hf * 64u + (((og & 1u) == 1u) ? 32u : 0u); // ql half (qa/qb) once
    uint lbase = p0 % 32u;                                      // == 0 (gelem is 32-aligned)
    int dp0 = 0; int dp1 = 0;
    for (uint j = 0u; j < 8u; j++) {
        uint qp = 0u;
        for (uint b = 0u; b < 4u; b++) {
            uint w = j * 4u + b;
            uint base = wb_rb(qoff + lbase + w);
            uint qh = wb_rb(bd + 128u + qho + lbase + w);
            uint nib = high ? (base >> 4u) : (base & 0xFu);
            uint q = nib | (((qh >> qshift) & 3u) << 4u);
            qp |= ((q - 32u) & 0xFFu) << (b * 8u); // two's-complement signed byte
        }
        if (j < 4u) { dp0 += dotPacked4x8EXT(int(qp), int(qaw[j])); }
        else        { dp1 += dotPacked4x8EXT(int(qp), int(qaw[j])); }
    }
    float sc0 = float(wb_sgn8(wb_rb(scbase)));
    float sc1 = float(wb_sgn8(wb_rb(scbase + 1u)));
    return d * da * (sc0 * float(dp0) + sc1 * float(dp1));
}
#endif
