#include <metal_stdlib>
using namespace metal;

// Clamped `tanh` avoiding NaN on large arguments (in binary32, tanh(x) already rounds to +-1.0
// past ~9.01, so clamping to [-10, 10] changes no finite result).
inline float safe_tanh(float x) {
    return tanh(clamp(x, -10.0f, 10.0f));
}

// Error function `erf(x)` and exact GELU `gelu_erf(x) = 0.5 * x * (1 + erf(x / sqrt(2)))`,
// matching `crates/infr-core/src/math/erf.rs` and `crates/infr-vulkan/shaders/erf.glsl` using
// the same three-region Chebyshev polynomials in binary32.
inline float infr_erf(float x) {
    if (isnan(x)) {
        return x;
    }
    if (x == 0.0f) {
        return x;
    }
    float ax = abs(x);
    if (ax >= 4.5f) {
        return (x > 0.0f) ? 1.0f : -1.0f;
    }
    if (ax <= 0.5f) {
        float x2 = ax * ax;
        float t = 8.0f * x2 - 1.0f;
        float acc = 4.1272141e-10f;
        acc = acc * t + (-2.3471653e-08f);
        acc = acc * t + 1.1516038e-06f;
        acc = acc * t + (-4.7623369e-05f);
        acc = acc * t + 1.6130717e-03f;
        acc = acc * t + (-4.3642059e-02f);
        acc = acc * t + 1.0830752f;
        return x * acc;
    } else if (ax <= 2.0f) {
        float t = (ax - 1.25f) / 0.75f;
        float acc = -3.8100921e-08f;
        acc = acc * t + 1.7111638e-07f;
        acc = acc * t + (-7.3311561e-07f);
        acc = acc * t + 3.0438450e-06f;
        acc = acc * t + (-1.2235499e-05f);
        acc = acc * t + 4.7450598e-05f;
        acc = acc * t + (-1.7697075e-04f);
        acc = acc * t + 6.3237722e-04f;
        acc = acc * t + (-2.1551128e-03f);
        acc = acc * t + 6.9645332e-03f;
        acc = acc * t + (-2.1185835e-02f);
        acc = acc * t + 6.0072509e-02f;
        acc = acc * t + (-1.5661641e-01f);
        acc = acc * t + 3.6782292e-01f;
        float r = acc * exp(-(ax * ax));
        return (x > 0.0f) ? (1.0f - r) : (r - 1.0f);
    } else {
        float t = (ax - 3.25f) / 1.25f;
        float acc = -2.7647522e-08f;
        acc = acc * t + 1.0394577e-07f;
        acc = acc * t + (-4.0000714e-07f);
        acc = acc * t + 1.4550730e-06f;
        acc = acc * t + (-5.1793146e-06f);
        acc = acc * t + 1.8111276e-05f;
        acc = acc * t + (-6.2011057e-05f);
        acc = acc * t + 2.0759779e-04f;
        acc = acc * t + (-6.7865773e-04f);
        acc = acc * t + 2.1630971e-03f;
        acc = acc * t + (-6.7099049e-03f);
        acc = acc * t + 2.0214517e-02f;
        acc = acc * t + (-5.8999253e-02f);
        acc = acc * t + 1.6633535e-01f;
        float r = acc * exp(-(ax * ax));
        return (x > 0.0f) ? (1.0f - r) : (r - 1.0f);
    }
}

inline float gelu_erf_eval(float x) {
    return 0.5f * x * (1.0f + infr_erf(x * 0.7071067811865476f));
}

// Correctly rounded (ties to even) binary32 `a / b`, matching the CPU's binary32 `/` for every
// input. Port of `crates/infr-vulkan/shaders/exact_div.glsl` (integer-corrected Newton division):
// used for RoPE angle division by frequency factors so quotients match the CPU bit for bit.
constant constexpr uint EXACT_DIV_SIGN = 0x80000000u;
constant constexpr uint EXACT_DIV_INF = 0x7f800000u;
constant constexpr int EXACT_DIV_NEWTON_STEPS = 3;
constant constexpr int EXACT_DIV_CORRECTION_STEPS = 16;

inline void exact_div_unpack(uint mag, thread uint& m, thread int& e) {
    uint f = mag >> 23;
    if (f != 0u) {
        m = (mag & 0x007fffffu) | 0x00800000u;
        e = int(f) - 127;
    } else {
        int s = int(clz(mag)) - 8;
        m = mag << uint(s);
        e = -126 - s;
    }
}

inline float exact_div_round_pack(uint sign, int e, uint t, bool sticky) {
    int be = e + 127;
    uint sh = 1u;
    if (be < 1) {
        if (be < -23) {
            return as_type<float>(sign);
        }
        sh = uint(2 - be);
        be = 0;
    }
    uint m = t >> sh;
    uint mid = 1u << (sh - 1u);
    uint rest = t & ((mid << 1u) - 1u);
    if (rest > mid || (rest == mid && (sticky || (m & 1u) != 0u))) {
        m += 1u;
    }
    if (be == 0) {
        return as_type<float>(sign | m);
    }
    if (m == 0x01000000u) {
        m >>= 1u;
        be += 1;
    }
    if (be >= 255) {
        return as_type<float>(sign | EXACT_DIV_INF);
    }
    return as_type<float>(sign | (uint(be) << 23) | (m & 0x007fffffu));
}

inline float exact_div(float a, float b) {
    uint ua = as_type<uint>(a);
    uint ub = as_type<uint>(b);
    uint sign = (ua ^ ub) & EXACT_DIV_SIGN;
    uint xa = ua & ~EXACT_DIV_SIGN;
    uint xb = ub & ~EXACT_DIV_SIGN;
    constant constexpr uint QNAN = 0x7fc00000u;
    if (xa > EXACT_DIV_INF || xb > EXACT_DIV_INF) {
        return as_type<float>(QNAN);
    }
    if (xa == EXACT_DIV_INF) {
        return as_type<float>(xb == EXACT_DIV_INF ? QNAN : sign | EXACT_DIV_INF);
    }
    if (xb == EXACT_DIV_INF) {
        return as_type<float>(sign);
    }
    if (xb == 0u) {
        return as_type<float>(xa == 0u ? QNAN : sign | EXACT_DIV_INF);
    }
    if (xa == 0u) {
        return as_type<float>(sign);
    }
    uint ma;
    uint mb;
    int ea;
    int eb;
    exact_div_unpack(xa, ma, ea);
    exact_div_unpack(xb, mb, eb);
    int e = ea - eb;
    float fa = as_type<float>(0x3f800000u | (ma & 0x007fffffu));
    float fb = as_type<float>(0x3f800000u | (mb & 0x007fffffu));
    if (ma < mb) {
        ma <<= 1u;
        e -= 1;
        fa = fa * 2.0f;
    }
    float y = 1.4117647f - 0.47058824f * fb;
    for (int i = 0; i < EXACT_DIV_NEWTON_STEPS; i++) {
        float err = 1.0f - fb * y;
        y = y + y * err;
    }
    float q = fa * y;
    uint t = uint(q * 8388608.0f);
    int r = int((ma << 23u) - t * mb);
    for (int i = 0; i < EXACT_DIV_CORRECTION_STEPS && r < 0; i++) {
        t -= 1u;
        r += int(mb);
    }
    for (int i = 0; i < EXACT_DIV_CORRECTION_STEPS && r >= int(mb); i++) {
        t += 1u;
        r -= int(mb);
    }
    int r2 = 2 * r;
    bool round_bit = r2 >= int(mb);
    return exact_div_round_pack(sign, e, 2u * t + (round_bit ? 1u : 0u),
                                r2 != (round_bit ? int(mb) : 0));
}

// RoPE angle reduction and minimax (sin, cos), ported from
// `crates/infr-vulkan/shaders/rope_angle.glsl`. Mirrors `infr_core::math::ROPE_ANGLE_MAX`.
constant constexpr float ROPE_SINCOS_MAX = 16777216.0f;

inline float2 rope_two_prod(float a, float b) {
    float ca = 4097.0f * a;
    float ah = ca - (ca - a);
    float al = a - ah;
    float cb = 4097.0f * b;
    float bh = cb - (cb - b);
    float bl = b - bh;
    float p = a * b;
    float e = (((ah * bh - p) + ah * bl) + al * bh) + al * bl;
    return float2(p, e);
}

inline float rope_pio2_rem(float x, float k) {
    constant constexpr float PIO2_1 = 1.5707963705062866f;   // 0x3fc90fdbu
    constant constexpr float PIO2_2 = -4.371138828673793e-8f; // 0xb33bbd2eu
    constant constexpr float PIO2_3 = -2.747864166865242e-15f; // 0xa6f72cedu
    float2 p1 = rope_two_prod(k, PIO2_1);
    float2 p2 = rope_two_prod(k, PIO2_2);
    return (((x - p1.x) - p1.y) - p2.x) - (p2.y + k * PIO2_3);
}

inline float2 rope_sincos(float x) {
    if (!(abs(x) <= ROPE_SINCOS_MAX)) {
        return float2(as_type<float>(0x7fc00000u));
    }
    float TWO_OVER_PI = as_type<float>(0x3f22f983u);
    float PIO4 = as_type<float>(0x3f490fdbu);
    float k = rint(x * TWO_OVER_PI);
    float r = rope_pio2_rem(x, k);
    if (abs(r) > PIO4) {
        k += sign(r);
        r = rope_pio2_rem(x, k);
    }
    float z = r * r;
    float s = r + r * z * ((-1.9515295891e-4f * z + 8.3321608736e-3f) * z - 1.6666654611e-1f);
    float c = (1.0f - 0.5f * z)
        + z * z * ((2.443315711809948e-5f * z - 1.388731625493765e-3f) * z + 4.166664568298827e-2f);
    uint q = uint(int(k)) & 3u;
    float2 sc = (q & 1u) == 0u ? float2(s, c) : float2(c, -s);
    return (q & 2u) == 0u ? sc : -sc;
}
