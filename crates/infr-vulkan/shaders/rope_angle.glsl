// RoPE angle arithmetic shared by every rotary shader (rope, qk_norm_rope,
// qk_norm_rope_interleaved, mla), so the GPU angle is the CPU reference's
// (infr_core::math::rope: `pos * rope_freqs[p]`, then `/ divisor`, each rounded to binary32) and
// its sine and cosine are accurate. The frequencies themselves are the CPU's `rope_freqs` table,
// built on the host and bound to each shader, so only the product, the divide and the sincos
// happen here. The GLSL built-ins are not good enough for those: Vulkan lets `/` be off by 2.5
// ulp and `sin`/`cos` by an absolute 2^-11, and drivers use that slack (Mesa ANV on Intel does).
//
// Exactness rests only on binary32 add, subtract and multiply under `precise` and on integer
// operations, as in math.glsl (whose header says why not `fma`), which supplies the exact
// two-product and the correctly rounded divide (`math_div`) the rotary shaders take the angle's
// `/ divisor` from. The GPU test `rope_angle_matches_f64` holds the sine and cosine here to f64,
// and `math_glsl_matches_cpu` holds the divide to the CPU.

#include "math.glsl"

// x - k*pi/2 for an integer-valued k below 2^24, pi/2 split in three binary32 parts (Cody-Waite).
// k * PIO2_1 is exact as a two-product and x minus its high half is exact (Sterbenz); each later
// subtraction rounds once at the size of its operands, at most |r| + |k| * 2^-24 here. So the
// error is absolute, not relative to r: up to about 2^-24 as |x| nears 2^24, whatever r's size.
// The dropped tail of pi/2 adds |k| * 2^-76.
float rope_pio2_rem(float x, float k) {
    const float PIO2_1 = uintBitsToFloat(0x3fc90fdbu);
    const float PIO2_2 = uintBitsToFloat(0xb33bbd2eu);
    const float PIO2_3 = uintBitsToFloat(0xa6f72cedu);
    vec2 p1 = math_two_prod(k, PIO2_1);
    vec2 p2 = math_two_prod(k, PIO2_2);
    precise float r = (((x - p1.x) - p1.y) - p2.x) - (p2.y + k * PIO2_3);
    return r;
}

// ROPE_SINCOS_MAX, the largest |x| rope_sincos takes: infr_core::math::ROPE_ANGLE_MAX, written
// here by build.rs. Past it a binary32 position is no longer an exact integer, so the CPU
// reference's angle stops meaning a position too; the seam refuses a context that would reach it
// (`refuse_rope_past_angle_limit`). Should an angle pass it anyway the result is NaN, which is not
// a reliable signal (NaN need not propagate without shaderSignedZeroInfNanPreserve) but is never
// a plausible rotation.
#include "rope_limits.glsl"

// (sin x, cos x) for binary32 |x| <= ROPE_SINCOS_MAX.
//
// k = round(x * 2/pi), r = x - k*pi/2 (rope_pio2_rem). The product is rounded to binary32, so
// near an odd multiple of pi/4 k can be one off once |x| is large enough for the product's
// error to approach 1/2; |r| then exceeds pi/4, and stepping k toward r and reducing again
// brings it back (over the domain the product's error stays below 1, so one step is enough).
// Polynomials: Cephes sinf/cosf (S. Moshier), minimax on |r| <= pi/4, about 1 ulp each.
vec2 rope_sincos(float x) {
    if (!(abs(x) <= ROPE_SINCOS_MAX)) {
        return vec2(uintBitsToFloat(0x7fc00000u));
    }
    const float TWO_OVER_PI = uintBitsToFloat(0x3f22f983u);
    const float PIO4 = uintBitsToFloat(0x3f490fdbu);
    precise float k = roundEven(x * TWO_OVER_PI);
    float r = rope_pio2_rem(x, k);
    if (abs(r) > PIO4) {
        k += sign(r);
        r = rope_pio2_rem(x, k);
    }
    precise float z = r * r;
    precise float s = r + r * z * ((-1.9515295891e-4 * z + 8.3321608736e-3) * z - 1.6666654611e-1);
    precise float c = (1.0 - 0.5 * z)
        + z * z * ((2.443315711809948e-5 * z - 1.388731625493765e-3) * z + 4.166664568298827e-2);
    // Quadrant k mod 4 (two's complement keeps it right for negative k).
    uint q = uint(int(k)) & 3u;
    vec2 sc = (q & 1u) == 0u ? vec2(s, c) : vec2(c, -s);
    return (q & 2u) == 0u ? sc : -sc;
}
