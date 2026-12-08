#ifndef EXACT_DIV_GLSL
#define EXACT_DIV_GLSL

// a / b correctly rounded (ties to even), as the CPU's binary32 `a / b`, for every input. A
// driver's `/` need not be (Vulkan allows 2.5 ulp), and a shader whose result must be the CPU's
// quotient takes this instead: the RoPE angle's divide by a frequency factor and the scales
// and reciprocals of the int8 and KV quantizers. Subnormals are exact, an overflow
// is a signed infinity, x / 0 is a signed infinity, 0 / x and x / inf are signed zeros, and 0 / 0,
// inf / inf and any NaN give NaN.
//
// The algorithm is the integer-corrected Newton division of the old `math.glsl` `math_div`: the
// significands are scaled to [1, 2), a linear seed for 1/b refined by Newton steps gives a
// quotient estimate within a few ulp, and the integer remainder of the significand division then
// steps it to the truncated quotient t (t * mb <= ma * 2^23 < (t + 1) * mb) and gives the round
// bit and the sticky bit exactly. The estimate only has to be close; the remainder, computed
// modulo 2^32, decides the result, so neither the driver's float rounding direction nor its
// multiply and add precision reach it.
const uint EXACT_DIV_SIGN = 0x80000000u;
const uint EXACT_DIV_INF = 0x7f800000u;
// Newton steps on the reciprocal seed: each squares its relative error (within 1/17 at the
// seed), so this many bring it to the rounding of the steps themselves.
const int EXACT_DIV_NEWTON_STEPS = 3;
// The most single-ulp correction steps taken in each direction. The estimate is within a few ulp
// of the quotient under either rounding direction, so this has room to spare and keeps every
// remainder far inside the int range its modulo-2^32 arithmetic relies on.
const int EXACT_DIV_CORRECTION_STEPS = 16;

// The significand m in [2^23, 2^24) and unbiased exponent e of a finite nonzero magnitude (sign
// bit clear), its value m * 2^(e - 23); a subnormal is normalized.
void exact_div_unpack(uint mag, out uint m, out int e) {
    uint f = mag >> 23;
    if (f != 0u) {
        m = (mag & 0x007fffffu) | 0x00800000u;
        e = int(f) - 127;
    } else {
        int s = 23 - findMSB(mag);
        m = mag << uint(s);
        e = -126 - s;
    }
}

// The binary32 nearest (ties to even) the positive value t * 2^(e - 24), with `sign` or'd in.
// t in [2^24, 2^25) holds 25 significant bits, and `sticky` says the exact value lies strictly
// between t * 2^(e - 24) and the next step above it. Rounds once, at the binary32 position the
// value lands on: normal, subnormal (shifting out more bits, so no double rounding), zero, or
// infinity past the largest finite value.
float exact_div_round_pack(uint sign, int e, uint t, bool sticky) {
    int be = e + 127;
    uint sh = 1u;
    if (be < 1) {
        // Below 2^-150, half the smallest subnormal: rounds to zero.
        if (be < -23) {
            return uintBitsToFloat(sign);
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
        // A subnormal; one rounded up to 2^23 is the smallest normal, which these bits already
        // spell.
        return uintBitsToFloat(sign | m);
    }
    if (m == 0x01000000u) {
        m >>= 1u;
        be += 1;
    }
    if (be >= 255) {
        return uintBitsToFloat(sign | EXACT_DIV_INF);
    }
    return uintBitsToFloat(sign | (uint(be) << 23) | (m & 0x007fffffu));
}

float exact_div(float a, float b) {
    uint ua = floatBitsToUint(a);
    uint ub = floatBitsToUint(b);
    uint sign = (ua ^ ub) & EXACT_DIV_SIGN;
    uint xa = ua & ~EXACT_DIV_SIGN;
    uint xb = ub & ~EXACT_DIV_SIGN;
    const uint QNAN = 0x7fc00000u;
    if (xa > EXACT_DIV_INF || xb > EXACT_DIV_INF) {
        return uintBitsToFloat(QNAN);
    }
    if (xa == EXACT_DIV_INF) {
        return uintBitsToFloat(xb == EXACT_DIV_INF ? QNAN : sign | EXACT_DIV_INF);
    }
    if (xb == EXACT_DIV_INF) {
        return uintBitsToFloat(sign);
    }
    if (xb == 0u) {
        return uintBitsToFloat(xa == 0u ? QNAN : sign | EXACT_DIV_INF);
    }
    if (xa == 0u) {
        return uintBitsToFloat(sign);
    }
    uint ma;
    uint mb;
    int ea;
    int eb;
    exact_div_unpack(xa, ma, ea);
    exact_div_unpack(xb, mb, eb);
    int e = ea - eb;
    precise float fa = uintBitsToFloat(0x3f800000u | (ma & 0x007fffffu));
    precise float fb = uintBitsToFloat(0x3f800000u | (mb & 0x007fffffu));
    if (ma < mb) {
        ma <<= 1u;
        e -= 1;
        fa = fa * 2.0;
    }
    // 1/fb on [1, 2): the line 24/17 - 8/17 * fb (the Newton-Raphson division seed) is within 1/17
    // relative.
    precise float y = 1.4117647 - 0.47058824 * fb;
    for (int i = 0; i < EXACT_DIV_NEWTON_STEPS; i++) {
        precise float err = 1.0 - fb * y;
        y = y + y * err;
    }
    precise float q = fa * y;
    uint t = uint(q * 8388608.0);
    int r = int((ma << 23u) - t * mb);
    for (int i = 0; i < EXACT_DIV_CORRECTION_STEPS && r < 0; i++) {
        t -= 1u;
        r += int(mb);
    }
    for (int i = 0; i < EXACT_DIV_CORRECTION_STEPS && r >= int(mb); i++) {
        t += 1u;
        r -= int(mb);
    }
    // Q * 2^23 = t + r / mb with 0 <= r < mb: the 25th bit is 2r >= mb, the rest is sticky.
    int r2 = 2 * r;
    bool round_bit = r2 >= int(mb);
    return exact_div_round_pack(sign, e, 2u * t + (round_bit ? 1u : 0u),
                                r2 != (round_bit ? int(mb) : 0));
}

#endif
