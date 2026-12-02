// GPU math that gives the same bits on every conformant Vulkan driver (plan 24), f32 only: the
// shaders' replacement for the operations whose precision Vulkan leaves loose (`/` within
// 2.5 ulp, `inversesqrt` within 2 ulp, `sqrt` only as loose as 1 / inversesqrt, and the other
// transcendental built-ins), which drivers use. Each function here is held to the CPU bit for bit
// by the GPU test `math_glsl_matches_cpu`, and the CPU-side lint
// `no_shader_calls_a_loose_builtin_outside_math_glsl` keeps the loose built-in functions (not
// `/`, which it does not lint) from spreading: no call beyond its allowlist in any shader, and
// none at all in this one.
//
// Exactness rests only on binary32 add, subtract and multiply, which Vulkan requires to be
// correctly rounded, with `precise` so no compiler reassociates or contracts them, and on integer
// operations, which are exact (unsigned arithmetic wraps modulo 2^32). Not `fma`: Vulkan lets it
// round like a multiply then an add, and Mesa folds `fma(a, b, -(a * b))` to 0 even under
// `precise`. Exact products therefore come from Dekker's splitting, not from an fma.
//
// Rounding direction: "correctly rounded" in Vulkan does not mean to nearest. Without a
// RoundingModeRTE execution mode, which no shader declares yet (plan 24 S9), each correctly
// rounded operation returns one of the two binary32 values around the exact result, which one
// being implementation-defined (Vulkan specification, appendix "Vulkan Environment for SPIR-V",
// "Precision and Operation of SPIR-V Instructions", "Correctly Rounded" and "Correctly Rounded
// with Implementation-Defined Rounding Mode"). math_div, math_sqrt and math_rsqrt do not depend
// on the direction: their float arithmetic is only an estimate, and the integer correction that
// decides the result absorbs it in either direction (MATH_CORRECTION_STEPS). math_two_prod and
// math_two_sum do: Dekker's split and Knuth's two-sum are exact under round to nearest, which
// every device tested rounds with (math_glsl_matches_cpu compares their high parts with the
// CPU's round-to-nearest result, so a device rounding otherwise fails it), and so does
// rope_angle.glsl's reduction, which builds on them.
//
// Float controls: no shader declares DenormPreserve or SignedZeroInfNanPreserve yet (plan 24 S9),
// so a driver may flush a subnormal or lose an infinity in float arithmetic. math_div and math_sqrt
// read their arguments and build their special and subnormal results through bit casts, which no
// flush touches, and their float arithmetic only ever sees values near 1; what the CALLER then
// does with a subnormal or infinite result is subject to the driver's float controls. The
// two-product and two-sum are float arithmetic on the caller's values, exact within their stated
// domains.
#ifndef MATH_GLSL
#define MATH_GLSL

const uint MATH_SIGN = 0x80000000u;
const uint MATH_INF = 0x7f800000u;
// The NaN every function here returns. The CPU's NaN bits are not specified (x86's default NaN
// is negative), so only "is NaN" is part of the contract, not the payload.
const uint MATH_QNAN = 0x7fc00000u;

// Newton steps math_div and math_sqrt take on their float estimate. Each roughly squares the
// relative error of a seed within a few percent, so this many bring it down to the rounding of
// the steps themselves.
const int MATH_NEWTON_STEPS = 3;

// The most single-ulp steps math_div and math_sqrt take, in each direction, to move their
// estimate to the truncated result. A rough error analysis puts the estimate within 8 ulp of the
// exact result under either rounding direction Vulkan allows (each of the dozen or so float
// operations in it rounds by at most one ulp, round to nearest by half that), so this bound has
// room to spare, while keeping every remainder the correction computes below 2^30, far inside
// the int range its modulo-2^32 arithmetic relies on. The probe test
// `math_corrections_stay_below_their_bound` holds the steps actually taken below it.
const int MATH_CORRECTION_STEPS = 16;

// The exact product a * b as hi + lo: Veltkamp's split into 12-bit halves (by 2^12 + 1), then
// Dekker's two-product. Exact while 4097 * a and 4097 * b do not overflow and the partial
// products stay normal.
vec2 math_two_prod(float a, float b) {
    precise float ca = 4097.0 * a;
    precise float ah = ca - (ca - a);
    precise float al = a - ah;
    precise float cb = 4097.0 * b;
    precise float bh = cb - (cb - b);
    precise float bl = b - bh;
    precise float p = a * b;
    precise float e = (((ah * bh - p) + ah * bl) + al * bh) + al * bl;
    return vec2(p, e);
}

// The exact sum a + b as hi + lo (Knuth's two-sum: no ordering of |a| and |b| needed). Exact
// unless a + b overflows.
vec2 math_two_sum(float a, float b) {
    precise float s = a + b;
    precise float bb = s - a;
    precise float e = (a - (s - bb)) + (b - bb);
    return vec2(s, e);
}

// The significand m in [2^23, 2^24) and unbiased exponent e of a finite nonzero magnitude
// (sign bit clear), its value m * 2^(e - 23); a subnormal is normalized.
void math_unpack(uint mag, out uint m, out int e) {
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
// value lands on: a normal result, a subnormal one (shifting out more bits, so no double
// rounding), zero, or infinity past the largest finite value.
float math_round_pack(uint sign, int e, uint t, bool sticky) {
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
        return uintBitsToFloat(sign | MATH_INF);
    }
    return uintBitsToFloat(sign | (uint(be) << 23) | (m & 0x007fffffu));
}

// a / b correctly rounded (ties to even), as the CPU's binary32 `/`, for every input: subnormal
// operands and quotients are exact IEEE results (not flushed), a quotient past the largest
// finite value is a signed infinity, x / ±0 is a signed infinity for x != 0, ±0 / x and
// x / ±inf are signed zeros, ±inf / x is a signed infinity, and 0 / 0, inf / inf and any NaN
// operand give NaN (MATH_QNAN).
//
// The significands are scaled to fa, fb in [1, 2), fa doubled when smaller so their quotient Q
// lies in [1, 2). A reciprocal estimate of fb (a linear seed within 1/17, then
// MATH_NEWTON_STEPS Newton steps) times fa gives Q to within a few ulp. That estimate only has
// to be close: the result is decided exactly, by the integer remainder of the significand
// division, which steps the estimate to the truncated quotient t
// (t * mb <= ma * 2^23 < (t + 1) * mb) and then gives the round bit (twice the remainder
// against mb) and the sticky bit (whatever is left). The remainder is computed modulo 2^32,
// which is exact because it stays within the bound MATH_CORRECTION_STEPS's comment gives.
// `steps` is the number of correction steps taken, for the probe test.
float math_div_traced(float a, float b, out int steps) {
    steps = 0;
    uint ua = floatBitsToUint(a);
    uint ub = floatBitsToUint(b);
    uint sign = (ua ^ ub) & MATH_SIGN;
    uint xa = ua & ~MATH_SIGN;
    uint xb = ub & ~MATH_SIGN;
    if (xa > MATH_INF || xb > MATH_INF) {
        return uintBitsToFloat(MATH_QNAN);
    }
    if (xa == MATH_INF) {
        return uintBitsToFloat(xb == MATH_INF ? MATH_QNAN : sign | MATH_INF);
    }
    if (xb == MATH_INF) {
        return uintBitsToFloat(sign);
    }
    if (xb == 0u) {
        return uintBitsToFloat(xa == 0u ? MATH_QNAN : sign | MATH_INF);
    }
    if (xa == 0u) {
        return uintBitsToFloat(sign);
    }
    uint ma;
    uint mb;
    int ea;
    int eb;
    math_unpack(xa, ma, ea);
    math_unpack(xb, mb, eb);
    int e = ea - eb;
    precise float fa = uintBitsToFloat(0x3f800000u | (ma & 0x007fffffu));
    precise float fb = uintBitsToFloat(0x3f800000u | (mb & 0x007fffffu));
    if (ma < mb) {
        ma <<= 1u;
        e -= 1;
        fa = fa * 2.0;
    }
    // 1/fb on [1, 2): the line 24/17 - 8/17 * fb (the Newton-Raphson division seed) is within
    // 1/17 relative.
    precise float y = 1.4117647 - 0.47058824 * fb;
    for (int i = 0; i < MATH_NEWTON_STEPS; i++) {
        precise float err = 1.0 - fb * y;
        y = y + y * err;
    }
    precise float q = fa * y;
    uint t = uint(q * 8388608.0);
    int r = int((ma << 23u) - t * mb);
    for (; steps < MATH_CORRECTION_STEPS && r < 0; steps++) {
        t -= 1u;
        r += int(mb);
    }
    for (int i = 0; i < MATH_CORRECTION_STEPS && r >= int(mb); i++) {
        t += 1u;
        r -= int(mb);
        steps++;
    }
    // Q * 2^23 = t + r / mb with 0 <= r < mb: the 25th bit is 2r >= mb, the rest is sticky.
    int r2 = 2 * r;
    bool round_bit = r2 >= int(mb);
    return math_round_pack(sign, e, 2u * t + (round_bit ? 1u : 0u), r2 != (round_bit ? int(mb) : 0));
}

float math_div(float a, float b) {
    int steps;
    return math_div_traced(a, b, steps);
}

// sqrt(x) correctly rounded, as the CPU's binary32 `sqrt`, for every input: ±0 gives ±0, +inf
// gives +inf, a subnormal x its exact root (always normal), and a NaN or any x < 0 (-inf
// included) gives NaN (MATH_QNAN).
//
// x = X * 2^(2k) with X in [1, 4). An inverse square root estimate of X (the bit-trick seed,
// within 3.5% relative, then MATH_NEWTON_STEPS Newton steps) times X gives sqrt(X) to within a
// few ulp; as in math_div the result is then decided exactly in integers: the remainder
// X * 2^46 - t^2 steps t to the truncated root (t^2 <= X * 2^46 < (t + 1)^2), the round bit
// is r > t (the root is at or past t + 1/2 exactly when X * 2^46 >= t^2 + t + 1/4), and the
// sticky bit r != 0. A root is never exactly halfway between two binary32 values, so there is
// no tie to break. `steps` is the number of correction steps taken, for the probe test.
float math_sqrt_traced(float x, out int steps) {
    steps = 0;
    uint ux = floatBitsToUint(x);
    if ((ux & ~MATH_SIGN) == 0u) {
        return uintBitsToFloat(ux);
    }
    if (ux > MATH_INF) {
        return uintBitsToFloat(MATH_QNAN);
    }
    if (ux == MATH_INF) {
        return uintBitsToFloat(MATH_INF);
    }
    uint m;
    int e;
    math_unpack(ux, m, e);
    precise float fx = uintBitsToFloat(0x3f800000u | (m & 0x007fffffu));
    // X * 2^46 modulo 2^32: m * 2^23, or m * 2^24 when the exponent is odd and X = 2 * m.
    uint mx = m << 23u;
    if ((e & 1) != 0) {
        fx = fx * 2.0;
        mx = m << 24u;
        e -= 1;
    }
    precise float y = uintBitsToFloat(0x5f3759dfu - (floatBitsToUint(fx) >> 1u));
    for (int i = 0; i < MATH_NEWTON_STEPS; i++) {
        precise float yy = y * y;
        precise float h = 0.5 * fx;
        y = y * (1.5 - h * yy);
    }
    precise float s = fx * y;
    uint t = uint(s * 8388608.0);
    int r = int(mx - t * t);
    for (; steps < MATH_CORRECTION_STEPS && r < 0; steps++) {
        r += int(2u * t - 1u);
        t -= 1u;
    }
    for (int i = 0; i < MATH_CORRECTION_STEPS && r > int(2u * t); i++) {
        r -= int(2u * t + 1u);
        t += 1u;
        steps++;
    }
    bool round_bit = r > int(t);
    return math_round_pack(0u, e / 2, 2u * t + (round_bit ? 1u : 0u), r != 0);
}

float math_sqrt(float x) {
    int steps;
    return math_sqrt_traced(x, steps);
}

// 1 / sqrt(x) exactly as the CPU computes it in its norms (`1.0 / x.sqrt()`): two correctly
// rounded steps, so not the correctly rounded inverse square root, and its special values are
// the composition's (1 / +0 = +inf, -0 gives -inf, +inf gives +0, x < 0 gives NaN).
float math_rsqrt(float x) {
    return math_div(1.0, math_sqrt(x));
}

// x rounded to the nearest integer, ties away from zero: the CPU's `f32::round` (the
// quantizers' `(v * id).round()`), whose tie direction the quantizer codes depend on. The
// integer part is taken from the exponent and significand bits, so the result does not depend on
// the driver's `round` (whose tie direction Vulkan leaves implementation-defined). A zero result
// keeps its sign, NaN gives MATH_QNAN, ±inf comes back unchanged, and |x| >= 2^23 is an integer
// already and comes back unchanged.
float math_round(float x) {
    uint u = floatBitsToUint(x);
    uint a = u & ~MATH_SIGN;
    if (a >= 0x4b000000u) {
        // |x| >= 2^23 (including both infinities and NaN).
        return (a > MATH_INF) ? uintBitsToFloat(MATH_QNAN) : x;
    }
    if (a < 0x3f000000u) {
        // |x| < 0.5 rounds to a zero of the input's sign.
        return uintBitsToFloat(u & MATH_SIGN);
    }
    if (a < 0x3f800000u) {
        // 0.5 <= |x| < 1 rounds away from zero to 1.
        return uintBitsToFloat((u & MATH_SIGN) | 0x3f800000u);
    }
    // 1 <= |x| < 2^23: the significand is an integer at 2^23, and adding half a unit before the
    // shift rounds it, the exact .5 cases away from zero. `h` is 1..23 and `r` <= 2^23, so the
    // integer arithmetic is exact and `float(r)` is too.
    uint h = 150u - (a >> 23u);
    uint r = (((a & 0x007fffffu) | 0x00800000u) + (1u << (h - 1u))) >> h;
    return uintBitsToFloat((u & MATH_SIGN) | floatBitsToUint(float(r)));
}

// x rounded to the nearest integer, **ties to even**: the rule a hardware unit usually applies and
// the one the int8 quantizers want, because the correctly rounded scale and reciprocal make exact
// ties common and ties-away then rounds every one of them up, biasing the whole block. Exact for
// |x| < 2^23 under `precise` (the subtraction of two nearby floats is exact there); |x| >= 2^23 is
// an integer already and comes back unchanged, NaN gives MATH_QNAN, and ±inf passes through.
float math_round_even(float x) {
    if (!(abs(x) < 8388608.0)) {
        // |x| >= 2^23, NaN or inf: an integer already, or not a number.
        return (x == x) ? x : MATH_QNAN;
    }
    float f = floor(x);
    float d = x - f; // exact, 0 <= d < 1
    if (d > 0.5) {
        return f + 1.0;
    }
    if (d < 0.5) {
        return f;
    }
    return (mod(f, 2.0) == 0.0) ? f : f + 1.0;
}

// 2^x exactly for an integer-valued x: the NVFP4 scale decode's `exp2`, whose CPU expression is
// `f32::powi(2.0, exp - 7)` (or `powi(2.0, -9)` for a subnormal scale) in
// `infr_gguf::dequant::ue4m3_to_fp32`. The result is built from the binary32 exponent bits, so it
// is the exact power of two on every driver. A non-integer x is not an exponent and gives NaN: a
// general, correctly rounded 2^x is not what a scale decode needs. The special values follow 2^x:
// +inf at +inf, +0 at -inf and below the smallest subnormal, 1 at ±0, NaN for NaN.
float math_exp2(float x) {
    uint u = floatBitsToUint(x);
    uint a = u & ~MATH_SIGN;
    if (a > MATH_INF) {
        return uintBitsToFloat(MATH_QNAN);
    }
    if (a == MATH_INF) {
        return uintBitsToFloat((u & MATH_SIGN) == 0u ? MATH_INF : 0u);
    }
    uint e = a >> 23u;
    if (e < 127u && a != 0u) {
        return uintBitsToFloat(MATH_QNAN); // 0 < |x| < 1
    }
    if (e >= 127u && e < 150u) {
        // 1 <= |x| < 2^23: an integer exactly when its fractional bits are clear.
        // The lower bound matters: at ±0 (e == 0) the shift below is >= 32, which GLSL
        // leaves undefined, and `a` being 0 would only hide it.
        uint h = 150u - e;
        if ((a & ((1u << h) - 1u)) != 0u) {
            return uintBitsToFloat(MATH_QNAN);
        }
    }
    // |x| >= 2^23 is an integer too. |x| <= 149 now, so the conversion is exact.
    if (x > 127.0) {
        return uintBitsToFloat(MATH_INF);
    }
    if (x < -149.0) {
        return uintBitsToFloat(0u);
    }
    int n = int(x);
    if (n >= -126) {
        return uintBitsToFloat(uint(n + 127) << 23u);
    }
    return uintBitsToFloat(1u << uint(n + 149));
}

#endif
