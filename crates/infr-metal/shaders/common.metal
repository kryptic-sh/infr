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
