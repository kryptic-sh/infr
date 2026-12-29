#ifndef ERF_GLSL
#define ERF_GLSL
// Error function `erf(x)` and exact GELU `gelu_erf(x) = 0.5 * x * (1 + erf(x / sqrt(2)))`,
// matching `crates/infr-core/src/math/erf.rs` using the same three-region Chebyshev polynomials
// in binary32 (no `shaderFloat64`, no `uintBitsToFloat` in global `const`s).

float infr_erf(float x) {
    if (isnan(x)) {
        return x;
    }
    if (x == 0.0) {
        return x;
    }
    float ax = abs(x);
    if (ax >= 4.5) {
        return (x > 0.0) ? 1.0 : -1.0;
    }
    if (ax <= 0.5) {
        precise float x2 = ax * ax;
        precise float t = 8.0 * x2 - 1.0;
        precise float acc = 4.1272141e-10;
        acc = acc * t + (-2.3471653e-08);
        acc = acc * t + 1.1516038e-06;
        acc = acc * t + (-4.7623369e-05);
        acc = acc * t + 1.6130717e-03;
        acc = acc * t + (-4.3642059e-02);
        acc = acc * t + 1.0830752;
        precise float res = x * acc;
        return res;
    } else if (ax <= 2.0) {
        precise float t = (ax - 1.25) / 0.75;
        precise float acc = -3.8100921e-08;
        acc = acc * t + 1.7111638e-07;
        acc = acc * t + (-7.3311561e-07);
        acc = acc * t + 3.0438450e-06;
        acc = acc * t + (-1.2235499e-05);
        acc = acc * t + 4.7450598e-05;
        acc = acc * t + (-1.7697075e-04);
        acc = acc * t + 6.3237722e-04;
        acc = acc * t + (-2.1551128e-03);
        acc = acc * t + 6.9645332e-03;
        acc = acc * t + (-2.1185835e-02);
        acc = acc * t + 6.0072509e-02;
        acc = acc * t + (-1.5661641e-01);
        acc = acc * t + 3.6782292e-01;
        precise float r = acc * exp(-(ax * ax));
        precise float res = (x > 0.0) ? (1.0 - r) : (r - 1.0);
        return res;
    } else {
        precise float t = (ax - 3.25) / 1.25;
        precise float acc = -2.7647522e-08;
        acc = acc * t + 1.0394577e-07;
        acc = acc * t + (-4.0000714e-07);
        acc = acc * t + 1.4550730e-06;
        acc = acc * t + (-5.1793146e-06);
        acc = acc * t + 1.8111276e-05;
        acc = acc * t + (-6.2011057e-05);
        acc = acc * t + 2.0759779e-04;
        acc = acc * t + (-6.7865773e-04);
        acc = acc * t + 2.1630971e-03;
        acc = acc * t + (-6.7099049e-03);
        acc = acc * t + 2.0214517e-02;
        acc = acc * t + (-5.8999253e-02);
        acc = acc * t + 1.6633535e-01;
        precise float r = acc * exp(-(ax * ax));
        precise float res = (x > 0.0) ? (1.0 - r) : (r - 1.0);
        return res;
    }
}

// `0.5 * x * (1.0 + erf(x / sqrt(2)))`, matching `infr_core::math::gelu_erf` (`ggml_gelu_erf`).
float gelu_erf_eval(float x) {
    precise float t = x * 0.7071067811865476;
    precise float e = 1.0 + infr_erf(t);
    precise float h = 0.5 * x;
    precise float y = h * e;
    return y;
}
#endif
