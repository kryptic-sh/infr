#ifndef SAFE_TANH_GLSL
#define SAFE_TANH_GLSL
// `tanh` with its argument held to [-SAFE_TANH_MAX_ARG, SAFE_TANH_MAX_ARG], for every shader that
// takes a hyperbolic tangent (the GELU tanh approximation, the logit softcap).
//
// Why: Vulkan only requires `tanh` to be as accurate as (e^x - e^-x) / (e^x + e^-x), so a driver
// may compute it that way, and for a large argument e^x overflows in both the numerator and the
// denominator, and inf / inf is NaN; some drivers return NaN there instead of +-1. A large
// argument is therefore not one to hand the built-in.
// Known issue: docs/known-issues.md,
// "AMD's Windows driver returns NaN from `tanh` of a large argument".
//
// The clamp changes no result on a driver whose `tanh` is correct: in binary32, tanh(x) already
// rounds to exactly +-1.0 for |x| above about 9.01, so every argument past the limit gives the
// value the limit gives. `safe_tanh_saturates_like_tanh` holds that on a device.
const float SAFE_TANH_MAX_ARG = 10.0;

float safe_tanh(float x) {
    return tanh(clamp(x, -SAFE_TANH_MAX_ARG, SAFE_TANH_MAX_ARG));
}
#endif
