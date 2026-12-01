// The shift that turns a byte offset into a word index (and every other "shift by 2" in the
// byte-reading weight kernels). Qualcomm's shader compiler mis-simplifies a constant `>> 2` of a
// lane-varying product such as `block * 18`, so lanes past the first read the wrong weight word.
// Builds for that driver (-DNO_CLUSTERED, see wave64.glsl) take a shift count the compiler cannot
// see as constant: gl_NumWorkGroups.x never reaches 2^31, so it is always 2. Every other build
// keeps the literal.
#ifndef WORD_SHIFT_GLSL
#define WORD_SHIFT_GLSL
#ifdef NO_CLUSTERED
#define WORD_SHIFT (2u + (gl_NumWorkGroups.x >> 31u))
#else
#define WORD_SHIFT 2u
#endif
#endif
