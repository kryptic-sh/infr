// Half-float ceiling and two-code remainder helpers shared by `quant_q8.comp` (`-DHI` / `-DLO`)
// and the fused two-code `*_q8_lo` producers (`-DQ8 -DACT_LO`).

// The least value f16 holds exactly at or above a non-negative `x`: a multiple of 2^-24 in the
// subnormal range, else `x` with the 13 mantissa bits f16 lacks rounded up. `x` past f16's
// largest finite value (65504), and NaN, come back unchanged: rounding those bits up would carry
// into the sign of a NaN and give inf for a value f16 rounds down to 65504.
float f16_ceil(float x) {
    if (!(x <= 65504.0)) {
        return x;
    }
    if (x < 6.103515625e-05) {
        return ceil(x * 16777216.0) / 16777216.0;
    }
    return uintBitsToFloat((floatBitsToUint(x) + 0x1FFFu) & ~0x1FFFu);
}

// The scale a consumer reads for a non-negative `x`, rounded up to a value f16 holds
// (`f16_ceil`), so every code rounds against what is read; past 65504 f16's own rounding decides,
// as for the plain build's scale: 65504 below 65520, inf (left as `x`) from there.
float f16_read_ceil(float x) {
    return (x > 65504.0 && x < 65520.0) ? 65504.0 : f16_ceil(x);
}

#ifdef ACT_LO
// First-code quantization remainder `v - float(q) * dread`, isolated in a function so `precise`
// keeps `NoContraction` on the subtraction without propagating backward into how a fused
// producer computes `v`.
float quant_lo_rem(float v, int q, float dread) {
    precise float r = v - float(q) * dread;
    return r;
}
#endif
