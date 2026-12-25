// EXL3 (ExLlamaV3) trellis decode shared by exl3_dequant.comp and exl3_mmv.comp, written from
// ExLlamaV3's own sources (tests/testlib/trellis.py and the CUDA kernels `codebook.cuh` and
// `exl3_dq.cuh`, <https://github.com/turboderp-org/exllamav3>), which are MIT licensed. Their
// notice, which asks to travel where the code lands, is:
//
//   MIT License
//
//   Copyright (c) 2025 Turboderp
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
//
// Includes `native_weight_addr.glsl`: the stored int16 trellis tensor is read by 64-bit device
// address (`w_addr`, set once in `main()` via `arena_base(pc.arena_lo, pc.arena_hi)`) as
// little-endian 32-bit words, `[in / 16, out / 16]` tiles of `8 * bits` words each. Only u32 and
// f32 arithmetic is used: no shaderFloat16, no shaderInt16. The host twin is
// `infr_gguf::exl3` (`unpack_tile`, `codebook_3inst`).
#ifndef EXL3_GLSL
#define EXL3_GLSL

#include "native_weight_addr.glsl"

// The 3inst codebook's affine hash and masks (`INST3_*` of exl3.rs).
const uint EXL3_MUL = 89226354u;
const uint EXL3_ADD = 64248484u;
const uint EXL3_MASK = 0x8FFF8FFFu;
const uint EXL3_XOR = 0x3B603B60u;

// The 16-bit window of ring position `i` (0..255) of the tile whose words start at `base`: the 16
// ring bits ending `bits` further on per position, MSB first, wrapping at the end of the ring
// (tail-biting). The ring is `256 * bits` bits, ring bit 0 the MSB of its first word. A window
// spans two words at most, and the second wraps to the first at the ring's end.
uint exl3_window(uint base, uint i, uint bits) {
    uint ring = 256u * bits;
    uint start = ((i + 1u) * bits + ring - 16u) % ring;
    uint word = start >> 5;
    uint off = start & 31u;
    uint hi = arena_word(base + word);
    if (off <= 16u) {
        return (hi >> (16u - off)) & 0xFFFFu;
    }
    uint next = word + 1u == 8u * bits ? 0u : word + 1u;
    uint lo = arena_word(base + next);
    return ((hi << (off - 16u)) | (lo >> (48u - off))) & 0xFFFFu;
}

// A normal fp16 bit pattern widened to f32 by integer bit manipulation (rebias the exponent,
// shift the mantissa). Subnormals, infinities and NaNs are not handled: the masks of the codebook
// keep the exponent field between 12 and 15, which is all this is called on.
float exl3_f16_normal_to_f32(uint h) {
    return uintBitsToFloat(((h & 0x8000u) << 16) | (((h & 0x7FFFu) << 13) + (112u << 23)));
}

// An f32 rounded to fp16, to nearest even, in integer arithmetic (`packHalf2x16` narrows however
// the implementation likes). Valid for zero and for magnitudes in the normal fp16 range below the
// overflow threshold, which every sum `exl3_codebook_f16` forms lies in.
uint exl3_f32_to_f16_rne(float v) {
    uint u = floatBitsToUint(v);
    uint sign = (u >> 16) & 0x8000u;
    uint a = u & 0x7FFFFFFFu;
    if (a == 0u) {
        return sign;
    }
    // Rebias to the fp16 exponent, then round the 13 dropped bits: add just under half plus the
    // kept lsb, so a tie goes to the even neighbour. A carry out of the mantissa lands in the
    // exponent, which is the right result.
    uint t = a - (112u << 23);
    t += 0xFFFu + ((t >> 13) & 1u);
    return sign | (t >> 13);
}

// The fp16 bit pattern of 3inst codeword `idx`: the hash gives two fp16 patterns, whose sum, rounded
// once to fp16, is the value (`__hadd` in `codebook.cuh`). The masks keep each half's exponent
// field in 12..15, so each is a multiple of 2^-13 below 2, and their f32 sum is exact (a span of
// well under 24 bits): the only rounding is the one to fp16 below, as on the host.
uint exl3_codebook_f16(uint idx) {
    uint h = (idx * EXL3_MUL + EXL3_ADD);
    h = (h & EXL3_MASK) ^ EXL3_XOR;
    precise float s = exl3_f16_normal_to_f32(h & 0xFFFFu) + exl3_f16_normal_to_f32(h >> 16);
    return exl3_f32_to_f16_rne(s);
}

#endif
