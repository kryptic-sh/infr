// Buffer-device-address (BDA) access to a weight by its 64-bit device address. Included by every
// kernel build that reads weights by device address rather than a bound SSBO. The address source is
// deliberately abstracted away: `w_addr` may be a resident weight's OWN VkDeviceAddress, or a
// pager-arena slot base (`arena_base + lut_slot * slot_bytes`) for the paged expert pool — both are
// just "the weight's 64-bit byte address", and the reader helpers below don't care which.
//
// Addressing by VkDeviceAddress (a buffer created with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS) rather
// than a bound SSBO lifts the maxStorageBufferRange cap (~4 GiB on RADV) that a single SSBO binding
// imposes: a per-role paged expert pool can hold as many experts as VRAM allows (higher hit rate,
// fewer PCIe page-ins), and a resident dense weight is reached without an ever-rebound descriptor.
// The host passes the base address split into two u32 push-constant fields (`arena_lo`/`arena_hi` —
// a uvec2 avoids the 8-byte push-constant alignment a uint64_t member would force).
//
// `w_addr` is set ONCE in main() to this weight's base byte address, e.g. a resident tensor:
//     w_addr = arena_base(lo, hi)
// or, for a paged expert slot, with the 64-bit slot multiply (which no arena size can overflow — the
// u32 element-space multiply it replaces was the original coherent-but-wrong bug at slot ≥ ~102 on
// Scout):
//     w_addr = arena_base(lo, hi) + uint64_t(lut_slot) * uint64_t(slot_bytes)
// `arena_word(wi)` then reads word `wi` off that base — the drop-in replacement for the old
// `nw[nw_base + wi]` SSBO read.
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ArenaWords { uint v[]; };

uint64_t w_addr = 0ul; // this weight's base byte address (set once in main: resident BDA or arena slot)

uint64_t arena_base(uint lo, uint hi) { return (uint64_t(hi) << 32) | uint64_t(lo); }
// Word read, shaped for the GLOBAL_LOAD saddr form: the byte offset is computed fully in 32-bit
// and added to the (wave-uniform) base pointer BEFORE the cast, and the deref index is the
// constant 0 — NIR then sees `iadd(uniform64, u2u64(divergent32))`, which ACO selects as a
// scalar-base global_load (64-bit base in SGPRs, one 32-bit VGPR offset). The former
// `ArenaWords(w_addr).v[wi]` promoted the index to 64-bit inside the deref, defeating saddr:
// every load materialized its own 64-bit VGPR address via a v_add_co/v_add_co_ci pair (measured
// ~1.5 carry-adds per load on the Q6K streamed warp GEMM — the 2.2x flag-on regression vs the
// descriptor-bound twin, which gets base+offset addressing for free from the SGPR descriptor).
// `w_addr` is wave-uniform by construction (push constants, or a LUT slot picked by workgroup id);
// no explicit uniformity hint is needed — this iadd shape alone gets saddr selected (a
// subgroupBroadcastFirst hint on w_addr was tried and measured a wash, so it was dropped).
#if defined(WREAD) && (WREAD == 1 || WREAD == 6)
// Experiment (Adreno 830): lane-uniform pointer, lane-varying index in the access chain.
#define WREAD_INDEXED
uint arena_word(uint wi) { return ArenaWords(w_addr).v[wi]; }
#else
uint arena_word(uint wi) {
    return ArenaWords(w_addr + uint64_t(wi << 2u)).v[0];
}
#endif

#if defined(NO_CLUSTERED) && !(defined(WREAD) && WREAD == 1)
// Adreno 830 (seen on the phone): with a lane-varying byte offset bo = k*18, the compiled
// `bo >> 2` came out one word short on lanes 2+ (lane 2 read byte 32 for 36, lane 3 byte 50 for
// 54), so every block stride that is not a multiple of 4 decoded garbage. Reading the byte at its
// own address needs no word index at all. native_decode.glsl uses this for rb() when present.
#extension GL_EXT_shader_8bit_storage : require
layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer ArenaBytes { uint8_t b[]; };
uint arena_byte(uint bo) { return uint(ArenaBytes(w_addr).b[bo]); }
#define HAVE_ARENA_BYTE
#if defined(WREAD) && WREAD == 6
// Experiment: word loads again, but the byte->word shift count is a runtime value the compiler
// cannot fold into the lane-varying product (gl_NumWorkGroups.x never reaches 2^31).
#define WSH2 (2u + (gl_NumWorkGroups.x >> 31u))
uint arena_wb(uint bo) { return ArenaWords(w_addr).v[bo >> WSH2]; }
uint arena_u32(uint bo) {
    uint wi = bo >> WSH2; uint s = (bo & 3u) << 3u;
    ArenaWords p = ArenaWords(w_addr);
    uint a = p.v[wi];
    if (s == 0u) { return a; }
    return (a >> s) | (p.v[wi + 1u] << (32u - s));
}
#define HAVE_ARENA_U32
#endif
#endif

// Wide 4-word read. The descriptor-bound twin's `nw[i]` array lets ACO's load/store vectorizer
// fuse four adjacent reads into one buffer_load_b128; the scalar `arena_word` above can't be fused
// (each call is a distinct ArenaW4(base+off).v[0] pointer, so the vectorizer can't prove adjacency)
// and lowers to four global_load_b32 — 4x the load instructions, which on the bandwidth/latency-
// bound decode GEMV was the whole streamed-vs-resident gap. Here the four v[0..3] are CONSTANT
// indices off ONE pointer, so the vectorizer fuses them into a global_load_b128, while the base is
// still built as `w_addr + (wbase<<2)` in 32-bit offset form (saddr scalar base, no v_add_co).
// Requires the word base to be dword-aligned (all Q6K ql/qh word offsets are); b128 needs only
// dword alignment on RDNA, matching buffer_reference_align.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ArenaW4 { uint v[4]; };
#ifdef WREAD_INDEXED
uvec4 arena_word4(uint wbase) {
    ArenaWords p = ArenaWords(w_addr);
    return uvec4(p.v[wbase], p.v[wbase + 1u], p.v[wbase + 2u], p.v[wbase + 3u]);
}
#else
uvec4 arena_word4(uint wbase) {
    ArenaW4 p = ArenaW4(w_addr + uint64_t(wbase << 2u));
    return uvec4(p.v[0], p.v[1], p.v[2], p.v[3]);
}
#endif
#define NW4(wbase) arena_word4(wbase)

// Wide 2-word read — the b64 twin of NW4, for formats whose natural fused unit is an 8-byte qs
// PAIR (the grid i-quants: IQ3_S/IQ3_XXS/IQ2_XS read two adjacent qs words per 32-elem sub-block).
// Same shape: two CONSTANT indices off ONE pointer fuse into a global_load_b64 with a saddr base,
// where two separate arena_word() calls stay two unfused global_load_b32.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ArenaW2 { uint v[2]; };
#ifdef WREAD_INDEXED
uvec2 arena_word2(uint wbase) {
    ArenaWords p = ArenaWords(w_addr);
    return uvec2(p.v[wbase], p.v[wbase + 1u]);
}
#else
uvec2 arena_word2(uint wbase) {
    ArenaW2 p = ArenaW2(w_addr + uint64_t(wbase << 2u));
    return uvec2(p.v[0], p.v[1]);
}
#endif
#define NW2(wbase) arena_word2(wbase)
