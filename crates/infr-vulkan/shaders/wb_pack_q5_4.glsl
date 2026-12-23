// Pack 4 Q5_0 nibbles (in the low 4 bits of each byte of `n4`) and their inverted 5th bits
// (`inv_h4` = (~qh >> shift) & 0xF) into 4 centered signed-int8 bytes (`(nib | (h << 4)) - 16`):
// bit4==1 -> 0x00|nib, bit4==0 (inv==1) -> 0xF0|nib.
#ifndef WB_PACK_Q5_4_GLSL
#define WB_PACK_Q5_4_GLSL
uint wb_pack_q5_4(uint n4, uint inv_h4) {
    uint sign_hi = ((inv_h4 * 0x02040810u) & 0x10101010u) * 0x0Fu;
    return n4 | sign_hi;
}
#endif
