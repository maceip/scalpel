/* Allocator & memory alignment idioms (POPL 2027 Section 1.1 & Section 2). */
#include <stdint.h>

extern void scalpel_assert(int cond);
extern void scalpel_check_aligned(uint32_t addr, uint32_t align);

uint32_t align_down_mod8(uint32_t x) {
    /* Paper Section 2 headline pattern: x - (x % 8) has 3 trailing zero bits. */
    uint32_t aligned = x - (x % 8u);
    scalpel_check_aligned(aligned, 8u);
    return aligned;
}

uint32_t align_down_mod16(uint32_t x) {
    uint32_t aligned = x - (x % 16u);
    scalpel_check_aligned(aligned, 16u);
    return aligned;
}

uint32_t align_down_mask_sub(uint32_t x) {
    /* Sequential KnownBits loses the correlation between x and (x & 7). */
    uint32_t aligned = x - (x & 7u);
    scalpel_check_aligned(aligned, 8u);
    return aligned;
}

uint32_t align_down_xor_mask(uint32_t x) {
    /* Clearing low 3 bits via x ^ (x & 7): sequential KnownBits yields ???. */
    uint32_t aligned = x ^ (x & 7u);
    scalpel_check_aligned(aligned, 8u);
    return aligned;
}

uint32_t clear_lowest_set_bit_even(uint32_t x) {
    /* Paper Section 1.1 motivating idiom: x & (x - 1) is always even (2-byte aligned). */
    uint32_t cleared = x & (x - 1u);
    scalpel_check_aligned(cleared, 2u);
    return cleared;
}

uint32_t align_up_mod16(uint32_t x) {
    uint32_t y = x + 15u;
    uint32_t aligned = y - (y % 16u);
    scalpel_check_aligned(aligned, 16u);
    return aligned;
}
