/* Ring buffer & CMake quotient idioms (POPL 2027 Section 6.1). */
#include <stdint.h>

extern void scalpel_assert(int cond);
extern void scalpel_check_aligned(uint32_t addr, uint32_t align);
extern void scalpel_check_bounds(uint32_t idx, uint32_t limit);

uint32_t ring_write_clamped(uint32_t pos, uint32_t val) {
    uint32_t ring[32];
    uint32_t slot = (pos < 32u) ? pos : (pos & 31u);
    ring[slot] = val;
    return ring[slot];
}

uint32_t ring_write_mod_fallback(uint32_t pos, uint32_t val) {
    uint32_t ring[16];
    uint32_t slot = (pos < 16u) ? pos : (pos % 16u);
    ring[slot] = val;
    return ring[slot];
}

uint32_t cmake_quotient_zero(uint32_t n) {
    /* Section 6.1 CMake idiom: udiv(sub(x, 1), x) == 0 for any non-zero x! */
    uint32_t x = (n == 0u) ? 1u : n;
    uint32_t q = (x - 1u) / x;
    scalpel_check_bounds(q, 1u);
    return q;
}

uint32_t paired_slot_aligned(uint32_t idx) {
    uint32_t table[16];
    uint32_t bounded = (idx < 16u) ? idx : 0u;
    uint32_t even_slot = bounded & (bounded - 1u);
    scalpel_check_aligned(even_slot, 2u);
    table[even_slot] = idx;
    return table[even_slot];
}
