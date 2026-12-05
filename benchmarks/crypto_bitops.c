/* Bit-manipulation, lookup-table indexing, and overflow-free idioms. */
#include <stdint.h>

extern void scalpel_check_aligned(uint32_t addr, uint32_t align);
extern void scalpel_check_no_uoverflow_add(uint32_t a, uint32_t b);

uint32_t sbox_lookup(uint32_t key, uint32_t val) {
    uint32_t sbox[256];
    uint32_t idx = (key < 256u) ? key : (key & 255u);
    sbox[idx] = val;
    return sbox[idx];
}

uint32_t safe_rotate_left(uint32_t word, uint32_t rot) {
    uint32_t r = (rot < 32u) ? rot : (rot & 31u);
    uint32_t inv = (32u - r) & 31u;
    return (word << r) | (word >> inv);
}

uint32_t safe_modulo_guard(uint32_t x, uint32_t mod) {
    uint32_t m = (mod == 0u) ? 16u : mod;
    return x % m;
}

uint32_t masked_word_align(uint32_t ptr_off) {
    uint32_t aligned = ptr_off - (ptr_off & 31u);
    scalpel_check_aligned(aligned, 32u);
    return aligned;
}
