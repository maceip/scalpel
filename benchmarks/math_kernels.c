/* Math kernel clamping, non-zero divisor guards, and bounded LUT lookups. */
#include <stdint.h>

extern void scalpel_check_bounds(uint32_t idx, uint32_t limit);
extern void scalpel_check_aligned(uint32_t addr, uint32_t align);

uint32_t clamped_lut_16(uint32_t x, uint32_t v) {
    uint32_t lut[16];
    uint32_t idx = (x <= 15u) ? x : 15u;
    lut[idx] = v;
    return lut[idx];
}

uint32_t nonzero_step_divide(uint32_t total, uint32_t step) {
    uint32_t d = (step != 0u) ? step : 4u;
    return total / d;
}

uint32_t clamped_shift_right(uint32_t x, uint32_t k) {
    uint32_t s = (k <= 31u) ? k : 31u;
    return x >> s;
}

uint32_t stride_align_4(uint32_t n) {
    uint32_t a = n ^ (n & 3u);
    scalpel_check_aligned(a, 4u);
    return a;
}

uint32_t upper_clamped_index(uint32_t i) {
    uint32_t safe_i = (i >= 64u) ? 63u : i;
    scalpel_check_bounds(safe_i, 64u);
    return safe_i;
}
