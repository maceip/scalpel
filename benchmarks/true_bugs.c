/* Intentional REAL vulnerabilities to verify 100% soundness (0 false negatives).
 * Every single check in this file MUST remain an alarm both before and after
 * SimplyTheBest lookup-table deployment.
 */
#include <stdint.h>

extern void scalpel_assert(int cond);
extern void scalpel_check_aligned(uint32_t addr, uint32_t align);

uint32_t bug_oob_off_by_one(uint32_t x, uint32_t v) {
    uint32_t buf[16];
    /* BUG: x <= 16 allows idx == 16, which is out of bounds for buf[16]! */
    uint32_t idx = (x <= 16u) ? x : 0u;
    buf[idx] = v;
    return buf[idx];
}

uint32_t bug_div_by_zero(uint32_t a, uint32_t b) {
    /* BUG: divisor can still be 0! */
    uint32_t d = (b == 0u) ? 0u : b;
    return a / d;
}

uint32_t bug_shift_ub_32(uint32_t word, uint32_t k) {
    /* BUG: off-by-one! k == 32 is UB for a 32-bit shift! */
    uint32_t s = (k <= 32u) ? k : 0u;
    return word << s;
}

uint32_t bug_insufficient_alignment(uint32_t x) {
    /* BUG: x - (x % 4) is only 4-byte aligned, NOT 8-byte aligned! */
    uint32_t a = x - (x % 4u);
    scalpel_check_aligned(a, 8u);
    return a;
}

uint32_t bug_false_assertion(uint32_t x) {
    /* BUG: x & (x - 1) is NOT always zero (e.g. x = 3 -> 2). */
    uint32_t cleared = x & (x - 1u);
    scalpel_assert(cleared == 0u);
    return cleared;
}
