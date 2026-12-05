/* eBPF-style packet parser & bounds/shift/div-guard idioms (POPL 2027 Section 6.1). */
#include <stdint.h>

extern void scalpel_check_aligned(uint32_t addr, uint32_t align);
extern void scalpel_check_nonneg(int32_t val);

uint32_t read_packet_byte(uint32_t offset, uint32_t fill) {
    uint32_t packet_buf[64];
    /* ClamAV-style select clamp (Section 6.1): sequential select loses [0, 63]. */
    uint32_t idx = (offset < 64u) ? offset : 0u;
    packet_buf[idx] = fill;
    return packet_buf[idx];
}

int32_t clamp_nonneg_header_len(uint32_t raw_len) {
    /* Section 6.1 ClamAV nneg example: select(ult(x, 4), x, 0) has sign bit 0. */
    uint32_t small = (raw_len < 4u) ? raw_len : 0u;
    scalpel_check_nonneg((int32_t)small);
    return (int32_t)small;
}

uint32_t safe_mtu_segments(uint32_t pkt_len, uint32_t mtu) {
    /* Guarded divisor via select: sequential select merges 1 and Top -> Top. */
    uint32_t safe_mtu = (mtu == 0u) ? 1u : mtu;
    return pkt_len / safe_mtu;
}

uint32_t safe_bitfield_extract(uint32_t word, uint32_t shift) {
    /* Guarded shift amount via select: composite proves shift in [0, 31]. */
    uint32_t safe_shift = (shift < 32u) ? shift : 0u;
    return word >> safe_shift;
}

uint32_t aligned_ipv4_offset(uint32_t raw_off) {
    uint32_t off = raw_off - (raw_off % 4u);
    scalpel_check_aligned(off, 4u);
    return off;
}
