"""Sound built-in per-instruction abstract transformers (baseline analyzer).

Implements per-instruction abstract transformers for KnownBits, UConstRange,
and SConstRange (analogous to LLVM's per-instruction ComputeKnownBits /
ConstantRange rules in Figure 2, without hand-coded multi-instruction idioms),
plus `eval_sequential_base` so synthesis and pruning evaluate against the exact
baseline transformer deployed at runtime.
"""

from __future__ import annotations

from .domains import (
    DomainKind,
    DomainVal,
    KnownBits,
    SConstRange,
    UConstRange,
    bitmask,
    signed_max,
    signed_min,
    to_unsigned,
)
from .ir import NodeType, Op, Pattern, eval_concrete_op, op_result_type


def _kb_add_carry(a: KnownBits, b: KnownBits, carry_in: int) -> KnownBits:
    """Sound KnownBits carry-propagating adder (a + b + carry_in)."""
    w = a.width
    c_min = carry_in
    c_max = carry_in
    zeros = 0
    ones = 0
    for i in range(w):
        am0 = (a.ones >> i) & 1
        am1 = 0 if ((a.zeros >> i) & 1) else 1
        bm0 = (b.ones >> i) & 1
        bm1 = 0 if ((b.zeros >> i) & 1) else 1
        s_min = am0 + bm0 + c_min
        s_max = am1 + bm1 + c_max
        if s_min == s_max:
            if s_min & 1:
                ones |= 1 << i
            else:
                zeros |= 1 << i
        c_min = s_min >> 1
        c_max = s_max >> 1
    return KnownBits(w, zeros, ones)


def _trunc_sdiv(sa: int, sb: int) -> int:
    q = int(abs(sa) // abs(sb))
    return -q if ((sa < 0) ^ (sb < 0)) else q


def _eval_kb_op(op: Op, args: tuple[KnownBits, ...], width: int) -> KnownBits:
    out_w = 1 if op_result_type(op) is NodeType.BOOL else width
    if any(a.is_bottom for a in args):
        return KnownBits.bottom(out_w)

    const_vals = [a.constant_value for a in args]
    if all(v is not None for v in const_vals):
        c_args = tuple(v for v in const_vals if v is not None)
        res = eval_concrete_op(op, c_args, width)
        if res is None:
            return KnownBits.bottom(out_w)
        return KnownBits.constant(out_w, res)

    m = bitmask(width)

    if op is Op.AND:
        a, b = args
        return KnownBits(width, a.zeros | b.zeros, a.ones & b.ones)

    if op in (Op.OR, Op.OR_DISJOINT):
        a, b = args
        if op is Op.OR_DISJOINT and (a.ones & b.ones):
            return KnownBits.bottom(width)
        return KnownBits(width, a.zeros & b.zeros, a.ones | b.ones)

    if op is Op.XOR:
        a, b = args
        z = (a.zeros & b.zeros) | (a.ones & b.ones)
        o = (a.zeros & b.ones) | (a.ones & b.zeros)
        return KnownBits(width, z, o)

    if op is Op.NOT:
        a = args[0]
        return KnownBits(width, a.ones, a.zeros)

    if op is Op.NEG:
        a = args[0]
        return _kb_add_carry(KnownBits(width, a.ones, a.zeros), KnownBits.constant(width, 0), 1)

    if op in (Op.ADD, Op.ADD_NSW, Op.ADD_NUW, Op.ADD_NSW_NUW):
        a, b = args
        return _kb_add_carry(a, b, 0)

    if op in (Op.SUB, Op.SUB_NSW, Op.SUB_NUW, Op.SUB_NSW_NUW):
        a, b = args
        return _kb_add_carry(a, KnownBits(width, b.ones, b.zeros), 1)

    if op in (Op.MUL, Op.MUL_NSW, Op.MUL_NUW, Op.MUL_NSW_NUW):
        a, b = args
        tz = min(width, a.count_trailing_zeros() + b.count_trailing_zeros())
        zeros = (1 << tz) - 1 if tz > 0 else 0
        ones = 1 if ((a.ones & 1) and (b.ones & 1)) else 0
        return KnownBits(width, zeros, ones)

    if op in (Op.UDIV, Op.UDIV_EXACT):
        a, b = args
        if b.is_zero:
            return KnownBits.bottom(width)
        a_max = (~a.zeros) & m
        b_min = max(1, b.ones)
        q_max = a_max // b_min
        lz = width - q_max.bit_length() if q_max > 0 else width
        zeros = m ^ ((1 << (width - lz)) - 1) if lz > 0 else 0
        return KnownBits(width, zeros, 0)

    if op in (Op.SDIV, Op.SDIV_EXACT):
        a, b = args
        if b.is_zero:
            return KnownBits.bottom(width)
        if a.is_non_negative and b.is_non_negative:
            a_max = (~a.zeros) & m
            b_min = max(1, b.ones)
            q_max = a_max // b_min
            lz = width - q_max.bit_length() if q_max > 0 else width
            zeros = m ^ ((1 << (width - lz)) - 1) if lz > 0 else 0
            return KnownBits(width, zeros | (1 << (width - 1)), 0)
        return KnownBits.top(width)

    if op is Op.UREM:
        a, b = args
        if b.is_zero:
            return KnownBits.bottom(width)
        a_max = (~a.zeros) & m
        b_max = (~b.zeros) & m
        r_max = min(a_max, max(0, b_max - 1))
        lz = width - r_max.bit_length() if r_max > 0 else width
        hi_zeros = m ^ ((1 << (width - lz)) - 1) if lz > 0 else 0
        b_tz = b.count_trailing_zeros()
        low_preserve = (1 << b_tz) - 1 if b_tz > 0 else 0
        return KnownBits(width, hi_zeros | (a.zeros & low_preserve), a.ones & low_preserve)

    if op is Op.SREM:
        a, b = args
        if b.is_zero:
            return KnownBits.bottom(width)
        # Since r = a - trunc_div(a, b) * b, modulo 2^tz(b) we have r ≡ a (mod 2^tz(b))!
        b_tz = b.count_trailing_zeros()
        low_preserve = (1 << b_tz) - 1 if b_tz > 0 else 0
        sign_zero = (1 << (width - 1)) if a.is_non_negative else 0
        return KnownBits(width, (a.zeros & low_preserve) | sign_zero, a.ones & low_preserve)

    if op in (Op.SHL, Op.SHL_NSW, Op.SHL_NUW, Op.SHL_NSW_NUW):
        a, b = args
        b_cv = b.constant_value
        if b_cv is not None:
            if b_cv >= width:
                return KnownBits.bottom(width)
            zeros = ((a.zeros << b_cv) | ((1 << b_cv) - 1)) & m
            ones = (a.ones << b_cv) & m
            return KnownBits(width, zeros, ones)
        min_sh = b.ones
        if min_sh >= width:
            return KnownBits.bottom(width)
        lo_zeros = (1 << min_sh) - 1 if min_sh > 0 else 0
        return KnownBits(width, lo_zeros, 0)

    if op in (Op.LSHR, Op.LSHR_EXACT):
        a, b = args
        b_cv = b.constant_value
        if b_cv is not None:
            if b_cv >= width:
                return KnownBits.bottom(width)
            hi_zeros = m ^ ((1 << (width - b_cv)) - 1) if b_cv > 0 else 0
            zeros = (a.zeros >> b_cv) | hi_zeros
            ones = a.ones >> b_cv
            return KnownBits(width, zeros, ones)
        min_sh = b.ones
        if min_sh >= width:
            return KnownBits.bottom(width)
        hi_zeros = m ^ ((1 << (width - min_sh)) - 1) if min_sh > 0 else 0
        return KnownBits(width, hi_zeros, 0)

    if op in (Op.ASHR, Op.ASHR_EXACT):
        a, b = args
        b_cv = b.constant_value
        if b_cv is not None:
            if b_cv >= width:
                return KnownBits.bottom(width)
            hi_mask = m ^ ((1 << (width - b_cv)) - 1) if b_cv > 0 else 0
            zeros = a.zeros >> b_cv
            ones = a.ones >> b_cv
            if a.is_non_negative:
                zeros |= hi_mask
            elif a.is_negative:
                ones |= hi_mask
            return KnownBits(width, zeros, ones)
        min_sh = b.ones
        if min_sh >= width:
            return KnownBits.bottom(width)
        sign_and_shifted = (1 << (width - 1)) | (
            (m ^ ((1 << (width - min_sh)) - 1)) if min_sh > 0 else 0
        )
        if a.is_non_negative:
            return KnownBits(width, sign_and_shifted, 0)
        if a.is_negative:
            return KnownBits(width, 0, sign_and_shifted)
        return KnownBits.top(width)

    if op is Op.SELECT:
        c, t, f = args
        c_cv = c.constant_value
        if c_cv is not None:
            return t if c_cv == 1 else f
        return t.join(f)

    if op is Op.ZEXT:
        c = args[0]
        hi_zeros = m ^ 1
        return KnownBits(width, hi_zeros | (c.zeros & 1), c.ones & 1)

    if op is Op.SEXT:
        c = args[0]
        c_cv = c.constant_value
        if c_cv is not None:
            return KnownBits.constant(width, m if c_cv == 1 else 0)
        return KnownBits.top(width)

    if op is Op.TRUNC:
        a = args[0]
        return KnownBits(1, a.zeros & 1, a.ones & 1)

    if op in (Op.ABS, Op.ABS_NSW):
        a = args[0]
        if a.is_non_negative:
            return a
        if op is Op.ABS_NSW:
            # INT_MIN is poison in ABS_NSW, so sign bit is guaranteed 0!
            tz = a.count_trailing_zeros()
            lo_z = (1 << tz) - 1 if tz > 0 else 0
            if a.is_negative:
                neg = _eval_kb_op(Op.NEG, (a,), width)
                sign_bit = 1 << (width - 1)
                return KnownBits(width, neg.zeros | sign_bit | lo_z, neg.ones & ~sign_bit)
            return KnownBits(width, (1 << (width - 1)) | lo_z, 0)
        if a.is_negative:
            return _eval_kb_op(Op.NEG, (a,), width)
        tz = a.count_trailing_zeros()
        return KnownBits(width, (1 << tz) - 1 if tz > 0 else 0, 0)

    if op in (Op.UMIN, Op.UMAX, Op.SMIN, Op.SMAX):
        a, b = args
        return a.join(b)

    if op in (
        Op.ICMP_EQ, Op.ICMP_NE,
        Op.ICMP_ULT, Op.ICMP_ULE, Op.ICMP_UGT, Op.ICMP_UGE,
        Op.ICMP_SLT, Op.ICMP_SLE, Op.ICMP_SGT, Op.ICMP_SGE,
    ):
        a, b = args
        if op is Op.ICMP_EQ:
            if (a.zeros & b.ones) or (a.ones & b.zeros):
                return KnownBits.constant(1, 0)
            return KnownBits.top(1)
        if op is Op.ICMP_NE:
            if (a.zeros & b.ones) or (a.ones & b.zeros):
                return KnownBits.constant(1, 1)
            return KnownBits.top(1)
        if op in (Op.ICMP_ULT, Op.ICMP_ULE, Op.ICMP_UGT, Op.ICMP_UGE):
            a_umin, a_umax = a.ones, (~a.zeros) & m
            b_umin, b_umax = b.ones, (~b.zeros) & m
            if op is Op.ICMP_ULT:
                if a_umax < b_umin:
                    return KnownBits.constant(1, 1)
                if a_umin >= b_umax:
                    return KnownBits.constant(1, 0)
            elif op is Op.ICMP_ULE:
                if a_umax <= b_umin:
                    return KnownBits.constant(1, 1)
                if a_umin > b_umax:
                    return KnownBits.constant(1, 0)
            elif op is Op.ICMP_UGT:
                if a_umin > b_umax:
                    return KnownBits.constant(1, 1)
                if a_umax <= b_umin:
                    return KnownBits.constant(1, 0)
            elif op is Op.ICMP_UGE:
                if a_umin >= b_umax:
                    return KnownBits.constant(1, 1)
                if a_umax < b_umin:
                    return KnownBits.constant(1, 0)
            return KnownBits.top(1)

        # Signed comparisons via exact signed projection of KnownBits
        a_smin, a_smax = _kb_signed_bounds(a)
        b_smin, b_smax = _kb_signed_bounds(b)
        if op is Op.ICMP_SLT:
            if a_smax < b_smin:
                return KnownBits.constant(1, 1)
            if a_smin >= b_smax:
                return KnownBits.constant(1, 0)
        elif op is Op.ICMP_SLE:
            if a_smax <= b_smin:
                return KnownBits.constant(1, 1)
            if a_smin > b_smax:
                return KnownBits.constant(1, 0)
        elif op is Op.ICMP_SGT:
            if a_smin > b_smax:
                return KnownBits.constant(1, 1)
            if a_smax <= b_smin:
                return KnownBits.constant(1, 0)
        elif op is Op.ICMP_SGE:
            if a_smin >= b_smax:
                return KnownBits.constant(1, 1)
            if a_smax < b_smin:
                return KnownBits.constant(1, 0)
        return KnownBits.top(1)

    return KnownBits.top(out_w)


def _kb_signed_bounds(kb: KnownBits) -> tuple[int, int]:
    """Exact (smin, smax) signed bounds of non-bottom KnownBits."""
    w = kb.width
    m = bitmask(w)
    sign_mask = 1 << (w - 1)
    if (kb.zeros & sign_mask) or (kb.ones & sign_mask):
        lo_u = kb.ones
        hi_u = (~kb.zeros) & m
    else:
        lo_u = kb.ones | sign_mask
        hi_u = ((~kb.zeros) & m) & (~sign_mask)
    lo_s = lo_u - (1 << w) if (lo_u & sign_mask) else lo_u
    hi_s = hi_u - (1 << w) if (hi_u & sign_mask) else hi_u
    return lo_s, hi_s


def _eval_ucr_op(op: Op, args: tuple[UConstRange, ...], width: int) -> UConstRange:
    out_w = 1 if op_result_type(op) is NodeType.BOOL else width
    if any(a.is_bottom for a in args):
        return UConstRange.bottom(out_w)

    const_vals = [a.constant_value for a in args]
    if all(v is not None for v in const_vals):
        c_args = tuple(v for v in const_vals if v is not None)
        res = eval_concrete_op(op, c_args, width)
        if res is None:
            return UConstRange.bottom(out_w)
        return UConstRange.constant(out_w, res)

    m = bitmask(width)

    if op in (Op.ADD, Op.ADD_NSW, Op.ADD_NUW, Op.ADD_NSW_NUW):
        a, b = args
        lo = a.lo + b.lo
        hi = a.hi + b.hi
        if op in (Op.ADD_NUW, Op.ADD_NSW_NUW):
            if lo > m:
                return UConstRange.bottom(width)
            return UConstRange(width, lo, min(hi, m))
        if hi <= m:
            return UConstRange(width, lo, hi)
        if lo > m:
            return UConstRange(width, lo - (m + 1), hi - (m + 1))
        return UConstRange.top(width)

    if op in (Op.SUB, Op.SUB_NSW, Op.SUB_NUW, Op.SUB_NSW_NUW):
        a, b = args
        if op in (Op.SUB_NUW, Op.SUB_NSW_NUW):
            if a.hi < b.lo:
                return UConstRange.bottom(width)
            return UConstRange(width, max(0, a.lo - b.hi), a.hi - b.lo)
        if a.lo >= b.hi:
            return UConstRange(width, a.lo - b.hi, a.hi - b.lo)
        if a.hi < b.lo:
            return UConstRange(width, (a.lo - b.hi) & m, (a.hi - b.lo) & m)
        return UConstRange.top(width)

    if op in (Op.MUL, Op.MUL_NSW, Op.MUL_NUW, Op.MUL_NSW_NUW):
        a, b = args
        lo = a.lo * b.lo
        hi = a.hi * b.hi
        if op in (Op.MUL_NUW, Op.MUL_NSW_NUW):
            if lo > m:
                return UConstRange.bottom(width)
            return UConstRange(width, lo, min(hi, m))
        if hi <= m:
            return UConstRange(width, lo, hi)
        return UConstRange.top(width)

    if op in (Op.UDIV, Op.UDIV_EXACT):
        a, b = args
        if b.hi == 0:
            return UConstRange.bottom(width)
        b_lo = max(1, b.lo)
        return UConstRange(width, a.lo // b.hi, a.hi // b_lo)

    if op is Op.UREM:
        a, b = args
        if b.hi == 0:
            return UConstRange.bottom(width)
        if a.hi < b.lo:
            return a
        return UConstRange(width, 0, min(a.hi, b.hi - 1))

    if op is Op.AND:
        a, b = args
        return UConstRange(width, 0, min(a.hi, b.hi))

    if op in (Op.OR, Op.OR_DISJOINT):
        a, b = args
        hi_bits = max(a.hi, b.hi).bit_length()
        hi_ub = ((1 << hi_bits) - 1) if hi_bits > 0 else 0
        return UConstRange(width, max(a.lo, b.lo), min(m, hi_ub))

    if op is Op.XOR:
        a, b = args
        hi_bits = max(a.hi, b.hi).bit_length()
        hi_ub = ((1 << hi_bits) - 1) if hi_bits > 0 else 0
        return UConstRange(width, 0, min(m, hi_ub))

    if op is Op.NOT:
        a = args[0]
        return UConstRange(width, m - a.hi, m - a.lo)

    if op in (Op.SHL, Op.SHL_NSW, Op.SHL_NUW, Op.SHL_NSW_NUW):
        a, b = args
        if b.lo >= width:
            return UConstRange.bottom(width)
        b_hi = min(b.hi, width - 1)
        if op in (Op.SHL_NUW, Op.SHL_NSW_NUW):
            lo = a.lo << b.lo
            if lo > m:
                return UConstRange.bottom(width)
            return UConstRange(width, lo, min(m, a.hi << b_hi))
        if (a.hi << b_hi) <= m:
            return UConstRange(width, a.lo << b.lo, a.hi << b_hi)
        return UConstRange.top(width)

    if op in (Op.LSHR, Op.LSHR_EXACT):
        a, b = args
        if b.lo >= width:
            return UConstRange.bottom(width)
        b_hi = min(b.hi, width - 1)
        return UConstRange(width, a.lo >> b_hi, a.hi >> b.lo)

    if op in (Op.ASHR, Op.ASHR_EXACT):
        a, b = args
        if b.lo >= width:
            return UConstRange.bottom(width)
        b_hi = min(b.hi, width - 1)
        if a.hi < (1 << (width - 1)):
            return UConstRange(width, a.lo >> b_hi, a.hi >> b.lo)
        return UConstRange.top(width)

    if op in (Op.ABS, Op.ABS_NSW):
        a = args[0]
        sign_bit = 1 << (width - 1)
        if a.hi < sign_bit:
            return a
        if op is Op.ABS_NSW:
            if a.lo == sign_bit and a.hi == sign_bit:
                return UConstRange.bottom(width)
            return UConstRange(width, 0, sign_bit - 1)
        return UConstRange.top(width)

    if op is Op.UMIN:
        a, b = args
        return UConstRange(width, min(a.lo, b.lo), min(a.hi, b.hi))

    if op is Op.UMAX:
        a, b = args
        return UConstRange(width, max(a.lo, b.lo), max(a.hi, b.hi))

    if op is Op.SELECT:
        c, t, f = args
        c_cv = c.constant_value
        if c_cv is not None:
            return t if c_cv == 1 else f
        return t.join(f)

    if op is Op.ZEXT:
        c = args[0]
        return UConstRange(width, c.lo, c.hi)

    if op is Op.SEXT:
        c = args[0]
        if c.is_constant:
            return UConstRange.constant(width, m if c.lo == 1 else 0)
        return UConstRange.top(width)

    if op is Op.TRUNC:
        a = args[0]
        if a.is_constant:
            return UConstRange.constant(1, a.lo & 1)
        return UConstRange.top(1)

    if op is Op.ICMP_EQ:
        a, b = args
        if a.hi < b.lo or b.hi < a.lo:
            return UConstRange.constant(1, 0)
        return UConstRange.top(1)
    if op is Op.ICMP_NE:
        a, b = args
        if a.hi < b.lo or b.hi < a.lo:
            return UConstRange.constant(1, 1)
        return UConstRange.top(1)
    if op is Op.ICMP_ULT:
        a, b = args
        if a.hi < b.lo:
            return UConstRange.constant(1, 1)
        if a.lo >= b.hi:
            return UConstRange.constant(1, 0)
        return UConstRange.top(1)
    if op is Op.ICMP_ULE:
        a, b = args
        if a.hi <= b.lo:
            return UConstRange.constant(1, 1)
        if a.lo > b.hi:
            return UConstRange.constant(1, 0)
        return UConstRange.top(1)
    if op is Op.ICMP_UGT:
        a, b = args
        if a.lo > b.hi:
            return UConstRange.constant(1, 1)
        if a.hi <= b.lo:
            return UConstRange.constant(1, 0)
        return UConstRange.top(1)
    if op is Op.ICMP_UGE:
        a, b = args
        if a.lo >= b.hi:
            return UConstRange.constant(1, 1)
        if a.hi < b.lo:
            return UConstRange.constant(1, 0)
        return UConstRange.top(1)

    return UConstRange.top(out_w)


def _eval_scr_op(op: Op, args: tuple[SConstRange, ...], width: int) -> SConstRange:
    out_w = 1 if op_result_type(op) is NodeType.BOOL else width
    if any(a.is_bottom for a in args):
        return SConstRange.bottom(out_w)

    const_vals = [a.constant_value for a in args]
    if all(v is not None for v in const_vals):
        c_args = tuple(v for v in const_vals if v is not None)
        res = eval_concrete_op(op, c_args, width)
        if res is None:
            return SConstRange.bottom(out_w)
        return SConstRange.constant(out_w, res)

    smin = signed_min(width)
    smax = signed_max(width)

    if op in (Op.ADD, Op.ADD_NSW, Op.ADD_NUW, Op.ADD_NSW_NUW):
        a, b = args
        lo = a.lo + b.lo
        hi = a.hi + b.hi
        if op in (Op.ADD_NSW, Op.ADD_NSW_NUW):
            if hi < smin or lo > smax:
                return SConstRange.bottom(width)
            return SConstRange(width, max(smin, lo), min(smax, hi))
        if smin <= lo and hi <= smax:
            return SConstRange(width, lo, hi)
        return SConstRange.top(width)

    if op in (Op.SUB, Op.SUB_NSW, Op.SUB_NUW, Op.SUB_NSW_NUW):
        a, b = args
        lo = a.lo - b.hi
        hi = a.hi - b.lo
        if op in (Op.SUB_NSW, Op.SUB_NSW_NUW):
            if hi < smin or lo > smax:
                return SConstRange.bottom(width)
            return SConstRange(width, max(smin, lo), min(smax, hi))
        if smin <= lo and hi <= smax:
            return SConstRange(width, lo, hi)
        return SConstRange.top(width)

    if op in (Op.MUL, Op.MUL_NSW, Op.MUL_NUW, Op.MUL_NSW_NUW):
        a, b = args
        prods = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi]
        lo, hi = min(prods), max(prods)
        if op in (Op.MUL_NSW, Op.MUL_NSW_NUW):
            if hi < smin or lo > smax:
                return SConstRange.bottom(width)
            return SConstRange(width, max(smin, lo), min(smax, hi))
        if smin <= lo and hi <= smax:
            return SConstRange(width, lo, hi)
        return SConstRange.top(width)

    if op in (Op.SDIV, Op.SDIV_EXACT):
        a, b = args
        if b.lo == 0 and b.hi == 0:
            return SConstRange.bottom(width)
        if b.lo > 0 or b.hi < 0:
            # Exclude poison INT_MIN / -1
            if a.lo == smin and b.lo <= -1 <= b.hi:
                if a.hi == smin and b.lo == -1 and b.hi == -1:
                    return SConstRange.bottom(width)
                return SConstRange.top(width)
            corners = [
                _trunc_sdiv(a.lo, b.lo),
                _trunc_sdiv(a.lo, b.hi),
                _trunc_sdiv(a.hi, b.lo),
                _trunc_sdiv(a.hi, b.hi),
            ]
            return SConstRange(width, min(corners), max(corners))
        return SConstRange.top(width)

    if op in (Op.UDIV, Op.UDIV_EXACT):
        a, b = args
        if b.lo == 0 and b.hi == 0:
            return SConstRange.bottom(width)
        if a.lo >= 0 and b.lo >= 1:
            return SConstRange(width, a.lo // b.hi, a.hi // b.lo)
        return SConstRange.top(width)

    if op is Op.UREM:
        a, b = args
        if b.lo == 0 and b.hi == 0:
            return SConstRange.bottom(width)
        if a.lo >= 0 and b.lo >= 1:
            return SConstRange(width, 0, min(a.hi, b.hi - 1))
        return SConstRange.top(width)

    if op is Op.SREM:
        a, b = args
        if b.lo == 0 and b.hi == 0:
            return SConstRange.bottom(width)
        if b.lo > smin:
            max_mag = max(abs(b.lo), abs(b.hi))
            if max_mag >= 1:
                bound = max_mag - 1
                if a.lo >= 0:
                    return SConstRange(width, 0, min(a.hi, bound))
                if a.hi <= 0 and a.lo > smin:
                    return SConstRange(width, max(a.lo, -bound), 0)
                return SConstRange(width, -bound, bound)
        return SConstRange.top(width)

    if op is Op.AND:
        a, b = args
        if a.lo >= 0 and b.lo >= 0:
            return SConstRange(width, 0, min(a.hi, b.hi))
        if a.lo >= 0:
            return SConstRange(width, 0, a.hi)
        if b.lo >= 0:
            return SConstRange(width, 0, b.hi)
        return SConstRange.top(width)

    if op is Op.NEG:
        a = args[0]
        if a.lo > smin:
            return SConstRange(width, -a.hi, -a.lo)
        return SConstRange.top(width)

    if op is Op.NOT:
        a = args[0]
        return SConstRange(width, -a.hi - 1, -a.lo - 1)

    if op in (Op.ABS, Op.ABS_NSW):
        a = args[0]
        if a.lo >= 0:
            return a
        if op is Op.ABS_NSW:
            if a.lo == smin and a.hi == smin:
                return SConstRange.bottom(width)
            eff_lo = max(smin + 1, a.lo)
            if a.hi <= 0:
                return SConstRange(width, -a.hi, -eff_lo)
            return SConstRange(width, 0, max(-eff_lo, a.hi))
        if a.hi <= 0 and a.lo > smin:
            return SConstRange(width, -a.hi, -a.lo)
        if a.lo > smin:
            return SConstRange(width, 0, max(-a.lo, a.hi))
        return SConstRange.top(width)

    if op is Op.SMIN:
        a, b = args
        return SConstRange(width, min(a.lo, b.lo), min(a.hi, b.hi))

    if op is Op.SMAX:
        a, b = args
        return SConstRange(width, max(a.lo, b.lo), max(a.hi, b.hi))

    if op in (Op.SHL, Op.SHL_NSW, Op.SHL_NUW, Op.SHL_NSW_NUW):
        a, b = args
        if b.lo >= width or b.hi < 0:
            return SConstRange.bottom(width)
        if b.lo >= 0:
            b_hi = min(b.hi, width - 1)
            corners = [a.lo << b.lo, a.lo << b_hi, a.hi << b.lo, a.hi << b_hi]
            lo, hi = min(corners), max(corners)
            if op in (Op.SHL_NSW, Op.SHL_NSW_NUW):
                if hi < smin or lo > smax:
                    return SConstRange.bottom(width)
                return SConstRange(width, max(smin, lo), min(smax, hi))
            if smin <= lo and hi <= smax:
                return SConstRange(width, lo, hi)
        return SConstRange.top(width)

    if op in (Op.LSHR, Op.LSHR_EXACT):
        a, b = args
        if b.lo >= width or b.hi < 0:
            return SConstRange.bottom(width)
        if a.lo >= 0 and b.lo >= 0:
            b_hi = min(b.hi, width - 1)
            return SConstRange(width, a.lo >> b_hi, a.hi >> b.lo)
        if b.lo >= 1:
            return SConstRange(width, 0, smax)
        return SConstRange.top(width)

    if op in (Op.ASHR, Op.ASHR_EXACT):
        a, b = args
        if b.lo >= width or b.hi < 0:
            return SConstRange.bottom(width)
        if 0 <= b.lo < width:
            b_hi = min(b.hi, width - 1)
            corners = [a.lo >> b.lo, a.lo >> b_hi, a.hi >> b.lo, a.hi >> b_hi]
            return SConstRange(width, min(corners), max(corners))
        return SConstRange.top(width)

    if op is Op.SELECT:
        c, t, f = args
        c_cv = c.constant_value
        if c_cv is not None:
            return t if c_cv == 1 else f
        return t.join(f)

    if op is Op.ZEXT:
        c = args[0]
        vals = {0 if s == 0 else 1 for s in range(c.lo, c.hi + 1)}
        return SConstRange(width, min(vals), max(vals))

    if op is Op.SEXT:
        c = args[0]
        vals = {0 if s == 0 else -1 for s in range(c.lo, c.hi + 1)}
        return SConstRange(width, min(vals), max(vals))

    if op is Op.TRUNC:
        a = args[0]
        if a.is_constant:
            return SConstRange.constant(1, to_unsigned(a.lo, width) & 1)
        return SConstRange.top(1)

    if op is Op.ICMP_EQ:
        a, b = args
        if a.hi < b.lo or b.hi < a.lo:
            return SConstRange.constant(1, 0)
        return SConstRange.top(1)
    if op is Op.ICMP_NE:
        a, b = args
        if a.hi < b.lo or b.hi < a.lo:
            return SConstRange.constant(1, 1)
        return SConstRange.top(1)
    if op is Op.ICMP_SLT:
        a, b = args
        if a.hi < b.lo:
            return SConstRange.constant(1, 1)
        if a.lo >= b.hi:
            return SConstRange.constant(1, 0)
        return SConstRange.top(1)
    if op is Op.ICMP_SLE:
        a, b = args
        if a.hi <= b.lo:
            return SConstRange.constant(1, 1)
        if a.lo > b.hi:
            return SConstRange.constant(1, 0)
        return SConstRange.top(1)
    if op is Op.ICMP_SGT:
        a, b = args
        if a.lo > b.hi:
            return SConstRange.constant(1, 1)
        if a.hi <= b.lo:
            return SConstRange.constant(1, 0)
        return SConstRange.top(1)
    if op is Op.ICMP_SGE:
        a, b = args
        if a.lo >= b.hi:
            return SConstRange.constant(1, 1)
        if a.hi < b.lo:
            return SConstRange.constant(1, 0)
        return SConstRange.top(1)

    return SConstRange.top(out_w)


def eval_base_op(op: Op, domain: DomainKind, width: int, args: tuple[DomainVal, ...]) -> DomainVal:
    """Evaluate built-in sound per-instruction abstract transformer (strictly typed)."""
    if domain is DomainKind.KNOWN_BITS:
        kb_args = tuple(a for a in args if isinstance(a, KnownBits))
        if len(kb_args) != len(args):
            raise TypeError("Expected KnownBits arguments")
        return _eval_kb_op(op, kb_args, width)

    if domain is DomainKind.UCONST_RANGE:
        ucr_args = tuple(a for a in args if isinstance(a, UConstRange))
        if len(ucr_args) != len(args):
            raise TypeError("Expected UConstRange arguments")
        return _eval_ucr_op(op, ucr_args, width)

    scr_args = tuple(a for a in args if isinstance(a, SConstRange))
    if len(scr_args) != len(args):
        raise TypeError("Expected SConstRange arguments")
    return _eval_scr_op(op, scr_args, width)


def eval_sequential_base(
    pat: Pattern,
    domain: DomainKind,
    width: int,
    inputs: tuple[DomainVal, ...],
) -> DomainVal:
    """Evaluate sequential composition over `pat` using the deployed runtime `eval_base_op`."""
    env: dict[str, DomainVal] = {
        inp.name: aval for inp, aval in zip(pat.inputs, inputs, strict=True)
    }
    for node in pat.nodes:
        arg_vals = tuple(env[a] for a in node.args)
        env[node.id] = eval_base_op(node.op, domain, width, arg_vals)
    return env[pat.root]
