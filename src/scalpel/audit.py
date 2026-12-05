"""Independent first-principles soundness auditor (2w-bit LangRef SMT + concrete oracle).

Deliberately shares ZERO encoding code with `BitwuzlaEncoder` in `smt.py`:
  1. Encodes LLVM poison / overflow preconditions from mathematical first principles
     in `2 * width`-bit extended arithmetic (never calling `BV_*_OVERFLOW` predicates).
  2. Cross-checks every synthesized `TableEntry` and `ParametricRule` against the
     pure-Python concrete reference semantics `eval_concrete_pattern` (`ir.py`) on
     boundary and deterministic pseudo-random witnesses drawn from `γ(inputs)`.
"""

from __future__ import annotations

import random

import bitwuzla as bz

from .domains import (
    DomainVal,
    KnownBits,
    SConstRange,
    UConstRange,
    _min_kb_ge,
    bitmask,
    signed_max,
    signed_min,
    to_unsigned,
)
from .ir import NodeType, Op, Pattern, eval_concrete_pattern
from .smt import ParametricRule, ParametricRuleKind


class _LangRef2WEncoder:
    """Standalone LLVM LangRef specification encoder using 2w-bit exact arithmetic."""

    def __init__(self, tm: bz.TermManager, width: int) -> None:
        self.tm = tm
        self.w = width
        self.w2 = width * 2
        self.bv1 = tm.mk_bv_sort(1)
        self.bvW = tm.mk_bv_sort(width)
        self.bv2W = tm.mk_bv_sort(self.w2)
        self.zero1 = tm.mk_bv_zero(self.bv1)
        self.one1 = tm.mk_bv_one(self.bv1)
        self.zeroW = tm.mk_bv_zero(self.bvW)
        self.oneW = tm.mk_bv_one(self.bvW)
        self.widthW = tm.mk_bv_value(self.bvW, width)
        self.umax2W = tm.mk_bv_value(self.bv2W, bitmask(width))
        self.zero2W = tm.mk_bv_zero(self.bv2W)
        self.smin2W = tm.mk_bv_value(self.bv2W, to_unsigned(signed_min(width), self.w2))
        self.smax2W = tm.mk_bv_value(self.bv2W, to_unsigned(signed_max(width), self.w2))
        self.sminW = tm.mk_bv_value(self.bvW, to_unsigned(signed_min(width), width))
        self.neg1W = tm.mk_bv_value(self.bvW, bitmask(width))
        self.true = tm.mk_true()
        self.false = tm.mk_false()

    def const_bv(self, val: int, bits: int) -> bz.Term:
        s = self.bv1 if bits == 1 else (self.bvW if bits == self.w else self.tm.mk_bv_sort(bits))
        return self.tm.mk_bv_value(s, to_unsigned(val, bits))

    def conj(self, items: list[bz.Term]) -> bz.Term:
        if not items:
            return self.true
        cur = items[0]
        for nxt in items[1:]:
            cur = self.tm.mk_term(bz.Kind.AND, [cur, nxt])
        return cur

    def zext2w(self, t: bz.Term) -> bz.Term:
        return self.tm.mk_term(bz.Kind.BV_ZERO_EXTEND, [t], [self.w])

    def sext2w(self, t: bz.Term) -> bz.Term:
        return self.tm.mk_term(bz.Kind.BV_SIGN_EXTEND, [t], [self.w])

    def in_signed_bounds_2w(self, t2w: bz.Term) -> bz.Term:
        return self.conj([
            self.tm.mk_term(bz.Kind.BV_SGE, [t2w, self.smin2W]),
            self.tm.mk_term(bz.Kind.BV_SLE, [t2w, self.smax2W]),
        ])

    def in_unsigned_bounds_2w(self, t2w: bz.Term) -> bz.Term:
        return self.tm.mk_term(bz.Kind.BV_ULE, [t2w, self.umax2W])

    def membership(self, term: bz.Term, aval: DomainVal) -> bz.Term:
        if aval.is_bottom:
            return self.false
        w = aval.width
        if isinstance(aval, KnownBits):
            # Independent formulation: (~term & ones) == 0 && (term & zeros) == 0
            z = self.const_bv(aval.zeros, w)
            o = self.const_bv(aval.ones, w)
            zero = self.const_bv(0, w)
            inv_t = self.tm.mk_term(bz.Kind.BV_NOT, [term])
            return self.conj([
                self.tm.mk_term(bz.Kind.EQUAL, [self.tm.mk_term(bz.Kind.BV_AND, [term, z]), zero]),
                self.tm.mk_term(bz.Kind.EQUAL, [self.tm.mk_term(bz.Kind.BV_AND, [inv_t, o]), zero]),
            ])
        if isinstance(aval, UConstRange):
            return self.conj([
                self.tm.mk_term(bz.Kind.BV_UGE, [term, self.const_bv(aval.lo, w)]),
                self.tm.mk_term(bz.Kind.BV_ULE, [term, self.const_bv(aval.hi, w)]),
            ])
        if isinstance(aval, SConstRange):
            return self.conj([
                self.tm.mk_term(bz.Kind.BV_SGE, [term, self.const_bv(aval.lo, w)]),
                self.tm.mk_term(bz.Kind.BV_SLE, [term, self.const_bv(aval.hi, w)]),
            ])
        raise TypeError(f"Unknown DomainVal: {type(aval)}")

    def step_op(self, op: Op, args: tuple[bz.Term, ...]) -> tuple[bz.Term, bz.Term]:
        tm = self.tm

        if op in (Op.ADD, Op.ADD_NSW, Op.ADD_NUW, Op.ADD_NSW_NUW):
            a, b = args
            u_sum = tm.mk_term(bz.Kind.BV_ADD, [self.zext2w(a), self.zext2w(b)])
            s_sum = tm.mk_term(bz.Kind.BV_ADD, [self.sext2w(a), self.sext2w(b)])
            res = tm.mk_term(bz.Kind.BV_EXTRACT, [u_sum], [self.w - 1, 0])
            reqs: list[bz.Term] = []
            if op in (Op.ADD_NUW, Op.ADD_NSW_NUW):
                reqs.append(self.in_unsigned_bounds_2w(u_sum))
            if op in (Op.ADD_NSW, Op.ADD_NSW_NUW):
                reqs.append(self.in_signed_bounds_2w(s_sum))
            return res, self.conj(reqs)

        if op in (Op.SUB, Op.SUB_NSW, Op.SUB_NUW, Op.SUB_NSW_NUW):
            a, b = args
            s_diff = tm.mk_term(bz.Kind.BV_SUB, [self.sext2w(a), self.sext2w(b)])
            res = tm.mk_term(bz.Kind.BV_SUB, [a, b])
            reqs = []
            if op in (Op.SUB_NUW, Op.SUB_NSW_NUW):
                reqs.append(tm.mk_term(bz.Kind.BV_UGE, [a, b]))
            if op in (Op.SUB_NSW, Op.SUB_NSW_NUW):
                reqs.append(self.in_signed_bounds_2w(s_diff))
            return res, self.conj(reqs)

        if op in (Op.MUL, Op.MUL_NSW, Op.MUL_NUW, Op.MUL_NSW_NUW):
            a, b = args
            u_prod = tm.mk_term(bz.Kind.BV_MUL, [self.zext2w(a), self.zext2w(b)])
            s_prod = tm.mk_term(bz.Kind.BV_MUL, [self.sext2w(a), self.sext2w(b)])
            res = tm.mk_term(bz.Kind.BV_EXTRACT, [u_prod], [self.w - 1, 0])
            reqs = []
            if op in (Op.MUL_NUW, Op.MUL_NSW_NUW):
                reqs.append(self.in_unsigned_bounds_2w(u_prod))
            if op in (Op.MUL_NSW, Op.MUL_NSW_NUW):
                reqs.append(self.in_signed_bounds_2w(s_prod))
            return res, self.conj(reqs)

        if op in (Op.UDIV, Op.UDIV_EXACT):
            a, b = args
            nz = tm.mk_term(bz.Kind.DISTINCT, [b, self.zeroW])
            q = tm.mk_term(bz.Kind.BV_UDIV, [a, b])
            if op is Op.UDIV_EXACT:
                reconstructed = tm.mk_term(bz.Kind.BV_MUL, [self.zext2w(q), self.zext2w(b)])
                return q, self.conj([nz, tm.mk_term(bz.Kind.EQUAL, [reconstructed, self.zext2w(a)])])
            return q, nz

        if op in (Op.SDIV, Op.SDIV_EXACT):
            a, b = args
            nz = tm.mk_term(bz.Kind.DISTINCT, [b, self.zeroW])
            not_min_neg1 = tm.mk_term(
                bz.Kind.NOT,
                [
                    self.conj([
                        tm.mk_term(bz.Kind.EQUAL, [a, self.sminW]),
                        tm.mk_term(bz.Kind.EQUAL, [b, self.neg1W]),
                    ])
                ],
            )
            q = tm.mk_term(bz.Kind.BV_SDIV, [a, b])
            if op is Op.SDIV_EXACT:
                reconstructed = tm.mk_term(bz.Kind.BV_MUL, [self.sext2w(q), self.sext2w(b)])
                return q, self.conj([
                    nz,
                    not_min_neg1,
                    tm.mk_term(bz.Kind.EQUAL, [reconstructed, self.sext2w(a)]),
                ])
            return q, self.conj([nz, not_min_neg1])

        if op is Op.UREM:
            a, b = args
            return tm.mk_term(bz.Kind.BV_UREM, [a, b]), tm.mk_term(bz.Kind.DISTINCT, [b, self.zeroW])

        if op is Op.SREM:
            a, b = args
            nz = tm.mk_term(bz.Kind.DISTINCT, [b, self.zeroW])
            not_min_neg1 = tm.mk_term(
                bz.Kind.NOT,
                [
                    self.conj([
                        tm.mk_term(bz.Kind.EQUAL, [a, self.sminW]),
                        tm.mk_term(bz.Kind.EQUAL, [b, self.neg1W]),
                    ])
                ],
            )
            return tm.mk_term(bz.Kind.BV_SREM, [a, b]), self.conj([nz, not_min_neg1])

        if op is Op.AND:
            return tm.mk_term(bz.Kind.BV_AND, list(args)), self.true
        if op is Op.OR:
            return tm.mk_term(bz.Kind.BV_OR, list(args)), self.true
        if op is Op.OR_DISJOINT:
            a, b = args
            # Independent check: a + b == (a | b) iff disjoint!
            return (
                tm.mk_term(bz.Kind.BV_OR, [a, b]),
                tm.mk_term(
                    bz.Kind.EQUAL,
                    [
                        tm.mk_term(bz.Kind.BV_ADD, [self.zext2w(a), self.zext2w(b)]),
                        self.zext2w(tm.mk_term(bz.Kind.BV_OR, [a, b])),
                    ],
                ),
            )
        if op is Op.XOR:
            return tm.mk_term(bz.Kind.BV_XOR, list(args)), self.true

        if op in (Op.SHL, Op.SHL_NSW, Op.SHL_NUW, Op.SHL_NSW_NUW):
            a, b = args
            in_b = tm.mk_term(bz.Kind.BV_ULT, [b, self.widthW])
            res = tm.mk_term(bz.Kind.BV_SHL, [a, b])
            reqs = [in_b]
            if op in (Op.SHL_NUW, Op.SHL_NSW_NUW):
                u_sh = tm.mk_term(bz.Kind.BV_SHL, [self.zext2w(a), self.zext2w(b)])
                reqs.append(self.in_unsigned_bounds_2w(u_sh))
            if op in (Op.SHL_NSW, Op.SHL_NSW_NUW):
                s_sh = tm.mk_term(bz.Kind.BV_SHL, [self.sext2w(a), self.zext2w(b)])
                reqs.append(self.in_signed_bounds_2w(s_sh))
            return res, self.conj(reqs)

        if op in (Op.LSHR, Op.LSHR_EXACT):
            a, b = args
            in_b = tm.mk_term(bz.Kind.BV_ULT, [b, self.widthW])
            res = tm.mk_term(bz.Kind.BV_SHR, [a, b])
            if op is Op.LSHR_EXACT:
                low_mask = tm.mk_term(
                    bz.Kind.BV_SUB, [tm.mk_term(bz.Kind.BV_SHL, [self.oneW, b]), self.oneW]
                )
                no_dropped = tm.mk_term(
                    bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_AND, [a, low_mask]), self.zeroW]
                )
                return res, self.conj([in_b, no_dropped])
            return res, in_b

        if op in (Op.ASHR, Op.ASHR_EXACT):
            a, b = args
            in_b = tm.mk_term(bz.Kind.BV_ULT, [b, self.widthW])
            res = tm.mk_term(bz.Kind.BV_ASHR, [a, b])
            if op is Op.ASHR_EXACT:
                low_mask = tm.mk_term(
                    bz.Kind.BV_SUB, [tm.mk_term(bz.Kind.BV_SHL, [self.oneW, b]), self.oneW]
                )
                no_dropped = tm.mk_term(
                    bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_AND, [a, low_mask]), self.zeroW]
                )
                return res, self.conj([in_b, no_dropped])
            return res, in_b

        cmp_kinds = {
            Op.ICMP_EQ: bz.Kind.EQUAL,
            Op.ICMP_NE: bz.Kind.DISTINCT,
            Op.ICMP_ULT: bz.Kind.BV_ULT,
            Op.ICMP_ULE: bz.Kind.BV_ULE,
            Op.ICMP_UGT: bz.Kind.BV_UGT,
            Op.ICMP_UGE: bz.Kind.BV_UGE,
            Op.ICMP_SLT: bz.Kind.BV_SLT,
            Op.ICMP_SLE: bz.Kind.BV_SLE,
            Op.ICMP_SGT: bz.Kind.BV_SGT,
            Op.ICMP_SGE: bz.Kind.BV_SGE,
        }
        if op in cmp_kinds:
            b_term = tm.mk_term(cmp_kinds[op], list(args))
            return tm.mk_term(bz.Kind.ITE, [b_term, self.one1, self.zero1]), self.true

        if op is Op.SELECT:
            c, t, f = args
            return (
                tm.mk_term(
                    bz.Kind.ITE, [tm.mk_term(bz.Kind.EQUAL, [c, self.one1]), t, f]
                ),
                self.true,
            )

        if op is Op.ZEXT:
            return (
                args[0]
                if self.w == 1
                else tm.mk_term(bz.Kind.BV_ZERO_EXTEND, [args[0]], [self.w - 1]),
                self.true,
            )
        if op is Op.SEXT:
            return (
                args[0]
                if self.w == 1
                else tm.mk_term(bz.Kind.BV_SIGN_EXTEND, [args[0]], [self.w - 1]),
                self.true,
            )
        if op is Op.TRUNC:
            return tm.mk_term(bz.Kind.BV_EXTRACT, [args[0]], [0, 0]), self.true
        if op is Op.NEG:
            return tm.mk_term(bz.Kind.BV_SUB, [self.zeroW, args[0]]), self.true
        if op is Op.NOT:
            return tm.mk_term(bz.Kind.BV_XOR, [args[0], self.neg1W]), self.true
        if op in (Op.ABS, Op.ABS_NSW):
            a = args[0]
            neg_a = tm.mk_term(bz.Kind.BV_SUB, [self.zeroW, a])
            res = tm.mk_term(
                bz.Kind.ITE, [tm.mk_term(bz.Kind.BV_SLT, [a, self.zeroW]), neg_a, a]
            )
            if op is Op.ABS_NSW:
                return res, tm.mk_term(bz.Kind.DISTINCT, [a, self.sminW])
            return res, self.true
        if op is Op.UMIN:
            a, b = args
            return tm.mk_term(bz.Kind.ITE, [tm.mk_term(bz.Kind.BV_ULT, [a, b]), a, b]), self.true
        if op is Op.UMAX:
            a, b = args
            return tm.mk_term(bz.Kind.ITE, [tm.mk_term(bz.Kind.BV_UGT, [a, b]), a, b]), self.true
        if op is Op.SMIN:
            a, b = args
            return tm.mk_term(bz.Kind.ITE, [tm.mk_term(bz.Kind.BV_SLT, [a, b]), a, b]), self.true
        if op is Op.SMAX:
            a, b = args
            return tm.mk_term(bz.Kind.ITE, [tm.mk_term(bz.Kind.BV_SGT, [a, b]), a, b]), self.true

        raise ValueError(f"Unsupported op in _LangRef2WEncoder: {op}")

    def build_pattern(self, pat: Pattern) -> tuple[list[bz.Term], bz.Term, bz.Term]:
        vals: dict[str, bz.Term] = {}
        ok_map: dict[str, bz.Term] = {}
        inputs: list[bz.Term] = []

        for inp in pat.inputs:
            s = self.bv1 if inp.ty is NodeType.BOOL else self.bvW
            v = self.tm.mk_const(s, f"aud_{inp.name}")
            vals[inp.name] = v
            ok_map[inp.name] = self.true
            inputs.append(v)

        for node in pat.nodes:
            arg_v = tuple(vals[a] for a in node.args)
            res_v, step_ok = self.step_op(node.op, arg_v)
            if node.op is Op.SELECT:
                cond_true = self.tm.mk_term(bz.Kind.EQUAL, [arg_v[0], self.one1])
                branch_ok = self.tm.mk_term(
                    bz.Kind.ITE, [cond_true, ok_map[node.args[1]], ok_map[node.args[2]]]
                )
                node_ok = self.conj([ok_map[node.args[0]], branch_ok, step_ok])
            else:
                node_ok = self.conj([ok_map[a] for a in node.args] + [step_ok])
            vals[node.id] = res_v
            ok_map[node.id] = node_ok

        return inputs, vals[pat.root], ok_map[pat.root]


def _sample_concrete_witnesses(aval: DomainVal, rng: random.Random, count: int = 8) -> list[int]:
    """Deterministically sample boundary + interior unsigned integers from γ(aval)."""
    if aval.is_bottom:
        return []
    w = aval.width
    m = bitmask(w)

    if isinstance(aval, KnownBits):
        lo = aval.ones
        hi = (~aval.zeros) & m
        samples = {lo, hi}
        mid_cand = _min_kb_ge(w, aval.zeros, aval.ones, (lo + hi) // 2)
        if mid_cand is not None:
            samples.add(mid_cand)
        unknown = m & ~(aval.zeros | aval.ones)
        for _ in range(count):
            rnd = rng.getrandbits(w) & unknown
            samples.add(aval.ones | rnd)
        return sorted(samples)

    if isinstance(aval, UConstRange):
        pts = {aval.lo, aval.hi, (aval.lo + aval.hi) // 2}
        if aval.lo + 1 <= aval.hi:
            pts.add(aval.lo + 1)
            pts.add(aval.hi - 1)
        for _ in range(count):
            pts.add(rng.randint(aval.lo, aval.hi))
        return sorted(pts)

    if isinstance(aval, SConstRange):
        s_pts = {aval.lo, aval.hi, (aval.lo + aval.hi) // 2}
        if aval.lo <= 0 <= aval.hi:
            s_pts.add(0)
        if aval.lo <= -1 <= aval.hi:
            s_pts.add(-1)
        if aval.lo <= 1 <= aval.hi:
            s_pts.add(1)
        for _ in range(count):
            s_pts.add(rng.randint(aval.lo, aval.hi))
        return sorted(to_unsigned(s, w) for s in s_pts)

    return []


class IndependentSoundnessAuditor:
    """Two-tier independent soundness oracle (2w-bit LangRef SMT + concrete differential check)."""

    def __init__(self, timeout_ms: int = 2000) -> None:
        self.timeout_ms = timeout_ms

    def _solver(self, tm: bz.TermManager) -> bz.Bitwuzla:
        opts = bz.Options()
        opts.set(bz.Option.PRODUCE_MODELS, False)
        opts.set(bz.Option.TIME_LIMIT_PER, self.timeout_ms)
        return bz.Bitwuzla(tm, opts)

    def verify_table_entry(
        self,
        pat: Pattern,
        width: int,
        inputs: tuple[DomainVal, ...],
        output: DomainVal,
    ) -> bool:
        """Independently prove `<inputs -> output>` sound via 2w-bit SMT AND concrete oracle."""
        if len(inputs) != len(pat.inputs):
            return False

        # Tier 1: Concrete boundary + random differential check against `eval_concrete_pattern`
        if not any(a.is_bottom for a in inputs):
            rng = random.Random(0xF157_2027)
            per_arg = [_sample_concrete_witnesses(a, rng, count=6) for a in inputs]
            if all(per_arg):
                for idx in range(24):
                    env = {
                        inp.name: per_arg[k][(idx + k * 3) % len(per_arg[k])]
                        for k, inp in enumerate(pat.inputs)
                    }
                    c_out = eval_concrete_pattern(pat, env, width)
                    if c_out is not None and not output.contains(c_out):
                        return False

        # Tier 2: Full-bitwidth independent 2w-bit LangRef SMT proof
        tm = bz.TermManager()
        enc = _LangRef2WEncoder(tm, width)
        in_terms, out_term, defined = enc.build_pattern(pat)
        solver = self._solver(tm)
        solver.assert_formula(defined)
        for t_in, aval in zip(in_terms, inputs, strict=True):
            solver.assert_formula(enc.membership(t_in, aval))
        solver.assert_formula(tm.mk_term(bz.Kind.NOT, [enc.membership(out_term, output)]))
        return bool(solver.check_sat() == bz.Result.UNSAT)

    def verify_parametric_rule(
        self,
        pat: Pattern,
        width: int,
        rule: ParametricRule,
    ) -> bool:
        """Independently prove a universal ParametricRule via 2w-bit LangRef SMT + concrete check."""
        if pat.root_type is not NodeType.INT or width < 2:
            return False

        # Tier 1: Concrete sanity check on sample parameter instantiations
        rng = random.Random(0xA0D1_2027)
        for shift_k in (1, min(2, width - 1), min(3, width - 1)):
            k_val = 1 << shift_k
            sample_query: list[DomainVal] = []
            for idx, inp in enumerate(pat.inputs):
                iw = 1 if inp.ty is NodeType.BOOL else width
                if rule.kind is ParametricRuleKind.KB_PRESERVE_TRAILING_ZEROS:
                    sample_query.append(
                        KnownBits(iw, (1 << shift_k) - 1, 0)
                        if idx == rule.primary_arg
                        else KnownBits.top(iw)
                    )
                elif rule.kind is ParametricRuleKind.KB_CLEAR_TRAILING_ONES:
                    sample_query.append(
                        KnownBits(iw, 0, (1 << shift_k) - 1)
                        if idx == rule.primary_arg
                        else KnownBits.top(iw)
                    )
                elif rule.kind in (
                    ParametricRuleKind.UCR_LT_SINGLE_BOUND,
                    ParametricRuleKind.UCR_LT_BOUND_WITH_FALLBACK,
                    ParametricRuleKind.UCR_LE_BOUND_WITH_FALLBACK,
                ):
                    if idx == rule.primary_arg:
                        sample_query.append(UConstRange.constant(iw, k_val))
                    elif idx == rule.secondary_arg:
                        sample_query.append(UConstRange.constant(iw, 0))
                    else:
                        sample_query.append(UConstRange.top(iw))
                else:
                    if idx == rule.primary_arg:
                        sample_query.append(SConstRange.constant(iw, min(k_val, signed_max(iw))))
                    elif idx == rule.secondary_arg:
                        sample_query.append(SConstRange.constant(iw, 0))
                    else:
                        sample_query.append(SConstRange.top(iw))

            q_tuple = tuple(sample_query)
            pred_out = rule.eval_rule(width, width, q_tuple)
            per_arg = [_sample_concrete_witnesses(a, rng, count=4) for a in q_tuple]
            for trial in range(12):
                env = {
                    inp.name: per_arg[m][(trial + m) % len(per_arg[m])]
                    for m, inp in enumerate(pat.inputs)
                }
                c_out = eval_concrete_pattern(pat, env, width)
                if c_out is not None and not pred_out.contains(c_out):
                    return False

        # Tier 2: Independent 2w-bit LangRef universal UNSAT proof
        tm = bz.TermManager()
        enc = _LangRef2WEncoder(tm, width)
        in_terms, out_term, defined = enc.build_pattern(pat)
        solver = self._solver(tm)
        solver.assert_formula(defined)

        p = in_terms[rule.primary_arg]
        if rule.kind is ParametricRuleKind.KB_PRESERVE_TRAILING_ZEROS:
            low_m = tm.mk_const(enc.bvW, "aud_low_m")
            m1 = tm.mk_term(bz.Kind.BV_ADD, [low_m, enc.oneW])
            solver.assert_formula(tm.mk_term(bz.Kind.DISTINCT, [low_m, enc.zeroW]))
            solver.assert_formula(
                tm.mk_term(bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_AND, [low_m, m1]), enc.zeroW])
            )
            solver.assert_formula(
                tm.mk_term(bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_AND, [p, low_m]), enc.zeroW])
            )
            solver.assert_formula(
                tm.mk_term(bz.Kind.DISTINCT, [tm.mk_term(bz.Kind.BV_AND, [out_term, low_m]), enc.zeroW])
            )
        elif rule.kind is ParametricRuleKind.KB_CLEAR_TRAILING_ONES:
            low_m = tm.mk_const(enc.bvW, "aud_low_m")
            m1 = tm.mk_term(bz.Kind.BV_ADD, [low_m, enc.oneW])
            solver.assert_formula(tm.mk_term(bz.Kind.DISTINCT, [low_m, enc.zeroW]))
            solver.assert_formula(
                tm.mk_term(bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_AND, [low_m, m1]), enc.zeroW])
            )
            solver.assert_formula(
                tm.mk_term(bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_AND, [p, low_m]), low_m])
            )
            solver.assert_formula(
                tm.mk_term(bz.Kind.DISTINCT, [tm.mk_term(bz.Kind.BV_AND, [out_term, low_m]), enc.zeroW])
            )
        elif rule.kind is ParametricRuleKind.UCR_LT_SINGLE_BOUND:
            hi_b = tm.mk_const(enc.bvW, "aud_hi_b")
            solver.assert_formula(tm.mk_term(bz.Kind.BV_UGE, [p, enc.oneW]))
            solver.assert_formula(tm.mk_term(bz.Kind.BV_ULE, [p, hi_b]))
            solver.assert_formula(
                tm.mk_term(bz.Kind.BV_UGT, [out_term, tm.mk_term(bz.Kind.BV_SUB, [hi_b, enc.oneW])])
            )
        elif rule.kind is ParametricRuleKind.UCR_LT_BOUND_WITH_FALLBACK:
            hi_b = tm.mk_const(enc.bvW, "aud_hi_b")
            hi_m1 = tm.mk_term(bz.Kind.BV_SUB, [hi_b, enc.oneW])
            fb = in_terms[rule.secondary_arg]
            solver.assert_formula(tm.mk_term(bz.Kind.BV_UGE, [p, enc.oneW]))
            solver.assert_formula(tm.mk_term(bz.Kind.BV_ULE, [p, hi_b]))
            solver.assert_formula(tm.mk_term(bz.Kind.BV_ULE, [fb, hi_m1]))
            solver.assert_formula(tm.mk_term(bz.Kind.BV_UGT, [out_term, hi_m1]))
        elif rule.kind is ParametricRuleKind.UCR_LE_BOUND_WITH_FALLBACK:
            hi_b = tm.mk_const(enc.bvW, "aud_hi_b")
            fb = in_terms[rule.secondary_arg]
            solver.assert_formula(tm.mk_term(bz.Kind.BV_ULE, [p, hi_b]))
            solver.assert_formula(tm.mk_term(bz.Kind.BV_ULE, [fb, hi_b]))
            solver.assert_formula(tm.mk_term(bz.Kind.BV_UGT, [out_term, hi_b]))
        elif rule.kind is ParametricRuleKind.SCR_NONNEG_LT_SINGLE_BOUND:
            hi_s = tm.mk_const(enc.bvW, "aud_hi_s")
            hi_m1 = tm.mk_term(bz.Kind.BV_SUB, [hi_s, enc.oneW])
            solver.assert_formula(tm.mk_term(bz.Kind.BV_SGE, [p, enc.oneW]))
            solver.assert_formula(tm.mk_term(bz.Kind.BV_SLE, [p, hi_s]))
            solver.assert_formula(
                tm.mk_term(
                    bz.Kind.OR,
                    [
                        tm.mk_term(bz.Kind.BV_SLT, [out_term, enc.zeroW]),
                        tm.mk_term(bz.Kind.BV_SGT, [out_term, hi_m1]),
                    ],
                )
            )
        elif rule.kind is ParametricRuleKind.SCR_NONNEG_LT_BOUND_FALLBACK:
            hi_s = tm.mk_const(enc.bvW, "aud_hi_s")
            hi_m1 = tm.mk_term(bz.Kind.BV_SUB, [hi_s, enc.oneW])
            fb = in_terms[rule.secondary_arg]
            solver.assert_formula(tm.mk_term(bz.Kind.BV_SGE, [p, enc.oneW]))
            solver.assert_formula(tm.mk_term(bz.Kind.BV_SLE, [p, hi_s]))
            solver.assert_formula(tm.mk_term(bz.Kind.BV_SGE, [fb, enc.zeroW]))
            solver.assert_formula(tm.mk_term(bz.Kind.BV_SLE, [fb, hi_m1]))
            solver.assert_formula(
                tm.mk_term(
                    bz.Kind.OR,
                    [
                        tm.mk_term(bz.Kind.BV_SLT, [out_term, enc.zeroW]),
                        tm.mk_term(bz.Kind.BV_SGT, [out_term, hi_m1]),
                    ],
                )
            )
        else:
            return False

        return bool(solver.check_sat() == bz.Result.UNSAT)
