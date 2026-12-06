"""Bitwuzla SMT backend for best abstract transformer & parametric rule synthesis.

Implements:
  - Proposition 3.3 & Section 3.3.1 (Quantifier-free SMT synthesis of f#_best(A)
    for KnownBits, UConstRange, and SConstRange using Bitwuzla)
  - Universal QF_BV parametric relational rule synthesis (generalizing across unseen constants)
  - Definition 3.9 (Sequential best per-instruction transformer pat#_seq(A))
  - Poison-oblivious LLVM bitvector semantics (Footnote 1)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import bitwuzla as bz

if TYPE_CHECKING:
    from .domains import ReducedProduct
    from .llvm_parser import IRInst, IRValue

from .domains import (
    DomainKind,
    DomainVal,
    KnownBits,
    SConstRange,
    UConstRange,
    bitmask,
    domain_bottom,
    domain_top,
    signed_max,
    signed_min,
    to_signed,
    to_unsigned,
)
from .ir import NodeType, Op, Pattern, PatternBuilder, op_arg_types


class ParametricRuleKind(StrEnum):
    """Domain-general relational transformer schemas proven universally via QF_BV."""

    KB_PRESERVE_TRAILING_ZEROS = "kb_preserve_tz"
    KB_CLEAR_TRAILING_ONES = "kb_clear_to"
    UCR_LT_SINGLE_BOUND = "ucr_lt_single_bound"
    UCR_LT_BOUND_WITH_FALLBACK = "ucr_lt_bound_fallback"
    UCR_LE_BOUND_WITH_FALLBACK = "ucr_le_bound_fallback"
    SCR_NONNEG_LT_SINGLE_BOUND = "scr_nonneg_lt_single"
    SCR_NONNEG_LT_BOUND_FALLBACK = "scr_nonneg_lt_fallback"


@dataclass(frozen=True)
class ParametricRule:
    """Universal QF_BV-verified relational rule over free inputs of a Pattern."""

    kind: ParametricRuleKind
    primary_arg: int
    secondary_arg: int = -1
    smt_verified: bool = False
    independent_audit_verified: bool = False

    def eval_rule(self, width: int, out_width: int, query: tuple[DomainVal, ...]) -> DomainVal:
        """Apply this verified relational rule to an abstract input tuple (returns Top if inapplicable)."""
        if any(a.is_bottom for a in query):
            if self.kind in (
                ParametricRuleKind.KB_PRESERVE_TRAILING_ZEROS,
                ParametricRuleKind.KB_CLEAR_TRAILING_ONES,
            ):
                return KnownBits.bottom(out_width)
            if self.kind in (
                ParametricRuleKind.UCR_LT_SINGLE_BOUND,
                ParametricRuleKind.UCR_LT_BOUND_WITH_FALLBACK,
                ParametricRuleKind.UCR_LE_BOUND_WITH_FALLBACK,
            ):
                return UConstRange.bottom(out_width)
            return SConstRange.bottom(out_width)

        if self.kind is ParametricRuleKind.KB_PRESERVE_TRAILING_ZEROS:
            p = query[self.primary_arg]
            if isinstance(p, KnownBits) and out_width == width:
                tz = p.count_trailing_zeros()
                if tz > 0:
                    return KnownBits(out_width, (1 << tz) - 1, 0)
            return KnownBits.top(out_width)

        if self.kind is ParametricRuleKind.KB_CLEAR_TRAILING_ONES:
            p = query[self.primary_arg]
            if isinstance(p, KnownBits) and out_width == width:
                to = p.count_trailing_ones()
                if to > 0:
                    return KnownBits(out_width, (1 << to) - 1, 0)
            return KnownBits.top(out_width)

        if self.kind is ParametricRuleKind.UCR_LT_SINGLE_BOUND:
            b = query[self.primary_arg]
            if isinstance(b, UConstRange) and out_width == width and b.lo >= 1:
                return UConstRange(out_width, 0, b.hi - 1)
            return UConstRange.top(out_width)

        if self.kind is ParametricRuleKind.UCR_LT_BOUND_WITH_FALLBACK:
            b = query[self.primary_arg]
            fb = query[self.secondary_arg]
            if (
                isinstance(b, UConstRange)
                and isinstance(fb, UConstRange)
                and out_width == width
                and b.lo >= 1
                and fb.hi <= b.hi - 1
            ):
                return UConstRange(out_width, 0, b.hi - 1)
            return UConstRange.top(out_width)

        if self.kind is ParametricRuleKind.UCR_LE_BOUND_WITH_FALLBACK:
            b = query[self.primary_arg]
            fb = query[self.secondary_arg]
            if (
                isinstance(b, UConstRange)
                and isinstance(fb, UConstRange)
                and out_width == width
                and fb.hi <= b.hi
            ):
                return UConstRange(out_width, 0, b.hi)
            return UConstRange.top(out_width)

        if self.kind is ParametricRuleKind.SCR_NONNEG_LT_SINGLE_BOUND:
            b = query[self.primary_arg]
            if isinstance(b, SConstRange) and out_width == width and b.lo >= 1:
                return SConstRange(out_width, 0, b.hi - 1)
            return SConstRange.top(out_width)

        if self.kind is ParametricRuleKind.SCR_NONNEG_LT_BOUND_FALLBACK:
            b = query[self.primary_arg]
            fb = query[self.secondary_arg]
            if (
                isinstance(b, SConstRange)
                and isinstance(fb, SConstRange)
                and out_width == width
                and b.lo >= 1
                and fb.lo >= 0
                and fb.hi <= b.hi - 1
            ):
                return SConstRange(out_width, 0, b.hi - 1)
            return SConstRange.top(out_width)

        raise ValueError(f"Unsupported ParametricRuleKind: {self.kind}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "primary_arg": self.primary_arg,
            "secondary_arg": self.secondary_arg,
            "smt_verified": self.smt_verified,
            "independent_audit_verified": self.independent_audit_verified,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ParametricRule:
        return cls(
            kind=ParametricRuleKind(d["kind"]),
            primary_arg=int(d["primary_arg"]),
            secondary_arg=int(d.get("secondary_arg", -1)),
            smt_verified=bool(d.get("smt_verified", False)),
            independent_audit_verified=bool(d.get("independent_audit_verified", False)),
        )


@dataclass
class SynthResult:
    output: DomainVal
    timed_out: bool = False
    smt_queries: int = 0


class BitwuzlaEncoder:
    """Encodes SSA Patterns and abstract domain constraints into Bitwuzla terms."""

    def __init__(self, tm: bz.TermManager, width: int) -> None:
        self.tm = tm
        self.width = width
        self.bvN = tm.mk_bv_sort(width)
        self.bv1 = tm.mk_bv_sort(1)
        self.zeroN = tm.mk_bv_zero(self.bvN)
        self.oneN = tm.mk_bv_one(self.bvN)
        self.widthN = tm.mk_bv_value(self.bvN, width)
        self.sminN = tm.mk_bv_value(self.bvN, to_unsigned(signed_min(width), width))
        self.one1 = tm.mk_bv_one(self.bv1)
        self.zero1 = tm.mk_bv_zero(self.bv1)
        self.true = tm.mk_true()
        self.false = tm.mk_false()

    def sort_for(self, ty: NodeType) -> bz.Sort:
        return self.bv1 if ty is NodeType.BOOL else self.bvN

    def width_for(self, ty: NodeType) -> int:
        return 1 if ty is NodeType.BOOL else self.width

    def bv_const(self, val: int, width: int) -> bz.Term:
        sort = (
            self.bv1
            if width == 1
            else (self.bvN if width == self.width else self.tm.mk_bv_sort(width))
        )
        return self.tm.mk_bv_value(sort, to_unsigned(val, width))

    def mk_and(self, terms: list[bz.Term]) -> bz.Term:
        if not terms:
            return self.true
        acc = terms[0]
        for t in terms[1:]:
            acc = self.tm.mk_term(bz.Kind.AND, [acc, t])
        return acc

    def encode_membership(self, term: bz.Term, aval: DomainVal) -> bz.Term:
        """Return formula `term ∈ γ(aval)`."""
        if aval.is_bottom:
            return self.false
        if aval.is_top:
            return self.true
        w = aval.width
        if isinstance(aval, KnownBits):
            clauses: list[bz.Term] = []
            if aval.zeros:
                z = self.bv_const(aval.zeros, w)
                zero = self.bv_const(0, w)
                clauses.append(
                    self.tm.mk_term(
                        bz.Kind.EQUAL, [self.tm.mk_term(bz.Kind.BV_AND, [term, z]), zero]
                    )
                )
            if aval.ones:
                o = self.bv_const(aval.ones, w)
                clauses.append(
                    self.tm.mk_term(bz.Kind.EQUAL, [self.tm.mk_term(bz.Kind.BV_AND, [term, o]), o])
                )
            return self.mk_and(clauses)

        if isinstance(aval, UConstRange):
            lo = self.bv_const(aval.lo, w)
            hi = self.bv_const(aval.hi, w)
            return self.tm.mk_term(
                bz.Kind.AND,
                [
                    self.tm.mk_term(bz.Kind.BV_UGE, [term, lo]),
                    self.tm.mk_term(bz.Kind.BV_ULE, [term, hi]),
                ],
            )

        if isinstance(aval, SConstRange):
            lo = self.bv_const(aval.lo, w)
            hi = self.bv_const(aval.hi, w)
            return self.tm.mk_term(
                bz.Kind.AND,
                [
                    self.tm.mk_term(bz.Kind.BV_SGE, [term, lo]),
                    self.tm.mk_term(bz.Kind.BV_SLE, [term, hi]),
                ],
            )

        raise TypeError(f"Unsupported domain value: {type(aval)}")

    def encode_op(self, op: Op, args: tuple[bz.Term, ...]) -> tuple[bz.Term, bz.Term]:
        """Encode a single op, returning (result_term, poison_free_precondition)."""
        tm = self.tm

        def b2bv1(b: bz.Term) -> bz.Term:
            return tm.mk_term(bz.Kind.ITE, [b, self.one1, self.zero1])

        def not_(b: bz.Term) -> bz.Term:
            return tm.mk_term(bz.Kind.NOT, [b])

        def and_(a: bz.Term, b: bz.Term) -> bz.Term:
            return tm.mk_term(bz.Kind.AND, [a, b])

        if op in (Op.ADD, Op.ADD_NSW, Op.ADD_NUW, Op.ADD_NSW_NUW):
            a, b = args
            res = tm.mk_term(bz.Kind.BV_ADD, [a, b])
            conds: list[bz.Term] = []
            if op in (Op.ADD_NSW, Op.ADD_NSW_NUW):
                conds.append(not_(tm.mk_term(bz.Kind.BV_SADD_OVERFLOW, [a, b])))
            if op in (Op.ADD_NUW, Op.ADD_NSW_NUW):
                conds.append(not_(tm.mk_term(bz.Kind.BV_UADD_OVERFLOW, [a, b])))
            return res, self.mk_and(conds)

        if op in (Op.SUB, Op.SUB_NSW, Op.SUB_NUW, Op.SUB_NSW_NUW):
            a, b = args
            res = tm.mk_term(bz.Kind.BV_SUB, [a, b])
            conds = []
            if op in (Op.SUB_NSW, Op.SUB_NSW_NUW):
                conds.append(not_(tm.mk_term(bz.Kind.BV_SSUB_OVERFLOW, [a, b])))
            if op in (Op.SUB_NUW, Op.SUB_NSW_NUW):
                conds.append(not_(tm.mk_term(bz.Kind.BV_USUB_OVERFLOW, [a, b])))
            return res, self.mk_and(conds)

        if op in (Op.MUL, Op.MUL_NSW, Op.MUL_NUW, Op.MUL_NSW_NUW):
            a, b = args
            res = tm.mk_term(bz.Kind.BV_MUL, [a, b])
            conds = []
            if op in (Op.MUL_NSW, Op.MUL_NSW_NUW):
                conds.append(not_(tm.mk_term(bz.Kind.BV_SMUL_OVERFLOW, [a, b])))
            if op in (Op.MUL_NUW, Op.MUL_NSW_NUW):
                conds.append(not_(tm.mk_term(bz.Kind.BV_UMUL_OVERFLOW, [a, b])))
            return res, self.mk_and(conds)

        if op in (Op.UDIV, Op.UDIV_EXACT):
            a, b = args
            res = tm.mk_term(bz.Kind.BV_UDIV, [a, b])
            nz = tm.mk_term(bz.Kind.DISTINCT, [b, self.zeroN])
            if op is Op.UDIV_EXACT:
                exact = tm.mk_term(
                    bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_UREM, [a, b]), self.zeroN]
                )
                return res, and_(nz, exact)
            return res, nz

        if op in (Op.SDIV, Op.SDIV_EXACT):
            a, b = args
            res = tm.mk_term(bz.Kind.BV_SDIV, [a, b])
            nz = tm.mk_term(bz.Kind.DISTINCT, [b, self.zeroN])
            no_ov = not_(tm.mk_term(bz.Kind.BV_SDIV_OVERFLOW, [a, b]))
            pre = and_(nz, no_ov)
            if op is Op.SDIV_EXACT:
                exact = tm.mk_term(
                    bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_SREM, [a, b]), self.zeroN]
                )
                return res, and_(pre, exact)
            return res, pre

        if op is Op.UREM:
            a, b = args
            return (
                tm.mk_term(bz.Kind.BV_UREM, [a, b]),
                tm.mk_term(bz.Kind.DISTINCT, [b, self.zeroN]),
            )

        if op is Op.SREM:
            a, b = args
            nz = tm.mk_term(bz.Kind.DISTINCT, [b, self.zeroN])
            no_ov = not_(tm.mk_term(bz.Kind.BV_SDIV_OVERFLOW, [a, b]))
            return tm.mk_term(bz.Kind.BV_SREM, [a, b]), and_(nz, no_ov)

        if op is Op.AND:
            return tm.mk_term(bz.Kind.BV_AND, list(args)), self.true
        if op is Op.OR:
            return tm.mk_term(bz.Kind.BV_OR, list(args)), self.true
        if op is Op.OR_DISJOINT:
            a, b = args
            disj = tm.mk_term(bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_AND, [a, b]), self.zeroN])
            return tm.mk_term(bz.Kind.BV_OR, [a, b]), disj
        if op is Op.XOR:
            return tm.mk_term(bz.Kind.BV_XOR, list(args)), self.true

        if op in (Op.SHL, Op.SHL_NSW, Op.SHL_NUW, Op.SHL_NSW_NUW):
            a, b = args
            res = tm.mk_term(bz.Kind.BV_SHL, [a, b])
            conds = [tm.mk_term(bz.Kind.BV_ULT, [b, self.widthN])]
            if op in (Op.SHL_NUW, Op.SHL_NSW_NUW):
                conds.append(tm.mk_term(bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_SHR, [res, b]), a]))
            if op in (Op.SHL_NSW, Op.SHL_NSW_NUW):
                conds.append(tm.mk_term(bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_ASHR, [res, b]), a]))
            return res, self.mk_and(conds)

        if op in (Op.LSHR, Op.LSHR_EXACT):
            a, b = args
            res = tm.mk_term(bz.Kind.BV_SHR, [a, b])
            in_bounds = tm.mk_term(bz.Kind.BV_ULT, [b, self.widthN])
            if op is Op.LSHR_EXACT:
                exact = tm.mk_term(bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_SHL, [res, b]), a])
                return res, and_(in_bounds, exact)
            return res, in_bounds

        if op in (Op.ASHR, Op.ASHR_EXACT):
            a, b = args
            res = tm.mk_term(bz.Kind.BV_ASHR, [a, b])
            in_bounds = tm.mk_term(bz.Kind.BV_ULT, [b, self.widthN])
            if op is Op.ASHR_EXACT:
                exact = tm.mk_term(bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_SHL, [res, b]), a])
                return res, and_(in_bounds, exact)
            return res, in_bounds

        icmp_map = {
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
        if op in icmp_map:
            return b2bv1(tm.mk_term(icmp_map[op], list(args))), self.true

        if op is Op.SELECT:
            c, t, f = args
            cond = tm.mk_term(bz.Kind.EQUAL, [c, self.one1])
            return tm.mk_term(bz.Kind.ITE, [cond, t, f]), self.true

        if op is Op.ZEXT:
            if self.width == 1:
                return args[0], self.true
            return tm.mk_term(bz.Kind.BV_ZERO_EXTEND, [args[0]], [self.width - 1]), self.true

        if op is Op.SEXT:
            if self.width == 1:
                return args[0], self.true
            return tm.mk_term(bz.Kind.BV_SIGN_EXTEND, [args[0]], [self.width - 1]), self.true

        if op is Op.TRUNC:
            return tm.mk_term(bz.Kind.BV_EXTRACT, [args[0]], [0, 0]), self.true

        if op is Op.NEG:
            return tm.mk_term(bz.Kind.BV_NEG, [args[0]]), self.true

        if op is Op.NOT:
            return tm.mk_term(bz.Kind.BV_NOT, [args[0]]), self.true

        if op in (Op.ABS, Op.ABS_NSW):
            a = args[0]
            is_neg = tm.mk_term(bz.Kind.BV_SLT, [a, self.zeroN])
            res = tm.mk_term(bz.Kind.ITE, [is_neg, tm.mk_term(bz.Kind.BV_NEG, [a]), a])
            if op is Op.ABS_NSW:
                return res, tm.mk_term(bz.Kind.DISTINCT, [a, self.sminN])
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

        raise ValueError(f"Unsupported op in BitwuzlaEncoder: {op}")

    def encode_pattern(
        self,
        pat: Pattern,
        var_prefix: str = "x",
    ) -> tuple[dict[str, bz.Term], bz.Term, bz.Term]:
        """Encode `pat`, returning (input_terms, root_term, defined_precondition)."""
        terms: dict[str, bz.Term] = {}
        defs: dict[str, bz.Term] = {}
        in_terms: dict[str, bz.Term] = {}
        for inp in pat.inputs:
            t = self.tm.mk_const(self.sort_for(inp.ty), f"{var_prefix}_{inp.name}")
            terms[inp.name] = t
            defs[inp.name] = self.true
            in_terms[inp.name] = t

        for node in pat.nodes:
            arg_terms = tuple(terms[a] for a in node.args)
            res_term, op_def = self.encode_op(node.op, arg_terms)
            if node.op is Op.SELECT:
                c_term = arg_terms[0]
                c_def = defs[node.args[0]]
                t_def = defs[node.args[1]]
                f_def = defs[node.args[2]]
                cond = self.tm.mk_term(bz.Kind.EQUAL, [c_term, self.one1])
                arm_def = self.tm.mk_term(bz.Kind.ITE, [cond, t_def, f_def])
                node_def = self.mk_and([c_def, arm_def, op_def])
            else:
                node_def = self.mk_and([defs[a] for a in node.args] + [op_def])
            terms[node.id] = res_term
            defs[node.id] = node_def

        return in_terms, terms[pat.root], defs[pat.root]


class SMTSynthesizer:
    """Computes maximally precise abstract outputs & universal parametric rules via Bitwuzla."""

    def __init__(self, timeout_ms: int = 2000) -> None:
        self.timeout_ms = timeout_ms
        self._single_op_cache: dict[tuple[Any, ...], DomainVal] = {}

    def _new_solver(self, tm: bz.TermManager) -> bz.Bitwuzla:
        opts = bz.Options()
        opts.set(bz.Option.PRODUCE_MODELS, True)
        opts.set(bz.Option.TIME_LIMIT_PER, self.timeout_ms)
        return bz.Bitwuzla(tm, opts)

    def synthesize_best(
        self,
        pat: Pattern,
        domain: DomainKind,
        width: int,
        inputs: tuple[DomainVal, ...],
    ) -> SynthResult:
        """Compute f#_best(inputs) for `pat` in `domain` at bitwidth `width`."""
        if len(inputs) != len(pat.inputs):
            raise ValueError(f"Expected {len(pat.inputs)} inputs, got {len(inputs)}")
        out_width = 1 if pat.root_type is NodeType.BOOL else width
        if any(a.is_bottom for a in inputs):
            return SynthResult(domain_bottom(domain, out_width), timed_out=False, smt_queries=0)

        tm = bz.TermManager()
        enc = BitwuzlaEncoder(tm, width)
        in_terms, out_term, defined = enc.encode_pattern(pat)

        solver = self._new_solver(tm)
        solver.assert_formula(defined)
        for inp, aval in zip(pat.inputs, inputs, strict=True):
            solver.assert_formula(enc.encode_membership(in_terms[inp.name], aval))

        queries = 1
        res = solver.check_sat()
        if res == bz.Result.UNKNOWN:
            return SynthResult(domain_top(domain, out_width), timed_out=True, smt_queries=queries)
        if res == bz.Result.UNSAT:
            return SynthResult(
                domain_bottom(domain, out_width), timed_out=False, smt_queries=queries
            )

        model_val = int(solver.get_value(out_term).value(10))

        if domain is DomainKind.KNOWN_BITS:
            return self._synth_known_bits(tm, solver, out_term, out_width, model_val, queries)
        if domain is DomainKind.UCONST_RANGE:
            return self._synth_ucr(tm, enc, solver, out_term, out_width, model_val, queries)
        return self._synth_scr(tm, enc, solver, out_term, out_width, model_val, queries)

    def _synth_known_bits(
        self,
        tm: bz.TermManager,
        solver: bz.Bitwuzla,
        out_term: bz.Term,
        out_width: int,
        first_val: int,
        queries: int,
    ) -> SynthResult:
        m = bitmask(out_width)
        cand_zero = (~first_val) & m
        cand_one = first_val & m
        known_zero = 0
        known_one = 0
        bv1 = tm.mk_bv_sort(1)
        one1 = tm.mk_bv_one(bv1)
        zero1 = tm.mk_bv_zero(bv1)
        timed_out = False

        for bit in range(out_width):
            bit_mask = 1 << bit
            if cand_zero & bit_mask:
                bit_term = tm.mk_term(bz.Kind.BV_EXTRACT, [out_term], [bit, bit])
                solver.push(1)
                solver.assert_formula(tm.mk_term(bz.Kind.EQUAL, [bit_term, one1]))
                queries += 1
                r = solver.check_sat()
                if r == bz.Result.UNSAT:
                    known_zero |= bit_mask
                elif r == bz.Result.SAT:
                    v = int(solver.get_value(out_term).value(10))
                    cand_zero &= (~v) & m
                    cand_one &= v & m
                else:
                    timed_out = True
                solver.pop(1)
            elif cand_one & bit_mask:
                bit_term = tm.mk_term(bz.Kind.BV_EXTRACT, [out_term], [bit, bit])
                solver.push(1)
                solver.assert_formula(tm.mk_term(bz.Kind.EQUAL, [bit_term, zero1]))
                queries += 1
                r = solver.check_sat()
                if r == bz.Result.UNSAT:
                    known_one |= bit_mask
                elif r == bz.Result.SAT:
                    v = int(solver.get_value(out_term).value(10))
                    cand_zero &= (~v) & m
                    cand_one &= v & m
                else:
                    timed_out = True
                solver.pop(1)

        return SynthResult(
            KnownBits(out_width, known_zero, known_one),
            timed_out=timed_out,
            smt_queries=queries,
        )

    def _synth_ucr(
        self,
        tm: bz.TermManager,
        enc: BitwuzlaEncoder,
        solver: bz.Bitwuzla,
        out_term: bz.Term,
        out_width: int,
        first_val: int,
        queries: int,
    ) -> SynthResult:
        m = bitmask(out_width)
        timed_out = False

        lo_bound = 0
        hi_bound = first_val
        while lo_bound < hi_bound:
            mid = (lo_bound + hi_bound) // 2
            solver.push(1)
            solver.assert_formula(
                tm.mk_term(bz.Kind.BV_ULE, [out_term, enc.bv_const(mid, out_width)])
            )
            queries += 1
            r = solver.check_sat()
            if r == bz.Result.SAT:
                v = int(solver.get_value(out_term).value(10))
                hi_bound = min(mid, v)
            elif r == bz.Result.UNSAT:
                lo_bound = mid + 1
            else:
                timed_out = True
                solver.pop(1)
                break
            solver.pop(1)
        exact_lo = lo_bound

        lo_bound = max(first_val, exact_lo)
        hi_bound = m
        while lo_bound < hi_bound:
            mid = (lo_bound + hi_bound + 1) // 2
            solver.push(1)
            solver.assert_formula(
                tm.mk_term(bz.Kind.BV_UGE, [out_term, enc.bv_const(mid, out_width)])
            )
            queries += 1
            r = solver.check_sat()
            if r == bz.Result.SAT:
                v = int(solver.get_value(out_term).value(10))
                lo_bound = max(mid, v)
            elif r == bz.Result.UNSAT:
                hi_bound = mid - 1
            else:
                timed_out = True
                solver.pop(1)
                break
            solver.pop(1)
        exact_hi = hi_bound

        return SynthResult(
            UConstRange(out_width, exact_lo, exact_hi),
            timed_out=timed_out,
            smt_queries=queries,
        )

    def _synth_scr(
        self,
        tm: bz.TermManager,
        enc: BitwuzlaEncoder,
        solver: bz.Bitwuzla,
        out_term: bz.Term,
        out_width: int,
        first_val_u: int,
        queries: int,
    ) -> SynthResult:
        smin = signed_min(out_width)
        smax = signed_max(out_width)
        first_s = to_signed(first_val_u, out_width)
        timed_out = False

        lo_bound = smin
        hi_bound = first_s
        while lo_bound < hi_bound:
            mid = (lo_bound + hi_bound) // 2
            solver.push(1)
            solver.assert_formula(
                tm.mk_term(bz.Kind.BV_SLE, [out_term, enc.bv_const(mid, out_width)])
            )
            queries += 1
            r = solver.check_sat()
            if r == bz.Result.SAT:
                v = to_signed(int(solver.get_value(out_term).value(10)), out_width)
                hi_bound = min(mid, v)
            elif r == bz.Result.UNSAT:
                lo_bound = mid + 1
            else:
                timed_out = True
                solver.pop(1)
                break
            solver.pop(1)
        exact_lo = lo_bound

        lo_bound = max(first_s, exact_lo)
        hi_bound = smax
        while lo_bound < hi_bound:
            mid = (lo_bound + hi_bound + 1) // 2
            solver.push(1)
            solver.assert_formula(
                tm.mk_term(bz.Kind.BV_SGE, [out_term, enc.bv_const(mid, out_width)])
            )
            queries += 1
            r = solver.check_sat()
            if r == bz.Result.SAT:
                v = to_signed(int(solver.get_value(out_term).value(10)), out_width)
                lo_bound = max(mid, v)
            elif r == bz.Result.UNSAT:
                hi_bound = mid - 1
            else:
                timed_out = True
                solver.pop(1)
                break
            solver.pop(1)
        exact_hi = hi_bound

        return SynthResult(
            SConstRange(out_width, exact_lo, exact_hi),
            timed_out=timed_out,
            smt_queries=queries,
        )

    def synthesize_parametric_rules(
        self,
        pat: Pattern,
        domain: DomainKind,
        width: int,
    ) -> tuple[list[ParametricRule], int]:
        """Synthesize universal QF_BV-proven parametric rules for `pat` (generalizes over all K).

        Zero pattern-specific rules: enumerates candidate input index bindings on linear/
        bitwise/select patterns and asks Bitwuzla whether the relational postcondition
        holds across ALL concrete bitvectors and ALL symbolic parameter masks/bounds.
        """
        nonlinear_ops = {
            Op.MUL,
            Op.MUL_NSW,
            Op.MUL_NUW,
            Op.MUL_NSW_NUW,
            Op.UDIV,
            Op.UDIV_EXACT,
            Op.SDIV,
            Op.SDIV_EXACT,
            Op.UREM,
            Op.SREM,
        }
        if (
            pat.root_type is not NodeType.INT
            or pat.num_instructions < 2
            or width < 2
            or any(n.op in nonlinear_ops for n in pat.nodes)
        ):
            return [], 0

        int_indices = [idx for idx, inp in enumerate(pat.inputs) if inp.ty is NodeType.INT]
        if not int_indices or len(int_indices) > 3:
            return [], 0

        tm = bz.TermManager()
        enc = BitwuzlaEncoder(tm, width)
        in_terms, out_term, defined = enc.encode_pattern(pat, var_prefix="p")
        in_list = [in_terms[inp.name] for inp in pat.inputs]
        queries = 0
        rules: list[ParametricRule] = []

        def check_valid(assumptions: list[bz.Term], bad_post: bz.Term) -> bool:
            nonlocal queries
            s_sat = self._new_solver(tm)
            s_sat.assert_formula(defined)
            for a_term in assumptions:
                s_sat.assert_formula(a_term)
            queries += 1
            if s_sat.check_sat() != bz.Result.SAT:
                return False

            s_unsat = self._new_solver(tm)
            s_unsat.assert_formula(defined)
            for a_term in assumptions:
                s_unsat.assert_formula(a_term)
            s_unsat.assert_formula(bad_post)
            queries += 1
            return bool(s_unsat.check_sat() == bz.Result.UNSAT)

        if domain is DomainKind.KNOWN_BITS:
            # Contiguous low-mask `low_m = (1 << k) - 1`: `low_m != 0 && (low_m & (low_m + 1)) == 0`
            low_m = tm.mk_const(enc.bvN, "low_m")
            m_plus_1 = tm.mk_term(bz.Kind.BV_ADD, [low_m, enc.oneN])
            is_contig = enc.mk_and([
                tm.mk_term(bz.Kind.DISTINCT, [low_m, enc.zeroN]),
                tm.mk_term(
                    bz.Kind.EQUAL,
                    [tm.mk_term(bz.Kind.BV_AND, [low_m, m_plus_1]), enc.zeroN],
                ),
            ])
            bad_out = tm.mk_term(
                bz.Kind.DISTINCT, [tm.mk_term(bz.Kind.BV_AND, [out_term, low_m]), enc.zeroN]
            )

            for i in int_indices:
                pre_tz = tm.mk_term(
                    bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_AND, [in_list[i], low_m]), enc.zeroN]
                )
                if check_valid([is_contig, pre_tz], bad_out):
                    rules.append(
                        ParametricRule(
                            ParametricRuleKind.KB_PRESERVE_TRAILING_ZEROS, i, -1, smt_verified=True
                        )
                    )

                pre_to = tm.mk_term(
                    bz.Kind.EQUAL, [tm.mk_term(bz.Kind.BV_AND, [in_list[i], low_m]), low_m]
                )
                if check_valid([is_contig, pre_to], bad_out):
                    rules.append(
                        ParametricRule(
                            ParametricRuleKind.KB_CLEAR_TRAILING_ONES, i, -1, smt_verified=True
                        )
                    )

        elif domain is DomainKind.UCONST_RANGE:
            hi_b = tm.mk_const(enc.bvN, "hi_b")
            hi_minus_1 = tm.mk_term(bz.Kind.BV_SUB, [hi_b, enc.oneN])

            for b_idx in int_indices:
                c_b = in_list[b_idx]
                b_ge_1 = tm.mk_term(bz.Kind.BV_UGE, [c_b, enc.oneN])
                b_le_hi = tm.mk_term(bz.Kind.BV_ULE, [c_b, hi_b])
                bad_lt = tm.mk_term(bz.Kind.BV_UGT, [out_term, hi_minus_1])
                bad_le = tm.mk_term(bz.Kind.BV_UGT, [out_term, hi_b])

                if check_valid([b_ge_1, b_le_hi], bad_lt):
                    rules.append(
                        ParametricRule(
                            ParametricRuleKind.UCR_LT_SINGLE_BOUND, b_idx, -1, smt_verified=True
                        )
                    )
                    continue

                for fb_idx in int_indices:
                    if fb_idx == b_idx:
                        continue
                    c_fb = in_list[fb_idx]
                    fb_lt = tm.mk_term(bz.Kind.BV_ULE, [c_fb, hi_minus_1])
                    if check_valid([b_ge_1, b_le_hi, fb_lt], bad_lt):
                        rules.append(
                            ParametricRule(
                                ParametricRuleKind.UCR_LT_BOUND_WITH_FALLBACK,
                                b_idx,
                                fb_idx,
                                smt_verified=True,
                            )
                        )
                    else:
                        fb_le = tm.mk_term(bz.Kind.BV_ULE, [c_fb, hi_b])
                        if check_valid([b_le_hi, fb_le], bad_le):
                            rules.append(
                                ParametricRule(
                                    ParametricRuleKind.UCR_LE_BOUND_WITH_FALLBACK,
                                    b_idx,
                                    fb_idx,
                                    smt_verified=True,
                                )
                            )

        elif domain is DomainKind.SCONST_RANGE:
            hi_s = tm.mk_const(enc.bvN, "hi_s")
            hi_s_minus_1 = tm.mk_term(bz.Kind.BV_SUB, [hi_s, enc.oneN])
            bad_scr = tm.mk_term(
                bz.Kind.OR,
                [
                    tm.mk_term(bz.Kind.BV_SLT, [out_term, enc.zeroN]),
                    tm.mk_term(bz.Kind.BV_SGT, [out_term, hi_s_minus_1]),
                ],
            )
            for b_idx in int_indices:
                c_b = in_list[b_idx]
                b_pos = tm.mk_term(bz.Kind.BV_SGE, [c_b, enc.oneN])
                b_le_hi = tm.mk_term(bz.Kind.BV_SLE, [c_b, hi_s])
                if check_valid([b_pos, b_le_hi], bad_scr):
                    rules.append(
                        ParametricRule(
                            ParametricRuleKind.SCR_NONNEG_LT_SINGLE_BOUND,
                            b_idx,
                            -1,
                            smt_verified=True,
                        )
                    )
                    continue
                for fb_idx in int_indices:
                    if fb_idx == b_idx:
                        continue
                    c_fb = in_list[fb_idx]
                    fb_nonneg = tm.mk_term(bz.Kind.BV_SGE, [c_fb, enc.zeroN])
                    fb_lt = tm.mk_term(bz.Kind.BV_SLE, [c_fb, hi_s_minus_1])
                    if check_valid([b_pos, b_le_hi, fb_nonneg, fb_lt], bad_scr):
                        rules.append(
                            ParametricRule(
                                ParametricRuleKind.SCR_NONNEG_LT_BOUND_FALLBACK,
                                b_idx,
                                fb_idx,
                                smt_verified=True,
                            )
                        )

        return rules, queries

    def single_op_best(
        self,
        op: Op,
        domain: DomainKind,
        width: int,
        arg_vals: tuple[DomainVal, ...],
    ) -> DomainVal:
        """Best abstract transformer for a single instruction (cached)."""
        key = (op, domain, width, arg_vals)
        cached = self._single_op_cache.get(key)
        if cached is not None:
            return cached
        pb = PatternBuilder()
        arg_tys = op_arg_types(op)
        in_vars = [pb.var(f"a{i}", ty) for i, ty in enumerate(arg_tys)]
        root = pb.op(op, *in_vars)
        single_pat = pb.build(root)
        res = self.synthesize_best(single_pat, domain, width, arg_vals).output
        self._single_op_cache[key] = res
        return res

    def eval_sequential_best(
        self,
        pat: Pattern,
        domain: DomainKind,
        width: int,
        inputs: tuple[DomainVal, ...],
    ) -> DomainVal:
        """Compute pat#_seq(inputs): sequential composition of best per-op transformers (Def 3.9)."""
        env: dict[str, DomainVal] = {
            inp.name: aval for inp, aval in zip(pat.inputs, inputs, strict=True)
        }
        for node in pat.nodes:
            arg_vals = tuple(env[a] for a in node.args)
            env[node.id] = self.single_op_best(node.op, domain, width, arg_vals)
        return env[pat.root]

    def verify_entry_sound(
        self,
        pat: Pattern,
        width: int,
        inputs: tuple[DomainVal, ...],
        output: DomainVal,
    ) -> bool:
        """Primary Bitwuzla SMT check; independent LangRef 2w-bit audit lives in `audit.py`."""
        tm = bz.TermManager()
        enc = BitwuzlaEncoder(tm, width)
        in_terms, out_term, defined = enc.encode_pattern(pat)
        solver = self._new_solver(tm)
        solver.assert_formula(defined)
        for inp, aval in zip(pat.inputs, inputs, strict=True):
            solver.assert_formula(enc.encode_membership(in_terms[inp.name], aval))
        solver.assert_formula(tm.mk_term(bz.Kind.NOT, [enc.encode_membership(out_term, output)]))
        return bool(solver.check_sat() == bz.Result.UNSAT)

    def solve_concrete_counterexample(
        self,
        target: IRValue,
        def_map: dict[str, IRInst],
        block_facts: dict[str, ReducedProduct],
        var_names: dict[str, str],
        failure_kind: str,
        *,
        limit: int = 0,
        align: int = 1,
        var_limit: IRValue | None = None,
    ) -> dict[str, Any] | None:
        """Use Bitwuzla to find a real concrete input assignment triggering an alarm."""
        from .llvm_parser import ConstInt, SSARef, UndefVal

        if target.width <= 0:
            return None

        tm = bz.TermManager()
        enc = BitwuzlaEncoder(tm, target.width)
        solver = self._new_solver(tm)
        term_cache: dict[tuple[str, int], bz.Term] = {}
        leaf_terms: list[tuple[str, str, int, bz.Term]] = []
        visiting: set[str] = set()

        def encode_val(v: IRValue, depth: int) -> bz.Term:
            vw = v.width if v.width > 0 else 64
            if isinstance(v, ConstInt):
                return tm.mk_bv_value(tm.mk_bv_sort(vw), str(to_unsigned(v.value, vw)), 10)
            if isinstance(v, UndefVal):
                key = (f"__undef_{id(v)}", vw)
                if key not in term_cache:
                    t = tm.mk_const(tm.mk_bv_sort(vw), f"undef_{len(leaf_terms)}")
                    term_cache[key] = t
                    leaf_terms.append(("undef", str(v), vw, t))
                return term_cache[key]

            assert isinstance(v, SSARef)
            key = (v.name, vw)
            if key in term_cache:
                return term_cache[key]

            def make_leaf(tag: str | None = None) -> bz.Term:
                disp = tag or var_names.get(v.name, v.name.lstrip("%"))
                t = tm.mk_const(tm.mk_bv_sort(vw), f"v_{len(leaf_terms)}_{disp}")
                term_cache[key] = t
                leaf_terms.append((v.name, disp, vw, t))
                if v.name in block_facts and block_facts[v.name].width == vw:
                    bf = block_facts[v.name]
                    solver.assert_formula(enc.encode_membership(t, bf.kb))
                    solver.assert_formula(enc.encode_membership(t, bf.ucr))
                    solver.assert_formula(enc.encode_membership(t, bf.scr))
                return t

            if depth > 8 or v.name in visiting:
                return make_leaf()
            inst = def_map.get(v.name)
            if inst is None:
                return make_leaf()

            visiting.add(v.name)
            res_t: bz.Term
            if inst.kind == "cast_width" and inst.args:
                src_v = inst.args[0]
                src_w = int(inst.extra.get("src_width", src_v.width or vw))
                dst_w = int(inst.extra.get("dst_width", vw))
                cop = str(inst.extra.get("cast_op", "zext"))
                st = encode_val(src_v, depth + 1)
                if cop == "trunc" and dst_w < src_w:
                    res_t = tm.mk_term(bz.Kind.BV_EXTRACT, [st], [dst_w - 1, 0])
                elif cop == "zext" and dst_w > src_w:
                    res_t = tm.mk_term(bz.Kind.BV_ZERO_EXTEND, [st], [dst_w - src_w])
                elif cop == "sext" and dst_w > src_w:
                    res_t = tm.mk_term(bz.Kind.BV_SIGN_EXTEND, [st], [dst_w - src_w])
                else:
                    res_t = st
            elif inst.kind == "op" and inst.op is not None:
                op_args = tuple(encode_val(a, depth + 1) for a in inst.args)
                res_t, ok_cond = enc.encode_op(inst.op, op_args)
                solver.assert_formula(ok_cond)
            else:
                visiting.discard(v.name)
                return make_leaf()

            visiting.discard(v.name)
            term_cache[key] = res_t
            if v.name in block_facts and block_facts[v.name].width == vw:
                bf = block_facts[v.name]
                solver.assert_formula(enc.encode_membership(res_t, bf.kb))
                solver.assert_formula(enc.encode_membership(res_t, bf.ucr))
                solver.assert_formula(enc.encode_membership(res_t, bf.scr))
            return res_t

        target_t = encode_val(target, 0)
        tw = target.width
        sort_t = tm.mk_bv_sort(tw)
        zero_t = tm.mk_bv_value(sort_t, "0", 10)
        violation_desc = failure_kind

        if failure_kind == "ge_limit":
            lim_t = tm.mk_bv_value(sort_t, str(to_unsigned(limit, tw)), 10)
            solver.assert_formula(tm.mk_term(bz.Kind.BV_UGE, [target_t, lim_t]))
            violation_desc = f"value >= {limit} (bounds [0, {max(0, limit - 1)}])"
        elif failure_kind == "ge_var_limit" and var_limit is not None:
            lim_t = encode_val(var_limit, 0)
            solver.assert_formula(tm.mk_term(bz.Kind.BV_UGE, [target_t, lim_t]))
            lim_lbl = var_names.get(getattr(var_limit, "name", ""), str(var_limit))
            violation_desc = f"index >= {lim_lbl}"
        elif failure_kind == "eq_zero":
            solver.assert_formula(tm.mk_term(bz.Kind.EQUAL, [target_t, zero_t]))
            violation_desc = "divisor == 0"
        elif failure_kind == "misaligned":
            mask_t = tm.mk_bv_value(sort_t, str(to_unsigned(max(0, align - 1), tw)), 10)
            masked = tm.mk_term(bz.Kind.BV_AND, [target_t, mask_t])
            solver.assert_formula(tm.mk_term(bz.Kind.DISTINCT, [masked, zero_t]))
            violation_desc = f"(addr & {max(0, align - 1)}) != 0"
        elif failure_kind == "s_lt_zero":
            solver.assert_formula(tm.mk_term(bz.Kind.BV_SLT, [target_t, zero_t]))
            violation_desc = "signed value < 0"
        elif failure_kind == "u_ge_width":
            w_t = tm.mk_bv_value(sort_t, str(to_unsigned(limit, tw)), 10)
            solver.assert_formula(tm.mk_term(bz.Kind.BV_UGE, [target_t, w_t]))
            violation_desc = f"shift >= {limit}"
        else:
            return None

        if solver.check_sat() != bz.Result.SAT:
            return None

        inputs_out: dict[str, int] = {}
        for _, disp, vw, lt in leaf_terms:
            val_u = int(solver.get_value(lt).value(10))
            val_s = to_signed(val_u, vw)
            inputs_out[disp] = val_s if val_s < 0 and failure_kind == "s_lt_zero" else val_u

        checked_u = int(solver.get_value(target_t).value(10))
        checked_val = (
            to_signed(checked_u, tw)
            if (failure_kind == "s_lt_zero" and to_signed(checked_u, tw) < 0)
            else checked_u
        )
        return {
            "inputs": inputs_out,
            "checked_value": checked_val,
            "violation": violation_desc,
        }
