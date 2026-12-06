"""SimplyTheBest-powered static analyzer for safety verification & false-positive reduction.

Implements:
  - Figure 2 (Demand-driven abstract domain analysis over LLVM SSA IR)
  - Figure 3 & Definition 3.11 (Multi-pattern lookup-table deployment with effective depth)
  - Section 4.1 (Backward SSA DAG pattern slicing with SSA reuse preservation)
  - Section 4.3 (Abstract input profiling hook for reduced canonical patterns)
  - Worklist fixpoint CFG reachability & per-edge relational/bitmask branch refinement
  - Predecessor-edge `phi` evaluation and pointer-offset GEP bounds tracking
  - 7 static analysis rule IDs: div-by-zero, shift-ub, buffer-oob,
    alignment, integer-overflow, signed-nonneg, and assert-violation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any

from .base_transformers import eval_base_op
from .domains import (
    DomainKind,
    DomainVal,
    KnownBits,
    ReducedProduct,
    SConstRange,
    UConstRange,
    bitmask,
    domain_bottom,
    domain_constant,
    domain_join,
    domain_leq,
    domain_meet,
    domain_top,
    signed_max,
    signed_min,
    to_signed,
    to_unsigned,
)
from .ir import (
    COMMUTATIVE_OPS,
    ICMP_FLIP,
    NodeType,
    Op,
    Pattern,
    PatternBuilder,
    canonicalize_pattern,
)
from .llvm_parser import ConstInt, IRFunction, IRInst, IRModule, IRValue, SSARef, UndefVal
from .tables import TableLibrary


@dataclass(frozen=True)
class SafetyFinding:
    rule_id: str
    status: str  # safe | alarm | unreachable
    source_file: str
    function: str
    line_no: int
    message: str
    expression: str
    abstract_value: str
    col_no: int = 0
    subject: str = ""
    witness_rules: tuple[str, ...] = ()
    baseline_abstract_value: str = ""
    baseline_message: str = ""
    obligation: dict[str, Any] = field(default_factory=dict)
    dag_trace: dict[str, Any] | None = None
    counterexample: dict[str, Any] | None = None

    def alarm_key(self) -> str:
        """Stable location + obligation identity for alarm-set inclusion checks."""
        return f"{self.function}:{self.line_no}:{self.rule_id}:{self.expression}"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "rule_id": self.rule_id,
            "status": self.status,
            "source_file": self.source_file,
            "function": self.function,
            "line_no": self.line_no,
            "col_no": self.col_no,
            "subject": self.subject,
            "message": self.message,
            "expression": self.expression,
            "abstract_value": self.abstract_value,
            "witness_rules": list(self.witness_rules),
            "alarm_key": self.alarm_key(),
        }
        if self.baseline_abstract_value:
            d["baseline_abstract_value"] = self.baseline_abstract_value
        if self.baseline_message:
            d["baseline_message"] = self.baseline_message
        if self.obligation:
            d["obligation"] = self.obligation
        if self.dag_trace is not None:
            d["dag_trace"] = self.dag_trace
        if self.counterexample is not None:
            d["counterexample"] = self.counterexample
        return d


@dataclass
class AnalysisMetrics:
    total_queries: dict[str, int] = field(default_factory=lambda: {d.value: 0 for d in DomainKind})
    improved_queries: dict[str, int] = field(
        default_factory=lambda: {d.value: 0 for d in DomainKind}
    )
    bits_added: dict[str, float] = field(default_factory=lambda: {d.value: 0.0 for d in DomainKind})
    baseline_bits: dict[str, float] = field(
        default_factory=lambda: {d.value: 0.0 for d in DomainKind}
    )
    elapsed_ms: float = 0.0
    pattern_hits: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_queries": dict(self.total_queries),
            "improved_queries": dict(self.improved_queries),
            "bits_added": {k: round(v, 3) for k, v in self.bits_added.items()},
            "baseline_bits": {k: round(v, 3) for k, v in self.baseline_bits.items()},
            "elapsed_ms": round(self.elapsed_ms, 3),
            "pattern_hits": dict(self.pattern_hits),
        }


@dataclass
class AnalysisReport:
    findings: list[SafetyFinding]
    metrics: AnalysisMetrics

    @property
    def alarms(self) -> list[SafetyFinding]:
        return [f for f in self.findings if f.status == "alarm"]

    @property
    def safe_checks(self) -> list[SafetyFinding]:
        return [f for f in self.findings if f.status == "safe"]

    @property
    def unreachable_checks(self) -> list[SafetyFinding]:
        return [f for f in self.findings if f.status == "unreachable"]

    @property
    def total_checks(self) -> int:
        return len(self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_checks": self.total_checks,
            "safe": len(self.safe_checks),
            "alarms": len(self.alarms),
            "unreachable": len(self.unreachable_checks),
            "metrics": self.metrics.to_dict(),
            "findings": [f.to_dict() for f in self.findings],
        }


class PatternMiner:
    """Pass 1 hook (Section 4.1): records backward SSA DAGs seen during analysis queries."""

    def __init__(self) -> None:
        self.patterns: dict[DomainKind, dict[int, dict[str, tuple[Pattern, int]]]] = {
            dk: {} for dk in DomainKind
        }
        self.alarm_patterns: dict[DomainKind, dict[int, set[str]]] = {
            dk: {} for dk in DomainKind
        }

    def record(self, domain: DomainKind, width: int, pat: Pattern, at_alarm: bool = False) -> None:
        if pat.num_instructions == 0:
            return
        canon = canonicalize_pattern(pat)
        key = canon.format_expr()
        wmap = self.patterns[domain].setdefault(width, {})
        if key in wmap:
            prev_pat, cnt = wmap[key]
            wmap[key] = (prev_pat, cnt + 1)
        else:
            wmap[key] = (canon, 1)
        if at_alarm:
            self.alarm_patterns[domain].setdefault(width, set()).add(key)


class InputProfiler:
    """Pass 2 hook (Section 4.3): deploys stub transformers to collect observed S_pat."""

    def __init__(self, patterns: dict[tuple[DomainKind, int], list[Pattern]]) -> None:
        self._by_root: dict[tuple[DomainKind, int, Op], list[Pattern]] = {}
        self.observed: dict[tuple[DomainKind, int, str], dict[tuple[DomainVal, ...], int]] = {}
        self.pattern_by_key: dict[tuple[DomainKind, int, str], Pattern] = {}

        for (dk, width), pats in patterns.items():
            for pat in pats:
                rn = pat.root_node
                if rn is None:
                    continue
                self._by_root.setdefault((dk, width, rn.op), []).append(pat)
                k = (dk, width, pat.format_expr())
                self.pattern_by_key[k] = pat
                self.observed.setdefault(k, {})

    def candidates(self, domain: DomainKind, width: int, root_op: Op) -> list[Pattern]:
        return self._by_root.get((domain, width, root_op), [])

    def record_input(
        self,
        domain: DomainKind,
        width: int,
        pat: Pattern,
        inputs: tuple[DomainVal, ...],
    ) -> None:
        k = (domain, width, pat.format_expr())
        bucket = self.observed.setdefault(k, {})
        bucket[inputs] = bucket.get(inputs, 0) + 1


def _inst_pattern_width(inst: IRInst) -> int:
    """The uniform integer bitwidth N for a pattern node (i1 ops use cmp_width or operand width)."""
    if inst.op is None:
        return 0
    if inst.op in (Op.ZEXT, Op.SEXT):
        return inst.width
    if inst.op is Op.TRUNC:
        return inst.args[0].width if inst.args else 0
    if inst.width == 1 and "cmp_width" in inst.extra:
        return int(inst.extra["cmp_width"])
    return inst.width


def slice_ssa_dag(
    root_inst: IRInst,
    def_map: dict[str, IRInst],
    budget: int,
    target_width: int,
) -> Pattern | None:
    """Slice backward SSA DAG rooted at `root_inst` within `budget` (Section 4.1)."""
    if root_inst.kind != "op" or root_inst.op is None or target_width <= 0:
        return None

    pb = PatternBuilder()
    ssa_to_ref: dict[str, str] = {}
    leaf_counter = 0

    def is_compatible(inst: IRInst) -> bool:
        if inst.kind != "op" or inst.op is None:
            return False
        pw = _inst_pattern_width(inst)
        if pw != target_width:
            return False
        return all(a.width in (1, target_width) for a in inst.args)

    def expand_val(val: IRValue, rem: int, visiting: set[str]) -> str:
        nonlocal leaf_counter
        ty = NodeType.BOOL if val.width == 1 else NodeType.INT
        if isinstance(val, (ConstInt, UndefVal)):
            cname = f"c{leaf_counter}"
            leaf_counter += 1
            return pb.var(cname, ty)

        if val.name in ssa_to_ref:
            return ssa_to_ref[val.name]

        inst = def_map.get(val.name)
        if rem <= 0 or inst is None or val.name in visiting or not is_compatible(inst):
            ref = pb.var(val.name, ty)
            ssa_to_ref[val.name] = ref
            return ref

        visiting.add(val.name)
        arg_refs = tuple(expand_val(a, rem - 1, visiting) for a in inst.args)
        visiting.remove(val.name)
        assert inst.op is not None
        ref = pb.op(inst.op, *arg_refs)
        ssa_to_ref[val.name] = ref
        return ref

    if not is_compatible(root_inst):
        return None

    root_visiting = {root_inst.result} if root_inst.result else set()
    root_args = tuple(expand_val(a, max(0, budget - 1), root_visiting) for a in root_inst.args)
    root_ref = pb.op(root_inst.op, *root_args)
    return pb.build(root_ref)


def match_ir_pattern(
    pat: Pattern,
    root_inst: IRInst,
    def_map: dict[str, IRInst],
    target_width: int,
) -> dict[str, IRValue] | None:
    """Match a Pattern directly against an LLVM IR instruction rooted at `root_inst`."""
    p_nmap = pat.node_map
    p_imap = pat.input_map

    def val_matches_type(val: IRValue, ty: NodeType) -> bool:
        return val.width == (1 if ty is NodeType.BOOL else target_width)

    def unify_inst(
        p_node_id: str, inst: IRInst, subst: dict[str, IRValue]
    ) -> list[dict[str, IRValue]]:
        if inst.kind != "op" or inst.op is None:
            return []
        if _inst_pattern_width(inst) != target_width:
            return []
        pn = p_nmap[p_node_id]

        alignments: list[tuple[IRValue, ...]] = []
        if pn.op == inst.op:
            alignments.append(inst.args)
            if pn.op in COMMUTATIVE_OPS and len(inst.args) == 2 and inst.args[0] != inst.args[1]:
                alignments.append((inst.args[1], inst.args[0]))
        elif ICMP_FLIP.get(inst.op) == pn.op or ICMP_FLIP.get(pn.op) == inst.op:
            alignments.append((inst.args[1], inst.args[0]))

        out: list[dict[str, IRValue]] = []
        for ir_args in alignments:
            states = [subst]
            for pa, ia in zip(pn.args, ir_args, strict=True):
                next_states: list[dict[str, IRValue]] = []
                for st in states:
                    next_states.extend(unify_ref(pa, ia, st))
                states = next_states
                if not states:
                    break
            out.extend(states)
        return out

    def unify_ref(
        p_ref: str, ir_val: IRValue, subst: dict[str, IRValue]
    ) -> list[dict[str, IRValue]]:
        if p_ref in p_imap:
            if not val_matches_type(ir_val, p_imap[p_ref].ty):
                return []
            if p_ref in subst:
                return [subst] if subst[p_ref] == ir_val else []
            nxt = dict(subst)
            nxt[p_ref] = ir_val
            return [nxt]
        if not isinstance(ir_val, SSARef):
            return []
        sub_inst = def_map.get(ir_val.name)
        if sub_inst is None:
            return []
        return unify_inst(p_ref, sub_inst, subst)

    if pat.root not in p_nmap:
        return None
    results = unify_inst(pat.root, root_inst, {})
    return results[0] if results else None


def _cast_domain_width(
    val: DomainVal,
    cast_op: str,
    src_w: int,
    dst_w: int,
) -> DomainVal:
    """Sound width-changing cast (zext/sext/trunc/freeze) across domains."""
    if cast_op == "freeze":
        return val
    if val.is_bottom:
        if isinstance(val, KnownBits):
            return KnownBits.bottom(dst_w)
        if isinstance(val, UConstRange):
            return UConstRange.bottom(dst_w)
        return SConstRange.bottom(dst_w)

    dst_m = bitmask(dst_w)

    if isinstance(val, KnownBits):
        if cast_op == "trunc":
            return KnownBits(dst_w, val.zeros & dst_m, val.ones & dst_m)
        if cast_op == "zext":
            hi_zeros = dst_m ^ bitmask(src_w)
            return KnownBits(dst_w, val.zeros | hi_zeros, val.ones)
        if cast_op == "sext":
            hi_mask = dst_m ^ bitmask(src_w)
            if val.is_non_negative:
                return KnownBits(dst_w, val.zeros | hi_mask, val.ones)
            if val.is_negative:
                return KnownBits(dst_w, val.zeros, val.ones | hi_mask)
            return KnownBits(dst_w, val.zeros, val.ones)

    if isinstance(val, UConstRange):
        if cast_op == "zext":
            return UConstRange(dst_w, val.lo, val.hi)
        if cast_op == "trunc":
            if val.hi <= dst_m:
                return UConstRange(dst_w, val.lo, val.hi)
            return UConstRange.top(dst_w)
        if cast_op == "sext":
            sign_src = 1 << (src_w - 1)
            if val.hi < sign_src:
                return UConstRange(dst_w, val.lo, val.hi)
            if val.lo >= sign_src:
                s_lo = to_signed(val.lo, src_w)
                s_hi = to_signed(val.hi, src_w)
                return UConstRange(dst_w, to_unsigned(s_lo, dst_w), to_unsigned(s_hi, dst_w))
            return UConstRange.top(dst_w)

    if isinstance(val, SConstRange):
        if cast_op == "sext":
            return SConstRange(dst_w, val.lo, val.hi)
        if cast_op == "zext":
            if val.lo >= 0:
                return SConstRange(dst_w, val.lo, val.hi)
            if val.hi < 0:
                return SConstRange(dst_w, to_unsigned(val.lo, src_w), to_unsigned(val.hi, src_w))
            return SConstRange(dst_w, 0, bitmask(src_w))
        if cast_op == "trunc":
            if signed_min(dst_w) <= val.lo and val.hi <= signed_max(dst_w):
                return SConstRange(dst_w, val.lo, val.hi)
            return SConstRange.top(dst_w)

    return domain_top(
        DomainKind.KNOWN_BITS
        if isinstance(val, KnownBits)
        else (DomainKind.UCONST_RANGE if isinstance(val, UConstRange) else DomainKind.SCONST_RANGE),
        dst_w,
    )


_ICMP_FLIP_BOTH: dict[Op, Op] = {
    Op.ICMP_EQ: Op.ICMP_EQ,
    Op.ICMP_NE: Op.ICMP_NE,
    Op.ICMP_ULT: Op.ICMP_UGT,
    Op.ICMP_ULE: Op.ICMP_UGE,
    Op.ICMP_UGT: Op.ICMP_ULT,
    Op.ICMP_UGE: Op.ICMP_ULE,
    Op.ICMP_SLT: Op.ICMP_SGT,
    Op.ICMP_SLE: Op.ICMP_SGE,
    Op.ICMP_SGT: Op.ICMP_SLT,
    Op.ICMP_SGE: Op.ICMP_SLE,
}

_ICMP_NEGATE: dict[Op, Op] = {
    Op.ICMP_EQ: Op.ICMP_NE,
    Op.ICMP_NE: Op.ICMP_EQ,
    Op.ICMP_ULT: Op.ICMP_UGE,
    Op.ICMP_ULE: Op.ICMP_UGT,
    Op.ICMP_UGT: Op.ICMP_ULE,
    Op.ICMP_UGE: Op.ICMP_ULT,
    Op.ICMP_SLT: Op.ICMP_SGE,
    Op.ICMP_SLE: Op.ICMP_SGT,
    Op.ICMP_SGT: Op.ICMP_SLE,
    Op.ICMP_SGE: Op.ICMP_SLT,
}


def _refine_var_by_rhs_product(
    op: Op,
    w: int,
    rhs_prod: ReducedProduct,
) -> ReducedProduct | None:
    """Refine LHS variable `x` given `op(x, y)` holds and `y ∈ rhs_prod`."""
    if rhs_prod.is_bottom:
        return ReducedProduct.bottom(w)

    m = bitmask(w)
    smin = signed_min(w)
    smax = signed_max(w)
    kb = KnownBits.top(w)
    ucr = UConstRange.top(w)
    scr = SConstRange.top(w)

    if op is Op.ICMP_EQ:
        return rhs_prod
    if op is Op.ICMP_NE:
        if rhs_prod.ucr.is_constant:
            c_u = rhs_prod.ucr.lo
            if c_u == 0:
                ucr = UConstRange(w, 1, m)
            elif c_u == m:
                ucr = UConstRange(w, 0, m - 1)
        if rhs_prod.scr.is_constant:
            c_s = rhs_prod.scr.lo
            if c_s == smin:
                scr = SConstRange(w, smin + 1, smax)
            elif c_s == smax:
                scr = SConstRange(w, smin, smax - 1)
        return ReducedProduct(kb, ucr, scr).reduce()

    if op is Op.ICMP_ULT:
        # x < y <= rhs.ucr.hi  =>  x <= rhs.ucr.hi - 1
        ucr = UConstRange.bottom(w) if rhs_prod.ucr.hi == 0 else UConstRange(w, 0, rhs_prod.ucr.hi - 1)
    elif op is Op.ICMP_ULE:
        ucr = UConstRange(w, 0, rhs_prod.ucr.hi)
    elif op is Op.ICMP_UGT:
        # x > y >= rhs.ucr.lo  =>  x >= rhs.ucr.lo + 1
        ucr = UConstRange.bottom(w) if rhs_prod.ucr.lo == m else UConstRange(w, rhs_prod.ucr.lo + 1, m)
    elif op is Op.ICMP_UGE:
        ucr = UConstRange(w, rhs_prod.ucr.lo, m)
    elif op is Op.ICMP_SLT:
        scr = (
            SConstRange.bottom(w)
            if rhs_prod.scr.hi == smin
            else SConstRange(w, smin, rhs_prod.scr.hi - 1)
        )
    elif op is Op.ICMP_SLE:
        scr = SConstRange(w, smin, rhs_prod.scr.hi)
    elif op is Op.ICMP_SGT:
        scr = (
            SConstRange.bottom(w)
            if rhs_prod.scr.lo == smax
            else SConstRange(w, rhs_prod.scr.lo + 1, smax)
        )
    elif op is Op.ICMP_SGE:
        scr = SConstRange(w, rhs_prod.scr.lo, smax)
    else:
        return None

    return ReducedProduct(kb, ucr, scr).reduce()


RelFact = tuple[str, Op, str]


@dataclass
class CFGFacts:
    reachable_blocks: set[str]
    block_in: dict[str, dict[str, ReducedProduct]]
    edge_facts: dict[tuple[str, str], dict[str, ReducedProduct]]
    block_rel: dict[str, set[RelFact]] = field(default_factory=dict)


def _has_strict_unsigned_lt(
    idx_v: IRValue,
    lim_v: IRValue,
    idx_prod: ReducedProduct,
    rels: set[RelFact],
    def_map: dict[str, IRInst],
) -> bool:
    """Check whether dominating CFG relational facts prove `idx_v <u lim_v`."""
    if not rels or not isinstance(idx_v, SSARef) or not isinstance(lim_v, SSARef):
        return False

    candidate_pairs: list[tuple[str, str]] = [(idx_v.name, lim_v.name)]
    i_inst = def_map.get(idx_v.name)
    l_inst = def_map.get(lim_v.name)
    if (
        i_inst is not None
        and l_inst is not None
        and i_inst.kind == "cast_width"
        and l_inst.kind == "cast_width"
        and i_inst.extra.get("cast_op") == "zext"
        and l_inst.extra.get("cast_op") == "zext"
        and i_inst.args
        and l_inst.args
        and isinstance(i_inst.args[0], SSARef)
        and isinstance(l_inst.args[0], SSARef)
        and i_inst.args[0].width == l_inst.args[0].width
    ):
        candidate_pairs.append((i_inst.args[0].name, l_inst.args[0].name))

    nonneg = idx_prod.scr.lo >= 0 or idx_prod.kb.is_non_negative
    for lhs_n, rhs_n in candidate_pairs:
        if (lhs_n, Op.ICMP_ULT, rhs_n) in rels:
            return True
        if nonneg and (lhs_n, Op.ICMP_SLT, rhs_n) in rels:
            return True
        for a, r1, mid in rels:
            if a != lhs_n:
                continue
            if r1 is Op.ICMP_ULT and (
                (mid, Op.ICMP_ULT, rhs_n) in rels
                or (mid, Op.ICMP_ULE, rhs_n) in rels
                or (mid, Op.ICMP_EQ, rhs_n) in rels
            ):
                return True
            if r1 in (Op.ICMP_ULE, Op.ICMP_EQ) and (mid, Op.ICMP_ULT, rhs_n) in rels:
                return True
    return False


CacheKey = tuple[str, str, DomainKind, int]


class StaticAnalyzer:
    """Demand-driven static analyzer supporting mining, profiling, and table deployment."""

    def __init__(
        self,
        library: TableLibrary | None = None,
        miner: PatternMiner | None = None,
        profiler: InputProfiler | None = None,
        max_depth: int = 6,
        use_reduced_product: bool = True,
        assumptions: dict[str, dict[str, dict[str, int]]] | None = None,
        collect_traces: bool = False,
    ) -> None:
        self.library = library
        self.miner = miner
        self.profiler = profiler
        self.max_depth = max_depth
        self.use_reduced_product = use_reduced_product
        self.assumptions = assumptions or {}
        self.collect_traces = collect_traces
        self._cex_synth: Any = None

    def _extract_branch_relations(
        self,
        cond_val: IRValue,
        take_true: bool,
        def_map: dict[str, IRInst],
        depth: int = 0,
    ) -> set[RelFact]:
        """Extract exact SSA relational predicates `(lhs, icmp_op, rhs)` implied by a branch."""
        if depth > 4 or not isinstance(cond_val, SSARef):
            return set()
        cond_inst = def_map.get(cond_val.name)
        if cond_inst is None or cond_inst.kind != "op" or cond_inst.op is None:
            return set()

        if cond_inst.width == 1 and cond_inst.op is Op.AND and take_true and len(cond_inst.args) == 2:
            return self._extract_branch_relations(
                cond_inst.args[0], True, def_map, depth + 1
            ) | self._extract_branch_relations(cond_inst.args[1], True, def_map, depth + 1)

        if (
            cond_inst.width == 1
            and cond_inst.op is Op.OR
            and (not take_true)
            and len(cond_inst.args) == 2
        ):
            return self._extract_branch_relations(
                cond_inst.args[0], False, def_map, depth + 1
            ) | self._extract_branch_relations(cond_inst.args[1], False, def_map, depth + 1)

        if cond_inst.width == 1 and cond_inst.op is Op.SELECT and len(cond_inst.args) == 3:
            c0, c_true, c_false = cond_inst.args
            if take_true and isinstance(c_false, ConstInt) and (c_false.value & 1) == 0:
                return self._extract_branch_relations(
                    c0, True, def_map, depth + 1
                ) | self._extract_branch_relations(c_true, True, def_map, depth + 1)
            if (not take_true) and isinstance(c_true, ConstInt) and (c_true.value & 1) == 1:
                return self._extract_branch_relations(
                    c0, False, def_map, depth + 1
                ) | self._extract_branch_relations(c_false, False, def_map, depth + 1)

        if len(cond_inst.args) != 2 or cond_inst.op not in _ICMP_NEGATE:
            return set()

        op = cond_inst.op if take_true else _ICMP_NEGATE[cond_inst.op]
        lhs, rhs = cond_inst.args
        if isinstance(lhs, SSARef) and isinstance(rhs, SSARef) and lhs.width == rhs.width:
            return {(lhs.name, op, rhs.name), (rhs.name, _ICMP_FLIP_BOTH[op], lhs.name)}
        return set()

    def _extract_branch_refinements(
        self,
        cond_val: IRValue,
        take_true: bool,
        def_map: dict[str, IRInst],
        cur_facts: dict[str, ReducedProduct],
        ctx_id: str,
        depth: int = 0,
    ) -> dict[str, ReducedProduct]:
        """Extract sound multi-variable refinements from branch conditions:
          - `icmp pred %x, C` (constant comparisons)
          - `icmp pred %x, %y` (relational two-variable comparisons)
          - `icmp eq/ne (and %x, C_mask), C_val` (bitwise alignment/flag guards)
          - `and i1` / `or i1` / poison-safe `select i1` (conjunctive / De Morgan branch guards)
        """
        if depth > 4 or not isinstance(cond_val, SSARef):
            return {}
        cond_inst = def_map.get(cond_val.name)
        if cond_inst is None or cond_inst.kind != "op" or cond_inst.op is None:
            return {}

        # Boolean conjunction / disjunction over i1 conditions (including poison-safe `select i1`)
        if cond_inst.width == 1 and cond_inst.op is Op.AND and take_true and len(cond_inst.args) == 2:
            r1 = self._extract_branch_refinements(
                cond_inst.args[0], True, def_map, cur_facts, ctx_id, depth + 1
            )
            r2 = self._extract_branch_refinements(
                cond_inst.args[1], True, def_map, cur_facts, ctx_id, depth + 1
            )
            out = dict(r1)
            for k, v in r2.items():
                out[k] = out[k].meet(v) if k in out else v
            return out

        if cond_inst.width == 1 and cond_inst.op is Op.OR and (not take_true) and len(cond_inst.args) == 2:
            r1 = self._extract_branch_refinements(
                cond_inst.args[0], False, def_map, cur_facts, ctx_id, depth + 1
            )
            r2 = self._extract_branch_refinements(
                cond_inst.args[1], False, def_map, cur_facts, ctx_id, depth + 1
            )
            out = dict(r1)
            for k, v in r2.items():
                out[k] = out[k].meet(v) if k in out else v
            return out

        if cond_inst.width == 1 and cond_inst.op is Op.SELECT and len(cond_inst.args) == 3:
            c0, c_true, c_false = cond_inst.args
            if take_true and isinstance(c_false, ConstInt) and (c_false.value & 1) == 0:
                r1 = self._extract_branch_refinements(c0, True, def_map, cur_facts, ctx_id, depth + 1)
                r2 = self._extract_branch_refinements(
                    c_true, True, def_map, cur_facts, ctx_id, depth + 1
                )
                out = dict(r1)
                for k, v in r2.items():
                    out[k] = out[k].meet(v) if k in out else v
                return out
            if (not take_true) and isinstance(c_true, ConstInt) and (c_true.value & 1) == 1:
                r1 = self._extract_branch_refinements(
                    c0, False, def_map, cur_facts, ctx_id, depth + 1
                )
                r2 = self._extract_branch_refinements(
                    c_false, False, def_map, cur_facts, ctx_id, depth + 1
                )
                out = dict(r1)
                for k, v in r2.items():
                    out[k] = out[k].meet(v) if k in out else v
                return out

        if len(cond_inst.args) != 2 or cond_inst.op not in _ICMP_NEGATE:
            return {}

        op = cond_inst.op if take_true else _ICMP_NEGATE[cond_inst.op]
        lhs, rhs = cond_inst.args
        w = int(cond_inst.extra.get("cmp_width", lhs.width))
        if w <= 0:
            return {}

        refinements: dict[str, ReducedProduct] = {}
        dummy_metrics = AnalysisMetrics()
        local_cache: dict[CacheKey, DomainVal] = {}

        def add_ref(var_name: str, prod: ReducedProduct) -> None:
            refinements[var_name] = refinements[var_name].meet(prod) if var_name in refinements else prod

        # Bitmask guard: `(x & C_mask) == C_expected` or `(x & single_bit) != 0`
        for side_expr, side_const, eff_op in (
            (lhs, rhs, op),
            (rhs, lhs, _ICMP_FLIP_BOTH[op]),
        ):
            if isinstance(side_expr, SSARef) and isinstance(side_const, ConstInt):
                and_inst = def_map.get(side_expr.name)
                if (
                    and_inst is not None
                    and and_inst.kind == "op"
                    and and_inst.op is Op.AND
                    and len(and_inst.args) == 2
                ):
                    a0, a1 = and_inst.args
                    target_var: SSARef | None = None
                    mask_c: ConstInt | None = None
                    if isinstance(a0, SSARef) and isinstance(a1, ConstInt):
                        target_var, mask_c = a0, a1
                    elif isinstance(a1, SSARef) and isinstance(a0, ConstInt):
                        target_var, mask_c = a1, a0
                    if target_var is not None and mask_c is not None:
                        m_u = to_unsigned(mask_c.value, w)
                        exp_u = to_unsigned(side_const.value, w)
                        if eff_op is Op.ICMP_EQ:
                            if (exp_u & (~m_u)) != 0:
                                add_ref(target_var.name, ReducedProduct.bottom(w))
                            else:
                                z_bits = m_u & (~exp_u)
                                o_bits = m_u & exp_u
                                add_ref(
                                    target_var.name,
                                    ReducedProduct(
                                        KnownBits(w, z_bits, o_bits),
                                        UConstRange.top(w),
                                        SConstRange.top(w),
                                    ).reduce(),
                                )
                        elif (
                            eff_op is Op.ICMP_NE
                            and exp_u == 0
                            and m_u > 0
                            and (m_u & (m_u - 1)) == 0
                        ):
                            add_ref(
                                target_var.name,
                                ReducedProduct(
                                    KnownBits(w, 0, m_u),
                                    UConstRange.top(w),
                                    SConstRange.top(w),
                                ).reduce(),
                            )

        # Relational / constant refinement on LHS from RHS bounds
        if isinstance(lhs, SSARef):
            rhs_prod = self.query_product(
                rhs, def_map, cur_facts, dummy_metrics, local_cache, ctx_id=ctx_id
            )
            r_lhs = _refine_var_by_rhs_product(op, w, rhs_prod)
            if r_lhs is not None:
                add_ref(lhs.name, r_lhs)

        # Symmetric relational / constant refinement on RHS from LHS bounds
        if isinstance(rhs, SSARef):
            lhs_prod = self.query_product(
                lhs, def_map, cur_facts, dummy_metrics, local_cache, ctx_id=ctx_id
            )
            r_rhs = _refine_var_by_rhs_product(_ICMP_FLIP_BOTH[op], w, lhs_prod)
            if r_rhs is not None:
                add_ref(rhs.name, r_rhs)

        return refinements

    def _compute_cfg_facts(self, fn: IRFunction) -> CFGFacts:
        """Worklist fixpoint forward CFG reachability, interval & relational branch refinement."""
        if not fn.blocks:
            return CFGFacts(set(), {}, {}, {})

        def_map = fn.def_map()
        bb_map = {bb.label: bb for bb in fn.blocks}
        defined_in_bb: dict[str, set[str]] = {
            bb.label: {inst.result for inst in bb.insts if inst.result is not None}
            for bb in fn.blocks
        }
        entry_lbl = fn.blocks[0].label

        reachable: set[str] = {entry_lbl}
        entry_facts: dict[str, ReducedProduct] = {}
        fn_assumps = dict(self.assumptions.get("*", {}))
        fn_assumps.update(self.assumptions.get(fn.name, {}))
        if fn_assumps:
            for p_ssa, p_w in fn.params:
                if p_w <= 0:
                    continue
                c_name = fn.var_names.get(p_ssa, p_ssa.lstrip("%"))
                spec = fn_assumps.get(c_name) or fn_assumps.get(p_ssa)
                if not spec:
                    continue
                kb = KnownBits.top(p_w)
                ucr = UConstRange.top(p_w)
                scr = SConstRange.top(p_w)
                if "umin" in spec or "umax" in spec or "lo" in spec or "hi" in spec:
                    lo = int(spec.get("umin", spec.get("lo", 0)))
                    hi = int(spec.get("umax", spec.get("hi", bitmask(p_w))))
                    ucr = UConstRange(p_w, max(0, lo), min(bitmask(p_w), hi))
                if "smin" in spec or "smax" in spec or "slo" in spec or "shi" in spec:
                    slo = int(spec.get("smin", spec.get("slo", signed_min(p_w))))
                    shi = int(spec.get("smax", spec.get("shi", signed_max(p_w))))
                    scr = SConstRange(p_w, max(signed_min(p_w), slo), min(signed_max(p_w), shi))
                if "align" in spec:
                    al = int(spec["align"])
                    if al > 1 and (al & (al - 1)) == 0:
                        kb = KnownBits(p_w, (al - 1) & bitmask(p_w), 0)
                entry_facts[p_ssa] = ReducedProduct(kb, ucr, scr).reduce()

        block_in: dict[str, dict[str, ReducedProduct]] = {entry_lbl: entry_facts}
        edge_facts: dict[tuple[str, str], dict[str, ReducedProduct]] = {}
        block_rel: dict[str, set[RelFact]] = {entry_lbl: set()}
        edge_rel: dict[tuple[str, str], set[RelFact]] = {}
        visit_counts: dict[str, int] = {}

        worklist: deque[str] = deque([entry_lbl])
        in_queue: set[str] = {entry_lbl}

        while worklist:
            lbl = worklist.popleft()
            in_queue.discard(lbl)
            bb = bb_map.get(lbl)
            if bb is None or not bb.insts:
                continue

            cur = block_in.get(lbl, {})
            if any(p.is_bottom for p in cur.values()):
                continue
            cur_rel = block_rel.get(lbl, set())

            term = bb.insts[-1]
            outgoing: list[tuple[str, dict[str, ReducedProduct], set[RelFact]]] = []

            if term.kind == "br":
                if term.extra.get("conditional"):
                    cond_val = term.args[0]
                    cond_prod = self.query_product(
                        cond_val,
                        def_map,
                        cur,
                        AnalysisMetrics(),
                        {},
                        ctx_id=f"br:{lbl}",
                    )
                    can_true = cond_prod.contains(1)
                    can_false = cond_prod.contains(0)

                    for take_true, allowed, tgt in (
                        (True, can_true, str(term.extra["true_bb"])),
                        (False, can_false, str(term.extra["false_bb"])),
                    ):
                        if not allowed:
                            continue
                        e_env = dict(cur)
                        refs = self._extract_branch_refinements(
                            cond_val, take_true, def_map, cur, ctx_id=f"br:{lbl}"
                        )
                        for vname, prod in refs.items():
                            e_env[vname] = e_env[vname].meet(prod) if vname in e_env else prod
                        e_rel = cur_rel | self._extract_branch_relations(
                            cond_val, take_true, def_map
                        )
                        if not any(p.is_bottom for p in e_env.values()):
                            outgoing.append((tgt, e_env, e_rel))
                else:
                    outgoing.append((str(term.extra["target_bb"]), dict(cur), set(cur_rel)))

            elif term.kind == "switch" and term.args:
                sw_val = term.args[0]
                sw_w = sw_val.width
                sw_prod = self.query_product(
                    sw_val, def_map, cur, AnalysisMetrics(), {}, ctx_id=f"sw:{lbl}"
                )
                case_pairs: list[tuple[ConstInt, str]] = term.extra.get("cases", [])
                case_set = {to_unsigned(case_c.value, sw_w) for case_c, _ in case_pairs}
                for case_c, case_lbl in case_pairs:
                    u_c = to_unsigned(case_c.value, sw_w)
                    if not sw_prod.contains(u_c):
                        continue
                    e_env = dict(cur)
                    if isinstance(sw_val, SSARef) and sw_w > 0:
                        c_prod = ReducedProduct.constant(sw_w, u_c)
                        e_env[sw_val.name] = (
                            e_env[sw_val.name].meet(c_prod) if sw_val.name in e_env else c_prod
                        )
                    outgoing.append((str(case_lbl), e_env, set(cur_rel)))
                if not sw_prod.is_bottom:
                    if sw_prod.ucr.hi - sw_prod.ucr.lo <= 64:
                        rem = [
                            v
                            for v in range(sw_prod.ucr.lo, sw_prod.ucr.hi + 1)
                            if sw_prod.contains(v) and v not in case_set
                        ]
                        if rem:
                            def_env = dict(cur)
                            if isinstance(sw_val, SSARef) and sw_w > 0:
                                rem_prod = ReducedProduct(
                                    KnownBits.top(sw_w),
                                    UConstRange(sw_w, min(rem), max(rem)),
                                    SConstRange.top(sw_w),
                                ).reduce()
                                def_env[sw_val.name] = (
                                    def_env[sw_val.name].meet(rem_prod)
                                    if sw_val.name in def_env
                                    else rem_prod
                                )
                            outgoing.append((str(term.extra["default_bb"]), def_env, set(cur_rel)))
                    else:
                        outgoing.append((str(term.extra["default_bb"]), dict(cur), set(cur_rel)))

            for tgt, e_env, e_rel in outgoing:
                if tgt not in bb_map:
                    continue
                edge_key = (lbl, tgt)
                prev_edge = edge_facts.get(edge_key)
                if prev_edge is None:
                    edge_facts[edge_key] = dict(e_env)
                else:
                    merged_edge: dict[str, ReducedProduct] = {}
                    for k in set(prev_edge.keys()) & set(e_env.keys()):
                        joined = prev_edge[k].join(e_env[k])
                        if not (joined.kb.is_top and joined.ucr.is_top and joined.scr.is_top):
                            merged_edge[k] = joined
                    edge_facts[edge_key] = merged_edge

                prev_erel = edge_rel.get(edge_key)
                edge_rel[edge_key] = set(e_rel) if prev_erel is None else (prev_erel & e_rel)

                # Recompute `block_in[tgt]` across ALL currently reachable incoming edges to `tgt`
                tgt_bb = bb_map[tgt]
                active_in_edges = [
                    edge_facts[(p, tgt)] for p in tgt_bb.preds if (p, tgt) in edge_facts
                ]
                if not active_in_edges:
                    continue

                if len(active_in_edges) == 1:
                    new_in = dict(active_in_edges[0])
                else:
                    common_vars = set.intersection(*(set(d.keys()) for d in active_in_edges))
                    new_in = {}
                    for k in common_vars:
                        acc = active_in_edges[0][k]
                        for d in active_in_edges[1:]:
                            acc = acc.join(d[k])
                        if not (acc.kb.is_top and acc.ucr.is_top and acc.scr.is_top):
                            new_in[k] = acc

                active_rels = [
                    edge_rel[(p, tgt)] for p in tgt_bb.preds if (p, tgt) in edge_rel
                ]
                raw_rel = set.intersection(*active_rels) if active_rels else set()
                defs_tgt = defined_in_bb.get(tgt, set())
                new_rel = {
                    rf for rf in raw_rel if rf[0] not in defs_tgt and rf[2] not in defs_tgt
                }

                # Widening safeguard on cyclic blocks (> 8 updates drops non-stabilized keys to Top)
                visits = visit_counts.get(tgt, 0)
                if visits >= 8 and tgt in block_in:
                    old_in = block_in[tgt]
                    new_in = {k: v for k, v in new_in.items() if k in old_in and old_in[k] == v}
                    new_rel = block_rel.get(tgt, set()) & new_rel

                first_reach = tgt not in reachable
                reachable.add(tgt)
                if (
                    first_reach
                    or block_in.get(tgt) != new_in
                    or block_rel.get(tgt) != new_rel
                ):
                    block_in[tgt] = new_in
                    block_rel[tgt] = new_rel
                    visit_counts[tgt] = visits + 1
                    if tgt not in in_queue:
                        worklist.append(tgt)
                        in_queue.add(tgt)

        return CFGFacts(
            reachable_blocks=reachable,
            block_in=block_in,
            edge_facts=edge_facts,
            block_rel=block_rel,
        )

    def _compute_domain(
        self,
        val: IRValue,
        domain: DomainKind,
        depth: int,
        def_map: dict[str, IRInst],
        block_facts: dict[str, ReducedProduct],
        metrics: AnalysisMetrics,
        cache: dict[CacheKey, DomainVal],
        ctx_id: str = "root",
        cfg_facts: CFGFacts | None = None,
        def_block_map: dict[str, str] | None = None,
        at_alarm: bool = False,
        witness_cache: dict[CacheKey, tuple[str, ...]] | None = None,
        witness_sink: list[str] | None = None,
    ) -> DomainVal:
        """Figure 2 & Figure 3: demand-driven abstract value query with edge-sensitive phis."""
        w = val.width
        if w <= 0:
            return domain_top(domain, 64)
        if isinstance(val, ConstInt):
            return domain_constant(domain, w, val.value)
        if isinstance(val, UndefVal):
            return domain_top(domain, w)

        ckey: CacheKey = (ctx_id, val.name, domain, depth)
        if ckey in cache and self.miner is None and self.profiler is None:
            if witness_sink is not None and witness_cache is not None and ckey in witness_cache:
                for ws in witness_cache[ckey]:
                    if ws not in witness_sink:
                        witness_sink.append(ws)
            return cache[ckey]

        result = domain_top(domain, w)
        if val.name in block_facts and block_facts[val.name].width == w:
            result = domain_meet(result, block_facts[val.name].get(domain))

        if depth > self.max_depth:
            return result

        inst = def_map.get(val.name)
        if inst is None:
            return result

        local_witnesses: list[str] = []

        if inst.kind == "cast_width" and inst.args:
            src_v = inst.args[0]
            src_res = self._compute_domain(
                src_v,
                domain,
                depth + 1,
                def_map,
                block_facts,
                metrics,
                cache,
                ctx_id=ctx_id,
                cfg_facts=cfg_facts,
                def_block_map=def_block_map,
                at_alarm=at_alarm,
                witness_cache=witness_cache,
                witness_sink=local_witnesses,
            )
            casted = _cast_domain_width(
                src_res,
                str(inst.extra["cast_op"]),
                int(inst.extra["src_width"]),
                int(inst.extra["dst_width"]),
            )
            result = domain_meet(result, casted)
            cache[ckey] = result
            wtup = tuple(dict.fromkeys(local_witnesses))
            if witness_cache is not None:
                witness_cache[ckey] = wtup
            if witness_sink is not None:
                for ws in wtup:
                    if ws not in witness_sink:
                        witness_sink.append(ws)
            return result

        if inst.kind == "phi" and "incoming" in inst.extra:
            acc = domain_bottom(domain, w)
            phi_bb = def_block_map.get(val.name) if def_block_map is not None else None
            incoming_pairs: list[tuple[IRValue, str]] = inst.extra["incoming"]
            any_edge = False
            for inc_v, pred_lbl in incoming_pairs:
                if (
                    cfg_facts is not None
                    and phi_bb is not None
                    and (pred_lbl, phi_bb) not in cfg_facts.edge_facts
                ):
                    continue
                any_edge = True
                if (
                    cfg_facts is not None
                    and phi_bb is not None
                    and (pred_lbl, phi_bb) in cfg_facts.edge_facts
                ):
                    pred_env = dict(cfg_facts.edge_facts[(pred_lbl, phi_bb)])
                    for k_var, v_prod in block_facts.items():
                        if k_var != val.name:
                            pred_env[k_var] = (
                                pred_env[k_var].meet(v_prod) if k_var in pred_env else v_prod
                            )
                    sub_ctx = f"edge:{pred_lbl}->{phi_bb}"
                else:
                    pred_env = block_facts
                    sub_ctx = ctx_id

                inc_res = self._compute_domain(
                    inc_v,
                    domain,
                    depth + 1,
                    def_map,
                    pred_env,
                    metrics,
                    cache,
                    ctx_id=sub_ctx,
                    cfg_facts=cfg_facts,
                    def_block_map=def_block_map,
                    at_alarm=at_alarm,
                    witness_cache=witness_cache,
                    witness_sink=local_witnesses,
                )
                acc = domain_join(acc, inc_res)

            if not any_edge:
                for inc_v, _ in incoming_pairs:
                    inc_res = self._compute_domain(
                        inc_v,
                        domain,
                        depth + 1,
                        def_map,
                        block_facts,
                        metrics,
                        cache,
                        ctx_id=ctx_id,
                        cfg_facts=cfg_facts,
                        def_block_map=def_block_map,
                        at_alarm=at_alarm,
                        witness_cache=witness_cache,
                        witness_sink=local_witnesses,
                    )
                    acc = domain_join(acc, inc_res)

            result = domain_meet(result, acc)
            cache[ckey] = result
            wtup = tuple(dict.fromkeys(local_witnesses))
            if witness_cache is not None:
                witness_cache[ckey] = wtup
            if witness_sink is not None:
                for ws in wtup:
                    if ws not in witness_sink:
                        witness_sink.append(ws)
            return result

        if inst.kind != "op" or inst.op is None:
            return result

        metrics.total_queries[domain.value] += 1
        op_width = _inst_pattern_width(inst)

        op_args = tuple(
            self._compute_domain(
                a,
                domain,
                depth + 1,
                def_map,
                block_facts,
                metrics,
                cache,
                ctx_id=ctx_id,
                cfg_facts=cfg_facts,
                def_block_map=def_block_map,
                at_alarm=at_alarm,
                witness_cache=witness_cache,
                witness_sink=local_witnesses,
            )
            for a in inst.args
        )
        base_out = eval_base_op(inst.op, domain, op_width, op_args)
        base_result = domain_meet(result, base_out)
        metrics.baseline_bits[domain.value] += base_result.precision_bits()

        if self.miner is not None and op_width > 0:
            budget = max(1, self.max_depth - depth)
            sliced = slice_ssa_dag(inst, def_map, budget=budget, target_width=op_width)
            if sliced is not None:
                self.miner.record(domain, op_width, sliced, at_alarm=at_alarm)

        if self.profiler is not None and op_width > 0:
            for pat in self.profiler.candidates(domain, op_width, inst.op):
                subst = match_ir_pattern(pat, inst, def_map, op_width)
                if subst is None:
                    continue
                eff_depths = pat.operand_effective_depths()
                obs_inputs = tuple(
                    self._compute_domain(
                        subst[inp.name],
                        domain,
                        depth + max(1, eff_depths.get(inp.name, 1)),
                        def_map,
                        block_facts,
                        metrics,
                        cache,
                        ctx_id=ctx_id,
                        cfg_facts=cfg_facts,
                        def_block_map=def_block_map,
                        at_alarm=at_alarm,
                    )
                    for inp in pat.inputs
                )
                self.profiler.record_input(domain, op_width, pat, obs_inputs)

        final_result = base_result
        if self.library is not None and op_width > 0:
            for tbl in self.library.candidates(domain, op_width, inst.op):
                subst = match_ir_pattern(tbl.pattern, inst, def_map, op_width)
                if subst is None:
                    continue
                eff_depths = tbl.pattern.operand_effective_depths()
                leaf_vals = tuple(
                    self._compute_domain(
                        subst[inp.name],
                        domain,
                        depth + max(1, eff_depths.get(inp.name, 1)),
                        def_map,
                        block_facts,
                        metrics,
                        cache,
                        ctx_id=ctx_id,
                        cfg_facts=cfg_facts,
                        def_block_map=def_block_map,
                        at_alarm=at_alarm,
                        witness_cache=witness_cache,
                        witness_sink=local_witnesses,
                    )
                    for inp in tbl.pattern.inputs
                )
                tbl_out = tbl.lookup(leaf_vals)
                if not tbl_out.is_top:
                    merged = domain_meet(final_result, tbl_out)
                    if merged != final_result:
                        k = f"{domain.value}:{tbl.key}"
                        metrics.pattern_hits[k] = metrics.pattern_hits.get(k, 0) + 1
                        in_fmt = ", ".join(str(v) for v in leaf_vals)
                        w_entry = (
                            f"[{domain.value} i{op_width}] {tbl.key}: "
                            f"({in_fmt}) -> {merged} (seq {base_result})"
                        )
                        if w_entry not in local_witnesses:
                            local_witnesses.append(w_entry)
                    final_result = merged

        if final_result != base_result and domain_leq(final_result, base_result):
            metrics.improved_queries[domain.value] += 1
            gain = max(0.0, final_result.precision_bits() - base_result.precision_bits())
            metrics.bits_added[domain.value] += gain

        cache[ckey] = final_result
        wtup = tuple(dict.fromkeys(local_witnesses))
        if witness_cache is not None:
            witness_cache[ckey] = wtup
        if witness_sink is not None:
            for ws in wtup:
                if ws not in witness_sink:
                    witness_sink.append(ws)
        return final_result

    def query_product(
        self,
        val: IRValue,
        def_map: dict[str, IRInst],
        block_facts: dict[str, ReducedProduct],
        metrics: AnalysisMetrics,
        cache: dict[CacheKey, DomainVal],
        ctx_id: str = "root",
        cfg_facts: CFGFacts | None = None,
        def_block_map: dict[str, str] | None = None,
        at_alarm: bool = False,
        witness_cache: dict[CacheKey, tuple[str, ...]] | None = None,
        witness_sink: list[str] | None = None,
    ) -> ReducedProduct:
        kb = self._compute_domain(
            val,
            DomainKind.KNOWN_BITS,
            0,
            def_map,
            block_facts,
            metrics,
            cache,
            ctx_id=ctx_id,
            cfg_facts=cfg_facts,
            def_block_map=def_block_map,
            at_alarm=at_alarm,
            witness_cache=witness_cache,
            witness_sink=witness_sink,
        )
        ucr = self._compute_domain(
            val,
            DomainKind.UCONST_RANGE,
            0,
            def_map,
            block_facts,
            metrics,
            cache,
            ctx_id=ctx_id,
            cfg_facts=cfg_facts,
            def_block_map=def_block_map,
            at_alarm=at_alarm,
            witness_cache=witness_cache,
            witness_sink=witness_sink,
        )
        scr = self._compute_domain(
            val,
            DomainKind.SCONST_RANGE,
            0,
            def_map,
            block_facts,
            metrics,
            cache,
            ctx_id=ctx_id,
            cfg_facts=cfg_facts,
            def_block_map=def_block_map,
            at_alarm=at_alarm,
            witness_cache=witness_cache,
            witness_sink=witness_sink,
        )
        assert isinstance(kb, KnownBits)
        assert isinstance(ucr, UConstRange)
        assert isinstance(scr, SConstRange)
        prod = ReducedProduct(kb, ucr, scr)
        return prod.reduce() if self.use_reduced_product else prod

    def _build_dag_trace(
        self,
        val: IRValue,
        fn: IRFunction,
        def_map: dict[str, IRInst],
        bfacts: dict[str, ReducedProduct],
        cfg_facts: CFGFacts,
        def_block_map: dict[str, str],
        ctx_id: str,
    ) -> dict[str, Any]:
        """Build real SSA DAG with per-node base vs. deployed abstract states & bits."""
        base_analyzer = StaticAnalyzer(
            library=None,
            max_depth=self.max_depth,
            use_reduced_product=self.use_reduced_product,
            assumptions=self.assumptions,
        )
        dummy_m = AnalysisMetrics()
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        id_map: dict[tuple[str, str], str] = {}

        def visit(v: IRValue, depth: int) -> str:
            if isinstance(v, ConstInt):
                key = ("const", f"{v.width}:{v.value}")
                if key in id_map:
                    return id_map[key]
                nid = f"n{len(nodes)}"
                id_map[key] = nid
                nodes.append(
                    {
                        "id": nid,
                        "label": f"{v.value}",
                        "op": "const",
                        "width": v.width,
                        "c_var": str(v.value),
                        "base_str": f"i{v.width} {v.value}",
                        "deployed_str": f"i{v.width} {v.value}",
                        "base_bits": float(v.width),
                        "deployed_bits": float(v.width),
                        "delta_bits": 0.0,
                        "kind": "const",
                    }
                )
                return nid

            if isinstance(v, UndefVal):
                key = ("undef", f"{id(v)}")
                nid = f"n{len(nodes)}"
                id_map[key] = nid
                nodes.append(
                    {
                        "id": nid,
                        "label": str(v),
                        "op": str(v),
                        "width": v.width,
                        "c_var": str(v),
                        "base_str": "Top (undef)",
                        "deployed_str": "Top (undef)",
                        "base_bits": 0.0,
                        "deployed_bits": 0.0,
                        "delta_bits": 0.0,
                        "kind": "lost",
                    }
                )
                return nid

            key = ("ssa", v.name)
            if key in id_map:
                return id_map[key]
            nid = f"n{len(nodes)}"
            id_map[key] = nid

            inst = def_map.get(v.name)
            base_p = base_analyzer.query_product(
                v,
                def_map,
                bfacts,
                dummy_m,
                {},
                ctx_id=ctx_id,
                cfg_facts=cfg_facts,
                def_block_map=def_block_map,
            )
            dep_p = self.query_product(
                v,
                def_map,
                bfacts,
                dummy_m,
                {},
                ctx_id=ctx_id,
                cfg_facts=cfg_facts,
                def_block_map=def_block_map,
            )
            b_bits = round(base_p.kb.precision_bits() + base_p.ucr.precision_bits(), 2)
            d_bits = round(dep_p.kb.precision_bits() + dep_p.ucr.precision_bits(), 2)
            delta = round(d_bits - b_bits, 2)
            c_var = fn.format_value(v)

            op_lbl = "param"
            if inst is not None:
                if inst.kind == "op" and inst.op is not None:
                    op_lbl = inst.op.value
                elif inst.kind == "cast_width":
                    op_lbl = str(inst.extra.get("cast_op", "cast"))
                else:
                    op_lbl = inst.kind

            kind = "leaf"
            if inst is not None and inst.kind in ("op", "cast_width", "phi"):
                if delta > 0.01:
                    kind = "improved"
                elif d_bits == 0.0 and v.width > 0:
                    kind = "lost"
                else:
                    kind = "ok"
            elif d_bits == 0.0 and v.width > 0:
                kind = "leaf"

            nodes.append(
                {
                    "id": nid,
                    "label": f"{op_lbl} ({c_var})" if not c_var.startswith("%") else op_lbl,
                    "op": op_lbl,
                    "width": v.width,
                    "c_var": c_var,
                    "base_str": f"KB={base_p.kb} UCR={base_p.ucr}",
                    "deployed_str": f"KB={dep_p.kb} UCR={dep_p.ucr}",
                    "base_bits": b_bits,
                    "deployed_bits": d_bits,
                    "delta_bits": delta,
                    "kind": kind,
                }
            )

            if inst is not None and depth < self.max_depth:
                if inst.kind in ("op", "cast_width"):
                    for a_idx, a in enumerate(inst.args):
                        cid = visit(a, depth + 1)
                        edges.append({"from": cid, "to": nid, "arg_idx": a_idx})
                elif inst.kind == "phi" and "incoming" in inst.extra:
                    for a_idx, (inc_v, _) in enumerate(inst.extra["incoming"]):
                        cid = visit(inc_v, depth + 1)
                        edges.append({"from": cid, "to": nid, "arg_idx": a_idx})
            return nid

        root_id = visit(val, 0)
        pat_key: str | None = None
        if isinstance(val, SSARef):
            root_inst = def_map.get(val.name)
            if root_inst is not None and root_inst.kind == "op":
                w = _inst_pattern_width(root_inst)
                if w > 0:
                    sliced = slice_ssa_dag(root_inst, def_map, budget=self.max_depth, target_width=w)
                    if sliced is not None:
                        pat_key = sliced.canonical_key()
        return {"root_id": root_id, "pattern_key": pat_key, "nodes": nodes, "edges": edges}

    def _solve_cex(
        self,
        target: IRValue,
        fn: IRFunction,
        def_map: dict[str, IRInst],
        bfacts: dict[str, ReducedProduct],
        failure_kind: str,
        *,
        limit: int = 0,
        align: int = 1,
        var_limit: IRValue | None = None,
    ) -> dict[str, Any] | None:
        if not self.collect_traces:
            return None
        if self._cex_synth is None:
            from .smt import SMTSynthesizer

            self._cex_synth = SMTSynthesizer(timeout_ms=1000)
        res: dict[str, Any] | None = self._cex_synth.solve_concrete_counterexample(
            target,
            def_map,
            bfacts,
            fn.var_names,
            failure_kind,
            limit=limit,
            align=align,
            var_limit=var_limit,
        )
        return res

    def analyze_function(self, fn: IRFunction, metrics: AnalysisMetrics) -> list[SafetyFinding]:
        findings: list[SafetyFinding] = []
        def_map = fn.def_map()
        def_block_map = {
            inst.result: bb.label
            for bb in fn.blocks
            for inst in bb.insts
            if inst.result is not None
        }
        cfg_facts = self._compute_cfg_facts(fn)

        # Track fixed-size stack buffers and pointer-offset GEP chains `(capacity, base_offset_val)`
        buffer_prov: dict[str, tuple[int, IRValue | None]] = {}
        buffer_names: dict[str, str] = {}
        for bb in fn.blocks:
            for inst in bb.insts:
                if inst.kind == "alloca" and inst.extra.get("is_array") and inst.result:
                    buffer_prov[inst.result] = (int(inst.extra["array_len"]), None)
                    if inst.result in fn.var_names:
                        buffer_names[inst.result] = fn.var_names[inst.result]

        for bb in fn.blocks:
            bfacts = cfg_facts.block_in.get(bb.label, {})
            cache: dict[CacheKey, DomainVal] = {}
            w_cache: dict[CacheKey, tuple[str, ...]] = {}
            ctx_id = f"bb:{bb.label}"
            bb_unreachable = (
                bb.label not in cfg_facts.reachable_blocks
                or any(p.is_bottom for p in bfacts.values())
            )

            def qprod(
                v: IRValue,
                alarm_hook: bool = False,
                witness_sink: list[str] | None = None,
                _bfacts: dict[str, ReducedProduct] = bfacts,
                _cache: dict[CacheKey, DomainVal] = cache,
                _wcache: dict[CacheKey, tuple[str, ...]] = w_cache,
                _ctx_id: str = ctx_id,
            ) -> ReducedProduct:
                return self.query_product(
                    v,
                    def_map,
                    _bfacts,
                    metrics,
                    {} if alarm_hook else _cache,
                    ctx_id=_ctx_id,
                    cfg_facts=cfg_facts,
                    def_block_map=def_block_map,
                    at_alarm=alarm_hook,
                    witness_cache=None if alarm_hook else _wcache,
                    witness_sink=witness_sink,
                )

            for inst in bb.insts:
                # 1. Division / Remainder by zero (+ signed INT_MIN / -1 overflow UB)
                if inst.kind == "op" and inst.op in (
                    Op.UDIV,
                    Op.UDIV_EXACT,
                    Op.SDIV,
                    Op.SDIV_EXACT,
                    Op.UREM,
                    Op.SREM,
                ):
                    dividend, divisor = inst.args[0], inst.args[1]
                    w_sink: list[str] = []
                    prod = qprod(divisor, witness_sink=w_sink)
                    div_lbl = fn.format_value(divisor)
                    num_lbl = fn.format_value(dividend)
                    is_signed_div = inst.op in (Op.SDIV, Op.SDIV_EXACT, Op.SREM)
                    sdiv_ov_possible = False
                    if is_signed_div and inst.width > 0:
                        div_a_prod = qprod(dividend, witness_sink=w_sink)
                        smin_u = to_unsigned(signed_min(inst.width), inst.width)
                        neg1_u = bitmask(inst.width)
                        sdiv_ov_possible = div_a_prod.contains(smin_u) and prod.contains(neg1_u)

                    if bb_unreachable or prod.is_bottom:
                        status = "unreachable"
                    elif prod.is_non_zero and not sdiv_ov_possible:
                        status = "safe"
                    else:
                        status = "alarm"
                        if self.miner is not None:
                            qprod(divisor, alarm_hook=True)
                    dag_t = (
                        self._build_dag_trace(
                            divisor, fn, def_map, bfacts, cfg_facts, def_block_map, ctx_id
                        )
                        if self.collect_traces
                        else None
                    )
                    cex = (
                        self._solve_cex(divisor, fn, def_map, bfacts, "eq_zero")
                        if (status == "alarm" and not (prod.is_non_zero and sdiv_ov_possible))
                        else None
                    )
                    findings.append(
                        SafetyFinding(
                            rule_id="div-by-zero",
                            status=status,
                            source_file=fn.source_file,
                            function=fn.name,
                            line_no=inst.line_no,
                            col_no=inst.col_no,
                            subject=div_lbl,
                            message=(
                                f"Divisor `{div_lbl}` proven safe (non-zero)"
                                if status == "safe"
                                else (
                                    f"Potential signed division overflow (INT_MIN/-1)"
                                    f" on `{num_lbl} / {div_lbl}`"
                                    if (prod.is_non_zero and sdiv_ov_possible)
                                    else (
                                        f"Potential division/remainder by zero: "
                                        f"divisor `{div_lbl}` may be 0"
                                    )
                                )
                            ),
                            expression=inst.raw,
                            abstract_value=f"KB={prod.kb} UCR={prod.ucr} SCR={prod.scr}",
                            witness_rules=tuple(w_sink),
                            obligation={
                                "kind": "non_zero",
                                "width": prod.width,
                                "kb_zeros": prod.kb.zeros,
                                "kb_ones": prod.kb.ones,
                                "ucr_lo": prod.ucr.lo,
                                "ucr_hi": prod.ucr.hi,
                                "scr_lo": prod.scr.lo,
                                "scr_hi": prod.scr.hi,
                            },
                            dag_trace=dag_t,
                            counterexample=cex,
                        )
                    )

                # 2. Oversized Shift UB
                elif inst.kind == "op" and inst.op in (
                    Op.SHL,
                    Op.SHL_NSW,
                    Op.SHL_NUW,
                    Op.SHL_NSW_NUW,
                    Op.LSHR,
                    Op.LSHR_EXACT,
                    Op.ASHR,
                    Op.ASHR_EXACT,
                ):
                    shamt = inst.args[1]
                    w_sink = []
                    prod = qprod(shamt, witness_sink=w_sink)
                    sh_lbl = fn.format_value(shamt)
                    if bb_unreachable or prod.is_bottom:
                        status = "unreachable"
                    elif prod.ucr.hi < inst.width:
                        status = "safe"
                    else:
                        status = "alarm"
                        if self.miner is not None:
                            qprod(shamt, alarm_hook=True)
                    dag_t = (
                        self._build_dag_trace(
                            shamt, fn, def_map, bfacts, cfg_facts, def_block_map, ctx_id
                        )
                        if self.collect_traces
                        else None
                    )
                    cex = (
                        self._solve_cex(
                            shamt, fn, def_map, bfacts, "u_ge_width", limit=inst.width
                        )
                        if status == "alarm"
                        else None
                    )
                    findings.append(
                        SafetyFinding(
                            rule_id="shift-ub",
                            status=status,
                            source_file=fn.source_file,
                            function=fn.name,
                            line_no=inst.line_no,
                            col_no=inst.col_no,
                            subject=sh_lbl,
                            message=(
                                f"Shift amount `{sh_lbl}` proven in [0, {inst.width - 1}]"
                                if status == "safe"
                                else (
                                    f"Potential oversized shift UB: `{sh_lbl}` "
                                    f"may be >= {inst.width}"
                                )
                            ),
                            expression=inst.raw,
                            abstract_value=f"KB={prod.kb} UCR={prod.ucr}",
                            witness_rules=tuple(w_sink),
                            obligation={
                                "kind": "range",
                                "width": prod.width,
                                "req_lo": 0,
                                "req_hi": inst.width - 1,
                                "kb_zeros": prod.kb.zeros,
                                "kb_ones": prod.kb.ones,
                                "ucr_lo": prod.ucr.lo,
                                "ucr_hi": prod.ucr.hi,
                                "scr_lo": prod.scr.lo,
                                "scr_hi": prod.scr.hi,
                            },
                            dag_trace=dag_t,
                            counterexample=cex,
                        )
                    )

                # 3. Buffer / Array Out-Of-Bounds (fixed alloca, struct field, outer GEP, ptr alias)
                elif inst.kind == "gep" and len(inst.args) >= 2:
                    base, idx_val = inst.args[0], inst.args[1]
                    outer_indices: tuple[IRValue, ...] = tuple(
                        inst.extra.get("outer_indices", ())
                    )
                    arr_len: int | None = inst.extra.get("array_len")
                    prior_off: IRValue | None = None
                    buf_name: str | None = None
                    if isinstance(base, SSARef):
                        buf_name = buffer_names.get(base.name) or fn.var_names.get(base.name)
                        if base.name in buffer_prov:
                            prov_len, prov_off = buffer_prov[base.name]
                            if arr_len is None:
                                arr_len = prov_len
                                prior_off = prov_off

                    if arr_len is not None and inst.result is not None and prior_off is None:
                        buffer_prov[inst.result] = (arr_len, idx_val)
                        if buf_name is not None:
                            buffer_names[inst.result] = buf_name

                    if arr_len is not None and idx_val.width > 0:
                        w_sink = []
                        prod = qprod(idx_val, witness_sink=w_sink)
                        idx_lbl = fn.format_value(idx_val)
                        buf_desc = f"`{buf_name}[{arr_len}]`" if buf_name else f"buffer[{arr_len}]"
                        outer_ok = True
                        for out_v in outer_indices:
                            if out_v.width > 0:
                                op_out = qprod(out_v, witness_sink=w_sink)
                                if not (
                                    op_out.is_bottom
                                    or (op_out.ucr.lo == 0 and op_out.ucr.hi == 0)
                                ):
                                    outer_ok = False
                                    break

                        if prior_off is not None and prior_off.width > 0:
                            p_prev = qprod(prior_off, witness_sink=w_sink)
                            eff_s_lo = p_prev.scr.lo + prod.scr.lo
                            eff_s_hi = p_prev.scr.hi + prod.scr.hi
                            eff_u_hi = p_prev.ucr.hi + prod.ucr.hi
                            in_bounds = outer_ok and (
                                eff_u_hi < arr_len
                                or (eff_s_lo >= 0 and eff_s_hi < arr_len)
                            )
                        else:
                            in_bounds = outer_ok and (prod.ucr.hi < arr_len)

                        # Suppress finding on pure zero-offset array-to-pointer decay `gep %buf, 0, 0`
                        is_pure_decay = (
                            outer_ok
                            and prior_off is None
                            and isinstance(idx_val, ConstInt)
                            and idx_val.value == 0
                            and inst.result is not None
                            and any(
                                other.kind == "gep"
                                and len(other.args) >= 1
                                and other.args[0] == SSARef(inst.result, 0)
                                for b2 in fn.blocks
                                for other in b2.insts
                            )
                        )
                        if not is_pure_decay:
                            if bb_unreachable or prod.is_bottom:
                                status = "unreachable"
                            elif in_bounds:
                                status = "safe"
                            else:
                                status = "alarm"
                                if self.miner is not None:
                                    qprod(idx_val, alarm_hook=True)
                            dag_t = (
                                self._build_dag_trace(
                                    idx_val, fn, def_map, bfacts, cfg_facts, def_block_map, ctx_id
                                )
                                if self.collect_traces
                                else None
                            )
                            cex = (
                                self._solve_cex(
                                    idx_val, fn, def_map, bfacts, "ge_limit", limit=arr_len
                                )
                                if (status == "alarm" and outer_ok and prior_off is None)
                                else None
                            )
                            findings.append(
                                SafetyFinding(
                                    rule_id="buffer-oob",
                                    status=status,
                                    source_file=fn.source_file,
                                    function=fn.name,
                                    line_no=inst.line_no,
                                    col_no=inst.col_no,
                                    subject=idx_lbl,
                                    message=(
                                        f"Index `{idx_lbl}` proven in [0, {arr_len - 1}] for {buf_desc}"
                                        if status == "safe"
                                        else (
                                            f"Potential buffer out-of-bounds: index `{idx_lbl}` "
                                            f"may exceed {buf_desc} bounds [0, {arr_len - 1}]"
                                        )
                                    ),
                                    expression=inst.raw,
                                    abstract_value=f"KB={prod.kb} UCR={prod.ucr} SCR={prod.scr}",
                                    witness_rules=tuple(w_sink),
                                    obligation={
                                        "kind": "range",
                                        "width": prod.width,
                                        "req_lo": 0,
                                        "req_hi": arr_len - 1,
                                        "kb_zeros": prod.kb.zeros,
                                        "kb_ones": prod.kb.ones,
                                        "ucr_lo": prod.ucr.lo,
                                        "ucr_hi": prod.ucr.hi,
                                        "scr_lo": prod.scr.lo,
                                        "scr_hi": prod.scr.hi,
                                    },
                                    dag_trace=dag_t,
                                    counterexample=cex,
                                )
                            )

                # 4-7. Explicit safety check intrinsics / assertions
                elif inst.kind == "call":
                    callee = str(inst.extra.get("callee", ""))

                    if callee == "scalpel_assert" and len(inst.args) >= 1:
                        cond = inst.args[0]
                        w_sink = []
                        prod = qprod(cond, witness_sink=w_sink)
                        cond_lbl = fn.format_value(cond)
                        if bb_unreachable or prod.is_bottom:
                            status = "unreachable"
                        elif prod.is_non_zero:
                            status = "safe"
                        else:
                            status = "alarm"
                            if self.miner is not None:
                                qprod(cond, alarm_hook=True)
                        dag_t = (
                            self._build_dag_trace(
                                cond, fn, def_map, bfacts, cfg_facts, def_block_map, ctx_id
                            )
                            if self.collect_traces
                            else None
                        )
                        cex = (
                            self._solve_cex(cond, fn, def_map, bfacts, "eq_zero")
                            if status == "alarm"
                            else None
                        )
                        findings.append(
                            SafetyFinding(
                                rule_id="assert-violation",
                                status=status,
                                source_file=fn.source_file,
                                function=fn.name,
                                line_no=inst.line_no,
                                col_no=inst.col_no,
                                subject=cond_lbl,
                                message=(
                                    f"Assertion `{cond_lbl}` statically proven true"
                                    if status == "safe"
                                    else f"Unproven assertion: `{cond_lbl}` may evaluate to 0"
                                ),
                                expression=inst.raw,
                                abstract_value=f"KB={prod.kb} UCR={prod.ucr}",
                                witness_rules=tuple(w_sink),
                                obligation={
                                    "kind": "non_zero",
                                    "width": prod.width,
                                    "kb_zeros": prod.kb.zeros,
                                    "kb_ones": prod.kb.ones,
                                    "ucr_lo": prod.ucr.lo,
                                    "ucr_hi": prod.ucr.hi,
                                },
                                dag_trace=dag_t,
                                counterexample=cex,
                            )
                        )

                    elif callee == "scalpel_check_aligned" and len(inst.args) >= 2:
                        addr, align_v = inst.args[0], inst.args[1]
                        w_sink = []
                        prod = qprod(addr, witness_sink=w_sink)
                        align_prod = qprod(align_v, witness_sink=w_sink)
                        addr_lbl = fn.format_value(addr)
                        align_c = align_prod.ucr.constant_value or 0
                        align_desc = (
                            str(align_c)
                            if align_c > 0
                            else f"`{fn.format_value(align_v)}` ({align_prod.ucr})"
                        )
                        if bb_unreachable or prod.is_bottom or align_prod.is_bottom:
                            status = "unreachable"
                        elif (
                            align_c > 0
                            and (align_c & (align_c - 1)) == 0
                            and prod.is_aligned_to(align_c)
                        ):
                            status = "safe"
                        else:
                            status = "alarm"
                            if self.miner is not None:
                                qprod(addr, alarm_hook=True)
                        dag_t = (
                            self._build_dag_trace(
                                addr, fn, def_map, bfacts, cfg_facts, def_block_map, ctx_id
                            )
                            if self.collect_traces
                            else None
                        )
                        cex = (
                            self._solve_cex(
                                addr, fn, def_map, bfacts, "misaligned", align=align_c
                            )
                            if (status == "alarm" and align_c > 0)
                            else None
                        )
                        findings.append(
                            SafetyFinding(
                                rule_id="alignment",
                                status=status,
                                source_file=fn.source_file,
                                function=fn.name,
                                line_no=inst.line_no,
                                col_no=inst.col_no,
                                subject=addr_lbl,
                                message=(
                                    f"`{addr_lbl}` proven {align_desc}-byte aligned"
                                    if status == "safe"
                                    else (
                                        f"Potential misalignment: `{addr_lbl}` not proven "
                                        f"{align_desc}-byte aligned"
                                    )
                                ),
                                expression=inst.raw,
                                abstract_value=f"KB={prod.kb} (tz={prod.kb.count_trailing_zeros()})",
                                witness_rules=tuple(w_sink),
                                obligation={
                                    "kind": "alignment",
                                    "width": prod.width,
                                    "align": align_c,
                                    "req_tz": (align_c - 1).bit_length() if align_c > 0 else 0,
                                    "kb_zeros": prod.kb.zeros,
                                    "kb_ones": prod.kb.ones,
                                    "ucr_lo": prod.ucr.lo,
                                    "ucr_hi": prod.ucr.hi,
                                },
                                dag_trace=dag_t,
                                counterexample=cex,
                            )
                        )

                    elif callee == "scalpel_check_bounds" and len(inst.args) >= 2:
                        idx_v, lim_v = inst.args[0], inst.args[1]
                        w_sink = []
                        prod = qprod(idx_v, witness_sink=w_sink)
                        lim_prod = qprod(lim_v, witness_sink=w_sink)
                        idx_lbl = fn.format_value(idx_v)
                        lim_const = lim_prod.ucr.constant_value
                        lim_desc = (
                            str(lim_const)
                            if lim_const is not None
                            else f"`{fn.format_value(lim_v)}` ({lim_prod.ucr})"
                        )
                        rel_lt = _has_strict_unsigned_lt(
                            idx_v,
                            lim_v,
                            prod,
                            cfg_facts.block_rel.get(bb.label, set()),
                            def_map,
                        )
                        if bb_unreachable or prod.is_bottom or lim_prod.is_bottom:
                            status = "unreachable"
                        elif rel_lt or (lim_prod.ucr.lo >= 1 and prod.ucr.hi < lim_prod.ucr.lo):
                            status = "safe"
                        else:
                            status = "alarm"
                            if self.miner is not None:
                                qprod(idx_v, alarm_hook=True)
                        dag_t = (
                            self._build_dag_trace(
                                idx_v, fn, def_map, bfacts, cfg_facts, def_block_map, ctx_id
                            )
                            if self.collect_traces
                            else None
                        )
                        cex = (
                            self._solve_cex(
                                idx_v,
                                fn,
                                def_map,
                                bfacts,
                                "ge_limit" if lim_const is not None else "ge_var_limit",
                                limit=lim_const or 0,
                                var_limit=lim_v,
                            )
                            if status == "alarm"
                            else None
                        )
                        findings.append(
                            SafetyFinding(
                                rule_id="buffer-oob",
                                status=status,
                                source_file=fn.source_file,
                                function=fn.name,
                                line_no=inst.line_no,
                                col_no=inst.col_no,
                                subject=idx_lbl,
                                message=(
                                    f"Index `{idx_lbl}` proven < {lim_desc}"
                                    if status == "safe"
                                    else f"Potential out-of-bounds: `{idx_lbl}` not proven < {lim_desc}"
                                ),
                                expression=inst.raw,
                                abstract_value=f"KB={prod.kb} UCR={prod.ucr} SCR={prod.scr}",
                                witness_rules=tuple(w_sink),
                                obligation={
                                    "kind": "range",
                                    "width": prod.width,
                                    "req_lo": 0,
                                    "req_hi": max(0, (lim_const or lim_prod.ucr.lo) - 1),
                                    "kb_zeros": prod.kb.zeros,
                                    "kb_ones": prod.kb.ones,
                                    "ucr_lo": prod.ucr.lo,
                                    "ucr_hi": prod.ucr.hi,
                                    "scr_lo": prod.scr.lo,
                                    "scr_hi": prod.scr.hi,
                                },
                                dag_trace=dag_t,
                                counterexample=cex,
                            )
                        )

                    elif callee == "scalpel_check_nonneg" and len(inst.args) >= 1:
                        val_v = inst.args[0]
                        w_sink = []
                        prod = qprod(val_v, witness_sink=w_sink)
                        val_lbl = fn.format_value(val_v)
                        if bb_unreachable or prod.is_bottom:
                            status = "unreachable"
                        elif prod.scr.lo >= 0 or prod.kb.is_non_negative:
                            status = "safe"
                        else:
                            status = "alarm"
                            if self.miner is not None:
                                qprod(val_v, alarm_hook=True)
                        dag_t = (
                            self._build_dag_trace(
                                val_v, fn, def_map, bfacts, cfg_facts, def_block_map, ctx_id
                            )
                            if self.collect_traces
                            else None
                        )
                        cex = (
                            self._solve_cex(val_v, fn, def_map, bfacts, "s_lt_zero")
                            if status == "alarm"
                            else None
                        )
                        findings.append(
                            SafetyFinding(
                                rule_id="signed-nonneg",
                                status=status,
                                source_file=fn.source_file,
                                function=fn.name,
                                line_no=inst.line_no,
                                col_no=inst.col_no,
                                subject=val_lbl,
                                message=(
                                    f"Value `{val_lbl}` proven non-negative"
                                    if status == "safe"
                                    else f"Value `{val_lbl}` may be negative"
                                ),
                                expression=inst.raw,
                                abstract_value=f"KB={prod.kb} SCR={prod.scr}",
                                witness_rules=tuple(w_sink),
                                obligation={
                                    "kind": "nonneg",
                                    "width": prod.width,
                                    "req_lo": 0,
                                    "req_hi": signed_max(prod.width),
                                    "kb_zeros": prod.kb.zeros,
                                    "kb_ones": prod.kb.ones,
                                    "ucr_lo": prod.ucr.lo,
                                    "ucr_hi": prod.ucr.hi,
                                    "scr_lo": prod.scr.lo,
                                    "scr_hi": prod.scr.hi,
                                },
                                dag_trace=dag_t,
                                counterexample=cex,
                            )
                        )

                    elif (
                        callee
                        in (
                            "scalpel_check_no_uoverflow_add",
                            "scalpel_check_no_soverflow_add",
                        )
                        and len(inst.args) >= 2
                    ):
                        a_v, b_v = inst.args[0], inst.args[1]
                        w_sink = []
                        pa = qprod(a_v, witness_sink=w_sink)
                        pb = qprod(b_v, witness_sink=w_sink)
                        a_lbl = fn.format_value(a_v)
                        b_lbl = fn.format_value(b_v)
                        w = a_v.width
                        if bb_unreachable or pa.is_bottom or pb.is_bottom:
                            status = "unreachable"
                        elif callee == "scalpel_check_no_uoverflow_add":
                            status = "safe" if (pa.ucr.hi + pb.ucr.hi <= bitmask(w)) else "alarm"
                        else:
                            lo = pa.scr.lo + pb.scr.lo
                            hi = pa.scr.hi + pb.scr.hi
                            status = (
                                "safe"
                                if (signed_min(w) <= lo and hi <= signed_max(w))
                                else "alarm"
                            )
                        if status == "alarm" and self.miner is not None:
                            qprod(a_v, alarm_hook=True)
                            qprod(b_v, alarm_hook=True)
                        findings.append(
                            SafetyFinding(
                                rule_id="integer-overflow",
                                status=status,
                                source_file=fn.source_file,
                                function=fn.name,
                                line_no=inst.line_no,
                                col_no=inst.col_no,
                                subject=f"{a_lbl} + {b_lbl}",
                                message=(
                                    f"Addition `{a_lbl} + {b_lbl}` proven overflow-free"
                                    if status == "safe"
                                    else f"Potential integer overflow in `{a_lbl} + {b_lbl}`"
                                ),
                                expression=inst.raw,
                                abstract_value=f"a=({pa.ucr},{pa.scr}) b=({pb.ucr},{pb.scr})",
                                witness_rules=tuple(w_sink),
                            )
                        )

        return findings

    def analyze_modules(self, modules: list[IRModule]) -> AnalysisReport:
        t0 = time.perf_counter()
        metrics = AnalysisMetrics()
        findings: list[SafetyFinding] = []
        for mod in modules:
            for fn in mod.functions:
                findings.extend(self.analyze_function(fn, metrics))
        metrics.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return AnalysisReport(findings=findings, metrics=metrics)
