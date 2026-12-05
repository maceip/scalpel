"""SSA instruction DAG patterns, canonicalization, matching, and concrete semantics.

Implements:
  - Definition 3.8 (Pattern: acyclic SSA fragment with free variables & SSA sharing)
  - Definition 3.10 (Pattern matching pat1 ⪯ pat2 with substitution θ)
  - Section 4.1 (Pattern schema with i1 / iN types & flagged operators as distinct Ops)
  - Section 4.2.2 (Exact canonicalization: commutative sorting, ICmp flips, alpha-renaming)
  - Figure 3 (Shortest leaf-to-root effective depth per pattern operand)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .domains import bitmask, signed_max, signed_min, to_signed, to_unsigned


class NodeType(StrEnum):
    INT = "iN"
    BOOL = "i1"


class Op(StrEnum):
    # Arithmetic (flags as distinct operators, Section 4.1)
    ADD = "add"
    ADD_NSW = "add_nsw"
    ADD_NUW = "add_nuw"
    ADD_NSW_NUW = "add_nsw_nuw"

    SUB = "sub"
    SUB_NSW = "sub_nsw"
    SUB_NUW = "sub_nuw"
    SUB_NSW_NUW = "sub_nsw_nuw"

    MUL = "mul"
    MUL_NSW = "mul_nsw"
    MUL_NUW = "mul_nuw"
    MUL_NSW_NUW = "mul_nsw_nuw"

    # Division & remainder
    UDIV = "udiv"
    UDIV_EXACT = "udiv_exact"
    SDIV = "sdiv"
    SDIV_EXACT = "sdiv_exact"
    UREM = "urem"
    SREM = "srem"

    # Bitwise
    AND = "and"
    OR = "or"
    OR_DISJOINT = "or_disjoint"
    XOR = "xor"

    # Shifts
    SHL = "shl"
    SHL_NSW = "shl_nsw"
    SHL_NUW = "shl_nuw"
    SHL_NSW_NUW = "shl_nsw_nuw"
    LSHR = "lshr"
    LSHR_EXACT = "lshr_exact"
    ASHR = "ashr"
    ASHR_EXACT = "ashr_exact"

    # Comparisons (iN, iN -> i1)
    ICMP_EQ = "icmp_eq"
    ICMP_NE = "icmp_ne"
    ICMP_ULT = "icmp_ult"
    ICMP_ULE = "icmp_ule"
    ICMP_UGT = "icmp_ugt"
    ICMP_UGE = "icmp_uge"
    ICMP_SLT = "icmp_slt"
    ICMP_SLE = "icmp_sle"
    ICMP_SGT = "icmp_sgt"
    ICMP_SGE = "icmp_sge"

    # Select & casts
    SELECT = "select"    # (i1, iN, iN) -> iN
    ZEXT = "zext"        # i1 -> iN
    SEXT = "sext"        # i1 -> iN
    TRUNC = "trunc"      # iN -> i1

    # Unary & intrinsics
    NEG = "neg"
    NOT = "not"
    ABS = "abs"          # @llvm.abs(x, i1 false) — wraps INT_MIN -> INT_MIN
    ABS_NSW = "abs_nsw"  # @llvm.abs(x, i1 true)  — poison on INT_MIN
    UMIN = "umin"
    UMAX = "umax"
    SMIN = "smin"
    SMAX = "smax"


COMMUTATIVE_OPS: frozenset[Op] = frozenset({
    Op.ADD, Op.ADD_NSW, Op.ADD_NUW, Op.ADD_NSW_NUW,
    Op.MUL, Op.MUL_NSW, Op.MUL_NUW, Op.MUL_NSW_NUW,
    Op.AND, Op.OR, Op.OR_DISJOINT, Op.XOR,
    Op.ICMP_EQ, Op.ICMP_NE,
    Op.UMIN, Op.UMAX, Op.SMIN, Op.SMAX,
})

ICMP_FLIP: dict[Op, Op] = {
    Op.ICMP_UGT: Op.ICMP_ULT,
    Op.ICMP_UGE: Op.ICMP_ULE,
    Op.ICMP_SGT: Op.ICMP_SLT,
    Op.ICMP_SGE: Op.ICMP_SLE,
}

ICMP_OPS: frozenset[Op] = frozenset({
    Op.ICMP_EQ, Op.ICMP_NE,
    Op.ICMP_ULT, Op.ICMP_ULE, Op.ICMP_UGT, Op.ICMP_UGE,
    Op.ICMP_SLT, Op.ICMP_SLE, Op.ICMP_SGT, Op.ICMP_SGE,
})


def op_arity(op: Op) -> int:
    if op in (Op.ZEXT, Op.SEXT, Op.TRUNC, Op.NEG, Op.NOT, Op.ABS, Op.ABS_NSW):
        return 1
    if op is Op.SELECT:
        return 3
    return 2


def op_result_type(op: Op) -> NodeType:
    if op in ICMP_OPS or op is Op.TRUNC:
        return NodeType.BOOL
    return NodeType.INT


def op_arg_types(op: Op) -> tuple[NodeType, ...]:
    if op in (Op.ZEXT, Op.SEXT):
        return (NodeType.BOOL,)
    if op in (Op.TRUNC, Op.NEG, Op.NOT, Op.ABS, Op.ABS_NSW):
        return (NodeType.INT,)
    if op is Op.SELECT:
        return (NodeType.BOOL, NodeType.INT, NodeType.INT)
    return (NodeType.INT, NodeType.INT)


@dataclass(frozen=True)
class PatternInput:
    name: str
    ty: NodeType = NodeType.INT


@dataclass(frozen=True)
class PatternNode:
    id: str
    op: Op
    args: tuple[str, ...]
    ty: NodeType


@dataclass(frozen=True)
class Pattern:
    """Acyclic SSA pattern DAG with free variables and a distinguished root."""

    inputs: tuple[PatternInput, ...]
    nodes: tuple[PatternNode, ...]
    root: str

    def __post_init__(self) -> None:
        defined: set[str] = {inp.name for inp in self.inputs}
        for node in self.nodes:
            if len(node.args) != op_arity(node.op):
                raise ValueError(
                    f"Op {node.op.value} expects {op_arity(node.op)} args, got {len(node.args)}"
                )
            for a in node.args:
                if a not in defined:
                    raise ValueError(f"Arg {a!r} in node {node.id!r} used before definition")
            if node.id in defined:
                raise ValueError(f"Duplicate SSA definition {node.id!r}")
            defined.add(node.id)
        if self.root not in defined:
            raise ValueError(f"Root {self.root!r} is not defined in pattern")

    @property
    def node_map(self) -> dict[str, PatternNode]:
        return {n.id: n for n in self.nodes}

    @property
    def input_map(self) -> dict[str, PatternInput]:
        return {i.name: i for i in self.inputs}

    @property
    def root_node(self) -> PatternNode | None:
        return self.node_map.get(self.root)

    @property
    def root_type(self) -> NodeType:
        if self.root in self.node_map:
            return self.node_map[self.root].ty
        return self.input_map[self.root].ty

    @property
    def num_instructions(self) -> int:
        return len(self.nodes)

    def has_repeated_operand(self) -> bool:
        """True if any variable or internal node is referenced more than once."""
        counts: dict[str, int] = {}
        for n in self.nodes:
            for a in n.args:
                counts[a] = counts.get(a, 0) + 1
                if counts[a] > 1:
                    return True
        return False

    def use_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for n in self.nodes:
            for a in n.args:
                counts[a] = counts.get(a, 0) + 1
        return counts

    def operand_effective_depths(self) -> dict[str, int]:
        """Shortest leaf-to-root distance for each free variable (Figure 3)."""
        nmap = self.node_map
        dist: dict[str, int] = {self.root: 0}
        q: deque[str] = deque([self.root])
        while q:
            cur = q.popleft()
            d = dist[cur]
            node = nmap.get(cur)
            if node is None:
                continue
            for a in node.args:
                if a not in dist or d + 1 < dist[a]:
                    dist[a] = d + 1
                    q.append(a)
        return {inp.name: dist.get(inp.name, 0) for inp in self.inputs}

    def format_expr(self) -> str:
        """Human-readable expression (with let bindings for shared internal nodes)."""
        nmap = self.node_map
        uses = self.use_counts()
        shared_internal = [n for n in self.nodes if n.id != self.root and uses.get(n.id, 0) > 1]
        shared_ids = {n.id for n in shared_internal}

        def fmt(ref: str, allow_expand_shared: bool = False) -> str:
            if ref not in nmap:
                return ref
            if ref in shared_ids and not allow_expand_shared:
                return ref
            n = nmap[ref]
            args_s = ", ".join(fmt(a) for a in n.args)
            return f"{n.op.value}({args_s})"

        if not shared_internal:
            return fmt(self.root)
        lets = "; ".join(
            f"{n.id} = {fmt(n.id, allow_expand_shared=True)}" for n in shared_internal
        )
        return f"let {lets} in {fmt(self.root)}"

    def canonical_key(self) -> str:
        """Canonical string key (identical for alpha/commutative/icmp-equivalent patterns)."""
        return canonicalize_pattern(self).format_expr()

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": [{"name": i.name, "ty": i.ty.value} for i in self.inputs],
            "nodes": [
                {"id": n.id, "op": n.op.value, "args": list(n.args), "ty": n.ty.value}
                for n in self.nodes
            ],
            "root": self.root,
            "expr": self.format_expr(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Pattern:
        inputs = tuple(PatternInput(i["name"], NodeType(i["ty"])) for i in d["inputs"])
        nodes = tuple(
            PatternNode(n["id"], Op(n["op"]), tuple(n["args"]), NodeType(n["ty"]))
            for n in d["nodes"]
        )
        return cls(inputs=inputs, nodes=nodes, root=d["root"])


class PatternBuilder:
    """Ergonomic builder for constructing acyclic SSA Patterns."""

    def __init__(self) -> None:
        self._inputs: list[PatternInput] = []
        self._nodes: list[PatternNode] = []
        self._input_names: set[str] = set()
        self._counter = 0

    def var(self, name: str, ty: NodeType = NodeType.INT) -> str:
        if name not in self._input_names:
            self._inputs.append(PatternInput(name, ty))
            self._input_names.add(name)
        return name

    def op(self, op: Op, *args: str, name: str | None = None) -> str:
        nid = name if name is not None else f"n{self._counter}"
        self._counter += 1
        ty = op_result_type(op)
        self._nodes.append(PatternNode(nid, op, tuple(args), ty))
        return nid

    def build(self, root: str) -> Pattern:
        nmap = {n.id: n for n in self._nodes}
        imap = {i.name: i for i in self._inputs}
        visited: set[str] = set()
        ordered_nodes: list[PatternNode] = []
        used_inputs: list[PatternInput] = []
        seen_inputs: set[str] = set()

        def dfs(ref: str) -> None:
            if ref in visited:
                return
            visited.add(ref)
            if ref in nmap:
                node = nmap[ref]
                for a in node.args:
                    dfs(a)
                ordered_nodes.append(node)
            elif ref in imap:
                if ref not in seen_inputs:
                    seen_inputs.add(ref)
                    used_inputs.append(imap[ref])
            else:
                raise ValueError(f"Unknown ref {ref!r}")

        dfs(root)
        return Pattern(inputs=tuple(used_inputs), nodes=tuple(ordered_nodes), root=root)


def canonicalize_pattern(pat: Pattern) -> Pattern:
    """Canonicalize pattern per SimplyTheBest Section 4.2.2 with exact tie-breaking:

    1. Normalize ICmp predicate directions (ugt->ult, uge->ule, sgt->slt, sge->sle).
    2. Color leaves and internal nodes by operator + use-multiplicity signature, sorting
       distinct commutative children deterministically.
    3. For any remaining structurally symmetric commutative ties (up to 8 tied nodes),
       search all 2^k swap combinations and choose the lexicographically minimal
       alpha-renamed canonical Pattern — guaranteeing exact graph-isomorphic keys.
    """
    nmap = pat.node_map
    imap = pat.input_map
    uses = pat.use_counts()

    norm_ops: dict[str, tuple[Op, tuple[str, ...]]] = {}
    sig_cache: dict[str, str] = {}
    tied_nodes: list[str] = []

    def compute_sig(ref: str) -> str:
        if ref in sig_cache:
            return sig_cache[ref]
        if ref in imap:
            sig = f"VAR({imap[ref].ty.value},u={uses.get(ref, 0)})"
            sig_cache[ref] = sig
            return sig
        node = nmap[ref]
        op = node.op
        args = list(node.args)
        if op in ICMP_FLIP:
            op = ICMP_FLIP[op]
            args = [args[1], args[0]]
        child_sigs = [compute_sig(a) for a in args]
        if op in COMMUTATIVE_OPS and len(args) == 2:
            if child_sigs[1] < child_sigs[0]:
                args = [args[1], args[0]]
                child_sigs = [child_sigs[1], child_sigs[0]]
            elif child_sigs[0] == child_sigs[1] and args[0] != args[1]:
                tied_nodes.append(ref)
        norm_ops[ref] = (op, tuple(args))
        sig = f"{op.value}[u={uses.get(ref, 0)}]({','.join(child_sigs)})"
        sig_cache[ref] = sig
        return sig

    compute_sig(pat.root)

    def build_alpha_renamed(swap_set: set[str]) -> Pattern:
        var_rename: dict[str, str] = {}
        node_rename: dict[str, str] = {}
        new_inputs: list[PatternInput] = []
        new_nodes: list[PatternNode] = []
        visited: set[str] = set()

        def emit(ref: str) -> str:
            if ref in imap:
                if ref not in var_rename:
                    new_name = f"x{len(var_rename)}"
                    var_rename[ref] = new_name
                    new_inputs.append(PatternInput(new_name, imap[ref].ty))
                return var_rename[ref]
            if ref in visited:
                return node_rename[ref]
            visited.add(ref)
            op, args = norm_ops[ref]
            if ref in swap_set and len(args) == 2:
                args = (args[1], args[0])
            mapped_args = tuple(emit(a) for a in args)
            new_id = f"v{len(node_rename)}"
            node_rename[ref] = new_id
            new_nodes.append(PatternNode(new_id, op, mapped_args, nmap[ref].ty))
            return new_id

        new_root = emit(pat.root)
        return Pattern(inputs=tuple(new_inputs), nodes=tuple(new_nodes), root=new_root)

    if not tied_nodes:
        return build_alpha_renamed(set())

    # Exact canonical minimum over symmetric commutative ties (capped at 8 -> 256 candidates)
    bounded_ties = tied_nodes[:8]
    best_pat: Pattern | None = None
    best_key: tuple[str, tuple[tuple[str, tuple[str, ...]], ...]] | None = None
    for mask in range(1 << len(bounded_ties)):
        swaps = {bounded_ties[i] for i in range(len(bounded_ties)) if (mask >> i) & 1}
        cand = build_alpha_renamed(swaps)
        cand_key = (
            cand.format_expr(),
            tuple((n.op.value, n.args) for n in cand.nodes),
        )
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_pat = cand

    assert best_pat is not None
    return best_pat


def extract_subpattern(pat: Pattern, root_ref: str) -> Pattern:
    """Extract the subpattern of `pat` rooted at `root_ref`."""
    nmap = pat.node_map
    imap = pat.input_map
    visited: set[str] = set()
    nodes: list[PatternNode] = []
    inputs: list[PatternInput] = []
    seen_in: set[str] = set()

    def dfs(ref: str) -> None:
        if ref in visited:
            return
        visited.add(ref)
        if ref in nmap:
            n = nmap[ref]
            for a in n.args:
                dfs(a)
            nodes.append(n)
        elif ref in imap and ref not in seen_in:
            seen_in.add(ref)
            inputs.append(imap[ref])

    dfs(root_ref)
    return Pattern(inputs=tuple(inputs), nodes=tuple(nodes), root=root_ref)


def match_pattern(pat: Pattern, target: Pattern) -> dict[str, str] | None:
    """Check if `pat ⪯ target` (Definition 3.10) at `target.root`.

    Returns substitution θ mapping each free variable of `pat` to a ref in `target`
    such that `pat ∘ θ = target`, or None if `pat` does not match `target`.
    Handles commutative operators and ICmp predicate flips gracefully.
    """
    p_nmap = pat.node_map
    p_imap = pat.input_map
    t_nmap = target.node_map
    t_imap = target.input_map

    def ref_type_in_target(t_ref: str) -> NodeType:
        return t_nmap[t_ref].ty if t_ref in t_nmap else t_imap[t_ref].ty

    def unify(p_ref: str, t_ref: str, subst: dict[str, str]) -> list[dict[str, str]]:
        if p_ref in p_imap:
            if p_imap[p_ref].ty != ref_type_in_target(t_ref):
                return []
            if p_ref in subst:
                return [subst] if subst[p_ref] == t_ref else []
            nxt = dict(subst)
            nxt[p_ref] = t_ref
            return [nxt]

        if t_ref not in t_nmap:
            return []
        pn = p_nmap[p_ref]
        tn = t_nmap[t_ref]

        alignments: list[tuple[str, ...]] = []
        if pn.op == tn.op:
            alignments.append(tn.args)
            if pn.op in COMMUTATIVE_OPS and len(tn.args) == 2 and tn.args[0] != tn.args[1]:
                alignments.append((tn.args[1], tn.args[0]))
        elif ICMP_FLIP.get(tn.op) == pn.op or ICMP_FLIP.get(pn.op) == tn.op:
            alignments.append((tn.args[1], tn.args[0]))

        results: list[dict[str, str]] = []
        for t_args in alignments:
            states = [subst]
            for pa, ta in zip(pn.args, t_args, strict=True):
                next_states: list[dict[str, str]] = []
                for st in states:
                    next_states.extend(unify(pa, ta, st))
                states = next_states
                if not states:
                    break
            results.extend(states)
        return results

    matches = unify(pat.root, target.root, {})
    return matches[0] if matches else None


def eval_concrete_op(op: Op, args: tuple[int, ...], width: int) -> int | None:
    """Poison-oblivious concrete evaluation of a single LLVM operator.

    Returns unsigned bitvector result (width 1 for BOOL ops, `width` for INT ops),
    or None if the concrete execution produces LLVM poison / UB.
    """
    m = bitmask(width)
    smin = signed_min(width)
    smax = signed_max(width)

    if op in (Op.ADD, Op.ADD_NSW, Op.ADD_NUW, Op.ADD_NSW_NUW):
        a, b = args[0] & m, args[1] & m
        u_sum = a + b
        if op in (Op.ADD_NUW, Op.ADD_NSW_NUW) and u_sum > m:
            return None
        if op in (Op.ADD_NSW, Op.ADD_NSW_NUW):
            s_sum = to_signed(a, width) + to_signed(b, width)
            if s_sum < smin or s_sum > smax:
                return None
        return u_sum & m

    if op in (Op.SUB, Op.SUB_NSW, Op.SUB_NUW, Op.SUB_NSW_NUW):
        a, b = args[0] & m, args[1] & m
        if op in (Op.SUB_NUW, Op.SUB_NSW_NUW) and a < b:
            return None
        if op in (Op.SUB_NSW, Op.SUB_NSW_NUW):
            s_diff = to_signed(a, width) - to_signed(b, width)
            if s_diff < smin or s_diff > smax:
                return None
        return (a - b) & m

    if op in (Op.MUL, Op.MUL_NSW, Op.MUL_NUW, Op.MUL_NSW_NUW):
        a, b = args[0] & m, args[1] & m
        if op in (Op.MUL_NUW, Op.MUL_NSW_NUW) and a * b > m:
            return None
        if op in (Op.MUL_NSW, Op.MUL_NSW_NUW):
            s_prod = to_signed(a, width) * to_signed(b, width)
            if s_prod < smin or s_prod > smax:
                return None
        return (a * b) & m

    if op in (Op.UDIV, Op.UDIV_EXACT):
        a, b = args[0] & m, args[1] & m
        if b == 0:
            return None
        if op is Op.UDIV_EXACT and (a % b) != 0:
            return None
        return (a // b) & m

    if op in (Op.SDIV, Op.SDIV_EXACT):
        sa, sb = to_signed(args[0], width), to_signed(args[1], width)
        if sb == 0 or (sa == smin and sb == -1):
            return None
        q = int(abs(sa) // abs(sb))
        if (sa < 0) ^ (sb < 0):
            q = -q
        if op is Op.SDIV_EXACT and (sa - q * sb) != 0:
            return None
        return to_unsigned(q, width)

    if op is Op.UREM:
        a, b = args[0] & m, args[1] & m
        if b == 0:
            return None
        return (a % b) & m

    if op is Op.SREM:
        sa, sb = to_signed(args[0], width), to_signed(args[1], width)
        if sb == 0 or (sa == smin and sb == -1):
            return None
        q = int(abs(sa) // abs(sb))
        if (sa < 0) ^ (sb < 0):
            q = -q
        r = sa - q * sb
        return to_unsigned(r, width)

    if op is Op.AND:
        return (args[0] & args[1]) & m
    if op is Op.OR:
        return (args[0] | args[1]) & m
    if op is Op.OR_DISJOINT:
        a, b = args[0] & m, args[1] & m
        if (a & b) != 0:
            return None
        return (a | b) & m
    if op is Op.XOR:
        return (args[0] ^ args[1]) & m

    if op in (Op.SHL, Op.SHL_NSW, Op.SHL_NUW, Op.SHL_NSW_NUW):
        a, b = args[0] & m, args[1] & m
        if b >= width:
            return None
        res = (a << b) & m
        if op in (Op.SHL_NUW, Op.SHL_NSW_NUW) and ((res >> b) != a):
            return None
        if op in (Op.SHL_NSW, Op.SHL_NSW_NUW):
            sa = to_signed(a, width)
            sres = to_signed(res, width)
            if (sres >> b) != sa:
                return None
        return res

    if op in (Op.LSHR, Op.LSHR_EXACT):
        a, b = args[0] & m, args[1] & m
        if b >= width:
            return None
        res = a >> b
        if op is Op.LSHR_EXACT and ((res << b) & m) != a:
            return None
        return res

    if op in (Op.ASHR, Op.ASHR_EXACT):
        a, b = args[0] & m, args[1] & m
        if b >= width:
            return None
        sa = to_signed(a, width)
        res = to_unsigned(sa >> b, width)
        if op is Op.ASHR_EXACT and ((res << b) & m) != a:
            return None
        return res

    if op is Op.ICMP_EQ:
        return int((args[0] & m) == (args[1] & m))
    if op is Op.ICMP_NE:
        return int((args[0] & m) != (args[1] & m))
    if op is Op.ICMP_ULT:
        return int((args[0] & m) < (args[1] & m))
    if op is Op.ICMP_ULE:
        return int((args[0] & m) <= (args[1] & m))
    if op is Op.ICMP_UGT:
        return int((args[0] & m) > (args[1] & m))
    if op is Op.ICMP_UGE:
        return int((args[0] & m) >= (args[1] & m))
    if op is Op.ICMP_SLT:
        return int(to_signed(args[0], width) < to_signed(args[1], width))
    if op is Op.ICMP_SLE:
        return int(to_signed(args[0], width) <= to_signed(args[1], width))
    if op is Op.ICMP_SGT:
        return int(to_signed(args[0], width) > to_signed(args[1], width))
    if op is Op.ICMP_SGE:
        return int(to_signed(args[0], width) >= to_signed(args[1], width))

    if op is Op.SELECT:
        return (args[1] if (args[0] & 1) else args[2]) & m
    if op is Op.ZEXT:
        return args[0] & 1
    if op is Op.SEXT:
        return m if (args[0] & 1) else 0
    if op is Op.TRUNC:
        return args[0] & 1

    if op is Op.NEG:
        return (-args[0]) & m
    if op is Op.NOT:
        return (~args[0]) & m
    if op in (Op.ABS, Op.ABS_NSW):
        sa = to_signed(args[0], width)
        if op is Op.ABS_NSW and sa == smin:
            return None
        return to_unsigned(-sa if sa < 0 else sa, width)
    if op is Op.UMIN:
        return min(args[0] & m, args[1] & m)
    if op is Op.UMAX:
        return max(args[0] & m, args[1] & m)
    if op is Op.SMIN:
        sa, sb = to_signed(args[0], width), to_signed(args[1], width)
        return to_unsigned(min(sa, sb), width)
    if op is Op.SMAX:
        sa, sb = to_signed(args[0], width), to_signed(args[1], width)
        return to_unsigned(max(sa, sb), width)

    raise ValueError(f"Unsupported op: {op}")


def eval_concrete_pattern(pat: Pattern, env: dict[str, int], width: int) -> int | None:
    """Evaluate a Pattern concretely; returns None if any executed op produces poison/UB."""
    vals: dict[str, int | None] = dict(env)
    for node in pat.nodes:
        if node.op is Op.SELECT:
            cond = vals[node.args[0]]
            if cond is None:
                vals[node.id] = None
            else:
                vals[node.id] = vals[node.args[1]] if (cond & 1) else vals[node.args[2]]
            continue
        arg_vals = [vals[a] for a in node.args]
        if any(v is None for v in arg_vals):
            vals[node.id] = None
            continue
        vals[node.id] = eval_concrete_op(
            node.op,
            tuple(int(v) for v in arg_vals if v is not None),
            width,
        )
    return vals[pat.root]
