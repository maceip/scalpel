"""Forward/backward completeness theory and pattern reduction (POPL 2027, Section 4.2).

Implements:
  - Definition 4.1 (Forward and backward completeness of an operation for a domain)
  - Corollary 4.2 (Completeness of best sequential composition)
  - Definition 4.3 (Pattern reduction: cutting complete non-shared SSA edges)
  - Exhaustive finite-width completeness verifier & counterexample finder (all arities)
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools

from .domains import DomainKind, DomainVal, KnownBits, SConstRange, UConstRange, bitmask
from .ir import (
    NodeType,
    Op,
    Pattern,
    PatternInput,
    PatternNode,
    canonicalize_pattern,
    eval_concrete_op,
    op_arg_types,
    op_arity,
    op_result_type,
)


@dataclass(frozen=True)
class OpCompleteness:
    """Completeness classification of an operator for a single abstract domain."""

    forward: bool
    backward_args: frozenset[int]


COMPLETENESS_TABLE: dict[DomainKind, dict[Op, OpCompleteness]] = {
    DomainKind.KNOWN_BITS: {
        # Bit-independent operators are both forward and backward complete in KnownBits
        Op.AND: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.OR: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.XOR: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.NOT: OpCompleteness(forward=True, backward_args=frozenset({0})),
        Op.TRUNC: OpCompleteness(forward=True, backward_args=frozenset({0})),
        # i1 has exact KnownBits abstraction for all non-empty subsets
        Op.ZEXT: OpCompleteness(forward=True, backward_args=frozenset({0})),
        Op.SEXT: OpCompleteness(forward=False, backward_args=frozenset({0})),
        Op.SELECT: OpCompleteness(forward=False, backward_args=frozenset({0, 1, 2})),
    },
    DomainKind.UCONST_RANGE: {
        # add_nuw / sub_nuw are forward-complete but NOT backward-complete
        # because poison filtering can exclude an endpoint while an interior hole survives.
        Op.ADD_NUW: OpCompleteness(forward=True, backward_args=frozenset()),
        Op.SUB_NUW: OpCompleteness(forward=True, backward_args=frozenset()),
        Op.UMIN: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.UMAX: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.NOT: OpCompleteness(forward=True, backward_args=frozenset({0})),
        Op.ZEXT: OpCompleteness(forward=True, backward_args=frozenset({0})),
        Op.SEXT: OpCompleteness(forward=False, backward_args=frozenset({0})),
        Op.SELECT: OpCompleteness(forward=False, backward_args=frozenset({0, 1, 2})),
        Op.ICMP_ULT: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.ICMP_ULE: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.ICMP_UGT: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.ICMP_UGE: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
    },
    DomainKind.SCONST_RANGE: {
        Op.ADD_NSW: OpCompleteness(forward=True, backward_args=frozenset()),
        Op.SUB_NSW: OpCompleteness(forward=True, backward_args=frozenset()),
        Op.SMIN: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.SMAX: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.NOT: OpCompleteness(forward=True, backward_args=frozenset({0})),
        Op.ZEXT: OpCompleteness(forward=True, backward_args=frozenset({0})),
        Op.SEXT: OpCompleteness(forward=False, backward_args=frozenset({0})),
        Op.SELECT: OpCompleteness(forward=False, backward_args=frozenset({0, 1, 2})),
        Op.ICMP_SLT: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.ICMP_SLE: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.ICMP_SGT: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
        Op.ICMP_SGE: OpCompleteness(forward=True, backward_args=frozenset({0, 1})),
    },
}


def is_forward_complete(op: Op, domain: DomainKind) -> bool:
    entry = COMPLETENESS_TABLE.get(domain, {}).get(op)
    return bool(entry.forward) if entry is not None else False


def is_backward_complete(op: Op, arg_idx: int, domain: DomainKind) -> bool:
    entry = COMPLETENESS_TABLE.get(domain, {}).get(op)
    return (arg_idx in entry.backward_args) if entry is not None else False


def is_use_complete(producer_op: Op, consumer_op: Op, arg_idx: int, domain: DomainKind) -> bool:
    """Section 4.2.1: A use of SSA value v by op is complete iff the producer is
    forward complete OR the consumer is backward complete at that argument position.
    """
    return is_forward_complete(producer_op, domain) or is_backward_complete(
        consumer_op, arg_idx, domain
    )


def _reachable_refs(pat: Pattern, start: str) -> set[str]:
    nmap = pat.node_map
    visited: set[str] = set()
    stack = [start]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        n = nmap.get(cur)
        if n is not None:
            stack.extend(n.args)
    return visited


def _split_at_edge(
    pat: Pattern,
    producer_id: str,
    consumer_id: str,
    arg_idx: int,
) -> tuple[Pattern, Pattern]:
    """Split `pat` into (rho_prod, rho_con) along internal edge producer_id -> consumer_id."""
    nmap = pat.node_map
    imap = pat.input_map

    prod_refs = _reachable_refs(pat, producer_id)
    prod_nodes = tuple(n for n in pat.nodes if n.id in prod_refs)
    prod_inputs = tuple(i for i in pat.inputs if i.name in prod_refs)
    rho_prod = Pattern(inputs=prod_inputs, nodes=prod_nodes, root=producer_id)

    fresh_name = f"cut_{producer_id}"
    while fresh_name in imap or fresh_name in nmap:
        fresh_name = f"_{fresh_name}"
    fresh_ty = nmap[producer_id].ty

    new_nodes_all: list[PatternNode] = []
    for n in pat.nodes:
        if n.id == consumer_id:
            new_args = list(n.args)
            new_args[arg_idx] = fresh_name
            new_nodes_all.append(PatternNode(n.id, n.op, tuple(new_args), n.ty))
        else:
            new_nodes_all.append(n)

    new_nmap = {n.id: n for n in new_nodes_all}
    con_refs: set[str] = set()
    stack = [pat.root]
    while stack:
        cur = stack.pop()
        if cur in con_refs:
            continue
        con_refs.add(cur)
        if cur in new_nmap:
            stack.extend(new_nmap[cur].args)

    con_nodes = tuple(n for n in new_nodes_all if n.id in con_refs)
    con_inputs = (
        *tuple(i for i in pat.inputs if i.name in con_refs),
        PatternInput(fresh_name, fresh_ty),
    )
    rho_con = Pattern(inputs=con_inputs, nodes=con_nodes, root=pat.root)
    return rho_prod, rho_con


def _find_cuttable_edge(pat: Pattern, domain: DomainKind) -> tuple[str, str, int] | None:
    """Find a cuttable complete internal SSA use (producer_id, consumer_id, arg_idx)."""
    nmap = pat.node_map
    uses = pat.use_counts()

    for node in pat.nodes:
        for idx, arg in enumerate(node.args):
            if arg not in nmap:
                continue
            if uses.get(arg, 0) != 1:
                continue
            prod_node = nmap[arg]
            if not is_use_complete(prod_node.op, node.op, idx, domain):
                continue

            prod_refs = _reachable_refs(pat, arg)
            outside_refs: set[str] = set()
            for other in pat.nodes:
                if other.id in prod_refs:
                    continue
                for o_idx, o_arg in enumerate(other.args):
                    if other.id == node.id and o_idx == idx:
                        continue
                    outside_refs.add(o_arg)

            if prod_refs.isdisjoint(outside_refs):
                return (arg, node.id, idx)
    return None


def _is_trivial_single_inst(pat: Pattern) -> bool:
    """Definition 4.3: one instruction with no repeated operand reduces to ∅."""
    return pat.num_instructions <= 1 and not pat.has_repeated_operand()


def reduce_pattern(pat: Pattern, domain: DomainKind) -> list[Pattern]:
    """Pattern reduction (Definition 4.3, Section 4.2.1)."""
    if _is_trivial_single_inst(pat):
        return []

    root_only = domain in (DomainKind.UCONST_RANGE, DomainKind.SCONST_RANGE)

    if not root_only:
        edge = _find_cuttable_edge(pat, domain)
        if edge is None:
            return [pat]
        rho_prod, rho_con = _split_at_edge(pat, *edge)
        return reduce_pattern(rho_prod, domain) + reduce_pattern(rho_con, domain)

    nmap = pat.node_map
    uses = pat.use_counts()
    for node in pat.nodes:
        for idx, arg in enumerate(node.args):
            if arg not in nmap or uses.get(arg, 0) != 1:
                continue
            prod_node = nmap[arg]
            if not is_use_complete(prod_node.op, node.op, idx, domain):
                continue
            prod_refs = _reachable_refs(pat, arg)
            outside_refs: set[str] = set()
            for other in pat.nodes:
                if other.id in prod_refs:
                    continue
                for o_idx, o_arg in enumerate(other.args):
                    if other.id == node.id and o_idx == idx:
                        continue
                    outside_refs.add(o_arg)
            if not prod_refs.isdisjoint(outside_refs):
                continue
            rho_prod, rho_con = _split_at_edge(pat, arg, node.id, idx)
            if not reduce_pattern(rho_prod, domain):
                return reduce_pattern(rho_con, domain)
    return [pat]


def reduce_and_canonicalize_patterns(
    patterns_with_counts: dict[str, tuple[Pattern, int]],
    domain: DomainKind,
    alarm_raw_keys: set[str] | None = None,
) -> tuple[dict[str, tuple[Pattern, int]], set[str]]:
    """Reduce all mined patterns, merge frequencies by canonical key, and propagate alarm provenance."""
    reduced_map: dict[str, tuple[Pattern, int]] = {}
    reduced_alarm_keys: set[str] = set()
    alarm_set = alarm_raw_keys or set()

    for raw_key, (pat, count) in patterns_with_counts.items():
        from_alarm = raw_key in alarm_set
        for sub in reduce_pattern(pat, domain):
            canon = canonicalize_pattern(sub)
            key = canon.format_expr()
            if key in reduced_map:
                prev_pat, prev_cnt = reduced_map[key]
                reduced_map[key] = (prev_pat, prev_cnt + count)
            else:
                reduced_map[key] = (canon, count)
            if from_alarm:
                reduced_alarm_keys.add(key)
    return reduced_map, reduced_alarm_keys


def _all_domain_elements(domain: DomainKind, width: int) -> list[DomainVal]:
    """Enumerate all non-bottom abstract elements at small bitwidth."""
    if domain is DomainKind.KNOWN_BITS:
        out_kb: list[DomainVal] = []

        def rec(bit: int, z: int, o: int) -> None:
            if bit == width:
                out_kb.append(KnownBits(width, z, o))
                return
            b = 1 << bit
            rec(bit + 1, z | b, o)
            rec(bit + 1, z, o | b)
            rec(bit + 1, z, o)

        rec(0, 0, 0)
        return out_kb

    if domain is DomainKind.UCONST_RANGE:
        hi_max = bitmask(width)
        return [
            UConstRange(width, lo, hi)
            for lo in range(hi_max + 1)
            for hi in range(lo, hi_max + 1)
        ]

    smin = -(1 << (width - 1))
    smax = (1 << (width - 1)) - 1
    return [
        SConstRange(width, lo, hi)
        for lo in range(smin, smax + 1)
        for hi in range(lo, smax + 1)
    ]


def _alpha(domain: DomainKind, width: int, vals: set[int]) -> DomainVal:
    if domain is DomainKind.KNOWN_BITS:
        return KnownBits.from_concrete_set(width, vals)
    if domain is DomainKind.UCONST_RANGE:
        return UConstRange.from_concrete_set(width, vals)
    return SConstRange.from_concrete_set(width, vals)


@dataclass(frozen=True)
class CompletenessCheckResult:
    op: Op
    domain: DomainKind
    width: int
    forward_complete: bool
    forward_counterexample: str | None
    backward_complete_args: frozenset[int]
    backward_counterexamples: dict[int, str]
    concrete_evaluations: int


def verify_op_completeness(op: Op, domain: DomainKind, width: int = 3) -> CompletenessCheckResult:
    """Exhaustively verify Definition 4.1 (forward & backward completeness) at bitwidth `width`
    across ALL arities (unary, binary, ternary, ...) with zero shortcuts.
    """
    arg_tys = op_arg_types(op)
    out_ty = op_result_type(op)
    out_w = 1 if out_ty is NodeType.BOOL else width
    arity = op_arity(op)

    elems_per_arg = [
        _all_domain_elements(domain, 1 if ty is NodeType.BOOL else width)
        for ty in arg_tys
    ]
    concs_per_arg = [[e.concretize() for e in elems] for elems in elems_per_arg]
    eval_count = 0

    # 1. Forward completeness: ∀ (A_0, ..., A_{k-1}), γ(α(op~(γ(A)))) == op~(γ(A))
    fwd_ok = True
    fwd_cex: str | None = None
    arg_indices_product = itertools.product(*(range(len(elems)) for elems in elems_per_arg))

    for idx_tuple in arg_indices_product:
        chosen_elems = tuple(elems_per_arg[i][idx_tuple[i]] for i in range(arity))
        chosen_concs = [concs_per_arg[i][idx_tuple[i]] for i in range(arity)]
        img: set[int] = set()
        for c_args in itertools.product(*chosen_concs):
            eval_count += 1
            v = eval_concrete_op(op, c_args, width)
            if v is not None:
                img.add(v)
        if img:
            closed = set(_alpha(domain, out_w, img).concretize())
            if closed != img:
                fwd_ok = False
                elem_str = ", ".join(str(e) for e in chosen_elems)
                fwd_cex = f"A=({elem_str}) -> img={sorted(img)} != γ(α(img))={sorted(closed)}"
                break

    # 2. Backward completeness per argument i (exhaustive over ALL non-empty subsets C_i
    #    and ALL abstract elements A_j for every j != i, including arity == 3 Select!):
    bwd_ok_args: set[int] = set()
    bwd_cexs: dict[int, str] = {}

    for arg_idx in range(arity):
        arg_w = 1 if arg_tys[arg_idx] is NodeType.BOOL else width
        n_vals = 1 << arg_w

        # Test ALL non-empty subsets (both closed and non-closed) directly via concrete eval
        subsets_with_closure: list[tuple[list[int], list[int]]] = []
        for mask in range(1, 1 << n_vals):
            subset = [v for v in range(n_vals) if (mask >> v) & 1]
            closed_list = _alpha(domain, arg_w, set(subset)).concretize()
            subsets_with_closure.append((subset, closed_list))

        other_positions = [j for j in range(arity) if j != arg_idx]
        other_idx_ranges = [range(len(elems_per_arg[j])) for j in other_positions]

        ok = True
        cex: str | None = None
        for sub, closed_list in subsets_with_closure:
            if not ok:
                break
            for other_choice in itertools.product(*other_idx_ranges):
                concs_sub: list[list[int]] = [[] for _ in range(arity)]
                concs_cl: list[list[int]] = [[] for _ in range(arity)]
                concs_sub[arg_idx] = sub
                concs_cl[arg_idx] = closed_list
                other_desc: list[str] = []
                for pos_k, j in enumerate(other_positions):
                    e_idx = other_choice[pos_k]
                    concs_sub[j] = concs_per_arg[j][e_idx]
                    concs_cl[j] = concs_per_arg[j][e_idx]
                    other_desc.append(f"arg{j}={elems_per_arg[j][e_idx]}")

                img_sub: set[int] = set()
                for c_args in itertools.product(*concs_sub):
                    eval_count += 1
                    v = eval_concrete_op(op, c_args, width)
                    if v is not None:
                        img_sub.add(v)

                img_cl: set[int] = set()
                for c_args in itertools.product(*concs_cl):
                    eval_count += 1
                    v = eval_concrete_op(op, c_args, width)
                    if v is not None:
                        img_cl.add(v)

                a_sub = _alpha(domain, out_w, img_sub)
                a_cl = _alpha(domain, out_w, img_cl)
                if a_sub != a_cl:
                    ok = False
                    others_s = ", ".join(other_desc)
                    cex = f"arg{arg_idx} C={sub}, γ(α(C))={closed_list} ({others_s}): {a_sub} != {a_cl}"
                    break

        if ok:
            bwd_ok_args.add(arg_idx)
        elif cex is not None:
            bwd_cexs[arg_idx] = cex

    return CompletenessCheckResult(
        op=op,
        domain=domain,
        width=width,
        forward_complete=fwd_ok,
        forward_counterexample=fwd_cex,
        backward_complete_args=frozenset(bwd_ok_args),
        backward_counterexamples=bwd_cexs,
        concrete_evaluations=eval_count,
    )


@dataclass(frozen=True)
class CompletenessSuiteSummary:
    width: int
    entries_checked: int
    total_concrete_evaluations: int
    exhaustive_enumerated: bool
    errors: tuple[str, ...]


def verify_completeness_table_detailed(width: int = 3) -> CompletenessSuiteSummary:
    """Exhaustively verify every claimed completeness entry in COMPLETENESS_TABLE."""
    errors: list[str] = []
    entries_checked = 0
    total_evals = 0

    for domain, ops in COMPLETENESS_TABLE.items():
        for op, claimed in ops.items():
            entries_checked += 1
            res = verify_op_completeness(op, domain, width=width)
            total_evals += res.concrete_evaluations
            if claimed.forward and not res.forward_complete:
                errors.append(
                    f"UNSOUND forward completeness claim for {op.value} in {domain.display_name}: "
                    f"{res.forward_counterexample}"
                )
            for idx in claimed.backward_args:
                if idx not in res.backward_complete_args:
                    errors.append(
                        f"UNSOUND backward completeness claim for {op.value}[arg {idx}] in "
                        f"{domain.display_name}: {res.backward_counterexamples.get(idx)}"
                    )

    return CompletenessSuiteSummary(
        width=width,
        entries_checked=entries_checked,
        total_concrete_evaluations=total_evals,
        exhaustive_enumerated=True,
        errors=tuple(errors),
    )


def verify_completeness_table(width: int = 3) -> list[str]:
    """Verify every claimed completeness entry in COMPLETENESS_TABLE at bitwidth `width`."""
    return list(verify_completeness_table_detailed(width=width).errors)
