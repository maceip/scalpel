"""Tests for completeness theory, pattern reduction (POPL 2027 Section 4.2), and canonicalization."""

from __future__ import annotations

from scalpel.completeness import (
    reduce_and_canonicalize_patterns,
    reduce_pattern,
    verify_completeness_table_detailed,
    verify_op_completeness,
)
from scalpel.domains import DomainKind
from scalpel.ir import Op, PatternBuilder, canonicalize_pattern, match_pattern


def test_paper_example1_cut_complete_producer() -> None:
    """POPL 2027 Section 4.2.1 Example 1 (p. 16)."""
    pb = PatternBuilder()
    u, v, w, x, y = [pb.var(n) for n in ("u", "v", "w", "x", "y")]
    a = pb.op(Op.AND, u, v, name="a")
    b = pb.op(Op.XOR, w, a, name="b")
    c = pb.op(Op.SUB, x, y, name="c")
    o = pb.op(Op.ADD, b, c, name="o")
    pat = pb.build(o)

    reduced = reduce_pattern(pat, DomainKind.KNOWN_BITS)
    assert len(reduced) == 1
    canon = canonicalize_pattern(reduced[0])
    assert canon.num_instructions == 2
    assert canon.format_expr() == "add(x0, sub(x1, x2))"

    # Alarm provenance propagates from raw key to reduced key
    raw_key = pat.canonical_key()
    red_map, red_alarms = reduce_and_canonicalize_patterns(
        {raw_key: (pat, 3)}, DomainKind.KNOWN_BITS, alarm_raw_keys={raw_key}
    )
    assert "add(x0, sub(x1, x2))" in red_map
    assert "add(x0, sub(x1, x2))" in red_alarms


def test_paper_example2_discard_backward_complete_root() -> None:
    """POPL 2027 Section 4.2.1 Example 2 (pp. 16-17)."""
    pb = PatternBuilder()
    x, y, z, u, v, w = [pb.var(n) for n in ("x", "y", "z", "u", "v", "w")]
    a = pb.op(Op.UDIV, x, y, name="a")
    b = pb.op(Op.SUB, a, z, name="b")
    c = pb.op(Op.MUL, u, v, name="c")
    d = pb.op(Op.ADD, c, w, name="d")
    o = pb.op(Op.XOR, b, d, name="o")
    pat = pb.build(o)

    reduced = reduce_pattern(pat, DomainKind.KNOWN_BITS)
    exprs = {canonicalize_pattern(r).format_expr() for r in reduced}
    assert exprs == {"sub(udiv(x0, x1), x2)", "add(x0, mul(x1, x2))"}


def test_paper_example3_ssa_reuse_blocks_cut() -> None:
    """POPL 2027 Section 4.2.1 Example 3 (p. 17)."""
    pb = PatternBuilder()
    x = pb.var("x")
    y = pb.var("y")
    a = pb.op(Op.AND, x, y, name="a")
    o = pb.op(Op.XOR, a, x, name="o")
    pat = pb.build(o)

    reduced = reduce_pattern(pat, DomainKind.KNOWN_BITS)
    assert len(reduced) == 1
    assert reduced[0].num_instructions == 2
    assert reduced[0].has_repeated_operand()


def test_compositionally_complete_pattern_reduces_to_empty() -> None:
    pb = PatternBuilder()
    x, y, z = pb.var("x"), pb.var("y"), pb.var("z")
    t = pb.op(Op.AND, x, y)
    o = pb.op(Op.AND, t, z)
    pat = pb.build(o)

    assert reduce_pattern(pat, DomainKind.KNOWN_BITS) == []


def test_canonicalization_commutativity_symmetric_ties_and_icmp() -> None:
    # 1. ICmp flip + alpha-renaming
    pb1 = PatternBuilder()
    a1, b1, c1, d1 = pb1.var("p"), pb1.var("q"), pb1.var("r"), pb1.var("s")
    p1 = canonicalize_pattern(pb1.build(pb1.op(Op.SELECT, pb1.op(Op.ICMP_UGT, b1, a1), c1, d1)))

    pb2 = PatternBuilder()
    a2, b2, c2, d2 = pb2.var("x"), pb2.var("y"), pb2.var("z"), pb2.var("w")
    p2 = canonicalize_pattern(pb2.build(pb2.op(Op.SELECT, pb2.op(Op.ICMP_ULT, a2, b2), c2, d2)))
    assert p1.format_expr() == p2.format_expr()
    assert match_pattern(p1, p2) is not None

    # 2. Symmetric subtree tie with asymmetric shared variable:
    #    add(sub(a, b), sub(c, a)) == add(sub(c, a), sub(a, b))
    pb3 = PatternBuilder()
    va, vb, vc = pb3.var("a"), pb3.var("b"), pb3.var("c")
    sym1 = pb3.build(pb3.op(Op.ADD, pb3.op(Op.SUB, va, vb), pb3.op(Op.SUB, vc, va)))

    pb4 = PatternBuilder()
    wa, wb, wc = pb4.var("a"), pb4.var("b"), pb4.var("c")
    sym2 = pb4.build(pb4.op(Op.ADD, pb4.op(Op.SUB, wc, wa), pb4.op(Op.SUB, wa, wb)))
    assert sym1.canonical_key() == sym2.canonical_key()

    # 3. Fully symmetric variable-swapped tie:
    #    add(sub(a, b), sub(b, a)) == add(sub(b, a), sub(a, b))
    pb5 = PatternBuilder()
    p_ab_ba = pb5.build(
        pb5.op(
            Op.ADD,
            pb5.op(Op.SUB, pb5.var("a"), pb5.var("b")),
            pb5.op(Op.SUB, pb5.var("b"), pb5.var("a")),
        )
    )
    pb6 = PatternBuilder()
    p_ba_ab = pb6.build(
        pb6.op(
            Op.ADD,
            pb6.op(Op.SUB, pb6.var("b"), pb6.var("a")),
            pb6.op(Op.SUB, pb6.var("a"), pb6.var("b")),
        )
    )
    assert p_ab_ba.canonical_key() == p_ba_ab.canonical_key()


def test_completeness_table_exhaustively_enumerated_including_ternary_select() -> None:
    summary = verify_completeness_table_detailed(width=3)
    assert summary.errors == ()
    assert summary.exhaustive_enumerated is True
    assert summary.entries_checked == 32
    assert summary.total_concrete_evaluations >= 100_000

    # Verify ternary Op.SELECT actually performs tens of thousands of concrete evaluations
    sel_check = verify_op_completeness(Op.SELECT, DomainKind.UCONST_RANGE, width=3)
    assert not sel_check.forward_complete
    assert sel_check.forward_counterexample is not None
    assert sel_check.backward_complete_args == frozenset({0, 1, 2})
    assert sel_check.concrete_evaluations > 50_000

    # Verify poison-producing ADD_NUW is forward-complete in UCR but NOT backward-complete
    add_nuw_check = verify_op_completeness(Op.ADD_NUW, DomainKind.UCONST_RANGE, width=3)
    assert add_nuw_check.forward_complete
    assert add_nuw_check.backward_complete_args == frozenset()
    assert 0 in add_nuw_check.backward_counterexamples
