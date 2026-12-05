"""Tests for Bitwuzla SMT synthesis, parametric rules, pruning, and independent 2w-bit auditing."""

from __future__ import annotations

from scalpel.audit import IndependentSoundnessAuditor
from scalpel.base_transformers import eval_sequential_base
from scalpel.domains import DomainKind, KnownBits, UConstRange
from scalpel.ir import Op, PatternBuilder
from scalpel.smt import ParametricRule, ParametricRuleKind, SMTSynthesizer
from scalpel.tables import (
    LookupTableTransformer,
    TableEntry,
    prune_cross_pattern,
    synthesize_pattern_table,
)


def test_paper_headline_pattern_x_sub_nsw_x_srem_y() -> None:
    """POPL 2027 Section 2 & Fig. 1: pat(x, y) = x -nsw (x % y)."""
    pb = PatternBuilder()
    x, y = pb.var("x"), pb.var("y")
    r = pb.op(Op.SREM, x, y)
    o = pb.op(Op.SUB_NSW, x, r)
    pat = pb.build(o)

    synth = SMTSynthesizer()
    auditor = IndependentSoundnessAuditor()
    e1_in = (KnownBits.from_str("???1"), KnownBits.from_str("0110"))
    e2_in = (KnownBits.from_str("????"), KnownBits.from_str("??00"))
    e3_in = (KnownBits.from_str("????"), KnownBits.from_str("1100"))

    res_e2 = synth.synthesize_best(pat, DomainKind.KNOWN_BITS, 4, e2_in)
    assert res_e2.output == KnownBits.from_str("??00")
    assert synth.eval_sequential_best(pat, DomainKind.KNOWN_BITS, 4, e2_in) == KnownBits.from_str(
        "????"
    )
    assert synth.verify_entry_sound(pat, 4, e2_in, res_e2.output)
    assert auditor.verify_table_entry(pat, 4, e2_in, res_e2.output)

    tbl = synthesize_pattern_table(
        pat,
        DomainKind.KNOWN_BITS,
        4,
        {e1_in: 10, e2_in: 50, e3_in: 20},
        synth,
        verify_soundness=True,
    )
    assert len(tbl.entries) == 1
    assert tbl.entries[0].inputs == e2_in
    assert tbl.entries[0].output == KnownBits.from_str("??00")
    assert tbl.entries[0].independent_audit_verified is True
    assert tbl.stats.pruned_intra == 1
    assert tbl.lookup(e3_in) == KnownBits.from_str("??00")


def test_paper_section1_x_and_x_minus_1_and_independent_auditor_rejection() -> None:
    """POPL 2027 Section 1.1 + verify IndependentSoundnessAuditor rejects unsound claims."""
    pb = PatternBuilder()
    x = pb.var("x")
    one = pb.var("c")
    pat = pb.build(pb.op(Op.AND, x, pb.op(Op.SUB, x, one)))

    synth = SMTSynthesizer()
    auditor = IndependentSoundnessAuditor()
    inp = (KnownBits.top(8), KnownBits.constant(8, 1))
    res = synth.synthesize_best(pat, DomainKind.KNOWN_BITS, 8, inp)
    assert res.output == KnownBits.from_str("???????0")
    assert auditor.verify_table_entry(pat, 8, inp, res.output)

    # Unsound output (claiming low 2 bits are 0 when x=3 gives 2 = 0b10) MUST be rejected!
    assert not auditor.verify_table_entry(pat, 8, inp, KnownBits.from_str("??????00"))
    # Unsound parametric rule MUST be rejected!
    bad_rule = ParametricRule(ParametricRuleKind.KB_PRESERVE_TRAILING_ZEROS, 1, -1)
    assert not auditor.verify_parametric_rule(pat, 8, bad_rule)


def test_paper_section6_clamav_select_parametric_generalization_and_cmake_udiv() -> None:
    """Verify ClamAV select generalizes to UNSEEN constants K via QF_BV parametric synthesis."""
    synth = SMTSynthesizer()

    pb1 = PatternBuilder()
    x, ck, c0 = pb1.var("x"), pb1.var("ck"), pb1.var("c0")
    p_clam = pb1.build(pb1.op(Op.SELECT, pb1.op(Op.ICMP_ULT, x, ck), x, c0))

    # Synthesize ONLY on K = 4, then query an UNSEEN constant K = 64!
    in_train = (UConstRange.top(32), UConstRange.constant(32, 4), UConstRange.constant(32, 0))
    tbl = synthesize_pattern_table(
        p_clam,
        DomainKind.UCONST_RANGE,
        32,
        {in_train: 1},
        synth,
        verify_soundness=True,
        generalize_inputs=True,
        synthesize_parametric=True,
    )
    in_unseen_64 = (UConstRange.top(32), UConstRange.constant(32, 64), UConstRange.constant(32, 0))
    assert tbl.lookup(in_unseen_64) == UConstRange(32, 0, 63)

    # Verify stored seq_output matches generalized final_inputs (not narrow training inputs)
    for entry in tbl.entries:
        assert entry.seq_output == eval_sequential_base(
            p_clam, DomainKind.UCONST_RANGE, 32, entry.inputs
        )

    # CMake: udiv(sub(a, 1), a) -> always 0!
    pb2 = PatternBuilder()
    a, c1 = pb2.var("a"), pb2.var("c1")
    p_cmake = pb2.build(pb2.op(Op.UDIV, pb2.op(Op.SUB, a, c1), a))

    in_cmake = (KnownBits.top(8), KnownBits.constant(8, 1))
    res_cmake = synth.synthesize_best(p_cmake, DomainKind.KNOWN_BITS, 8, in_cmake)
    assert res_cmake.output == KnownBits.constant(8, 0)


def test_cross_pattern_subsumption_pruning() -> None:
    """POPL 2027 Definition 3.12: entry in specific pattern subsumed by subpattern table."""
    synth = SMTSynthesizer()

    pb_sub = PatternBuilder()
    xp, yp = pb_sub.var("x0"), pb_sub.var("x1")
    p_sub = pb_sub.build(pb_sub.op(Op.SUB_NSW, xp, yp))
    t_sub = LookupTableTransformer(
        pattern=p_sub,
        domain=DomainKind.KNOWN_BITS,
        width=4,
        entries=[
            TableEntry(
                inputs=(KnownBits.from_str("??00"), KnownBits.from_str("??00")),
                output=KnownBits.from_str("??00"),
            )
        ],
    )

    pb_pat = PatternBuilder()
    x, y = pb_pat.var("x0"), pb_pat.var("x1")
    p_pat = pb_pat.build(pb_pat.op(Op.SUB_NSW, x, pb_pat.op(Op.SREM, x, y)))
    t_pat = LookupTableTransformer(
        pattern=p_pat,
        domain=DomainKind.KNOWN_BITS,
        width=4,
        entries=[
            TableEntry(
                inputs=(KnownBits.from_str("??00"), KnownBits.from_str("1100")),
                output=KnownBits.from_str("??00"),
            ),
            TableEntry(
                inputs=(KnownBits.from_str("????"), KnownBits.from_str("??00")),
                output=KnownBits.from_str("??00"),
            ),
        ],
    )

    pruned = prune_cross_pattern([t_sub, t_pat], synth)
    assert pruned == 1
    assert len(t_pat.entries) == 1
    assert t_pat.entries[0].inputs == (KnownBits.from_str("????"), KnownBits.from_str("??00"))
