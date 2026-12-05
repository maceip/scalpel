"""Randomized & exhaustive soundness fuzzing for base transformers and SMT synthesis."""

from __future__ import annotations

import random

from scalpel.audit import IndependentSoundnessAuditor
from scalpel.base_transformers import eval_base_op
from scalpel.domains import (
    DomainKind,
    DomainVal,
    KnownBits,
    SConstRange,
    UConstRange,
)
from scalpel.ir import NodeType, Op, PatternBuilder, eval_concrete_op, eval_concrete_pattern, op_arg_types
from scalpel.smt import SMTSynthesizer


def _random_domain_val(rng: random.Random, domain: DomainKind, width: int) -> DomainVal:
    vals = [v for v in range(1 << width) if rng.random() < 0.45]
    if not vals:
        vals = [rng.randrange(1 << width)]
    if domain is DomainKind.KNOWN_BITS:
        return KnownBits.from_concrete_set(width, vals)
    if domain is DomainKind.UCONST_RANGE:
        return UConstRange.from_concrete_set(width, vals)
    return SConstRange.from_concrete_set(width, vals)


def test_fuzz_all_base_transformers_sound_4bit() -> None:
    """Fuzz EVERY built-in per-instruction transformer across all 3 domains for 100% soundness."""
    rng = random.Random(2027)
    w = 4
    for domain in (DomainKind.KNOWN_BITS, DomainKind.UCONST_RANGE, DomainKind.SCONST_RANGE):
        for op in Op:
            arg_tys = op_arg_types(op)
            for _ in range(25):
                abs_args = tuple(
                    _random_domain_val(rng, domain, 1 if ty is NodeType.BOOL else w)
                    for ty in arg_tys
                )
                abs_out = eval_base_op(op, domain, w, abs_args)
                concs = [a.concretize() for a in abs_args]
                for _sample in range(12):
                    c_in = tuple(rng.choice(cs) for cs in concs)
                    c_out = eval_concrete_op(op, c_in, w)
                    if c_out is None:
                        continue
                    assert abs_out.contains(c_out), (
                        f"SOUNDNESS BUG in base transformer {domain.display_name}::{op.value}: "
                        f"abs_in={abs_args} -> abs_out={abs_out}, "
                        f"but concrete {c_in} -> {c_out} not in γ(abs_out)!"
                    )


def test_fuzz_smt_synthesizer_and_independent_auditor_exact_4bit() -> None:
    """Verify Bitwuzla synthesis & 2w-bit LangRef auditor match brute-force α(f~(γ(A)))."""
    synth = SMTSynthesizer()
    auditor = IndependentSoundnessAuditor()
    rng = random.Random(1337)
    w = 4

    patterns = []
    pb = PatternBuilder()
    x, y = pb.var("x"), pb.var("y")
    patterns.append(pb.build(pb.op(Op.SUB_NSW, x, pb.op(Op.SREM, x, y))))

    pb = PatternBuilder()
    x, y = pb.var("x"), pb.var("y")
    patterns.append(pb.build(pb.op(Op.AND, x, pb.op(Op.SUB, x, y))))

    pb = PatternBuilder()
    x, y, z = pb.var("x"), pb.var("y"), pb.var("z")
    patterns.append(pb.build(pb.op(Op.SELECT, pb.op(Op.ICMP_ULT, x, y), x, z)))

    pb = PatternBuilder()
    x, y = pb.var("x"), pb.var("y")
    patterns.append(pb.build(pb.op(Op.XOR, x, pb.op(Op.AND, x, y))))

    for pat in patterns:
        for domain in (DomainKind.KNOWN_BITS, DomainKind.UCONST_RANGE, DomainKind.SCONST_RANGE):
            for _ in range(5):
                abs_in = tuple(_random_domain_val(rng, domain, w) for _ in pat.inputs)
                res = synth.synthesize_best(pat, domain, w, abs_in)
                assert not res.timed_out
                concs = [a.concretize() for a in abs_in]
                exact_outs: set[int] = set()
                if len(pat.inputs) == 2:
                    for c0 in concs[0]:
                        for c1 in concs[1]:
                            v = eval_concrete_pattern(
                                pat, {pat.inputs[0].name: c0, pat.inputs[1].name: c1}, w
                            )
                            if v is not None:
                                exact_outs.add(v)
                else:
                    for c0 in concs[0]:
                        for c1 in concs[1]:
                            for c2 in concs[2]:
                                v = eval_concrete_pattern(
                                    pat,
                                    {
                                        pat.inputs[0].name: c0,
                                        pat.inputs[1].name: c1,
                                        pat.inputs[2].name: c2,
                                    },
                                    w,
                                )
                                if v is not None:
                                    exact_outs.add(v)
                expected: DomainVal
                if domain is DomainKind.KNOWN_BITS:
                    expected = KnownBits.from_concrete_set(w, exact_outs)
                elif domain is DomainKind.UCONST_RANGE:
                    expected = UConstRange.from_concrete_set(w, exact_outs)
                else:
                    expected = SConstRange.from_concrete_set(w, exact_outs)
                assert res.output == expected, (
                    f"Exactness mismatch on {pat.format_expr()} ({domain.value}) for {abs_in}: "
                    f"SMT={res.output} vs brute-force={expected}"
                )
                assert synth.verify_entry_sound(pat, w, abs_in, res.output)
                assert auditor.verify_table_entry(pat, w, abs_in, res.output)
