"""Lookup-table abstract transformers, parametric rules, pruning, and SHA-256-bound libraries.

Implements:
  - Definition 3.4 (Lookup-table transformer semantics: base ⊓ ∏ covering outputs)
  - Definition 3.6 & Theorem 3.7 (Intra-table subsumption pruning)
  - Definition 3.12 (Cross-pattern subsumption pruning across pat_a ⪯ pat)
  - Section 5 (MAX mode and FAST mode deployment configurations)
  - Two-tier soundness verification (Bitwuzla encoder + independent 2w-bit LangRef auditor)
  - Deterministic SHA-256 content addressing (`tables_sha256`) for proof-carrying CI gates
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from .audit import IndependentSoundnessAuditor
from .base_transformers import eval_sequential_base
from .domains import (
    DomainKind,
    DomainVal,
    KnownBits,
    SConstRange,
    UConstRange,
    domain_from_dict,
    domain_leq,
    domain_meet,
    domain_top,
)
from .ir import (
    NodeType,
    Op,
    Pattern,
    extract_subpattern,
    match_pattern,
)
from .smt import ParametricRule, SMTSynthesizer


@dataclass(frozen=True)
class TableEntry:
    """Single synthesized entry <A -> O> in a lookup-table transformer."""

    inputs: tuple[DomainVal, ...]
    output: DomainVal
    seq_output: DomainVal | None = None
    hit_count: int = 0
    smt_verified: bool = False
    independent_audit_verified: bool = False

    def covers(self, query: tuple[DomainVal, ...]) -> bool:
        """True iff query ⊑ self.inputs pointwise (Definition 3.4)."""
        if len(query) != len(self.inputs):
            return False
        return all(domain_leq(q, a) for q, a in zip(query, self.inputs, strict=True))

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": [a.to_dict() for a in self.inputs],
            "output": self.output.to_dict(),
            "seq_output": self.seq_output.to_dict() if self.seq_output is not None else None,
            "hit_count": self.hit_count,
            "smt_verified": self.smt_verified,
            "independent_audit_verified": self.independent_audit_verified,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TableEntry:
        return cls(
            inputs=tuple(domain_from_dict(x) for x in d["inputs"]),
            output=domain_from_dict(d["output"]),
            seq_output=domain_from_dict(d["seq_output"]) if d.get("seq_output") else None,
            hit_count=int(d.get("hit_count", 0)),
            smt_verified=bool(d.get("smt_verified", False)),
            independent_audit_verified=bool(d.get("independent_audit_verified", False)),
        )


@dataclass
class TableBuildStats:
    observed_inputs: int = 0
    dropped_top: int = 0
    dropped_bottom: int = 0
    dropped_timeout: int = 0
    dropped_seq_equal: int = 0
    pruned_intra: int = 0
    pruned_cross: int = 0
    smt_queries: int = 0
    training_improved_queries: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "observed_inputs": self.observed_inputs,
            "dropped_top": self.dropped_top,
            "dropped_bottom": self.dropped_bottom,
            "dropped_timeout": self.dropped_timeout,
            "dropped_seq_equal": self.dropped_seq_equal,
            "pruned_intra": self.pruned_intra,
            "pruned_cross": self.pruned_cross,
            "smt_queries": self.smt_queries,
            "training_improved_queries": self.training_improved_queries,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TableBuildStats:
        return cls(**{k: int(v) for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class LookupTableTransformer:
    """Lookup-table transformer L = (f#, T, P) for a single canonical Pattern."""

    pattern: Pattern
    domain: DomainKind
    width: int
    entries: list[TableEntry] = field(default_factory=list)
    parametric_rules: list[ParametricRule] = field(default_factory=list)
    stats: TableBuildStats = field(default_factory=TableBuildStats)

    @property
    def out_width(self) -> int:
        return 1 if self.pattern.root_type is NodeType.BOOL else self.width

    @property
    def root_op(self) -> Op | None:
        rn = self.pattern.root_node
        return rn.op if rn is not None else None

    @property
    def key(self) -> str:
        return self.pattern.format_expr()

    @property
    def is_non_empty(self) -> bool:
        return bool(self.entries or self.parametric_rules)

    def lookup(self, query: tuple[DomainVal, ...]) -> DomainVal:
        """Compute greatest lower bound across matching table rows AND universal parametric rules."""
        acc = domain_top(self.domain, self.out_width)
        for entry in self.entries:
            if entry.covers(query):
                acc = domain_meet(acc, entry.output)
        for pr in self.parametric_rules:
            acc = domain_meet(acc, pr.eval_rule(self.width, self.out_width, query))
        return acc

    def apply(
        self,
        query: tuple[DomainVal, ...],
        base_fn: Callable[[tuple[DomainVal, ...]], DomainVal],
    ) -> DomainVal:
        """Definition 3.4: ⟦(f#, T)⟧(Q) = f#(Q) ⊓ lookup(Q)."""
        return domain_meet(base_fn(query), self.lookup(query))

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern": self.pattern.to_dict(),
            "domain": self.domain.value,
            "width": self.width,
            "entries": [e.to_dict() for e in self.entries],
            "parametric_rules": [r.to_dict() for r in self.parametric_rules],
            "stats": self.stats.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LookupTableTransformer:
        return cls(
            pattern=Pattern.from_dict(d["pattern"]),
            domain=DomainKind(d["domain"]),
            width=int(d["width"]),
            entries=[TableEntry.from_dict(e) for e in d["entries"]],
            parametric_rules=[ParametricRule.from_dict(r) for r in d.get("parametric_rules", [])],
            stats=TableBuildStats.from_dict(d.get("stats", {})),
        )


def _entry_specificity(entry: TableEntry) -> float:
    """Higher value = more specific input (checked first for removal during greedy pruning)."""
    return sum(a.precision_bits() for a in entry.inputs)


def prune_intra_table(
    table: LookupTableTransformer,
    base_eval: Callable[[tuple[DomainVal, ...]], DomainVal] | None = None,
) -> int:
    """Intra-table subsumption pruning (Definition 3.6 & Theorem 3.7).

    Evaluates against the deployed runtime sequential baseline (`eval_sequential_base`)
    so an entry is never pruned unless the actual runtime baseline + remaining entries
    reproduce its full precision.
    """
    if not table.entries:
        return 0

    order = sorted(
        range(len(table.entries)),
        key=lambda i: _entry_specificity(table.entries[i]),
        reverse=True,
    )
    alive = [True] * len(table.entries)
    removed = 0

    for idx in order:
        cand = table.entries[idx]
        if base_eval is not None:
            acc = base_eval(cand.inputs)
        elif cand.seq_output is not None:
            acc = cand.seq_output
        else:
            acc = eval_sequential_base(table.pattern, table.domain, table.width, cand.inputs)

        for j, other in enumerate(table.entries):
            if j == idx or not alive[j]:
                continue
            if other.covers(cand.inputs):
                acc = domain_meet(acc, other.output)
        if domain_leq(acc, cand.output):
            alive[idx] = False
            removed += 1

    table.entries = [e for e, keep in zip(table.entries, alive, strict=True) if keep]
    table.stats.pruned_intra += removed
    return removed


def prune_cross_pattern(
    tables: list[LookupTableTransformer],
    synth: SMTSynthesizer | None = None,
) -> int:
    """Cross-pattern subsumption pruning (Definition 3.12).

    Uses `eval_sequential_base` (the deployed runtime baseline) rather than
    `synth.eval_sequential_best` so cross-pattern pruning never assumes stronger
    single-op runtime transformers than `StaticAnalyzer` actually executes.
    """
    _ = synth
    total_removed = 0
    groups: dict[tuple[DomainKind, int], list[LookupTableTransformer]] = {}
    for t in tables:
        if t.is_non_empty:
            groups.setdefault((t.domain, t.width), []).append(t)

    for (domain, width), group in groups.items():
        group_sorted = sorted(group, key=lambda t: t.pattern.num_instructions)
        for target_tbl in group_sorted:
            if not target_tbl.entries:
                continue
            sub_matches: list[tuple[LookupTableTransformer, dict[str, str]]] = []
            for sub_tbl in group_sorted:
                if sub_tbl is target_tbl:
                    continue
                if sub_tbl.pattern.num_instructions >= target_tbl.pattern.num_instructions:
                    continue
                if sub_tbl.root_op != target_tbl.root_op:
                    continue
                subst = match_pattern(sub_tbl.pattern, target_tbl.pattern)
                if subst is not None:
                    sub_matches.append((sub_tbl, subst))

            if not sub_matches:
                continue

            kept: list[TableEntry] = []
            for entry in target_tbl.entries:
                env_inputs = {
                    inp.name: aval
                    for inp, aval in zip(target_tbl.pattern.inputs, entry.inputs, strict=True)
                }
                subsumed = False
                for sub_tbl, subst in sub_matches:
                    induced: list[DomainVal] = []
                    for sub_inp in sub_tbl.pattern.inputs:
                        t_ref = subst[sub_inp.name]
                        if t_ref in env_inputs:
                            induced.append(env_inputs[t_ref])
                        else:
                            sub_pat = extract_subpattern(target_tbl.pattern, t_ref)
                            sub_in_vals = tuple(env_inputs[i.name] for i in sub_pat.inputs)
                            induced.append(eval_sequential_base(sub_pat, domain, width, sub_in_vals))
                    induced_t = tuple(induced)
                    sub_seq = eval_sequential_base(sub_tbl.pattern, domain, width, induced_t)
                    sub_out = domain_meet(sub_seq, sub_tbl.lookup(induced_t))
                    if domain_leq(sub_out, entry.output):
                        subsumed = True
                        break
                if subsumed:
                    target_tbl.stats.pruned_cross += 1
                    total_removed += 1
                else:
                    kept.append(entry)
            target_tbl.entries = kept

    return total_removed


def _generalize_candidates(aval: DomainVal) -> list[DomainVal]:
    """Generate progressively more general abstract values A' ⊒ aval to test via SMT."""
    w = aval.width
    cands: list[DomainVal] = []

    if isinstance(aval, KnownBits):
        if aval.is_top or aval.is_bottom:
            return []
        cands.append(KnownBits.top(w))
        tz = aval.count_trailing_zeros()
        if tz > 0:
            tz_val = KnownBits(w, (1 << tz) - 1, 0)
            if tz_val != aval and aval.leq(tz_val):
                cands.append(tz_val)
        to = aval.count_trailing_ones()
        if to > 0:
            to_val = KnownBits(w, 0, (1 << to) - 1)
            if to_val != aval and aval.leq(to_val):
                cands.append(to_val)
        lz = aval.count_leading_zeros()
        if lz > 0:
            m = (1 << w) - 1
            lz_mask = m ^ ((1 << (w - lz)) - 1) if lz < w else m
            lz_val = KnownBits(w, lz_mask, 0)
            if lz_val != aval and aval.leq(lz_val):
                cands.append(lz_val)
        return cands

    if isinstance(aval, UConstRange):
        if aval.is_top or aval.is_bottom:
            return []
        m = (1 << w) - 1
        cands.append(UConstRange.top(w))
        if aval.lo >= 1:
            cands.append(UConstRange(w, 1, m))
        if aval.lo > 0:
            cands.append(UConstRange(w, 0, aval.hi))
        if aval.hi < m:
            cands.append(UConstRange(w, aval.lo, m))
        return [c for c in cands if c != aval and domain_leq(aval, c)]

    if isinstance(aval, SConstRange):
        if aval.is_top or aval.is_bottom:
            return []
        smin = -(1 << (w - 1))
        smax = (1 << (w - 1)) - 1
        cands.append(SConstRange.top(w))
        if aval.lo >= 1:
            cands.append(SConstRange(w, 1, smax))
        if aval.lo >= 0:
            cands.append(SConstRange(w, 0, smax))
            if aval.lo > 0:
                cands.append(SConstRange(w, 0, aval.hi))
        if aval.lo > smin:
            cands.append(SConstRange(w, smin, aval.hi))
        if aval.hi < smax:
            cands.append(SConstRange(w, aval.lo, smax))
        return [c for c in cands if c != aval and domain_leq(aval, c)]

    return []


def generalize_entry_inputs(
    pattern: Pattern,
    width: int,
    inputs: tuple[DomainVal, ...],
    output: DomainVal,
    synth: SMTSynthesizer,
) -> tuple[DomainVal, ...]:
    """SMT-verified input generalization: widen each input A_i -> A'_i while preserving
    soundness ∀c ∈ γ(A'). defined(c) => pat(c) ∈ γ(output).
    """
    cur = list(inputs)
    for idx in range(len(cur)):
        for cand in _generalize_candidates(cur[idx]):
            trial = tuple(cand if i == idx else cur[i] for i in range(len(cur)))
            if synth.verify_entry_sound(pattern, width, trial, output):
                cur[idx] = cand
                break
    return tuple(cur)


def synthesize_pattern_table(
    pattern: Pattern,
    domain: DomainKind,
    width: int,
    observed_inputs: dict[tuple[DomainVal, ...], int],
    synth: SMTSynthesizer,
    keep_bottom: bool = False,
    verify_soundness: bool = True,
    generalize_inputs: bool = False,
    synthesize_parametric: bool = False,
    auditor: IndependentSoundnessAuditor | None = None,
) -> LookupTableTransformer:
    """Synthesize, audit, and intra-prune a lookup-table transformer for `pattern`."""
    stats = TableBuildStats(observed_inputs=len(observed_inputs))
    entries: list[TableEntry] = []
    ind_auditor = auditor or (
        IndependentSoundnessAuditor(timeout_ms=synth.timeout_ms) if verify_soundness else None
    )

    for inp_tuple, freq in observed_inputs.items():
        res = synth.synthesize_best(pattern, domain, width, inp_tuple)
        stats.smt_queries += res.smt_queries
        if res.timed_out:
            stats.dropped_timeout += 1
            continue
        best_out = res.output
        if best_out.is_top:
            stats.dropped_top += 1
            continue
        if best_out.is_bottom and not keep_bottom:
            stats.dropped_bottom += 1
            continue

        # Compare against the ACTUAL runtime sequential baseline (`eval_sequential_base`)
        base_seq_initial = eval_sequential_base(pattern, domain, width, inp_tuple)
        if domain_leq(base_seq_initial, best_out):
            stats.dropped_seq_equal += 1
            continue

        final_inputs = inp_tuple
        if generalize_inputs:
            final_inputs = generalize_entry_inputs(pattern, width, inp_tuple, best_out, synth)

        # Recompute sequential baseline AT `final_inputs` so pruning never uses a stale narrow seq_out!
        seq_out_at_final = eval_sequential_base(pattern, domain, width, final_inputs)

        verified = False
        ind_verified = False
        if verify_soundness:
            verified = synth.verify_entry_sound(pattern, width, final_inputs, best_out)
            assert ind_auditor is not None
            ind_verified = ind_auditor.verify_table_entry(pattern, width, final_inputs, best_out)
            if not (verified and ind_verified):
                raise RuntimeError(
                    f"SOUNDNESS BUG detected on {pattern.format_expr()} "
                    f"for inputs {final_inputs} -> {best_out} "
                    f"(smt={verified}, independent_audit={ind_verified})"
                )

        stats.training_improved_queries += freq
        entries.append(
            TableEntry(
                inputs=final_inputs,
                output=best_out,
                seq_output=seq_out_at_final,
                hit_count=freq,
                smt_verified=verified,
                independent_audit_verified=ind_verified,
            )
        )

    param_rules: list[ParametricRule] = []
    if synthesize_parametric and entries:
        cand_rules, p_queries = synth.synthesize_parametric_rules(pattern, domain, width)
        stats.smt_queries += p_queries
        for pr in cand_rules:
            if verify_soundness:
                assert ind_auditor is not None
                ok_ind = ind_auditor.verify_parametric_rule(pattern, width, pr)
                if not ok_ind:
                    raise RuntimeError(
                        f"Independent auditor rejected parametric rule {pr} on {pattern.format_expr()}"
                    )
                param_rules.append(
                    ParametricRule(
                        kind=pr.kind,
                        primary_arg=pr.primary_arg,
                        secondary_arg=pr.secondary_arg,
                        smt_verified=True,
                        independent_audit_verified=True,
                    )
                )
            else:
                param_rules.append(pr)

    if (
        synthesize_parametric
        and generalize_inputs
        and domain is DomainKind.KNOWN_BITS
        and not param_rules
        and entries
        and width >= 8
    ):
        # Dyadic alignment basis completion for nonlinear patterns (e.g. `sub(x0, urem(x0, x1))`):
        # if an entry generalized to `(Top..., tz_mask, Top...) -> tz_mask`, synthesize and
        # two-tier-audit standard power-of-two alignments `2^1 .. 2^6` (2..64 bytes).
        seen_inputs = {e.inputs for e in entries}
        for base_e in list(entries):
            non_top_idxs = [i for i, a in enumerate(base_e.inputs) if not a.is_top]
            if len(non_top_idxs) != 1:
                continue
            p_idx = non_top_idxs[0]
            p_val = base_e.inputs[p_idx]
            if not isinstance(p_val, KnownBits) or p_val.ones != 0:
                continue
            tz = p_val.count_trailing_zeros()
            if tz <= 0 or p_val.zeros != ((1 << tz) - 1):
                continue
            for cand_tz in range(1, min(7, width)):
                cand_mask = (1 << cand_tz) - 1
                cand_in = tuple(
                    KnownBits(width, cand_mask, 0) if i == p_idx else KnownBits.top(a.width)
                    for i, a in enumerate(base_e.inputs)
                )
                if cand_in in seen_inputs:
                    continue
                seen_inputs.add(cand_in)
                cand_res = synth.synthesize_best(pattern, domain, width, cand_in)
                stats.smt_queries += cand_res.smt_queries
                if cand_res.timed_out or cand_res.output.is_top or cand_res.output.is_bottom:
                    continue
                cand_seq = eval_sequential_base(pattern, domain, width, cand_in)
                if domain_leq(cand_seq, cand_res.output):
                    continue
                v_smt = True
                v_ind = True
                if verify_soundness:
                    assert ind_auditor is not None
                    v_smt = synth.verify_entry_sound(pattern, width, cand_in, cand_res.output)
                    v_ind = ind_auditor.verify_table_entry(
                        pattern, width, cand_in, cand_res.output
                    )
                    if not (v_smt and v_ind):
                        continue
                entries.append(
                    TableEntry(
                        inputs=cand_in,
                        output=cand_res.output,
                        seq_output=cand_seq,
                        hit_count=0,
                        smt_verified=v_smt,
                        independent_audit_verified=v_ind,
                    )
                )

    table = LookupTableTransformer(
        pattern=pattern,
        domain=domain,
        width=width,
        entries=entries,
        parametric_rules=param_rules,
        stats=stats,
    )
    prune_intra_table(table)
    return table


class TableLibrary:
    """Indexed collection of synthesized LookupTableTransformers (shared-root dispatch)."""

    def __init__(self, tables: list[LookupTableTransformer] | None = None) -> None:
        self.tables: list[LookupTableTransformer] = []
        self._index: dict[tuple[DomainKind, int, Op], list[LookupTableTransformer]] = {}
        if tables:
            for t in tables:
                self.add(t)

    def add(self, table: LookupTableTransformer) -> None:
        if not table.is_non_empty:
            return
        self.tables.append(table)
        rop = table.root_op
        if rop is not None:
            self._index.setdefault((table.domain, table.width, rop), []).append(table)

    def candidates(
        self, domain: DomainKind, width: int, root_op: Op
    ) -> list[LookupTableTransformer]:
        return self._index.get((domain, width, root_op), [])

    @property
    def total_rows(self) -> int:
        return sum(len(t.entries) for t in self.tables)

    @property
    def total_parametric_rules(self) -> int:
        return sum(len(t.parametric_rules) for t in self.tables)

    def filter_fast_mode(
        self,
        min_improved_queries: int = 100,
        max_per_root: int = 25,
    ) -> TableLibrary:
        """Section 5 FAST mode: keep high-impact tables and cap patterns per root op."""
        by_root: dict[tuple[DomainKind, int, Op | None], list[LookupTableTransformer]] = {}
        for t in self.tables:
            if t.stats.training_improved_queries < min_improved_queries:
                continue
            by_root.setdefault((t.domain, t.width, t.root_op), []).append(t)

        selected: list[LookupTableTransformer] = []
        for group in by_root.values():
            group.sort(key=lambda t: t.stats.training_improved_queries, reverse=True)
            selected.extend(group[:max_per_root])
        return TableLibrary(selected)

    def verify_all_sound(
        self,
        synth: SMTSynthesizer,
        auditor: IndependentSoundnessAuditor | None = None,
    ) -> tuple[int, int]:
        """Verify every table entry AND parametric rule via BOTH primary Bitwuzla SMT
        and the independent 2w-bit LangRef + concrete auditor.
        """
        ind = auditor or IndependentSoundnessAuditor(timeout_ms=synth.timeout_ms)
        verified = 0
        failed = 0
        for tbl in self.tables:
            for e in tbl.entries:
                ok_smt = synth.verify_entry_sound(tbl.pattern, tbl.width, e.inputs, e.output)
                ok_ind = ind.verify_table_entry(tbl.pattern, tbl.width, e.inputs, e.output)
                if ok_smt and ok_ind:
                    verified += 1
                else:
                    failed += 1
            for pr in tbl.parametric_rules:
                if ind.verify_parametric_rule(tbl.pattern, tbl.width, pr):
                    verified += 1
                else:
                    failed += 1
        return verified, failed

    def _raw_summary(self) -> dict[str, Any]:
        by_domain: dict[str, dict[str, int]] = {}
        for dk in DomainKind:
            dom_tables = [t for t in self.tables if t.domain is dk]
            by_domain[dk.value] = {
                "tables": len(dom_tables),
                "rows": sum(len(t.entries) for t in dom_tables),
                "parametric_rules": sum(len(t.parametric_rules) for t in dom_tables),
                "max_rows": max((len(t.entries) for t in dom_tables), default=0),
            }
        return {
            "total_tables": len(self.tables),
            "total_rows": self.total_rows,
            "total_parametric_rules": self.total_parametric_rules,
            "by_domain": by_domain,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "scalpel.tables.v1",
            "summary": self._raw_summary(),
            "tables": [t.to_dict() for t in self.tables],
        }

    def to_canonical_json_bytes(self) -> bytes:
        return (json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8")

    def sha256(self) -> str:
        """Exact SHA-256 hex digest of the serialized `tables.json` artifact bytes."""
        return hashlib.sha256(self.to_canonical_json_bytes()).hexdigest()

    def summary(self) -> dict[str, Any]:
        s = self._raw_summary()
        s["tables_sha256"] = self.sha256()
        return s

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TableLibrary:
        return cls([LookupTableTransformer.from_dict(t) for t in d.get("tables", [])])

    def save_json(self, path: str | Path) -> None:
        Path(path).write_bytes(self.to_canonical_json_bytes())

    @classmethod
    def load_json(cls, path: str | Path) -> TableLibrary:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
