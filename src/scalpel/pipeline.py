"""End-to-end SimplyTheBest pipeline for static analysis (POPL 2027, Figures 1 & 4).

Orchestrates:
  0. Baseline static analysis
  1. Pattern mining (Section 4.1)
  2. Completeness-driven pattern reduction & canonicalization with alarm provenance (Section 4.2)
  3. Abstract input profiling (Section 4.3)
  4. Bitwuzla SMT synthesis + universal parametric rules + two-tier independent audit
  5. Deployment & before/after false-positive / precision evaluation
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import time
from typing import Any

from .analyzer import AnalysisReport, InputProfiler, PatternMiner, SafetyFinding, StaticAnalyzer
from .audit import IndependentSoundnessAuditor
from .completeness import reduce_and_canonicalize_patterns
from .domains import DomainKind
from .ir import Pattern
from .llvm_parser import IRModule
from .smt import SMTSynthesizer
from .tables import (
    LookupTableTransformer,
    TableLibrary,
    prune_cross_pattern,
    synthesize_pattern_table,
)


@dataclass
class PipelineConfig:
    domains: tuple[DomainKind, ...] = (
        DomainKind.KNOWN_BITS,
        DomainKind.UCONST_RANGE,
        DomainKind.SCONST_RANGE,
    )
    mode: str = "max"  # "max" or "fast"
    max_depth: int = 6
    max_patterns_per_domain: int = 200
    fast_min_improved_queries: int = 2
    fast_max_per_root: int = 25
    smt_timeout_ms: int = 2000
    verify_soundness: bool = True
    generalize_inputs: bool = True
    synthesize_parametric: bool = True
    keep_bottom: bool = False
    alarm_only_mining: bool = False


@dataclass
class FunnelStats:
    raw_patterns: dict[str, int] = field(default_factory=dict)
    reduced_patterns: dict[str, int] = field(default_factory=dict)
    observed_inputs: dict[str, int] = field(default_factory=dict)
    retained_tables: dict[str, int] = field(default_factory=dict)
    retained_rows: dict[str, int] = field(default_factory=dict)
    retained_parametric_rules: dict[str, int] = field(default_factory=dict)
    pruned_intra: int = 0
    pruned_cross: int = 0
    smt_queries: int = 0
    verified_entries: int = 0
    failed_verifications: int = 0
    independent_auditor_used: bool = False
    synthesis_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_patterns": self.raw_patterns,
            "reduced_patterns": self.reduced_patterns,
            "observed_inputs": self.observed_inputs,
            "retained_tables": self.retained_tables,
            "retained_rows": self.retained_rows,
            "retained_parametric_rules": self.retained_parametric_rules,
            "pruned_intra": self.pruned_intra,
            "pruned_cross": self.pruned_cross,
            "smt_queries": self.smt_queries,
            "verified_entries": self.verified_entries,
            "failed_verifications": self.failed_verifications,
            "independent_auditor_used": self.independent_auditor_used,
            "synthesis_ms": round(self.synthesis_ms, 2),
        }


@dataclass
class PipelineResult:
    baseline: AnalysisReport
    deployed: AnalysisReport
    library: TableLibrary
    funnel: FunnelStats
    eliminated_alarms: list[SafetyFinding]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "scalpel.report.v1",
            "baseline": {
                "total_checks": self.baseline.total_checks,
                "safe": len(self.baseline.safe_checks),
                "alarms": len(self.baseline.alarms),
                "unreachable": len(self.baseline.unreachable_checks),
                "metrics": self.baseline.metrics.to_dict(),
            },
            "deployed": {
                "total_checks": self.deployed.total_checks,
                "safe": len(self.deployed.safe_checks),
                "alarms": len(self.deployed.alarms),
                "unreachable": len(self.deployed.unreachable_checks),
                "metrics": self.deployed.metrics.to_dict(),
            },
            "eliminated_false_positives": len(self.eliminated_alarms),
            "eliminated_details": [f.to_dict() for f in self.eliminated_alarms],
            "funnel": self.funnel.to_dict(),
            "library_summary": self.library.summary(),
        }


def run_pipeline(
    train_modules: list[IRModule],
    eval_modules: list[IRModule] | None = None,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Execute the full SimplyTheBest profile-guided static analysis pipeline."""
    cfg = config or PipelineConfig()
    target_eval = eval_modules if eval_modules is not None else train_modules
    funnel = FunnelStats()

    # 0. Baseline evaluation
    baseline_analyzer = StaticAnalyzer(library=None, max_depth=cfg.max_depth)
    baseline_report = baseline_analyzer.analyze_modules(target_eval)

    # 1. Pass 1: Mine recurring SSA patterns across training corpus
    miner = PatternMiner()
    mining_analyzer = StaticAnalyzer(library=None, miner=miner, max_depth=cfg.max_depth)
    mining_analyzer.analyze_modules(train_modules)

    # 2. Completeness-based pattern reduction & canonicalization (preserving alarm provenance!)
    selected_patterns: dict[tuple[DomainKind, int], list[Pattern]] = {}
    for dk in cfg.domains:
        raw_total = 0
        red_total = 0
        scored: list[tuple[int, int, int, Pattern]] = []

        for width, raw_map in miner.patterns[dk].items():
            raw_total += len(raw_map)
            alarm_keys = miner.alarm_patterns[dk].get(width, set())
            source_map = (
                {k: v for k, v in raw_map.items() if k in alarm_keys}
                if cfg.alarm_only_mining
                else raw_map
            )
            reduced, reduced_alarm_keys = reduce_and_canonicalize_patterns(
                source_map, dk, alarm_raw_keys=alarm_keys
            )
            red_total += len(reduced)
            for key, (pat, cnt) in reduced.items():
                at_alarm = 1 if key in reduced_alarm_keys else 0
                scored.append((at_alarm, cnt, width, pat))

        funnel.raw_patterns[dk.value] = raw_total
        funnel.reduced_patterns[dk.value] = red_total

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, width, pat in scored[: cfg.max_patterns_per_domain]:
            selected_patterns.setdefault((dk, width), []).append(pat)

    # 3. Pass 2: Profile observed abstract inputs S_pat
    profiler = InputProfiler(selected_patterns)
    prof_analyzer = StaticAnalyzer(library=None, profiler=profiler, max_depth=cfg.max_depth)
    prof_analyzer.analyze_modules(train_modules)

    # 4. SMT synthesis + parametric rules + intra/cross subsumption pruning + independent audit
    t_synth0 = time.perf_counter()
    synth = SMTSynthesizer(timeout_ms=cfg.smt_timeout_ms)
    auditor = IndependentSoundnessAuditor(timeout_ms=cfg.smt_timeout_ms)
    synthesized_tables: list[LookupTableTransformer] = []
    obs_by_domain: dict[str, int] = {dk.value: 0 for dk in cfg.domains}

    for (dk, width, key), obs_map in profiler.observed.items():
        if not obs_map:
            continue
        obs_by_domain[dk.value] = obs_by_domain.get(dk.value, 0) + len(obs_map)
        pat = profiler.pattern_by_key[(dk, width, key)]
        tbl = synthesize_pattern_table(
            pattern=pat,
            domain=dk,
            width=width,
            observed_inputs=obs_map,
            synth=synth,
            keep_bottom=cfg.keep_bottom,
            verify_soundness=cfg.verify_soundness,
            generalize_inputs=cfg.generalize_inputs,
            synthesize_parametric=cfg.synthesize_parametric,
            auditor=auditor if cfg.verify_soundness else None,
        )
        funnel.smt_queries += tbl.stats.smt_queries
        funnel.pruned_intra += tbl.stats.pruned_intra
        if tbl.is_non_empty:
            synthesized_tables.append(tbl)

    funnel.observed_inputs = obs_by_domain
    funnel.pruned_cross = prune_cross_pattern(synthesized_tables, synth)

    library = TableLibrary(synthesized_tables)
    if cfg.mode.lower() == "fast":
        library = library.filter_fast_mode(
            min_improved_queries=cfg.fast_min_improved_queries,
            max_per_root=cfg.fast_max_per_root,
        )

    for dk in cfg.domains:
        dom_tbls = [t for t in library.tables if t.domain is dk]
        funnel.retained_tables[dk.value] = len(dom_tbls)
        funnel.retained_rows[dk.value] = sum(len(t.entries) for t in dom_tbls)
        funnel.retained_parametric_rules[dk.value] = sum(
            len(t.parametric_rules) for t in dom_tbls
        )

    if cfg.verify_soundness:
        v_ok, v_fail = library.verify_all_sound(synth, auditor=auditor)
        funnel.verified_entries = v_ok
        funnel.failed_verifications = v_fail
        funnel.independent_auditor_used = True

    funnel.synthesis_ms = (time.perf_counter() - t_synth0) * 1000.0

    # 5. Pass 3: Deploy synthesized lookup-table transformers and evaluate
    deployed_analyzer = StaticAnalyzer(library=library, max_depth=cfg.max_depth)
    deployed_report = deployed_analyzer.analyze_modules(target_eval)

    baseline_by_key = {
        (f.source_file, f.function, f.line_no, f.rule_id, f.expression): f
        for f in baseline_report.findings
    }
    enriched_deployed: list[SafetyFinding] = []
    eliminated: list[SafetyFinding] = []
    for df in deployed_report.findings:
        site_key = (df.source_file, df.function, df.line_no, df.rule_id, df.expression)
        bf = baseline_by_key.get(site_key)
        if bf is not None:
            df = replace(
                df,
                baseline_abstract_value=bf.abstract_value,
                baseline_message=bf.message,
            )
            if bf.status == "alarm" and df.status == "safe":
                eliminated.append(df)
        enriched_deployed.append(df)
    deployed_report.findings = enriched_deployed

    return PipelineResult(
        baseline=baseline_report,
        deployed=deployed_report,
        library=library,
        funnel=funnel,
        eliminated_alarms=eliminated,
    )
