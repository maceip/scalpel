"""Command-line interface for Scalpel (SimplyTheBest for Static Analysis)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from .analyzer import AnalysisReport, StaticAnalyzer
from .audit import IndependentSoundnessAuditor
from .codegen import export_c_header, export_rust_module, export_sarif
from .completeness import verify_completeness_table_detailed
from .diagnostics import export_html_report, format_finding_rustc, format_report_rustc
from .domains import DomainKind
from .llvm_parser import IRModule, load_ir_file
from .pages import generate_github_pages
from .pipeline import PipelineConfig, PipelineResult, run_pipeline
from .smt import SMTSynthesizer
from .tables import TableLibrary


def _collect_inputs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.glob("*.c")))
            files.extend(sorted(p.glob("*.ll")))
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {raw}")
    if not files:
        raise ValueError("No .c or .ll files found in specified paths")
    return files


def _load_modules(paths: list[str]) -> list[IRModule]:
    return [load_ir_file(p) for p in _collect_inputs(paths)]


def _parse_domains(spec: str) -> tuple[DomainKind, ...]:
    out: list[DomainKind] = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        out.append(DomainKind(tok))
    if not out:
        raise ValueError("At least one domain must be specified (kb, ucr, scr)")
    return tuple(out)


def _print_pipeline_summary(res: PipelineResult, *, max_diag: int = 8) -> None:
    b = res.baseline
    d = res.deployed
    f = res.funnel
    use_color = sys.stdout.isatty()

    print("=" * 80)
    print("  SCALPEL — Profile-Guided Abstract Transformer Synthesis for Static Analysis")
    print("  (SimplyTheBest, POPL 2027 · Bitwuzla SMT · 2w-Bit Independent Auditor)")
    print("=" * 80)
    print()
    print("1. Sparsity Funnel (POPL 2027 Fig. 4)")
    print(
        f"   {'Domain':<14} {'Raw Pats':>10} {'Reduced':>10} {'Obs Inputs':>12} "
        f"{'Tables':>8} {'Rows':>8} {'Param':>7}"
    )
    print("   " + "-" * 74)
    for dk in DomainKind:
        k = dk.value
        if k not in f.raw_patterns:
            continue
        print(
            f"   {dk.display_name:<14} "
            f"{f.raw_patterns.get(k, 0):>10} "
            f"{f.reduced_patterns.get(k, 0):>10} "
            f"{f.observed_inputs.get(k, 0):>12} "
            f"{f.retained_tables.get(k, 0):>8} "
            f"{f.retained_rows.get(k, 0):>8} "
            f"{f.retained_parametric_rules.get(k, 0):>7}"
        )
    print(
        f"   Pruning: intra-table={f.pruned_intra}, cross-pattern={f.pruned_cross} | "
        f"SMT queries={f.smt_queries} ({f.synthesis_ms:.1f} ms)"
    )
    print(
        f"   Two-Tier Soundness Audit (Bitwuzla + 2w-Bit LangRef): "
        f"{f.verified_entries} verified, {f.failed_verifications} failed"
    )
    print()

    print("2. Static Analysis Impact (Before vs. After Specialization)")
    print(f"   Total safety checks : {b.total_checks}")
    print(f"   Baseline            : {len(b.safe_checks)} safe, {len(b.alarms)} alarms")
    print(f"   With SimplyTheBest  : {len(d.safe_checks)} safe, {len(d.alarms)} alarms")
    fp_pct = (100.0 * len(res.eliminated_alarms) / len(b.alarms)) if b.alarms else 0.0
    print(
        f"   False positives cut : {len(res.eliminated_alarms)} ({fp_pct:.1f}% of baseline alarms)"
    )
    print()

    print("3. Domain Precision Gains")
    print(f"   {'Domain':<14} {'Queries':>10} {'Improved':>10} {'Bits Added':>12}")
    print("   " + "-" * 50)
    for dk in DomainKind:
        k = dk.value
        print(
            f"   {dk.display_name:<14} "
            f"{d.metrics.total_queries.get(k, 0):>10} "
            f"{d.metrics.improved_queries.get(k, 0):>10} "
            f"{d.metrics.bits_added.get(k, 0.0):>12.2f}"
        )
    print()

    if res.eliminated_alarms:
        print(
            f"4. Discharged False Positives — Source & Proof-Witness Diagnostics "
            f"({len(res.eliminated_alarms)} total)"
        )
        print()
        # Show diverse representative proof witnesses across files before truncating
        seen_files: set[str] = set()
        diverse_first: list[int] = []
        rest_indices: list[int] = []
        for idx, item in enumerate(res.eliminated_alarms):
            if item.source_file not in seen_files:
                seen_files.add(item.source_file)
                diverse_first.append(idx)
            else:
                rest_indices.append(idx)
        ordered = [res.eliminated_alarms[i] for i in (diverse_first + rest_indices)]
        shown = ordered[:max_diag]
        for item in shown:
            for line in format_finding_rustc(item, color=use_color).splitlines():
                print(f"   {line}")
            print()
        if len(ordered) > max_diag:
            print(
                f"   ... and {len(ordered) - max_diag} more discharged false positives "
                f"(see report.html / --explain for all {len(ordered)})"
            )
            print()

    if res.library.tables:
        print(
            f"5. Top Synthesized Lookup-Table Transformers "
            f"({len(res.library.tables)} tables, {res.library.total_rows} rows, "
            f"{res.library.total_parametric_rules} parametric rules)"
        )
        top_tables = sorted(
            res.library.tables,
            key=lambda t: (t.stats.training_improved_queries, len(t.entries)),
            reverse=True,
        )
        for tbl in top_tables[:10]:
            if tbl.entries:
                sample = tbl.entries[0]
                in_s = ", ".join(str(x) for x in sample.inputs)
                print(
                    f"   [{tbl.domain.value} i{tbl.width}] {tbl.key} "
                    f"({len(tbl.entries)} row{'s' if len(tbl.entries) != 1 else ''}, "
                    f"{len(tbl.parametric_rules)} param) "
                    f"e.g. ({in_s}) -> {sample.output} (seq was {sample.seq_output})"
                )
        print()


def cmd_pipeline(args: argparse.Namespace) -> int:
    train_mods = _load_modules(args.inputs)
    eval_mods = _load_modules(args.eval) if args.eval else None
    cfg = PipelineConfig(
        domains=_parse_domains(args.domains),
        mode=args.mode,
        max_depth=args.max_depth,
        max_patterns_per_domain=args.max_patterns,
        smt_timeout_ms=args.timeout_ms,
        verify_soundness=not args.no_verify,
        alarm_only_mining=args.alarm_only,
    )
    res = run_pipeline(train_mods, eval_modules=eval_mods, config=cfg)
    _print_pipeline_summary(res)

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        res.library.save_json(out_dir / "tables.json")
        (out_dir / "scalpel_tables.h").write_text(
            export_c_header(res.library), encoding="utf-8"
        )
        (out_dir / "scalpel_tables.rs").write_text(
            export_rust_module(res.library), encoding="utf-8"
        )
        (out_dir / "results.sarif").write_text(
            json.dumps(export_sarif(res.deployed), indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "report.json").write_text(
            json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "report.html").write_text(export_html_report(res), encoding="utf-8")
        print(
            f"Artifacts written to {out_dir}/ "
            f"(tables.json, scalpel_tables.h, scalpel_tables.rs, results.sarif, "
            f"report.json, report.html)"
        )

    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    mods = _load_modules(args.inputs)
    lib = TableLibrary.load_json(args.tables) if args.tables else None
    assumptions: dict[str, dict[str, dict[str, int]]] | None = None
    if args.assumptions:
        raw_assump = json.loads(Path(args.assumptions).read_text(encoding="utf-8"))
        if isinstance(raw_assump, dict):
            assumptions = raw_assump
    collect_traces = bool(args.html or args.explain or args.traces)
    analyzer = StaticAnalyzer(
        library=lib,
        max_depth=args.max_depth,
        assumptions=assumptions,
        collect_traces=collect_traces,
    )
    report = analyzer.analyze_modules(mods)

    # If tables were supplied and `--explain` is active, compare against baseline for diff notes
    if lib is not None and args.explain:
        from dataclasses import replace

        base_rep = StaticAnalyzer(
            library=None, max_depth=args.max_depth, assumptions=assumptions
        ).analyze_modules(mods)
        base_by_key = {
            (f.source_file, f.function, f.line_no, f.rule_id, f.expression): f
            for f in base_rep.findings
        }
        enriched = []
        for df in report.findings:
            bf = base_by_key.get(
                (df.source_file, df.function, df.line_no, df.rule_id, df.expression)
            )
            if bf is not None and bf.status == "alarm" and df.status == "safe":
                df = replace(
                    df,
                    baseline_abstract_value=bf.abstract_value,
                    baseline_message=bf.message,
                )
            enriched.append(df)
        report = AnalysisReport(findings=enriched, metrics=report.metrics)

    print(
        f"Analyzed {len(mods)} module(s): {report.total_checks} checks "
        f"({len(report.safe_checks)} safe, {len(report.alarms)} alarms) "
        f"in {report.metrics.elapsed_ms:.2f} ms"
    )
    rendered = format_report_rustc(
        report, include_safe=args.explain, color=sys.stdout.isatty()
    )
    if rendered:
        print()
        print(rendered)

    if args.sarif:
        Path(args.sarif).write_text(
            json.dumps(export_sarif(report, include_proven=args.explain), indent=2) + "\n",
            encoding="utf-8",
        )
    if args.json:
        Path(args.json).write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
    if args.html:
        Path(args.html).write_text(export_html_report(report), encoding="utf-8")

    return 1 if (args.fail_on_alarm and report.alarms) else 0


def cmd_verify_completeness(args: argparse.Namespace) -> int:
    summary = verify_completeness_table_detailed(width=args.width)
    print(
        f"Exhaustively verifying {summary.entries_checked} completeness entries "
        f"at bitwidth {args.width}..."
    )
    payload: dict[str, Any] = {
        "schema": "scalpel.completeness.v1",
        "width": summary.width,
        "entries_checked": summary.entries_checked,
        "total_concrete_evaluations": summary.total_concrete_evaluations,
        "exhaustive_enumerated": summary.exhaustive_enumerated,
        "errors": list(summary.errors),
        "verified": len(summary.errors) == 0,
    }
    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if summary.errors:
        for e in summary.errors:
            print(f"  ERROR: {e}", file=sys.stderr)
        return 1
    print(
        f"PASS: all {summary.entries_checked} entries exhaustively verified at width {args.width} "
        f"({summary.total_concrete_evaluations:,} concrete evaluations)."
    )
    return 0


def cmd_audit_tables(args: argparse.Namespace) -> int:
    """Re-verify every row and parametric rule in a `tables.json` file live via Bitwuzla SMT
    and the independent 2w-bit LangRef + concrete auditor.
    """
    tpath = Path(args.tables)
    raw_bytes = tpath.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    lib = TableLibrary.from_dict(json.loads(raw_bytes.decode("utf-8")))

    synth = SMTSynthesizer(timeout_ms=args.timeout_ms)
    auditor = IndependentSoundnessAuditor(timeout_ms=args.timeout_ms)
    verified, failed = lib.verify_all_sound(synth, auditor=auditor)

    expected_total = lib.total_rows + lib.total_parametric_rules
    ok = failed == 0 and verified == expected_total and expected_total > 0
    payload: dict[str, Any] = {
        "schema": "scalpel.live-smt-audit.v1",
        "tables_sha256": file_sha256,
        "total_tables": len(lib.tables),
        "total_rows": lib.total_rows,
        "total_parametric_rules": lib.total_parametric_rules,
        "verified_items": verified,
        "failed_items": failed,
        "all_sound": ok,
    }
    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(payload))
    return 0 if ok else 1


def cmd_export(args: argparse.Namespace) -> int:
    lib = TableLibrary.load_json(args.tables)
    if args.format == "c":
        content = export_c_header(lib)
    elif args.format == "rust":
        content = export_rust_module(lib)
    else:
        content = lib.to_canonical_json_bytes().decode("utf-8")
    Path(args.out).write_text(content, encoding="utf-8")
    print(f"Exported {len(lib.tables)} tables ({lib.total_rows} rows) to {args.out} ({args.format})")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    candidates = [
        Path.cwd() / "benchmarks",
        Path(__file__).resolve().parents[2] / "benchmarks",
    ]
    bench_dir = next((p for p in candidates if p.is_dir()), None)
    if bench_dir is None:
        print("Error: benchmarks/ directory not found.", file=sys.stderr)
        return 1

    safe_files = [str(p) for p in sorted(bench_dir.glob("*.c")) if p.name != "true_bugs.c"]
    bug_file = bench_dir / "true_bugs.c"

    train_mods = _load_modules(safe_files)
    res = run_pipeline(train_mods, config=PipelineConfig(mode=args.mode))
    _print_pipeline_summary(res)

    bug_payload: dict[str, Any] | None = None
    dep_bugs: AnalysisReport | None = None
    if bug_file.exists():
        bug_mods = [load_ir_file(bug_file)]
        base_bugs = StaticAnalyzer(library=None).analyze_modules(bug_mods)
        dep_bugs = StaticAnalyzer(
            library=res.library, collect_traces=bool(args.out)
        ).analyze_modules(bug_mods)

        base_keys = [f.alarm_key() for f in base_bugs.alarms]
        dep_keys = [f.alarm_key() for f in dep_bugs.alarms]
        base_key_set = set(base_keys)
        dep_key_set = set(dep_keys)
        missed_keys = sorted(base_key_set - dep_key_set)
        zero_fn = len(base_keys) > 0 and len(missed_keys) == 0

        bug_payload = {
            "schema": "scalpel.bug_suite.v1",
            "suite": str(bug_file.name),
            "tables_sha256": res.library.sha256(),
            "library_tables": len(res.library.tables),
            "library_rows": res.library.total_rows,
            "library_parametric_rules": res.library.total_parametric_rules,
            "total_checks": base_bugs.total_checks,
            "baseline_alarms": len(base_bugs.alarms),
            "deployed_alarms": len(dep_bugs.alarms),
            "baseline_alarm_keys": base_keys,
            "deployed_alarm_keys": dep_keys,
            "missed_alarm_keys": missed_keys,
            "zero_false_negatives": zero_fn,
            "alarms": [f.to_dict() for f in dep_bugs.alarms],
        }
        print("6. Soundness Verification on True-Bug Suite (benchmarks/true_bugs.c)")
        print(f"   Baseline alarms caught : {len(base_bugs.alarms)} / {base_bugs.total_checks}")
        print(f"   Deployed alarms caught : {len(dep_bugs.alarms)} / {dep_bugs.total_checks}")
        if zero_fn:
            print(
                "   PASS: 0 false negatives (100% alarm-set inclusion preserved on real bugs!)"
            )
            print()
            use_color = sys.stdout.isatty()
            for bf in dep_bugs.alarms[:2]:
                for line in format_finding_rustc(bf, color=use_color).splitlines():
                    print(f"   {line}")
                print()
        else:
            print(
                f"   FAIL: Missed baseline bug alarm(s): {missed_keys}",
                file=sys.stderr,
            )
            return 1

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        res.library.save_json(out_dir / "tables.json")
        (out_dir / "scalpel_tables.h").write_text(
            export_c_header(res.library), encoding="utf-8"
        )
        (out_dir / "scalpel_tables.rs").write_text(
            export_rust_module(res.library), encoding="utf-8"
        )
        (out_dir / "results.sarif").write_text(
            json.dumps(export_sarif(res.deployed, include_proven=True), indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "report.json").write_text(
            json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "report.html").write_text(
            export_html_report(res, bug_report=dep_bugs), encoding="utf-8"
        )
        if bug_payload is not None:
            (out_dir / "bug_suite.json").write_text(
                json.dumps(bug_payload, indent=2) + "\n", encoding="utf-8"
            )
        print(f"Exported demo artifacts (including report.html) to {out_dir}/")

    return 0


def cmd_pages(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    index_path = generate_github_pages(out_dir)
    print(f"Generated GitHub Pages showcase at {index_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="scalpel",
        description=(
            "Profile-guided abstract transformer synthesis for static analysis "
            "(SimplyTheBest, POPL 2027)"
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pipe = sub.add_parser(
        "pipeline",
        help="Run full Mine -> Reduce -> Profile -> Synthesize -> Deploy pipeline",
    )
    p_pipe.add_argument("inputs", nargs="+", help="Training .c / .ll files or directories")
    p_pipe.add_argument(
        "--eval", nargs="+", help="Optional held-out evaluation files/dirs (cross-validation)"
    )
    p_pipe.add_argument("--mode", choices=("max", "fast"), default="max")
    p_pipe.add_argument(
        "--domains", default="kb,ucr,scr", help="Comma-separated domains: kb,ucr,scr"
    )
    p_pipe.add_argument("--max-depth", type=int, default=6)
    p_pipe.add_argument("--max-patterns", type=int, default=200)
    p_pipe.add_argument("--timeout-ms", type=int, default=2000)
    p_pipe.add_argument(
        "--alarm-only",
        action="store_true",
        help="Only mine patterns seen at unresolved alarm sites",
    )
    p_pipe.add_argument(
        "--no-verify", action="store_true", help="Skip independent SMT soundness audit"
    )
    p_pipe.add_argument(
        "--out", help="Output directory for tables.json, C/Rust headers, SARIF, JSON, and HTML"
    )
    p_pipe.set_defaults(func=cmd_pipeline)

    p_an = sub.add_parser(
        "analyze", help="Analyze .c / .ll files with optional synthesized tables"
    )
    p_an.add_argument("inputs", nargs="+", help="Input .c / .ll files or directories")
    p_an.add_argument("--tables", help="Path to synthesized tables.json")
    p_an.add_argument(
        "--assumptions",
        help="Path to scalpel_assumptions.json precondition assumptions",
    )
    p_an.add_argument("--max-depth", type=int, default=6)
    p_an.add_argument(
        "--explain",
        action="store_true",
        help="Render rustc-style C source snippets and SMT proof witnesses for proven-safe checks",
    )
    p_an.add_argument(
        "--traces",
        action="store_true",
        help="Collect SSA DAG precision traces and Bitwuzla counterexamples in JSON/HTML",
    )
    p_an.add_argument("--sarif", help="Write SARIF 2.1.0 report to file")
    p_an.add_argument("--json", help="Write JSON report to file")
    p_an.add_argument("--html", help="Write self-contained interactive HTML report to file")
    p_an.add_argument(
        "--fail-on-alarm",
        action="store_true",
        help="Exit with code 1 if any alarms remain",
    )
    p_an.set_defaults(func=cmd_analyze)

    p_vc = sub.add_parser(
        "verify-completeness",
        help="Exhaustively verify forward/backward completeness table",
    )
    p_vc.add_argument(
        "--width", type=int, default=3, help="Bitwidth for exhaustive check (default: 3)"
    )
    p_vc.add_argument("--json", help="Optional path to write JSON completeness evidence")
    p_vc.set_defaults(func=cmd_verify_completeness)

    p_aud = sub.add_parser(
        "audit-tables",
        help="Re-verify every row and parametric rule in tables.json live via Bitwuzla + 2w-bit auditor",
    )
    p_aud.add_argument("--tables", required=True, help="Path to tables.json")
    p_aud.add_argument("--timeout-ms", type=int, default=2000)
    p_aud.add_argument("--json", help="Optional path to write JSON audit evidence")
    p_aud.set_defaults(func=cmd_audit_tables)

    p_ex = sub.add_parser(
        "export", help="Export tables.json to C99 header or Rust #![no_std] module"
    )
    p_ex.add_argument("--tables", required=True, help="Path to tables.json")
    p_ex.add_argument("--format", choices=("c", "rust", "json"), required=True)
    p_ex.add_argument("--out", required=True, help="Output file path")
    p_ex.set_defaults(func=cmd_export)

    p_demo = sub.add_parser(
        "demo", help="Run end-to-end showcase on bundled C safety benchmarks"
    )
    p_demo.add_argument("--mode", choices=("max", "fast"), default="max")
    p_demo.add_argument("--out", help="Optional output directory for artifacts")
    p_demo.set_defaults(func=cmd_demo)

    p_pg = sub.add_parser(
        "pages",
        help="Generate GitHub Pages 5-technique visualization showcase from real rigged C demos",
    )
    p_pg.add_argument("--out", default="docs", help="Output directory (default: docs)")
    p_pg.set_defaults(func=cmd_pages)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    res_code: int = args.func(args)
    return res_code


if __name__ == "__main__":
    raise SystemExit(main())
