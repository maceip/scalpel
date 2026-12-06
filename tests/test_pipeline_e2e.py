"""End-to-end pipeline, soundness regressions, 5-fold CV, and live C99/Rust `#![no_std]` tests."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess

from scalpel.analyzer import StaticAnalyzer
from scalpel.cli import main as cli_main
from scalpel.codegen import export_c_header, export_rust_module, export_sarif
from scalpel.diagnostics import export_html_report, format_finding_rustc
from scalpel.llvm_parser import compile_c_to_ir, load_ir_file, parse_llvm_ir
from scalpel.pages import generate_github_pages
from scalpel.pipeline import PipelineConfig, run_pipeline
from scalpel.tables import TableLibrary

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"


def test_e2e_pipeline_eliminates_all_safe_false_positives_and_executes_c_and_rust(
    tmp_path: Path,
) -> None:
    safe_files = [p for p in sorted(BENCH_DIR.glob("*.c")) if p.name != "true_bugs.c"]
    safe_mods = [load_ir_file(p) for p in safe_files]
    bug_mods = [load_ir_file(BENCH_DIR / "true_bugs.c")]

    res = run_pipeline(safe_mods, config=PipelineConfig(mode="max", verify_soundness=True))

    assert res.funnel.independent_auditor_used is True
    assert res.funnel.verified_entries > 0
    assert res.funnel.failed_verifications == 0

    assert len(res.baseline.alarms) >= 25
    assert len(res.deployed.alarms) == 0
    assert len(res.eliminated_alarms) == len(res.baseline.alarms)

    # Alarm-set inclusion on true_bugs.c (not mere count equality!)
    base_bugs = StaticAnalyzer(library=None).analyze_modules(bug_mods)
    dep_bugs = StaticAnalyzer(library=res.library).analyze_modules(bug_mods)
    base_keys = {f.alarm_key() for f in base_bugs.alarms}
    dep_keys = {f.alarm_key() for f in dep_bugs.alarms}
    assert len(base_keys) == 6
    assert base_keys.issubset(dep_keys)

    # Table JSON round-trip & deterministic SHA-256 verification
    tables_path = tmp_path / "tables.json"
    res.library.save_json(tables_path)
    assert len(res.library.sha256()) == 64
    reloaded = TableLibrary.load_json(tables_path)
    assert reloaded.sha256() == res.library.sha256()
    dep_reloaded = StaticAnalyzer(library=reloaded).analyze_modules(safe_mods)
    assert len(dep_reloaded.alarms) == 0

    sarif = export_sarif(dep_bugs)
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) == 6

    # Compile AND EXECUTE exported C99 header (testing lookup + bottom lattice laws!)
    c_src = export_c_header(res.library)
    c_hdr = tmp_path / "scalpel_tables.h"
    c_hdr.write_text(c_src, encoding="utf-8")
    m_fn = re.search(r"static inline scalpel_kb_t (pat_\d+_kb_w32_sub_x0_urem_x0_x1_lookup)\(", c_src)
    assert m_fn is not None, "Expected generated C lookup for sub(x0, urem(x0, x1))"
    c_lookup_fn = m_fn.group(1)

    c_driver = tmp_path / "driver.c"
    c_driver.write_text(
        f"""
#include <assert.h>
#include "scalpel_tables.h"
int main(void) {{
    scalpel_ucr_t ucr_bot = {{ 1ULL, 0ULL, true }};
    scalpel_ucr_t ucr_rng = {{ 10ULL, 20ULL, false }};
    assert(scalpel_ucr_leq(ucr_bot, ucr_rng));
    assert(!scalpel_ucr_leq(ucr_rng, ucr_bot));

    scalpel_kb_t kb_noncanon_bot = {{ 1ULL, 1ULL }};
    scalpel_kb_t kb_even = {{ 2ULL, 0ULL }};
    assert(scalpel_kb_leq(kb_noncanon_bot, kb_even));

    scalpel_kb_t top = {{ 0ULL, 0ULL }};
    scalpel_kb_t mult8 = {{ 7ULL, 0ULL }};
    scalpel_kb_t out = {c_lookup_fn}(top, mult8);
    assert((out.zeros & 7ULL) == 7ULL);
    return 0;
}}
""",
        encoding="utf-8",
    )
    if shutil.which("clang"):
        proc = subprocess.run(
            [
                "clang",
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                str(c_driver),
                "-o",
                str(tmp_path / "driver"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"C99 header compile failed:\n{proc.stderr}"
        run_c = subprocess.run([str(tmp_path / "driver")], capture_output=True, text=True, check=False)
        assert run_c.returncode == 0, f"C99 runtime assertion failed:\n{run_c.stderr}"

    # Compile genuine `#![no_std]` Rust module with `-D warnings` AND execute live lookup assertions!
    rs_src = export_rust_module(res.library)
    assert "#![no_std]" in rs_src
    assert "clippy::all" not in rs_src
    rs_mod = tmp_path / "scalpel_tables.rs"
    rs_mod.write_text(rs_src, encoding="utf-8")
    if shutil.which("rustc"):
        rlib_path = tmp_path / "libscalpel_tables.rlib"
        proc_rs = subprocess.run(
            [
                "rustc",
                "--edition",
                "2021",
                "-D",
                "warnings",
                "--crate-type",
                "lib",
                str(rs_mod),
                "-o",
                str(rlib_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_rs.returncode == 0, f"Rust #![no_std] compile failed:\n{proc_rs.stderr}"

        rs_driver = tmp_path / "rs_driver.rs"
        rs_driver.write_text(
            f"""
extern crate scalpel_tables;
use scalpel_tables::{{KnownBits, UConstRange, {c_lookup_fn}}};
fn main() {{
    assert!(UConstRange::BOTTOM.leq(UConstRange {{ lo: 10, hi: 20, is_bottom: false }}));
    let noncanon_bot = KnownBits {{ zeros: 1, ones: 1 }};
    assert!(noncanon_bot.leq(KnownBits {{ zeros: 2, ones: 0 }}));
    let out = {c_lookup_fn}(KnownBits::TOP, KnownBits {{ zeros: 7, ones: 0 }});
    assert_eq!(out.zeros & 7, 7);
}}
""",
            encoding="utf-8",
        )
        proc_bin = subprocess.run(
            [
                "rustc",
                "--edition",
                "2021",
                str(rs_driver),
                "--extern",
                f"scalpel_tables={rlib_path}",
                "-o",
                str(tmp_path / "rs_driver"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bin.returncode == 0, f"Rust driver compile failed:\n{proc_bin.stderr}"
        run_rs = subprocess.run(
            [str(tmp_path / "rs_driver")], capture_output=True, text=True, check=False
        )
        assert run_rs.returncode == 0, f"Rust runtime assertion failed:\n{run_rs.stderr}"


def test_full_5_fold_leave_one_file_out_cross_validation() -> None:
    """POPL 2027 Section 6.4: evaluate ALL 5 leave-one-file-out holdout folds (not 1 fold)."""
    safe_files = [p for p in sorted(BENCH_DIR.glob("*.c")) if p.name != "true_bugs.c"]
    assert len(safe_files) == 5

    total_baseline_alarms = 0
    total_eliminated = 0
    for holdout in safe_files:
        train_mods = [load_ir_file(p) for p in safe_files if p != holdout]
        eval_mods = [load_ir_file(holdout)]
        res = run_pipeline(train_mods, eval_modules=eval_mods, config=PipelineConfig(mode="max"))
        total_baseline_alarms += len(res.baseline.alarms)
        total_eliminated += len(res.eliminated_alarms)
        assert len(res.eliminated_alarms) >= 4, f"Weak generalization on {holdout.name}"

    # Across all 5 unseen holdout files, >= 90% of baseline false positives are eliminated!
    assert total_eliminated >= int(0.90 * total_baseline_alarms)


def test_soundness_regressions_loops_undef_wraparound_and_cfg(tmp_path: Path) -> None:
    """Verify every soundness regression identified in audit remains 100% caught."""
    # 1. Loop back-edge mem2reg soundness: `while (i < 100) i++; buf[i] = 42;` MUST alarm!
    c_loop = tmp_path / "loop_oob.c"
    c_loop.write_text(
        """
extern void scalpel_check_bounds(unsigned int idx, unsigned int limit);
int bug_loop_oob(int cond, unsigned int dyn_n) {
    int buf[4];
    int i = 0;
    while (i < 100) { i = i + 1; }
    buf[i] = 42;

    int j = 0;
    if (cond) { j = 99; }
    buf[j] = 7;

    scalpel_check_bounds((unsigned int)i, dyn_n);
    return buf[i];
}
""",
        encoding="utf-8",
    )
    rep_loop = StaticAnalyzer().analyze_modules([compile_c_to_ir(c_loop)])
    assert len(rep_loop.alarms) >= 4
    assert all("< -1" not in f.message for f in rep_loop.alarms)

    # 2. Signed C wraparound overflow (`INT_MAX + 1 -> INT_MIN`) MUST still alarm after pipeline!
    c_ov = tmp_path / "signed_wrap.c"
    c_ov.write_text(
        """
extern void scalpel_check_nonneg(int val);
int bug_signed_wrap(int x) {
    int clamped = (x >= 0) ? x : 0;
    int wrapped = clamped + 1;
    scalpel_check_nonneg(wrapped);
    return wrapped;
}
""",
        encoding="utf-8",
    )
    res_ov = run_pipeline([compile_c_to_ir(c_ov)], config=PipelineConfig(mode="max"))
    assert len(res_ov.deployed.alarms) == 1
    assert res_ov.deployed.alarms[0].rule_id == "signed-nonneg"

    # 3. LLVM `undef`/`poison` + non-zero outer GEP index `(&buf)[2][0]` MUST alarm!
    ir_bugs = """
declare void @scalpel_check_aligned(i32, i32)
define i32 @bug_undef_and_outer_gep() {
entry:
  %buf = alloca [4 x i32], align 16
  %p1 = getelementptr inbounds [4 x i32], ptr %buf, i64 0, i64 undef
  %p2 = getelementptr inbounds [4 x i32], ptr %buf, i64 2, i64 0
  call void @scalpel_check_aligned(i32 poison, i32 64)
  ret i32 0
}
"""
    rep_ir = StaticAnalyzer().analyze_modules([parse_llvm_ir(ir_bugs)])
    assert len(rep_ir.alarms) == 3

    # 4. Path-sensitive relational (`idx < len`), bitmask (`(x & 7) == 0`), edge-phi, and `switch`!
    c_path = tmp_path / "path_safe.c"
    c_path.write_text(
        """
#include <stdint.h>
extern void side_effect(void);
extern void scalpel_check_aligned(uint32_t addr, uint32_t align);
extern void scalpel_check_bounds(uint32_t idx, uint32_t limit);

uint32_t safe_relational_and_bitmask(uint32_t idx, uint32_t len, uint32_t addr) {
    uint32_t buf[32];
    if (len >= 1u && len <= 32u && idx < len) {
        scalpel_check_bounds(idx, len);
        buf[idx] = addr;
    }
    if ((addr & 7u) == 0u) {
        scalpel_check_aligned(addr, 8u);
    }
    uint32_t r;
    if (idx < 16u) {
        side_effect();
        r = idx;
    } else {
        r = 0u;
    }
    buf[r] = 1u;
    switch (idx & 3u) {
        case 0u:
        case 1u:
        case 2u:
        case 3u:
            buf[idx & 3u] = 2u;
            break;
        default:
            buf[99] = 9u; /* unreachable default branch! */
            break;
    }
    return buf[r];
}
""",
        encoding="utf-8",
    )
    rep_path = StaticAnalyzer().analyze_modules([compile_c_to_ir(c_path)])
    assert len(rep_path.safe_checks) >= 5
    assert len(rep_path.alarms) == 0

    # 5. Relational loop check: `i < n` holds INSIDE loop body, but MUST alarm AFTER loop exit!
    c_rel_loop = tmp_path / "rel_loop.c"
    c_rel_loop.write_text(
        """
#include <stdint.h>
extern void scalpel_check_bounds(uint32_t idx, uint32_t limit);
void check_loop_relational(uint32_t n) {
    uint32_t i = 0u;
    while (i < n) {
        scalpel_check_bounds(i, n);
        i = i + 1u;
    }
    scalpel_check_bounds(i, n);
}
""",
        encoding="utf-8",
    )
    rep_rel_loop = StaticAnalyzer().analyze_modules([compile_c_to_ir(c_rel_loop)])
    assert len(rep_rel_loop.safe_checks) == 1
    assert len(rep_rel_loop.alarms) == 1


def test_fast_mode_filtering_and_llvm19_compat() -> None:
    safe_files = [p for p in sorted(BENCH_DIR.glob("*.c")) if p.name != "true_bugs.c"]
    safe_mods = [load_ir_file(p) for p in safe_files]
    res_max = run_pipeline(safe_mods, config=PipelineConfig(mode="max"))
    res_fast = run_pipeline(
        safe_mods,
        config=PipelineConfig(mode="fast", fast_min_improved_queries=2, fast_max_per_root=5),
    )
    assert res_fast.library.total_rows <= res_max.library.total_rows
    assert len(res_fast.eliminated_alarms) > 0

    ir = """
define i32 @llvm19_gep(i32 %x) {
entry:
  %buf = alloca [16 x i32], align 16
  %cmp = icmp samesign ult i32 %x, 16
  %sel = select i1 %cmp, i32 %x, i32 0
  %ext = zext nneg i32 %sel to i64
  %ptr = getelementptr inbounds nuw [16 x i32], ptr %buf, i64 0, i64 %ext
  %v = load i32, ptr %ptr, align 4
  ret i32 %v
}
"""
    mod = parse_llvm_ir(ir, source_file="llvm19_compat.ll")
    res = run_pipeline([mod], config=PipelineConfig(mode="max"))
    assert len(res.baseline.alarms) == 1
    assert len(res.deployed.alarms) == 0
    assert len(res.eliminated_alarms) == 1


def test_rustc_diagnostics_source_mapping_sarif_and_html() -> None:
    """Verify exact C line/column mapping, C variable names, proof witnesses, SARIF & HTML."""
    align_c = BENCH_DIR / "allocator_align.c"
    align_line_count = len(align_c.read_text(encoding="utf-8").splitlines())
    res = run_pipeline([load_ir_file(align_c)], config=PipelineConfig(mode="max"))
    assert len(res.eliminated_alarms) == 6

    for item in res.eliminated_alarms:
        # Must map to real C line inside allocator_align.c (<= 47), never .ll line (> 47)!
        assert 1 <= item.line_no <= align_line_count
        assert item.col_no > 0
        assert not item.subject.startswith("%")
        assert item.subject in ("aligned", "cleared")
        assert len(item.witness_rules) >= 1
        assert item.baseline_abstract_value != ""
        rendered = format_finding_rustc(item)
        assert f"allocator_align.c:{item.line_no}:{item.col_no}" in rendered
        assert "scalpel_check_aligned(" in rendered
        assert "^" in rendered
        assert "= baseline :" in rendered
        assert "= witness  :" in rendered

    sarif = export_sarif(res.deployed, include_proven=True)
    results = sarif["runs"][0]["results"]
    assert len(results) == len(res.deployed.safe_checks)
    assert any(
        "scalpel_check_aligned" in r["locations"][0]["physicalLocation"]["region"]["snippet"]["text"]
        and len(r["properties"].get("witnessRules", [])) >= 1
        for r in results
    )

    bug_rep = StaticAnalyzer(library=res.library).analyze_modules(
        [load_ir_file(BENCH_DIR / "true_bugs.c")]
    )
    bug_c_lines = len((BENCH_DIR / "true_bugs.c").read_text(encoding="utf-8").splitlines())
    for bf in bug_rep.alarms:
        assert 1 <= bf.line_no <= bug_c_lines

    html_doc = export_html_report(res, bug_report=bug_rep)
    assert "PROVEN SAFE" in html_doc
    assert "TRUE BUG CAUGHT" in html_doc
    assert "SMT WITNESS" in html_doc
    assert "Technique 1" in html_doc
    assert "Technique 2" in html_doc
    assert "Technique 5" in html_doc


def test_bitwuzla_counterexample_assumptions_and_pages(tmp_path: Path) -> None:
    """Verify real Bitwuzla CEX models, --assumptions precondition proving, and 5 rigged demos."""
    bug_mod = load_ir_file(BENCH_DIR / "true_bugs.c")
    rep = StaticAnalyzer(collect_traces=True).analyze_modules([bug_mod])

    by_fn = {f.function: f for f in rep.alarms}
    assert "bug_oob_off_by_one" in by_fn
    oob_f = by_fn["bug_oob_off_by_one"]
    assert oob_f.dag_trace is not None
    assert len(oob_f.dag_trace["nodes"]) >= 1
    assert oob_f.counterexample is not None
    assert oob_f.counterexample["inputs"]["x"] == 16
    assert "= counterexample :" in format_finding_rustc(oob_f)

    assert "bug_div_by_zero" in by_fn
    div_f = by_fn["bug_div_by_zero"]
    assert div_f.counterexample is not None
    assert div_f.counterexample["inputs"]["b"] == 0

    # `--assumptions` CLI & StaticAnalyzer precondition proving
    c_unguarded = tmp_path / "unguarded.c"
    c_unguarded.write_text(
        """#include <stdint.h>
int read_slot(uint32_t idx) {
    int buf[16] = {0};
    return buf[idx];
}
""",
        encoding="utf-8",
    )
    assump_path = tmp_path / "scalpel_assumptions.json"
    assump_path.write_text(
        json.dumps({"read_slot": {"idx": {"umin": 0, "umax": 15}}}),
        encoding="utf-8",
    )
    assert cli_main(["analyze", str(c_unguarded)]) == 0
    assert (
        cli_main(
            [
                "analyze",
                str(c_unguarded),
                "--assumptions",
                str(assump_path),
                "--fail-on-alarm",
            ]
        )
        == 0
    )

    # Generate all 5 real rigged C showcase demos for GitHub Pages
    pages_dir = tmp_path / "pages_out"
    index_path = generate_github_pages(pages_dir)
    assert index_path.exists()
    assert (pages_dir / ".nojekyll").exists()
    pages_html = index_path.read_text(encoding="utf-8")
    for idx in range(1, 6):
        assert f"Obviously Rigged Demo #{idx}" in pages_html
    assert "rigged_bit_strip_oob" in pages_html
    assert "rigged_dag_precision" in pages_html
    assert "rigged_bitwuzla_cex" in pages_html
    assert "rigged_whatif_param" in pages_html
    assert "rigged_cluster_c" in pages_html


