"""GitHub Pages generator (`docs/index.html`) for Scalpel's 5 visualization techniques.

Every single finding, abstract state, SSA DAG trace, Bitwuzla counterexample, and
What-If precondition sweep is produced live by compiling real C programs with
`clang -g -fwrapv` and running `StaticAnalyzer` + `SMTSynthesizer`.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
import tempfile
from typing import Any

from .analyzer import StaticAnalyzer
from .diagnostics import VIS_5TECH_CSS, VIS_5TECH_JS, _render_finding_card_html
from .llvm_parser import load_ir_file
from .pipeline import PipelineConfig, run_pipeline

_DEMO_SPECS: list[dict[str, str]] = [
    {
        "id": "demo1",
        "title": "Obviously Rigged Demo #1 · Bit-Mask & Range Gap Strip (IEEE VIS 2026)",
        "subtitle": (
            "Spotlight: 32-bit KnownBits cell strip (0 / 1 / ?) + UConstRange overshoot "
            "bar against safe buffer bounds [0, 15]."
        ),
        "filename": "demo1_bit_strip.c",
        "source": """#include <stdint.h>

int rigged_bit_strip_oob(uint32_t x) {
    int buf[16] = {0};
    uint32_t idx = (x & 0x1CU) | 0x01U;
    return buf[idx];
}
""",
    },
    {
        "id": "demo2",
        "title": "Obviously Rigged Demo #2 · Interactive SSA DAG Heatmap (WhyFlow + SmartGraphical)",
        "subtitle": (
            "Spotlight: Clickable left-to-right SSA DAG comparing baseline vs. "
            "Bitwuzla-synthesized transformer precision on every node."
        ),
        "filename": "demo2_ssa_dag.c",
        "source": """#include <stdint.h>

int rigged_dag_precision(uint32_t x) {
    int buf[32] = {0};
    uint32_t a = x & 0x0FU;
    uint32_t b = a + 4U;
    uint32_t idx = b ^ 0x03U;
    return buf[idx];
}
""",
    },
    {
        "id": "demo3",
        "title": "Obviously Rigged Demo #3 · Live Bitwuzla Counterexample Witness (CEGAR)",
        "subtitle": (
            "Spotlight: Bitwuzla QF_BV model extraction producing concrete C parameter "
            "assignments that trigger the division-by-zero alarm."
        ),
        "filename": "demo3_bitwuzla_cex.c",
        "source": """#include <stdint.h>

int rigged_bitwuzla_cex(uint32_t x, uint32_t y) {
    uint32_t denom = (x & 0x03U) ^ (y & 0x03U);
    return 1000 / (int)denom;
}
""",
    },
    {
        "id": "demo4",
        "title": "Obviously Rigged Demo #4 · Interactive What-If Precondition Sliders (ICSTW 2026)",
        "subtitle": (
            "Spotlight: Real StaticAnalyzer(--assumptions) sweep across parameter bounds "
            "with one-click scalpel_assumptions.json export."
        ),
        "filename": "demo4_whatif.c",
        "source": """#include <stdint.h>

int rigged_whatif_param(uint32_t n) {
    int table[16] = {0};
    return table[n];
}
""",
    },
    {
        "id": "demo5",
        "title": "Obviously Rigged Demo #5 · Consistent Pattern-Cluster View (ACM TOSEM 2026)",
        "subtitle": (
            "Spotlight: Groups multiple sites sharing the same canonical SSA DAG shape "
            "side-by-side to distinguish safe masks from OOB masks."
        ),
        "filename": "demo5_clusters.c",
        "source": """#include <stdint.h>

int rigged_cluster_a(uint32_t k) {
    int a[8] = {0};
    return a[k & 0x07U];
}

int rigged_cluster_b(uint32_t k) {
    int b[8] = {0};
    return b[k & 0x0FU];
}

int rigged_cluster_c(uint32_t k) {
    int c[8] = {0};
    return c[k & 0x1FU];
}
""",
    },
]


def generate_github_pages(out_dir: Path) -> Path:
    """Compile and analyze 5 real rigged C demos and write `out_dir/index.html`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    sections_html: list[str] = []
    boot_scripts: list[str] = []

    with tempfile.TemporaryDirectory(prefix="scalpel_pages_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for spec in _DEMO_SPECS:
            c_path = tmp_dir / spec["filename"]
            c_path.write_text(spec["source"], encoding="utf-8")
            mod = load_ir_file(c_path)

            sweeps: list[dict[str, Any]] = []
            if spec["id"] == "demo2":
                pipe_res = run_pipeline([mod], config=PipelineConfig(mode="fast"))
                analyzer = StaticAnalyzer(library=pipe_res.library, collect_traces=True)
                report = analyzer.analyze_modules([mod])
            else:
                analyzer = StaticAnalyzer(library=None, collect_traces=True)
                report = analyzer.analyze_modules([mod])

            if spec["id"] == "demo4":
                for umax in (31, 16, 15, 7, 3):
                    assump = {"rigged_whatif_param": {"n": {"umin": 0, "umax": umax}}}
                    sw_rep = StaticAnalyzer(
                        library=None, assumptions=assump, collect_traces=False
                    ).analyze_modules([mod])
                    sweeps.append(
                        {
                            "function": "rigged_whatif_param",
                            "label": f"n in [0, {umax}]",
                            "alarms": len(sw_rep.alarms),
                            "assumptions": assump,
                        }
                    )

            cards: list[str] = []
            vis_findings: list[dict[str, Any]] = []
            for idx, f in enumerate(report.findings):
                cat = "alarm" if f.status == "alarm" else "safe"
                badge = "ALARM" if f.status == "alarm" else "PROVEN SAFE"
                bcls = "badge-err" if f.status == "alarm" else "badge-ok"
                cards.append(_render_finding_card_html(f, cat, badge, bcls, idx))
                vis_findings.append(f.to_dict())

            did = spec["id"]
            f_json = json.dumps(vis_findings).replace("</", "<\\/")
            s_json = json.dumps(sweeps).replace("</", "<\\/")
            cluster_box = (
                f'<div id="{did}-clusters" style="margin-top:12px;"></div>'
                if did == "demo5"
                else ""
            )

            sections_html.append(
                f'<section class="demo-sec" id="sec-{did}">'
                f'<h2>{html.escape(spec["title"])}</h2>'
                f'<div class="sub">{html.escape(spec["subtitle"])}</div>'
                f'<div id="{did}-cards">{"".join(cards)}</div>'
                f"{cluster_box}"
                f"</section>"
            )
            boot_scripts.append(
                f"(function(){{"
                f'const root = document.getElementById("{did}-cards");'
                f"const data = {f_json};"
                f"const sw = {s_json};"
                f"mountVisInteractive(root, data, sw);"
                + (
                    f'document.getElementById("{did}-clusters").innerHTML = '
                    f"renderClustersHtml(data);"
                    if did == "demo5"
                    else ""
                )
                + "})();"
            )

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Scalpel · 5-Technique Static Analysis Visualization Showcase</title>
<style>
{VIS_5TECH_CSS}
  .demo-sec {{
    margin-top: 28px; padding-top: 18px; border-top: 1px solid #222934;
  }}
  .hero {{
    background: linear-gradient(135deg, #111827 0%, #0f172a 100%);
    border: 1px solid #263143; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>Scalpel · Human-in-the-Loop Static Analysis Showcase</h1>
    <div class="sub" style="margin-bottom:0;">
      5 Obviously Rigged C Demos · 100% Real Clang (-g -fwrapv)
      + Abstract Interpretation + Bitwuzla SMT Output
    </div>
  </div>
  {"".join(sections_html)}
</div>
<script>
{VIS_5TECH_JS}
{"".join(boot_scripts)}
</script>
</body>
</html>
"""
    index_path = out_dir / "index.html"
    index_path.write_text(page_html, encoding="utf-8")
    return index_path
