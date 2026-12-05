"""Compiler-grade (`rustc` / `ariadne`-style) source-snippet & proof-witness diagnostics
plus self-contained interactive HTML report generation for Scalpel static analysis.
"""

from __future__ import annotations

import html
from pathlib import Path
import re

from .analyzer import AnalysisReport, SafetyFinding
from .pipeline import PipelineResult

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _read_source_lines(source_file: str) -> list[str]:
    if not source_file or source_file.startswith("<"):
        return []
    p = Path(source_file)
    if not p.is_file():
        return []
    try:
        return p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def get_source_line(source_file: str, line_no: int) -> str | None:
    """Return 1-indexed source line text if available on disk."""
    lines = _read_source_lines(source_file)
    if 1 <= line_no <= len(lines):
        return lines[line_no - 1]
    return None


def _compute_caret_span(line_text: str, subject: str, col_no: int) -> tuple[int, int]:
    """Return 0-indexed `(start_col, span_len)` highlighting `subject` on `line_text`."""
    if not line_text:
        return (0, 1)

    stripped_l = len(line_text) - len(line_text.lstrip())
    clean_subj = subject.strip("`").strip()

    if clean_subj and not clean_subj.startswith("%"):
        if _IDENT_RE.match(clean_subj):
            pat = re.compile(rf"\b{re.escape(clean_subj)}\b")
            matches = list(pat.finditer(line_text))
            if matches:
                if col_no > 0:
                    target_idx = max(0, col_no - 1)
                    best = min(matches, key=lambda m: abs(m.start() - target_idx))
                else:
                    # Prefer occurrence inside indexing/call args (last match on check line)
                    best = matches[-1]
                return (best.start(), max(1, best.end() - best.start()))
        else:
            pos = line_text.find(clean_subj)
            if pos >= 0:
                return (pos, len(clean_subj))

    if 1 <= col_no <= len(line_text):
        start = col_no - 1
        rest = line_text[start:]
        m_tok = re.match(r"[A-Za-z0-9_]+", rest)
        span = len(m_tok.group(0)) if m_tok else 1
        return (start, max(1, span))

    content_len = max(1, len(line_text.rstrip()) - stripped_l)
    return (stripped_l, min(content_len, 24))


def _should_include_prev_context(prev_line: str) -> bool:
    s = prev_line.strip()
    if not s or s.startswith(("/*", "*", "//", "{", "}")):
        return False
    return not s.endswith("{")


def format_finding_rustc(
    finding: SafetyFinding,
    *,
    color: bool = False,
) -> str:
    """Format a single `SafetyFinding` as a `rustc`-style source-snippet + proof-witness block."""
    c_reset = "\033[0m" if color else ""
    c_err = "\033[1;31m" if color else ""
    c_ok = "\033[1;32m" if color else ""
    c_dim = "\033[36m" if color else ""
    c_bold = "\033[1m" if color else ""
    c_wit = "\033[33m" if color else ""

    discharged_fp = finding.status == "safe" and bool(finding.baseline_abstract_value)
    if finding.status == "alarm":
        tag = f"{c_err}error[{finding.rule_id}]{c_reset}"
        caret_color = c_err
    elif discharged_fp:
        tag = f"{c_ok}proven[{finding.rule_id}]{c_reset}"
        caret_color = c_ok
    else:
        tag = f"{c_ok}safe[{finding.rule_id}]{c_reset}"
        caret_color = c_ok

    fname = Path(finding.source_file).name if finding.source_file else "<memory>"
    col_disp = finding.col_no if finding.col_no > 0 else 1
    out: list[str] = [
        f"{tag}: {c_bold}{finding.message}{c_reset}",
        f"  {c_dim}-->{c_reset} {fname}:{finding.line_no}:{col_disp} (@{finding.function})",
    ]

    src_lines = _read_source_lines(finding.source_file)
    if 1 <= finding.line_no <= len(src_lines):
        target_text = src_lines[finding.line_no - 1]
        show_prev = finding.line_no >= 2 and _should_include_prev_context(
            src_lines[finding.line_no - 2]
        )
        gutter_w = len(str(finding.line_no))
        pad = " " * gutter_w
        out.append(f"   {pad} {c_dim}|{c_reset}")
        if show_prev:
            prev_no = finding.line_no - 1
            prev_text = src_lines[prev_no - 1]
            out.append(f"   {prev_no:>{gutter_w}} {c_dim}|{c_reset} {prev_text}")
        out.append(f"   {finding.line_no:>{gutter_w}} {c_dim}|{c_reset} {target_text}")
        c_start, c_len = _compute_caret_span(target_text, finding.subject, finding.col_no)
        carets = "^" * c_len
        out.append(
            f"   {pad} {c_dim}|{c_reset} {' ' * c_start}"
            f"{caret_color}{carets} {finding.abstract_value}{c_reset}"
        )
    else:
        out.append(f"   {c_dim}|{c_reset} {finding.expression}")
        out.append(f"   {c_dim}={c_reset} state    : {finding.abstract_value}")

    if finding.baseline_abstract_value and discharged_fp:
        base_note = finding.baseline_abstract_value
        if finding.baseline_message:
            base_note = f"{base_note} ({finding.baseline_message})"
        out.append(f"   {c_dim}={c_reset} baseline : {base_note}")

    for idx, w_rule in enumerate(finding.witness_rules[:3]):
        lbl = "witness " if idx == 0 else "        "
        out.append(f"   {c_dim}={c_reset} {c_wit}{lbl}{c_reset} : {w_rule}")

    return "\n".join(out)


def format_report_rustc(
    report: AnalysisReport,
    *,
    include_safe: bool = False,
    max_items: int | None = None,
    color: bool = False,
) -> str:
    """Format alarms (and optionally proven-safe checks) from an `AnalysisReport`."""
    items = (
        [f for f in report.findings if f.status in ("alarm", "safe")]
        if include_safe
        else report.alarms
    )
    shown = items if max_items is None else items[:max_items]
    blocks = [format_finding_rustc(f, color=color) for f in shown]
    if max_items is not None and len(items) > max_items:
        blocks.append(f"... and {len(items) - max_items} additional finding(s)")
    return "\n\n".join(blocks)


def export_html_report(
    result_or_report: PipelineResult | AnalysisReport,
    *,
    bug_report: AnalysisReport | None = None,
    title: str = "Static Analysis & Proof-Witness Report",
) -> str:
    """Generate a zero-dependency, self-contained HTML static analysis viewer."""
    is_pipeline = isinstance(result_or_report, PipelineResult)
    if isinstance(result_or_report, PipelineResult):
        deployed = result_or_report.deployed
        eliminated_keys = {f.alarm_key() for f in result_or_report.eliminated_alarms}
        base_alarms = len(result_or_report.baseline.alarms)
        elim_count = len(result_or_report.eliminated_alarms)
        tbl_summary = (
            f"{len(result_or_report.library.tables)} tables · "
            f"{result_or_report.library.total_rows} rows · "
            f"{result_or_report.library.total_parametric_rules} QF_BV rules"
        )
    else:
        deployed = result_or_report
        eliminated_keys = {
            f.alarm_key() for f in deployed.safe_checks if f.baseline_abstract_value
        }
        base_alarms = len(deployed.alarms) + len(eliminated_keys)
        elim_count = len(eliminated_keys)
        tbl_summary = f"{deployed.total_checks} checks analyzed"

    cards_html: list[str] = []

    def render_card(f: SafetyFinding, category: str, badge_label: str, badge_cls: str) -> str:
        fname = Path(f.source_file).name if f.source_file else "<memory>"
        col_disp = f.col_no if f.col_no > 0 else 1
        src_lines = _read_source_lines(f.source_file)
        snippet_rows: list[str] = []
        if 1 <= f.line_no <= len(src_lines):
            t_line = src_lines[f.line_no - 1]
            if f.line_no >= 2 and _should_include_prev_context(src_lines[f.line_no - 2]):
                p_no = f.line_no - 1
                p_txt = html.escape(src_lines[p_no - 1])
                snippet_rows.append(
                    f'<div class="code-line ctx"><span class="ln">{p_no}</span>'
                    f'<span class="src">{p_txt}</span></div>'
                )
            c_start, c_len = _compute_caret_span(t_line, f.subject, f.col_no)
            pre = html.escape(t_line[:c_start])
            mid = html.escape(t_line[c_start : c_start + c_len])
            post = html.escape(t_line[c_start + c_len :])
            hl_cls = "hl-err" if f.status == "alarm" else "hl-ok"
            snippet_rows.append(
                f'<div class="code-line"><span class="ln">{f.line_no}</span>'
                f'<span class="src">{pre}<mark class="{hl_cls}">{mid}</mark>{post}</span></div>'
            )
            carets = "^" * c_len
            snippet_rows.append(
                f'<div class="code-line caret-row"><span class="ln"></span>'
                f'<span class="src">{" " * c_start}'
                f'<span class="{hl_cls}-txt">{carets} {html.escape(f.abstract_value)}</span>'
                f"</span></div>"
            )
        else:
            snippet_rows.append(
                f'<div class="code-line"><span class="ln">IR</span>'
                f'<span class="src">{html.escape(f.expression)}</span></div>'
            )

        meta_rows: list[str] = []
        if f.baseline_abstract_value:
            b_msg = f" — {f.baseline_message}" if f.baseline_message else ""
            meta_rows.append(
                f'<div class="meta-row"><span class="meta-k">BASELINE</span>'
                f'<span class="meta-v">{html.escape(f.baseline_abstract_value + b_msg)}</span></div>'
            )
        for wr in f.witness_rules:
            meta_rows.append(
                f'<div class="meta-row witness"><span class="meta-k">SMT WITNESS</span>'
                f'<span class="meta-v">{html.escape(wr)}</span></div>'
            )

        return (
            f'<article class="finding-card" data-cat="{category}" data-rule="{html.escape(f.rule_id)}">'
            f'<header class="card-hdr">'
            f'<span class="badge {badge_cls}">{html.escape(badge_label)}</span>'
            f'<span class="rule-pill">{html.escape(f.rule_id)}</span>'
            f'<span class="loc">{html.escape(fname)}:{f.line_no}:{col_disp} '
            f"@{html.escape(f.function)}</span>"
            f"</header>"
            f'<div class="msg">{html.escape(f.message)}</div>'
            f'<div class="code-box">{"".join(snippet_rows)}</div>'
            f'{"".join(meta_rows)}'
            f"</article>"
        )

    for f in deployed.findings:
        if f.status == "alarm":
            cards_html.append(render_card(f, "alarm", "ALARM", "badge-err"))
        elif f.alarm_key() in eliminated_keys:
            cards_html.append(render_card(f, "discharged", "PROVEN SAFE", "badge-ok"))
        elif f.status == "safe":
            cards_html.append(render_card(f, "safe", "SAFE (BASELINE)", "badge-base"))

    bug_count = 0
    if bug_report is not None:
        for bf in bug_report.alarms:
            bug_count += 1
            cards_html.append(render_card(bf, "truebug", "TRUE BUG CAUGHT", "badge-err"))

    safe_total = len(deployed.safe_checks)
    alarm_total = len(deployed.alarms)
    sub_hdr = (
        f"Baseline alarms: {base_alarms} → {alarm_total} · {tbl_summary}"
        if is_pipeline
        else tbl_summary
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 20px; background: #0d0d0d; color: #f5f5f5;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; font-weight: 700; color: #ffffff; }}
  .sub {{
    color: #e5e7eb; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px; margin-bottom: 20px;
  }}
  .stats {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px; margin-bottom: 20px;
  }}
  .stat {{ background: #161616; border: 1px solid #2e2e2e; border-radius: 8px; padding: 14px 16px; }}
  .stat-val {{ font-size: 28px; font-weight: 800; font-family: ui-monospace, monospace; }}
  .stat-lbl {{ font-size: 13px; color: #f3f4f6; margin-top: 4px; }}
  .ok {{ color: #34d399; }} .err {{ color: #f87171; }} .gold {{ color: #fbbf24; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }}
  .tab {{
    background: #161616; color: #f5f5f5; border: 1px solid #333; border-radius: 6px;
    padding: 7px 13px; font-size: 13px; font-family: ui-monospace, monospace; cursor: pointer;
  }}
  .tab.active {{ background: #262626; border-color: #34d399; font-weight: 700; }}
  .finding-card {{
    background: #141414; border: 1px solid #2a2a2a; border-radius: 8px;
    padding: 14px 16px; margin-bottom: 12px;
  }}
  .card-hdr {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    margin-bottom: 8px; font-family: ui-monospace, monospace; font-size: 12px;
  }}
  .badge {{ padding: 2px 8px; border-radius: 4px; font-weight: 700; }}
  .badge-ok {{ background: #064e3b; color: #6ee7b7; }}
  .badge-err {{ background: #7f1d1d; color: #fca5a5; }}
  .badge-base {{ background: #1f2937; color: #e5e7eb; }}
  .rule-pill {{ border: 1px solid #3f3f46; padding: 1px 7px; border-radius: 4px; color: #f4f4f5; }}
  .loc {{ color: #e4e4e7; }}
  .msg {{ font-size: 14px; font-weight: 600; color: #ffffff; margin-bottom: 10px; }}
  .code-box {{
    background: #09090b; border: 1px solid #27272a; border-radius: 6px;
    padding: 10px 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px; overflow-x: auto; margin-bottom: 8px;
  }}
  .code-line {{ display: flex; white-space: pre; line-height: 1.5; }}
  .code-line.ctx {{ color: #d4d4d8; }}
  .ln {{
    width: 38px; flex-shrink: 0; color: #a1a1aa; user-select: none;
    text-align: right; padding-right: 12px; border-right: 1px solid #27272a; margin-right: 12px;
  }}
  .hl-ok {{ background: rgba(52, 211, 153, 0.22); color: #6ee7b7; border-radius: 2px; }}
  .hl-err {{ background: rgba(248, 113, 113, 0.25); color: #fca5a5; border-radius: 2px; }}
  .hl-ok-txt {{ color: #34d399; font-weight: 600; }}
  .hl-err-txt {{ color: #f87171; font-weight: 600; }}
  .meta-row {{
    display: flex; flex-wrap: wrap; gap: 8px; font-family: ui-monospace, monospace;
    font-size: 12px; padding-top: 6px; color: #e4e4e7;
  }}
  .meta-k {{ color: #fbbf24; font-weight: 700; min-width: 96px; }}
  .meta-row:not(.witness) .meta-k {{ color: #f87171; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <div class="sub">{html.escape(sub_hdr)}</div>
  <div class="stats">
    <div class="stat">
      <div class="stat-val ok">{base_alarms} → {alarm_total}</div>
      <div class="stat-lbl">False-Positive Alarms ({elim_count} discharged)</div>
    </div>
    <div class="stat">
      <div class="stat-val ok">{safe_total} / {deployed.total_checks}</div>
      <div class="stat-lbl">Safety Obligations Proven</div>
    </div>
    <div class="stat">
      <div class="stat-val gold">{bug_count if bug_report is not None else alarm_total}</div>
      <div class="stat-lbl">{
        "Real Bugs Preserved (true_bugs.c)" if bug_report is not None else "Active Alarms"
      }</div>
    </div>
  </div>
  <div class="tabs">
    <button class="tab active" data-filter="all">All ({len(cards_html)})</button>
    <button class="tab" data-filter="discharged">Discharged FPs ({elim_count})</button>
    <button class="tab" data-filter="alarm">Active Alarms ({alarm_total})</button>
    <button class="tab" data-filter="safe">Baseline Safe ({safe_total - elim_count})</button>
    {
      f'<button class="tab" data-filter="truebug">True Bugs ({bug_count})</button>'
      if bug_report is not None
      else ""
    }
  </div>
  <div id="cards">
    {"".join(cards_html)}
  </div>
</div>
<script>
  document.querySelectorAll(".tab").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const f = btn.dataset.filter;
      document.querySelectorAll(".finding-card").forEach((c) => {{
        c.style.display = (f === "all" || c.dataset.cat === f) ? "block" : "none";
      }});
    }});
  }});
</script>
</body>
</html>
"""
