"""Compiler-grade (`rustc` / `ariadne`-style) source-snippet & proof-witness diagnostics
plus self-contained interactive HTML report generation for Scalpel static analysis.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
import re
from typing import Any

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

    if finding.counterexample:
        inputs = finding.counterexample.get("inputs", {})
        if isinstance(inputs, dict) and inputs:
            assigns = ", ".join(f"{k} = {v}" for k, v in inputs.items())
        else:
            assigns = f"val = {finding.counterexample.get('checked_value', '?')}"
        viol = finding.counterexample.get("violation", "")
        out.append(
            f"   {c_dim}={c_reset} {c_err}counterexample{c_reset} : {assigns} -> {viol}"
        )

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


VIS_5TECH_CSS = """
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 28px 20px; background: #0b0d10; color: #f5f5f5;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .wrap { max-width: 1140px; margin: 0 auto; }
  h1 { margin: 0 0 6px; font-size: 26px; font-weight: 700; color: #ffffff; }
  h2 { margin: 26px 0 10px; font-size: 19px; color: #f8fafc; }
  .sub {
    color: #cbd5e1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px; margin-bottom: 20px;
  }
  .stats {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 12px; margin-bottom: 20px;
  }
  .stat { background: #14181f; border: 1px solid #262c36; border-radius: 8px; padding: 14px 16px; }
  .stat-val { font-size: 26px; font-weight: 800; font-family: ui-monospace, monospace; }
  .stat-lbl { font-size: 12px; color: #cbd5e1; margin-top: 4px; }
  .ok { color: #34d399; } .err { color: #f87171; } .gold { color: #fbbf24; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
  .tab {
    background: #14181f; color: #e2e8f0; border: 1px solid #2d3542; border-radius: 6px;
    padding: 7px 13px; font-size: 12px; font-family: ui-monospace, monospace; cursor: pointer;
  }
  .tab.active { background: #1e293b; border-color: #34d399; font-weight: 700; color: #fff; }
  .finding-card {
    background: #12161d; border: 1px solid #252b36; border-radius: 8px;
    padding: 14px 16px; margin-bottom: 14px;
  }
  .card-hdr {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    margin-bottom: 8px; font-family: ui-monospace, monospace; font-size: 12px;
  }
  .badge { padding: 2px 8px; border-radius: 4px; font-weight: 700; }
  .badge-ok { background: #064e3b; color: #6ee7b7; }
  .badge-err { background: #7f1d1d; color: #fca5a5; }
  .badge-base { background: #1f2937; color: #e5e7eb; }
  .rule-pill { border: 1px solid #3f3f46; padding: 1px 7px; border-radius: 4px; color: #f4f4f5; }
  .loc { color: #cbd5e1; }
  .msg { font-size: 14px; font-weight: 600; color: #ffffff; margin-bottom: 10px; }
  .code-box {
    background: #090b0f; border: 1px solid #222730; border-radius: 6px;
    padding: 10px 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px; overflow-x: auto; margin-bottom: 8px;
  }
  .code-line { display: flex; white-space: pre; line-height: 1.5; }
  .code-line.ctx { color: #94a3b8; }
  .ln {
    width: 38px; flex-shrink: 0; color: #64748b; user-select: none;
    text-align: right; padding-right: 12px; border-right: 1px solid #222730; margin-right: 12px;
  }
  .hl-ok { background: rgba(52, 211, 153, 0.22); color: #6ee7b7; border-radius: 2px; }
  .hl-err { background: rgba(248, 113, 113, 0.25); color: #fca5a5; border-radius: 2px; }
  .hl-ok-txt { color: #34d399; font-weight: 600; }
  .hl-err-txt { color: #f87171; font-weight: 600; }
  .meta-row {
    display: flex; flex-wrap: wrap; gap: 8px; font-family: ui-monospace, monospace;
    font-size: 12px; padding-top: 6px; color: #e4e4e7;
  }
  .meta-k { color: #fbbf24; font-weight: 700; min-width: 112px; }
  .meta-row.cex .meta-k { color: #f87171; }
  .meta-row:not(.witness):not(.cex) .meta-k { color: #94a3b8; }
  .vis-box {
    margin-top: 10px; padding: 10px 12px; background: #0d1117;
    border: 1px solid #222a35; border-radius: 6px;
  }
  .vis-title {
    font-family: ui-monospace, monospace; font-size: 11px; font-weight: 700;
    color: #93c5fd; letter-spacing: 0.04em; text-transform: uppercase; margin-bottom: 8px;
  }
  .bit-strip { display: flex; flex-wrap: wrap; gap: 2px; align-items: center; }
  .bit-grp { display: flex; gap: 1px; margin-right: 4px; }
  .bit-cell {
    width: 15px; height: 20px; display: inline-flex; align-items: center;
    justify-content: center; font-family: ui-monospace, monospace; font-size: 11px;
    border-radius: 2px; border: 1px solid #262e3a;
  }
  .bit-0 { background: #17202b; color: #94a3b8; }
  .bit-1 { background: #064e3b; color: #6ee7b7; border-color: #10b981; }
  .bit-q { background: #451a03; color: #fbbf24; border-color: #d97706; }
  .bit-req { box-shadow: inset 0 -2px 0 #f87171; }
  .gap-bar-wrap {
    margin-top: 8px; font-family: ui-monospace, monospace; font-size: 11px; color: #cbd5e1;
  }
  .gap-track {
    position: relative; height: 12px; background: #181e27; border-radius: 4px;
    margin-top: 4px; overflow: hidden; border: 1px solid #2a323f;
  }
  .gap-safe { position: absolute; top: 0; bottom: 0; background: rgba(16, 185, 129, 0.35); }
  .gap-val { position: absolute; top: 2px; bottom: 2px; background: #f59e0b; border-radius: 2px; }
  .gap-val.bad { background: #ef4444; }
  .dag-wrap { overflow-x: auto; margin-top: 6px; }
  .dag-node { cursor: pointer; }
  .dag-insp {
    margin-top: 8px; padding: 8px 10px; background: #131922; border: 1px solid #2b3442;
    border-radius: 4px; font-family: ui-monospace, monospace; font-size: 11px; color: #e2e8f0;
  }
  .whatif-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px; margin-top: 6px;
  }
  .whatif-ctrl {
    background: #141a23; border: 1px solid #27303e; border-radius: 6px;
    padding: 8px 10px; font-family: ui-monospace, monospace; font-size: 12px;
  }
  .whatif-ctrl label { display: block; color: #cbd5e1; margin-bottom: 4px; }
  .whatif-ctrl input[type=range] { width: 100%; }
  .btn-export {
    margin-top: 8px; background: #1d4ed8; color: #fff; border: none; border-radius: 5px;
    padding: 6px 12px; font-family: ui-monospace, monospace; font-size: 12px; cursor: pointer;
  }
  .btn-export:hover { background: #2563eb; }
  .cluster-card {
    background: #12161d; border: 1px solid #28303d; border-radius: 8px;
    padding: 14px 16px; margin-bottom: 12px;
  }
  .cluster-tbl {
    width: 100%; border-collapse: collapse; margin-top: 8px;
    font-family: ui-monospace, monospace; font-size: 12px;
  }
  .cluster-tbl th, .cluster-tbl td {
    text-align: left; padding: 6px 8px; border-bottom: 1px solid #222934;
  }
  .cluster-tbl th { color: #94a3b8; font-weight: 600; }
"""

VIS_5TECH_JS = """
function escHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function renderBitStripHtml(f) {
  const tr = f.dag_trace;
  const ob = f.obligation || {};
  if (!tr || !tr.nodes || !tr.nodes.length) return "";
  const tgt = tr.nodes.find((n) => n.id === tr.target) || tr.nodes[tr.nodes.length - 1];
  const kb = tgt.dep_kb || "";
  const w = tgt.width || kb.length || 32;
  let reqLowZero = 0;
  if (ob.kind === "misaligned" && ob.align) {
    reqLowZero = Math.round(Math.log2(ob.align));
  }
  let cells = "";
  const bits = kb.slice(-w).padStart(w, "?");
  for (let i = 0; i < bits.length; i += 4) {
    let grp = '<span class="bit-grp">';
    for (let j = i; j < Math.min(i + 4, bits.length); j++) {
      const ch = bits[j];
      const bitIdx = bits.length - 1 - j;
      const cls = ch === "0" ? "bit-0" : (ch === "1" ? "bit-1" : "bit-q");
      const req = (bitIdx < reqLowZero || (ob.kind === "s_lt_zero" && bitIdx === bits.length - 1))
        ? " bit-req" : "";
      grp += '<span class="bit-cell ' + cls + req + '" title="b' + bitIdx + '=' + ch + '">'
        + escHtml(ch) + "</span>";
    }
    grp += "</span>";
    cells += grp;
  }
  let gapHtml = "";
  const ucr = tgt.dep_ucr || [0, 0];
  if (ob.kind === "ge_limit" && typeof ob.limit === "number" && ob.limit > 0) {
    const hi = Math.max(ob.limit * 2, ucr[1], 1);
    const safePct = Math.min(100, (ob.limit / hi) * 100).toFixed(1);
    const valLeft = Math.min(100, (ucr[0] / hi) * 100).toFixed(1);
    const valRight = Math.min(100, (ucr[1] / hi) * 100);
    const valW = Math.max(2, valRight - parseFloat(valLeft)).toFixed(1);
    const bad = ucr[1] >= ob.limit ? " bad" : "";
    gapHtml = '<div class="gap-bar-wrap">UConstRange [' + ucr[0] + ", " + ucr[1]
      + "] vs. Safe [0, " + (ob.limit - 1) + "]"
      + '<div class="gap-track"><div class="gap-safe" style="left:0;width:' + safePct + '%"></div>'
      + '<div class="gap-val' + bad + '" style="left:' + valLeft + '%;width:' + valW + '%"></div>'
      + "</div></div>";
  } else if (reqLowZero > 0) {
    gapHtml = '<div class="gap-bar-wrap">Alignment obligation: low ' + reqLowZero
      + ' bit(s) underlined in red must be 0 (align=' + ob.align + ")</div>";
  }
  return '<div class="vis-box"><div class="vis-title">Technique 1 · Bit-Mask &amp; Range Gap Strip'
    + ' (' + escHtml(tgt.dep_str) + ')</div><div class="bit-strip">' + cells + "</div>"
    + gapHtml + "</div>";
}

function renderDagHtml(f, uid) {
  const tr = f.dag_trace;
  if (!tr || !tr.nodes || !tr.nodes.length) return "";
  const nodes = tr.nodes;
  const edges = tr.edges || [];
  const preds = {};
  nodes.forEach((n) => { preds[n.id] = []; });
  edges.forEach((e) => { if (preds[e.to]) preds[e.to].push(e.from); });
  const lvl = {};
  function getLvl(id, seen) {
    if (lvl[id] !== undefined) return lvl[id];
    if (seen.has(id)) return 0;
    seen.add(id);
    const ps = preds[id] || [];
    let m = 0;
    ps.forEach((p) => { m = Math.max(m, getLvl(p, seen) + 1); });
    lvl[id] = m;
    return m;
  }
  nodes.forEach((n) => getLvl(n.id, new Set()));
  const byLvl = {};
  let maxL = 0;
  nodes.forEach((n) => {
    const l = lvl[n.id] || 0;
    maxL = Math.max(maxL, l);
    if (!byLvl[l]) byLvl[l] = [];
    byLvl[l].push(n);
  });
  let maxRows = 1;
  Object.keys(byLvl).forEach((k) => { maxRows = Math.max(maxRows, byLvl[k].length); });
  const nw = 148, nh = 44, gx = 42, gy = 18;
  const svgW = Math.max(360, (maxL + 1) * (nw + gx) + 20);
  const svgH = Math.max(96, maxRows * (nh + gy) + 24);
  const pos = {};
  Object.keys(byLvl).forEach((k) => {
    const arr = byLvl[k];
    const l = parseInt(k, 10);
    arr.forEach((n, idx) => {
      pos[n.id] = { x: 14 + l * (nw + gx), y: 14 + idx * (nh + gy) };
    });
  });
  let paths = "";
  edges.forEach((e) => {
    const a = pos[e.from], b = pos[e.to];
    if (!a || !b) return;
    const x1 = a.x + nw, y1 = a.y + nh / 2, x2 = b.x, y2 = b.y + nh / 2;
    const mx = (x1 + x2) / 2;
    paths += '<path d="M ' + x1 + " " + y1 + " C " + mx + " " + y1 + ", " + mx + " " + y2
      + ", " + x2 + " " + y2 + '" fill="none" stroke="#475569" stroke-width="1.6" />';
  });
  const colors = {
    improved: ["#064e3b", "#34d399"],
    lost: ["#7f1d1d", "#f87171"],
    leaf: ["#451a03", "#fbbf24"],
    const: ["#1e293b", "#64748b"],
    unchanged: ["#18181b", "#52525b"],
  };
  let rects = "";
  nodes.forEach((n, idx) => {
    const p = pos[n.id];
    const c = colors[n.status] || colors.unchanged;
    const dStr = n.delta_bits > 0 ? ("+" + n.delta_bits + "b") : (n.delta_bits + "b");
    rects += '<g class="dag-node" data-uid="' + uid + '" data-nidx="' + idx + '">'
      + '<rect x="' + p.x + '" y="' + p.y + '" width="' + nw + '" height="' + nh + '" rx="6"'
      + ' fill="' + c[0] + '" stroke="' + c[1] + '" stroke-width="1.5" />'
      + '<text x="' + (p.x + 8) + '" y="' + (p.y + 17) + '" fill="#f8fafc" font-size="11"'
      + ' font-family="ui-monospace, monospace" font-weight="700">'
      + escHtml((n.op || n.label).slice(0, 18)) + "</text>"
      + '<text x="' + (p.x + 8) + '" y="' + (p.y + 34) + '" fill="#cbd5e1" font-size="10"'
      + ' font-family="ui-monospace, monospace">'
      + escHtml(n.status + " (" + dStr + ")") + "</text></g>";
  });
  return '<div class="vis-box"><div class="vis-title">Technique 2 · Interactive SSA DAG'
    + ' Precision-Loss Heatmap (click node to inspect)</div>'
    + '<div class="dag-wrap"><svg width="' + svgW + '" height="' + svgH + '">'
    + paths + rects + '</svg></div><div class="dag-insp" id="insp-' + uid + '">'
    + "Click any SSA node above to compare baseline vs. synthesized transformer precision."
    + "</div></div>";
}

function renderWhatIfHtml(f, uid, sweeps) {
  const tr = f.dag_trace;
  const ob = f.obligation || {};
  const fnSw = (sweeps || []).filter((s) => s.function === f.function);
  if (fnSw.length) {
    let opts = "";
    fnSw.forEach((sw, i) => {
      opts += '<option value="' + i + '">' + escHtml(sw.label) + "</option>";
    });
    return '<div class="vis-box"><div class="vis-title">Technique 4 · Interactive What-If'
      + ' Precondition Explorer &amp; Assumption Export</div>'
      + '<div class="whatif-ctrl"><label>Select Precondition on <b>' + escHtml(f.function)
      + '</b>: <select class="sw-sel" data-uid="' + uid + '">' + opts + "</select></label>"
      + '<div id="sw-res-' + uid + '" style="margin-top:6px;"></div>'
      + '<button class="btn-export sw-exp" data-uid="' + uid
      + '">Download scalpel_assumptions.json</button></div></div>';
  }
  if (!tr || !tr.nodes) return "";
  const leaves = tr.nodes.filter((n) => n.status === "leaf");
  if (!leaves.length) return "";
  const leaf = leaves[0];
  const lim = typeof ob.limit === "number" ? ob.limit : 32;
  const maxDefault = Math.max(lim * 2, 32);
  return '<div class="vis-box"><div class="vis-title">Technique 4 · Interactive What-If'
    + ' Precondition Sliders &amp; Assumption Export</div>'
    + '<div class="whatif-grid"><div class="whatif-ctrl">'
    + '<label>Param <b>' + escHtml(leaf.label) + '</b> umax: <span id="wval-' + uid + '">'
    + maxDefault + '</span></label>'
    + '<input type="range" class="wi-rng" data-uid="' + uid + '" min="0" max="' + (lim * 4)
    + '" value="' + maxDefault + '" />'
    + '<label style="margin-top:6px;">Alignment: <select class="wi-aln" data-uid="' + uid + '">'
    + '<option value="1">1 (any)</option><option value="2">2-byte</option>'
    + '<option value="4">4-byte</option><option value="8">8-byte</option></select></label>'
    + '</div><div class="whatif-ctrl"><div id="wi-verdict-' + uid + '"></div>'
    + '<button class="btn-export wi-exp" data-uid="' + uid
    + '">Download scalpel_assumptions.json</button></div></div></div>';
}

function downloadAssumptions(obj) {
  const blob = new Blob([JSON.stringify(obj, null, 2) + "\\n"], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "scalpel_assumptions.json";
  a.click();
}

function mountVisInteractive(rootEl, findings, sweeps) {
  findings.forEach((f, idx) => {
    const uid = rootEl.id + "-" + idx;
    const slot = rootEl.querySelector("#vis-slot-" + idx);
    if (!slot) return;
    slot.innerHTML = renderBitStripHtml(f) + renderDagHtml(f, uid)
      + (f.status === "alarm" ? renderWhatIfHtml(f, uid, sweeps) : "");
  });
  rootEl.querySelectorAll(".dag-node").forEach((g) => {
    g.addEventListener("click", () => {
      const uid = g.dataset.uid;
      const idx = parseInt(uid.split("-").pop(), 10);
      const nidx = parseInt(g.dataset.nidx, 10);
      const n = findings[idx].dag_trace.nodes[nidx];
      const insp = rootEl.querySelector("#insp-" + uid);
      if (insp && n) {
        insp.innerHTML = "<b>" + escHtml(n.label) + "</b> (" + escHtml(n.op) + ", i" + n.width
          + ")<br/>Baseline: " + escHtml(n.base_str) + " [" + n.base_bits + " bits]"
          + "<br/>Deployed: " + escHtml(n.dep_str) + " [" + n.dep_bits + " bits, delta "
          + (n.delta_bits >= 0 ? "+" : "") + n.delta_bits + "]";
      }
    });
  });
  rootEl.querySelectorAll(".wi-rng, .wi-aln").forEach((el) => {
    const uid = el.dataset.uid;
    const idx = parseInt(uid.split("-").pop(), 10);
    const update = () => {
      const f = findings[idx];
      const ob = f.obligation || {};
      const rng = rootEl.querySelector('.wi-rng[data-uid="' + uid + '"]');
      const aln = rootEl.querySelector('.wi-aln[data-uid="' + uid + '"]');
      const lbl = rootEl.querySelector("#wval-" + uid);
      const vBox = rootEl.querySelector("#wi-verdict-" + uid);
      if (!rng || !aln || !vBox) return;
      const umax = parseInt(rng.value, 10);
      const align = parseInt(aln.value, 10);
      if (lbl) lbl.textContent = String(umax);
      let safe = false;
      if (ob.kind === "ge_limit" && typeof ob.limit === "number") safe = umax < ob.limit;
      else if (ob.kind === "misaligned" && ob.align) safe = align >= ob.align;
      else if (ob.kind === "eq_zero") safe = false;
      vBox.innerHTML = safe
        ? '<span class="ok"><b>PROVEN SAFE</b> under exported assumption</span>'
        : '<span class="err"><b>ALARM REMAINS</b> — tighten precondition</span>';
    };
    el.addEventListener("input", update);
    el.addEventListener("change", update);
    update();
  });
  rootEl.querySelectorAll(".wi-exp").forEach((btn) => {
    btn.addEventListener("click", () => {
      const uid = btn.dataset.uid;
      const idx = parseInt(uid.split("-").pop(), 10);
      const f = findings[idx];
      const leaf = f.dag_trace.nodes.find((n) => n.status === "leaf");
      const rng = rootEl.querySelector('.wi-rng[data-uid="' + uid + '"]');
      const aln = rootEl.querySelector('.wi-aln[data-uid="' + uid + '"]');
      const payload = {};
      payload[f.function] = {};
      payload[f.function][leaf.label] = {
        umin: 0,
        umax: parseInt(rng.value, 10),
        align: parseInt(aln.value, 10),
      };
      downloadAssumptions(payload);
    });
  });
  rootEl.querySelectorAll(".sw-sel").forEach((sel) => {
    const uid = sel.dataset.uid;
    const idx = parseInt(uid.split("-").pop(), 10);
    const f = findings[idx];
    const fnSw = (sweeps || []).filter((s) => s.function === f.function);
    const updateSw = () => {
      const sw = fnSw[parseInt(sel.value, 10)];
      const box = rootEl.querySelector("#sw-res-" + uid);
      if (sw && box) {
        box.innerHTML = sw.alarms === 0
          ? '<span class="ok"><b>PROVEN SAFE</b> (0 alarms in real StaticAnalyzer run)</span>'
          : '<span class="err"><b>ALARM REMAINS</b> (' + sw.alarms + " alarm(s) in real run)</span>";
      }
    };
    sel.addEventListener("change", updateSw);
    updateSw();
  });
  rootEl.querySelectorAll(".sw-exp").forEach((btn) => {
    btn.addEventListener("click", () => {
      const uid = btn.dataset.uid;
      const idx = parseInt(uid.split("-").pop(), 10);
      const f = findings[idx];
      const fnSw = (sweeps || []).filter((s) => s.function === f.function);
      const sel = rootEl.querySelector('.sw-sel[data-uid="' + uid + '"]');
      const sw = fnSw[parseInt(sel.value, 10)];
      if (sw) downloadAssumptions(sw.assumptions);
    });
  });
}

function renderClustersHtml(findings) {
  const groups = {};
  findings.forEach((f) => {
    const pk = (f.dag_trace && f.dag_trace.pattern_key) || f.rule_id;
    if (!groups[pk]) groups[pk] = [];
    groups[pk].push(f);
  });
  return Object.keys(groups).map((pk) => {
    const arr = groups[pk];
    const alarms = arr.filter((x) => x.status === "alarm").length;
    const rows = arr.map((x) => {
      const st = x.status === "alarm" ? '<span class="err">ALARM</span>' : '<span class="ok">SAFE</span>';
      return "<tr><td>" + st + "</td><td>" + escHtml(x.function) + ":" + x.line_no + "</td><td>"
        + escHtml(x.rule_id) + "</td><td>" + escHtml(x.abstract_value) + "</td></tr>";
    }).join("");
    return '<div class="cluster-card"><div class="card-hdr">'
      + '<span class="rule-pill">Pattern: ' + escHtml(pk) + "</span>"
      + '<span class="loc">' + arr.length + " site(s) · " + alarms + " alarm(s)</span></div>"
      + '<table class="cluster-tbl"><thead><tr><th>Status</th><th>Site</th><th>Rule</th>'
      + "<th>Abstract State</th></tr></thead><tbody>" + rows + "</tbody></table></div>";
  }).join("");
}
"""


def _render_finding_card_html(
    f: SafetyFinding,
    category: str,
    badge_label: str,
    badge_cls: str,
    slot_idx: int,
) -> str:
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
    if f.counterexample:
        inputs = f.counterexample.get("inputs", {})
        assigns = (
            ", ".join(f"{k} = {v}" for k, v in inputs.items())
            if isinstance(inputs, dict) and inputs
            else f"val = {f.counterexample.get('checked_value', '?')}"
        )
        viol = str(f.counterexample.get("violation", ""))
        meta_rows.append(
            f'<div class="meta-row cex"><span class="meta-k">BITWUZLA CEX</span>'
            f'<span class="meta-v">{html.escape(assigns)} -> {html.escape(viol)}</span></div>'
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
        f'<div id="vis-slot-{slot_idx}"></div>'
        f"</article>"
    )


def export_html_report(
    result_or_report: PipelineResult | AnalysisReport,
    *,
    bug_report: AnalysisReport | None = None,
    title: str = "Scalpel · Static Analysis & Proof-Witness Report",
    whatif_sweeps: list[dict[str, Any]] | None = None,
) -> str:
    """Generate a zero-dependency, self-contained 5-technique interactive HTML report."""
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
    vis_findings: list[dict[str, Any]] = []

    for f in deployed.findings:
        idx = len(vis_findings)
        if f.status == "alarm":
            cards_html.append(_render_finding_card_html(f, "alarm", "ALARM", "badge-err", idx))
            vis_findings.append(f.to_dict())
        elif f.alarm_key() in eliminated_keys:
            cards_html.append(
                _render_finding_card_html(f, "discharged", "PROVEN SAFE", "badge-ok", idx)
            )
            vis_findings.append(f.to_dict())
        elif f.status == "safe":
            cards_html.append(
                _render_finding_card_html(f, "safe", "SAFE (BASELINE)", "badge-base", idx)
            )
            vis_findings.append(f.to_dict())

    bug_count = 0
    if bug_report is not None:
        for bf in bug_report.alarms:
            bug_count += 1
            idx = len(vis_findings)
            cards_html.append(
                _render_finding_card_html(bf, "truebug", "TRUE BUG CAUGHT", "badge-err", idx)
            )
            vis_findings.append(bf.to_dict())

    safe_total = len(deployed.safe_checks)
    alarm_total = len(deployed.alarms)
    sub_hdr = (
        f"Baseline alarms: {base_alarms} -> {alarm_total} · {tbl_summary}"
        if is_pipeline
        else tbl_summary
    )
    bug_tab = (
        f'<button class="tab" data-filter="truebug">True Bugs ({bug_count})</button>'
        if bug_report is not None
        else ""
    )
    bug_lbl = "Real Bugs Preserved (true_bugs.c)" if bug_report is not None else "Active Alarms"
    findings_json = json.dumps(vis_findings).replace("</", "<\\/")
    sweeps_json = json.dumps(whatif_sweeps or []).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>{VIS_5TECH_CSS}</style>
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
      <div class="stat-lbl">{bug_lbl}</div>
    </div>
  </div>
  <div class="tabs">
    <button class="tab active" data-filter="all">All ({len(cards_html)})</button>
    <button class="tab" data-filter="discharged">Discharged FPs ({elim_count})</button>
    <button class="tab" data-filter="alarm">Active Alarms ({alarm_total})</button>
    <button class="tab" data-filter="safe">Baseline Safe ({safe_total - elim_count})</button>
    {bug_tab}
    <button class="tab" data-filter="clusters">Pattern Clusters (Technique 5)</button>
  </div>
  <div id="cards-root">{"".join(cards_html)}</div>
  <div id="clusters-root" style="display:none;"></div>
</div>
<script>
{VIS_5TECH_JS}
const FINDINGS = {findings_json};
const SWEEPS = {sweeps_json};
const cardsRoot = document.getElementById("cards-root");
const clustersRoot = document.getElementById("clusters-root");
mountVisInteractive(cardsRoot, FINDINGS, SWEEPS);
clustersRoot.innerHTML = renderClustersHtml(FINDINGS);
document.querySelectorAll(".tab").forEach((btn) => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const f = btn.dataset.filter;
    if (f === "clusters") {{
      cardsRoot.style.display = "none";
      clustersRoot.style.display = "block";
    }} else {{
      clustersRoot.style.display = "none";
      cardsRoot.style.display = "block";
      cardsRoot.querySelectorAll(".finding-card").forEach((c) => {{
        c.style.display = (f === "all" || c.dataset.cat === f) ? "block" : "none";
      }});
    }}
  }});
}});
</script>
</body>
</html>
"""
