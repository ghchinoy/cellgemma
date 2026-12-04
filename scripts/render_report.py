#!/usr/bin/env python3
"""Zero-dependency offline HTML report generator for CellGemma outputs.

Remixes the best biologist-facing UX idioms from Google's Official HF Space
(vanilla HTML/CSS/JS, outcome verdict strip, CSV/TSV export, Stage 1 token
transparency drawer, light/dark theme) and AI Studio's remix-cellgemma-studio
(3-mode interactive SVG chart: Waterfall / Scatter / Residual-vs-LFC, live
gene search, LFC threshold slider, Stage 1->2 decomposition card, and Enrichr
pathway bars), plus our multi-drug comparison heatmap.

100% offline, zero external CDN/JS/npm dependencies, safe for unpublished data.

Usage:
    python3 scripts/render_report.py \
        --degs-csv examples/outputs/rung2_panobinostat_top_degs.csv \
        --stage1-json examples/outputs/rung1_l4_bf16.json \
        --screen-lfc-csv examples/outputs/rung3_signature_lfc.csv \
        --screen-summary-json examples/outputs/rung3_screen_summary.json \
        --enrichment-csv examples/outputs/rung3_enrichment.csv \
        --output examples/outputs/cellgemma_sample_report.html
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any


def load_degs_csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row: dict[str, Any] = {
                "gene": r["gene"].strip().upper(),
                "ctrl_expr": round(float(r.get("ctrl_expr", 0.0)), 4),
                "mean_global_baseline": round(float(r.get("mean_global_baseline", 0.0)), 4),
                "residual_delta": round(float(r.get("residual_delta", 0.0)), 4),
                "predicted_expr": round(float(r.get("predicted_expr", 0.0)), 4),
                "predicted_lfc": round(float(r.get("predicted_lfc", 0.0)), 4),
                "direction": r.get("direction", "up" if float(r.get("predicted_lfc", 0.0)) >= 0 else "down"),
            }
            if "std_lfc" in r and r["std_lfc"] != "":
                row["std_lfc"] = round(float(r["std_lfc"]), 4)
            if "recurrence_freq" in r and r["recurrence_freq"] != "":
                row["recurrence_freq"] = round(float(r["recurrence_freq"]), 3)
            rows.append(row)
    return rows


def load_screen_lfc_csv(path: Path) -> dict[str, Any]:
    drugs: list[str] = []
    genes: list[str] = []
    matrix: list[list[float]] = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        drugs = [c for c in (reader.fieldnames or []) if c != "gene"]
        for r in reader:
            genes.append(r["gene"].strip().upper())
            matrix.append([round(float(r[d]), 4) for d in drugs])
    return {"drugs": drugs, "genes": genes, "matrix": matrix}


def load_enrichment_csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "drug": r.get("drug", ""),
                "moa": r.get("moa", ""),
                "direction": r.get("direction", ""),
                "library": r.get("library", ""),
                "term": r.get("term", ""),
                "overlap": r.get("overlap", ""),
                "adj_p_value": float(r.get("adj_p_value", 1.0)),
                "combined_score": round(float(r.get("combined_score", 0.0)), 2),
                "genes": [g.strip() for g in r.get("genes", "").split(";") if g.strip()],
            })
    return rows


def build_html(payload: dict[str, Any], title: str) -> str:
    safe_title = html.escape(title)
    # Prevent </script> injection inside inline JSON
    data_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #cbd5e1;
    --text: #0f172a;
    --muted: #475569;
    --primary: #1d4ed8;
    --up: #dc2626;
    --up-soft: #fef2f2;
    --down: #2563eb;
    --down-soft: #eff6ff;
    --warn-bg: #fffbeb;
    --warn-border: #d97706;
    --warn-text: #92400e;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  [data-theme="dark"] {{
    --bg: #0f172a;
    --surface: #1e293b;
    --surface-2: #0b1220;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --primary: #60a5fa;
    --up: #f87171;
    --up-soft: #3b171b;
    --down: #60a5fa;
    --down-soft: #172554;
    --warn-bg: #2e2009;
    --warn-border: #f59e0b;
    --warn-text: #fde68a;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text);
    line-height: 1.5; font-size: 14px;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 20px 18px 48px; }}
  .caveat {{
    background: var(--warn-bg); border: 1px solid var(--warn-border);
    border-left: 4px solid var(--warn-border); color: var(--warn-text);
    padding: 10px 14px; border-radius: 6px; font-size: 13px; margin-bottom: 16px;
  }}
  header {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 18px 20px; display: flex; flex-wrap: wrap; justify-content: space-between;
    gap: 14px; align-items: center; margin-bottom: 18px;
  }}
  h1 {{ margin: 0 0 4px; font-size: 20px; letter-spacing: -0.01em; }}
  .meta {{ color: var(--muted); font-size: 12.5px; display: flex; flex-wrap: wrap; gap: 10px; }}
  .badge {{
    display: inline-flex; align-items: center; padding: 2px 9px; border-radius: 999px;
    font-size: 12px; font-weight: 600; border: 1px solid var(--border); background: var(--surface-2);
  }}
  .badge-up {{ color: var(--up); background: var(--up-soft); border-color: transparent; }}
  .badge-down {{ color: var(--down); background: var(--down-soft); border-color: transparent; }}
  .badge-mode {{ color: var(--warn-text); background: var(--warn-bg); border-color: var(--warn-border); }}
  .actions {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  button {{
    cursor: pointer; border: 1px solid var(--border); background: var(--surface-2);
    color: var(--text); padding: 6px 11px; border-radius: 6px; font-size: 12.5px; font-weight: 600;
  }}
  button:hover {{ border-color: var(--primary); }}
  button.active {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
  .grid-2 {{ display: grid; grid-template-columns: 1.55fr 1fr; gap: 16px; margin-bottom: 18px; }}
  @media (max-width: 900px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px; margin-bottom: 18px;
  }}
  .card h2 {{ margin: 0 0 10px; font-size: 15.5px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .toolbar {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    padding-bottom: 10px; margin-bottom: 10px; border-bottom: 1px solid var(--border);
  }}
  input[type="search"], select {{
    padding: 5px 9px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--surface-2); color: var(--text); font-size: 12.5px;
  }}
  .slider-wrap {{ display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; color: var(--muted); }}
  svg {{ width: 100%; height: auto; display: block; }}
  .inspector-kv {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 10px 0; }}
  .kv-box {{ background: var(--surface-2); border-radius: 6px; padding: 8px 10px; }}
  .kv-label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kv-val {{ font-family: var(--mono); font-size: 14px; font-weight: 700; margin-top: 2px; }}
  .decomp-bar {{ display: flex; align-items: center; gap: 6px; font-family: var(--mono); font-size: 12px; margin: 4px 0; }}
  .decomp-track {{ flex: 1; height: 10px; background: var(--surface-2); border-radius: 99px; overflow: hidden; }}
  .decomp-fill {{ height: 100%; border-radius: 99px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ font-size: 11.5px; text-transform: uppercase; color: var(--muted); cursor: pointer; user-select: none; }}
  tr.clickable:hover {{ background: var(--surface-2); cursor: pointer; }}
  tr.selected {{ background: var(--down-soft); }}
  .mono {{ font-family: var(--mono); }}
  .table-scroll {{ max-height: 310px; overflow-y: auto; }}
  .heatmap-table td {{ text-align: center; font-family: var(--mono); font-size: 11.5px; font-weight: 600; }}
  .heatmap-table td:first-child {{ text-align: left; background: transparent !important; color: var(--text) !important; }}
  .pathway-row {{ padding: 8px 0; border-bottom: 1px solid var(--border); }}
  .pathway-head {{ display: flex; justify-content: space-between; gap: 8px; font-weight: 600; font-size: 13px; }}
  .pathway-bar-bg {{ height: 7px; background: var(--surface-2); border-radius: 99px; margin: 5px 0; overflow: hidden; }}
  .pathway-bar-fg {{ height: 100%; border-radius: 99px; }}
  .gene-pill {{
    display: inline-block; font-family: var(--mono); font-size: 11px; padding: 1px 6px;
    margin: 2px 3px 0 0; border-radius: 4px; background: var(--surface-2); border: 1px solid var(--border);
  }}
  details summary {{ cursor: pointer; font-weight: 600; font-size: 13.5px; }}
  pre.tokens {{
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 6px;
    padding: 10px; font-family: var(--mono); font-size: 11.5px; white-space: pre-wrap;
    word-break: break-word; max-height: 220px; overflow-y: auto;
  }}
  .note {{ font-size: 12.5px; color: var(--muted); margin-top: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="caveat">
    <strong>Research Use Only — In Silico Hypothesis:</strong> Predictions from Google DeepMind's
    <code>google/cellgemma-e4b</code> are statistical hypotheses requiring independent wet-lab validation.
    Do not use for clinical diagnosis or patient care. Works 100% offline — zero data leaves this browser.
  </div>

  <header>
    <div>
      <h1 id="report-title">{safe_title}</h1>
      <div class="meta" id="report-meta"></div>
    </div>
    <div class="actions">
      <span class="badge badge-up" id="pill-up">↑ — UP</span>
      <span class="badge badge-down" id="pill-down">↓ — DOWN</span>
      <button type="button" id="btn-csv">Download CSV</button>
      <button type="button" id="btn-tsv">Download TSV</button>
      <button type="button" id="btn-theme">Dark Mode</button>
    </div>
  </header>

  <div class="grid-2">
    <section class="card" style="margin-bottom:0">
      <h2>
        <span>Interactive Perturbation Chart</span>
        <span style="display:flex;gap:6px">
          <button type="button" class="mode-btn active" data-mode="waterfall">Waterfall</button>
          <button type="button" class="mode-btn" data-mode="scatter">Control vs. Predicted</button>
          <button type="button" class="mode-btn" data-mode="residual">Residual vs. LFC</button>
        </span>
      </h2>
      <div class="toolbar">
        <input type="search" id="gene-search" placeholder="Search HGNC gene (e.g. H1-0, MDM2)..." aria-label="Search HGNC gene">
        <label class="slider-wrap">
          |LFC| &ge; <span id="lfc-val" class="mono">0.00</span>
          <input type="range" id="lfc-slider" min="0" max="0.35" step="0.01" value="0">
        </label>
        <span class="note" id="filter-count" style="margin:0"></span>
      </div>
      <div id="chart-container"></div>
    </section>

    <section class="card" style="margin-bottom:0">
      <h2><span>Stage 1 → Stage 2 Gene Inspector</span><span class="badge" id="insp-dir">—</span></h2>
      <div id="inspector-body"></div>
    </section>
  </div>

  <section class="card">
    <h2><span>Ranked Differentially Expressed Genes (Click Row to Inspect)</span></h2>
    <div class="table-scroll">
      <table id="deg-table">
        <thead>
          <tr>
            <th data-sort="gene">Gene</th>
            <th data-sort="direction">Dir</th>
            <th data-sort="predicted_lfc">Predicted LFC</th>
            <th data-sort="residual_delta">Residual Δ</th>
            <th data-sort="ctrl_expr">Control Expr</th>
            <th data-sort="mean_global_baseline">Mean Baseline</th>
            <th data-sort="predicted_expr">Predicted Expr</th>
          </tr>
        </thead>
        <tbody id="deg-tbody"></tbody>
      </table>
    </div>
  </section>

  <section class="card" id="heatmap-card" style="display:none">
    <h2><span>Multi-Drug Virtual Screen Signature Heatmap (Predicted LFC)</span></h2>
    <p class="note" style="margin-top:0">
      <strong>Avoiding the <code>mean_global_delta</code> trap:</strong> Distinct drugs share the same dataset-wide
      mean-shift baseline, which inflates genome-wide LFC correlation even when Stage 1 drug-specific residual
      <code>+GENE</code> Jaccard overlap is near zero (e.g., <code>0.031</code> for Panobinostat vs. Trametinib/Bortezomib/Doxorubicin).
    </p>
    <div id="heatmap-wrap" style="overflow-x:auto"></div>
  </section>

  <section class="card" id="enrichment-card" style="display:none">
    <h2>
      <span>Programmatic Pathway Grounding (Enrichr)</span>
      <span style="display:flex;gap:8px">
        <select id="enr-drug" aria-label="Filter enrichment by drug"></select>
        <select id="enr-dir" aria-label="Filter enrichment by direction">
          <option value="all">All directions</option>
          <option value="up">Upregulated (+)</option>
          <option value="down">Downregulated (-)</option>
        </select>
      </span>
    </h2>
    <div id="enrichment-list"></div>
  </section>

  <section class="card" id="tokens-card" style="display:none">
    <details>
      <summary>Inspect Raw Stage 1 Emitted Residual Gene Tokens (Transparency Drawer)</summary>
      <p class="note" id="tokens-meta"></p>
      <pre class="tokens" id="tokens-box"></pre>
    </details>
  </section>
</div>

<script id="cellgemma-data" type="application/json">{data_json}</script>
<script>
(() => {{
  const DATA = JSON.parse(document.getElementById("cellgemma-data").textContent);
  const degs = DATA.degs || [];
  let chartMode = "waterfall";
  let selectedGene = degs.length ? degs[0].gene : "";
  let sortCol = "predicted_lfc";
  let sortAsc = false;

  // Header metadata
  const metaEl = document.getElementById("report-meta");
  const m = DATA.meta || {{}};
  const pills = [
    m.model_id ? `Model: <code>${{m.model_id}}</code>` : "",
    m.dataset ? `Decoder: <code>${{m.dataset}}</code>` : "",
    m.cell_id ? `Cell: <code>${{m.cell_id}}</code>` : "",
    m.perturbation_summary ? `Perturbation: <strong>${{m.perturbation_summary}}</strong>` : "",
    `<span class="badge badge-mode">${{m.run_mode || "Exploratory (n=1, unreplicated)"}}</span>`
  ].filter(Boolean);
  metaEl.innerHTML = pills.join(" &middot; ");

  const upCount = degs.filter(d => d.predicted_lfc >= 0).length;
  const dnCount = degs.filter(d => d.predicted_lfc < 0).length;
  document.getElementById("pill-up").textContent = `↑ ${{upCount}} UP`;
  document.getElementById("pill-down").textContent = `↓ ${{dnCount}} DOWN`;

  // Theme toggle
  const btnTheme = document.getElementById("btn-theme");
  btnTheme.addEventListener("click", () => {{
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    btnTheme.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
    renderChart();
  }});

  // CSV / TSV download
  function downloadDelimited(sep, ext) {{
    const cols = ["gene", "direction", "predicted_lfc", "residual_delta", "ctrl_expr", "mean_global_baseline", "predicted_expr"];
    const lines = [cols.join(sep)].concat(degs.map(r => cols.map(c => r[c]).join(sep)));
    const blob = new Blob([lines.join("\\n") + "\\n"], {{ type: "text/plain;charset=utf-8" }});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `cellgemma_ranked_degs.${{ext}}`;
    a.click();
    URL.revokeObjectURL(a.href);
  }}
  document.getElementById("btn-csv").addEventListener("click", () => downloadDelimited(",", "csv"));
  document.getElementById("btn-tsv").addEventListener("click", () => downloadDelimited("\\t", "tsv"));

  function filteredDegs() {{
    const q = document.getElementById("gene-search").value.trim().toUpperCase();
    const minLfc = parseFloat(document.getElementById("lfc-slider").value);
    return degs.filter(d => Math.abs(d.predicted_lfc) >= minLfc && (!q || d.gene.includes(q)));
  }}

  function cssVar(name) {{
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }}

  function renderInspector() {{
    const g = degs.find(d => d.gene === selectedGene) || degs[0];
    const body = document.getElementById("inspector-body");
    const dirEl = document.getElementById("insp-dir");
    if (!g) {{ body.innerHTML = "<p class='note'>No genes loaded.</p>"; return; }}
    const isUp = g.predicted_lfc >= 0;
    dirEl.textContent = isUp ? "↑ Upregulated" : "↓ Downregulated";
    dirEl.className = "badge " + (isUp ? "badge-up" : "badge-down");
    const meanShift = +(g.mean_global_baseline - g.ctrl_expr).toFixed(4);
    const maxScale = Math.max(g.ctrl_expr, g.mean_global_baseline, g.predicted_expr, 0.5);
    body.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:baseline">
        <strong class="mono" style="font-size:19px">${{g.gene}}</strong>
        <a href="https://www.ncbi.nlm.nih.gov/gene/?term=${{encodeURIComponent(g.gene)}}+AND+human%5Borgn%5D"
           target="_blank" rel="noopener" style="font-size:12px;color:var(--primary)">NCBI Gene ↗</a>
      </div>
      <div class="inspector-kv">
        <div class="kv-box"><div class="kv-label">Predicted LFC</div><div class="kv-val" style="color:${{isUp ? "var(--up)" : "var(--down)"}}">${{g.predicted_lfc >= 0 ? "+" : ""}}${{g.predicted_lfc.toFixed(4)}}</div></div>
        <div class="kv-box"><div class="kv-label">Stage 1 Residual Δ</div><div class="kv-val">${{g.residual_delta >= 0 ? "+" : ""}}${{g.residual_delta.toFixed(4)}}</div></div>
        <div class="kv-box"><div class="kv-label">Mean Global Shift</div><div class="kv-val">${{meanShift >= 0 ? "+" : ""}}${{meanShift.toFixed(4)}}</div></div>
        <div class="kv-box"><div class="kv-label">Predicted Expr</div><div class="kv-val">${{g.predicted_expr.toFixed(4)}}</div></div>
      </div>
      <div class="note" style="margin-bottom:6px"><strong>Expression Decomposition (log1p):</strong></div>
      <div class="decomp-bar"><span style="width:92px">Control</span><div class="decomp-track"><div class="decomp-fill" style="width:${{Math.min(100, g.ctrl_expr/maxScale*100)}}%;background:var(--muted)"></div></div><span style="width:48px;text-align:right">${{g.ctrl_expr.toFixed(3)}}</span></div>
      <div class="decomp-bar"><span style="width:92px">Mean Base</span><div class="decomp-track"><div class="decomp-fill" style="width:${{Math.min(100, g.mean_global_baseline/maxScale*100)}}%;background:#f59e0b"></div></div><span style="width:48px;text-align:right">${{g.mean_global_baseline.toFixed(3)}}</span></div>
      <div class="decomp-bar"><span style="width:92px">Predicted</span><div class="decomp-track"><div class="decomp-fill" style="width:${{Math.min(100, g.predicted_expr/maxScale*100)}}%;background:${{isUp ? "var(--up)" : "var(--down)"}}"></div></div><span style="width:48px;text-align:right">${{g.predicted_expr.toFixed(3)}}</span></div>
      <p class="note">Formula: <code>predicted_lfc = mean_global_shift (${{meanShift.toFixed(3)}}) + residual_delta (${{g.residual_delta.toFixed(3)}})</code></p>
    `;
  }}

  function renderChart() {{
    const rows = filteredDegs();
    document.getElementById("filter-count").textContent = `Showing ${{rows.length}} / ${{degs.length}} genes`;
    const container = document.getElementById("chart-container");
    const W = 680, H = 330, pL = 86, pR = 26, pT = 22, pB = 38;
    const pW = W - pL - pR, pH = H - pT - pB;
    const cText = cssVar("--text"), cMuted = cssVar("--muted"), cGrid = cssVar("--border");
    const cUp = cssVar("--up"), cDn = cssVar("--down");

    if (!rows.length) {{
      container.innerHTML = `<p class="note">No genes match the current filter.</p>`;
      return;
    }}

    let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" role="img" aria-label="CellGemma perturbation chart">`;
    if (chartMode === "waterfall") {{
      const up = rows.filter(r => r.predicted_lfc > 0).sort((a,b) => b.predicted_lfc - a.predicted_lfc).slice(0, 8);
      const dn = rows.filter(r => r.predicted_lfc < 0).sort((a,b) => a.predicted_lfc - b.predicted_lfc).slice(0, 8).reverse();
      const bars = up.concat(dn);
      const maxAbs = Math.max(...bars.map(b => Math.abs(b.predicted_lfc)), 0.1) * 1.15;
      const zeroX = pL + pW / 2;
      const rowH = pH / Math.max(bars.length, 1);
      svg += `<line x1="${{zeroX}}" y1="${{pT}}" x2="${{zeroX}}" y2="${{pT+pH}}" stroke="${{cMuted}}" stroke-width="1.2"/>`;
      bars.forEach((b, i) => {{
        const y = pT + i * rowH + 2;
        const h = Math.max(rowH - 4, 8);
        const bw = (Math.abs(b.predicted_lfc) / maxAbs) * (pW / 2);
        const x = b.predicted_lfc >= 0 ? zeroX : zeroX - bw;
        const fill = b.predicted_lfc >= 0 ? cUp : cDn;
        const stroke = b.gene === selectedGene ? cText : "none";
        svg += `<g class="bar-hit" data-gene="${{b.gene}}" style="cursor:pointer">`;
        svg += `<rect x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{bw.toFixed(1)}}" height="${{h.toFixed(1)}}" rx="3" fill="${{fill}}" stroke="${{stroke}}" stroke-width="1.5" opacity="0.9"><title>${{b.gene}}: LFC=${{b.predicted_lfc.toFixed(4)}}, Residual=${{b.residual_delta.toFixed(4)}}</title></rect>`;
        svg += `<text x="${{pL - 6}}" y="${{(y + h*0.72).toFixed(1)}}" text-anchor="end" fill="${{cText}}" font-size="10.5" font-family="monospace" font-weight="${{b.gene===selectedGene?'700':'500'}}">${{b.gene}}</text>`;
        svg += `</g>`;
      }});
      svg += `<text x="${{zeroX}}" y="${{H - 10}}" text-anchor="middle" fill="${{cMuted}}" font-size="11">Predicted Log-Fold Change (LFC) — Click any bar to inspect</text>`;
    }} else {{
      const isScatter = chartMode === "scatter";
      const xs = rows.map(r => isScatter ? r.ctrl_expr : r.predicted_lfc);
      const ys = rows.map(r => isScatter ? r.predicted_expr : r.residual_delta);
      const xMin = isScatter ? 0 : Math.min(...xs, -0.1) * 1.15;
      const xMax = Math.max(...xs, 0.1) * 1.15;
      const yMin = isScatter ? 0 : Math.min(...ys, -0.1) * 1.15;
      const yMax = Math.max(...ys, 0.1) * 1.15;
      const sx = v => pL + ((v - xMin) / (xMax - xMin || 1)) * pW;
      const sy = v => pT + pH - ((v - yMin) / (yMax - yMin || 1)) * pH;
      svg += `<rect x="${{pL}}" y="${{pT}}" width="${{pW}}" height="${{pH}}" fill="none" stroke="${{cGrid}}"/>`;
      if (isScatter) {{
        const diagMax = Math.min(xMax, yMax);
        svg += `<line x1="${{sx(0)}}" y1="${{sy(0)}}" x2="${{sx(diagMax)}}" y2="${{sy(diagMax)}}" stroke="${{cMuted}}" stroke-dasharray="4 4"/>`;
      }} else {{
        svg += `<line x1="${{sx(0)}}" y1="${{pT}}" x2="${{sx(0)}}" y2="${{pT+pH}}" stroke="${{cMuted}}" stroke-dasharray="4 4"/>`;
        svg += `<line x1="${{pL}}" y1="${{sy(0)}}" x2="${{pL+pW}}" y2="${{sy(0)}}" stroke="${{cMuted}}" stroke-dasharray="4 4"/>`;
      }}
      rows.forEach(r => {{
        const cx = sx(isScatter ? r.ctrl_expr : r.predicted_lfc);
        const cy = sy(isScatter ? r.predicted_expr : r.residual_delta);
        const sel = r.gene === selectedGene;
        const fill = r.predicted_lfc >= 0 ? cUp : cDn;
        svg += `<circle class="bar-hit" data-gene="${{r.gene}}" cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{sel ? 6.5 : 4.2}}" fill="${{fill}}" stroke="${{sel ? cText : '#fff'}}" stroke-width="${{sel ? 2 : 0.7}}" opacity="0.88" style="cursor:pointer"><title>${{r.gene}}: LFC=${{r.predicted_lfc.toFixed(4)}}, Residual=${{r.residual_delta.toFixed(4)}}</title></circle>`;
      }});
      svg += `<text x="${{pL + pW/2}}" y="${{H - 10}}" text-anchor="middle" fill="${{cMuted}}" font-size="11">${{isScatter ? "Control Expression (log1p)" : "Total Predicted LFC"}}</text>`;
      svg += `<text x="16" y="${{pT + pH/2}}" text-anchor="middle" fill="${{cMuted}}" font-size="11" transform="rotate(-90 16 ${{pT + pH/2}})">${{isScatter ? "Predicted Expression (log1p)" : "Stage 1 Residual Δ"}}</text>`;
    }}
    svg += `</svg>`;
    container.innerHTML = svg;
    container.querySelectorAll(".bar-hit").forEach(el => {{
      el.addEventListener("click", () => {{
        selectedGene = el.getAttribute("data-gene");
        renderInspector();
        renderChart();
        renderTable();
      }});
    }});
  }}

  function renderTable() {{
    const rows = filteredDegs().slice().sort((a, b) => {{
      const va = a[sortCol], vb = b[sortCol];
      if (typeof va === "string") return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      return sortAsc ? va - vb : vb - va;
    }});
    const tbody = document.getElementById("deg-tbody");
    tbody.innerHTML = rows.map(r => `
      <tr class="clickable ${{r.gene === selectedGene ? "selected" : ""}}" data-gene="${{r.gene}}">
        <td class="mono"><strong>${{r.gene}}</strong></td>
        <td><span class="badge ${{r.predicted_lfc >= 0 ? "badge-up" : "badge-down"}}">${{r.predicted_lfc >= 0 ? "UP" : "DOWN"}}</span></td>
        <td class="mono" style="color:${{r.predicted_lfc >= 0 ? "var(--up)" : "var(--down)"}}">${{r.predicted_lfc >= 0 ? "+" : ""}}${{r.predicted_lfc.toFixed(4)}}</td>
        <td class="mono">${{r.residual_delta >= 0 ? "+" : ""}}${{r.residual_delta.toFixed(4)}}</td>
        <td class="mono">${{r.ctrl_expr.toFixed(4)}}</td>
        <td class="mono">${{r.mean_global_baseline.toFixed(4)}}</td>
        <td class="mono">${{r.predicted_expr.toFixed(4)}}</td>
      </tr>
    `).join("");
    tbody.querySelectorAll("tr").forEach(tr => {{
      tr.addEventListener("click", () => {{
        selectedGene = tr.getAttribute("data-gene");
        renderInspector();
        renderChart();
        renderTable();
      }});
    }});
  }}

  // Multi-drug heatmap (optional)
  if (DATA.screen && DATA.screen.genes && DATA.screen.genes.length) {{
    document.getElementById("heatmap-card").style.display = "";
    const sc = DATA.screen;
    const flat = sc.matrix.flat();
    const maxAbs = Math.max(...flat.map(Math.abs), 0.1);
    const cellColor = v => {{
      const a = Math.min(0.85, Math.abs(v) / maxAbs);
      return v >= 0 ? `rgba(220,38,38,${{a.toFixed(2)}})` : `rgba(37,99,235,${{a.toFixed(2)}})`;
    }};
    let tbl = `<table class="heatmap-table"><thead><tr><th>Signature Gene</th>${{sc.drugs.map(d => `<th style="text-align:center">${{d}}</th>`).join("")}}</tr></thead><tbody>`;
    sc.genes.forEach((g, i) => {{
      tbl += `<tr><td class="mono"><strong>${{g}}</strong></td>`;
      sc.matrix[i].forEach(v => {{
        const darkText = Math.abs(v) / maxAbs < 0.48;
        tbl += `<td style="background:${{cellColor(v)}};color:${{darkText ? "var(--text)" : "#fff"}}">${{v >= 0 ? "+" : ""}}${{v.toFixed(3)}}</td>`;
      }});
      tbl += `</tr>`;
    }});
    tbl += `</tbody></table>`;
    document.getElementById("heatmap-wrap").innerHTML = tbl;
  }}

  // Enrichr pathways (optional)
  if (DATA.enrichment && DATA.enrichment.length) {{
    document.getElementById("enrichment-card").style.display = "";
    const drugs = ["all", ...Array.from(new Set(DATA.enrichment.map(e => e.drug)))];
    const selDrug = document.getElementById("enr-drug");
    selDrug.innerHTML = drugs.map(d => `<option value="${{d}}">${{d === "all" ? "All compounds" : d}}</option>`).join("");
    const selDir = document.getElementById("enr-dir");
    function renderEnr() {{
      const d = selDrug.value, dir = selDir.value;
      const hits = DATA.enrichment.filter(e => (d === "all" || e.drug === d) && (dir === "all" || e.direction === dir))
        .slice().sort((a,b) => a.adj_p_value - b.adj_p_value).slice(0, 20);
      const maxNegLog = Math.max(...hits.map(h => -Math.log10(Math.max(h.adj_p_value, 1e-30))), 2);
      document.getElementById("enrichment-list").innerHTML = hits.map(h => {{
        const negLog = -Math.log10(Math.max(h.adj_p_value, 1e-30));
        const pct = Math.min(100, (negLog / maxNegLog) * 100);
        const col = h.direction === "up" ? "var(--up)" : "var(--down)";
        return `<div class="pathway-row">
          <div class="pathway-head">
            <span>${{h.term}} <span class="badge">${{h.drug}}</span> <span class="badge ${{h.direction==='up'?'badge-up':'badge-down'}}">${{h.direction.toUpperCase()}}</span></span>
            <span class="mono" style="font-size:12px;color:var(--muted)">${{h.library}} &middot; ${{h.overlap}} &middot; adj p=${{h.adj_p_value.toExponential(2)}}</span>
          </div>
          <div class="pathway-bar-bg"><div class="pathway-bar-fg" style="width:${{pct.toFixed(1)}}%;background:${{col}}"></div></div>
          <div>${{h.genes.slice(0, 12).map(g => `<span class="gene-pill">${{g}}</span>`).join("")}}</div>
        </div>`;
      }}).join("") || "<p class='note'>No enriched pathways match this filter.</p>";
    }}
    selDrug.addEventListener("change", renderEnr);
    selDir.addEventListener("change", renderEnr);
    renderEnr();
  }}

  // Stage 1 raw tokens drawer (optional)
  if (DATA.stage1_tokens && DATA.stage1_tokens.length) {{
    document.getElementById("tokens-card").style.display = "";
    document.getElementById("tokens-meta").textContent =
      `Showing ${{DATA.stage1_tokens.length}} parsed Stage 1 residual gene tokens ordered from highest predicted magnitude downward.`;
    document.getElementById("tokens-box").textContent = DATA.stage1_tokens.join(" ");
  }}

  // Event listeners
  document.querySelectorAll(".mode-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      chartMode = btn.getAttribute("data-mode");
      renderChart();
    }});
  }});
  document.getElementById("gene-search").addEventListener("input", () => {{ renderChart(); renderTable(); }});
  document.getElementById("lfc-slider").addEventListener("input", e => {{
    document.getElementById("lfc-val").textContent = parseFloat(e.target.value).toFixed(2);
    renderChart();
    renderTable();
  }});
  document.querySelectorAll("#deg-table th[data-sort]").forEach(th => {{
    th.addEventListener("click", () => {{
      const col = th.getAttribute("data-sort");
      if (sortCol === col) sortAsc = !sortAsc; else {{ sortCol = col; sortAsc = col === "gene"; }}
      renderTable();
    }});
  }});

  renderInspector();
  renderChart();
  renderTable();
}})();
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile CellGemma outputs into an offline single-file HTML report.")
    ap.add_argument("--degs-csv", required=True, help="Stage 2 top DEGs CSV (e.g. rung2_panobinostat_top_degs.csv).")
    ap.add_argument("--stage1-json", default="", help="Optional Stage 1 JSON receipt for raw tokens & metadata.")
    ap.add_argument("--screen-lfc-csv", default="", help="Optional multi-drug signature LFC CSV.")
    ap.add_argument("--screen-summary-json", default="", help="Optional multi-drug screen summary JSON.")
    ap.add_argument("--enrichment-csv", default="", help="Optional Enrichr pathway enrichment CSV.")
    ap.add_argument("--title", default="CellGemma Virtual Perturbation Report", help="Report title.")
    ap.add_argument("--run-mode", default="Exploratory (n=1, unreplicated)", help="Run mode badge label.")
    ap.add_argument("--output", required=True, help="Destination standalone HTML path.")
    args = ap.parse_args()

    degs = load_degs_csv(Path(args.degs_csv))
    meta: dict[str, Any] = {"run_mode": args.run_mode}
    stage1_tokens: list[str] = []

    if args.stage1_json and Path(args.stage1_json).exists():
        s1 = json.loads(Path(args.stage1_json).read_text(encoding="utf-8"))
        meta["model_id"] = s1.get("model_id", "google/cellgemma-e4b")
        meta["dataset"] = s1.get("dataset", "")
        meta["cell_id"] = s1.get("cell_id", "")
        pert = s1.get("perturbation", "")
        if pert:
            first_line = pert.splitlines()[0].replace("Drug name:", "").strip()
            meta["perturbation_summary"] = first_line
        block = s1.get("sample_T0.7_seed42") or s1.get("greedy") or {}
        up_list = block.get("up", [])
        dn_list = block.get("down", [])
        for i in range(max(len(up_list), len(dn_list))):
            if i < len(up_list):
                stage1_tokens.append(f"+{up_list[i]}")
            if i < len(dn_list):
                stage1_tokens.append(f"-{dn_list[i]}")

    screen = load_screen_lfc_csv(Path(args.screen_lfc_csv)) if args.screen_lfc_csv and Path(args.screen_lfc_csv).exists() else None
    enrichment = load_enrichment_csv(Path(args.enrichment_csv)) if args.enrichment_csv and Path(args.enrichment_csv).exists() else []

    payload = {
        "meta": meta,
        "degs": degs,
        "screen": screen,
        "enrichment": enrichment,
        "stage1_tokens": stage1_tokens,
    }
    html_text = build_html(payload, args.title)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")
    print(f"Rendered offline HTML report -> {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
