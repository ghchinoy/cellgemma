# Programmatic Gene & Pathway Grounding Reference

Never interpret CellGemma's `+GENE` / `-GENE` or `predicted_lfc` outputs purely from LLM memory. Run programmatic enrichment and gene annotation inside Colab to anchor every biological claim in curated databases.

---

## 1. Critical Methodological Rule: Total `predicted_lfc` vs. Drug-Specific `residual_delta`

In CellGemma's two-stage architecture:

```text
predicted_lfc = predicted_expr - ctrl_expr
              = (baseline + residual_delta) - ctrl_expr
              = mean_global_delta + residual_delta
```

Because `mean_global_delta` is shared across **every** perturbation in a dataset:
- Running enrichment on raw `predicted_lfc` reflects the **combined** net post-perturbation state (often dominated by shared housekeeping/ribosomal shifts across all compounds).
- Running enrichment on **drug-specific `residual_delta`** (or the Stage 1 `+GENE` / `-GENE` lists directly) isolates **compound-specific Mechanism of Action (MoA)**.

**Best practice:** Run enrichment on drug-specific `residual_delta` (Stage 1 `+GENE` / `-GENE`) for MoA comparison, and report total `predicted_lfc` when evaluating net expression level of a specific target marker (e.g., a surface antigen).

---

## 2. Automated Pathway Enrichment via `gseapy` / Enrichr

Install once in Colab (`pip install -q gseapy`), then query curated human libraries (`MSigDB_Hallmark_2020`, `GO_Biological_Process_2023`, `Reactome_2022`):

```python
import gseapy as gp
import pandas as pd

def run_enrichr_grounding(
    up_genes: list[str],
    down_genes: list[str],
    gene_sets: list[str] | None = None,
    top_n: int = 5,
) -> pd.DataFrame:
    if gene_sets is None:
        gene_sets = ["MSigDB_Hallmark_2020", "GO_Biological_Process_2023"]
    rows = []
    for direction, glist in (("up", up_genes), ("down", down_genes)):
        if len(glist) < 5:
            continue
        enr = gp.enrichr(
            gene_list=glist,
            gene_sets=gene_sets,
            organism="human",
            outdir=None,
            no_plot=True,
        )
        for _, r in enr.results.sort_values("Adjusted P-value").head(top_n).iterrows():
            rows.append({
                "direction": direction,
                "library": r["Gene_set"],
                "term": r["Term"],
                "overlap": r["Overlap"],
                "adj_p_value": float(r["Adjusted P-value"]),
                "combined_score": round(float(r["Combined Score"]), 2),
                "genes": r["Genes"],
            })
    return pd.DataFrame(rows)
```

---

## 3. Lightweight Single-Gene Annotation via MyGene.info (Zero Extra Packages)

When summarizing individual top hits (e.g., Top 10 `+GENE` / `-GENE`), fetch authoritative HGNC names and summaries directly from MyGene.info instead of guessing from memory:

```python
import json, urllib.request

def annotate_genes_mygene(symbols: list[str]) -> list[dict]:
    req = urllib.request.Request(
        "https://mygene.info/v3/query",
        data=json.dumps({"q": symbols, "scopes": "symbol", "species": "human", "fields": "symbol,name,summary"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        hits = json.loads(resp.read().decode())
    seen, out = set(), []
    for h in hits:
        sym = h.get("symbol") or h.get("query")
        if sym in seen or h.get("notfound"):
            continue
        seen.add(sym)
        out.append({"symbol": sym, "name": h.get("name", ""), "summary": (h.get("summary") or "")[:240]})
    return out
```

---

## 4. Mandatory Reporting Caveat

Include this warning verbatim (or equivalent clear language) at the bottom of every biological report:

> **Research Use Only (*In Silico* Hypothesis):** All transcriptional shifts and pathway enrichments above are statistical predictions from `google/cellgemma-e4b` trained on public perturbation screens. They are *in silico* hypotheses for experimental prioritization only—not wet-lab proof and not for clinical or medical decision-making.
