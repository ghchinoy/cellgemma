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

## 3b. Air-Gapped (`--offline`) Grounding for Pre-Patent Pharma IP

When screening proprietary compounds or unpublished patient/cell profiles where **zero network egress** is mandatory (e.g., paired with an offline [`LiteRTAgentConfig`](https://developers.google.com/edge/litert-lm/integrations/antigravity) agent on [LiteRT desktop accelerators](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/)), do **not** send gene lists to public Enrichr or MyGene.info APIs. Use [`scripts/offline_grounding.py`](../../../scripts/offline_grounding.py) against the repository's bundled static caches in [`data/offline/`](../../../data/offline/):

- **`MSigDB_Hallmark_2020.gmt`** (`43 KB`, 50 sets) & **`GO_Biological_Process_2023.gmt.gz`** (`470 KB`, 5,407 sets) — exact one-sided Fisher's exact test + Benjamini-Hochberg FDR using Python stdlib (`math.lgamma`, zero SciPy required).
- **`hgnc_approved_symbols.tsv.gz`** (`533 KB`, 45,633 approved human symbols) — local HGNC gene name, locus group, and Ensembl ID annotation.

```bash
# Verify offline Fisher/BH & HGNC parity against committed Enrichr baselines (zero network):
python3 scripts/offline_grounding.py --verify-baselines

# Run air-gapped enrichment or HGNC lookup on Stage 1 residual genes:
python3 scripts/offline_grounding.py --enrich "ERO1A,CA12,WSB1,ANXA2,IGFBP3,GBE1,SERPINE1,BHLHE40,NDRG1" --top-n 5
python3 scripts/offline_grounding.py --lookup-genes "H1-0,DHRS2,MDM2,MYC"
```

---

## 4. Mandatory Reporting Caveat

Include this warning verbatim (or equivalent clear language) at the bottom of every biological report:

> **Research Use Only (*In Silico* Hypothesis):** All transcriptional shifts and pathway enrichments above are statistical predictions from `google/cellgemma-e4b` trained on public perturbation screens. They are *in silico* hypotheses for experimental prioritization only—not wet-lab proof and not for clinical or medical decision-making.
