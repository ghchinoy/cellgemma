# CellGemma for Biologists & Researchers: Start Here

> A plain-English companion to [Google DeepMind's official CellGemma documentation](https://gemma.ai/models/cellgemma/inference/) and [Hugging Face model card](https://huggingface.co/google/cellgemma-e4b). No GPU programming or LLM background required.  
> **Prefer a printable lab handout?** Download the 4-page [**Printable PDF (`BIOLOGIST_START_HERE.pdf`)**](BIOLOGIST_START_HERE.pdf) (compiled via Typst from [`BIOLOGIST_START_HERE.typ`](BIOLOGIST_START_HERE.typ)).

---

## 1. What CellGemma Actually Does (in Plain Biology)

**CellGemma (`google/cellgemma-e4b`)** is an *in silico* perturbation predictor: you show it the baseline transcriptional state of an unperturbed human cell (or pseudobulk population) plus a perturbation—a small-molecule drug, a CRISPR knockdown/activation, a cytokine, or a clinical treatment—and it predicts **which genes will move up or down and by how much**.

Unlike ChatGPT or Gemini, **CellGemma is not a chatbot**. You cannot ask it open-ended questions. Instead, it works like a specialized **two-stage assay simulator**:

```mermaid
flowchart LR
  Ctrl["Your Control Cell<br/>(Top 1,000 expressed<br/>human HGNC genes)"] --> Prompt["Structured Prompt<br/>+ Perturbation Metadata<br/>(Drug SMILES or Gene KG)"]
  Mean["Dataset Mean Shift<br/>(mean_delta_global.json)<br/>Generic assay response"] --> Prompt
  Prompt --> S1["Stage 1: CellGemma LM<br/>Predicts ranked residual DEGs<br/>+GENE (up) / -GENE (down)"]
  S1 --> S2["Stage 2: ExpressionDecoder<br/>Dataset-matched MLP (~12 KB)<br/>Reconstructs continuous LFC"]
  S2 --> Bio["Biological Interpretation<br/>Residual DEGs + predicted_lfc<br/>→ Enrichr / Pathway Analysis"]
```

### Why Two Stages (and What "Residual" Means)
In almost any high-throughput perturbation screen, many genes move in the same generic direction regardless of which drug or guide RNA you apply (cell-cycle slowdown, ribosomal/translation shifts, generic stress). CellGemma splits the response in two:

```text
predicted_lfc  =  mean_global_delta                  +  residual_delta
                  (shared across the whole dataset)     (specific to YOUR perturbation)
```

- **Stage 1 (`google/cellgemma-e4b`)** predicts only the **perturbation-specific residual** as an interleaved ranked list (`+H1-0 -MDM2 +AREG -CA12 ...`), ordered from **largest predicted shift downward**.
- **Stage 2 (`ExpressionDecoder`)** is a tiny (~12 KB), dataset-specific neural network that converts that ranked gene list + your control expression into continuous post-perturbation expression and log-fold change (`predicted_lfc`) across all ~18,000–20,000 genes in a few milliseconds.

---

## 2. Which Decoder Fits My Experiment? (And How Much Should I Trust It?)

CellGemma uses one shared Stage 1 model across all biology, paired with **13 dataset-specific Stage 2 decoders** (`decoders/<name>/`). Picking the right decoder—and knowing how accurately CellGemma generalizes in that domain—is the single most important experimental design step.

The table below translates [Google DeepMind's official 32-split benchmark table](https://huggingface.co/google/cellgemma-e4b#benchmark-results) (`Pearson Δ` between predicted and observed perturbation deltas) into practical guidance:

| Your Biological Question | Recommended Decoder | Perturbation Input Format | Official `Pearson Δ` (Unseen Perturbation → Unseen Pert./Cell) | Practical Reliability |
| :--- | :--- | :--- | :---: | :--- |
| **Cancer cell-line drug screen (scRNA-seq)** | `tahoe` *(primary)*, `emeraldbay`, `sciplex` | `Drug name`, PubChem-verified `SMILES`, `Concentration` with units (`0.5 uM`) | `0.56` → `0.76` (`tahoe`)<br>`0.25–0.28` → `0.23–0.48` (`emeraldbay`/`sciplex`) | **Strongest small-molecule regime (`tahoe`).** Cleanly separates distinct drug mechanisms (e.g., HDACi vs. MEKi vs. proteasomei). |
| **Bulk chemical screen (LINCS L1000)** | `l1000` | `Drug name`, `SMILES`, `Concentration` | `0.34` → `0.38` (`0.15` unseen cell line) | **Moderate.** Never mix `l1000` (bulk) with single-cell decoders. |
| **Single-gene CRISPRi knockdown** | `k562`, `hepg2`, `jurkat`, `rpe1` (Nadig/Replogle) | `Gene knockdown:` + entry from `kg_sentences.json` | `0.45–0.61` (`rpe1` `0.61`, `hepg2` `0.57`, `k562`/`jurkat` `0.45`) | **Strong** in matched cell lines; good for target prioritization and pathway sanity checks. |
| **Combinatorial CRISPRa (dual genes)** | `norman` (K562) | Two consecutive `Gene knockdown:` / perturbation entries from `kg_sentences.json` | `0.49` (1 unseen) → `0.55` (both unseen) → `0.74` (both seen) | **Strong** for K562 genetic interaction hypotheses. |
| **Human ESC CRISPR knockdown** | `vcc` (Virtual Cell Challenge) | `Gene knockdown:` + `kg_sentences.json` | `0.16` | **Exploratory only**—high noise on unseen perturbations. |
| **PBMC cytokine stimulation** | `dong` *(higher signal)*, `parse` (10M PBMC) | Cytokine HGNC symbol (e.g., `IFNG`) + `kg_sentences.json` | `0.47` → `0.56` (`dong`)<br>`0.16` → `0.30` (`parse`) | **Moderate to strong** (`dong`); treat unseen `parse` cytokines cautiously. |
| **Tumor microenvironment clinical therapies** | `tisch` (TISCH2) | Plain-text clinical treatment name | `0.28` (cross-study) → `0.53` (within-study) | **Within-study hypothesis generation only**; weak cross-study transfer. |

> [!WARNING]
> **When NOT to Use CellGemma (Out-of-Scope Guardrails):**
> - **Non-human species (mouse, zebrafish, yeast):** The extended vocabulary (~20K whole-gene tokens) and training corpora are human protein-coding HGNC symbols.
> - **Cross-assay decoder transfer:** Do not apply a single-cell decoder (`tahoe`) to bulk RNA-seq (`l1000`) or differently normalized counts—retrain a matched Stage 2 decoder on a small calibration set first.
> - **Clinical decisions or wet-lab replacement:** CellGemma outputs are *in silico* statistical hypotheses. Always validate candidate targets, biomarkers, or drug-repurposing leads experimentally.

---

## 3. Bring Your Own Single-Cell Data (`AnnData .h5ad` or CSV)

To test your own unperturbed control cells (instead of the bundled `controls_sample.json`), your input must match CellGemma's training preprocessing: **pseudobulk raw UMI counts → subset to human protein-coding HGNC symbols → library-size normalize → `log1p`**.

```python
import json
import numpy as np
import anndata as ad  # pip install anndata
from huggingface_hub import hf_hub_download

MODEL_ID = "google/cellgemma-e4b"
DATASET = "tahoe"  # pick the decoder matching your assay

# 1. Load the decoder's exact gene universe and mean-shift vector
mean_deltas = json.loads(
    open(hf_hub_download(MODEL_ID, f"decoders/{DATASET}/mean_delta_global.json")).read()
)
decoder_genes = list(mean_deltas.keys())  # uppercase HGNC symbols

# 2. Load your unperturbed control cells (raw UMI counts in adata.X or adata.layers["counts"])
adata = ad.read_h5ad("my_control_cells.h5ad")
X_counts = adata.layers["counts"] if "counts" in adata.layers else adata.X
if hasattr(X_counts, "toarray"):
    X_counts = X_counts.toarray()

# 3. Pseudobulk across control cells (sum raw UMI counts), normalize to 10,000 UMIs, and log1p
pseudobulk = np.asarray(X_counts, dtype=np.float64).sum(axis=0)
total_umi = pseudobulk.sum()
if total_umi <= 0:
    raise ValueError("Control pseudobulk has zero counts.")
norm_log1p = np.log1p(pseudobulk / total_umi * 1e4).astype(np.float32)

# 4. Align to the decoder's uppercase HGNC gene list
var_lookup = {g.upper(): i for i, g in enumerate(adata.var_names)}
matched = sum(1 for g in decoder_genes if g in var_lookup)
print(f"Matched {matched:,} / {len(decoder_genes):,} decoder genes.")
if matched < 5000:
    raise ValueError(
        "Too few genes matched! Check that adata.var_names uses uppercase HGNC symbols "
        "(e.g., TP53, MYC), not Ensembl IDs (ENSG...) or mouse symbols."
    )

ctrl_expr = np.array(
    [norm_log1p[var_lookup[g]] if g in var_lookup else 0.0 for g in decoder_genes],
    dtype=np.float32,
)
mean_vec = np.array([mean_deltas[g] for g in decoder_genes], dtype=np.float32)
baseline = np.maximum(0.0, ctrl_expr + mean_vec)

# 5. Format the top 1,000 non-zero genes for Source: and Mean Global prediction:
def top_1000_str(vec: np.ndarray, genes: list[str]) -> str:
    nz = np.flatnonzero(vec > 0)
    order = nz[np.argsort(-vec[nz])[:1000]]
    return " ".join(genes[i] for i in order)

source_str = top_1000_str(ctrl_expr, decoder_genes)
mean_global_str = top_1000_str(baseline, decoder_genes)
```

### Five-Point Input Sanity Checklist
1. **Raw counts, not pre-logged data:** If `X_counts.max() < 20` and values are non-integers, your `.h5ad` is probably already `log1p`-normalized—do not `log1p` it a second time.
2. **Uppercase HGNC symbols:** Convert Ensembl IDs (`ENSG00000141510`) to HGNC symbols (`TP53`) before aligning (e.g., via MyGene.info or BioMart).
3. **Never guess drug SMILES (and canonicalize aromaticity):** Always fetch canonical/isomeric SMILES programmatically from PubChem—and canonicalize PubChem's Kekulé output to RDKit aromatic SMILES (or validate proprietary structures offline with [`scripts/offline_grounding.py`](../scripts/offline_grounding.py) so pre-patent compounds never leave your machine; see [`skills/cellgemma-analyst/references/prompt_schema.md`](../skills/cellgemma-analyst/references/prompt_schema.md#a-small-molecule-drugs-tahoe-sciplex-emeraldbay-l1000)).
4. **Never pass a bare gene name for CRISPR or cytokines:** Always pull the gene's functional sentence from `kg_sentences.json` bundled in `google/cellgemma-e4b`.
5. **Keep the exact prompt wrapper:** Wrap with `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` and tokenize with `add_special_tokens=False`.

---

## 4. From a Single Run to Replicate Consensus (`temperature=0.7`)

Google DeepMind's official evaluation protocol uses stochastic sampling (`do_sample=True, temperature=0.7`), which means **two runs of the exact same prompt will vary slightly**, especially among lower-ranked genes.

For exploratory checks, a single run (or greedy decoding `temperature=0.0` for deterministic reproducibility) is fine. For **lead-hit ranking or publication figures**, run **5–10 computational technical replicates** at `temperature=0.7` (as DeepMind did in its prospective UPenn CAR T screen) and aggregate both **mean predicted LFC** and **gene recurrence frequency** (how many of the $N$ replicates called that gene):

```python
from collections import Counter
import numpy as np

def aggregate_replicates(rep_up_lists, rep_down_lists, rep_lfc_vectors, genes):
    """Aggregate N stochastic T=0.7 CellGemma runs into a consensus table."""
    n_reps = len(rep_lfc_vectors)
    lfc_mat = np.stack(rep_lfc_vectors, axis=0)  # shape: (N, n_genes)
    mean_lfc = lfc_mat.mean(axis=0)
    std_lfc = lfc_mat.std(axis=0)
    up_freq = Counter(g for rep in rep_up_lists for g in set(rep))
    down_freq = Counter(g for rep in rep_down_lists for g in set(rep))

    consensus = []
    for idx, g in enumerate(genes):
        freq_up = up_freq[g] / n_reps
        freq_dn = down_freq[g] / n_reps
        if freq_up >= 0.5 or freq_dn >= 0.5:
            consensus.append({
                "gene": g,
                "mean_lfc": float(mean_lfc[idx]),
                "std_lfc": float(std_lfc[idx]),
                "freq_up": freq_up,
                "freq_down": freq_dn,
            })
    return sorted(consensus, key=lambda r: abs(r["mean_lfc"]), reverse=True)
```

- **Running 10× replicates on a 32–64 GB Apple Silicon Mac?** Check out [`chrispatil/cellgemma-mlx-tuned`](https://github.com/chrispatil/cellgemma-mlx-tuned), a biologist-directed MLX engine that batches all 10 replicates behind a single prompt prefill in lossless `bfloat16` (**`63.5s`** in `19.0 GiB` physical RAM on our 32 GB M5; `26.5–29.9s` on 64 GB M3 Max).
- **Running on a 16 GB Mac?** Use stock `mlx-lm` in **8-bit (`g64`, `7.68 GiB` disk, `8.31 GiB` RAM)**—it runs nearly 2× faster than Colab L4 with L4-equivalent biological fidelity (`ρ = 0.996–0.998`; see [`docs/FIELD_GUIDE.md#3b-local-apple-silicon-mlx-vs-cloud-colab-colab-mcp`](FIELD_GUIDE.md#3b-local-apple-silicon-mlx-vs-cloud-colab-colab-mcp)).

---

## 5. Interpreting Outputs: Avoiding the `mean_global_delta` Trap

When comparing multiple drugs or perturbations on the same control cell, **always inspect Stage 1 residual genes (`+GENE` / `-GENE`) alongside Stage 2 `predicted_lfc`**.

In our 4-drug virtual screen on Tahoe Cell 0 ([`docs/FIELD_GUIDE.md#rung-3--4-drug-mini-virtual-screen--automated-enrichr-grounding`](FIELD_GUIDE.md#rung-3--4-drug-mini-virtual-screen--automated-enrichr-grounding)):
- **Panobinostat** (HDACi), **Trametinib** (MEK1/2i), **Bortezomib** (proteasomei), and **Doxorubicin** (Topo II / DNA damage) had only **`0.031` Top-50 `+GENE` Jaccard overlap** between Panobinostat and the other three drugs—cleanly separating mechanisms of action.
- Yet their genome-wide `predicted_lfc` vectors still correlated at `r = 0.48–0.81`, and `Cytoplasmic Translation (GO:0002181)` topped upregulated enrichment for all four—**purely because all four share the same `mean_global_delta`!**

**Practical rule:** Run pathway enrichment (`gseapy`/Enrichr against `MSigDB_Hallmark_2020` and `GO_Biological_Process_2023`, see [`skills/cellgemma-analyst/references/enrichment.md`](../skills/cellgemma-analyst/references/enrichment.md)) on **Stage 1 drug-specific `+GENE` and `-GENE` lists** to isolate mechanism of action, and use **Stage 2 `predicted_lfc`** for continuous magnitude comparisons and volcano/heatmap plots.

---

## 6. Choose Where to Go Next

| Goal | Best Resource |
| :--- | :--- |
| **Try CellGemma in 30 seconds with zero code** | [Official CellGemma Hugging Face Space](https://huggingface.co/spaces/google/cellgemma) |
| **Run an end-to-end 4-drug screen + CRISPR knockdown in Colab** | [`notebooks/cellgemma_hello_world.ipynb`](../notebooks/cellgemma_hello_world.ipynb) |
| **Run privately on your own 16 GB Mac (`$0` cloud, MLX 8-bit)** | [`scripts/local_cellgemma_bench.py`](../scripts/local_cellgemma_bench.py) & [`docs/FIELD_GUIDE.md`](FIELD_GUIDE.md#3b-local-apple-silicon-mlx-vs-cloud-colab-colab-mcp) |
| **Screen pre-patent compounds 100% air-gapped (even on 8–16 GB laptops)** | [`docs/OFFLINE_AGENT_SPIKE.md`](OFFLINE_AGENT_SPIKE.md), [`scripts/offline_grounding.py`](../scripts/offline_grounding.py) & [`docs/LITERT_SPIKE.md`](LITERT_SPIKE.md) *(zero cloud, zero PubChem/Enrichr egress, `2.59 GiB` RAM LiteRT-LM)* |
| **Run 10× consensus or 100-drug screens on a 32–64 GB Mac** | [`chrispatil/cellgemma-mlx-tuned`](https://github.com/chrispatil/cellgemma-mlx-tuned) *(measured on 32 GB M5: `63.5s` for 10× 1,024 tok)* |
| **Inspect an interactive offline HTML report (no install, double-click in browser)** | [`examples/outputs/cellgemma_sample_report.html`](../examples/outputs/cellgemma_sample_report.html) *(generated by [`scripts/render_report.py`](../scripts/render_report.py))* |
| **Have an AI coding agent run screens & Enrichr grounding for you** | [`skills/cellgemma-analyst/SKILL.md`](../skills/cellgemma-analyst/SKILL.md) |
