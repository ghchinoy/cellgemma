// CellGemma for Biologists & Researchers — Printable Typst Companion
// Compiled with: typst compile --root . docs/BIOLOGIST_START_HERE.typ docs/BIOLOGIST_START_HERE.pdf

#set document(
  title: "CellGemma for Biologists & Researchers: Practical Start-Here Guide",
  author: "ghchinoy/cellgemma",
)

#set page(
  paper: "us-letter",
  margin: (top: 0.75in, bottom: 0.75in, left: 0.75in, right: 0.75in),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: luma(110))
      CellGemma (`google/cellgemma-e4b`) — Practical Guide for Biologists & Researchers
      #h(1fr)
      `ghchinoy/cellgemma`
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + luma(210))
    ]
  },
  footer: context [
    #line(length: 100%, stroke: 0.4pt + luma(210))
    #v(-4pt)
    #set text(size: 8.5pt, fill: luma(110))
    Research Use Only — *in silico* hypotheses requiring wet-lab validation
    #h(1fr)
    Page #counter(page).display("1 of 1", both: true)
  ],
)

#set text(
  font: ("New Computer Modern", "Helvetica Neue", "Arial"),
  size: 9.8pt,
  fill: rgb("#1e293b"),
)
#set par(leading: 0.62em, justify: true)

#show heading.where(level: 1): it => [
  #v(10pt)
  #set text(size: 13pt, weight: "bold", fill: rgb("#0f172a"))
  #it.body
  #v(-5pt)
  #line(length: 100%, stroke: 0.8pt + rgb("#cbd5e1"))
  #v(4pt)
]

#show heading.where(level: 2): it => [
  #v(8pt)
  #set text(size: 10.8pt, weight: "bold", fill: rgb("#1e3a8a"))
  #it.body
  #v(2pt)
]

#show raw.where(block: false): it => box(
  fill: rgb("#f1f5f9"),
  inset: (x: 3pt, y: 1pt),
  radius: 2pt,
  text(font: ("Menlo", "DejaVu Sans Mono"), size: 8.5pt, fill: rgb("#0f172a"), it),
)

#show raw.where(block: true): it => block(
  width: 100%,
  breakable: false,
  fill: rgb("#f8fafc"),
  stroke: 0.6pt + rgb("#cbd5e1"),
  inset: 8pt,
  radius: 4pt,
  text(font: ("Menlo", "DejaVu Sans Mono"), size: 7.7pt, fill: rgb("#0f172a"), it),
)

#let callout(title, bg, border, accent, body) = block(
  width: 100%,
  breakable: false,
  fill: bg,
  stroke: (left: 3pt + border, rest: 0.5pt + border.lighten(55%)),
  inset: 9pt,
  radius: (right: 4pt),
  [
    #set par(justify: false)
    #text(weight: "bold", fill: accent, size: 9.5pt)[#title]
    #v(2pt)
    #body
  ],
)

// --- Title Banner ---
#block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: 0.8pt + rgb("#cbd5e1"),
  inset: 14pt,
  radius: 6pt,
  [
    #text(size: 18pt, weight: "bold", fill: rgb("#0f172a"))[
      CellGemma for Biologists & Researchers
    ]
    #v(2pt)
    #text(size: 11pt, fill: rgb("#334155"))[
      A Plain-English Companion to Google DeepMind's `google/cellgemma-e4b` (Apache 2.0)
    ]
    #v(6pt)
    #set text(size: 8.5pt, fill: rgb("#475569"))
    *Repository:* `github.com/ghchinoy/cellgemma` #h(12pt)
    *Model:* `google/cellgemma-e4b` (Gemma 4 E4B) #h(12pt)
    *No GPU programming required*
  ],
)

#v(4pt)

= 1. What CellGemma Actually Does (in Plain Biology)

*CellGemma* (`google/cellgemma-e4b`) is an *in silico* perturbation predictor: you provide the baseline transcriptional state of an unperturbed human cell (or pseudobulk population) plus a perturbation—a small-molecule drug, a CRISPR knockdown/activation, a cytokine, or a clinical treatment—and it predicts *which genes move up or down and by how much*.

Unlike general-purpose chatbots, *CellGemma is strictly non-conversational*. It operates as a two-stage assay simulator:

#v(4pt)
#align(center)[
  #grid(
    columns: (1fr, auto, 1fr, auto, 1fr, auto, 1fr),
    align: horizon + center,
    gutter: 4pt,
    box(fill: rgb("#eff6ff"), stroke: 0.8pt + rgb("#3b82f6"), inset: 6pt, radius: 4pt)[
      #text(size: 8pt, weight: "bold", fill: rgb("#1e3a8a"))[Inputs]\
      #text(size: 7.4pt)[Control top-1,000 genes + Mean Global baseline + Drug SMILES or Gene KG]
    ],
    text(size: 11pt, weight: "bold", fill: rgb("#64748b"))[→],
    box(fill: rgb("#ecfdf5"), stroke: 0.8pt + rgb("#10b981"), inset: 6pt, radius: 4pt)[
      #text(size: 8pt, weight: "bold", fill: rgb("#065f46"))[Stage 1: CellGemma]\
      #text(size: 7.4pt)[Predicts ranked residual DEGs (`+GENE` / `-GENE`), largest shift first]
    ],
    text(size: 11pt, weight: "bold", fill: rgb("#64748b"))[→],
    box(fill: rgb("#fffbeb"), stroke: 0.8pt + rgb("#f59e0b"), inset: 6pt, radius: 4pt)[
      #text(size: 8pt, weight: "bold", fill: rgb("#92400e"))[Stage 2: Decoder]\
      #text(size: 7.4pt)[Dataset-matched MLP (≈12 KB) reconstructs continuous LFC (≈5 ms)]
    ],
    text(size: 11pt, weight: "bold", fill: rgb("#64748b"))[→],
    box(fill: rgb("#faf5ff"), stroke: 0.8pt + rgb("#8b5cf6"), inset: 6pt, radius: 4pt)[
      #text(size: 8pt, weight: "bold", fill: rgb("#5b21b6"))[Biology]\
      #text(size: 7.4pt)[Residual DEGs + `predicted_lfc` → Enrichr / Pathway grounding]
    ],
  )
]
#v(4pt)

== Why Two Stages (and What "Residual" Means)
In high-throughput perturbation screens, many genes move in the same generic direction regardless of which compound or guide RNA you apply (cell-cycle slowdown, ribosomal/translation shifts, generic stress). CellGemma explicitly separates the two effects:

$ "predicted_lfc" = underbrace("mean_global_delta", "shared across the whole dataset") + underbrace("residual_delta", "specific to YOUR perturbation") $

- *Stage 1 (`google/cellgemma-e4b`)* predicts only the *perturbation-specific residual* as an interleaved ranked list (`+H1-0 -MDM2 +AREG -CA12 ...`), ordered from largest predicted shift downward.
- *Stage 2 (`ExpressionDecoder`)* is a lightweight (≈12 KB) dataset-specific MLP that converts Stage 1 ranks + baseline expression into continuous post-perturbation expression and log-fold change (`predicted_lfc`) across all ≈18,000–20,000 genes in ≈5 ms (even in pure NumPy without PyTorch).

#pagebreak()
= 2. Which Decoder Fits My Experiment? (And Realistic Accuracy)

CellGemma pairs one shared Stage 1 language model with *13 dataset-specific Stage 2 decoders* (`decoders/<name>/`). The table below translates Google DeepMind's official 32-split benchmark (`Pearson` $Delta$ between predicted and observed deltas) into practical guidance:

#show table: set par(justify: false)
#set table(
  stroke: 0.4pt + rgb("#cbd5e1"),
  inset: 5pt,
  fill: (_, y) => if y == 0 { rgb("#f1f5f9") } else if calc.odd(y) { white } else { rgb("#f8fafc") },
)

#text(size: 8.3pt)[
#table(
  columns: (1.5fr, 1.0fr, 1.4fr, 0.9fr, 1.4fr),
  [*Biological Question*], [*Decoder*], [*Perturbation Input*], [*Official Pearson $Delta$*], [*Practical Reliability*],
  [Cancer cell-line drug screen (scRNA-seq)], [`tahoe`, `emeraldbay`, `sciplex`], [`Drug name`, PubChem `SMILES`, `Concentration` (`0.5 uM`)], [`0.56–0.76` (`tahoe`)], [*Strongest drug regime (`tahoe`).* Cleanly separates mechanisms.],
  [Bulk chemical screen (LINCS L1000)], [`l1000`], [`Drug name`, `SMILES`, `Concentration`], [`0.34–0.38` (`0.15` cell)], [*Moderate.* Never mix bulk `l1000` with scRNA-seq decoders.],
  [Single-gene CRISPRi knockdown], [`k562`, `hepg2`, `jurkat`, `rpe1`], [`Gene knockdown:` + `kg_sentences.json`], [`0.45–0.61`], [*Strong* in matched cell lines (`rpe1` `0.61`, `hepg2` `0.57`).],
  [Combinatorial CRISPRa (dual genes)], [`norman` (K562)], [Two consecutive `kg_sentences.json` entries], [`0.49–0.74`], [*Strong* for K562 genetic interaction hypotheses.],
  [Human ESC CRISPR knockdown], [`vcc`], [`Gene knockdown:` + `kg_sentences.json`], [`0.16`], [*Exploratory only*—high noise on unseen perturbations.],
  [PBMC cytokine stimulation], [`dong`, `parse`], [Cytokine symbol (e.g., `IFNG`) + `kg_sentences.json`], [`0.47–0.56` (`dong`), `0.16–0.30` (`parse`)], [*Moderate to strong* (`dong`); treat unseen `parse` cautiously.],
  [Tumor microenvironment clinical therapies], [`tisch`], [Plain-text clinical treatment name], [`0.28` cross / `0.53` within], [*Within-study hypothesis generation only*; weak cross-study transfer.],
)
]

#v(4pt)
#callout(
  "When NOT to Use CellGemma (Out-of-Scope Guardrails)",
  rgb("#fef2f2"),
  rgb("#dc2626"),
  rgb("#991b1b"),
  [
    - *Non-human species (mouse, zebrafish, yeast):* The extended vocabulary (≈20K whole-gene tokens) and training corpora are human protein-coding HGNC symbols.
    - *Cross-assay decoder transfer:* Never apply a single-cell decoder (`tahoe`) to bulk RNA-seq (`l1000`) or differently normalized counts without retraining a matched Stage 2 decoder.
    - *Clinical or wet-lab replacement:* Predictions are *in silico* statistical hypotheses requiring independent experimental validation.
  ],
)

#pagebreak()
= 3. Bring Your Own Single-Cell Data (`AnnData .h5ad` or CSV)

To test your own unperturbed control cells, preprocess them identically to training: *pseudobulk raw UMI counts → uppercase human protein-coding HGNC symbols → library-size normalize → `log1p`*.

```python
import json, numpy as np, anndata as ad
from huggingface_hub import hf_hub_download

MODEL_ID, DATASET = "google/cellgemma-e4b", "tahoe"
mean_deltas = json.loads(open(hf_hub_download(MODEL_ID, f"decoders/{DATASET}/mean_delta_global.json")).read())
decoder_genes = list(mean_deltas.keys())

adata = ad.read_h5ad("my_control_cells.h5ad")
X = adata.layers["counts"] if "counts" in adata.layers else adata.X
X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
pseudobulk = X.astype(np.float64).sum(axis=0)
norm_log1p = np.log1p(pseudobulk / pseudobulk.sum() * 1e4).astype(np.float32)

var_lookup = {g.upper(): i for i, g in enumerate(adata.var_names)}
assert sum(g in var_lookup for g in decoder_genes) >= 5000, "Use uppercase HGNC symbols (not ENSG...)"

ctrl_expr = np.array([norm_log1p[var_lookup[g]] if g in var_lookup else 0.0 for g in decoder_genes], np.float32)
baseline = np.maximum(0.0, ctrl_expr + np.array([mean_deltas[g] for g in decoder_genes], np.float32))

top_1000 = lambda v: " ".join(decoder_genes[i] for i in np.flatnonzero(v > 0)[np.argsort(-v[v > 0])[:1000]])
source_str, mean_global_str = top_1000(ctrl_expr), top_1000(baseline)
```

*Five-point sanity checklist:* (1) Use raw UMI counts—do not double-`log1p` already normalized data. (2) Map Ensembl IDs (`ENSG...`) to uppercase HGNC symbols (`TP53`, `MYC`). (3) Fetch drug SMILES programmatically from PubChem (or validate proprietary structures offline) and canonicalize to RDKit aromatic SMILES—never guess from LLM memory. (4) Use `kg_sentences.json` entries for CRISPR/cytokines—never bare gene names. (5) Wrap prompts verbatim with `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` and `add_special_tokens=False`.

= 4. Single Run vs. Replicate Consensus (`temperature=0.7`)

Official CellGemma evaluation uses stochastic sampling (`temperature=0.7`), so individual runs vary slightly on lower-ranked genes. For *exploratory previews*, a single run (`n=1`) is fine—always label it as unreplicated. For *lead-hit ranking or publication figures*, run *5–10 computational technical replicates* (`temperature=0.7`, distinct seeds) and aggregate *mean `predicted_lfc`*, *std `predicted_lfc`*, and *gene recurrence frequency* (`>= 50%` across replicates).

= 5. Avoiding the `mean_global_delta` Interpretation Trap

When comparing multiple drugs on the same control cell, *always inspect Stage 1 residual genes (`+GENE` / `-GENE`) alongside Stage 2 `predicted_lfc`*. In our 4-drug Tahoe screen (`Panobinostat`, `Trametinib`, `Bortezomib`, `Doxorubicin`), Panobinostat had just `0.031` Top-50 `+GENE` Jaccard overlap against the other three drugs—cleanly separating mechanisms—yet genome-wide `predicted_lfc` still correlated at `r = 0.48–0.81` because all four share the same `mean_global_delta`. Run Enrichr pathway enrichment on *Stage 1 drug-specific residual genes* to isolate mechanism of action, and use *Stage 2 `predicted_lfc`* for quantitative magnitude plots.

#pagebreak()
= 6. Cloud vs. Local Apple Silicon: Speed, RAM & Privacy

Keeping unpublished RNA-seq profiles and proprietary compound structures on local hardware is both private and substantially faster than cloud Colab (`$0` cloud cost, zero 180s MCP timeouts):

#figure(
  image("../examples/outputs/local_vs_colab_comparison.png", width: 88%),
  caption: [Measured decode throughput, memory footprint, and biological ranking fidelity vs. Colab L4 `bfloat16` on Tahoe Cell 0 + Panobinostat `0.5 uM` (`4,128` prompt tokens, greedy).],
)

#text(size: 7.8pt)[
#table(
  columns: (1.7fr, 1.0fr, 0.9fr, 1.0fr, 1.5fr),
  inset: 3.8pt,
  [*Hardware & Runtime*], [*Peak Memory*], [*512-tok Wall*], [*10× 1,024 Consensus*], [*Best Fit*],
  [Colab T4 (4-bit NF4, `bf16` compute)], [`10.9 GB` VRAM], [`~98s` (`5.2 tok/s`)], [`~33 min`], [Free cloud; `+GENE` top-10 drift (`4/10`)],
  [Colab L4 (Native `bfloat16`)], [`15.2 GB` VRAM], [`49.1s` (`10.4 tok/s`)], [`~16.4 min`], [Zero-install cloud reference],
  [Apple M5 — LiteRT-LM INT8 (`Metal GPU + FLOAT32`)], [*`2.6 GiB`* phys], [`33.9s` (`20.0 tok/s`)], [`~4.5 min` (cloned)], [*8–16 GB / air-gapped laptops* (`ρ=0.995`, `$0`)],
  [Apple M5 — Stock `mlx-lm` 8-bit (`g64`)], [`8.3 GiB` phys], [`30.5s` (`18.9 tok/s`)], [`~9.1 min`], [*Best on 16 GB Macs* (`ρ=0.996–0.998`, `$0`)],
  [Apple M5 (32 GB) — `cellgemma-mlx-tuned` (`bf16` + compact)], [`16.0–19.0 GiB`], [*`20.8s`* (`24.6 tok/s`)], [*`63.5s`* (`161 tok/s`)], [*Best on 32 GB Macs* (100% lossless, `512/512` exact)],
  [Apple M3 Max (64 GB) — `cellgemma-mlx-tuned` (`bf16` + compact)], [`~20+ GiB`], [`~8s` (`66.9 tok/s`)], [*`26.5s`* (`386 tok/s`)], [*High-throughput 100+ compound screens*],
)
]

#v(2pt)
#callout(
  "Where to Go Next",
  rgb("#eff6ff"),
  rgb("#2563eb"),
  rgb("#1e40af"),
  [
    #set text(size: 8.6pt)
    - *Zero-code preview (30s):* Official CellGemma Hugging Face Space (`huggingface.co/spaces/google/cellgemma`)
    - *One-click Colab 4-drug + CRISPR notebook:* `notebooks/cellgemma_hello_world.ipynb`
    - *16 GB Mac local 8-bit MLX & 8–16 GB air-gapped screening:* `scripts/local_cellgemma_bench.py`, `scripts/offline_grounding.py`, & `docs/LITERT_SPIKE.md`
    - *32–64 GB Mac 10× consensus & screening:* `github.com/chrispatil/cellgemma-mlx-tuned`
    - *Offline interactive HTML report (zero install):* `examples/outputs/cellgemma_sample_report.html` (`scripts/render_report.py`)
    - *AI-Agent-assisted screening & Enrichr grounding:* `skills/cellgemma-analyst/SKILL.md`
  ],
)
