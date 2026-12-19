# CellGemma for Technologists & Engineers: Understanding the Biology & Partnership

> A plain-English guide for software engineers, ML practitioners, and AI-agent builders who want to partner effectively with biologists using Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b).  
> **Coming from the biology side instead?** Start with [`docs/BIOLOGIST_START_HERE.md`](BIOLOGIST_START_HERE.md) ([Printable PDF](BIOLOGIST_START_HERE.pdf)).

---

## 1. "You Are Here": Where CellGemma Sits in Biology & Drug Discovery

If you come from software or ML, think of CellGemma as an ***in silico* unit test / simulator for human cells**—not a clinical diagnostic tool and not a chatbot. You feed it a baseline snapshot of an unperturbed human cell plus a proposed experimental "poke" (a drug, a gene knockdown, or an immune signal), and it predicts **which genes shift up or down specifically because of that poke**.

In the standard biotech and drug-discovery lifecycle, CellGemma sits strictly in **Stages 1–2 (Pre-Wet-Lab Discovery & Triage)**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/you_are_here_pipeline-dark.webp">
  <img alt="Where CellGemma Sits in Biology and Drug Discovery (You Are Here)" src="diagrams/you_are_here_pipeline-light.webp">
</picture>

*Source: [`diagrams/you_are_here_pipeline.dot`](diagrams/you_are_here_pipeline.dot) (rendered with Lustrous Graphviz).*

### Why This Solves a Real Funnel Problem
Running a single-cell perturbation screen in a wet lab across 300 candidate drugs or 1,000 CRISPR gene targets takes weeks and tens of thousands of dollars. CellGemma lets research teams **triage hundreds of unpublished hypotheses privately on a laptop** so they spend wet-lab time and budget on the top 10–20 most promising candidates.

---

## 2. Beyond Cancer: Where Else CellGemma Applies

Google DeepMind's launch blog highlighted **CAR T cancer immunotherapy**, and oncology screens are the largest slice of CellGemma's training data—but cancer is **not** the only domain it covers:

| Biological Domain | Pretrained Decoders | Concrete Questions CellGemma Helps Answer |
| :--- | :--- | :--- |
| **Oncology & Immunotherapy** | `tahoe`, `sciplex`, `emeraldbay`, `l1000`, `tisch` | Which candidate small molecules trigger an intended pathway (e.g., HDAC vs. MEK vs. proteasome inhibition) without off-target stress? How might tumor microenvironment treatments shift expression? |
| **Immunology & Cytokine Signaling** | `dong`, `parse` *(human PBMCs)* | How do human peripheral blood immune cells respond to cytokines like IFN-γ (`IFNG`) or combinatorial cytokine stimulation? Relevant to autoimmune disease, inflammation, and immune modulation. |
| **Functional Genomics & Gene Interactions** | `k562`, `hepg2`, `jurkat`, `rpe1`, `norman` | What happens when you silence (`CRISPRi`) or activate (`CRISPRa`) a gene—or a **pair of genes simultaneously** (`norman`)—across liver (`HepG2`), T-cell (`Jurkat`), retinal (`RPE1`), or leukemia (`K562`) lines? |
| **Stem Cell & Developmental Biology** | `vcc` *(human ESCs)* | Exploratory hypothesis generation for CRISPR knockdowns in human embryonic stem cells *(note: higher noise on unseen perturbations, `Pearson Δ ≈ 0.16`)*. |

> **Hard Boundary (Clinical Care):** CellGemma is strictly a **preclinical research** model (*"Not for Clinical Use"*). Downstream clinical reasoning, EHR workflows, and medical imaging under clinician oversight belong to separate clinical AI models (such as **MedGemma 2**), never CellGemma.

---

## 3. The Biology Rosetta Stone for Engineers

If you are helping a biologist set up CellGemma, these eight terms come up immediately:

| Biology / Assay Term | Engineering Equivalent / Plain-English Meaning | Why It Matters in Code |
| :--- | :--- | :--- |
| **SMILES** *(e.g., `Cc1[nH]c2...`)* | A 1-line ASCII string serializing a molecule's atoms, bonds, and stereochemistry—like compact JSON for a chemical graph. | **Never let an LLM guess a SMILES string.** Fetch via PubChem REST API (or offline CSV) and **canonicalize PubChem's Kekulé output to RDKit aromatic SMILES** (`scripts/offline_grounding.py`) to avoid a 7-token shift against CellGemma's training corpus. |
| **`ExpressionDecoder`** | A tiny (~12 KB) dataset-specific calibration MLP that converts Stage 1's *ranked gene list* into actual continuous numbers (`predicted_lfc`). | Different lab assays measure gene expression on different scales (`tahoe` single-cell vs. `l1000` bulk). Always match the decoder to the assay; never mix bulk and single-cell decoders. |
| **`AnnData` (`.h5ad`)** | The standard HDF5-backed Python dataframe for single-cell RNA-seq (`cells × genes` count matrix + metadata). | Biologists hand you `.h5ad` files from Scanpy/Seurat. See `docs/BIOLOGIST_START_HERE.md` for the exact `.h5ad` → prompt preprocessing recipe. |
| **Pseudobulk & `log1p`** | Summing raw transcript counts (`UMIs`) across a group of control cells, normalizing library size to 10,000, and taking `log(1 + x)`. | Prevents single-cell dropout noise and matches CellGemma's training preprocessing. Never `log1p` data that was already normalized! |
| **`mean_global_delta` vs. `residual_delta`** | `assay_background + drug_specific_signal = total_change`. | Every drug in a screen triggers some shared background stress (`mean_global_delta`). Always compare compounds by their Stage 1 **`residual_delta`** (`+GENE`/`-GENE`), not just raw `predicted_lfc`. |
| **HGNC vs. Ensembl IDs** | Human-readable gene symbols (`TP53`, `MYC`, `H1-0`) vs. database IDs (`ENSG00000141510`). | CellGemma's extended 282K vocabulary expects **uppercase HGNC symbols**. If an `.h5ad` file uses `ENSG...` IDs, map them first. |
| **CRISPRi / CRISPRa** | Turning a target gene **down** (interference/knockdown) or **up** (activation) using guide RNAs. | CellGemma expects `Gene knockdown:` + the gene's functional sentence from `kg_sentences.json`—never a bare gene symbol. |
| **Computational Technical Replicates** | Running the same prompt **5–10 times** at `temperature=0.7` and averaging LFC + counting how often each gene recurs. | Mirrors wet-lab triplicates. Single `T=0.7` runs are fine for quick previews (`exploratory`), but lead-hit ranking requires `5–10×` consensus. |

---

## 4. Who Uses This? Professions & CUJs (SOC-2018)

When scoping features, UIs, or agent workflows, four core scientific roles benefit directly from CellGemma:

| SOC-2018 Occupation | Primary Jobs-to-Be-Done (CUJs) |
| :--- | :--- |
| **`19-1021` — Biochemists & Biophysicists** | *In silico* compound & dose triage, Mechanism-of-Action (MoA) profiling, screening proprietary SMILES structures privately on-device. |
| **`19-1029` — Biological Scientists** *(Molecular/Cellular Biologists, Geneticists, Bioinformaticians)* | Single and dual-gene CRISPR target prioritization, cytokine/immune pathway modeling, simulating custom `.h5ad` control populations. |
| **`19-1042` — Medical Scientists** *(Translational Researchers & Pharmacologists)* | Biomarker hypothesis generation, tumor microenvironment exploration, Enrichr/MSigDB pathway grounding. |
| **`19-4021` — Biological Technicians** | Pre-assay panel design—narrowing which 8–20 marker genes to order qPCR primers for, or which doses/cell lines to plate first. |

---

## 5. How Biologists Work Today — and How Our Repo Integrates

Biologists already have a mature day-to-day tool stack:
- **Single-cell analysis:** **Scanpy** (Python `.h5ad`), **Seurat** (R), and **CellxGene**.
- **Pathway & literature grounding:** **Enrichr**, **GSEA / MSigDB**, **Reactome**, **UniProt**, **STRING**, and **PubChem / ChEMBL**.
- **Hit tables & Electronic Lab Notebooks (ELNs):** **Excel**, **GraphPad Prism**, **Spotfire**, commercial ELNs like **Benchling** (which now offers an [official Benchling MCP Server](https://help.benchling.com/hc/en-us/articles/40342713479437-Configure-Benchling-s-MCP-Server-for-other-MCP-clients)), and open-source ELNs/LIMS widely used in academic labs such as [**eLabFTW**](https://www.elabftw.net/) and [**openBIS**](https://openbis.ch/).

The goal is not to build a walled-off engineering pipeline that keeps biologists dependent on a developer for every run. The technologist bootstraps the local runtime and skill guardrails, then mentors the biology team so they can drive the agent workflow themselves and produce **standardized, zero-friction bench artifacts**—or, for agent-enabled labs, **direct MCP / REST API logging into the ELN** (e.g., running `cellgemma-analyst` locally on Apple Silicon via `mlx-lm` or `chrispatil/cellgemma-mlx-tuned`, then having the coding agent push the summary, CSVs, and *in silico* caveats into Benchling via its MCP server or into eLabFTW/openBIS via their APIs):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/technologist_biologist_handoff-dark.webp">
  <img alt="Technologist and Biologist Enablement and Bench Workflow" src="diagrams/technologist_biologist_handoff-light.webp">
</picture>

*Source: [`diagrams/technologist_biologist_handoff.dot`](diagrams/technologist_biologist_handoff.dot) (rendered with Lustrous Graphviz).*

1. **`ranked_degs.csv` / `.tsv`:** `gene, direction, mean_lfc, std_lfc, residual_delta, recurrence_freq, baseline_expr, predicted_expr` — opens directly in **Excel, Prism, Spotfire, or Benchling**.
2. **`pathway_enrichment.csv`:** Enrichr `MSigDB_Hallmark` and `GO_Biological_Process` terms (`term, overlap, adj_p_value, genes`) — drops straight into lab-meeting slides.
3. **`predicted.h5ad` (`AnnData`):** Predicted post-perturbation expression matrix for bioinformaticians loading CellGemma outputs into **Scanpy / Seurat / CellxGene** alongside real sequencing runs.
4. **Self-Contained Offline HTML Reports ([`scripts/render_report.py`](../scripts/render_report.py)):** Single-file interactive views (Waterfall/Scatter/Residual-vs-LFC SVG charts, gene search, LFC slider, 4-drug heatmap, Enrichr pathways, and one-click CSV/TSV export) that scientists can double-click locally or attach to Benchling/eLabFTW without uploading proprietary data to a cloud server—see the committed [`57 KB` sample report](../examples/outputs/cellgemma_sample_report.html).

---

## 6. Four Habits for Strong Technologist ↔ Biologist Partnerships

1. **Practice mutual apprenticeship and domain humility:** Show up as a *senior technologist and junior biologist*, and enable your partner to become a *senior biologist and junior technologist*. A fast pipeline does not solve biology—evaluating control validity, pathway plausibility, and wet-lab trade-offs belongs to the subject-matter experts. Work yourself out of being a bottleneck so biologists can drive the agent workflow directly.
2. **Hide the ML footguns, surface the scientific uncertainty:** Automatically prevent `float16` collapse (on Colab T4, LiteRT-LM Metal GPU default `fp16` where `ActivationDataType.FLOAT32` is mandatory, and FP16-only NPUs like Apple Core AI ANE), duplicate `<bos>` tokens, and Kekulé-vs-aromatic SMILES drift—while being completely transparent about dataset `Pearson Δ` ranges, single-run vs. consensus variance, and why all-gene Spearman `ρ` alone can mask residual collapse.
3. **Respect data privacy by default (including 100% air-gapped IP):** Unpublished RNA-seq profiles and proprietary drug SMILES are crown-jewel IP. Running locally on Apple Silicon (`MLX 8-bit` on 16 GB Macs; `chrispatil/cellgemma-mlx-tuned` lossless `bfloat16` on 32–64 GB Macs; or **`2.59 GiB` INT8 `.litertlm` on Metal GPU `FLOAT32`** for 8–16 GB laptops) keeps everything on-device. For pre-patent air-gapped environments, pair a local conversational orchestrator via Google's [LiteRT-LM + Antigravity SDK](https://developers.google.com/edge/litert-lm/integrations/antigravity) and [LiteRT desktop accelerators](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/) (on macOS 27+, offload the `~0.5 GiB` orchestrator to **Apple Core AI ANE** with trimmed `CapabilitiesConfig` while keeping CellGemma on **Metal GPU `FLOAT32`**—`~3.2 GiB` total RAM) with our zero-egress [`scripts/offline_grounding.py`](../scripts/offline_grounding.py) toolkit ([`docs/LITERT_SPIKE.md`](LITERT_SPIKE.md) · [`docs/OFFLINE_AGENT_SPIKE.md`](OFFLINE_AGENT_SPIKE.md)).
4. **Always ground gene lists programmatically:** Never ask a general LLM to free-associate what 50 gene symbols mean—always pipe Stage 1 residual hits through Enrichr, Reactome, MyGene.info, or our local air-gapped static MSigDB/GO Fisher+BH engine (`scripts/offline_grounding.py --enrich`) first.
