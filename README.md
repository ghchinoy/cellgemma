# CellGemma + `colab-mcp` Field Guide, Hello World Notebook & Analyst Skill

A hands-on, empirically verified repository for running Google DeepMind's open biological foundation model [**CellGemma (`google/cellgemma-e4b`)**](https://huggingface.co/google/cellgemma-e4b) on Google Colab via [**`googlecolab/colab-mcp`**](https://github.com/googlecolab/colab-mcp) (Session Proxy mode), plus a portable Agent Skill that turns any MCP-capable coding agent into a disciplined **CellGemma Analyst**.

---

## What's Inside

| Artifact | Path | Purpose |
| :--- | :--- | :--- |
| **Field Guide & Run Log** | [`docs/FIELD_GUIDE.md`](docs/FIELD_GUIDE.md) | Real observed L4 vs. T4 benchmarks, 8 `colab-mcp` Session Proxy friction points & fixes, the T4 `float16` collapse trap, L4 static-cache overhead, and Rungs 1–3 + CRISPR walkthroughs. |
| **Runnable Colab Notebook** | [`notebooks/cellgemma_hello_world.ipynb`](notebooks/cellgemma_hello_world.ipynb) | Self-contained 3-rung notebook (Stage 1 smoke test → Stage 2 `ExpressionDecoder` LFC → 4-drug virtual screen + Enrichr pathway grounding, plus a bonus `k562` CRISPR `MYC` knockdown cell) with auto L4/T4 precision config. |
| **CellGemma Analyst Skill** | [`skills/cellgemma-analyst/SKILL.md`](skills/cellgemma-analyst/SKILL.md) | Portable Agent Skill (+ [`references/`](skills/cellgemma-analyst/references/)) enforcing CellGemma's strict Gemma 4 prompt schema, PubChem SMILES checks, timeout hygiene, and programmatic pathway grounding. |
| **Real Run Outputs** | [`examples/outputs/`](examples/outputs/) | Committed PNG plots, top-gene LFC CSVs, Enrichr pathway tables, and L4 vs. T4 JSON fidelity diffs captured live from Colab. |

> **Official Google Resources:** Want to explore CellGemma with zero code first, or read the minimal upstream reference? Try the interactive [CellGemma Hugging Face Space](https://huggingface.co/spaces/google/cellgemma), the [Official CellGemma Inference Guide](https://gemma.ai/models/cellgemma/inference/), or Google's starter [`cellgemma-inference.ipynb`](https://colab.research.google.com/github/google-gemma/docs/blob/main/docs/notebooks/cellgemma-inference.ipynb). This repository builds directly on that spec with live L4 vs. T4 quantization benchmarks, multi-drug screening + Enrichr pathway grounding, and `colab-mcp` agent workflows.

---

## Headline Benchmarks (Observed Live)

Evaluated on `google/cellgemma-e4b` (Tahoe Control Cell `95_006_105-lib_1873`, Panobinostat `0.5 µM`, `prompt_tokens = 4,128`, PyTorch `2.14.1+cu130`, `transformers 5.24.0`):

| Colab GPU & Precision | Load Alloc / Peak VRAM | Decode Speed | Status & Notes |
| :--- | :---: | :---: | :--- |
| **NVIDIA L4 (22 GB) — Native `bfloat16`** | `14.40 GB` / `15.15 GB` | **`10.3–10.4 tok/s`** | **Recommended.** ~50s for 512 tokens (~256 top DEGs). |
| **Tesla T4 (15 GB) — 4-bit NF4 (`bfloat16` compute)** | `8.92 GB` / `10.86 GB` | **`5.23 tok/s`** | **Free-tier viable.** High `-GENE` fidelity (`ρ=0.934`), some `+GENE` top-10 drift (`Jaccard=0.250`). |
| **Tesla T4 (15 GB) — 4-bit NF4 (`float16` compute)** | `8.91 GB` / `10.86 GB` | `6.08 tok/s` | **Broken — Do Not Use.** Gemma 4 overflows `float16` and silently emits `<pad>` tokens (`0` genes). |

Stage 2 `ExpressionDecoder` (`decoders/tahoe/` and `decoders/k562/`) reconstructs all **18K–20K genes in `27–28 ms`**. On L4 (`attn=sdpa`), stick with default dynamic KV caching (`9.7–10.4 tok/s`); `cache_implementation="static"` triggers a ~150s cold `torch._inductor` compile on L4.

---

## Previews: Small-Molecule Screen & CRISPR Knockdown

### 1. 4-Drug Mini Virtual Screen (`tahoe` Cell 0, `0.5 µM`)

Sweeping **Panobinostat** (HDACi), **Trametinib** (MEK1/2i), **Bortezomib** (Proteasomei), and **Doxorubicin** (Topo II / DNA damage) with PubChem-verified SMILES cleanly separates compound mechanisms (`0.031` Top-50 `+GENE` Jaccard overlap between Panobinostat and the other three compounds):

![CellGemma 4-Drug Virtual Screen Heatmap](examples/outputs/rung3_virtual_screen_heatmap.png)

### 2. Bonus Modality: `MYC` CRISPRi Knockdown (`k562` Cell 0)

Using the exact same Stage 1 weights with `kg_sentences.json["MYC"]` and `decoders/k562/` (`51.38s` / `9.97 tok/s` on L4), CellGemma predicts textbook erythroid differentiation (**`Heme Metabolism` up, `adj p = 1.37e-20`**: `GYPB`, `ALAS2`, `HBZ`) alongside collapse of **`Cytoplasmic Translation` (`adj p = 2.10e-87`)** and direct `MYC` targets (`SRM`, `PAICS`, `NPM1`) — see [`examples/outputs/bonus_k562_myc_knockdown_lfc.png`](examples/outputs/bonus_k562_myc_knockdown_lfc.png) and [`bonus_k562_myc_knockdown.json`](examples/outputs/bonus_k562_myc_knockdown.json).

---

## Quickstart

### Option A: Open the Notebook Directly in Colab
1. Upload or open [`notebooks/cellgemma_hello_world.ipynb`](notebooks/cellgemma_hello_world.ipynb) in Google Colab.
2. Select an **L4 GPU** (recommended) or **T4 GPU** (*Runtime → Change runtime type*).
3. Click **Run all** — precision (`bfloat16` vs. 4-bit NF4 with `bfloat16` compute) is configured automatically.

### Option B: Drive CellGemma from Your Coding Agent via `colab-mcp`
1. Install `uv` and add `colab-mcp` to your MCP config (see [`docs/FIELD_GUIDE.md#2-setting-up-colab-mcp-session-proxy-mode--friction-log`](docs/FIELD_GUIDE.md#2-setting-up-colab-mcp-session-proxy-mode--friction-log)).
2. Load [`skills/cellgemma-analyst/SKILL.md`](skills/cellgemma-analyst/SKILL.md) (referenced automatically via [`AGENTS.md`](AGENTS.md)).
3. Ask your coding agent to connect via `open_colab_browser_connection` and run a virtual perturbation screen.

---

## Disclaimer & License

- **Research Use Only:** CellGemma predictions are *in silico* statistical hypotheses requiring wet-lab validation. Do not use for clinical diagnosis or medical decision-making.
- **Model License:** `google/cellgemma-e4b` is released by Google DeepMind under Apache 2.0.
