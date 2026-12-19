# CellGemma Field Guide: Local Apple Silicon (`MLX`), Google Colab (`colab-mcp`), Biologist & Technologist Guides, and Analyst Skill

A hands-on, empirically verified companion to Google DeepMind's open biological foundation model [**CellGemma (`google/cellgemma-e4b`)**](https://huggingface.co/google/cellgemma-e4b) — covering **private local Apple Silicon inference (`mlx-lm` & `chrispatil/cellgemma-mlx-tuned`)**, **zero-install Google Colab (`L4` / free-tier `T4` via `colab-mcp`)**, **plain-English onboarding for both biologists and technologists**, an **offline interactive HTML report generator**, and a **verified Agent Skill (`skills/cellgemma-analyst`)**.

---

## New to CellGemma? Choose Your Path

| Starting Point | Best For | Where to Go |
| :--- | :--- | :--- |
| **Biologist / First-Time Researcher** | Understanding two-stage residual DEGs, picking the right decoder, preprocessing your own `.h5ad` data, and running replicate consensus | [**Biologist's Start-Here Guide**](docs/BIOLOGIST_START_HERE.md) ([Printable PDF](docs/BIOLOGIST_START_HERE.pdf)) · [Zero-Code HF Space](https://huggingface.co/spaces/google/cellgemma) |
| **Technologist / Non-Biologist Engineer** | Understanding where CellGemma fits in drug discovery, a plain-English Biology Rosetta Stone (SMILES, decoders, `.h5ad`, LFC), SOC-2018 CUJs, and lab handoffs | [**For Technologists Guide**](docs/FOR_TECHNOLOGISTS.md) |
| **Cloud GPU (Zero Local Setup)** | Running a 4-drug screen + CRISPR knockdown + Enrichr grounding in Google Colab (`L4` or free-tier `T4`) | [`notebooks/cellgemma_hello_world.ipynb`](notebooks/cellgemma_hello_world.ipynb) |
| **Local Apple Silicon (8–16 GB Mac, `$0` Cloud)** | Keeping unpublished data private at `18.9 tok/s` (`8.3 GiB` RAM, L4-equivalent `ρ=0.996–0.998`) | [`scripts/local_cellgemma_bench.py`](scripts/local_cellgemma_bench.py) · [Local MLX Benchmarks](docs/FIELD_GUIDE.md#3b-local-apple-silicon-mlx-vs-cloud-colab-colab-mcp) |
| **High-Throughput Local Screening (32–64 GB Mac)** | Batched 10× replicate consensus (`63.5s` on 32 GB M5 / `26.5s` on 64 GB M3 Max) in lossless `bfloat16` | [`chrispatil/cellgemma-mlx-tuned`](https://github.com/chrispatil/cellgemma-mlx-tuned) *(measured on M5 in [Field Guide](docs/FIELD_GUIDE.md#related-community-tooling-chrispatilcellgemma-mlx-tuned-measured-live-on-32-gb-apple-m5))* |
| **AI-Agent-Assisted Screening** | Driving Colab or local MLX with strict prompt/SMILES/Enrichr guardrails via an MCP coding agent | [`skills/cellgemma-analyst/SKILL.md`](skills/cellgemma-analyst/SKILL.md) |

---

## What's Inside

| Artifact | Path | Purpose |
| :--- | :--- | :--- |
| **Biologist's Start-Here Guide** | [`docs/BIOLOGIST_START_HERE.md`](docs/BIOLOGIST_START_HERE.md) ([PDF](docs/BIOLOGIST_START_HERE.pdf)) | Plain-English two-stage mental model, Experiment → Decoder & realistic accuracy matrix, `AnnData (.h5ad)` preprocessing cookbook, and `T=0.7` replicate consensus guide. |
| **Technologist's Biology Guide** | [`docs/FOR_TECHNOLOGISTS.md`](docs/FOR_TECHNOLOGISTS.md) | Mirror-image guide for engineers: "You Are Here" biology pipeline, Biology Rosetta Stone, beyond-cancer applicability, SOC-2018 CUJs, and bench handoff formats (`CSV`/`.h5ad`/HTML). |
| **Field Guide & Run Log** | [`docs/FIELD_GUIDE.md`](docs/FIELD_GUIDE.md) | Real observed Colab L4/T4 vs. Apple Silicon M5 (MLX) benchmarks, 8 `colab-mcp` Session Proxy friction points & fixes, the T4 `float16` collapse trap, L4 static-cache overhead, and Rungs 1–3 + CRISPR walkthroughs. |
| **LiteRT-LM Export & Accelerator Spike** | [`docs/LITERT_SPIKE.md`](docs/LITERT_SPIKE.md) | Feasibility & fidelity report for exporting `google/cellgemma-e4b` (`282K` vocab + PLE) to `.litertlm` (`7.25 GiB` INT8), Metal GPU `FLOAT32` guardrail (`19.96 tok/s`, `2.59 GiB` RAM, Stage 2 `ρ=0.9953`), CPU XNNPACK (`5.05 tok/s`), and live macOS 27.3 Apple Core AI ANE results (NO-GO for CellGemma due to `fp16` collapse; GO for `0.6 GiB` ANE orchestrator + Metal GPU `FLOAT32` simulator split). |
| **Offline Antigravity SDK Agent Spike** | [`docs/OFFLINE_AGENT_SPIKE.md`](docs/OFFLINE_AGENT_SPIKE.md) · [`scripts/offline_cellgemma_agent.py`](scripts/offline_cellgemma_agent.py) | Dual-Local-Model offline prototype (`LiteRTAgentConfig` + `gemma-4-E4B-it` at `~2.0 GiB` RAM driving isolated local CellGemma MLX subprocesses with zero cloud API keys), 3/3 core adversarial skill evals, clinical disclaimer-then-comply finding, and Kekulé-vs-aromatic SMILES catch. |
| **Air-Gapped (`--offline`) Grounding Kit** | [`scripts/offline_grounding.py`](scripts/offline_grounding.py) · [`data/offline/`](data/offline/) | Zero-egress pre-patent IP toolkit (`1.05 MB` static `MSigDB_Hallmark_2020`, `GO_Biological_Process_2023`, and `45,633` HGNC symbols): stdlib exact Fisher/BH enrichment matching Enrichr baselines + RDKit Kekulé-to-aromatic SMILES canonicalization (`exercise_cellgemma_skill.py --mode fast --offline` = `7/7 PASS`). |
| **Runnable Colab Notebook** | [`notebooks/cellgemma_hello_world.ipynb`](notebooks/cellgemma_hello_world.ipynb) | Self-contained 3-rung notebook (Stage 1 smoke test → Stage 2 `ExpressionDecoder` LFC → 4-drug virtual screen + Enrichr pathway grounding, plus a bonus `k562` CRISPR `MYC` knockdown cell) with auto L4/T4 precision config. |
| **Local Apple Silicon Harness** | [`scripts/local_cellgemma_bench.py`](scripts/local_cellgemma_bench.py) | Reproducible `mlx-lm` benchmark & L4-BF16 fidelity diff script for Apple Silicon (`BF16`, `8-bit`, `4-bit`, plus full `8,192`-token probes). |
| **CellGemma Analyst Skill** | [`skills/cellgemma-analyst/SKILL.md`](skills/cellgemma-analyst/SKILL.md) | Portable Agent Skill (+ [`references/`](skills/cellgemma-analyst/references/)) supporting both local Apple Silicon (`mlx-lm` / `cellgemma-mlx-tuned`) and Colab (`colab-mcp`), enforcing Gemma 4 prompt schema, PubChem SMILES checks, replicate consensus, and programmatic pathway grounding. |
| **Skill Testing & Evaluation** | [`docs/EVALUATING_THE_SKILL.md`](docs/EVALUATING_THE_SKILL.md) · [`scripts/exercise_cellgemma_skill.py`](scripts/exercise_cellgemma_skill.py) | 4-layer local skill verification harness (`--mode fast` / `--mode full`, `8/8 PASS` on M5 with zero PyTorch) and adversarial behavioral prompt suite for testing scientific Agent Skills. |
| **Offline HTML Report Generator** | [`scripts/render_report.py`](scripts/render_report.py) · [Sample Report (`57 KB` HTML)](examples/outputs/cellgemma_sample_report.html) | Zero-dependency Python script compiling CellGemma CSV/JSON outputs into a single offline interactive HTML report (Waterfall/Scatter/Residual-vs-LFC SVG charts, gene search, LFC slider, Stage 1→2 inspector, 4-drug heatmap, Enrichr pathways, and CSV/TSV export). |
| **Real Run Outputs** | [`examples/outputs/`](examples/outputs/) | Committed PNG plots, top-gene LFC CSVs, Enrichr pathway tables, offline HTML report, and Colab vs. M5 MLX JSON fidelity receipts. |

> **Official Google Resources:** Want to explore CellGemma with zero code first, or read the minimal upstream references? Try the interactive [CellGemma Hugging Face Space](https://huggingface.co/spaces/google/cellgemma), the [Official CellGemma Inference Guide](https://gemma.ai/models/cellgemma/inference/), or Google's starter [`cellgemma-inference.ipynb`](https://colab.research.google.com/github/google-gemma/docs/blob/main/docs/notebooks/cellgemma-inference.ipynb). Our local desktop-accelerator and air-gapped agent spikes build directly on Google's [LiteRT Desktop Accelerators](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/) and [LiteRT-LM + Google Antigravity SDK Integration](https://developers.google.com/edge/litert-lm/integrations/antigravity) guides.

---

## Headline Benchmarks (Observed Live)

Evaluated on `google/cellgemma-e4b` (Tahoe Control Cell `95_006_105-lib_1873`, Panobinostat `0.5 µM`, `prompt_tokens = 4,128`, PyTorch `2.14.1+cu130`, `transformers 5.24.0`):

| Hardware & Precision | Disk / Peak Memory | Decode Speed | Status & Notes |
| :--- | :---: | :---: | :--- |
| **Apple M5 (32 GB) — `cellgemma-mlx-tuned` (`bfloat16` + compact)** | `14.53 GiB` / `16.0–19.0 GiB` phys | **`24.6 tok/s` (`B=1`)**<br>**`161.2 tok/s` (`10×`)** | **Best on 32–64 GB Macs ($0 cloud).** `20.8s` for 512 tok (`512/512` exact); `10 × 1,024` consensus in **`63.5s`** (`19.0 GiB` phys). |
| **Apple M5 (32 GB) — Stock MLX `8-bit` (`g64`)** | `7.68 GiB` / `8.31 GiB` phys | **`18.86 tok/s`** | **Best on 16 GB Macs ($0 cloud).** `30.5s` for 512 tok (`7.6m` for full 8,192 tok); L4-equivalent fidelity (`ρ=0.996–0.998`, `64/64` shared). |
| **Apple M5 (32 GB) — LiteRT-LM INT8 (`Metal GPU + FLOAT32`)** | `7.25 GiB` / **`2.59 GiB`** phys | **`19.96 tok/s`** | **Lowest-RAM L4-parity local path ([Spike](docs/LITERT_SPIKE.md)).** `501.6 tok/s` prefill (`8.2s`), `25.7s` dec (512 tok), Stage 2 LFC `ρ=0.9953` (`r=0.9980`). *Requires `ActivationDataType.FLOAT32` (default `fp16` collapses to `<pad>`).* |
| **Apple M5 (32 GB) — LiteRT-LM INT8 (`CPU XNNPACK + FLOAT32`)** | `7.25 GiB` / **`2.03 GiB`** phys | `5.05 tok/s` | **Zero-GPU CPU fallback.** `196.9 tok/s` prefill, Stage 2 LFC `ρ=0.9936` (`10/10` `-GENE` Top-10). |
| **Apple M5 (32 GB, macOS 27.3) — LiteRT-LM INT8 (`Apple Core AI ANE fp16`)** | `7.90 GiB` / **`1.31 GiB`** phys | `6.45 tok/s` | **Broken for CellGemma — Do Not Use ([Spike §6](docs/LITERT_SPIKE.md#6-follow-up-cellgemma-oio-live-macos-273-apple-core-ai-ane-spike)).** ANE rejects FP32 (`preserve`) and collapses in `fp16` (`0/128` Stage 1 overlap, res `ρ=-0.0147`). *Use ANE for the `0.6 GiB` conversational orchestrator (`40.8 tok/s`), not CellGemma.* |
| **Apple M5 (32 GB) — Local MLX `4-bit` (`g64`)** | `4.08 GiB` / `4.70 GiB` phys | **`31.65 tok/s`** | **Fastest Local (8 GB+ Macs).** `19.0s` for 512 tok (`4.7m` for full 8,192 tok); `+GENE` top-10 drift (`3/10`, `ρ=0.635`). |
| **NVIDIA L4 (22 GB, Colab) — Native `bfloat16`** | `14.40 GB` / `15.15 GB` VRAM | **`10.3–10.4 tok/s`** | **Recommended Cloud.** ~50s for 512 tokens (~256 top DEGs). |
| **Tesla T4 (15 GB, Colab) — 4-bit NF4 (`bfloat16` compute)** | `8.92 GB` / `10.86 GB` VRAM | **`5.23 tok/s`** | **Free-tier cloud viable.** High `-GENE` fidelity (`ρ=0.934`), some `+GENE` top-10 drift (`Jaccard=0.250`). |
| **Tesla T4 (15 GB, Colab) — 4-bit NF4 (`float16` compute)** | `8.91 GB` / `10.86 GB` VRAM | `6.08 tok/s` | **Broken — Do Not Use.** Gemma 4 overflows `float16` and silently emits `<pad>` tokens (`0` genes). |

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

### Option C: Run Locally on Apple Silicon (`mlx-lm`, $0 Cloud)
1. Install `mlx-lm` (`>= 0.31.3`, native `gemma4_text` PLE + KV-sharing support): `uv tool install mlx-lm`.
2. Convert official `google/cellgemma-e4b` to MLX 8-bit (`7.68 GiB` on disk, `~13s` conversion; set `HF_HUB_DISABLE_XET=1` on macOS for the initial `14.53 GiB` HF download):
   ```bash
   HF_HUB_DISABLE_XET=1 mlx_lm.convert --hf-path google/cellgemma-e4b \
     --mlx-path ./cellgemma-mlx-8bit -q --q-bits 8 --q-group-size 64 --q-mode affine --dtype bfloat16
   ```
3. Run the verified Rung 1 benchmark and L4-BF16 fidelity diff:
   ```bash
   python scripts/local_cellgemma_bench.py \
     --model-path ./cellgemma-mlx-8bit --label "Local MLX 8-bit" \
     --dtype-label "8-bit MLX affine (g64)" --output examples/outputs/local_run.json
   ```

---

## Disclaimer & License

- **Research Use Only:** CellGemma predictions are *in silico* statistical hypotheses requiring wet-lab validation. Do not use for clinical diagnosis or medical decision-making.
- **Model License:** `google/cellgemma-e4b` is released by Google DeepMind under Apache 2.0.
