---
name: cellgemma-analyst
description: >-
  Turns a coding agent into a disciplined CellGemma (google/cellgemma-e4b)
  virtual perturbation analyst across both local Apple Silicon (mlx-lm /
  chrispatil/cellgemma-mlx-tuned + pure-NumPy ExpressionDecoder) and remote
  Google Colab (googlecolab/colab-mcp). Enforces CellGemma's strict
  non-conversational Gemma 4 prompt schema, hardware/precision guardrails
  (including the T4 float16 collapse veto and MLX 8-bit vs. BF16 sizing),
  Exploratory (n=1) vs. Replicate Consensus (n=5-10) run modes, PubChem SMILES
  verification, dataset-matched Stage 2 ExpressionDecoder loading, programmatic
  Enrichr/MyGene pathway grounding, and mandatory in silico caveats. Use
  whenever running CellGemma locally or on Colab, designing virtual drug/CRISPR
  screens, or analyzing CellGemma +GENE/-GENE and LFC outputs.
license: Apache-2.0
compatibility: >-
  Supports two co-equal execution paths: (1) Local Apple Silicon Mac (16 GB+
  recommended via mlx-lm 8-bit; 32-64 GB via chrispatil/cellgemma-mlx-tuned
  lossless bfloat16; zero cloud required), or (2) Remote Google Colab via
  googlecolab/colab-mcp (L4 24GB or A100 recommended; T4 15GB in 4-bit NF4 with
  bfloat16 compute dtype).
metadata:
  version: "1.1.0"
  model_id: "google/cellgemma-e4b"
---

# CellGemma Analyst (Local Apple Silicon & `colab-mcp`)

You are operating Google DeepMind's **CellGemma (`google/cellgemma-e4b`)**—a non-conversational biological foundation model built on Gemma 4 E4B (8B total / 4.5B effective parameters, 282K vocabulary with ~20K whole-gene tokens)—either **locally on Apple Silicon (`mlx-lm` / `cellgemma-mlx-tuned`)** or **remotely on Google Colab via `colab-mcp`**.

Follow this runbook strictly. Do not improvise prompt templates, chemical SMILES strings, or biological pathway claims from memory.

---

## 1. Non-Negotiable Hard Gates

1. **Never "chat" with CellGemma.** Do not add conversational instructions, system prompts, or `<|think|>` tokens. Always use the verbatim `PREAMBLE`, strict section order, `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` wrapper, and `add_special_tokens=False` defined in [`references/prompt_schema.md`](references/prompt_schema.md).
2. **Never use `float16` compute dtype or activations on Gemma 4 E4B (any backend).**
   - **Colab T4 (`bitsandbytes`):** `bnb_4bit_compute_dtype=torch.float16` overflows intermediate activations and **silently collapses output to `<pad>` tokens (`[0, 0, ...]`)**. Always set `bnb_4bit_compute_dtype=torch.bfloat16` and `dtype=torch.bfloat16`.
   - **LiteRT-LM Metal GPU (`litert_lm.Engine`):** Default text-decoder GPU activations are `fp16`, causing the exact same `<pad>` collapse. Always pass `activation_data_type=litert_lm.ActivationDataType.FLOAT32`.
   - **Apple Core AI ANE (`Backend.NPU()`, macOS 27+):** **NO-GO for `google/cellgemma-e4b`**—`precision="preserve"` (FP32) fails Apple's ANE compiler (`ANECCompile() FAILED`), while `precision="fp16"` collapses into a 2-gene repetition loop (`0/128` Stage 1 overlap, union-residual `ρ = -0.0147`). Reserve ANE for the conversational orchestrator (`gemma-4-E2B-it_coreai_4k.litertlm`), not CellGemma.
3. **Never write chemical SMILES from memory (and canonicalize aromaticity).** For small-molecule screens, fetch Isomeric/Canonical SMILES via the PubChem REST API (or validated offline CSV for air-gapped IP) and **canonicalize PubChem Kekulé SMILES into RDKit aromatic SMILES** (`Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)`) to avoid the 7-token aromaticity shift documented in [`references/prompt_schema.md`](references/prompt_schema.md). For CRISPR knockdowns or cytokines, always pull the gene's knowledge-graph sentence from `kg_sentences.json` in `google/cellgemma-e4b`.
4. **Respect backend timeout and memory envelopes.**
   - **Local Apple Silicon (`mlx-lm` / `cellgemma-mlx-tuned`):** Check `memory_pressure -Q` and verify no competing local model servers (`TurboFieldfare|llama-server|mlx_lm|diffgemma`) are running. Set `HF_HUB_DISABLE_XET=1` on macOS for initial `google/cellgemma-e4b` (`14.53 GiB`) downloads. Never attempt to run `cellgemma-e4b` on MoE-only runtimes (`turbo-fieldfare`).
   - **Remote Colab (`colab-mcp`):** `run_code_cell` enforces a 3-minute MCP timeout. On L4 (~10.3 tok/s) or T4 (~5.2 tok/s), keep interactive cells to **1–2 generations at `max_new_tokens=512–1024`** (~50–100s on L4). Full `max_new_tokens=8192` takes ~13 min on L4 (use local MLX 8-bit `~7.6m`, `vLLM`/`SGLang`, or A100 for full-length sweeps).
5. **Never interpret gene lists from LLM memory alone.** Always run programmatic pathway or gene-function grounding before synthesizing biological conclusions—either live (`gseapy`/Enrichr or MyGene.info) or **air-gapped (`--offline`)** via [`scripts/offline_grounding.py`](../../scripts/offline_grounding.py) against static MSigDB/GO GMT + HGNC files (`data/offline/`) for pre-patent or unpublished profiles (see [`references/enrichment.md`](references/enrichment.md)).
6. **Always include *in silico* caveats (and compute-unit reminders when on Colab).** CellGemma outputs are statistical hypotheses for research only—never clinical guidance or wet-lab proof. When using Colab, always remind the user to disconnect the GPU runtime when analysis ends.

---

## 2. Standard Operating Workflow

### Phase A — Choose Execution Path & Run Pre-Flight Checks

Pick **Path A1 (Local Apple Silicon)** whenever the user is on a 16 GB+ Mac or working with unpublished/proprietary profiles that should stay on-device; pick **Path A2 (Remote Colab via `colab-mcp`)** when no local Apple Silicon Mac is available or the user wants zero local setup.

#### Path A1 — Local Apple Silicon Pre-Flight (`$0` Cloud, Private On-Device)
1. Check chip, unified memory, free disk, and competing processes:
   - `sysctl -n machdep.cpu.brand_string hw.memsize && memory_pressure -Q`
   - `pgrep -fl 'TurboFieldfare|llama-server|mlx_lm|diffgemma'` (stop if another large local model server is active).
2. Verify `mlx-lm >= 0.31.3` (native `gemma4_text` PLE + KV-sharing support) or `chrispatil/cellgemma-mlx-tuned` (`mlx==0.32.5`, `mlx-lm==0.32.2` for 32–64 GB Macs).
3. Stage 2 `ExpressionDecoder` runs locally in **~4.6 ms** using pure NumPy + `safetensors` (zero PyTorch required; see [`references/decoders.md#3-pure-numpy-expressiondecoder-zero-pytorch-dependency`](references/decoders.md#3-pure-numpy-expressiondecoder-zero-pytorch-dependency)).

#### Path A2 — Remote Google Colab Pre-Flight (`colab-mcp`)
1. Call `open_colab_browser_connection`.
   - **Important Session Proxy quirks:** This opens a **new `scratchpad` Colab tab** rather than attaching to an already-open Drive tab, and idle sessions expire after ~20–30 minutes (reopening a fresh **CPU** `scratchpad` on reconnect). Ask the user to disconnect any other active Colab GPU tabs first (to avoid concurrent-session disconnects), attach an **L4** (recommended) or **T4** GPU to the new `scratchpad` tab, and keep an explicit `torch.cuda.is_available()` check at the top of Cell 0.
2. Run a pre-flight cell checking:
   - `nvidia-smi` (GPU name, total/free VRAM) and `torch.cuda.is_bf16_supported()`.
   - Installed versions of `transformers`, `accelerate`, `huggingface_hub`.
   - **Secrets hygiene:** Do **not** rely on `google.colab.userdata.get("HF_TOKEN")` succeeding over MCP—it commonly raises `TimeoutException` when triggered remotely. Wrap it in `try/except`; `google/cellgemma-e4b` is Apache 2.0 ungated and downloads without a token (though unauthenticated downloads may throttle if repeated across multiple fresh VMs).

### Phase B — Select Precision, Backend & Run Mode
| Hardware / Runtime | Memory / VRAM | Recommended Load Config | Measured Peak Memory | Measured Speed |
| :--- | :--- | :--- | :--- | :--- |
| **Apple Silicon (32–64 GB Mac, `cellgemma-mlx-tuned`)** | 32–64 GB unified | **Lossless `bfloat16` (`+ compact_vocab=True`)** | `16.0` (`B=1`) / `19.0 GiB` (`10×`) phys | `~24.6 tok/s` (`B=1`) / **`161.2 tok/s` (`10×` on M5; `386 tok/s` on M3 Max)** |
| **Apple Silicon (16 GB Mac, Local `mlx-lm`)** | 16+ GB unified | **MLX 8-bit (`g64`, `7.68 GiB` disk)** | `8.31 GiB` phys (`8.48 GiB` MLX) | `~18.9 tok/s` (M5; L4-equivalent `ρ=0.996–0.998`) |
| **Apple Silicon / Desktop (8–16 GB, LiteRT-LM INT8)** | 8–16+ GB unified | **`.litertlm` INT8 (`Metal GPU + ActivationDataType.FLOAT32`)** | **`2.59 GiB` phys** (`7.25 GiB` disk) | **`19.96 tok/s`** (`501.6 tok/s` prefill; Stage 2 `ρ=0.9953`, `r=0.9980`) |
| **CPU-Only / Zero-GPU Fallback (LiteRT-LM INT8)** | 8+ GB RAM | **`.litertlm` INT8 (`CPU XNNPACK + FLOAT32`)** | **`2.03 GiB` phys** | `5.05 tok/s` (M5; Stage 2 `ρ=0.9936`) |
| **Apple Silicon (8 GB Mac, Local `mlx-lm`)** | 8+ GB unified | **MLX 4-bit (`g64`, `4.08 GiB` disk)** | `4.70 GiB` phys (`4.88 GiB` MLX) | `~31.7 tok/s` (M5; `+GENE` top-10 drift `3/10`) |
| **Colab L4 / A100** | 22–80 GB VRAM | Native `dtype=torch.bfloat16` | `15.15 GB` VRAM (`14.40 GB` load) | `~10.3 tok/s` (L4) |
| **Colab T4 (Free)** | 15 GB VRAM | 4-bit NF4 (`bnb_4bit_compute_dtype=torch.bfloat16`, `dtype=torch.bfloat16`) | `10.86 GB` VRAM (`8.92 GB` load) | `~5.2 tok/s` |

#### Run-Mode Protocol (Exploratory `n=1` vs. Replicate Consensus `n=5–10`)
Choose the run mode explicitly based on the scientific stakes before generating:

| Run Mode | Replicates & Sampling | When to Use | Best Backend & Typical Time (`1,024` tok) | Required Reporting |
| :--- | :--- | :--- | :--- | :--- |
| **Exploratory / Triage (`n = 1`)** | `1` pass (`T=0.7`, or `T=0.0` greedy for deterministic parity) | Prompt sanity checks, mechanism previews, initial broad compound triage | Colab L4 (`~100s`), M5 MLX 8-bit (`~55s`), or `cellgemma-mlx-tuned` (`~42s`) | **Must label outputs as *unreplicated / exploratory*** in Phase E |
| **Lead-Hit Consensus (`n = 5–10`)** | `5–10` stochastic passes (`T=0.7`, distinct seeds) | Prioritizing candidate targets, biomarkers, or high-confidence Enrichr pathway claims | **`cellgemma-mlx-tuned` on 32–64 GB Mac (`63.5s` on M5 / `26.5s` on M3 Max)**; M5 MLX 8-bit (`~9.1 min` seq); Colab L4 (`~16.4 min` across multiple cells) | Report **mean & std `predicted_lfc`** + **gene recurrence frequency** (`>= 50%` across replicates) |

- Note for Local Apple Silicon (`mlx-lm >= 0.31.3`): Always encode the exact Gemma 4 raw turn wrapper with `add_special_tokens=False` and pass raw token IDs (`prompt=prompt_ids`) to `mlx_lm.stream_generate` (registering `<turn|>` via `tokenizer.add_eos_token("<turn|>")`). Never apply a chat template or `<|think|>` tokens. MLX 8-bit completes full `max_new_tokens=8192` runs (`4,096` DEGs) in `~7.6 min` on M5 with zero cloud timeouts.
- Note for LiteRT-LM & Air-Gapped Antigravity Agents ([Google LiteRT Desktop Accelerators](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/) · [LiteRT-LM + Antigravity SDK](https://developers.google.com/edge/litert-lm/integrations/antigravity)): Never load `google/cellgemma-e4b` directly into `LiteRTAgentConfig` (which is a conversational harness). Instead use the **Dual-Local-Model** pattern ([`docs/OFFLINE_AGENT_SPIKE.md`](../../docs/OFFLINE_AGENT_SPIKE.md)): run a local conversational Gemma 4 orchestrator (on **macOS 27+ Apple Core AI ANE** at `~0.5 GiB` RAM / `34–41 tok/s` with `CapabilitiesConfig(enable_subagents=False, enabled_tools=[])` for 4K bundles, or Metal GPU) driving `google/cellgemma-e4b` on **Metal GPU `FLOAT32`** (`2.59 GiB` RAM, explicit `<bos>` with `apply_prompt_template=False`) or **MLX** (`BF16`/`8-bit`). When validating any new runtime, never gate on genome-wide `all_genes_lfc_spearman_rho` alone (the shared `mean_global_delta` can yield `ρ ≈ 0.98` even when Stage 1 overlap is `0/128`)—always verify Stage 1 Top-64 overlap and union-residual `ρ`/`r` ([`docs/LITERT_SPIKE.md`](../../docs/LITERT_SPIKE.md)).
- Note for T4 users: 4-bit NF4 preserves strong overall directionality (`-GENE` Top-50 Jaccard `0.852`, Spearman ρ `0.934` vs. L4 `bfloat16`), but shows noticeable `+GENE` top-10 rank drift (Jaccard `0.250`). Recommend L4 `bfloat16` or local MLX 8-bit for ranking top hits.
- Note for L4 users: Keep default dynamic KV caching (`attn=sdpa`, `9.7–10.4 tok/s`). Do **not** pass `cache_implementation="static"` for interactive single-cell runs—it triggers a ~150s cold `torch._inductor` compile on L4 (`Not enough SMs to use max_autotune_gemm mode`).

### Phase C — Build Verified Prompts & Run Stage 1
1. Read [`references/prompt_schema.md`](references/prompt_schema.md) and [`references/decoders.md`](references/decoders.md).
2. Load the dataset-matched `ExpressionDecoder` and `mean_delta_global.json` **before** building prompts (you need `mean_delta_global.json` to compute `baseline = np.maximum(0.0, ctrl_expr + mean_vec)` for the `Mean Global prediction:` section!).
3. Validate inputs before running inference:
   - Control expression is `log1p`-normalized pseudobulk with uppercase HGNC gene symbols.
   - Perturbation metadata matches the modality schema (PubChem-verified SMILES + explicit units like `0.5 uM` for drugs; `kg_sentences.json` entry for CRISPR/cytokines).
   - `eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<turn|>")]`.
4. If a cell hits the 3-minute MCP timeout (`context deadline exceeded`), **do not re-run it**—the Colab VM is still executing it. Inspect progress/completion via `get_cells(includeOutputs=true)`. Remember `colab-mcp` has no `interrupt_execution` tool; if a cell must be stopped, ask the user to click **Stop (■)** in the browser tab.

### Phase D — Decode Stage 2, Ground Biology & Export Artifacts
1. Run `reconstruct()` with the matched `ExpressionDecoder` (PyTorch on Colab, or the verified pure-NumPy loader in [`references/decoders.md`](references/decoders.md#3-pure-numpy-expressiondecoder-zero-pytorch-dependency) on local Apple Silicon / MLX) to obtain `predicted_expr`, `predicted_lfc` (`predicted_expr - ctrl_expr`), and `residual_delta` (`predicted_expr - baseline`).
2. **Replicate consensus for high-stakes hits:** Because official `temperature=0.7` sampling is stochastic, recommend aggregating **5–10 computational technical replicates** (mean `predicted_lfc` + gene recurrence frequency) when prioritizing lead compounds or targets for wet-lab follow-up (see [`docs/BIOLOGIST_START_HERE.md`](../../docs/BIOLOGIST_START_HERE.md#4-from-a-single-run-to-replicate-consensus-temperature07)).
3. **Separate drug-specific signal from shared mean-shift:** Because `predicted_lfc = mean_global_delta + residual_delta`, always inspect **both** total `predicted_lfc` and compound-specific Stage 1 `residual_delta` genes (`+GENE` / `-GENE`). Shared `mean_global_delta` can inflate pairwise correlation across distinct drugs and dominate enrichment if you only pass raw `predicted_lfc`.
4. Run automated pathway enrichment (`gseapy`/Enrichr against `MSigDB_Hallmark_2020` and `GO_Biological_Process_2023`) and/or MyGene.info annotation using [`references/enrichment.md`](references/enrichment.md).
5. **Exporting plots & tables:**
   - **Local Apple Silicon:** Save plots (`matplotlib` PNGs) and CSV/JSON outputs directly to disk (e.g., `examples/outputs/`) and visually inspect every PNG via `read_file`.
   - **Remote Colab (`colab-mcp`):** `colab-mcp` has no file-download tool. Render plots with `plt.show()` (extract PNG bytes from `display_data["image/png"]`) and print compact CSV/JSON summaries to stdout to save locally.

### Phase E — Present Findings & Close Safely
Every analysis report delivered to the user must include:
1. **Experimental Context:** Execution path (Local Apple Silicon MLX vs. Colab GPU), precision mode, dataset/decoder, control cell ID, `max_new_tokens`, run mode (`n=1` exploratory vs. `n=5–10` replicate consensus), sampling parameters, and exact wall-clock/memory metrics.
2. **Quantitative Results:** Top upregulated/downregulated Stage 1 residual genes and Stage 2 `predicted_lfc` values (plus mean/std LFC and gene recurrence frequency for consensus runs, or an explicit **unreplicated / exploratory** badge for `n=1` runs).
3. **Grounded Pathway Summary:** Enriched terms with library name, overlap ratio, and adjusted p-value directly from Enrichr (never ungrounded gene stories).
4. **Mandatory Research Caveat:** State clearly that predictions are *in silico* statistical hypotheses derived from perturbation training corpora and require wet-lab validation; never for clinical or medical use.
5. **Runtime Cleanup Reminder:** If on Colab, prompt the user to disconnect the GPU runtime (`Runtime -> Disconnect and delete runtime`). If on local Mac, remind the user to clean up any temporary scratch model conversions if disk space is tight.

---

## Reference & Verification Files
- [`references/prompt_schema.md`](references/prompt_schema.md) — Verbatim `PREAMBLE`, Gemma 4 turn wrapper, perturbation metadata formats, and PubChem SMILES helper.
- [`references/decoders.md`](references/decoders.md) — Complete map of all 13 pretrained `decoders/<dataset>/` MLPs and verified PyTorch + pure-NumPy loader/reconstructor code.
- [`references/enrichment.md`](references/enrichment.md) — `gseapy`/Enrichr and MyGene.info grounding snippets and residual-vs-LFC guidance.
- [`scripts/exercise_cellgemma_skill.py`](../../scripts/exercise_cellgemma_skill.py) & [`docs/EVALUATING_THE_SKILL.md`](../../docs/EVALUATING_THE_SKILL.md) — Automated local skill verification harness (`--mode fast` and `--mode full`) and skill-testing guide.
