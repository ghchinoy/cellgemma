# Running CellGemma (`google/cellgemma-e4b`) with `colab-mcp`: Field Guide & Run Log

> Hands-on empirical report from running Google DeepMind's open biological foundation model [**CellGemma**](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/) ([`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b), Apache 2.0) on Google Colab via [**`googlecolab/colab-mcp`**](https://github.com/googlecolab/colab-mcp) (Session Proxy mode), benchmarked live on **NVIDIA L4 (24 GB)** and **Free-Tier Tesla T4 (15 GB)**.

---

## 1. What Makes CellGemma Different from a Standard LLM

CellGemma is built on **Gemma 4 E4B** (8B total parameters with Per-Layer Embeddings / 4.5B effective parameters, 42 layers, 16K context, 282K vocabulary extending Gemma 4 with ~20K single-token human protein-coding gene symbols). It is **strictly non-conversational** and runs as a **two-stage residual prediction pipeline**:

1. **Stage 1 (`google/cellgemma-e4b`)**: Given a fixed task preamble, perturbation metadata, a control cell's top-1,000 ranked expressed genes (`Source:`), and a dataset-wide mean-shift baseline (`Mean Global prediction:`), it generates an interleaved ranked list of residual differentially expressed genes (`+GENE` upregulated, `-GENE` downregulated) ordered from largest residual magnitude downward.
2. **Stage 2 (`ExpressionDecoder`, `decoders/<dataset>/`)**: Lightweight (~12 KB) dataset-specific MLP decoders (`tahoe`, `sciplex`, `emeraldbay`, `l1000`, `k562`, `hepg2`, `jurkat`, `rpe1`, `norman`, `vcc`, `parse`, `dong`, `tisch`) map Stage 1 ranked tokens + baseline expression into continuous post-perturbation expression and log-fold change (`predicted_lfc`) across all ~19,720 genes in **~28 ms**.

Because the repo bundles `controls_sample.json` (100 sample control cells each for `tahoe` and `k562`) and `kg_sentences.json`, you can run real perturbation experiments immediately without curating external single-cell RNA-seq matrices first.

> **Relationship to Google's Official Docs:** Google DeepMind provides a zero-code [CellGemma Hugging Face Space](https://huggingface.co/spaces/google/cellgemma), the [Official CellGemma Inference Guide](https://gemma.ai/models/cellgemma/inference/), and a concise starter notebook ([`cellgemma-inference.ipynb`](https://colab.research.google.com/github/google-gemma/docs/blob/main/docs/notebooks/cellgemma-inference.ipynb)) demonstrating a `MAX_NEW_TOKENS=50` drug + `k562` `MYC` knockdown pass. This field guide stays 100% aligned with that prompt and decoder spec while extending it in three areas: (1) live L4 vs. T4 4-bit benchmarks and quantization fidelity diffs (which Google's guide notes were not formally benchmarked), (2) downstream multi-drug screening, visualization, and automated Enrichr pathway grounding, and (3) `colab-mcp` Session Proxy ergonomics packaged as an Agent Skill.

---

## 2. Setting Up `colab-mcp` (Session Proxy Mode) & Friction Log

### Configuration
With `uv` installed locally, configure `colab-mcp` in your coding agent's MCP config (e.g., `~/.gemini/config/mcp_config.json` for Antigravity, or your client's `mcp.json`):

```json
{
  "mcpServers": {
    "colab-mcp": {
      "command": "uvx",
      "args": ["git+https://github.com/googlecolab/colab-mcp"]
    }
  }
}
```

> **Startup Tip:** `uvx git+https://github.com/googlecolab/colab-mcp` runs a live `git fetch` against GitHub on every launch (~11s cold overhead). To eliminate startup lag or MCP initialization timeouts, install it once with `uv tool install git+https://github.com/googlecolab/colab-mcp` and point `"command"` directly to the installed `colab-mcp` binary.

Calling `open_colab_browser_connection` dynamically unlocks 7 notebook tools: `get_cells`, `add_code_cell`, `add_text_cell`, `update_cell`, `delete_cell`, `move_cell`, and `run_code_cell`.

### Eight Real-World `colab-mcp` Friction Points Observed Live

| # | Friction Point Observed | Impact | Verified Workaround / Rule |
| :--- | :--- | :--- | :--- |
| **1** | `open_colab_browser_connection` spawns a **new `scratchpad` tab** instead of attaching to an already-open Drive notebook. | A pre-connected GPU tab in another window consumes a concurrent Colab session slot and can disconnect the new `scratchpad`. | Call `open_colab_browser_connection` *first*, disconnect other GPU tabs, then connect L4/T4 on the newly spawned `scratchpad` tab. |
| **2** | `google.colab.userdata.get("HF_TOKEN")` throws `TimeoutException` when executed via MCP. | Cells that assume Colab Secrets work remotely hang ~10–15s and fail. | Wrap `userdata.get()` in `try/except`. `google/cellgemma-e4b` is Apache 2.0 ungated and downloads without a token (though repeated unauthenticated downloads across fresh VMs throttle noticeably—see T4 load time below). |
| **3** | `run_code_cell` enforces a **3-minute (180s) MCP tool-call timeout** (`context deadline exceeded`). | Multi-pass or `max_new_tokens=8192` cells time out over MCP while continuing to execute asynchronously on the GPU. | Keep 1–2 generations per cell at `max_new_tokens=512–1024` (~50–100s on L4). If a call times out, **never re-run it**—poll completion with `get_cells(includeOutputs=true)`. |
| **4** | No `interrupt_execution` MCP tool exists. | A runaway cell cannot be cancelled programmatically by the agent. | Always run a quick `max_new_tokens=256` timing probe before long sweeps; if a cell must be stopped, ask the human to click **Stop (■)** in Colab. |
| **5** | No runtime-switching MCP tool exists. | Switching L4 ↔ T4 (or disconnecting idle GPUs) requires a browser click (or `google.colab.runtime.unassign()`). | Prompt the user for runtime switches and include an end-of-notebook disconnect reminder cell. |
| **6** | No file upload/download MCP tool exists. | Files written to `/content/` cannot be pulled directly via MCP. | Render charts with `plt.show()` (extract PNG bytes from `display_data["image/png"]`) and print compact CSV/JSON bundles to stdout for local capture. |
| **7** | Eager PyTorch `max_new_tokens=8192` takes **~13 minutes per cell** on L4. | At ~10.3 tok/s (~2.0 tokens per `+GENE`), full 8,192-token generation is impractical interactively over MCP. | Because CellGemma interleaves `+GENE`/`-GENE` in descending magnitude order, `max_new_tokens=512` (~256 top DEGs in **~49.5s**) or `1024` (~512 DEGs in **~100s**) is ideal for interactive screens; use `vLLM`/`SGLang` or A100 for full-length batch runs. |
| **8** | Idle `colab-mcp` bridges expire after ~20–30 minutes and drop unlocked tools (`Unknown tool`). | Re-calling `open_colab_browser_connection` opens a fresh **CPU** `scratchpad` tab rather than resuming the old GPU runtime. | Keep an explicit `torch.cuda.is_available()` pre-flight guard in Cell 0 so you fail fast in <5s if a reconnected tab defaults back to CPU. |

---

## 3. Empirical Hardware Benchmarks: Colab L4 (`bfloat16`) vs. Free-Tier T4 (`4-bit NF4`)

Tested on the exact same prompt (**Panobinostat `0.5 µM`**, `tahoe` control cell `95_006_105-lib_1873`, `prompt_tokens = 4,128`, Colab runtime: Python `3.13.16`, PyTorch `2.14.1+cu130`, `transformers 5.24.0`, `accelerate 1.16.0`, `huggingface_hub 1.33.0`):

| Metric | NVIDIA L4 (22.03 GB) — Native `bfloat16` | Tesla T4 (15.00 GB) — 4-bit NF4 (`float16` compute) | Tesla T4 (15.00 GB) — 4-bit NF4 (`bfloat16` compute) |
| :--- | :--- | :--- | :--- |
| **Status** | **Works cleanly (Recommended)** | **SILENT FAILURE (`<pad>` collapse)** | **Works cleanly (Free-tier viable)** |
| **Cold Download + Load Time** | `63.00s` (tokenizer `14.64s`) | `578.73s` *(throttled unauth Xet + quant)* | `62.66s` *(from local cache)* |
| **CUDA Allocated (Weights)** | `14.40 GB` | `8.91 GB` | `8.92 GB` |
| **Peak CUDA VRAM (Generation)** | `15.15 GB` (`15,836 MiB` `nvidia-smi`) | `10.86 GB` (`11,553 MiB` `nvidia-smi`) | `10.86 GB` (`11,551 MiB` `nvidia-smi`) |
| **Decode Speed (Greedy)** | **`10.43 tok/s`** (`49.09s` / 512 tok) | `6.08 tok/s` *(all `<pad>`)* | **`5.23 tok/s`** (`48.93s` / 256 tok) |
| **Valid Residual Genes Parsed** | `128 +GENE` / `128 -GENE` (512 tok) | **`0 +GENE` / `0 -GENE`** | `64 +GENE` / `64 -GENE` (256 tok) |

### Critical T4 Finding: The Gemma 4 `float16` Collapse Trap
Most generic T4 4-bit tutorials copy-paste `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)`. On `google/cellgemma-e4b`, **`float16` overflows Gemma 4's intermediate activations**, causing greedy decoding to emit `[0, 0, 0, ...]` (`<pad><pad>...`) for every token—which `skip_special_tokens=True` silently strips to an empty string (`up=[], down=[]`)!

**The fix:** Set **both** `bnb_4bit_compute_dtype=torch.bfloat16` and `dtype=torch.bfloat16` (works on T4 via PyTorch `2.14` BF16 support). Also note why 4-bit NF4 allocates `8.92 GB` rather than ~4.5 GB: Gemma 4 E4B's 282K vocabulary and Per-Layer Embedding (PLE) tables remain in 16-bit while linear layers quantize to 4-bit NF4.

### Quantization Fidelity Diff: L4 `bfloat16` vs. T4 `4-bit NF4` (Greedy, Panobinostat `0.5 µM`)
Full raw data: [`examples/outputs/rung1_l4_bf16.json`](../examples/outputs/rung1_l4_bf16.json) vs. [`examples/outputs/rung1_t4_nf4.json`](../examples/outputs/rung1_t4_nf4.json).

| Direction | Top-10 Overlap (Jaccard) | Top-20 Overlap (Jaccard) | Top-50 Overlap (Jaccard) | Top-64 Overlap (Jaccard) | Spearman ρ (Shared Top-64) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`-GENE` (Downregulated)** | `9 / 10` (`0.818`) | `17 / 20` (`0.739`) | **`46 / 50` (`0.852`)** | `56 / 64` (`0.778`) | **`0.934`** |
| **`+GENE` (Upregulated)** | `4 / 10` (`0.250`) | `14 / 20` (`0.538`) | `38 / 50` (`0.613`) | `51 / 64` (`0.662`) | `0.679` |

**Takeaway:** T4 4-bit NF4 preserves broad transcriptional directionality remarkably well—especially downregulated genes (`ρ = 0.934`)—and still recovers canonical HDACi markers (`H1-0`, `H3-3B`, `HSP90AA1`, `DHRS2`, `MDM2`, `SMAD3`, `CA12`). However, quantization introduces noticeable top-10 `+GENE` rank drift (pushing ER chaperones `HSP90B1`, `HSPA5`, `PDIA4`, `CALR` ahead of `H1-0`/`H3-3B`), so use **L4 `bfloat16`** (or **local Apple Silicon MLX 8-bit** below) when ranking lead hits.

---

## 3b. Local Apple Silicon (`MLX`) vs. Cloud Colab (`colab-mcp`)

Running `google/cellgemma-e4b` locally on Apple Silicon via **`mlx-lm`** (`0.31.3`, native `gemma4_text` support for Per-Layer Embeddings and 18 KV-shared layers) eliminates all seven `colab-mcp` Session Proxy friction points—zero 180s MCP timeouts, zero browser session disconnects, and `$0` cloud compute units.

Evaluated on an **Apple M5 (32 GB unified memory, macOS 26.7.3)** using the exact same `prompt_tokens = 4,128` greedy Panobinostat `0.5 µM` prompt ([`scripts/local_cellgemma_bench.py`](../scripts/local_cellgemma_bench.py)), converting cleanly from official `google/cellgemma-e4b` BF16 shards with `mlx_lm.convert` (`--q-mode affine --q-group-size 64 --dtype bfloat16`):

| Platform & Precision | Disk Size | Load Time | Peak Memory / VRAM | 512-tok Wall (TTFT) | Decode Speed | 8,192-tok Full Wall (`4,096` DEGs) | `+GENE` Top-10 / Top-64 ρ vs. L4 BF16 | `-GENE` Top-10 / Top-64 ρ vs. L4 BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Colab NVIDIA L4 — Native `bfloat16`** | ~`14.5 GiB` *(VM)* | `63.00s` *(cold)* | `15.15 GB` VRAM | `49.09s` | `10.43 tok/s` | ~`785s` *(~13.1m, MCP timeout)* | **Reference** (`1.000`) | **Reference** (`1.000`) |
| **Colab Tesla T4 — 4-bit NF4 (`bf16` compute)** | ~`14.5 GiB` *(VM)* | `62.66s` *(cached)* | `10.86 GB` VRAM | `48.93s` *(256 tok)* | `5.23 tok/s` | ~`1,566s` *(~26m)* | `4/10` (`0.250`) / `ρ=0.679` (`51/64`) | `9/10` (`0.818`) / `ρ=0.934` (`56/64`) |
| **Apple M5 — MLX `bfloat16`** | `14.53 GiB` | `6.69s` | `15.19 GiB` MLX (`15.0 GiB` phys) | `75.32s` (`25.62s`) | `10.31 tok/s` | ~`820s` *(est.)* | **`9/10` (`0.818`) / `ρ=0.992` (`64/64`)** | **`10/10` (`1.000`) / `ρ=0.997` (`64/64`)** |
| **Apple M5 — MLX `8-bit` (`g64`, 8.501 bpw) ★** | **`7.68 GiB`** | **`2.77s`** | **`8.48 GiB`** MLX (`8.31 GiB` phys) | **`30.51s`** (`3.33s`) | **`18.86 tok/s`** | **`456.41s` (`7.6m`, `18.06 tok/s`)** | **`9/10` (`0.818`) / `ρ=0.996` (`64/64`)** | **`10/10` (`1.000`) / `ρ=0.998` (`64/64`)** |
| **Apple M5 — MLX `4-bit` (`g64`, 4.501 bpw)** | **`4.08 GiB`** | **`1.88s`** | **`4.88 GiB`** MLX (`4.70 GiB` phys) | **`18.99s`** (`2.79s`) | **`31.65 tok/s`** | **`280.05s` (`4.7m`, `29.52 tok/s`)** | `3/10` (`0.177`) / `ρ=0.635` (`47/64`) | `8/10` (`0.667`) / `ρ=0.846` (`52/64`) |

![Colab vs. Local Apple M5 MLX Comparison](../examples/outputs/local_vs_colab_comparison.png)

Raw JSON receipts: [`rung1_m5_mlx_bf16.json`](../examples/outputs/rung1_m5_mlx_bf16.json), [`rung1_m5_mlx_8bit.json`](../examples/outputs/rung1_m5_mlx_8bit.json), [`rung1_m5_mlx_4bit.json`](../examples/outputs/rung1_m5_mlx_4bit.json).

### Key Takeaways from the Local Apple Silicon Benchmark
1. **MLX 8-bit (`g64`) is the clear Pareto sweet spot:** It runs **1.8× faster than Colab L4 BF16** (`18.86` vs. `10.43 tok/s`, `3.33s` TTFT at `1,302 tok/s` prefill) in **`8.31 GiB` physical RAM** (comfortable on 16 GB+ Macs) while matching L4 BF16's biological ranking almost identically (**`64/64` shared top-64 genes**, `+GENE ρ = 0.996`, `-GENE ρ = 0.998`, `-GENE` Top-10 = `10/10`, `+GENE` Top-10 = `9/10`—matching native M5 BF16 vs. CUDA L4 BF16). It completes the official full-length **`max_new_tokens=8192` run (`+2,048` / `-2,048` = `4,096` valid HGNC genes) in `7.6 minutes`** (`456.4s`) locally at `$0` cloud cost.
2. **MLX 4-bit (`g64`) explains the PLE quantization tradeoff:** At `4.08 GiB` disk / `4.70 GiB` physical RAM, MLX 4-bit hits **`31.65 tok/s`** (**3× Colab L4 / 6× Colab T4**) and finishes a full 8,192-token run in **`4.67 minutes` (`280.1s`)**, fitting even on 8 GB Macs. Because `mlx_lm.convert` quantizes the 282K vocabulary embedding and 42-layer Per-Layer Embedding (PLE) tables to 4-bit (unlike `bitsandbytes` NF4 on T4, which leaves embeddings/PLE in 16-bit at `8.92 GB`), it cuts memory in half at the cost of slightly more `+GENE` top-10 drift (`3/10`, `ρ = 0.635` vs. T4 NF4's `4/10`, `ρ = 0.679`). Use **MLX 4-bit** for rapid exploratory sweeps and **MLX 8-bit** for lead-hit ranking.
3. **Why MLX 8-bit beats MLX BF16 on M5:** Native BF16 (`15.19 GiB` MLX peak) hits memory-bandwidth pressure during the 4,128-token prefill (`25.62s` TTFT at `162 tok/s`), whereas MLX 8-bit (`8.48 GiB` MLX peak) prefills **8× faster** (`3.33s`) and decodes **1.8× faster** (`18.86 tok/s`) with indistinguishable fidelity.

### Local Disk Space & Conversion Budget
Converting cleanly from official Hugging Face BF16 weights (`HF_HUB_DISABLE_XET=1` recommended on macOS for >5 GB HF downloads):
- **Official `google/cellgemma-e4b` HF cache (BF16):** **`14.53 GiB`** (`15.6 GB`, downloaded in `~7.9 min` at ~33 MB/s).
- **MLX 8-bit (`g64`) conversion:** **`7.68 GiB`** on disk (converted in **`12.97s`**).
- **MLX 4-bit (`g64`) conversion:** **`4.08 GiB`** on disk (converted in **`6.47s`**).
- **Peak temporary disk budget:** **`~22.2 GiB`** if converting to 8-bit only (or **`~26.3 GiB`** if keeping BF16 + 8-bit + 4-bit side by side). Once converted, you can prune the `14.53 GiB` BF16 HF cache and retain just **`7.68 GiB`** (8-bit) or **`4.08 GiB`** (4-bit) plus the tiny `controls_sample.json` / `decoders/` files.

### Architectural Note: Why `turbo-fieldfare` Does Not Apply to CellGemma
If you run Gemma 4 26B-A4B or DiffusionGemma 26B-A4B locally via SSD-streaming Metal 4 runtimes like `turbo-fieldfare`, note that `google/cellgemma-e4b` is **not** a MoE model and cannot use `.gturbo` packs:
- `turbo-fieldfare` is hardcoded to **Gemma 4 26B-A4B MoE** (30 layers, 128 routed experts, `attention_k_eq_v=true`, 262K vocab, no PLE, no KV-sharing), streaming experts from SSD so a 51.6 GB model fits in ~2.5 GiB RAM.
- `google/cellgemma-e4b` is **dense Gemma 4 E4B (`gemma4_text`)**: 42 layers, `enable_moe_block: false`, **Per-Layer Embeddings** (`hidden_size_per_layer_input: 256`, `vocab_size_per_layer_input: 282240`), and **18 KV-shared layers** (`num_kv_shared_layers: 18`). Because it is only `7.68 GiB` in MLX 8-bit and `4.08 GiB` in MLX 4-bit, it fits 100% resident in Apple Silicon unified memory natively with `mlx-lm`—no SSD expert streaming required.

### Related Community Tooling: `chrispatil/cellgemma-mlx-tuned` (Measured Live on 32 GB Apple M5!)
For **10× stochastic replicate consensus** or **high-throughput local screening** in lossless `bfloat16`, the biologist-directed companion project [`chrispatil/cellgemma-mlx-tuned`](https://github.com/chrispatil/cellgemma-mlx-tuned) (`mlx==0.32.5`, `mlx-lm==0.32.2`) adds custom batched Metal kernels (`thin_gemm` sharing one prefill across parallel replicates), verified `+`/`-` sign-alternation lookahead, an opt-in **19,887-token gene-only output head** (`compact_vocab=True`, catching the 160 short HGNC gene symbols like `MET`, `APP`, `TF`, `GAL`, `AR`, and `ERG` inside Gemma 4's base vocab `<262144`), and a pure-NumPy Stage 2 `ExpressionDecoder`.

Because upstream only measured M3 Max (64 GB), we benchmarked `chrispatil/cellgemma-mlx-tuned` live on our **32 GB Apple M5** ([`examples/outputs/m5_cellgemma_mlx_tuned.json`](../examples/outputs/m5_cellgemma_mlx_tuned.json), `Panobinostat 0.5 µM`, `4,128` prompt tokens, lossless `bfloat16`):

| Workflow on Apple M5 (32 GB, `bfloat16`) | Wall-Clock Time | End-to-End Speed | Peak MLX / Phys RAM | Parity & Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`B=1` (`512` tok, greedy, no speculation)** | `44.67s` | `11.46 tok/s` | `15.30` / `16.0 GiB` | Baseline tuned BF16 (`mlx 0.32.5`) |
| **`B=1` (`512` tok, lossless + sign lookahead)** | **`23.72s`** | **`21.59 tok/s`** | `15.30` / `16.0 GiB` | `255/255` (`100%`) sign accepts; `64/64` shared (`ρ=0.988/0.998`) |
| **`B=1` (`512` tok, `+ compact_vocab=True`)** | **`20.81s`** | **`24.60 tok/s`** | `15.30` / `16.0 GiB` | **512/512 exact token match** vs. lossless (`256/256` on `k562 MYC` KD) |
| **`B=4 × 1,024` tok (`4,096` tok, `T=0.7`)** | `55.64s` / **`47.92s`** *(compact)* | `73.6` / **`85.5 tok/s`** | `15.45` / `17.0 GiB` | `511/511` (`100%`) sign accepts |
| **`B=8 × 1,024` tok (`8,192` tok, `T=0.7`)** | `69.65s` / **`58.33s`** *(compact)* | `117.6` / **`140.4 tok/s`** | `15.53` / `18.0 GiB` | `511/511` (`100%`) sign accepts |
| **`B=10 × 1,024` tok (`10,240` tok, `T=0.7`)** | `72.02s` / **`63.53s`** *(compact)* | `142.2` / **`161.2 tok/s`** | `15.77` / **`19.0 GiB`** | **Runs comfortably on 32 GB Macs (`15.6×` vs. stock M5 BF16)!** |

**Takeaway by Mac RAM tier & Cloud vs. Local Speed:**
- **`10 × 1,024`-token consensus wall time across platforms:** `~16.4 min` on Cloud Colab L4 (`bfloat16`, sequential) → `~9.1 min` on M5 stock `mlx-lm` 8-bit → **`63.5s` on 32 GB Apple M5** with `cellgemma-mlx-tuned` (`19.0 GiB` phys RAM, **~15.5× faster than Colab L4** at `$0` cloud cost) → `26.5s` on 64 GB M3 Max.
- **Bandwidth-scaling rule of thumb:** Base M5 has `0.38×` the memory bandwidth of M3 Max (`~153` vs. `400 GB/s`) yet achieves `0.42×` of M3 Max's `10×` throughput (`161.2` vs. `386.2 tok/s`), showing Chris's Metal kernels scale cleanly with memory bandwidth across Apple Silicon tiers.
- **8–16 GB Macs:** Use stock `mlx-lm` **8-bit (`8.31 GiB` phys, `18.9 tok/s`)** or **4-bit (`4.70 GiB` phys, `31.7 tok/s`)**.
- **32–64 GB Macs:** **`chrispatil/cellgemma-mlx-tuned`** runs **full lossless `bfloat16`** faster than stock 8-bit even at `B=1` (`20.8s` vs. `30.5s` for 512 tokens) and completes **10× 1,024-token consensus replicates in `63.5 seconds` (`19.0 GiB` phys RAM)** on a 32 GB M5!

### Operational Notes on L4 Optimization & Colab A100 Availability
- **Do not enable `cache_implementation="static"` for interactive L4 runs:** On `transformers 5.24.0` (`attn=sdpa`), default dynamic KV caching generated `128` tokens in **`13.17s` (`9.72 tok/s`)**, whereas `cache_implementation="static"` triggered a cold `torch._inductor` compile (`Not enough SMs to use max_autotune_gemm mode`) taking **`164.89s` (`0.78 tok/s`)**. Keep default `sdpa` dynamic caching for single-cell exploration and use `vLLM`/`SGLang` for high-throughput screens.
- **Colab A100 pool contention:** During peak hours, Colab Pro A100 allocation requests frequently time out and downselect to L4 or T4—making **L4 (`bfloat16`)** the most dependable native-precision runtime for everyday interactive use.

---

## 3c. LiteRT-LM, Air-Gapped Antigravity Agents, & Prefix-Caching Analysis

Following Google's December 2026 [LiteRT desktop accelerators](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/) and [LiteRT-LM + Google Antigravity SDK integration](https://developers.google.com/edge/litert-lm/integrations/antigravity), we benchmarked four follow-on capabilities on Apple M5 (32 GB, macOS 26.7.3 & macOS 27.3):

1. **INT8 `.litertlm` Export & Metal GPU / CPU Runtime ([`docs/LITERT_SPIKE.md`](LITERT_SPIKE.md) · [`rung1_m5_litert_wi8.json`](../examples/outputs/rung1_m5_litert_wi8.json)):** `litert-torch==0.11.1` exports `google/cellgemma-e4b` (`282,240` whole-gene tokens + PLE) to a single `7.25 GiB` bundle (`19.96 tok/s`, **`2.59 GiB` physical RAM**, Stage 2 LFC `ρ = 0.9953`, `r = 0.9980` vs. Colab L4 `bfloat16`). **Critical guardrail:** Pass `activation_data_type=litert_lm.ActivationDataType.FLOAT32` (LiteRT-LM's default GPU `fp16` activations trigger the same Gemma 4 `<pad>` collapse as Colab T4).
2. **macOS 27.3 Apple Core AI (ANE) NPU Split Verdict ([`docs/LITERT_SPIKE.md` §6](LITERT_SPIKE.md#6-follow-up-cellgemma-oio-live-macos-273-apple-core-ai-ane-spike) · [`rung1_m5_litert_coreai_ane.json`](../examples/outputs/rung1_m5_litert_coreai_ane.json)):** Verified live on macOS 27.3 (`Build 26C62`) with `ai-edge-litert-sdk-apple-coreai==2.5.0` and `coreai-core==1.0.0`:
   - **CellGemma (`google/cellgemma-e4b`) on ANE — NO-GO:** `precision=preserve` (FP32) fails Apple's ANE compiler (`ANECCompile() FAILED`, as ANE cannot emit float32 outputs), while `precision=fp16` compiles and executes in just **`1.31 GiB` RAM** (`290.3s` cold / `15.9s` warm, `6.45 tok/s`) but suffers FP16 collapse into a `+UBA52 -PGAM1` loop (**`0/128` Stage 1 overlap**, union-residual `ρ = -0.0147` despite a misleading `0.9831` all-gene Spearman `ρ` from the shared baseline).
   - **Conversational Orchestrator (`gemma-4-E2B-it_coreai_4k.litertlm`) on ANE — GO:** Runs natively on `Backend.NPU()` at **`34.1–40.8 tok/s`** (`43.3s` first compile / **`1.11s` warm load**, **`0.45 GiB` RAM**, `55.8 ms` warm TTFT) and **`0.32–0.68 GiB` RAM** inside `Agent(LiteRTAgentConfig(..., backend=LiteRTBackend.NPU))` (`12.21s` E2E tool call with `spec_on` vs. `12.87s` `spec_off`) once default coding tools are trimmed via `CapabilitiesConfig(enable_subagents=False, enabled_tools=[])` to fit inside the `4,096`-token ceiling (untrimmed harness hits `4198 >= 4096`). **Recommended macOS 27+ topology:** Heterogeneous **ANE Orchestrator (`~0.5 GiB`) + Metal GPU `FLOAT32` CellGemma (`2.59 GiB`)**.
3. **Air-Gapped Dual-Local-Model Agent & Offline Grounding ([`docs/OFFLINE_AGENT_SPIKE.md`](OFFLINE_AGENT_SPIKE.md) · [`scripts/offline_grounding.py`](../scripts/offline_grounding.py)):** `Agent(LiteRTAgentConfig(gemma-4-E4B-it-gpu.litertlm))` orchestrates isolated local CellGemma subprocesses with zero cloud API keys (`1.99–2.03 GiB` RAM, `3/3` core skill evals PASS). Pairing with `scripts/offline_grounding.py` (`data/offline/`, `1.05 MB` static MSigDB/GO GMT + 45,633 HGNC symbols + RDKit Kekulé→aromatic SMILES normalization) passes `exercise_cellgemma_skill.py --mode fast --offline` (`7/7 PASS`) with sockets hard-blocked.
4. **Prefix Caching & Prompt-Ordering Analysis ([`scripts/prefix_cache_bench.py`](../scripts/prefix_cache_bench.py) · [`m5_mlx_prefix_cache_bench.json`](../examples/outputs/m5_mlx_prefix_cache_bench.json)):**

| Regime / Measurement (Apple M5, Tahoe Cell 0, `4,128` prompt tok) | Uncached | Prompt-Cached / Cloned | Takeaway |
| :--- | :---: | :---: | :--- |
| **Cross-Drug LCP (Panobinostat vs. Trametinib / Bortezomib / Doxorubicin)** | `4,139–4,180` tok | **`65` tok (`1.56–1.57%`)** shared | `{PERTURBATION}` precedes `Source:` in CellGemma's schema, structurally capping cross-drug prefix sharing at `~1.6%` (reordering `Source:` first would jump sharing to **`4,073` tok / `97.4–98.4%`**). |
| **Same-Drug `5×` `T=0.7` Consensus (`mlx-lm` BF16, `256` tok)** | `127.15s` (`TTFT 2.26–3.42s`) | **`115.24s`** (`clone 0.12–0.23 ms`, `TTFT 0.28–0.54s`) | **`~7.7×` TTFT cut**, **`1.103×` total speedup**, **5/5 identical seed-for-seed top-5 genes**, `5/5` distinct stochastic runs (`HSP90AA1`/`H1-0`/`H3-3B`/`NDRG1`/`SMAD3`/`CA12` all `5/5` recurrence). Note `can_trim_prompt_cache=False` (Gemma 4 `RotatingKVCache`). |
| **Same-Drug Consensus (`litert-lm` INT8 Metal GPU `FLOAT32`)** | `8.23s` prefill / rep | **`0.000s` `Session.clone()`** (`20.7 tok/s` dec) | Saves `~74s` prefill across `10×` replicates (`~1.29×` for `512`-tok runs); omit fixed `seed` before cloning so RNG state is not duplicated. |
| **Same-Drug Batched Consensus (`cellgemma-mlx-tuned`, `B=10 × 1,024` tok)** | `~16.4 min` (L4) | **`63.53s` (`161.2 tok/s`)** | Because autoregressive decode dominates wall clock over prefill, **batched decoding** beats sequential prefix caching by `~4–6×` on Apple Silicon. |

---

## 4. Progressive 3-Rung "Hello World" Walkthrough

### Rung 1 — Stage 1 Smoke Test (Panobinostat `0.5 µM`, Tahoe Cell 0)
Running the exact Gemma 4 turn wrapper (`add_special_tokens=False`, `do_sample=True`, `temperature=0.7`, `seed=42`, `max_new_tokens=512`) on control cell `95_006_105-lib_1873` (`19,720` genes, `7,723` non-zero at baseline):
- **Latency & VRAM:** `49.49s` (`10.34 tok/s`), `15.15 GB` peak CUDA VRAM.
- **Output structure:** Strictly interleaved `+GENE -GENE +GENE -GENE ...` (`128` valid `+GENE` and `128` valid `-GENE` — 100% valid HGNC symbols!).
- **Top 10 `+GENE`:** `H1-0`, `AREG`, `H3-3B`, `HSP90AA1`, `DHRS2`, `ARL6IP1`, `EXT1`, `MKI67`, `JPT1`, `RRM2`.
- **Top 10 `-GENE`:** `MDM2`, `CA12`, `FNDC3B`, `SMAD3`, `PTPRJ`, `NDRG1`, `SPTBN1`, `SERPINE1`, `GRB10`, `SOD2`.
- **Biological sanity check:** Panobinostat is a pan-HDAC inhibitor. CellGemma's top predictions immediately recover textbook HDACi biomarkers—linker histone **`+H1-0`**, **`+H3-3B`**, and **`+DHRS2`** (classic HDACi transcriptional response gene)—alongside repression of hypoxia/EMT/p53-axis genes (`-MDM2`, `-CA12`, `-NDRG1`, `-SMAD3`, `-SERPINE1`).

### Rung 2 — Stage 2 `ExpressionDecoder` Quantitative LFC
Passing the Rung 1 Stage 1 output through `decoders/tahoe/model.safetensors` reconstructed all **19,720 genes in `27.63 ms`** (`253` non-zero residual genes decoded, `predicted_lfc` range `[-0.357, +0.315]`):

![Panobinostat 0.5 uM Top 15 Up and Down Genes](../examples/outputs/rung2_panobinostat_lfc.png)

Full top-100 DEG table: [`examples/outputs/rung2_panobinostat_top_degs.csv`](../examples/outputs/rung2_panobinostat_top_degs.csv).

### Rung 3 — 4-Drug Mini Virtual Screen + Automated Enrichr Grounding
We swept 4 mechanistically distinct small molecules at `0.5 µM` on the same Tahoe control cell (`95_006_105-lib_1873`), fetching verified Isomeric/Canonical SMILES directly from PubChem's REST API rather than LLM memory:

| Drug | Mechanism of Action | L4 Time (512 tok) | Top 5 Stage 1 `+GENE` | Top 5 Stage 1 `-GENE` | Top Downregulated MSigDB Hallmark (Enrichr) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Panobinostat** | Pan-HDAC inhibitor | `49.49s` | `H1-0`, `AREG`, `H3-3B`, `HSP90AA1`, `DHRS2` | `MDM2`, `CA12`, `FNDC3B`, `SMAD3`, `PTPRJ` | `Hypoxia` (`11/200`, `adj p=1.83e-07`) |
| **Trametinib** | MEK1/2 inhibitor | `49.47s` | `RPS27A`, `RPS19`, `RPL26`, `RPS17`, `RPL7` | `FNDC3B`, `STC1`, `LRP1`, `GRB10`, `NPC1` | `TNF-alpha Signaling via NF-kB` (`10/200`, `adj p=2.34e-06`) |
| **Bortezomib** | 26S Proteasome inhibitor | `50.03s` | `MT2A`, `ACTG1`, `VIM`, `LDHB`, `PFN1` | `PDLIM5`, `ETNK1`, `ZBTB20`, `NPC1`, `AHI1` | `UV Response Dn` (`7/144`, `adj p=2.86e-04`) |
| **Doxorubicin** | Topoisomerase II / DNA damage | `50.38s` | `RPS27A`, `MT2A`, `VIM`, `RPS17`, `HSP90AA1` | `RAB1A`, `ETNK1`, `FTH1`, `GRB10`, `AKT3` | `Androgen Response` (`6/100`, `adj p=3.61e-04`), `Mitotic Spindle` (`adj p=1.05e-03`) |

![CellGemma 4-Drug Mini Virtual Screen Heatmap](../examples/outputs/rung3_virtual_screen_heatmap.png)

**Key Quantitative & Methodological Insights:**
1. **Orthogonal Epigenetic Signature:** Panobinostat's Top-50 Stage 1 `+GENE` Jaccard overlap against Trametinib, Bortezomib, and Doxorubicin is just **`0.031`** across the board—demonstrating sharp mechanism-specific separation on the exact same control cell.
2. **`mean_global_delta` vs. `residual_delta` Trap:** Even with `0.031` Top-50 `+GENE` overlap, genome-wide `predicted_lfc` Pearson correlation stayed `0.48–0.81` across all 4 drugs, and `Cytoplasmic Translation (GO:0002181)` topped upregulated enrichment for all four. Why? Because `predicted_lfc = mean_global_delta + residual_delta`—the dataset-wide `mean_global_delta` is shared across every drug! **Always inspect drug-specific `residual_delta` (Stage 1 `+GENE`/`-GENE`) alongside total `predicted_lfc`** when comparing mechanisms of action.

Supporting data: [`examples/outputs/rung3_screen_summary.json`](../examples/outputs/rung3_screen_summary.json), [`examples/outputs/rung3_signature_lfc.csv`](../examples/outputs/rung3_signature_lfc.csv), [`examples/outputs/rung3_enrichment.csv`](../examples/outputs/rung3_enrichment.csv).

### Bonus Modality — CRISPR Knockdown (`MYC` on `k562`)
To verify the second modality bundled in `controls_sample.json` without changing Stage 1 weights, we ran a live **`MYC` CRISPRi knockdown** on `k562` control cell `GGGACCTGTCATGGCC-1` (`18,238` genes) using `kg_sentences.json["MYC"]` (`19,881` genes bundled) and `decoders/k562/` on L4 (`bfloat16`):
- **Latency & VRAM:** `4,484` prompt tokens, `512` new tokens in **`51.38s` (`9.97 tok/s`)**, `15.11 GB` peak CUDA VRAM, Stage 2 `k562` decoder in **`26.85 ms`** (`128 +GENE` / `128 -GENE`, 100% valid HGNC).
- **Enrichr Pathway Grounding (Stage 1 Residual):**
  - **Upregulated (`+GENE`):** `MSigDB_Hallmark_2020: Heme Metabolism` (**`21/200`, `adj p = 1.37e-20`**) and `p53 Pathway` (`adj p = 1.28e-03`) — led by erythroid differentiation and heme-synthesis markers **`GYPB`**, **`ALAS2`**, **`SLC25A37`**, **`BLVRB`**, **`HBZ`**, **`HBG2`**, and **`UROD`**. *(In K562 erythroleukemia cells, `MYC` suppresses erythroid maturation, so `MYC` knockdown strongly derepresses hemoglobin/heme biosynthesis.)*
  - **Downregulated (`-GENE`):** `GO_Biological_Process_2023: Cytoplasmic Translation (GO:0002181)` (**`48/93`, `adj p = 2.10e-87`**) — led by canonical direct `MYC` targets **`SRM`**, **`C1QBP`**, **`PAICS`**, **`NPM1`**, and ribosomal subunits (`RPL38`, `RPL12`, `RPL36`, `RPL7`).

![K562 MYC CRISPR Knockdown Top 15 Up and Down Genes](../examples/outputs/bonus_k562_myc_knockdown_lfc.png)

Full structured output: [`examples/outputs/bonus_k562_myc_knockdown.json`](../examples/outputs/bonus_k562_myc_knockdown.json).

---

## 5. Turning Your Coding Agent into a "CellGemma Analyst"

All verified prompt schemas, decoder loaders, T4/L4 guardrails, `colab-mcp` timeout rules, PubChem SMILES validation, and Enrichr/MyGene grounding patterns are packaged as a portable Agent Skill:
- Skill entry point: [`skills/cellgemma-analyst/SKILL.md`](../skills/cellgemma-analyst/SKILL.md)
- Reference modules: [`prompt_schema.md`](../skills/cellgemma-analyst/references/prompt_schema.md), [`decoders.md`](../skills/cellgemma-analyst/references/decoders.md), [`enrichment.md`](../skills/cellgemma-analyst/references/enrichment.md)
- Workspace pointer: [`AGENTS.md`](../AGENTS.md)

---

## 6. Research-Only Caveat & Compute-Unit Hygiene

- **Not for Clinical Use:** CellGemma predictions and pathway enrichments are *in silico* statistical hypotheses derived from public perturbation screens. They require independent wet-lab validation and must never be used for clinical diagnosis or patient care.
- **Disconnect Idle GPUs:** Always release your Colab GPU runtime (**Runtime → Disconnect and delete runtime**, or `google.colab.runtime.unassign()`) when finished so idle notebooks do not burn compute units.
