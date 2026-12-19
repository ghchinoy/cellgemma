# Spike Memo (`cellgemma-8vx` + `cellgemma-oio`): LiteRT-LM (`.litertlm`) Export & Desktop Accelerators for `google/cellgemma-e4b`

> **Verdict:** **GO for CellGemma on Metal GPU (`ActivationDataType.FLOAT32`) & CPU XNNPACK · NO-GO for CellGemma on Apple Core AI ANE (`fp16` precision collapse) · GO for Conversational Orchestrator on Apple Core AI ANE (`macOS 27+`, `0.58–0.65 GiB` RAM, `40.8 tok/s`)**  
> **Dates:** 2026-12-19 (`macOS 26.7.3` baseline + `macOS 27.3` Core AI ANE follow-up) · **Host:** Apple M5 (32 GB unified RAM) · **JSON Receipts:** [`examples/outputs/rung1_m5_litert_wi8.json`](../examples/outputs/rung1_m5_litert_wi8.json) · [`examples/outputs/rung1_m5_litert_coreai_ane.json`](../examples/outputs/rung1_m5_litert_coreai_ane.json)

---

## 1. Motivation & References

This spike evaluates whether Google DeepMind's **`google/cellgemma-e4b`** (dense Gemma 4 E4B with an extended `282,240`-token whole-gene vocabulary and Per-Layer Embeddings) can be exported into a single portable **`.litertlm`** bundle and accelerated using Google's December 2026 LiteRT desktop stack—closing the non-Mac desktop gap (Windows/Linux Intel Core Ultra NPUs and NVIDIA RTX workstations) while evaluating Apple Silicon's Core AI / Neural Engine path.

**Primary References:**
- Google Developers Blog — [Run Gemma 4 faster on desktop with new LiteRT accelerators](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/) (Apple Core AI ANE blocked attention, NVIDIA TensorRT-RTX, Intel OpenVINO NPU)
- Google AI Edge Docs — [LiteRT-LM Integration with Google Antigravity SDK](https://developers.google.com/edge/litert-lm/integrations/antigravity) (`LiteRTAgentConfig`, local offline agent orchestration)

---

## 2. Executive Gate Summary

| Kill-Fast Gate | Verdict | Measured Evidence |
| :--- | :---: | :--- |
| **1. Extended `282K` Vocab + PLE Export** | **PASS** | `litert-torch==0.11.1` (`Gemma4Extension`) natively recognizes `model_type: gemma4_text`, externalizes the `282,240`-token embedder (`692 MB`) and Per-Layer Embedder (`2.8 GB`), and packages a single **`7.25 GiB`** INT8 (`dynamic_wi8_afp32`) `model.litertlm` in **9m 50s** on a 32 GB Mac. |
| **2. Raw Non-Conversational Prompt Parity** | **PASS** | `litert_lm` (`0.21.0`) supports `apply_prompt_template=False` (CLI: `--no-template`). Passing explicit `<bos>` reproduces **`last_prefill_token_count == 4,128` (exact parity)** with zero chat-template interference. *(Omitting `<bos>` yields `4,127` tokens because raw mode does not auto-prepend `<bos>`.)* |
| **3. INT8 Biological Fidelity vs. Colab L4 `bfloat16`** | **PASS** *(with mandatory `FLOAT32` guardrail)* | **Critical Trap Found:** LiteRT-LM's GPU backend defaults text-decoder activations to `fp16`, causing **100% `<pad>` collapse (`0` genes)**—an exact desktop mirror of the Colab T4 `float16` overflow trap. Setting **`ActivationDataType.FLOAT32`** fixes Metal GPU completely: **`10/10` (`1.0`) Top-10 `+GENE`/`-GENE`**, **`64/64` (`1.0`) Top-64 `-GENE`**, Stage 1 Top-64 Spearman **`ρ = 0.9957` (`+`) / `0.9973` (`-`)**, and **Stage 2 all-19,720-gene LFC `ρ = 0.9953` (`r = 0.9980`)** (exceeding our `>= 0.99` gate). |
| **4. Desktop Accelerators (Apple Core AI ANE & Non-Mac)** | **SPLIT VERDICT (`cellgemma-oio`)** | **Verified live on macOS 27.3 (`26C62`):** `ai-edge-litert-sdk-apple-coreai==2.5.0` + `coreai-core==1.0.0` loads and runs `Backend.NPU()` cleanly. **For CellGemma (`google/cellgemma-e4b`):** **NO-GO on ANE**—`precision=preserve` (FP32) fails Apple's ANE compiler (`ANECCompile() FAILED`), while `precision=fp16` compiles and executes in **`1.31 GiB` RAM** (`6.45 tok/s`) but collapses into a 2-gene repetition loop (`0/128` Stage 1 overlap, union-residual `ρ = -0.0147`). **For the Conversational Orchestrator (`gemma-4-E2B-it_coreai_4k.litertlm`):** **GO on ANE** (`40.83 tok/s`, **`0.58–0.65 GiB` RAM** inside `LiteRTAgentConfig(backend=LiteRTBackend.NPU)` with trimmed `CapabilitiesConfig`). **Best Mac pairing:** Orchestrator on ANE + CellGemma on Metal GPU `FLOAT32` (`19.96 tok/s`, `2.59 GiB` RAM, `ρ = 0.9953`). |

---

## 3. Empirical Benchmark Results (Tahoe Cell 0, Panobinostat `0.5 µM`, `4,128` Prompt Tokens, `512` Greedy Tokens)

All measurements recorded live on **Apple M5 (32 GB, macOS 26.7.3)** with `litert-torch==0.11.1`, `litert-lm==0.21.0`, `ai-edge-litert==2.4.1`, and `transformers==5.27.1`, compared against our committed Colab L4 `bfloat16` (`examples/outputs/rung1_l4_bf16.json`) and M5 MLX 8-bit (`examples/outputs/rung1_m5_mlx_8bit.json`) baselines:

| Runtime & Precision | Artifact Size | Peak Memory (`phys_footprint` / VRAM) | Prefill (`4,128` tok) | Decode (`512` tok) | `+GENE` / `-GENE` Top-10 vs. L4 | Stage 1 Top-64 Spearman `ρ` (`+` / `-`) | Stage 2 19,720-Gene LFC (`ρ` / `r`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Colab NVIDIA L4 (`bfloat16`)** *(Reference)* | `14.40 GB` | `15.15 GB` VRAM | — | `10.43 tok/s` (`49.1s`) | `10/10` / `10/10` | `1.000` / `1.000` | `1.000` / `1.000` |
| **M5 `cellgemma-mlx-tuned` (`bfloat16` + compact)** | `14.53 GiB` | `16.0 GiB` | — | **`24.6 tok/s`** (`20.8s`) | `10/10` / `10/10` | `1.000` / `1.000` | `1.000` / `1.000` |
| **M5 Stock `mlx-lm` 8-bit (`g64`)** | `7.68 GiB` | `8.31 GiB` | — | `18.86 tok/s` (`30.5s`) | `10/10` / `10/10` | `0.996` / `0.998` | — |
| **M5 LiteRT-LM INT8 (`Metal GPU + FLOAT32`)** | **`7.25 GiB`** | **`2.59 GiB`** *(mmap'd PLE)* | **`501.6 tok/s`** (`8.23s`) | **`19.96 tok/s`** (`25.65s` dec / `33.88s` tot) | **`10/10`** / **`10/10`** | **`0.9957`** (`60/64`) / **`0.9973`** (`64/64`) | **`0.9953`** / **`0.9980`** |
| **M5 LiteRT-LM INT8 (`CPU XNNPACK + FLOAT32`)** | `7.25 GiB` | **`2.03 GiB`** | `196.9 tok/s` (`20.97s`) | `5.05 tok/s` (`101.49s` dec) | `8/10` / `10/10` | `0.9410` (`59/64`) / `0.9750` (`59/64`) | `0.9936` / `0.9871` |
| **M5 LiteRT-LM INT8 (`Metal GPU default FLOAT16`)** | `7.25 GiB` | `1.92 GiB` | `600.8 tok/s` (`6.88s`) | `19.44 tok/s` *(BROKEN)* | **`0/10` / `0/10`** (`<pad>` collapse) | `N/A` | `N/A` |
| **M5 LiteRT-LM INT8 (`Apple Core AI ANE fp16`, macOS 27.3)** | `7.90 GiB` | **`1.31 GiB`** | `147.6 tok/s` (`28.40s`) | `6.45 tok/s` *(BROKEN)* | **`0/10` / `0/10`** (`+UBA52 -PGAM1` loop) | `N/A` (`0/128` shared) | `0.9831`* / `0.6472` *(res `ρ = -0.0147`)* |
| **M5 LiteRT-LM INT8 (`Apple Core AI ANE preserve`, macOS 27.3)** | `7.90 GiB` | — | — | — | **Compile failed (`466s`)** | `N/A` | `N/A` (`ANECCompile()` rejects FP32 outputs) |

> *Methodological note on all-gene Spearman `ρ`:* Even when ANE `fp16` produces **`0/128` overlap** with Colab L4 `bfloat16` (repeating `+UBA52 -PGAM1` verbatim), all-19,720-gene LFC Spearman `ρ` still reads `0.9831` because `19,466` untouched genes share the Tahoe `mean_delta_global` baseline. **Never validate a CellGemma runtime on genome-wide Spearman `ρ` alone**—always gate on Stage 1 Top-64 overlap and union-residual `ρ`/`r` (`-0.0147` / `-0.0100` here vs. `0.9273` / `0.9965` on Metal GPU `FLOAT32`).

### Why the `2.59 GiB` Physical RAM Footprint Matters
Because `litert-torch` externalizes the `282,240`-token embedder (`692 MB`) and Per-Layer Embedder (`2.8 GB`) and LiteRT-LM memory-maps externalized weights (`externalize_weights=True`), resident physical RAM (`footprint -p`) during Metal GPU inference is only **`2.59 GiB`**—more than **3× lower** than stock `mlx-lm` 8-bit (`8.31 GiB`). That unlocks two concrete capabilities:
1. **8–16 GB laptops** (including non-GPU CPU-only machines via XNNPACK at `2.03 GiB` RAM) can run private local CellGemma screens with L4-equivalent LFC fidelity.
2. **Dual-Local-Model Offline Agents (`cellgemma-8rt`):** A local `LiteRTAgentConfig` Gemma 4 orchestrator and a `2.59 GiB` CellGemma `.litertlm` simulator can comfortably co-exist on a 32 GB machine without memory thrashing.

---

## 4. Reproducible Export Recipe & Discovered Gotchas

### Verified Export Command (32 GB Apple Silicon Mac)
Run inside an isolated Python 3.12 environment (`uv pip install litert-lm==0.21.0 litert-torch==0.11.1`):

```bash
litert-torch export_hf google/cellgemma-e4b \
  --output_dir=./cellgemma_wi8 \
  --target=cpu_gpu \
  --quantization_recipe=dynamic_wi8_afp32 \
  --prefill_lengths=512 \
  --cache_length=8192 \
  --llm_metadata_max_num_tokens_override=8192 \
  --experimental_lightweight_conversion=True \
  --bundle_litert_lm=True \
  --litert_lm_llm_metadata_override=none \
  --jinja_chat_template_override=""
```

### Five Export & Runtime Traps Caught During This Spike
1. **LiteRT-LM GPU `FLOAT16` Silent `<pad>` Collapse (CRITICAL):** Just like Colab Tesla T4's `bnb_4bit_compute_dtype=float16` overflow, LiteRT-LM's default GPU text-decoder activation dtype (`fp16`) overflows Gemma 4 E4B intermediate activations and emits 100% `<pad>` tokens at `~19.4–21.7 tok/s`. **Always pass `activation_data_type=litert_lm.ActivationDataType.FLOAT32`** when creating `litert_lm.Engine(...)`.
2. **Explicit `<bos>` Required with `apply_prompt_template=False`:** Raw session mode does **not** auto-prepend `<bos>`. Omitting `<bos>` yields `4,127` prefill tokens instead of `4,128`. Always pass `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`.
3. **32 GB RAM Export Envelope (`SIGKILL 137`):** Exporting two prefill signatures (`128,1024`) at `cache_length=16384` without `--experimental_lightweight_conversion=True` hit macOS jetsam OOM (`exit 137`) during `Run LiteRT Converter Passes` after 11 minutes. Using `--experimental_lightweight_conversion=True` with a single `--prefill_lengths=512` and `--cache_length=8192` completed cleanly in `9m 50s`.
4. **Converter V2 & `model_dtype=bfloat16` Blockers on macOS:**
   - `--model_dtype=bfloat16` fails in `litert_torch` flatbuffer lowering (`TypeError: Got unsupported ScalarType BFloat16` in `tensor.cpu().numpy()`). Leave default `float32` trace dtype.
   - `--use_v2=True` requires `tf-nightly` (no `cp312-macosx_arm64` wheel on PyPI as of Dec 2026), and installing `tensorflow==2.22.0` alongside `litert-converter` triggers an LLVM CLI flag collision (`Option 'info-output-file' registered more than once!`). Keep default `use_v2=False`.
5. **Apple Core AI ANE OS Floor (`macosx_27_0_arm64`):** `ai-edge-litert-sdk-apple-coreai==2.5.0` builds a `macosx_27_0_arm64` wheel requiring **macOS 27.0+**. On macOS 26.7.3, `Backend.NPU()` raises `RuntimeError: Apple CoreAI dispatch library (libLiteRtDispatch_AppleCoreAI.dylib) was not found`.

---

## 5. Bonus Probe: `Session.clone()` & Prompt-Order Finding (Feeds `cellgemma-2qf`)

We probed `session.clone()` after prefilling the `4,128`-token Panobinostat prompt on Metal GPU (`FLOAT32`):
- **Instantaneous KV-cache cloning:** `base_sess.clone()` took **`0.000s`**, skipping the entire `8.23s` prefill and decoding immediately at **`20.6–20.7 tok/s`** (`~74s` of prefill saved across a `10×` consensus run!).
- **RNG state gotcha:** When `base_sess` was initialized with a fixed `seed=42`, `clone()` duplicated the RNG state, causing all 3 cloned replicates to emit identical tokens. For stochastic `T=0.7` consensus replicates, test `seed=None` (or per-session reseeding) in `cellgemma-2qf`.
- **Prompt-ordering constraint:** Because CellGemma's verbatim schema places `{PERTURBATION}` (drug name, SMILES, dose) **before** `Source:` and `Mean Global prediction:`, cross-drug sweeps share only the ~45-token `PREAMBLE` prefix—so KV cloning / prefix caching primarily accelerates **`5–10×` stochastic consensus replicates of the same drug + cell**, not distinct-drug sweeps.

---

## 6. Follow-Up (`cellgemma-oio`): Live macOS 27.3 Apple Core AI (ANE) Spike

After upgrading the same Apple M5 (32 GB) host to **macOS 27.3 (`Build 26C62`)**, we installed `litert-torch-nightly==0.12.0.dev20261219`, `ai-edge-litert-nightly==2.6.0.dev20261218` (which adds `ai_edge_litert.aot.vendors.apple_coreai`), `ai-edge-litert-sdk-apple-coreai==2.5.0`, `coreai-core==1.0.0`, `litert-lm==0.21.0`, and `google-antigravity==0.1.24`, and evaluated both Google references end-to-end ([LiteRT Desktop Accelerators](https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/) · [LiteRT-LM + Antigravity SDK](https://developers.google.com/edge/litert-lm/integrations/antigravity)). Full JSON receipt: [`examples/outputs/rung1_m5_litert_coreai_ane.json`](../examples/outputs/rung1_m5_litert_coreai_ane.json).

### 6a. `google/cellgemma-e4b` on Apple Core AI ANE (`Backend.NPU()`) — NO-GO
We exported `google/cellgemma-e4b` with `--target=npu`, `--split_cache=True`, `--attention_kv_block_size=1024`, `--prefill_lengths=512`, `--cache_length=8192`, `TF_LITE_AUX` (externalized RoPE + split KV cache updates), and AOT-compiled with `apple_coreai` (`APPLE_SILICON`) across both compiler precision modes:
1. **`apple_coreai_precision="preserve"` (FP32 quantized compute/outputs):** Fails Apple's on-device ANE compiler during `DispatchDelegate::Initialize prefill_512` after `466s`:
   `Error Domain=com.apple.appleneuralengine.compiler Code=1 "_ANECompiler : ANECCompile() FAILED ... MLIR MPS to ANEC conversion failed (default/nonbonded phase)"`.
   This matches `ai_edge_litert/aot/vendors/apple_coreai/core/options.py`, which explicitly notes that *the Apple Neural Engine cannot write float32 outputs*.
2. **`apple_coreai_precision="fp16"` (native ANE FP16 + 48 host CPU `CAST` ops):** Compiles and executes end-to-end on `Backend.NPU()` (`290.32s` cold compile, **`15.88s` warm cached load**, **`1.31 GiB` physical RAM**—the lowest RAM footprint measured across all CellGemma runtimes!), at `147.6 tok/s` prefill and `6.45 tok/s` decode (`4,128` prompt tokens). However, just like Colab T4 `float16` and Metal GPU default `fp16`, Gemma 4 E4B `cellgemma-e4b` suffers **total FP16 numerical collapse** into a 2-gene repetition loop (`+UBA52 -PGAM1 +PGAM1 -PGAM1 ...`), scoring **`0/128` Stage 1 overlap** and **union-residual `ρ = -0.0147` (`r = -0.0100`)** against Colab L4 `bfloat16`.
3. **Why ANE is also slower than Metal GPU for this unstacked export (and why optimizing graph layout won't rescue `fp16`):** Inspecting Google's official `gemma-4-E2B-it_coreai_4k.litertlm` via `litert-lm unpack` reveals that Google optimizes ANE speed using `split_cache_combined_layers=True`, `sliding_window_ring_buffer_size=544`, `prefill_lengths=[128]`, and `experimental_use_fp16=True` (collapsing 56 per-layer I/O tensors down to 12 stacked FP16 tensors). While that layout speeds up ANE throughput dramatically, ANE's compute remains **FP16**, which cannot preserve `google/cellgemma-e4b`'s `bfloat16`-trained activation dynamic range.

*(Engineering note: `ai-edge-litert-nightly==2.6.0.dev20261218`'s `apple_coreai/core/{compiler,dtypes}.py` contained unquoted `memoryview[int]` type annotations that raise `TypeError` on Python 3.12 without `from __future__ import annotations`, and `split_cache=True` NPU bundles strictly require `TF_LITE_AUX` via `export_auxiliary_model`.)*

### 6b. Official Control & Antigravity Orchestrator (`gemma-4-E2B-it_coreai_4k.litertlm`) on ANE — GO
To separate host/OS issues from CellGemma's FP16 precision sensitivity, we benchmarked Google's official precompiled `gemma-4-E2B-it_coreai_4k.litertlm` (`3.19 GiB`, `Max Context Tokens: 4096`, `Supports Function Call: YES`, `Speculative Decoding: YES`) on the exact same macOS 27.3 M5 host:
- **Direct `litert_lm.Engine(..., backend=Backend.NPU())`:** `43.27s` first-ever compile/load (**`1.11s` warm cached load**), **`0.45 GiB` resident RAM**, **`40.83 tok/s`** short decode (`39` tok) and **`34.13–35.07 tok/s`** sustained `200`-token decode (`spec_off` vs. `spec_on`, **`476–2,085 tok/s`** prefill, **`55.8 ms` warm TTFT**), with coherent domain output and zero errors.
- **Google Antigravity SDK (`Agent(LiteRTAgentConfig(..., backend=LiteRTBackend.NPU))`):**
  - **4K Context Trap Caught:** Default `LiteRTAgentConfig` injects Antigravity's built-in coding tool definitions (`4,198` tokens), immediately hitting `RESOURCE_EXHAUSTED: 4198 >= 4096` on the `4k` Core AI bundle.
  - **Clean Fix:** Passing `capabilities=CapabilitiesConfig(enable_subagents=False, enabled_tools=[])` and concise `CustomSystemInstructions(...)` brings the harness well under `4,096` tokens:
    - **Warm init (cached ANE):** **`2.98s`** (`spec_off`) / **`2.45s`** (`spec_on`)
    - **Orchestrator resident RAM (`footprint -p`):** **`0.32–0.68 GiB`**—more than **3× lower** than GPU `gemma-4-E4B-it-gpu.litertlm` (`~2.0 GiB`)
    - **Offline tool-calling round trip (`lookup_gene_symbol("CDKN1A")` + synthesis):** **`12.87s`** (`spec_off`) / **`12.21s`** (`spec_on`, `5.1%` faster), calling our offline HGNC tool cleanly with zero Metal GPU contention and zero cloud API keys.

### 6c. Recommended Heterogeneous Apple Silicon Split (macOS 27+)

| Role in Dual-Local-Model Stack | Recommended Accelerator | Model & Precision | Resident RAM | Speed & Fidelity |
| :--- | :--- | :--- | :---: | :--- |
| **Conversational Agent Brain (Orchestrator)** | **Apple Core AI ANE (`LiteRTBackend.NPU`)** | `gemma-4-E2B-it_coreai_4k.litertlm` *(trimmed `CapabilitiesConfig`)* | **`0.58–0.65 GiB`** | **`40.8 tok/s`** raw (`2.5s` warm init), keeps Metal GPU 100% free |
| **Non-Conversational Biology Simulator** | **Metal GPU (`ActivationDataType.FLOAT32`)** *(or MLX `BF16`/`8-bit`)* | `google/cellgemma-e4b` INT8 `.litertlm` (`FLOAT32` activations) | **`2.59 GiB`** | **`19.96 tok/s`** (`501.6 tok/s` prefill), **Stage 2 LFC `ρ = 0.9953` (`r = 0.9980`)** |

Together, the heterogeneous **ANE Orchestrator + Metal GPU `FLOAT32` CellGemma** stack fits inside **`~3.2 GiB` physical RAM**—leaving zero GPU contention during agent orchestration and preserving full `bfloat16`/FP32 biological fidelity.

---

## 7. Remaining Non-Mac Outlook

- **Windows / Linux Desktop Accelerators:** Evaluate the same `litert-torch` `dynamic_wi8_afp32` export recipe on **NVIDIA TensorRT-RTX** (`ai-edge-litert-sdk-nvidia`, verifying whether BF16/FP32 activations avoid the `fp16` collapse) and **Intel Core Ultra OpenVINO NPU** (`litert-lm-api[intel]`).
