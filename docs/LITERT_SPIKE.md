# Spike Memo (`cellgemma-8vx`): LiteRT-LM (`.litertlm`) Export & Desktop Accelerators for `google/cellgemma-e4b`

> **Verdict:** **GO (Conditional on `ActivationDataType.FLOAT32` for GPU; OS-Gated on macOS 27+ for Apple Core AI ANE)**  
> **Date:** 2026-12-19 · **Host:** Apple M5 (32 GB unified RAM, macOS 26.7.3) · **JSON Receipt:** [`examples/outputs/rung1_m5_litert_wi8.json`](../examples/outputs/rung1_m5_litert_wi8.json)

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
| **4. Desktop Accelerators (Apple Core AI ANE & Non-Mac)** | **CONDITIONAL GO** | **Apple Core AI (ANE):** `ai-edge-litert-sdk-apple-coreai==2.5.0` builds a **`macosx_27_0_arm64`** wheel (requires **macOS 27.0+**); `Backend.NPU()` fails cleanly on macOS 26.7.3. **Today:** Metal GPU (`19.96 tok/s`, **`2.59 GiB` physical RAM**) and CPU XNNPACK (`5.05 tok/s`, **`2.03 GiB` RAM**, Stage 2 `ρ = 0.9936`) both work out of the box—and the same `.litertlm` pipeline targets Windows/Linux Intel OpenVINO (`litert-lm-api[intel]`) and NVIDIA TensorRT-RTX (`ai-edge-litert-sdk-nvidia`). |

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

## 6. Recommended Next Actions

1. **Proceed with `cellgemma-8rt` (Unblocked, P2):** Build the Dual-Local-Model offline prototype (`Agent(LiteRTAgentConfig(...))` running conversational local Gemma 4 + calling verified local CellGemma via MLX or `.litertlm` `FLOAT32`).
2. **Follow up in `cellgemma-2qf` (P3):** Benchmark `Session.clone()` with `seed=None` for `10×` `T=0.7` consensus replicates on `.litertlm` vs. `cellgemma-mlx-tuned` (`63.5s` batched `10×1,024`).
3. **Re-test Apple Core AI ANE + Windows/Linux NPU/RTX:** Re-run `--target=npu --attention_kv_block_size=...` on macOS 27+ (once available) and evaluate the same `export_hf` recipe on Windows Intel Core Ultra (`litert-lm-api[intel]`) and Linux/Windows NVIDIA RTX (`ai-edge-litert-sdk-nvidia`).
