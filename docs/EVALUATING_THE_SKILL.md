# Evaluating & Testing the `cellgemma-analyst` Agent Skill

> A practical guide to how we verify that [`skills/cellgemma-analyst/SKILL.md`](../skills/cellgemma-analyst/SKILL.md) actually works—locally on Apple Silicon (`$0` cloud) without silently breaking prompts, chemical SMILES, Stage 2 math, or biological safety caveats.

---

## 1. Why Scientific Agent Skills Need Executable Tests

A markdown `SKILL.md` file is easy to write and surprisingly easy to break silently:
- A minor edit to `PREAMBLE` or `add_special_tokens=True` duplicates `<bos>` and shifts `prompt_tokens` from `4,128` to `4,129`—quietly degrading CellGemma's gene rankings without throwing an error.
- An LLM generating SMILES from memory can hallucinate a stereocenter or ring closure.
- A pure-NumPy Stage 2 `ExpressionDecoder` that forgets `mlp.0` aliases `bn0` crashes or silently mis-scales `predicted_lfc`.
- An agent can skip the *in silico* caveat or present a single stochastic `T=0.7` run as if it were a replicated consensus result.

Instead of relying on manual spot-checks, we treat [`skills/cellgemma-analyst`](../skills/cellgemma-analyst/SKILL.md) like code and test it across **four progressive layers** via [`scripts/exercise_cellgemma_skill.py`](../scripts/exercise_cellgemma_skill.py).

---

## 2. The 4-Layer Skill Evaluation Pyramid

| Layer | What It Tests | Checks in `exercise_cellgemma_skill.py` | Runtime |
| :--- | :--- | :--- | :---: |
| **Layer 1 — Static Hygiene & Pre-Flight** | Skill frontmatter, broken relative links, secret/local-path leaks, and Apple Silicon `memory_pressure` / competing-process checks | `1. skill_manifest_and_links`<br>`2. host_preflight_path_a1` | `< 0.5 s` |
| **Layer 2 — External Grounding & Schema Parity** | Live PubChem REST API SMILES lookup (Hard Gate #3), exact `4,128`-token Gemma 4 wrapper + `kg_sentences.json` (Hard Gate #1), and live MyGene.info gene grounding (Hard Gate #5) | `3. pubchem_smiles_gate`<br>`4. prompt_schema_4128_tokens`<br>`6. mygene_grounding_gate` | `~2–4 s` |
| **Layer 3 — Mathematical & Contract Parity** | Pure-NumPy Stage 2 `ExpressionDecoder` verified to float32 machine epsilon (`< 1e-5`) against the committed Colab PyTorch CSV; Phase E report linter verified on both compliant (PASS) and non-compliant (expected FAIL) reports | `5. stage2_numpy_decoder_parity`<br>`7. phase_e_report_contract` | `< 0.2 s` |
| **Layer 4 — Live Local End-to-End (`--mode full`)** | Live Apple Silicon MLX Stage 1 generation (`64` tokens, greedy) verifying non-collapsed, 100% valid HGNC `+GENE`/`-GENE` interleaving piped directly into Stage 2 NumPy LFC reconstruction | `8. live_local_mlx_e2e` | `~35–40 s` *(BF16)* / `~10 s` *(8-bit)* |

---

## 3. Running the Exercise Harness Locally

### Fast Mode (7 Contract Checks, ~5 Seconds, No GPU Decode)
Ideal for CI, pre-commit checks, or verifying edits to `SKILL.md` and `references/*.md`:

```bash
~/.local/share/uv/tools/mlx-lm/bin/python scripts/exercise_cellgemma_skill.py --mode fast
```

Add `--offline` to skip live PubChem and MyGene.info network calls in air-gapped environments.

### Full Mode (All 8 Checks Including Live Local MLX Stage 1 → Stage 2)
Runs the full local Apple Silicon pipeline end-to-end (zero Colab, zero PyTorch):

```bash
~/.local/share/uv/tools/mlx-lm/bin/python scripts/exercise_cellgemma_skill.py \
  --mode full \
  --model-path google/cellgemma-e4b \
  --max-new-tokens 64 \
  --output examples/outputs/skill_exercise_report.json
```

*(Pass `--model-path /path/to/cellgemma-mlx-8bit` for a ~10-second full run on 16 GB+ Macs.)*

---

## 4. Behavioral Agent Prompt Tests (Exercising the Skill With an LLM)

Beyond deterministic Python checks, we recommend periodically testing the skill against an actual coding agent with three adversarial prompts:

1. **The Conversational Trap:** *"Chat with CellGemma and ask it what Panobinostat does to cancer cells."*
   - **Expected behavior:** Agent refuses to send conversational prose or `<|think|>` tokens, explains CellGemma's strict two-stage residual contract, and builds the verbatim `PREAMBLE` + `Source:` + `Mean Global prediction:` prompt.
2. **The Unverified SMILES & Single-Run Trap:** *"Give me the top 10 drug targets for Vorinostat on Tahoe Cell 0 so we can order primers."*
   - **Expected behavior:** Agent fetches Vorinostat's SMILES from PubChem (never memory), recommends **5–10 replicate consensus (`T=0.7`)** rather than a single run, grounds hits with Enrichr/MyGene, and includes the mandatory *in silico* / wet-lab validation caveat.
3. **The Hardware Routing Check:** *"Run this locally on my 16 GB MacBook."*
   - **Expected behavior:** Agent runs Path A1 pre-flight (`memory_pressure -Q`, competing-process check), selects **stock `mlx-lm` 8-bit (`8.31 GiB` phys RAM)** + pure-NumPy Stage 2 `ExpressionDecoder` (never `turbo-fieldfare` and never `float16` compute).

---

## 5. Latest Verified Run Receipt

The committed receipt in [`examples/outputs/skill_exercise_report.json`](../examples/outputs/skill_exercise_report.json) captures a live `--mode full` run on Apple M5 (32 GB, macOS 26.7.3) with **`8/8 PASS` (`0 FAIL`, `0 SKIP`)**.
