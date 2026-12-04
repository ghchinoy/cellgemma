# CellGemma + `colab-mcp` Execution Plan

> Blueprint for running Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) via [`googlecolab/colab-mcp`](https://github.com/googlecolab/colab-mcp) and building a public-ready developer repository with field notes, a reproducible Colab notebook, and a reusable **CellGemma Analyst** Agent Skill.

---

## 1. Locked Design Decisions

| Branch | Decision | Rationale |
| :--- | :--- | :--- |
| **Compute & GPU** | **L4 (`bfloat16`) primary** + **T4 (`4-bit`) quick smoke check** | Native `bfloat16` (~18 GB VRAM) fits cleanly on L4 at low compute-unit burn (out of 177.15 CUs, Google AI Pro), while a T4 4-bit check serves Colab Free readers and measures quantization drift. |
| **Deliverables** | **3-artifact bundle** (Field Guide + `.ipynb` + Agent Skill) | Separates human storytelling, 1-click reproducibility, and agent execution instructions cleanly. |
| **Audience & Hygiene** | **Public-ready developer repo** with authentic field notes | Shareable on GitHub with zero personal paths/secrets (Colab Secrets only), grounded in real observed timings and friction points. |
| **`colab-mcp` Mode** | **Official `googlecolab/colab-mcp` (Session Proxy mode)** | Browser Colab tab + MCP bridge gives live visual inspection, trivial L4 ↔ T4 switching, and native Colab Secrets UI. |
| **Biological Anchor** | **Small-molecule drug screen** (`tahoe`/`sciplex` decoder + official starter sample cell) | Matches the DeepMind blog's drug-screening story, exercises full perturbation metadata (Drug name + SMILES + concentration), and scales naturally into a 3–5 drug/dose sweep. |
| **Skill Packaging** | **Standard Agent Skill** (`skills/cellgemma-analyst/SKILL.md` + `references/`) + root `AGENTS.md` | Portable across Antigravity, Claude Code, and Gemini CLI; isolates the strict CellGemma prompt template in `references/` so agents never drift. |
| **Analyst Guardrails** | **Pre-flight checks + programmatic gene/pathway grounding** | Enforces GPU/prompt/SMILES validation, idle-runtime disconnect reminders, *in silico* caveats, and automated `gseapy`/Enrichr or MyGene.info lookups so biological summaries aren't based on LLM memory alone. |
| **Repo Layout & Evidence** | **Concise `README.md` + `docs/FIELD_GUIDE.md` + committed outputs (`examples/outputs/`)** | Keeps the landing page scannable while committing lightweight PNG plots and top-gene CSVs so readers see real CellGemma outputs before booting a GPU. |

---

## 2. Target Repository Structure

```text
cellgemma/
├── PLAN.md                                    # This execution blueprint
├── README.md                                  # Concise landing page, quickstart, L4 vs. T4 summary table
├── AGENTS.md                                  # Thin pointer loading skills/cellgemma-analyst/SKILL.md
├── docs/
│   └── FIELD_GUIDE.md                         # Full run log: colab-mcp setup, timings, gotchas, Rungs 1–3
├── notebooks/
│   └── cellgemma_hello_world.ipynb            # Verified top-to-bottom Colab notebook
├── examples/
│   └── outputs/                               # Lightweight PNG charts + top-gene LFC & enrichment CSVs
└── skills/
    └── cellgemma-analyst/
        ├── SKILL.md                           # Analyst workflow, colab-mcp guardrails, CU safety, caveats
        └── references/
            ├── prompt_schema.md               # Verified Gemma 4 turn format, fixed preamble, metadata schemas
            ├── decoders.md                    # Dataset-to-ExpressionDecoder map & loader snippets
            └── enrichment.md                  # gseapy/Enrichr & MyGene.info grounding snippets
```

---

## 3. Work Breakdown & Dependency Graph

**Epic:** `CellGemma + colab-mcp Field Guide, Hello World Notebook, and Analyst Skill`

1. **`T1` — Verify `colab-mcp` Session Proxy & Colab L4 environment** *(no blockers)*
   - *Why:* Confirm MCP bridge, L4 GPU (`nvidia-smi`), Colab Secrets (`HF_TOKEN`), and exact Gemma 4 E4B–compatible `transformers` + `huggingface_hub` versions; log any MCP timeout or connection quirks.
2. **`T2` — Rung 1 Smoke Test on L4 (`bfloat16`)** *(blocked by `T1`)*
   - *Why:* Load `google/cellgemma-e4b` and official sample baseline cell, validate strict prompt schema (`add_special_tokens=False`), and record model load time, peak VRAM, tokens/sec, and raw `+GENE`/`-GENE` Stage 1 output.
3. **`T3` — Rung 2 Quantitative Pipeline (Stage 1 + Stage 2 `ExpressionDecoder`)** *(blocked by `T2`)*
   - *Why:* Load the matching `tahoe`/`sciplex` decoder under `decoders/<dataset>/`, map Stage 1 output into continuous expression + LFC vectors, plot top differentially expressed genes, and export lightweight artifacts to `examples/outputs/`.
4. **`T4` — Rung 3 Mini Virtual Screen + Programmatic Pathway Grounding** *(blocked by `T3`)*
   - *Why:* Sweep 3–5 small-molecule perturbations (or concentrations) on the same baseline cell, rank transcriptional shifts, run `gseapy`/Enrichr or MyGene.info on top ±LFC genes, and export comparison chart + CSV + grounded biological summary.
5. **`T5` — Free-Tier T4 (`4-bit bitsandbytes`) Smoke Check & Fidelity Diff** *(blocked by `T2`, parallel with `T3`–`T4`)*
   - *Why:* Switch browser Colab tab to T4, run the exact Rung 1 prompt in 4-bit, and record VRAM, speed, and Stage 1 gene-rank overlap vs. L4 `bfloat16` for public Colab Free readers.
6. **`T6` — Polish & Verify `notebooks/cellgemma_hello_world.ipynb`** *(blocked by `T4`, `T5`)*
   - *Why:* Assemble a clean, self-contained notebook covering Rungs 1–3 (plus an optional 4-bit toggle and a final runtime-disconnect reminder cell) and verify clean top-to-bottom execution.
7. **`T7` — Author `skills/cellgemma-analyst/` & root `AGENTS.md`** *(blocked by `T4`, `T5`)*
   - *Why:* Codify the verified prompt schema, decoder loader, enrichment lookup, `colab-mcp` best practices, pre-flight checks, CU safety, and *in silico* caveats into a portable Agent Skill.
8. **`T8` — Write `docs/FIELD_GUIDE.md` & `README.md` + Hygiene Audit** *(blocked by `T6`, `T7`)*
   - *Why:* Document the real hands-on journey with observed benchmarks and `colab-mcp` friction points, link all artifacts, and verify zero leaked tokens or personal paths before committing.
