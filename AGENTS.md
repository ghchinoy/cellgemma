# CellGemma Workspace Agent Instructions

## 1. Domain Skill & References
When asked to run, troubleshoot, or analyze virtual cellular perturbation screens with Google DeepMind's `google/cellgemma-e4b` over `colab-mcp`, load and follow the portable Agent Skill at:

- [`skills/cellgemma-analyst/SKILL.md`](skills/cellgemma-analyst/SKILL.md)

Companion references:
- Strict Gemma 4 non-conversational prompt schema & PubChem SMILES helper: [`skills/cellgemma-analyst/references/prompt_schema.md`](skills/cellgemma-analyst/references/prompt_schema.md)
- Pretrained Stage 2 `ExpressionDecoder` map & loader: [`skills/cellgemma-analyst/references/decoders.md`](skills/cellgemma-analyst/references/decoders.md)
- Programmatic pathway grounding (`gseapy`/Enrichr & MyGene.info): [`skills/cellgemma-analyst/references/enrichment.md`](skills/cellgemma-analyst/references/enrichment.md)
- Full field guide, L4 vs. T4 benchmarks, and `colab-mcp` friction log: [`docs/FIELD_GUIDE.md`](docs/FIELD_GUIDE.md)
- Initial execution blueprint & design decisions: [`docs/PLAN.md`](docs/PLAN.md)

---

## 2. `colab-mcp` & Colab Runtime Operations
- **Connect before attaching GPUs:** Call `open_colab_browser_connection` *before* asking the user to attach an L4/T4 GPU. Session Proxy opens a fresh `scratchpad` tab, and pre-connected Drive tabs can trigger Colab's concurrent-session disconnect.
- **Avoid `uvx` cold-start timeouts:** If `colab-mcp` fails to attach on startup, check for `uvx` `git fetch` lag (~11s) and prefer installing locally via `uv tool install git+https://github.com/googlecolab/colab-mcp`.
- **Probe before sweeping:** `run_code_cell` enforces a 3-minute MCP timeout and has no `interrupt_execution` tool. Always benchmark `tok/s` with a short `max_new_tokens=256` cell first, then size interactive sweep cells to `<120s` (e.g., 1–2 drugs at `max_new_tokens=512–1024`). If a cell times out over MCP, **never re-run it**—poll completion via `get_cells(includeOutputs=true)`.
- **Disconnect GPUs immediately:** Prompt the user to disconnect the Colab GPU runtime the moment the final GPU cell finishes—before local doc or notebook polishing begins.

---

## 3. Visual QA & Artifact Conventions
- **Visually inspect extracted charts:** Whenever pulling plots from Colab `display_data["image/png"]` into `examples/outputs/`, inspect every PNG (e.g., via `read_file`) *while the Colab runtime is still live* to catch clipped or overlapping labels.
- **Notebook & doc sync:** Keep committed notebooks under `notebooks/` clean of ephemeral execution counts and personal outputs (store lightweight CSV/JSON/PNG evidence in `examples/outputs/`). Keep `README.md`, `docs/FIELD_GUIDE.md`, and `skills/cellgemma-analyst/` in sync whenever new GPU tiers (e.g., A100), serving engines (`vLLM`/`SGLang`), or modalities are benchmarked.

---

## 4. Beads (`bd`) & Git Commit Hygiene
- **Orphaned Dolt lock recovery:** If `bd` fails with `database "dolt" is locked`, inspect `pgrep -a -f "dolt sql-server"` and `kill -TERM` **only** the PID whose `--config` points to *this* repo's `.beads/dolt-server-config.yaml` (never `pkill` across other repos).
- **Avoid dirty `.beads/issues.jsonl` after commit:** After closing or updating `bd` issues, run `bd export` (or check `git status`) *before* staging and committing so the `bd` pre-commit hook does not leave `.beads/issues.jsonl` modified after the commit lands.

---

## 5. Public-Repo Pre-Commit Audit
This repository (`ghchinoy/cellgemma`) is public. Before every commit or push, verify:
1. **Secrets & PII hygiene:** Zero leaked tokens (`hf_...`, `mcpProxyToken`), personal Drive notebook URLs (`colab.research.google.com/drive/...`), or local machine paths (`/home/...`, `/Users/...`).
2. **Link & schema integrity:** All relative Markdown links resolve to existing files, all `.json`/`.ipynb` files parse cleanly, and every code cell in `notebooks/*.ipynb` passes Python `ast.parse`.
