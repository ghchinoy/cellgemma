# CellGemma Workspace Agent Instructions

## 1. Domain Skill & References
When asked to run, troubleshoot, or analyze virtual cellular perturbation screens with Google DeepMind's `google/cellgemma-e4b`—either on Google Colab (`colab-mcp`) or locally on Apple Silicon (`mlx-lm` / `chrispatil/cellgemma-mlx-tuned`)—load and follow the portable Agent Skill at:

- [`skills/cellgemma-analyst/SKILL.md`](skills/cellgemma-analyst/SKILL.md)

Companion references:
- Strict Gemma 4 non-conversational prompt schema & PubChem SMILES helper: [`skills/cellgemma-analyst/references/prompt_schema.md`](skills/cellgemma-analyst/references/prompt_schema.md)
- Pretrained Stage 2 `ExpressionDecoder` map & PyTorch/pure-NumPy loaders: [`skills/cellgemma-analyst/references/decoders.md`](skills/cellgemma-analyst/references/decoders.md)
- Programmatic pathway grounding (`gseapy`/Enrichr & MyGene.info): [`skills/cellgemma-analyst/references/enrichment.md`](skills/cellgemma-analyst/references/enrichment.md)
- Biologist-first onboarding guide & printable Typst PDF: [`docs/BIOLOGIST_START_HERE.md`](docs/BIOLOGIST_START_HERE.md) · [`docs/BIOLOGIST_START_HERE.typ`](docs/BIOLOGIST_START_HERE.typ) · [`docs/BIOLOGIST_START_HERE.pdf`](docs/BIOLOGIST_START_HERE.pdf)
- Technologist / non-biologist onboarding guide & Lustrous Graphviz diagrams: [`docs/FOR_TECHNOLOGISTS.md`](docs/FOR_TECHNOLOGISTS.md)
- Full field guide, Colab L4/T4 vs. Apple Silicon M5 benchmarks, and `colab-mcp` friction log: [`docs/FIELD_GUIDE.md`](docs/FIELD_GUIDE.md)
- Local Apple Silicon (`mlx-lm`) benchmark & L4-BF16 fidelity harness: [`scripts/local_cellgemma_bench.py`](scripts/local_cellgemma_bench.py)
- Local skill verification harness & evaluation guide: [`scripts/exercise_cellgemma_skill.py`](scripts/exercise_cellgemma_skill.py) · [`docs/EVALUATING_THE_SKILL.md`](docs/EVALUATING_THE_SKILL.md)
- Zero-dependency offline HTML report generator & sample report: [`scripts/render_report.py`](scripts/render_report.py) · [`examples/outputs/cellgemma_sample_report.html`](examples/outputs/cellgemma_sample_report.html)
- Initial execution blueprint & design decisions: [`docs/PLAN.md`](docs/PLAN.md)

---

## 2. `colab-mcp` & Colab Runtime Operations
- **Connect before attaching GPUs:** Call `open_colab_browser_connection` *before* asking the user to attach an L4/T4 GPU. Session Proxy opens a fresh `scratchpad` tab, and pre-connected Drive tabs can trigger Colab's concurrent-session disconnect.
- **Avoid `uvx` cold-start timeouts:** If `colab-mcp` fails to attach on startup, check for `uvx` `git fetch` lag (~11s) and prefer installing locally via `uv tool install git+https://github.com/googlecolab/colab-mcp`.
- **Probe before sweeping:** `run_code_cell` enforces a 3-minute MCP timeout and has no `interrupt_execution` tool. Always benchmark `tok/s` with a short `max_new_tokens=256` cell first, then size interactive sweep cells to `<120s` (e.g., 1–2 drugs at `max_new_tokens=512–1024`). If a cell times out over MCP, **never re-run it**—poll completion via `get_cells(includeOutputs=true)`.
- **Disconnect GPUs immediately:** Prompt the user to disconnect the Colab GPU runtime the moment the final GPU cell finishes—before local doc or notebook polishing begins.

---

## 2b. Local Apple Silicon (`MLX`) Operations & Guardrails
- **Host pre-flight before benchmarking:** Check `memory_pressure -Q` and verify no competing local model servers (`TurboFieldfare|llama-server|mlx_lm|diffgemma`) are running before launching local MLX benchmarks.
- **Disable Xet for >5 GB HF downloads on macOS:** Set `HF_HUB_DISABLE_XET=1` when downloading `google/cellgemma-e4b` (`14.53 GiB`) on macOS to prevent signed `hf-xet` URLs from expiring mid-transfer.
- **Scratch model hygiene:** Keep converted MLX weight directories (`cellgemma-mlx-8bit` / `cellgemma-mlx-4bit`) and third-party benchmark clones (`cellgemma-mlx-tuned`) in scratch/cache outside the git repo, and clean them up once JSON receipts are saved.
- **Architecture & parity guardrails:** `google/cellgemma-e4b` is **dense Gemma 4 E4B (`gemma4_text`)** with Per-Layer Embeddings and 18 KV-shared layers—it is **not** compatible with MoE-only runtimes like `turbo-fieldfare`. Use stock `mlx-lm` 8-bit (`8.31 GiB` phys RAM) on 16 GB Macs and `chrispatil/cellgemma-mlx-tuned` (`16.0–19.0 GiB` phys RAM) on 32–64 GB Macs. Always assert `prompt_tokens == 4128` on Tahoe Cell 0 (`controls["cells"][0]`) with `add_special_tokens=False` and `<turn|>` registered as EOS; in pure-NumPy Stage 2 loaders, filter linear weights with `v.ndim == 2` because `mlp.0` aliases `bn0`.

---

## 3. Visual QA & Artifact Conventions
- **Visually inspect charts, diagrams & compiled PDFs:** Whenever generating PNG charts, Lustrous Graphviz WebP diagrams (`~/projects/graphviz-style/theme/lustrous.gvpr` — render both `-light.webp` and `-dark.webp`, and never put `class="primary"` on both a `subgraph cluster_*` and its inner nodes), or compiling Typst PDFs (`docs/BIOLOGIST_START_HERE.pdf`), inspect every image and PDF page via `read_file` before committing (check for clipped/overlapping labels, split tables or code blocks, stretched table justification, and Typst `~` non-breaking space traps). Always report compiled PDF/binary file sizes to the user before committing.
- **Offline HTML report hygiene (`scripts/render_report.py`):** Escape `</` as `<\/` inside inline `<script type="application/json">` payloads, verify the embedded JSON parses cleanly, and run `node --check` on the inline JS block before committing.
- **GitHub Markdown math & doc sync:** Prefer aligned plain-text formula blocks over single-line `$$...$$` LaTeX with `\text{...}`/`\_` in GitHub-rendered Markdown. Keep `docs/BIOLOGIST_START_HERE.md`, `.typ`, and `.pdf` in sync when updating biologist guidance.
- **Notebook & doc sync:** Keep committed notebooks under `notebooks/` clean of ephemeral execution counts and personal outputs (store lightweight CSV/JSON/PNG evidence in `examples/outputs/`). Keep `README.md`, `docs/FIELD_GUIDE.md`, and `skills/cellgemma-analyst/` in sync whenever new GPU tiers (e.g., A100), serving engines (`vLLM`/`SGLang`/`MLX`), or modalities are benchmarked.

---

## 4. Beads (`bd`) & Git Commit Hygiene
- **Orphaned Dolt lock & missing-DB recovery:** If `bd` fails with `database "dolt" is locked` or `database "cellgemma" not found`, use the `bd-dolt-troubleshooter` workflow: run `find-dolt-server.sh` to isolate and `kill -TERM` **only** the PID bound to *this* repo's `.beads/dolt` (never `pkill` across other repos), clear stale `.beads/dolt-server.*` runtime files, then run `diagnose.sh` and `repair.sh` (Case I bootstrap from `.beads/issues.jsonl`) if the server-mode DB is missing.
- **Avoid dirty `.beads/issues.jsonl` after commit:** After closing or updating `bd` issues, run `bd export -o .beads/issues.jsonl` (or check `git status`) *before* staging and committing so the `bd` pre-commit hook does not leave `.beads/issues.jsonl` modified after the commit lands.

---

## 5. Public-Repo Pre-Commit Audit
This repository (`ghchinoy/cellgemma`) is public. Before every commit or push, verify:
1. **Secrets & PII hygiene:** Zero leaked tokens (`hf_...`, `mcpProxyToken`), personal Drive notebook URLs (`colab.research.google.com/drive/...`), or local machine paths (`/home/...`, `/Users/...`).
2. **Link, schema & skill integrity:** All relative Markdown links and HTML `<img src>`/`<source srcset>` paths resolve to existing files, all `.json`/`.ipynb` files parse cleanly, every code cell in `notebooks/*.ipynb` passes Python `ast.parse`, and any edits to `skills/cellgemma-analyst/` pass `scripts/exercise_cellgemma_skill.py --mode fast`.
