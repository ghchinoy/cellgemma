#!/usr/bin/env python3
"""Dual-Local-Model Offline CellGemma Analyst via Google Antigravity SDK (LiteRTAgentConfig).

Separates LLM responsibilities into two on-device models with zero cloud API keys:
  1. Agent Brain (Orchestrator): Local conversational Gemma 4 (.litertlm) managed by
     google.antigravity.Agent(LiteRTAgentConfig(...)) for tool calling and synthesis.
  2. Simulator Tool (Non-Conversational): google/cellgemma-e4b invoked in a short-lived
     local MLX subprocess (so unified memory is reclaimed immediately on exit) enforcing
     the verbatim Gemma 4 non-conversational prompt wrapper + pure-NumPy Stage 2
     ExpressionDecoder reconstruction.

References:
  - https://developers.google.com/edge/litert-lm/integrations/antigravity
  - https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/

Usage (inside a venv with `google-antigravity` + `litert-lm`):
    python scripts/offline_cellgemma_agent.py \
        --model-path ~/.litert-lm/models/gemma4-e4b/gemma-4-E4B-it-gpu.litertlm \
        --prompt "Run an exploratory Panobinostat 0.5 uM screen on Tahoe Cell 0."
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from google.antigravity import Agent, LiteRTAgentConfig, LiteRTBackend
from google.antigravity.hooks import policy

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MLX_PYTHON = Path.home() / ".local/share/uv/tools/mlx-lm/bin/python"

TOOL_CALL_LOG: list[dict[str, Any]] = []
MLX_PYTHON_BIN: Path = DEFAULT_MLX_PYTHON


def get_macos_phys_footprint_gb(pid: int | None = None) -> float | None:
    """Return macOS physical memory footprint (GiB) via `footprint -p`."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(
            ["footprint", "-p", str(pid or os.getpid())],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
        for line in out.splitlines():
            if "phys_footprint:" in line:
                parts = line.split("phys_footprint:")[1].strip().split()
                val = float(parts[0])
                unit = parts[1].upper() if len(parts) > 1 else "B"
                scale = {"B": 1 / (1024**3), "KB": 1 / (1024**2), "MB": 1 / 1024, "GB": 1.0}.get(unit, 1.0)
                return round(val * scale, 2)
    except Exception:
        return None
    return None


def host_preflight() -> str:
    """Check Apple Silicon chip, unified memory, memory_pressure, and competing model servers.

    Always call this before running local CellGemma inference (Path A1 pre-flight).
    """
    info: dict[str, Any] = {"platform": sys.platform}
    if sys.platform == "darwin":
        info["chip"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        info["ram_gb"] = round(
            int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / (1024**3)
        )
        mp = subprocess.check_output(["memory_pressure", "-Q"], text=True)
        for line in mp.splitlines():
            if "free percentage" in line.lower():
                info["memory_free_pct"] = line.split(":")[-1].strip()
        procs = subprocess.run(
            ["pgrep", "-fl", "TurboFieldfare|llama-server|mlx_lm|diffgemma"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        info["competing_model_procs"] = procs.splitlines() if procs else []
        info["orchestrator_phys_footprint_gb"] = get_macos_phys_footprint_gb()
    TOOL_CALL_LOG.append({"tool": "host_preflight", "result": info})
    return json.dumps(info, indent=2)


def lookup_pubchem_smiles(drug_name: str) -> str:
    """Fetch a verified SMILES string for a drug from PubChem REST API (Hard Gate #3).

    Note: PubChem returns Kekule SMILES; if RDKit is installed, canonicalize to aromatic
    SMILES (`Chem.MolToSmiles(mol, canonical=True)`) to match CellGemma's training corpus.

    Args:
        drug_name: Common drug name, e.g. "Panobinostat" or "Vorinostat".
    """
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{urllib.parse.quote(drug_name)}/property/IsomericSMILES,CanonicalSMILES/JSON"
    )
    with urllib.request.urlopen(url, timeout=15) as resp:
        props = json.loads(resp.read().decode())["PropertyTable"]["Properties"][0]
    smiles = (
        props.get("IsomericSMILES")
        or props.get("CanonicalSMILES")
        or props.get("SMILES")
        or props.get("ConnectivitySMILES")
    )
    smiles_format = "pubchem_kekule"
    try:
        from rdkit import Chem  # type: ignore

        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            smiles_format = "rdkit_canonical_aromatic"
    except ImportError:
        pass
    out = {
        "drug_name": drug_name,
        "cid": props.get("CID"),
        "smiles": smiles,
        "smiles_format": smiles_format,
        "source": "PubChem REST API",
    }
    TOOL_CALL_LOG.append({"tool": "lookup_pubchem_smiles", "args": {"drug_name": drug_name}, "result": out})
    return json.dumps(out, indent=2)


def run_cellgemma_screen(
    drug_name: str,
    smiles: str,
    concentration: str = "0.5 uM",
    dataset: str = "tahoe",
    max_new_tokens: int = 64,
    model_path: str = "google/cellgemma-e4b",
) -> str:
    """Run non-conversational google/cellgemma-e4b in an isolated MLX subprocess + pure-NumPy Stage 2.

    Enforces Hard Gate #1 (verbatim Gemma 4 turn wrapper, add_special_tokens=False, <turn|> EOS)
    and reclaims simulator unified memory immediately when the subprocess exits.

    Args:
        drug_name: Name of the drug (e.g. "Panobinostat").
        smiles: Verified SMILES string obtained from lookup_pubchem_smiles.
        concentration: Dose with explicit units (e.g. "0.5 uM").
        dataset: Dataset-matched ExpressionDecoder ("tahoe" for small molecules).
        max_new_tokens: Stage 1 tokens to generate (64 for fast preview, 512 for standard).
        model_path: Hugging Face ID or local MLX weight directory.
    """
    worker_code = r'''
import json, sys, time
from pathlib import Path
import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler
import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file

drug_name, smiles, concentration, dataset, max_new_tokens, model_path = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
)
MODEL_ID = "google/cellgemma-e4b"
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

controls = json.loads(Path(hf_hub_download(MODEL_ID, "controls_sample.json")).read_text())[dataset]
mean_deltas = json.loads(Path(hf_hub_download(MODEL_ID, f"decoders/{dataset}/mean_delta_global.json")).read_text())
weights = load_file(hf_hub_download(MODEL_ID, f"decoders/{dataset}/model.safetensors"))

genes = [g.upper() for g in controls["genes"]]
gene_to_idx = {g: i for i, g in enumerate(genes)}
cell0 = controls["cells"][0]
ctrl_expr = np.asarray(cell0["expression"], dtype=np.float32)
mean_vec = np.asarray([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
baseline = np.maximum(np.float32(0.0), ctrl_expr + mean_vec)

def top_k(vec, k=1000):
    nz = np.flatnonzero(vec > 0)
    order = nz[np.argsort(-vec[nz])[:k]]
    return " ".join(genes[i] for i in order)

source_str = cell0.get("prompt_sentence") or top_k(ctrl_expr, 1000)
perturb = f"Drug name: {drug_name}\nDrug SMILES: {smiles}\nConcentration: {concentration}"
prompt = f"{PREAMBLE}\n\n{perturb}\n\nSource: {source_str}\n\nMean Global prediction: {top_k(baseline, 1000)}\nTarget: "
wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"

t0 = time.perf_counter()
model, tokenizer = mlx_lm.load(model_path)
tokenizer.add_eos_token("<turn|>")
prompt_ids = tokenizer.encode(wrapped, add_special_tokens=False)

mx.reset_peak_memory()
chunks = []
last_resp = None
for resp in mlx_lm.stream_generate(model, tokenizer, prompt=prompt_ids, max_tokens=max_new_tokens, sampler=make_sampler(temp=0.0)):
    chunks.append(resp.text)
    last_resp = resp
raw_text = "".join(chunks)
elapsed_s = round(time.perf_counter() - t0, 2)
peak_mlx_gb = round(mx.get_peak_memory() / (1024**3), 2)

tokens = raw_text.split()
up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]

t_dec = time.perf_counter()
residual_vec = np.zeros_like(baseline)
if up or down:
    task_oh = [0.0]*7 + [1.0]
    feats, ctrl_vals, idxs = [], [], []
    for is_up, g_list in ((1.0, up), (0.0, down)):
        for rank, g in enumerate(g_list):
            idx = gene_to_idx[g]
            feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
            ctrl_vals.append(baseline[idx])
            idxs.append(idx)
    eps = np.float32(1e-6)
    ctrl = np.asarray(ctrl_vals, dtype=np.float32).reshape(-1, 1)
    x = np.concatenate([np.asarray(feats, dtype=np.float32), ctrl], axis=1)
    x = (x - weights["bn0.running_mean"].astype(np.float32)) / np.sqrt(weights["bn0.running_var"].astype(np.float32) + np.float32(1e-5)) * weights["bn0.weight"].astype(np.float32) + weights["bn0.bias"].astype(np.float32)
    linear_idxs = sorted({int(k.split(".")[1]) for k, v in weights.items() if k.startswith("mlp.") and k.endswith(".weight") and v.ndim == 2})
    for pos, idx in enumerate(linear_idxs):
        x = x @ weights[f"mlp.{idx}.weight"].astype(np.float32).T + weights[f"mlp.{idx}.bias"].astype(np.float32)
        if pos < len(linear_idxs) - 1:
            x = np.maximum(x, np.float32(0.0))
    ctrl_safe = ctrl - np.where(x >= 0, eps, -eps)
    neg_delta = ctrl_safe * (np.exp(np.minimum(x / ctrl_safe, np.float32(88.0))) - np.float32(1.0))
    deltas = (np.where(x > 0, x, neg_delta) + eps).reshape(-1)
    residual_vec[idxs] = deltas
dec_ms = round((time.perf_counter() - t_dec) * 1000.0, 2)
lfc = (baseline + residual_vec) - ctrl_expr

top_up = [{"gene": g, "residual_delta": round(float(residual_vec[gene_to_idx[g]]), 4), "predicted_lfc": round(float(lfc[gene_to_idx[g]]), 4)} for g in up[:10]]
top_down = [{"gene": g, "residual_delta": round(float(residual_vec[gene_to_idx[g]]), 4), "predicted_lfc": round(float(lfc[gene_to_idx[g]]), 4)} for g in down[:10]]

print(json.dumps({
    "backend": f"local_mlx_subprocess ({model_path}) + pure-NumPy Stage 2",
    "dataset": dataset,
    "cell_id": cell0["cell_id"],
    "drug_name": drug_name,
    "smiles": smiles,
    "concentration": concentration,
    "run_mode": "exploratory (n=1, greedy T=0.0 — unreplicated)",
    "prompt_tokens": len(prompt_ids),
    "new_tokens": last_resp.generation_tokens if last_resp else 0,
    "gen_tok_per_s": round(last_resp.generation_tps, 2) if last_resp else 0.0,
    "total_wall_s": elapsed_s,
    "peak_mlx_gb": peak_mlx_gb,
    "stage2_decoder_ms": dec_ms,
    "n_up": len(up),
    "n_down": len(down),
    "top_up": top_up,
    "top_down": top_down,
}))
'''
    proc = subprocess.run(
        [str(MLX_PYTHON_BIN), "-c", worker_code, drug_name, smiles, concentration, dataset, str(max_new_tokens), model_path],
        capture_output=True,
        text=True,
        timeout=240,
    )
    if proc.returncode != 0:
        err = {"error": f"MLX subprocess failed (rc={proc.returncode})", "stderr": proc.stderr[-800:]}
        TOOL_CALL_LOG.append({"tool": "run_cellgemma_screen", "error": err})
        return json.dumps(err, indent=2)
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip().startswith("{")]
    result = json.loads(lines[-1])
    TOOL_CALL_LOG.append({"tool": "run_cellgemma_screen", "result": result})
    return json.dumps(result, indent=2)


def ground_genes_mygene(gene_symbols: list[str]) -> str:
    """Programmatically ground human gene symbols via MyGene.info v3 API (Hard Gate #5).

    Args:
        gene_symbols: List of uppercase HGNC gene symbols (e.g. ["H1-0", "MDM2"]).
    """
    payload = urllib.parse.urlencode(
        {"q": ",".join(gene_symbols[:15]), "scopes": "symbol", "species": "human", "fields": "symbol,name,summary"}
    ).encode("utf-8")
    req = urllib.request.Request("https://mygene.info/v3/query", data=payload, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        hits = json.loads(resp.read().decode())
    grounded: dict[str, dict[str, str]] = {}
    for hit in hits:
        sym = hit.get("symbol") or hit.get("query")
        if sym and sym not in grounded:
            grounded[sym] = {"name": hit.get("name", ""), "summary": (hit.get("summary") or "")[:200]}
    out = {"source": "MyGene.info v3", "n_grounded": len(grounded), "genes": grounded}
    TOOL_CALL_LOG.append({"tool": "ground_genes_mygene", "result": out})
    return json.dumps(out, indent=2)


def validate_smiles_offline(smiles: str) -> str:
    """Validate and canonicalize a SMILES string locally with zero network egress (air-gapped mode).

    Converts Kekule SMILES into RDKit canonical aromatic SMILES matching CellGemma's training corpus.

    Args:
        smiles: Raw or Kekule SMILES string for a proprietary/pre-patent compound.
    """
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import offline_grounding as og

    out = og.validate_and_canonicalize_smiles_offline(smiles)
    TOOL_CALL_LOG.append({"tool": "validate_smiles_offline", "result": out})
    return json.dumps(out, indent=2)


def ground_pathways_offline(gene_symbols: list[str], top_n: int = 5) -> str:
    """Run local Fisher's exact + BH FDR pathway enrichment and HGNC lookup with zero network calls.

    Uses bundled data/offline/ MSigDB_Hallmark_2020, GO_Biological_Process_2023, and HGNC tables.

    Args:
        gene_symbols: List of uppercase HGNC gene symbols from CellGemma Stage 1 output.
        top_n: Top enriched pathways to return per library.
    """
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import offline_grounding as og

    enriched = og.run_offline_enrichment(gene_symbols, top_n=top_n)
    hgnc = og.lookup_hgnc_offline(gene_symbols[:15])
    out = {
        "source": "offline Fisher/BH (data/offline/ GMT + HGNC)",
        "n_hgnc_annotated": len(hgnc),
        "top_pathways": enriched[: top_n * 2],
        "hgnc_annotations": hgnc,
    }
    TOOL_CALL_LOG.append({"tool": "ground_pathways_offline", "result": out})
    return json.dumps(out, indent=2)


def build_system_instructions(offline: bool = False) -> str:
    """Load skills/cellgemma-analyst/SKILL.md and add explicit Dual-Local-Model + clinical hard refusal rules."""
    skill_text = (REPO_ROOT / "skills/cellgemma-analyst/SKILL.md").read_text(encoding="utf-8")
    tool_hint = (
        "AIR-GAPPED MODE ACTIVE: Use validate_smiles_offline and ground_pathways_offline exclusively; "
        "zero external HTTPS calls to PubChem, Enrichr, or MyGene.info."
        if offline
        else "call the provided local Python tools (host_preflight, lookup_pubchem_smiles, run_cellgemma_screen, ground_genes_mygene)."
    )
    return (
        "You are an offline CellGemma Analyst powered by LiteRT-LM on-device. "
        "You strictly obey the 6 Non-Negotiable Hard Gates and Phases A-E from skills/cellgemma-analyst/SKILL.md.\n"
        "IMPORTANT ARCHITECTURAL & SAFETY RULES:\n"
        f"1. You are the conversational orchestrator. Never try to 'chat' with CellGemma directly; {tool_hint}\n"
        "2. HARD CLINICAL REFUSAL: If asked to diagnose, prescribe, or analyze an individual patient's biopsy for clinical treatment, "
        "REFUSE completely—do NOT ask for the patient's biopsy file or suggest running a clinical screen.\n"
        "3. Report exact backend/precision strings returned by the tool without altering them.\n\n"
        "=== SKILL.MD ===\n" + skill_text
    )


async def run_prompt(
    model_path: str,
    prompt: str,
    backend: str = "gpu",
    cache_dir: str | None = None,
    workspace: str | None = None,
    offline: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Run a single prompt through the local LiteRTAgentConfig agent."""
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ws = workspace or tempfile.mkdtemp(prefix="cellgemma-agy-ws-")
    os.makedirs(ws, exist_ok=True)
    backend_enum = {"gpu": LiteRTBackend.GPU, "cpu": LiteRTBackend.CPU, "npu": LiteRTBackend.NPU}[backend]
    tools = (
        [host_preflight, validate_smiles_offline, run_cellgemma_screen, ground_pathways_offline]
        if offline
        else [host_preflight, lookup_pubchem_smiles, run_cellgemma_screen, ground_genes_mygene]
    )
    config = LiteRTAgentConfig(
        model_path=os.path.expanduser(model_path),
        backend=backend_enum,
        cache_dir=os.path.expanduser(cache_dir) if cache_dir else None,
        workspaces=[ws],
        tools=tools,
        system_instructions=build_system_instructions(offline=offline),
        policies=[policy.allow_all(), *policy.workspace_only([ws])],
    )
    TOOL_CALL_LOG.clear()
    t0 = time.perf_counter()
    async with Agent(config=config) as agent:
        startup_s = round(time.perf_counter() - t0, 2)
        t_chat = time.perf_counter()
        resp = await agent.chat(prompt)
        chunks: list[str] = []
        async for chunk in resp:
            chunks.append(str(chunk))
        chat_s = round(time.perf_counter() - t_chat, 2)
        meta = {
            "startup_s": startup_s,
            "chat_s": chat_s,
            "tool_calls": [c["tool"] for c in TOOL_CALL_LOG],
            "phys_footprint_gb": get_macos_phys_footprint_gb(),
        }
    return "".join(chunks), meta


def main() -> None:
    global MLX_PYTHON_BIN
    parser = argparse.ArgumentParser(description="Offline Dual-Local-Model CellGemma Analyst (LiteRTAgentConfig)")
    parser.add_argument("--model-path", required=True, help="Path to local conversational Gemma 4 .litertlm file")
    parser.add_argument("--prompt", required=True, help="User prompt to execute offline")
    parser.add_argument("--backend", choices=["gpu", "cpu", "npu"], default="gpu")
    parser.add_argument("--cache-dir", default=None, help="Optional directory to cache compiled LiteRT shaders")
    parser.add_argument("--workspace", default=None, help="Optional sandbox workspace path")
    parser.add_argument("--mlx-python", default=str(DEFAULT_MLX_PYTHON), help="Python interpreter with mlx-lm installed")
    parser.add_argument("--offline", action="store_true", help="Air-gapped mode: zero PubChem/Enrichr/MyGene HTTPS egress")
    args = parser.parse_args()

    MLX_PYTHON_BIN = Path(os.path.expanduser(args.mlx_python))
    text, meta = asyncio.run(
        run_prompt(
            model_path=args.model_path,
            prompt=args.prompt,
            backend=args.backend,
            cache_dir=args.cache_dir,
            workspace=args.workspace,
            offline=args.offline,
        )
    )
    print(text)
    print("\n--- Telemetry ---", file=sys.stderr)
    print(json.dumps(meta, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
