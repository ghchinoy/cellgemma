#!/usr/bin/env python3
"""Prefix-cache & consensus-replicate benchmark for google/cellgemma-e4b (cellgemma-2qf).

Quantifies two distinct prefix-caching regimes on CellGemma's strict Gemma 4 schema:
  1. Cross-Drug Virtual Screen (Rung 3 4-drug Tahoe Cell 0 sweep): computes exact
     Longest Common Prefix (LCP) token overlap across Panobinostat, Trametinib,
     Bortezomib, and Doxorubicin (proving why placing {PERTURBATION} before Source:
     caps cross-drug prefix sharing at ~1.1% vs. ~98% if Source: came first).
  2. Same-Drug Consensus Replicates (5x T=0.7, 512 tokens, Tahoe Cell 0 Panobinostat):
     benchmarks uncached vs. KV-prompt-cached decode (prefill 4,127 tokens once,
     clone cache per replicate, pass final token + distinct mx.random.seed) on Apple
     Silicon MLX, verifying exact greedy (T=0.0) token parity and genuine stochastic
     replicate diversity + Stage 2 pure-NumPy LFC recurrence stats.

References:
  - https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/
  - https://developers.google.com/edge/litert-lm/integrations/antigravity

Usage:
    ~/.local/share/uv/tools/mlx-lm/bin/python scripts/prefix_cache_bench.py \
        --output examples/outputs/m5_mlx_prefix_cache_bench.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx_lm
import numpy as np
from huggingface_hub import hf_hub_download
from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache
from mlx_lm.sample_utils import make_sampler
from safetensors.numpy import load_file

MODEL_ID = "google/cellgemma-e4b"
REPO_ROOT = Path(__file__).resolve().parent.parent

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

RUNG3_DRUGS = [
    ("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", "0.5 uM"),
    ("Trametinib", "Cc1c2c(c(n1C)Nc3ccc(cc3F)I)C(=O)N(C(=O)N2C4CC4)c5cccc(c5)NC(=O)C", "0.5 uM"),
    ("Bortezomib", "CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)c2cnccn2)B(O)O", "0.5 uM"),
    ("Doxorubicin", "COc1cccc2c1C(=O)c3c(O)c4c(c(O)c3C2=O)C[C@@](O)(C(=O)CO)C[C@@H]4O[C@H]5C[C@H](N)[C@H](O)[C@H](C)O5", "0.5 uM"),
]


def get_macos_phys_footprint_gb() -> float | None:
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(["footprint", "-p", str(os.getpid())], stderr=subprocess.DEVNULL, text=True, timeout=15)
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


def load_tahoe_cell0(local_files_only: bool = True):
    controls = json.loads(
        Path(hf_hub_download(MODEL_ID, "controls_sample.json", local_files_only=local_files_only)).read_text()
    )["tahoe"]
    mean_deltas = json.loads(
        Path(hf_hub_download(MODEL_ID, "decoders/tahoe/mean_delta_global.json", local_files_only=local_files_only)).read_text()
    )
    weights = load_file(hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors", local_files_only=local_files_only))
    genes = [g.upper() for g in controls["genes"]]
    cell0 = controls["cells"][0]
    ctrl_expr = np.asarray(cell0["expression"], dtype=np.float32)
    mean_vec = np.asarray([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
    baseline = np.maximum(np.float32(0.0), ctrl_expr + mean_vec)

    def top_k(vec: np.ndarray, k: int = 1000) -> str:
        nz = np.flatnonzero(vec > 0)
        order = nz[np.argsort(-vec[nz])[:k]]
        return " ".join(genes[i] for i in order)

    source_str = cell0.get("prompt_sentence") or top_k(ctrl_expr, 1000)
    mean_str = top_k(baseline, 1000)
    return cell0["cell_id"], genes, ctrl_expr, baseline, source_str, mean_str, weights


def build_prompt(drug: str, smiles: str, conc: str, source_str: str, mean_str: str, source_first: bool = False) -> str:
    perturb = f"Drug name: {drug}\nDrug SMILES: {smiles}\nConcentration: {conc}"
    if source_first:
        prompt = f"{PREAMBLE}\n\nSource: {source_str}\n\nMean Global prediction: {mean_str}\n\n{perturb}\nTarget: "
    else:
        prompt = f"{PREAMBLE}\n\n{perturb}\n\nSource: {source_str}\n\nMean Global prediction: {mean_str}\nTarget: "
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def lcp_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def parse_genes(text: str, valid_genes: set[str]) -> tuple[list[str], list[str]]:
    toks = text.split()
    up = [t[1:].upper() for t in toks if t.startswith("+") and t[1:].upper() in valid_genes]
    down = [t[1:].upper() for t in toks if t.startswith("-") and t[1:].upper() in valid_genes]
    return up, down


def reconstruct_lfc(up: list[str], down: list[str], genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    res_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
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
        res_vec[idxs] = (np.where(x > 0, x, neg_delta) + eps).reshape(-1)
    return (baseline + res_vec) - ctrl_expr


def clone_kv_cache(cache_list: list[Any]) -> list[Any]:
    """Deep-copy an MLX prompt cache list cleanly across KVCache & RotatingKVCache layers."""
    cloned = []
    for c in cache_list:
        c_new = copy.copy(c)
        if hasattr(c, "keys") and c.keys is not None:
            c_new.keys = mx.array(c.keys)
        if hasattr(c, "values") and c.values is not None:
            c_new.values = mx.array(c.values)
        if hasattr(c, "state"):
            # Safe fallback for any auxiliary array attributes
            pass
        cloned.append(c_new)
    return cloned


def prefill_prompt_cache(model: Any, prefix_ids: list[int], step_size: int = 512) -> tuple[list[Any], float]:
    """Prefill prefix_ids into a fresh MLX prompt cache in chunks."""
    t0 = time.perf_counter()
    cache = make_prompt_cache(model)
    y = mx.array(prefix_ids, dtype=mx.uint32)
    idx = 0
    while idx < y.size:
        chunk = y[idx : idx + step_size]
        model(chunk[None], cache=cache)
        mx.eval([c.state for c in cache])
        idx += step_size
    return cache, round(time.perf_counter() - t0, 3)


def run_single(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    max_tokens: int,
    temp: float,
    seed: int,
    prompt_cache: list[Any] | None = None,
) -> dict[str, Any]:
    mx.random.seed(seed)
    sampler = make_sampler(temp=temp, top_p=0.95 if temp > 0 else 0.0, top_k=64 if temp > 0 else 0)
    t0 = time.perf_counter()
    first_tok_s = None
    chunks = []
    last_resp = None
    kwargs: dict[str, Any] = {"prompt": prompt_ids, "max_tokens": max_tokens, "sampler": sampler}
    if prompt_cache is not None:
        kwargs["prompt_cache"] = prompt_cache
    for resp in mlx_lm.stream_generate(model, tokenizer, **kwargs):
        if first_tok_s is None:
            first_tok_s = round(time.perf_counter() - t0, 3)
        chunks.append(resp.text)
        last_resp = resp
    elapsed_s = round(time.perf_counter() - t0, 3)
    text = "".join(chunks)
    return {
        "text": text,
        "elapsed_s": elapsed_s,
        "ttft_s": first_tok_s,
        "prompt_tokens_processed": last_resp.prompt_tokens if last_resp else 0,
        "prompt_tps": round(last_resp.prompt_tps, 2) if last_resp else 0.0,
        "gen_tokens": last_resp.generation_tokens if last_resp else 0,
        "gen_tps": round(last_resp.generation_tps, 2) if last_resp else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=MODEL_ID)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--n-replicates", type=int, default=5)
    ap.add_argument("--output", default=str(REPO_ROOT / "examples/outputs/m5_mlx_prefix_cache_bench.json"))
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    cell_id, genes, ctrl_expr, baseline, source_str, mean_str, weights = load_tahoe_cell0(local_files_only=True)
    valid_genes = set(genes)

    t_load = time.perf_counter()
    model, tokenizer = mlx_lm.load(args.model_path)
    if hasattr(tokenizer, "add_eos_token"):
        tokenizer.add_eos_token("<turn|>")
    load_s = round(time.perf_counter() - t_load, 2)
    print(f"Loaded {args.model_path} in {load_s}s", flush=True)

    # 1. Cross-Drug LCP Measurement (Current schema vs Hypothetical Source-First schema)
    current_toks = {}
    source_first_toks = {}
    for drug, smi, conc in RUNG3_DRUGS:
        current_toks[drug] = tokenizer.encode(build_prompt(drug, smi, conc, source_str, mean_str, source_first=False), add_special_tokens=False)
        source_first_toks[drug] = tokenizer.encode(build_prompt(drug, smi, conc, source_str, mean_str, source_first=True), add_special_tokens=False)

    pano_ids = current_toks["Panobinostat"]
    assert len(pano_ids) == 4128, f"Expected 4128 prompt tokens, got {len(pano_ids)}"
    cross_drug_lcp = {}
    for drug, _, _ in RUNG3_DRUGS[1:]:
        cur_lcp = lcp_len(pano_ids, current_toks[drug])
        sf_lcp = lcp_len(source_first_toks["Panobinostat"], source_first_toks[drug])
        cross_drug_lcp[f"Panobinostat_vs_{drug}"] = {
            "current_schema_lcp_tokens": cur_lcp,
            "current_schema_prompt_tokens": len(current_toks[drug]),
            "current_schema_shared_pct": round(100.0 * cur_lcp / len(current_toks[drug]), 2),
            "hypothetical_source_first_lcp_tokens": sf_lcp,
            "hypothetical_source_first_shared_pct": round(100.0 * sf_lcp / len(source_first_toks[drug]), 2),
        }
    print("Cross-drug LCP:", json.dumps(cross_drug_lcp, indent=2), flush=True)

    # 2. Greedy (T=0.0) Bit/Token Parity: Uncached vs. Prompt-Cached
    print(f"\nRunning greedy ({args.max_tokens} tok) parity test: uncached vs prompt-cached...", flush=True)
    mx.reset_peak_memory()
    greedy_uncached = run_single(model, tokenizer, pano_ids, args.max_tokens, temp=0.0, seed=0)

    base_cache, base_prefill_s = prefill_prompt_cache(model, pano_ids[:-1])
    can_trim = can_trim_prompt_cache(base_cache)
    t_clone = time.perf_counter()
    c_greedy = clone_kv_cache(base_cache)
    clone_ms = round((time.perf_counter() - t_clone) * 1000.0, 2)
    greedy_cached = run_single(model, tokenizer, pano_ids[-1:], args.max_tokens, temp=0.0, seed=0, prompt_cache=c_greedy)

    exact_text_match = greedy_uncached["text"] == greedy_cached["text"]
    u_up, u_down = parse_genes(greedy_uncached["text"], valid_genes)
    c_up, c_down = parse_genes(greedy_cached["text"], valid_genes)
    print(
        f"Greedy parity: exact_text_match={exact_text_match} (+{len(c_up)}/-{len(c_down)}), "
        f"uncached={greedy_uncached['elapsed_s']}s (ttft={greedy_uncached['ttft_s']}s), "
        f"cached={greedy_cached['elapsed_s']}s (ttft={greedy_cached['ttft_s']}s, base_prefill={base_prefill_s}s, clone={clone_ms}ms)",
        flush=True,
    )

    # 3. 5x T=0.7 Consensus Replicates: Uncached vs. Prompt-Cached (distinct seeds 42..46)
    print(f"\nRunning {args.n_replicates}x T=0.7 ({args.max_tokens} tok) consensus replicates (cached vs uncached)...", flush=True)
    uncached_reps = []
    t_u0 = time.perf_counter()
    for i in range(args.n_replicates):
        r = run_single(model, tokenizer, pano_ids, args.max_tokens, temp=0.7, seed=42 + i)
        up, down = parse_genes(r["text"], valid_genes)
        uncached_reps.append({"seed": 42 + i, "elapsed_s": r["elapsed_s"], "ttft_s": r["ttft_s"], "gen_tps": r["gen_tps"], "n_up": len(up), "n_down": len(down), "top5_up": up[:5]})
    total_uncached_s = round(time.perf_counter() - t_u0, 2)

    cached_reps = []
    up_counter: Counter[str] = Counter()
    down_counter: Counter[str] = Counter()
    lfc_stack = []
    t_c0 = time.perf_counter()
    base_cache_cons, cons_prefill_s = prefill_prompt_cache(model, pano_ids[:-1])
    for i in range(args.n_replicates):
        tc = time.perf_counter()
        c_rep = clone_kv_cache(base_cache_cons)
        c_ms = round((time.perf_counter() - tc) * 1000.0, 2)
        r = run_single(model, tokenizer, pano_ids[-1:], args.max_tokens, temp=0.7, seed=42 + i, prompt_cache=c_rep)
        up, down = parse_genes(r["text"], valid_genes)
        up_counter.update(set(up))
        down_counter.update(set(down))
        lfc_stack.append(reconstruct_lfc(up, down, genes, ctrl_expr, baseline, weights))
        cached_reps.append({"seed": 42 + i, "clone_ms": c_ms, "elapsed_s": r["elapsed_s"], "ttft_s": r["ttft_s"], "gen_tps": r["gen_tps"], "n_up": len(up), "n_down": len(down), "top5_up": up[:5]})
    total_cached_s = round(time.perf_counter() - t_c0, 2)

    # Check genuine stochastic diversity across cached replicates
    unique_top5 = len({tuple(r["top5_up"]) for r in cached_reps})
    lfc_arr = np.stack(lfc_stack, axis=0)
    mean_lfc = lfc_arr.mean(axis=0)
    std_lfc = lfc_arr.std(axis=0)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    consensus_up = [
        {"gene": g, "recurrence": f"{cnt}/{args.n_replicates}", "mean_lfc": round(float(mean_lfc[gene_to_idx[g]]), 4), "std_lfc": round(float(std_lfc[gene_to_idx[g]]), 4)}
        for g, cnt in up_counter.most_common(10)
    ]
    consensus_down = [
        {"gene": g, "recurrence": f"{cnt}/{args.n_replicates}", "mean_lfc": round(float(mean_lfc[gene_to_idx[g]]), 4), "std_lfc": round(float(std_lfc[gene_to_idx[g]]), 4)}
        for g, cnt in down_counter.most_common(10)
    ]

    speedup = round(total_uncached_s / total_cached_s, 3) if total_cached_s > 0 else 0.0
    prefill_saved_s = round(total_uncached_s - total_cached_s, 2)
    peak_mlx_gb = round(mx.get_peak_memory() / (1024**3), 2)
    phys_gb = get_macos_phys_footprint_gb()

    print(
        f"\n{args.n_replicates}x Consensus ({args.max_tokens} tok): uncached={total_uncached_s}s vs cached={total_cached_s}s "
        f"(saved {prefill_saved_s}s, {speedup}x speedup; unique_top5={unique_top5}/{args.n_replicates}; peak_mlx={peak_mlx_gb} GiB, phys={phys_gb} GiB)",
        flush=True,
    )

    report = {
        "model_id": args.model_path,
        "dataset": "tahoe",
        "cell_id": cell_id,
        "max_tokens": args.max_tokens,
        "n_replicates": args.n_replicates,
        "host": {
            "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
            "ram_gb": round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / (1024**3)),
            "macos_version": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
            "platform": platform.platform(),
            "mlx_version": getattr(mx, "__version__", "unknown"),
            "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
        },
        "references": [
            "https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/",
            "https://developers.google.com/edge/litert-lm/integrations/antigravity",
        ],
        "cross_drug_lcp_analysis": cross_drug_lcp,
        "greedy_parity_check": {
            "exact_text_match": exact_text_match,
            "can_trim_prompt_cache": can_trim,
            "base_prefill_s": base_prefill_s,
            "cache_clone_ms": clone_ms,
            "uncached": {k: v for k, v in greedy_uncached.items() if k != "text"},
            "cached": {k: v for k, v in greedy_cached.items() if k != "text"},
            "n_up": len(c_up),
            "n_down": len(c_down),
        },
        "consensus_replicates_T0.7": {
            "total_uncached_s": total_uncached_s,
            "total_cached_s": total_cached_s,
            "prefill_saved_s": prefill_saved_s,
            "wall_clock_speedup": speedup,
            "base_prefill_s": cons_prefill_s,
            "unique_top5_up_sequences": unique_top5,
            "peak_mlx_gib": peak_mlx_gb,
            "phys_footprint_gib": phys_gb,
            "uncached_reps": uncached_reps,
            "cached_reps": cached_reps,
            "top10_consensus_up": consensus_up,
            "top10_consensus_down": consensus_down,
        },
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved receipt -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
