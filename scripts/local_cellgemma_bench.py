#!/usr/bin/env python3
"""Local Apple Silicon (MLX) benchmark & fidelity harness for google/cellgemma-e4b.

Reproduces the exact Rung 1 Panobinostat 0.5 uM prompt on Tahoe control cell 0
(95_006_105-lib_1873, prompt_tokens == 4,128) and compares greedy outputs against
the Colab NVIDIA L4 bfloat16 reference baseline (examples/outputs/rung1_l4_bf16.json).

Usage:
    ~/.local/share/uv/tools/mlx-lm/bin/python scripts/local_cellgemma_bench.py \
        --model-path /path/to/cellgemma-mlx-4bit \
        --label "M5 MLX 4-bit (g64)" \
        --dtype-label "4-bit MLX affine (g64, bfloat16 activations)" \
        --max-new-tokens 512 \
        --output examples/outputs/rung1_m5_mlx_4bit.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx_lm
import numpy as np
from huggingface_hub import hf_hub_download
from mlx_lm.sample_utils import make_sampler

MODEL_ID = "google/cellgemma-e4b"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

PANOBINOSTAT_PERTURBATION = (
    "Drug name: Panobinostat\n"
    "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
    "Concentration: 0.5 uM"
)


def dir_size_bytes(path: Path) -> int:
    """Return total size in bytes of files inside a directory (following symlinks)."""
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path, followlinks=True):
        for fname in files:
            fpath = Path(root) / fname
            if fpath.exists():
                total += fpath.stat().st_size
    return total


def get_macos_phys_footprint_gb() -> float | None:
    """Best-effort macOS physical memory footprint (GiB) via `footprint -p`."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(
            ["footprint", "-p", str(os.getpid())],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
        for line in out.splitlines():
            if "phys_footprint:" in line:
                parts = line.split("phys_footprint:")[1].strip().split()
                val = float(parts[0])
                unit = parts[1].upper() if len(parts) > 1 else "B"
                scale = {
                    "B": 1 / (1024**3),
                    "KB": 1 / (1024**2),
                    "MB": 1 / 1024,
                    "GB": 1.0,
                }.get(unit, 1.0)
                return round(val * scale, 2)
    except Exception:
        return None
    return None


def get_chip_info() -> dict[str, Any]:
    """Collect non-PII Apple Silicon hardware metadata."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "mlx_version": getattr(mx, "__version__", "unknown"),
        "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
    }
    if sys.platform == "darwin":
        try:
            info["chip"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            mem_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            )
            info["ram_gb"] = round(mem_bytes / (1024**3))
            info["macos_version"] = subprocess.check_output(
                ["sw_vers", "-productVersion"], text=True
            ).strip()
        except Exception:
            pass
    return info


def build_tahoe_cell0_prompt(dataset: str = "tahoe") -> tuple[str, str, set[str]]:
    """Build the exact Rung 1 prompt for Tahoe Control Cell 0 + Panobinostat 0.5 uM."""
    controls_path = hf_hub_download(MODEL_ID, "controls_sample.json")
    mean_path = hf_hub_download(MODEL_ID, f"decoders/{dataset}/mean_delta_global.json")

    with open(controls_path, encoding="utf-8") as f:
        controls = json.load(f)[dataset]
    with open(mean_path, encoding="utf-8") as f:
        mean_deltas = json.load(f)

    genes: list[str] = controls["genes"]
    cell0 = controls["cells"][0]
    cell_id: str = cell0["cell_id"]
    ctrl_expr = np.asarray(cell0["expression"], dtype=np.float32)
    mean_vec = np.asarray([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)

    def top_k_genes(vec: np.ndarray, k: int = 1000) -> str:
        nz = np.flatnonzero(vec > 0)
        order = nz[np.argsort(-vec[nz])[:k]]
        return " ".join(genes[i] for i in order)

    source_sentence = cell0.get("prompt_sentence") or top_k_genes(ctrl_expr, 1000)
    prompt = (
        f"{PREAMBLE}\n\n"
        f"{PANOBINOSTAT_PERTURBATION}\n\n"
        f"Source: {source_sentence}\n\n"
        f"Mean Global prediction: {top_k_genes(baseline, 1000)}\n"
        f"Target: "
    )
    wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    return cell_id, wrapped, {g.upper() for g in genes}


def parse_residual_genes(text: str, valid_genes: set[str]) -> tuple[list[str], list[str], int]:
    """Parse interleaved +GENE / -GENE tokens matching the CellGemma decoder contract."""
    tokens = text.split()
    up: list[str] = []
    down: list[str] = []
    for tok in tokens:
        if len(tok) < 2:
            continue
        sign, gene = tok[0], tok[1:].upper()
        if gene not in valid_genes:
            continue
        if sign == "+":
            up.append(gene)
        elif sign == "-":
            down.append(gene)
    return up, down, len(tokens)


def spearman_rank_corr(ranks_a: list[int], ranks_b: list[int]) -> float | None:
    """Compute Spearman rank correlation between two rank lists without SciPy."""
    n = len(ranks_a)
    if n < 2:
        return None
    a = np.asarray(ranks_a, dtype=np.float64)
    b = np.asarray(ranks_b, dtype=np.float64)
    # Convert to dense ranks (inputs are unique positions, so argsort-argsort is exact)
    ra = np.empty(n, dtype=np.float64)
    rb = np.empty(n, dtype=np.float64)
    ra[np.argsort(a)] = np.arange(n, dtype=np.float64)
    rb[np.argsort(b)] = np.arange(n, dtype=np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    if denom == 0.0:
        return None
    return round(float(np.dot(ra, rb) / denom), 4)


def compute_fidelity_diff(
    cand_up: list[str],
    cand_down: list[str],
    ref_up: list[str],
    ref_down: list[str],
) -> dict[str, Any]:
    """Compute Top-K overlap, Jaccard similarity, and Spearman rho vs. L4 BF16 baseline."""
    results: dict[str, Any] = {}
    for direction, cand, ref in (("up", cand_up, ref_up), ("down", cand_down, ref_down)):
        dir_metrics: dict[str, Any] = {}
        for k in (10, 20, 50, 64, 128):
            if len(cand) < k or len(ref) < k:
                continue
            s_c, s_r = set(cand[:k]), set(ref[:k])
            inter = len(s_c & s_r)
            union = len(s_c | s_r)
            dir_metrics[f"top_{k}"] = {
                "overlap": inter,
                "jaccard": round(inter / union, 4) if union else 0.0,
            }
        # Spearman rho on shared genes within top-64 (matches FIELD_GUIDE.md T4 table)
        # and top-128 when available
        for k in (64, 128):
            if len(cand) < k or len(ref) < k:
                continue
            c_idx = {g: i for i, g in enumerate(cand[:k])}
            r_idx = {g: i for i, g in enumerate(ref[:k])}
            shared = [g for g in ref[:k] if g in c_idx]
            dir_metrics[f"spearman_shared_top_{k}"] = {
                "n_shared": len(shared),
                "rho": spearman_rank_corr([r_idx[g] for g in shared], [c_idx[g] for g in shared]),
            }
        results[direction] = dir_metrics
    return results


def run_generation(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    max_new_tokens: int,
    valid_genes: set[str],
) -> dict[str, Any]:
    """Run deterministic greedy generation and capture throughput + memory telemetry."""
    mx.reset_peak_memory()
    sampler = make_sampler(temp=0.0)
    t0 = time.perf_counter()
    first_tok_s: float | None = None
    chunks: list[str] = []
    last_resp = None

    for resp in mlx_lm.stream_generate(
        model,
        tokenizer,
        prompt=prompt_ids,
        max_tokens=max_new_tokens,
        sampler=sampler,
    ):
        if first_tok_s is None:
            first_tok_s = time.perf_counter() - t0
        chunks.append(resp.text)
        last_resp = resp

    elapsed_s = time.perf_counter() - t0
    raw_text = "".join(chunks)
    up, down, n_raw = parse_residual_genes(raw_text, valid_genes)
    peak_mlx_gb = round(mx.get_peak_memory() / (1024**3), 2)
    phys_footprint_gb = get_macos_phys_footprint_gb()

    gen_tokens = last_resp.generation_tokens if last_resp is not None else 0
    prompt_tps = round(last_resp.prompt_tps, 2) if last_resp is not None else 0.0
    gen_tps = round(last_resp.generation_tps, 2) if last_resp is not None else 0.0
    finish_reason = last_resp.finish_reason if last_resp is not None else None
    hit_eos = finish_reason == "stop"

    return {
        "stats": {
            "prompt_tokens": len(prompt_ids),
            "new_tokens": gen_tokens,
            "hit_eos": hit_eos,
            "finish_reason": finish_reason,
            "ttft_s": round(first_tok_s, 2) if first_tok_s is not None else None,
            "prompt_tps": prompt_tps,
            "elapsed_s": round(elapsed_s, 2),
            "tok_per_s": gen_tps,
            "peak_mlx_memory_gb": peak_mlx_gb,
            "phys_footprint_gb": phys_footprint_gb,
        },
        "n_raw": n_raw,
        "n_up": len(up),
        "n_down": len(down),
        "up": up,
        "down": down,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark google/cellgemma-e4b locally via MLX.")
    parser.add_argument("--model-path", required=True, help="Local path or HF ID for MLX model.")
    parser.add_argument("--label", required=True, help="Short human label (e.g. 'M5 MLX 4-bit').")
    parser.add_argument("--dtype-label", required=True, help="Precision description for JSON output.")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Greedy decode length (default: 512).")
    parser.add_argument(
        "--full-length-probe",
        type=int,
        default=0,
        help="Optional second greedy run (e.g. 8192) for full-length timing comparison.",
    )
    parser.add_argument(
        "--reference-json",
        default="examples/outputs/rung1_l4_bf16.json",
        help="Path to Colab L4 BF16 reference JSON.",
    )
    parser.add_argument("--output", required=True, help="Destination JSON path.")
    args = parser.parse_args()

    cell_id, wrapped_prompt, valid_genes = build_tahoe_cell0_prompt("tahoe")

    model_path = Path(args.model_path)
    disk_gb = round(dir_size_bytes(model_path) / (1024**3), 2) if model_path.exists() else None

    t_load = time.perf_counter()
    model, tokenizer = mlx_lm.load(args.model_path)
    load_time_s = round(time.perf_counter() - t_load, 2)

    # Ensure <turn|> (106) is registered as an EOS token just like HF transformers
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot_id is not None and hasattr(tokenizer, "add_eos_token"):
        tokenizer.add_eos_token("<turn|>")

    prompt_ids = tokenizer.encode(wrapped_prompt, add_special_tokens=False)
    if len(prompt_ids) != 4128:
        raise RuntimeError(
            f"Prompt token mismatch: expected 4128 (Colab L4 baseline), got {len(prompt_ids)}"
        )

    print(
        f"[{args.label}] Loaded in {load_time_s}s (disk={disk_gb} GiB). "
        f"Running greedy max_new_tokens={args.max_new_tokens} (prompt_tokens={len(prompt_ids)})...",
        flush=True,
    )
    greedy_run = run_generation(model, tokenizer, prompt_ids, args.max_new_tokens, valid_genes)
    print(
        f"[{args.label}] {args.max_new_tokens} tok done: "
        f"TTFT={greedy_run['stats']['ttft_s']}s ({greedy_run['stats']['prompt_tps']} tok/s), "
        f"decode={greedy_run['stats']['tok_per_s']} tok/s, "
        f"wall={greedy_run['stats']['elapsed_s']}s, "
        f"MLX peak={greedy_run['stats']['peak_mlx_memory_gb']} GiB, "
        f"phys={greedy_run['stats']['phys_footprint_gb']} GiB, "
        f"parsed=+{greedy_run['n_up']}/-{greedy_run['n_down']}",
        flush=True,
    )

    fidelity: dict[str, Any] | None = None
    ref_path = Path(args.reference_json)
    if ref_path.exists():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        fidelity = compute_fidelity_diff(
            greedy_run["up"],
            greedy_run["down"],
            ref["greedy"]["up"],
            ref["greedy"]["down"],
        )
        print(
            f"[{args.label}] Fidelity vs L4 BF16: "
            f"+GENE top10={fidelity['up'].get('top_10')}, "
            f"+GENE rho64={fidelity['up'].get('spearman_shared_top_64')}, "
            f"-GENE top10={fidelity['down'].get('top_10')}, "
            f"-GENE rho64={fidelity['down'].get('spearman_shared_top_64')}",
            flush=True,
        )

    full_probe: dict[str, Any] | None = None
    if args.full_length_probe > 0:
        print(
            f"[{args.label}] Running full-length probe max_new_tokens={args.full_length_probe}...",
            flush=True,
        )
        full_run = run_generation(model, tokenizer, prompt_ids, args.full_length_probe, valid_genes)
        # Keep summary stats + top 128 preview in JSON to avoid bloating committed receipts
        full_probe = {
            "stats": full_run["stats"],
            "n_raw": full_run["n_raw"],
            "n_up": full_run["n_up"],
            "n_down": full_run["n_down"],
            "up_preview_20": full_run["up"][:20],
            "down_preview_20": full_run["down"][:20],
        }
        print(
            f"[{args.label}] Full probe ({args.full_length_probe} tok): "
            f"generated={full_run['stats']['new_tokens']} (hit_eos={full_run['stats']['hit_eos']}), "
            f"decode={full_run['stats']['tok_per_s']} tok/s, "
            f"wall={full_run['stats']['elapsed_s']}s, "
            f"parsed=+{full_run['n_up']}/-{full_run['n_down']}",
            flush=True,
        )

    payload: dict[str, Any] = {
        "label": args.label,
        "hardware": get_chip_info(),
        "dtype": args.dtype_label,
        "model_id": MODEL_ID,
        "dataset": "tahoe",
        "cell_id": cell_id,
        "perturbation": PANOBINOSTAT_PERTURBATION,
        "max_new_tokens": args.max_new_tokens,
        "disk_gib": disk_gb,
        "load_time_s": load_time_s,
        "greedy": greedy_run,
        "fidelity_vs_l4_bf16": fidelity,
    }
    if full_probe is not None:
        payload[f"greedy_{args.full_length_probe}"] = full_probe

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.label}] Saved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
