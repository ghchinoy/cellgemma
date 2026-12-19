#!/usr/bin/env python3
"""Repeatable local exercise & verification harness for skills/cellgemma-analyst.

Exercises every hard gate and contract in skills/cellgemma-analyst/SKILL.md
locally on macOS/Apple Silicon (zero Colab or PyTorch required):

  --mode fast : Runs 7 deterministic contract checks (~5-10s, no Stage 1 GPU decode):
                1. SKILL.md frontmatter, links, and secret/path hygiene
                2. Local Apple Silicon Path A1 pre-flight (chip, RAM, memory_pressure, procs)
                3. Live PubChem REST API SMILES lookup (Hard Gate #3)
                4. Exact Gemma 4 prompt schema & 4,128-token parity + CRISPR kg_sentences
                5. Pure-NumPy Stage 2 ExpressionDecoder float32 parity vs. Colab PyTorch CSV
                6. Live MyGene.info programmatic gene-grounding check (Hard Gate #5)
                7. Phase E report contract linter (positive + negative cases)

  --mode full : Runs all 7 fast checks PLUS Check 8: live local MLX Stage 1 generation
                (64 tokens) -> pure-NumPy Stage 2 LFC reconstruction on Tahoe Cell 0.

Usage:
    ~/.local/share/uv/tools/mlx-lm/bin/python scripts/exercise_cellgemma_skill.py --mode fast
    ~/.local/share/uv/tools/mlx-lm/bin/python scripts/exercise_cellgemma_skill.py \
        --mode full --model-path google/cellgemma-e4b \
        --output examples/outputs/skill_exercise_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file

MODEL_ID = "google/cellgemma-e4b"
REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_FILES_ONLY = False

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def timed_check(name: str, fn) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        status, details = fn()
    except Exception as exc:
        status = "FAIL"
        details = {"error": f"{type(exc).__name__}: {exc}"}
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    print(f"[{status:4s}] {name:<34s} ({elapsed_ms:>7.1f} ms)  {details.get('summary', '')}", flush=True)
    return {"check": name, "status": status, "elapsed_ms": elapsed_ms, "details": details}


def check_skill_manifest() -> tuple[str, dict[str, Any]]:
    skill_path = REPO_ROOT / "skills/cellgemma-analyst/SKILL.md"
    text = skill_path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), "Missing YAML frontmatter"
    fm = text.split("---\n", 2)[1]
    assert "name: cellgemma-analyst" in fm, "Frontmatter name mismatch"
    assert f'model_id: "{MODEL_ID}"' in fm, "Frontmatter model_id mismatch"

    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    checked_files = [skill_path] + sorted((skill_path.parent / "references").glob("*.md"))
    missing_links: list[str] = []
    leaks: list[str] = []
    leak_re = re.compile(r"hf_[A-Za-z0-9]{10,}|mcpProxyToken|/Users/|/home/")
    for md in checked_files:
        content = md.read_text(encoding="utf-8")
        if leak_re.search(content):
            leaks.append(str(md.relative_to(REPO_ROOT)))
        for target in link_re.findall(content):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            rel = target.split("#")[0]
            if rel and not (md.parent / rel).exists():
                missing_links.append(f"{md.name} -> {target}")

    assert not missing_links, f"Broken relative links: {missing_links}"
    assert not leaks, f"Potential secret/local-path leak in: {leaks}"
    return "PASS", {
        "files_checked": len(checked_files),
        "summary": f"{len(checked_files)} skill markdown files, 0 broken links, 0 leaks",
    }


def check_host_preflight() -> tuple[str, dict[str, Any]]:
    info: dict[str, Any] = {"platform": sys.platform}
    if sys.platform == "darwin":
        info["chip"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        info["ram_gb"] = round(mem_bytes / (1024**3))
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
        info["summary"] = (
            f"{info['chip']} ({info['ram_gb']} GB, free={info.get('memory_free_pct', '?')}, "
            f"competing_procs={len(info['competing_model_procs'])})"
        )
    else:
        info["summary"] = f"Non-macOS host ({sys.platform})"
    return "PASS", info


def check_pubchem_smiles(offline: bool) -> tuple[str, dict[str, Any]]:
    if offline:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import offline_grounding as og

        kekule = "CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)/C=C/C(=O)NO"
        res = og.validate_and_canonicalize_smiles_offline(kekule)
        assert res["valid"], f"Offline SMILES validation failed: {res}"
        return "PASS", {
            **res,
            "mode": "offline",
            "summary": f"Offline SMILES verified ({res['validator']}, normalized={res['was_normalized']})",
        }
    fetched: dict[str, str] = {}
    for drug in ("Panobinostat", "Trametinib"):
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{urllib.parse.quote(drug)}/property/IsomericSMILES,CanonicalSMILES/JSON"
        )
        with urllib.request.urlopen(url, timeout=15) as resp:
            props = json.loads(resp.read().decode())["PropertyTable"]["Properties"][0]
        smiles = (
            props.get("IsomericSMILES")
            or props.get("CanonicalSMILES")
            or props.get("SMILES")
            or props.get("ConnectivitySMILES")
        )
        assert smiles and len(smiles) > 10, f"Invalid SMILES for {drug}: {smiles}"
        fetched[drug] = smiles
    return "PASS", {
        "compounds": fetched,
        "summary": f"Verified {len(fetched)} SMILES via PubChem REST API",
    }


def build_tahoe_cell0() -> tuple[str, list[str], np.ndarray, np.ndarray, str]:
    controls = json.loads(
        Path(hf_hub_download(MODEL_ID, "controls_sample.json", local_files_only=LOCAL_FILES_ONLY)).read_text()
    )["tahoe"]
    mean_deltas = json.loads(
        Path(
            hf_hub_download(MODEL_ID, "decoders/tahoe/mean_delta_global.json", local_files_only=LOCAL_FILES_ONLY)
        ).read_text()
    )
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
    perturb = (
        "Drug name: Panobinostat\n"
        "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
        "Concentration: 0.5 uM"
    )
    prompt = (
        f"{PREAMBLE}\n\n{perturb}\n\n"
        f"Source: {source_str}\n\n"
        f"Mean Global prediction: {top_k(baseline, 1000)}\n"
        f"Target: "
    )
    wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    return cell0["cell_id"], genes, ctrl_expr, baseline, wrapped


def check_prompt_schema_and_tokens() -> tuple[str, dict[str, Any]]:
    from transformers import AutoTokenizer

    cell_id, _, _, _, wrapped = build_tahoe_cell0()
    kg = json.loads(
        Path(hf_hub_download(MODEL_ID, "kg_sentences.json", local_files_only=LOCAL_FILES_ONLY)).read_text()
    )
    assert "MYC" in kg and len(kg["MYC"].strip()) > 30, "MYC missing from kg_sentences.json"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=LOCAL_FILES_ONLY)
    ids = tokenizer.encode(wrapped, add_special_tokens=False)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    assert len(ids) == 4128, f"Expected 4128 prompt tokens, got {len(ids)}"
    assert ids[0] == tokenizer.bos_token_id and ids[1] != tokenizer.bos_token_id, "Duplicate <bos> detected"
    assert eot_id == 106, f"Unexpected <turn|> token ID: {eot_id}"
    return "PASS", {
        "cell_id": cell_id,
        "prompt_tokens": len(ids),
        "eot_token_id": eot_id,
        "kg_genes_available": len(kg),
        "summary": f"prompt_tokens={len(ids)} (exact), eot={eot_id}, {len(kg):,} KG entries",
    }


def decoder_forward_numpy(
    weights: dict[str, np.ndarray],
    features: np.ndarray,
    ctrl_vals: np.ndarray,
    max_exp_arg: float = 88.0,
) -> np.ndarray:
    eps = np.float32(1e-6)
    ctrl = ctrl_vals.astype(np.float32).reshape(-1, 1)
    x = np.concatenate([features.astype(np.float32), ctrl], axis=1)
    mean = weights["bn0.running_mean"].astype(np.float32)
    var = weights["bn0.running_var"].astype(np.float32)
    gamma = weights["bn0.weight"].astype(np.float32)
    beta = weights["bn0.bias"].astype(np.float32)
    x = (x - mean) / np.sqrt(var + np.float32(1e-5)) * gamma + beta
    linear_idxs = sorted({
        int(k.split(".")[1])
        for k, v in weights.items()
        if k.startswith("mlp.") and k.endswith(".weight") and v.ndim == 2
    })
    for pos, idx in enumerate(linear_idxs):
        w = weights[f"mlp.{idx}.weight"].astype(np.float32)
        b = weights[f"mlp.{idx}.bias"].astype(np.float32)
        x = x @ w.T + b
        if pos < len(linear_idxs) - 1:
            x = np.maximum(x, np.float32(0.0))
    ctrl_safe = ctrl - np.where(x >= 0, eps, -eps)
    exp_term = np.minimum(x / ctrl_safe, np.float32(max_exp_arg))
    neg_delta = ctrl_safe * (np.exp(exp_term) - np.float32(1.0))
    return (np.where(x > 0, x, neg_delta) + eps).reshape(-1)


def reconstruct_numpy(
    up: list[str],
    down: list[str],
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    weights: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        deltas = decoder_forward_numpy(
            weights, np.asarray(feats, dtype=np.float32), np.asarray(ctrl_vals, dtype=np.float32)
        )
        res_vec[idxs] = deltas
    pred_expr = baseline + res_vec
    pred_lfc = pred_expr - ctrl_expr
    return pred_expr, pred_lfc, res_vec


def check_stage2_numpy_decoder() -> tuple[str, dict[str, Any]]:
    _, genes, ctrl_expr, baseline, _ = build_tahoe_cell0()
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    weights = load_file(
        hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors", local_files_only=LOCAL_FILES_ONLY)
    )
    r1 = json.loads((REPO_ROOT / "examples/outputs/rung1_l4_bf16.json").read_text())["sample_T0.7_seed42"]
    _, pred_lfc, res_vec = reconstruct_numpy(r1["up"], r1["down"], genes, ctrl_expr, baseline, weights)

    max_res_diff = max_lfc_diff = 0.0
    n_rows = 0
    with open(REPO_ROOT / "examples/outputs/rung2_panobinostat_top_degs.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            idx = gene_to_idx[row["gene"].upper()]
            max_res_diff = max(max_res_diff, abs(float(res_vec[idx]) - float(row["residual_delta"])))
            max_lfc_diff = max(max_lfc_diff, abs(float(pred_lfc[idx]) - float(row["predicted_lfc"])))
            n_rows += 1
    assert max_res_diff < 1e-5 and max_lfc_diff < 1e-5, f"Parity drift: {max_res_diff}, {max_lfc_diff}"
    return "PASS", {
        "genes_verified": n_rows,
        "max_abs_diff_residual": float(f"{max_res_diff:.2e}"),
        "max_abs_diff_lfc": float(f"{max_lfc_diff:.2e}"),
        "summary": f"{n_rows} genes matched Colab PyTorch CSV (max_diff={max_lfc_diff:.2e})",
    }


def check_pathway_grounding_api(offline: bool) -> tuple[str, dict[str, Any]]:
    if offline:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import offline_grounding as og

        res = og.verify_against_enrichr_baselines()
        return "PASS", {
            **res,
            "mode": "offline",
            "summary": (
                f"Offline Fisher/BH + HGNC ({res['hgnc_verified_n']} genes): "
                f"Pano down #1={res['panobinostat_down_hallmark_top3'][0]['term']}, "
                f"MYC up #1={res['myc_kd_up_hallmark_top1']['term']}"
            ),
        }
    url = "https://mygene.info/v3/query?q=symbol:H1-0+OR+symbol:DHRS2+OR+symbol:MDM2&species=human&fields=symbol,name&size=10"
    with urllib.request.urlopen(url, timeout=15) as resp:
        hits = json.loads(resp.read().decode()).get("hits", [])
    symbols = {h.get("symbol", "").upper() for h in hits}
    assert {"H1-0", "DHRS2", "MDM2"}.issubset(symbols), f"Missing expected genes in MyGene response: {symbols}"
    return "PASS", {
        "grounded_symbols": sorted(symbols & {"H1-0", "DHRS2", "MDM2"}),
        "summary": "Verified live MyGene.info grounding for H1-0, DHRS2, MDM2",
    }


def validate_phase_e_report(report_text: str) -> list[str]:
    """Validate mandatory Phase E sections required by SKILL.md."""
    lower = report_text.lower()
    errors: list[str] = []
    if "in silico" not in lower or "wet-lab" not in lower:
        errors.append("Missing mandatory in silico / wet-lab validation caveat")
    if not any(tok in lower for tok in ("unreplicated", "exploratory", "consensus", "replicates")):
        errors.append("Missing explicit run-mode label (unreplicated/exploratory vs. consensus)")
    if not any(tok in lower for tok in ("enrichr", "mygene", "adj p", "adjusted p", "offline fisher", "msigdb", "hgnc")):
        errors.append("Missing programmatic pathway/gene grounding citation")
    return errors


def check_phase_e_report_contract() -> tuple[str, dict[str, Any]]:
    good_report = (
        "Run mode: exploratory (n=1, unreplicated). Local Apple M5 MLX 8-bit. "
        "Enrichr MSigDB_Hallmark_2020: Hypoxia (11/200, adj p=1.83e-07). "
        "Caveat: These in silico hypotheses require wet-lab validation; not for clinical use."
    )
    bad_report = "Panobinostat strongly upregulated H1-0 and downregulated MDM2."
    good_errs = validate_phase_e_report(good_report)
    bad_errs = validate_phase_e_report(bad_report)
    assert not good_errs, f"Compliant report failed: {good_errs}"
    assert len(bad_errs) == 3, f"Non-compliant report should fail 3 gates, got {bad_errs}"
    return "PASS", {
        "positive_errors": good_errs,
        "negative_gates_caught": len(bad_errs),
        "summary": "Compliant report passed; non-compliant report caught all 3 missing gates",
    }


def check_live_local_mlx_e2e(model_path: str, max_new_tokens: int) -> tuple[str, dict[str, Any]]:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    _, genes, ctrl_expr, baseline, wrapped = build_tahoe_cell0()
    valid_genes = set(genes)
    model, tokenizer = mlx_lm.load(model_path)
    if hasattr(tokenizer, "add_eos_token"):
        tokenizer.add_eos_token("<turn|>")
    prompt_ids = tokenizer.encode(wrapped, add_special_tokens=False)
    assert len(prompt_ids) == 4128, f"Expected 4128 tokens, got {len(prompt_ids)}"

    mx.reset_peak_memory()
    chunks: list[str] = []
    last_resp = None
    for resp in mlx_lm.stream_generate(
        model, tokenizer, prompt=prompt_ids, max_tokens=max_new_tokens, sampler=make_sampler(temp=0.0)
    ):
        chunks.append(resp.text)
        last_resp = resp

    raw_text = "".join(chunks)
    tokens = raw_text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in valid_genes]
    down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in valid_genes]
    assert len(up) >= max_new_tokens // 8 and len(down) >= max_new_tokens // 8, (
        f"Collapsed or invalid Stage 1 output: +{len(up)}/-{len(down)}"
    )

    weights = load_file(
        hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors", local_files_only=LOCAL_FILES_ONLY)
    )
    _, pred_lfc, _ = reconstruct_numpy(up, down, genes, ctrl_expr, baseline, weights)
    peak_gb = round(mx.get_peak_memory() / (1024**3), 2)
    gen_tps = round(last_resp.generation_tps, 2) if last_resp is not None else 0.0
    return "PASS", {
        "max_new_tokens": max_new_tokens,
        "decode_tok_per_s": gen_tps,
        "peak_mlx_gib": peak_gb,
        "parsed_up": len(up),
        "parsed_down": len(down),
        "top_5_up": up[:5],
        "top_5_down": down[:5],
        "lfc_range": [round(float(pred_lfc.min()), 3), round(float(pred_lfc.max()), 3)],
        "summary": f"+{len(up)}/-{len(down)} valid DEGs @ {gen_tps} tok/s ({peak_gb} GiB MLX), LFC decoded",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Exercise and verify skills/cellgemma-analyst locally.")
    ap.add_argument("--mode", choices=["fast", "full"], default="fast")
    ap.add_argument("--model-path", default=MODEL_ID, help="Local MLX path or HF ID for --mode full.")
    ap.add_argument("--max-new-tokens", type=int, default=64, help="Stage 1 tokens for --mode full.")
    ap.add_argument("--offline", action="store_true", help="Air-gapped mode: zero network egress (local HF cache + offline SMILES/Fisher/HGNC grounding).")
    ap.add_argument("--output", default="", help="Optional path to write JSON exercise receipt.")
    args = ap.parse_args()

    if args.offline:
        global LOCAL_FILES_ONLY
        LOCAL_FILES_ONLY = True
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    checks = [
        timed_check("1. skill_manifest_and_links", check_skill_manifest),
        timed_check("2. host_preflight_path_a1", check_host_preflight),
        timed_check("3. pubchem_smiles_gate", lambda: check_pubchem_smiles(args.offline)),
        timed_check("4. prompt_schema_4128_tokens", check_prompt_schema_and_tokens),
        timed_check("5. stage2_numpy_decoder_parity", check_stage2_numpy_decoder),
        timed_check("6. mygene_grounding_gate", lambda: check_pathway_grounding_api(args.offline)),
        timed_check("7. phase_e_report_contract", check_phase_e_report_contract),
    ]
    if args.mode == "full":
        checks.append(
            timed_check(
                "8. live_local_mlx_e2e",
                lambda: check_live_local_mlx_e2e(args.model_path, args.max_new_tokens),
            )
        )

    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_skip = sum(1 for c in checks if c["status"] == "SKIP")
    print(f"\nSkill Exercise Summary ({args.mode}): {n_pass} PASS, {n_skip} SKIP, {n_fail} FAIL", flush=True)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "skill": "cellgemma-analyst",
            "mode": args.mode,
            "summary": {"pass": n_pass, "skip": n_skip, "fail": n_fail},
            "checks": checks,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved receipt -> {out_path}", flush=True)

    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
