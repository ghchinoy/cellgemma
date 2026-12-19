#!/usr/bin/env python3
"""Air-gapped (--offline) SMILES validation, HGNC annotation, and Fisher/BH pathway enrichment.

Designed for pre-patent pharma and biotech environments where proprietary SMILES strings
and candidate gene lists must never leave the local machine (zero PubChem, Enrichr, or
MyGene.info HTTPS calls).

Core enrichment and HGNC lookup use Python's standard library only (math.lgamma exact
one-sided Fisher's exact test + Benjamini-Hochberg FDR) so they work inside any Python
environment, including zero-PyTorch Apple Silicon MLX venvs. Optional RDKit support
canonicalizes Kekule SMILES (e.g. from PubChem) to RDKit aromatic SMILES matching
CellGemma's training tokenization.

References:
  - https://developers.google.com/edge/litert-lm/integrations/antigravity
  - https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OFFLINE_DIR = REPO_ROOT / "data/offline"

LIBRARY_FILES = {
    "MSigDB_Hallmark_2020": "MSigDB_Hallmark_2020.gmt",
    "GO_Biological_Process_2023": "GO_Biological_Process_2023.gmt.gz",
}
HGNC_FILE = "hgnc_approved_symbols.tsv.gz"

_SMILES_ALLOWED_RE = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)\\/=#$%.:*~]+$")


def _open_maybe_gzip(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_gmt(path: Path) -> dict[str, set[str]]:
    """Load a .gmt or .gmt.gz gene-set library into {term: {UPPERCASE_GENES}}."""
    gene_sets: dict[str, set[str]] = {}
    with _open_maybe_gzip(path) as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            term = parts[0].strip()
            genes = {g.split(",")[0].strip().upper() for g in parts[2:] if g.strip()}
            if term and genes:
                gene_sets[term] = genes
    return gene_sets


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact_greater(overlap: int, term_size: int, query_size: int, background_size: int = 20000) -> float:
    """Exact one-sided Fisher's exact / hypergeometric survival p-value P(X >= overlap)."""
    if overlap <= 0:
        return 1.0
    bg = max(background_size, term_size + query_size - overlap)
    max_k = min(term_size, query_size)
    denom = _log_comb(bg, query_size)
    log_terms = [
        _log_comb(term_size, x) + _log_comb(bg - term_size, query_size - x) - denom
        for x in range(overlap, max_k + 1)
    ]
    if not log_terms:
        return 1.0
    m = max(log_terms)
    p = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, max(0.0, p))


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m, 0, -1):
        orig_idx, p = indexed[rank_rev - 1]
        val = min(running_min, p * m / rank_rev)
        running_min = val
        adjusted[orig_idx] = min(1.0, max(0.0, val))
    return adjusted


def run_offline_enrichment(
    gene_list: list[str],
    libraries: tuple[str, ...] = ("MSigDB_Hallmark_2020", "GO_Biological_Process_2023"),
    offline_dir: Path = DEFAULT_OFFLINE_DIR,
    background_size: int = 20000,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Run local Fisher's exact + BH FDR overrepresentation analysis against static GMT files."""
    query = {g.strip().upper() for g in gene_list if g.strip()}
    if not query:
        return []
    q_len = len(query)
    all_rows: list[dict[str, Any]] = []

    for lib_name in libraries:
        gmt_rel = LIBRARY_FILES.get(lib_name)
        gmt_path = (offline_dir / gmt_rel) if gmt_rel else Path(lib_name)
        if not gmt_path.exists():
            raise FileNotFoundError(f"Offline GMT library not found: {gmt_path}")
        gene_sets = load_gmt(gmt_path)

        tested: list[dict[str, Any]] = []
        raw_p: list[float] = []
        for term, members in gene_sets.items():
            hits = sorted(query & members)
            k = len(hits)
            if k == 0:
                continue
            t_len = len(members)
            p = fisher_exact_greater(k, t_len, q_len, background_size)
            a, b = k, max(0, q_len - k)
            c, d = max(0, t_len - k), max(0, background_size - q_len - t_len + k)
            odds_ratio = ((a * d) / (b * c)) if (b * c) > 0 else float("inf")
            tested.append(
                {
                    "library": lib_name,
                    "term": term,
                    "overlap": f"{k}/{t_len}",
                    "overlap_count": k,
                    "term_size": t_len,
                    "p_value": p,
                    "odds_ratio": round(odds_ratio, 2) if math.isfinite(odds_ratio) else 9999.0,
                    "genes": ";".join(hits),
                }
            )
            raw_p.append(p)

        adj_p = benjamini_hochberg(raw_p)
        for row, qv in zip(tested, adj_p):
            row["adj_p_value"] = qv
        tested.sort(key=lambda r: (r["adj_p_value"], r["p_value"], -r["overlap_count"]))
        all_rows.extend(tested[:top_n])

    all_rows.sort(key=lambda r: (r["adj_p_value"], r["p_value"], -r["overlap_count"]))
    return all_rows


def lookup_hgnc_offline(
    symbols: list[str],
    offline_dir: Path = DEFAULT_OFFLINE_DIR,
) -> dict[str, dict[str, str]]:
    """Look up approved human HGNC gene names & metadata locally with zero network calls."""
    targets = {s.strip().upper() for s in symbols if s.strip()}
    if not targets:
        return {}
    hgnc_path = offline_dir / HGNC_FILE
    if not hgnc_path.exists():
        raise FileNotFoundError(f"Offline HGNC table not found: {hgnc_path}")

    found: dict[str, dict[str, str]] = {}
    with _open_maybe_gzip(hgnc_path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            sym = row["symbol"].upper()
            if sym in targets:
                found[sym] = {
                    "symbol": row["symbol"],
                    "name": row["name"],
                    "locus_group": row["locus_group"],
                    "ensembl_gene_id": row["ensembl_gene_id"],
                }
                if len(found) == len(targets):
                    break
    return found


def validate_and_canonicalize_smiles_offline(
    smiles: str,
    require_rdkit: bool = False,
) -> dict[str, Any]:
    """Validate SMILES locally and canonicalize to RDKit aromatic SMILES when RDKit is installed.

    Converts PubChem Kekule SMILES (e.g. CC1=C(C2=CC=CC=C2N1)...) into RDKit canonical
    aromatic SMILES (Cc1[nH]c2ccccc2c1...) so CellGemma tokenization matches its training
    corpus (4,128 tokens for Panobinostat on Tahoe Cell 0) with zero network egress.
    """
    raw = smiles.strip()
    if not raw or not _SMILES_ALLOWED_RE.match(raw):
        raise ValueError(f"Invalid SMILES characters or empty string: {smiles!r}")

    # Pure-Python bracket / parenthesis balance check
    paren = bracket = 0
    for ch in raw:
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
        if paren < 0 or bracket < 0:
            raise ValueError(f"Unbalanced SMILES delimiters: {smiles!r}")
    if paren != 0 or bracket != 0:
        raise ValueError(f"Unclosed SMILES delimiters: {smiles!r}")

    try:
        from rdkit import Chem  # type: ignore
        from rdkit.Chem import Descriptors, rdMolDescriptors  # type: ignore

        mol = Chem.MolFromSmiles(raw)
        if mol is None:
            raise ValueError(f"RDKit rejected invalid SMILES chemistry: {smiles!r}")
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        return {
            "valid": True,
            "validator": "rdkit",
            "input_smiles": raw,
            "canonical_aromatic_smiles": canonical,
            "was_normalized": canonical != raw,
            "molecular_formula": rdMolDescriptors.CalcMolFormula(mol),
            "molecular_weight": round(float(Descriptors.MolWt(mol)), 2),
        }
    except ImportError:
        if require_rdkit:
            raise
        return {
            "valid": True,
            "validator": "stdlib_syntax_only",
            "input_smiles": raw,
            "canonical_aromatic_smiles": raw,
            "was_normalized": False,
            "note": "RDKit not installed; validated syntax only (install rdkit to convert Kekule -> aromatic SMILES).",
        }


def load_compound_table_offline(csv_path: Path, drug_name: str) -> dict[str, Any]:
    """Resolve a proprietary compound's SMILES from a local CSV (columns: drug_name, smiles)."""
    target = drug_name.strip().lower()
    with open(csv_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("drug_name") or row.get("name") or "").strip()
            if name.lower() == target:
                res = validate_and_canonicalize_smiles_offline(row["smiles"])
                res["drug_name"] = name
                res["source"] = str(csv_path)
                return res
    raise KeyError(f"Drug {drug_name!r} not found in local compound table {csv_path}")


def verify_against_enrichr_baselines(offline_dir: Path = DEFAULT_OFFLINE_DIR) -> dict[str, Any]:
    """Verify offline Fisher/BH enrichment matches committed Enrichr Panobinostat & MYC KD baselines."""
    # 1. Panobinostat Stage 1 residual genes (examples/outputs/rung1_l4_bf16.json)
    pano = json.loads((REPO_ROOT / "examples/outputs/rung1_l4_bf16.json").read_text())["sample_T0.7_seed42"]
    pano_down_hm = run_offline_enrichment(
        pano["down"], libraries=("MSigDB_Hallmark_2020",), offline_dir=offline_dir, top_n=5
    )
    pano_up_go = run_offline_enrichment(
        pano["up"], libraries=("GO_Biological_Process_2023",), offline_dir=offline_dir, top_n=5
    )

    # 2. K562 MYC CRISPRi knockdown (examples/outputs/bonus_k562_myc_knockdown.json)
    myc = json.loads((REPO_ROOT / "examples/outputs/bonus_k562_myc_knockdown.json").read_text())
    myc_up_hm = run_offline_enrichment(
        myc["top25_up_stage1"], libraries=("MSigDB_Hallmark_2020",), offline_dir=offline_dir, top_n=3
    )
    myc_down_go = run_offline_enrichment(
        myc["top25_down_stage1"], libraries=("GO_Biological_Process_2023",), offline_dir=offline_dir, top_n=3
    )

    # 3. Panobinostat Kekule -> RDKit aromatic SMILES check
    pubchem_kekule = "CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)/C=C/C(=O)NO"
    expected_aromatic = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"
    smiles_check = validate_and_canonicalize_smiles_offline(pubchem_kekule)
    if smiles_check["validator"] == "rdkit":
        assert smiles_check["canonical_aromatic_smiles"] == expected_aromatic, (
            f"RDKit canonical mismatch: {smiles_check['canonical_aromatic_smiles']}"
        )

    # 4. Offline HGNC lookup check
    hgnc = lookup_hgnc_offline(["H1-0", "DHRS2", "MDM2", "MYC", "GYPB", "ALAS2"], offline_dir=offline_dir)
    assert len(hgnc) == 6, f"Missing HGNC symbols: {hgnc}"

    # Verify top Hallmark & GO hits match committed Enrichr biological signatures
    pano_down_terms = [r["term"] for r in pano_down_hm]
    assert "Hypoxia" in pano_down_terms[:3], f"Expected Hypoxia in Panobinostat down Hallmark, got {pano_down_terms}"
    assert any(
        k in r["term"] for r in pano_up_go[:5] for k in ("Apoptotic", "Chromosome Condensation")
    ), f"Expected HDACi apoptosis/chromatin GO term in Panobinostat residual up, got {pano_up_go}"
    assert myc_up_hm and myc_up_hm[0]["term"].lower() == "heme metabolism", f"Expected Heme Metabolism #1 for MYC KD up, got {myc_up_hm}"
    assert myc_down_go and "Cytoplasmic Translation" in myc_down_go[0]["term"], f"Expected Cytoplasmic Translation #1 for MYC KD down, got {myc_down_go}"

    return {
        "status": "PASS",
        "smiles_check": smiles_check,
        "hgnc_verified_n": len(hgnc),
        "panobinostat_down_hallmark_top3": [
            {"term": r["term"], "overlap": r["overlap"], "adj_p_value": float(f"{r['adj_p_value']:.3e}")}
            for r in pano_down_hm[:3]
        ],
        "panobinostat_up_go_top3": [
            {"term": r["term"], "overlap": r["overlap"], "adj_p_value": float(f"{r['adj_p_value']:.3e}")}
            for r in pano_up_go[:3]
        ],
        "myc_kd_up_hallmark_top1": {
            "term": myc_up_hm[0]["term"],
            "overlap": myc_up_hm[0]["overlap"],
            "adj_p_value": float(f"{myc_up_hm[0]['adj_p_value']:.3e}"),
        },
        "myc_kd_down_go_top1": {
            "term": myc_down_go[0]["term"],
            "overlap": myc_down_go[0]["overlap"],
            "adj_p_value": float(f"{myc_down_go[0]['adj_p_value']:.3e}"),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Air-gapped offline CellGemma grounding toolkit.")
    ap.add_argument("--verify-baselines", action="store_true", help="Verify offline Fisher/BH & HGNC against committed Enrichr baselines.")
    ap.add_argument("--canonicalize-smiles", default="", help="Validate and canonicalize a SMILES string offline.")
    ap.add_argument("--lookup-genes", default="", help="Comma-separated HGNC gene symbols to annotate offline.")
    ap.add_argument("--enrich", default="", help="Comma-separated HGNC gene symbols to enrich offline.")
    ap.add_argument("--top-n", type=int, default=5)
    args = ap.parse_args()

    if args.verify_baselines:
        print(json.dumps(verify_against_enrichr_baselines(), indent=2))
        return 0
    if args.canonicalize_smiles:
        print(json.dumps(validate_and_canonicalize_smiles_offline(args.canonicalize_smiles), indent=2))
        return 0
    if args.lookup_genes:
        syms = [s.strip() for s in args.lookup_genes.split(",") if s.strip()]
        print(json.dumps(lookup_hgnc_offline(syms), indent=2))
        return 0
    if args.enrich:
        syms = [s.strip() for s in args.enrich.split(",") if s.strip()]
        print(json.dumps(run_offline_enrichment(syms, top_n=args.top_n), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
