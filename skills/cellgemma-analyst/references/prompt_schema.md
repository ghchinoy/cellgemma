# CellGemma Prompt Schema & Perturbation Formatting Reference

Verified directly against `google/cellgemma-e4b` (`README.md`, `tokenizer_config.json`) on Hugging Face.

---

## 1. Verbatim Fixed Preamble

Do **not** paraphrase, shorten, or append conversational text to `PREAMBLE`:

```python
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
```

---

## 2. Strict Section Order & Gemma 4 Turn Wrapper

CellGemma requires sections in this exact order:

```text
{PREAMBLE}

{perturbation_text}

Source: {top_1000_control_genes_space_separated}

Mean Global prediction: {top_1000_mean_shift_baseline_genes_space_separated}
Target: 
```

Wrap with the native Gemma 4 turn tokens and tokenize with **`add_special_tokens=False`** (so `<bos>` is not duplicated):

```python
wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
eot_id = tokenizer.convert_tokens_to_ids("<turn|>")  # 106 in google/cellgemma-e4b
eos_ids = [i for i in [tokenizer.eos_token_id, eot_id] if i is not None]
```

**Do not:**
- Inject a system prompt or chat template (`apply_chat_template` is unnecessary and risks inserting thinking/system wrappers).
- Add `<|think|>` tokens (CellGemma does not support thinking mode).
- Change section headers (`Source:`, `Mean Global prediction:`, `Target:`).

---

## 3. Perturbation Metadata Schemas by Modality

### A. Small-Molecule Drugs (`tahoe`, `sciplex`, `emeraldbay`, `l1000`)
Include explicit units for concentration (`uM`, `nM`, etc.) and verified canonical/isomeric SMILES:

```text
Drug name: Panobinostat
Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1
Concentration: 0.5 uM
```

**Always verify SMILES via PubChem REST API (never from LLM memory):**

```python
import json, urllib.parse, urllib.request

def fetch_pubchem_smiles(drug_name: str) -> str:
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{urllib.parse.quote(drug_name)}/property/IsomericSMILES,CanonicalSMILES/JSON"
    )
    with urllib.request.urlopen(url, timeout=15) as resp:
        props = json.loads(resp.read().decode())["PropertyTable"]["Properties"][0]
    return (
        props.get("IsomericSMILES")
        or props.get("CanonicalSMILES")
        or props.get("SMILES")
        or props.get("ConnectivitySMILES")
    )
```

> **Critical Chemistry Guardrail (Kekulé vs. RDKit Aromatic SMILES & Air-Gapped Mode):** PubChem REST returns **Kekulé SMILES** (explicit double bonds, e.g., `CC1=C(C2=CC=CC=C2N1)...`, `4,135` tokens for Panobinostat on Tahoe Cell 0), whereas CellGemma's training corpus uses **RDKit canonical aromatic SMILES** (`Cc1[nH]c2ccccc2c1...`, `4,128` tokens). In our empirical testing (`docs/OFFLINE_AGENT_SPIKE.md`), passing Kekulé SMILES shifted Panobinostat's Stage 1 top upregulated hits away from histone markers (`+H1-0`/`+H3-3B`). Always normalize SMILES via RDKit (`Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)`)—and for proprietary pre-patent compounds, validate locally via `scripts/offline_grounding.py --canonicalize-smiles` or a local CSV (`load_compound_table_offline`) with zero PubChem network egress.

### B. CRISPR Genetic Knockdowns (`k562`, `hepg2`, `jurkat`, `rpe1`, `norman`, `vcc`)
Use `Gene knockdown:` followed by the gene's entry from `kg_sentences.json` (bundled in `google/cellgemma-e4b`), **not** a bare gene symbol:

```python
kg = load_hf_json("kg_sentences.json")
perturbation_text = f"Gene knockdown: {kg['MYC'].strip()}"
```

### C. Cytokines (`parse`, `dong`)
Write the cytokine's HGNC gene symbol followed by its `kg_sentences.json` sentence (e.g., `IFNG` + its knowledge-graph sentence for IFN-γ).

### D. Clinical Treatments (`tisch`)
Write the plain-text clinical treatment name.

### E. Combinatorial Perturbations
Write each perturbation entry in full on consecutive lines using the exact single-perturbation format (e.g., two `Gene knockdown:` entries in sequence).

---

## 4. Sampling Parameters & Token Budgets

- **Official evaluation settings:** `do_sample=True`, `temperature=0.7`, `max_new_tokens=8192`.
- **Interactive `colab-mcp` settings (eager HF `transformers`):**
  - CellGemma strictly interleaves `+GENE` and `-GENE` from largest residual effect downward (~2.0 tokens per gene: sign token + whole-gene symbol token).
  - `max_new_tokens=512` yields ~256 top residual DEGs (~128 up, ~128 down) in **~50s on L4** (`~10.3 tok/s`).
  - `max_new_tokens=1024` yields ~512 top residual DEGs in **~100s on L4** (safely under `colab-mcp`'s 180s timeout).
  - Use `do_sample=False` (greedy) when benchmarking hardware/quantization fidelity diffs.

---

## 5. Input Preprocessing Checklist (Custom Single-Cell Data)

When supplying user single-cell RNA-seq data instead of `controls_sample.json`:
1. Pseudobulk raw UMI counts for the control cell state.
2. Subset to human protein-coding genes using **uppercase HGNC gene symbols**.
3. Library-size normalize and apply `log1p`.
4. Compute `baseline = np.maximum(0.0, ctrl_expr + mean_vec)` using the matched `decoders/<dataset>/mean_delta_global.json`.
5. Format `Source:` and `Mean Global prediction:` as space-separated lists of the top 1,000 genes with expression `> 0`, sorted highest-to-lowest.
