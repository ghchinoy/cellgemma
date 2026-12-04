# CellGemma Stage 2 `ExpressionDecoder` Reference

Stage 1 (`google/cellgemma-e4b`) is shared across all perturbation types and outputs ranked residual gene tokens (`+GENE` / `-GENE`). Stage 2 (`decoders/<dataset>/`) consists of lightweight, dataset-specific MLP decoders (~12 KB each) that reconstruct continuous post-perturbation expression and log-fold change (`predicted_lfc`).

---

## 1. Pretrained Decoders in `google/cellgemma-e4b` (13 Total)

Verified via `HfApi().list_repo_files("google/cellgemma-e4b")`:

| Modality | Decoder Name (`decoders/<name>/`) | Assay / Cell Context | Bundled in `controls_sample.json`? |
| :--- | :--- | :--- | :--- |
| **Small Molecules** | `tahoe` | Single-cell chemical screen across cancer cell lines (Tahoe-100M) | **Yes** (19,720 genes, 100 cells) |
| **Small Molecules** | `sciplex` | Single-cell chemical screen (A549, K562, MCF7; SciPlex 3) | No (supply matched control) |
| **Small Molecules** | `emeraldbay` | Single-cell cancer pharmacology screen | No |
| **Small Molecules** | `l1000` | Bulk LINCS L1000 chemical screen (do not mix with scRNA-seq!) | No |
| **CRISPR** | `k562` | K562 single-cell CRISPRi (Nadig/Replogle) | **Yes** (18,238 genes, 100 cells) |
| **CRISPR** | `hepg2` | HepG2 single-cell CRISPRi (Nadig/Replogle) | No |
| **CRISPR** | `jurkat` | Jurkat single-cell CRISPRi (Nadig/Replogle) | No |
| **CRISPR** | `rpe1` | RPE1 single-cell CRISPRi (Nadig/Replogle) | No |
| **CRISPR** | `norman` | K562 combinatorial CRISPRa Perturb-seq | No |
| **CRISPR** | `vcc` | Human ESC CRISPR knockdown (Virtual Cell Challenge) | No |
| **Cytokines** | `parse` | Parse 10M PBMC combinatorial cytokine screen | No |
| **Cytokines** | `dong` | PBMC single/combinatorial cytokine stimulation | No |
| **Clinical** | `tisch` | TISCH2 patient tumor microenvironment clinical cohorts | No |

Each decoder directory contains exactly three files:
- `decoders/<name>/config.json` (`input_dim`, `hidden_dims`)
- `decoders/<name>/model.safetensors` (MLP weights)
- `decoders/<name>/mean_delta_global.json` (per-gene mean-shift baseline required for `Mean Global prediction:`)

> **Transfer Rule:** Decoders do **not** transfer across assays with different normalization or sequencing technologies (e.g., bulk `l1000` vs. single-cell `tahoe`).

---

## 2. Verified PyTorch Decoder & Reconstruction Code

```python
import json
import numpy as np
import safetensors.torch
import torch
from torch import nn
from huggingface_hub import hf_hub_download

MODEL_ID = "google/cellgemma-e4b"

class ExpressionDecoder(nn.Module):
    """Official CellGemma Stage 2 MLP decoder."""
    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps

def load_decoder(name: str, token: str | None = None):
    cfg = json.loads(open(hf_hub_download(MODEL_ID, f"decoders/{name}/config.json", token=token)).read())
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors", token=token)
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = json.loads(open(hf_hub_download(MODEL_ID, f"decoders/{name}/mean_delta_global.json", token=token)).read())
    return decoder.eval(), mean_deltas

def reconstruct(text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray, decoder: nn.Module):
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
    down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task indicator
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats, dtype=torch.float32), torch.tensor(ctrl_vals, dtype=torch.float32))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    predicted_lfc = predicted_expr - ctrl_expr
    return predicted_expr, predicted_lfc, residual_vec
```
