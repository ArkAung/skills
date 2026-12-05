#!/usr/bin/env python3
"""PyTorch Deep & Cross Network v2 (DCN-v2) + Parallel SwiGLU + SWA Tabular Regressor.

Genuinely distinct neural architecture from ResNet-PLR: explicit low-rank polynomial
feature crosses (Wang et al., 2021) fused with a SwiGLU gated feed-forward trunk,
Huber training objective, cosine annealing LR, and Stochastic Weight Averaging (SWA)
across the final epochs so ZERO outer-validation early stopping is needed.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class CrossLayerV2(nn.Module):
  """Low-rank matrix cross layer: x_{l+1} = x0 * (U (V^T x_l) + b) + x_l."""

  def __init__(self, dim: int, rank: int = 16):
    super().__init__()
    self.V = nn.Linear(dim, rank, bias=False)
    self.U = nn.Linear(rank, dim, bias=True)
    nn.init.normal_(self.V.weight, std=0.02)
    nn.init.normal_(self.U.weight, std=0.02)
    nn.init.zeros_(self.U.bias)

  def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
    return x0 * self.U(self.V(xl)) + xl


class SwiGLUBlock(nn.Module):
  """Gated Linear Unit with SiLU activation and residual skip."""

  def __init__(self, dim: int, hidden_mult: float = 1.5, dropout: float = 0.20):
    super().__init__()
    inner = max(32, int(dim * hidden_mult))
    self.norm = nn.LayerNorm(dim)
    self.w_gate = nn.Linear(dim, inner)
    self.w_val = nn.Linear(dim, inner)
    self.w_out = nn.Linear(inner, dim)
    self.drop = nn.Dropout(dropout)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = self.norm(x)
    g = F.silu(self.w_gate(h)) * self.w_val(h)
    return x + self.w_out(self.drop(g))


class TabularDCNv2SwiGLU(nn.Module):
  """Parallel Low-Rank DCN-v2 + SwiGLU network for tabular regression."""

  def __init__(self, in_dim: int, d_model: int = 96, cross_depth: int = 3, cross_rank: int = 16, dropout: float = 0.20):
    super().__init__()
    self.in_norm = nn.LayerNorm(in_dim)
    self.in_proj = nn.Linear(in_dim, d_model)
    self.cross_layers = nn.ModuleList([CrossLayerV2(d_model, rank=cross_rank) for _ in range(cross_depth)])
    self.deep_blocks = nn.Sequential(
        SwiGLUBlock(d_model, hidden_mult=1.5, dropout=dropout),
        SwiGLUBlock(d_model, hidden_mult=1.5, dropout=dropout),
    )
    self.head = nn.Sequential(
        nn.LayerNorm(d_model * 2),
        nn.Dropout(dropout * 0.5),
        nn.Linear(d_model * 2, 1),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x0 = F.silu(self.in_proj(self.in_norm(x)))
    xc = x0
    for cl in self.cross_layers:
      xc = cl(x0, xc)
    xd = self.deep_blocks(x0)
    return self.head(torch.cat([xc, xd], dim=-1)).squeeze(-1)


def _train_single_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    sample_weight: np.ndarray | None = None,
    epochs: int = 44,
    swa_start: int = 28,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    weight_decay: float = 2.5e-2,
    huber_delta: float = 0.12,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
  torch.manual_seed(seed)
  np.random.seed(seed)

  y_mu = float(np.mean(y_tr))
  y_sd = max(float(np.std(y_tr)), 1e-4)
  y_norm = (y_tr - y_mu) / y_sd
  delta_norm = huber_delta / y_sd

  w_tr = np.ones(len(y_tr), dtype=np.float32) if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)
  ds = TensorDataset(
      torch.tensor(X_tr, dtype=torch.float32),
      torch.tensor(y_norm, dtype=torch.float32),
      torch.tensor(w_tr, dtype=torch.float32),
  )
  dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

  model = TabularDCNv2SwiGLU(X_tr.shape[1], d_model=96, cross_depth=3, cross_rank=16, dropout=0.22)
  swa_state = None
  swa_count = 0

  opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

  for ep in range(epochs):
    model.train()
    for xb, yb, wb in dl:
      opt.zero_grad()
      pred = model(xb)
      r = torch.abs(pred - yb)
      loss_vec = torch.where(r <= delta_norm, 0.5 * r * r, delta_norm * (r - 0.5 * delta_norm))
      loss = torch.mean(wb * loss_vec)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
      opt.step()
    sched.step()

    if ep >= swa_start:
      cur_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
      if swa_state is None:
        swa_state = cur_state
      else:
        for k in swa_state:
          swa_state[k] += cur_state[k]
      swa_count += 1

  if swa_state is not None and swa_count > 0:
    for k in swa_state:
      swa_state[k] = swa_state[k] / float(swa_count)
    model.load_state_dict(swa_state)

  model.eval()
  with torch.no_grad():
    p_va = model(torch.tensor(X_va, dtype=torch.float32)).numpy() * y_sd + y_mu
    p_te = model(torch.tensor(X_te, dtype=torch.float32)).numpy() * y_sd + y_mu
  return p_va, p_te


def fit_predict_dcnv2_folds(
    X_folds_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_tr_list: list[np.ndarray],
    folds: np.ndarray,
    base_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    clean_masks_list: list[np.ndarray] | None = None,
    seeds: tuple[int, ...] = (42, 102),
    epochs: int = 44,
) -> tuple[np.ndarray, np.ndarray]:
  """Fit leak-free SWA DCN-v2+SwiGLU across folds & multiple random seeds."""
  uniq = np.unique(folds)
  n_tr = len(folds)
  n_te = len(X_folds_data[0][2])
  oof = np.zeros(n_tr, dtype=float)
  te = np.zeros(n_te, dtype=float)

  for idx_f, f in enumerate(uniq):
    va = folds == f
    Xtr, Xva, Xte = X_folds_data[idx_f]
    y_f = np.asarray(y_tr_list[idx_f], dtype=float)
    if clean_masks_list is not None:
      cm = clean_masks_list[idx_f]
      Xtr_fit, y_fit = Xtr[cm], y_f[cm]
    else:
      Xtr_fit, y_fit = Xtr, y_f

    va_acc = np.zeros(int(va.sum()), dtype=float)
    te_acc = np.zeros(n_te, dtype=float)
    for s in seeds:
      pv, pt = _train_single_fold(Xtr_fit, y_fit, Xva, Xte, epochs=epochs, swa_start=max(10, epochs - 16), seed=int(s) + int(f))
      va_acc += pv / len(seeds)
      te_acc += pt / len(seeds)

    if base_folds is not None:
      _, b_va, b_te = base_folds[idx_f]
      va_acc = b_va + va_acc
      te_acc = b_te + te_acc

    oof[va] = va_acc
    te += te_acc / len(uniq)
  return oof, te
