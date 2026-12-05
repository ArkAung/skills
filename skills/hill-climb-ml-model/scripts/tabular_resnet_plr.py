#!/usr/bin/env python3
"""Reusable PyTorch Tabular ResNet with Periodic/Fourier Numerical Embeddings (PLR).

Based on Gorishniy et al. ("On Embeddings for Numerical Features in Tabular Deep Learning",
NeurIPS 2022). Automatically uses CUDA + AMP mixed precision when a GPU is available,
and falls back cleanly to multi-threaded CPU otherwise.
"""

import os
import numpy as np
import torch
import torch.nn as nn


class PeriodicEmbeddings(nn.Module):
  """Learnable sin/cos Fourier embeddings for continuous tabular features."""

  def __init__(self, n_features: int, n_freqs: int = 8, sigma: float = 0.2):
    super().__init__()
    self.freqs = nn.Parameter(torch.randn(n_features, n_freqs) * sigma)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    v = 2.0 * np.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
    return torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(1)


class ResBlock(nn.Module):
  def __init__(self, dim: int, dropout: float = 0.25):
    super().__init__()
    self.block = nn.Sequential(
        nn.LayerNorm(dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(dim, dim),
        nn.LayerNorm(dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(dim, dim),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + self.block(x)


class TabularResNetPLR(nn.Module):
  """Tabular ResNet combining Periodic Numerical Embeddings + One-Hot Categoricals."""

  def __init__(
      self,
      n_num: int,
      n_cat: int = 0,
      d_hidden: int = 128,
      n_blocks: int = 2,
      n_freqs: int = 6,
      dropout: float = 0.25,
  ):
    super().__init__()
    self.n_num = n_num
    self.n_cat = n_cat
    self.plr = PeriodicEmbeddings(n_num, n_freqs=n_freqs) if n_num > 0 else None
    in_dim = n_num * (2 * n_freqs + 1) + n_cat
    self.in_proj = nn.Sequential(nn.Linear(in_dim, d_hidden), nn.LayerNorm(d_hidden))
    self.blocks = nn.ModuleList([ResBlock(d_hidden, dropout=dropout) for _ in range(n_blocks)])
    self.head = nn.Sequential(nn.LayerNorm(d_hidden), nn.SiLU(), nn.Linear(d_hidden, 1))

  def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor | None = None) -> torch.Tensor:
    parts = []
    if self.n_num > 0:
      parts.extend([x_num, self.plr(x_num)])
    if self.n_cat > 0 and x_cat is not None:
      parts.append(x_cat)
    h = self.in_proj(torch.cat(parts, dim=1))
    for blk in self.blocks:
      h = blk(h)
    return self.head(h).squeeze(-1)


def fit_predict_fold(
    X_tr_num: np.ndarray,
    y_tr: np.ndarray,
    X_va_num: np.ndarray,
    y_va: np.ndarray,
    X_te_num: np.ndarray | None = None,
    X_tr_cat: np.ndarray | None = None,
    X_va_cat: np.ndarray | None = None,
    X_te_cat: np.ndarray | None = None,
    task: str = "regression",
    d_hidden: int = 128,
    n_blocks: int = 2,
    n_freqs: int = 6,
    dropout: float = 0.25,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    weight_decay: float = 2e-2,
    seed: int = 42,
):
  """Train TabularResNetPLR on a single fold and return best (val_preds, test_preds)."""
  torch.manual_seed(seed)
  np.random.seed(seed)
  use_cuda = torch.cuda.is_available()
  device = torch.device("cuda" if use_cuda else "cpu")
  if not use_cuda:
    torch.set_num_threads(os.cpu_count() or 2)

  n_cat = 0 if X_tr_cat is None else X_tr_cat.shape[1]
  model = TabularResNetPLR(
      n_num=X_tr_num.shape[1],
      n_cat=n_cat,
      d_hidden=d_hidden,
      n_blocks=n_blocks,
      n_freqs=n_freqs,
      dropout=dropout,
  ).to(device)

  if task == "regression":
    y_mean, y_std = float(np.mean(y_tr)), max(float(np.std(y_tr)), 1e-8)
    y_tr_fit = (y_tr - y_mean) / y_std
    loss_fn = nn.SmoothL1Loss(beta=0.3)
  else:
    y_mean, y_std = 0.0, 1.0
    y_tr_fit = y_tr.astype(np.float32)
    loss_fn = nn.BCEWithLogitsLoss()

  opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
  scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

  xn_tr = torch.tensor(X_tr_num, dtype=torch.float32, device=device)
  yt_tr = torch.tensor(y_tr_fit, dtype=torch.float32, device=device)
  xn_va = torch.tensor(X_va_num, dtype=torch.float32, device=device)
  xn_te = torch.tensor(X_te_num, dtype=torch.float32, device=device) if X_te_num is not None else None

  xc_tr = torch.tensor(X_tr_cat, dtype=torch.float32, device=device) if n_cat > 0 else None
  xc_va = torch.tensor(X_va_cat, dtype=torch.float32, device=device) if n_cat > 0 else None
  xc_te = torch.tensor(X_te_cat, dtype=torch.float32, device=device) if (n_cat > 0 and X_te_cat is not None) else None

  n = len(xn_tr)
  best_val_loss = float("inf")
  best_va_pred = None
  best_te_pred = None

  for ep in range(epochs):
    model.train()
    perm = torch.randperm(n, device=device)
    for i in range(0, n, batch_size):
      idx = perm[i : i + batch_size]
      opt.zero_grad(set_to_none=True)
      with torch.amp.autocast("cuda", enabled=use_cuda):
        out = model(xn_tr[idx], xc_tr[idx] if xc_tr is not None else None)
        loss = loss_fn(out, yt_tr[idx])
      scaler.scale(loss).backward()
      scaler.unscale_(opt)
      nn.utils.clip_grad_norm_(model.parameters(), 2.0)
      scaler.step(opt)
      scaler.update()
    sched.step()

    if ep >= max(10, epochs // 4):
      model.eval()
      with torch.no_grad():
        va_raw = model(xn_va, xc_va)
        if task == "regression":
          vp = va_raw.cpu().numpy() * y_std + y_mean
          v_loss = float(np.sqrt(np.mean((y_va - vp) ** 2)))
        else:
          vp = torch.sigmoid(va_raw).cpu().numpy()
          eps = 1e-7
          vp_c = np.clip(vp, eps, 1.0 - eps)
          v_loss = float(-np.mean(y_va * np.log(vp_c) + (1.0 - y_va) * np.log(1.0 - vp_c)))

        if v_loss < best_val_loss:
          best_val_loss = v_loss
          best_va_pred = vp.copy()
          if xn_te is not None:
            te_raw = model(xn_te, xc_te)
            best_te_pred = (
                te_raw.cpu().numpy() * y_std + y_mean
                if task == "regression"
                else torch.sigmoid(te_raw).cpu().numpy()
            )

  return best_va_pred, best_te_pred
